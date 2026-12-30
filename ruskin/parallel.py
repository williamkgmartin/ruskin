"""EXPERIMENTAL data-parallel training over several GPUs (``ruskin train --devices 0,1``).

One process per GPU. Each runs the ordinary single-GPU step on its share of the step's examples; the loss weights are
normalized over the whole step, so the summed LoRA gradients are those of the same step on one GPU, up to rounding.
Every process then applies the same optimizer update. See "Several GPUs" in docs/ARCHITECTURE.md for why this split.

``Comm`` with ``size == 1`` does nothing, so the trainer has a single code path. Messages go through gloo in host memory:
one gradient sum per step is small, and it needs neither NCCL nor peer-to-peer access (WSL2, consumer boards).
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, fields
from datetime import timedelta
from pathlib import Path
from statistics import median

import torch

from ._env import env_bool, env_float, env_str

SUM_CHUNK = 16 << 20  # elements per gradient message: bounds the extra VRAM and pinned RAM
MAX_SHARE_GROWTH = 1.15  # a GPU's share of the tokens may outgrow its plan by this much; the VRAM reserve covers it
KILL_AFTER_S = 20.0  # what the other processes get to stop by themselves once one has failed
REBALANCE_GAIN = 0.05  # move work between GPUs only when the measured rates promise a step this much shorter


class PeerFailed(RuntimeError):
    """Another GPU's process gave up on this step. ``oom``: it ran out of VRAM, so the step can be retried."""

    def __init__(self, rank: int, oom: bool, msg: str):
        super().__init__(f"GPU process {rank} failed: {msg}")
        self.rank, self.oom, self.msg = rank, oom, msg


class UseFewer(RuntimeError):
    """The planner prefers a part of the GPUs: all of them would be slower, or need more RAM than there is."""

    def __init__(self, keep: list[int], why: str):
        super().__init__(why)
        self.keep = keep


def gpu_vram_cap(cfg, rank: int) -> float:
    """--max-vram-gb holds for every GPU; RUSKIN_MAX_VRAM_GB_PER_GPU=8,14 sets one cap per GPU (to try unequal cards)."""
    each = [float(x) for x in env_str("MAX_VRAM_GB_PER_GPU").split(",") if x.strip()]
    return each[rank] if rank < len(each) else cfg.max_vram_gb


class Comm:
    def __init__(self, rank: int = 0, size: int = 1):
        self.rank, self.size = rank, size
        self.wait_s = 0.0  # time spent in messages since the last reset, i.e. mostly waiting for the slowest GPU
        self._buf: torch.Tensor | None = None

    @property
    def main(self) -> bool:
        return self.rank == 0

    def gather(self, obj) -> list:
        """``obj`` of every process, in rank order."""
        if self.size == 1:
            return [obj]
        t = time.perf_counter()
        out = [None] * self.size
        torch.distributed.all_gather_object(out, obj)
        self.wait_s += time.perf_counter() - t
        return out

    def from_main(self, obj):
        return obj if self.size == 1 else self.gather(obj if self.main else None)[0]

    def exchange(self, payload=None) -> list:
        """``gather`` at a point that a process may fail to reach: raises PeerFailed if one called ``fail`` instead.

        Every attempt at a step ends at the first exchange that a failure reaches, on all processes: a failed process
        calls ``fail`` once, and one that got PeerFailed calls nothing more."""
        if self.size == 1:
            return [payload]
        return self._checked(self.gather((None, payload)))

    def _checked(self, got: list) -> list:
        bad = [(r, err) for r, (err, _) in enumerate(got) if err is not None]
        if bad:
            r, (oom, msg) = next((b for b in bad if not b[1][0]), bad[0])  # a real error outranks an OOM
            raise PeerFailed(r, oom, msg)
        return [p for _, p in got]

    def fail(self, oom: bool, msg: str) -> bool:
        """Tell the others that this process cannot finish the attempt. True if every failure was an OOM."""
        if self.size == 1:
            return oom
        return all(err is None or err[0] for err, _ in self.gather(((oom, msg), None)))

    @torch.no_grad()
    def sum_(self, tensors: list[torch.Tensor]) -> None:
        """Sum each float32 tensor over the processes, in place; every process gets the same bits."""
        if self.size == 1 or not tensors:
            return
        t0 = time.perf_counter()
        i = 0
        while i < len(tensors):
            j, n = i, 0
            while j < len(tensors) and (j == i or n + tensors[j].numel() <= SUM_CHUNK):
                n += tensors[j].numel()
                j += 1
            part = tensors[i:j]
            if self._buf is None or self._buf.numel() < n:
                self._buf = torch.empty(n, dtype=torch.float32, pin_memory=any(t.is_cuda for t in part))
            buf = self._buf[:n]
            buf.copy_(torch.cat([t.reshape(-1) for t in part]))
            torch.distributed.all_reduce(buf)
            back = buf.to(part[0].device)
            for t, s in zip(part, back.split([t.numel() for t in part])):
                t.copy_(s.view_as(t))
            i = j
        self.wait_s += time.perf_counter() - t0

    @torch.no_grad()
    def sum_grads(self, params: list[torch.nn.Parameter]) -> None:
        """Sum ``.grad`` over the processes. As on one GPU, a parameter that got no gradient anywhere keeps ``None``."""
        if self.size == 1:
            return
        has = self.gather([p.grad is not None for p in params])
        used = [p for p, *any_ in zip(params, *has) if any(any_)]
        for p in used:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        self.sum_([p.grad for p in used])

    @torch.no_grad()
    def copy_from_main(self, tensors: list[torch.Tensor]) -> None:
        if self.size == 1:
            return
        for t in tensors:
            h = t.detach().cpu().contiguous()
            torch.distributed.broadcast(h, 0)
            if not self.main:
                t.copy_(h)

    def in_sync(self, tensors: list[torch.Tensor]) -> bool:
        """Whether every process holds the same bits in these float32 tensors."""
        if self.size == 1 or not tensors:
            return True
        d = torch.stack([t.detach().contiguous().view(torch.int32).sum(dtype=torch.int64) for t in tensors]).tolist()
        return all(x == d for x in self.gather(d))


SOLO = Comm()


# --------------------------------------------------------------------------------------------- dividing the work

def split_examples(lengths: list[int], shares: list[float]) -> list[list[int]]:
    """Positions of the examples each GPU takes: longest first, to the GPU that would finish it soonest."""
    load, out = [0] * len(shares), [[] for _ in shares]
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        r = min(range(len(shares)), key=lambda r: ((load[r] + lengths[i]) / shares[r], r))
        load[r] += lengths[i]
        out[r].append(i)
    return [sorted(x) for x in out]


def _capped_shares(rate: list[float], caps: list[float]) -> list[float]:
    """Shares in proportion to ``rate`` that sum to 1, none above its cap (the caps sum to more than 1)."""
    out, free, left = [0.0] * len(rate), list(range(len(rate))), 1.0
    while True:
        total = sum(rate[i] for i in free)
        over = [i for i in free if left * rate[i] / total > caps[i]]
        if not over:
            for i in free:
                out[i] = left * rate[i] / total
            return out
        for i in over:
            out[i] = caps[i]
            left -= caps[i]
            free.remove(i)


class Balancer:
    """Shares of a step's tokens, corrected with each GPU's measured rate (cards in slower slots, thermal limits)."""

    SKIP = 2  # the first steps compile kernels and fill the expert caches
    WINDOW = 6  # steps to judge by: single ones vary by 20% and more when experts come off a disk

    def __init__(self, shares: list[float]):
        self.planned, self.shares = list(shares), list(shares)
        self.rates: list[list[float]] = []
        self.seen = 0

    def update(self, tokens: list[int], busy_s: list[float]) -> bool:
        """Record one step; every process passes the same numbers and so reaches the same shares."""
        self.seen += 1
        if self.seen <= self.SKIP or min(tokens) <= 0 or min(busy_s) <= 0:
            return False
        self.rates.append([t / s for t, s in zip(tokens, busy_s)])
        if len(self.rates) < self.WINDOW:
            return False
        rate = [median(r) for r in zip(*self.rates[-self.WINDOW:])]
        want = _capped_shares(rate, [p * MAX_SHARE_GROWTH for p in self.planned])
        t_now = max(s / r for s, r in zip(self.shares, rate))
        t_new = max(w / r for w, r in zip(want, rate))
        if t_new > (1 - REBALANCE_GAIN) * t_now:
            return False
        self.shares, self.rates = want, []
        return True


# --------------------------------------------------------------------------------------------- processes

def parse_devices(spec: str) -> list[int]:
    """``--devices``: 'all', or a comma-separated list like '0,1' or 'cuda:0,cuda:1'."""
    s = spec.strip().lower()
    if not s:
        return []
    count = torch.cuda.device_count()
    if not count:
        raise ValueError(f"--devices {spec!r}: no CUDA GPU is visible (see nvidia-smi and CUDA_VISIBLE_DEVICES)")
    if s == "all":
        return list(range(count))
    try:
        devs = [int(p.strip().removeprefix("cuda:")) for p in s.split(",")]
    except ValueError:
        raise ValueError(f"--devices must be 'all' or a list like '0,1', got {spec!r}") from None
    if len(set(devs)) != len(devs) and not env_bool("SHARE_GPU", False):
        raise ValueError(f"--devices lists a GPU twice: {spec!r}")
    bad = [d for d in devs if not 0 <= d < count]
    if bad:
        raise ValueError(f"--devices {spec!r}: no CUDA device {bad[0]}; {count} visible")
    return devs


def check_supported(cfg, n: int) -> None:
    if cfg.prefix_cache_layer:
        raise ValueError("--prefix-cache-layer does not work with several GPUs; drop it or train on one GPU")
    if cfg.examples and cfg.examples < n:
        raise ValueError(f"--examples {cfg.examples} is fewer than the {n} GPUs: each needs at least one example per step")


def _visible(devs: list[int]) -> list[str]:
    outer = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    return [outer[d] if outer else str(d) for d in devs]


def _die_with_parent() -> None:
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: no orphans holding GPUs if the launcher is killed


def _tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def _finished(tmp: Path, rank: int) -> bool:
    """Whether an ended process had finished its training: a crash after that, while shutting down, must not stop the others."""
    try:
        return "error" not in json.loads((tmp / f"result{rank}.json").read_text())
    except (OSError, ValueError):
        return False


def launch(cfg, devs: list[int]) -> dict:
    """Run ``cfg`` on ``devs``, one process each. Process 0 prints here; the others log to ``<out>/gpu<rank>.log``."""
    check_supported(cfg, len(devs))
    from .hf_hub import resolve_model_path

    cfg_d = asdict(cfg) | {"model": resolve_model_path(cfg.model)}  # download once, not once per process
    out = Path(cfg.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"EXPERIMENTAL: data-parallel training on {len(devs)} GPUs ({', '.join(f'cuda:{d}' for d in devs)}); "
          f"logs of the others: {out}/gpu*.log", flush=True)
    procs: list[subprocess.Popen] = []
    logs = [None] + [out / f"gpu{r}.log" for r in range(1, len(devs))]
    old = {}
    with tempfile.TemporaryDirectory(prefix="ruskin-dp-") as tmp:
        (Path(tmp) / "cfg.json").write_text(json.dumps(cfg_d))
        root = str(Path(__file__).resolve().parents[1])
        got: list[int] = []

        def forward(signum, _frame):
            # The first signal asks every process to finish its step and save, the second to stop at once. They run in
            # sessions of their own, so that a terminal's Ctrl-C reaches them only here, once.
            got.append(signum)
            for p in procs:
                if p.poll() is None:
                    p.send_signal(signum)

        try:
            for s in (signal.SIGINT, signal.SIGTERM):
                old[s] = signal.signal(s, forward)
            for r, vis in enumerate(_visible(devs)):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=vis, GLOO_SOCKET_IFNAME=os.environ.get("GLOO_SOCKET_IFNAME", "lo"),
                           PYTHONPATH=os.pathsep.join([root, *filter(None, [os.environ.get("PYTHONPATH")])]), PYTHONUNBUFFERED="1")
                f = open(logs[r], "a") if logs[r] else None
                procs.append(subprocess.Popen([sys.executable, "-m", "ruskin._parallel_worker", tmp, str(r), str(len(devs))], env=env,
                                              stdout=f, stderr=subprocess.STDOUT if f else None, preexec_fn=_die_with_parent,
                                              start_new_session=True))
                if f:
                    f.close()
            first, failed_at, killed = -1, 0.0, set()
            while True:
                codes = [p.poll() for p in procs]  # all of them: a process may die while the others wait for it
                if first < 0:
                    first = next((r for r, c in enumerate(codes) if c and not _finished(Path(tmp), r)), -1)
                    failed_at = time.monotonic()
                if None not in codes:
                    break
                if first >= 0 and time.monotonic() - failed_at > KILL_AFTER_S:
                    for r, p in enumerate(procs):
                        if codes[r] is None:
                            killed.add(r)
                            p.kill()
                time.sleep(0.2)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                p.wait()
            for s, h in old.items():
                signal.signal(s, h)
        res = []
        for r in range(len(devs)):
            p = Path(tmp) / f"result{r}.json"
            res.append(json.loads(p.read_text()) if p.exists() else {"error": f"exited with code {procs[r].returncode}",
                                                                          "kind": "killed" if r in killed else "died"})
    # a signal stopped the run, wherever it was: the processes stop with an interrupt, or without a word during startup
    if got and any("error" in x for x in res) and not any(x.get("kind") in ("error", "exit") for x in res):
        raise KeyboardInterrupt if got[0] == signal.SIGINT else SystemExit(128 + got[0])
    fewer = next((x["keep"] for x in res if x.get("kind") == "fewer"), None)
    if fewer:
        from dataclasses import replace

        from .trainer import run_train

        keep = [devs[i] for i in fewer]
        print(f"note: training on {', '.join(f'cuda:{d}' for d in keep)} only: {res[0]['error'].removeprefix('UseFewer: ')}", flush=True)
        return launch(cfg, keep) if len(keep) > 1 else run_train(replace(cfg, devices="", device=f"cuda:{keep[0]}"))
    bad = [r for r, x in enumerate(res) if "error" in x]
    if bad:
        # the cause, not the processes that stopped because of it
        order = {"exit": 0, "error": 1, "died": 2, "interrupt": 3, "peer": 4, "killed": 5}
        r = min(bad, key=lambda r: (order[res[r]["kind"]], r != first))
        if res[r]["kind"] == "exit":
            raise SystemExit(res[r]["error"])
        tail = f"\n--- end of {logs[r]} ---\n{_tail(logs[r])}" if logs[r] else ""
        raise RuntimeError(f"training stopped: cuda:{devs[r]} (process {r}) failed: {res[r]['error']}{tail}")
    return res[0]["rec"]


def _worker(tmp: str, rank: int, size: int) -> int:
    from .trainer import TrainConfig, run_train

    raw = json.loads((Path(tmp) / "cfg.json").read_text())
    cfg = TrainConfig(**{f.name: raw[f.name] for f in fields(TrainConfig)})
    cfg.device = "cuda:0"
    cfg.max_vram_gb = gpu_vram_cap(cfg, rank)
    result, code = {}, 0
    try:
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{tmp}/rendezvous", rank=rank, world_size=size,
            timeout=timedelta(minutes=env_float("PEER_TIMEOUT_MIN", 60.0)))
        result["rec"] = run_train(cfg, Comm(rank, size))
    except BaseException as exc:  # noqa: BLE001 - reported by the launcher
        code = 1
        lost = isinstance(exc, PeerFailed) or "gloo" in str(exc).lower() or "Connection" in str(exc)
        stopped = isinstance(exc, KeyboardInterrupt) or (isinstance(exc, SystemExit) and exc.code == 128 + signal.SIGTERM)
        kind = ("fewer" if isinstance(exc, UseFewer) else "interrupt" if stopped else "peer" if lost else
                "exit" if isinstance(exc, SystemExit) else "error")
        result = {"error": f"{exc}" if kind == "exit" else f"{type(exc).__name__}: {exc}", "kind": kind}
        if kind == "fewer":
            result["keep"] = exc.keep
        if kind == "error":
            import traceback
            traceback.print_exc()
    (Path(tmp) / f"result{rank}.json").write_text(json.dumps(result, default=lambda o: None))
    sys.stdout.flush()
    sys.stderr.flush()
    if code:
        os._exit(code)  # do not wait for threads or messages of the broken run
    torch.distributed.destroy_process_group()
    return 0
