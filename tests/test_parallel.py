"""Data-parallel training (``--devices``): dividing a step, messages, failure handling, planning, and whole runs.

The runs marked ``gpu`` start two processes on ONE card (``RUSKIN_SHARE_GPU=1``), so the merge gate covers the code.
"""
from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_qwen35moe import _make_synthetic_qwen35moe_gguf

from ruskin.parallel import MAX_SHARE_GROWTH, Balancer, Comm, PeerFailed, check_supported, launch, parse_devices, split_examples
from ruskin.planner import HardwareProfile, ModelFootprint, auto_plan, format_gpu_plans, plan_gpus
from ruskin.runtime.prefix_cache import loss_norm, make_indexed_step
from ruskin.trainer import TrainConfig, _choose_rows

ROOT = Path(__file__).resolve().parents[1]
GiB = 1 << 30
DEVS = "0,1" if torch.cuda.device_count() > 1 else "0,0"


# ------------------------------------------------------------------------------------------------ dividing a step

@pytest.mark.parametrize("shares", [[0.5, 0.5], [0.3, 0.7], [0.25] * 4])
def test_split_examples_covers_the_step_in_proportion(shares):
    rng = random.Random(1)
    lens = [rng.randint(20, 1024) for _ in range(64)]
    parts = split_examples(lens, shares)
    assert sorted(i for p in parts for i in p) == list(range(64))
    for p, s in zip(parts, shares):
        assert abs(sum(lens[i] for i in p) / sum(lens) - s) < 0.02
    assert parts == split_examples(lens, shares)


@pytest.mark.parametrize("token_mean", [False, True])
def test_loss_weights_of_the_parts_are_those_of_the_whole_step(token_mean):
    rng = random.Random(2)
    ex = [(list(range(1, n + 1)), n // 3) for n in (rng.randint(8, 90) for _ in range(15))]
    ex.append(([5, 6, 7], 3))  # nothing scored: must not count as an example

    def weights(micros, ids):
        return {i: mb.weights[b, :int(mb.lengths[b])] for mb, row in zip(micros, ids) for b, i in enumerate(row)}

    whole = weights(*make_indexed_step(ex, list(range(16)), 256, 0, token_mean))
    got = {}
    for part in split_examples([len(e[0]) for e in ex], [0.4, 0.6]):
        got |= weights(*make_indexed_step([ex[i] for i in part], part, 256, 0, token_mean, 256, loss_norm(ex)))
    assert got.keys() == whole.keys() and all(torch.equal(got[i], whole[i]) for i in whole)
    assert sum(float(w.sum()) for w in got.values()) == pytest.approx(1.0, abs=1e-5)


def test_balancer_moves_work_only_for_a_real_difference():
    b = Balancer([0.5, 0.5])
    assert not any(b.update([4000, 4000], [10.0, 10.3]) for _ in range(20))
    assert b.shares == [0.5, 0.5]
    b = Balancer([0.5, 0.5])
    for _ in range(20):
        b.update([round(8000 * s) for s in b.shares], [8000 * b.shares[0] / 400, 8000 * b.shares[1] / 300])
    assert b.shares[0] == pytest.approx(4 / 7, abs=0.01) and sum(b.shares) == pytest.approx(1)
    b = Balancer([0.5, 0.5])  # measured on 2x T4 with experts coming off the disk: noise, not a slower card
    busy = [(142.4, 142.2), (42.8, 42.7), (23.4, 22.5), (18.6, 17.8), (17.0, 15.7), (16.5, 13.0), (17.1, 17.0), (20.7, 20.0), (16.1, 17.6)]
    assert not any(b.update([4000, 4000], list(t)) for t in busy)
    for planned, rate in (([0.5, 0.5], (900, 100)), ([0.5, 0.5], (400, 200)), ([0.3, 0.7], (500, 100)), ([0.25] * 4, (100, 900, 900, 100))):
        b = Balancer(planned)  # never past what the VRAM reserve was sized for
        for _ in range(20):
            b.update([round(8000 * s) for s in b.shares], [8000 * s / v for s, v in zip(b.shares, rate)])
        assert b.shares != planned and sum(b.shares) == pytest.approx(1)
        assert all(s <= p * MAX_SHARE_GROWTH + 1e-9 for s, p in zip(b.shares, planned)), b.shares


def test_choose_rows_is_the_same_for_every_process():
    r, w = torch.rand(40), torch.full((40,), 1 / 40)
    a, b = (_choose_rows(r, w, 0.5, "sample", torch.Generator().manual_seed(7)) for _ in range(2))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert int(a[0].sum()) == 20 and (a[1][~a[0]] == 0).all() and (a[1][a[0]] >= 1).all()


# ------------------------------------------------------------------------------------------------ messages

_PEERS = """
import sys, torch
from ruskin.parallel import Comm, PeerFailed
rank, tmp = int(sys.argv[1]), sys.argv[2]
torch.distributed.init_process_group("gloo", init_method=f"file://{tmp}/r", rank=rank, world_size=3)
c = Comm(rank, 3)
assert c.gather(rank) == [0, 1, 2] and c.from_main(rank + 5) == 5
# sums, over several messages; a parameter without a gradient anywhere keeps None
import ruskin.parallel as P
P.SUM_CHUNK = 10
ps = [torch.nn.Parameter(torch.zeros(n)) for n in (4, 7, 25, 3)]
for i, p in enumerate(ps[:3]):
    if not (i == 1 and rank != 2):
        p.grad = torch.full((p.numel(),), float(rank + 1))
c.sum_grads(ps)
assert [p.grad if p.grad is None else p.grad.unique().tolist() for p in ps] == [[6.0], [3.0], [6.0], None]
# one process runs out of memory before a message, one after it, and once all is well
for scenario in ("early", "late", "error", "fine"):
    got = None
    try:
        if scenario == "early" and rank == 1:
            raise MemoryError("oom")
        assert c.exchange(rank) == [0, 1, 2]
        if scenario in ("late", "error") and rank == 2:
            raise MemoryError("oom") if scenario == "late" else ValueError("bug")
        c.exchange()
        got = "ok"
    except PeerFailed as e:
        got = "retry" if e.oom else "stop"
    except (MemoryError, ValueError) as e:
        got = "retry" if c.fail(isinstance(e, MemoryError), str(e)) else "stop"
    assert got == {"early": "retry", "late": "retry", "error": "stop", "fine": "ok"}[scenario], (scenario, got)
t = [torch.full((5,), 1.0 + rank)]
assert not c.in_sync(t)
c.copy_from_main(t)
assert c.in_sync(t) and t[0][0] == 1.0
torch.distributed.destroy_process_group()  # as training does: without it, gloo's threads sometimes abort the exit
"""


def test_messages_between_processes(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT), GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    ps = [subprocess.Popen([sys.executable, "-c", _PEERS, str(r), str(tmp_path)], env=env, stderr=subprocess.PIPE, text=True)
          for r in range(3)]
    try:
        errs = [p.communicate(timeout=180)[1] for p in ps]
    finally:
        for p in ps:
            p.kill()
    assert [p.returncode for p in ps] == [0, 0, 0], "\n".join(errs)


def test_one_gpu_sends_no_messages():
    c = Comm()
    p = torch.nn.Parameter(torch.ones(3))
    c.sum_grads([p])
    assert p.grad is None and c.exchange(4) == [4] and c.gather(4) == [4] and c.from_main(4) == 4
    assert c.fail(True, "") and not c.fail(False, "") and c.in_sync([p]) and c.wait_s == 0.0
    with pytest.raises(PeerFailed):
        c._checked([(None, 0), ((True, "x"), None)])


# ------------------------------------------------------------------------------------------------ the launcher

_STARTUP = """
import os, signal, sys, time
if "ruskin._parallel_worker" in sys.orig_argv:
    what, tmp, rank = os.environ["DP_TEST"], *sys.orig_argv[-3:-1]
    if what == "dies" and rank == "1":
        os._exit(9)
    if what != "dies":
        import ruskin.trainer as T
        def run_train(cfg, comm):
            if what == "crashes after":
                if rank == "1":
                    import torch
                    torch.distributed.destroy_process_group = lambda: os._exit(7)
                else:
                    time.sleep(5)  # longer than the launcher gives the others once a process has failed
                return {"rank": rank}
            if what == "SIGINT twice":  # as the trainer does while it trains
                def first(*_):
                    signal.signal(signal.SIGINT, signal.default_int_handler)
                    open(f"{cfg.out}/saw{rank}", "w").close()
                signal.signal(signal.SIGINT, first)
            open(f"{cfg.out}/up{rank}", "w").close()
            end = time.monotonic() + 60
            while time.monotonic() < end:
                time.sleep(0.05)
        T.run_train = run_train
"""


@pytest.fixture
def start_two(tmp_path, monkeypatch):
    """Launch two processes that misbehave before they train; needs no GPU."""
    def go(what):
        d = tmp_path / "hook"
        d.mkdir()
        (d / "sitecustomize.py").write_text(_STARTUP)
        (tmp_path / "m.gguf").touch()
        monkeypatch.setenv("PYTHONPATH", f"{d}{os.pathsep}{ROOT}")
        monkeypatch.setenv("DP_TEST", what)
        monkeypatch.setenv("RUSKIN_PEER_TIMEOUT_MIN", "0.7")  # else a launcher that does not notice would hang for an hour
        monkeypatch.setattr("ruskin.parallel.KILL_AFTER_S", 2.0)
        return launch(TrainConfig(model=str(tmp_path / "m.gguf"), data="d", out=str(tmp_path)), [0, 1])
    return go


def test_a_process_that_dies_at_startup_ends_the_run_and_is_named(start_two):
    t = time.monotonic()
    with pytest.raises(RuntimeError, match=r"\(process 1\) failed: exited with code 9"):
        start_two("dies")
    assert time.monotonic() - t < 35


def test_a_crash_after_training_does_not_stop_the_other_process(start_two):
    assert start_two("crashes after") == {"rank": "0"}


@pytest.mark.parametrize("what, exc", [("SIGINT", KeyboardInterrupt), ("SIGINT twice", KeyboardInterrupt), ("SIGTERM", SystemExit)])
def test_a_signal_before_the_first_step_is_no_error(start_two, tmp_path, what, exc):
    def wait(name):
        end = time.monotonic() + 40
        while not all((tmp_path / f"{name}{r}").exists() for r in (0, 1)) and time.monotonic() < end:
            time.sleep(0.05)
        return time.monotonic() < end  # else do not press: it would stop pytest

    def press():
        if wait("up"):
            os.kill(os.getpid(), getattr(signal, what.split()[0]))
        if "twice" in what and wait("saw"):
            os.kill(os.getpid(), signal.SIGINT)

    t = threading.Thread(target=press)
    t.start()
    try:
        with pytest.raises(exc) as e:
            start_two(what)
    finally:
        t.join()
    assert what != "SIGTERM" or e.value.code == 128 + signal.SIGTERM


# ------------------------------------------------------------------------------------------------ options

def test_devices_option(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert parse_devices("all") == [0, 1, 2] and parse_devices("cuda:2, 0") == [2, 0] and parse_devices("") == []
    for bad, msg in (("0,3", "no CUDA device 3"), ("0,0", "twice"), ("0;1", "must be")):
        with pytest.raises(ValueError, match=msg):
            parse_devices(bad)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    for spec in ("all", "0,1"):
        with pytest.raises(ValueError, match="no CUDA GPU is visible"):
            parse_devices(spec)
    for kw, msg in ((dict(prefix_cache_layer=20), "prefix-cache-layer"), (dict(examples=1), "at least one example")):
        with pytest.raises(ValueError, match=msg):
            check_supported(TrainConfig(model="m", data="d", out="o", **kw), 2)


# ------------------------------------------------------------------------------------------------ planner

QWEN4 = ModelFootprint("qwen4exp", 40, 40, 2048, 8192, 256, 8, 512, int(29.8 * GiB), int(16.2 * GiB), int(19.1 * GiB),
                       int(1.58 * GiB), int(0.39 * GiB), int(10.7 * GiB), int(16.2 * GiB / 10240), 2, vocab=248320, shared_dim=512,
                       expert_qtype=23)
T4 = HardwareProfile("Tesla T4", 14.7, 14.6, 31.3, 29.0, 7, 5, False, 36.0, 228.0, 11.4, 1.0, 36.0, cpu_count=4)


@pytest.mark.parametrize("cap", [0.0, 8.0])
@pytest.mark.parametrize("ram", [31.3, 64.0])
def test_plan_two_equal_gpus(cap, ram):
    hw = replace(T4, ram_total_gb=ram, ram_available_gb=ram - 2.3)
    gp = plan_gpus(QWEN4, [hw, hw], max_vram_gb=[cap, cap])
    a, b = gp.plans
    assert gp.shares == [0.5, 0.5] and a == b and not gp.keep
    assert a.expert_tier in ("split", "pinned_ram") and a.ram_overcommit_gb() == 0  # experts once in RAM, activations twice
    assert a.tokens_per_step * 2 == gp.tokens_per_step
    assert gp.est_tok_s > auto_plan(QWEN4, hw, max_vram_gb=cap, tokens_per_step=gp.tokens_per_step).est_tok_s


@pytest.mark.parametrize("preset", ["standard", "fast"])
@pytest.mark.parametrize("tokens", [0, 8192, 16384])
@pytest.mark.parametrize("ram", [12.0, 20.0, 30.0])
def test_plan_never_runs_more_processes_than_fit_in_ram(ram, tokens, preset):
    """Seen on Kaggle: two processes planned at 19.8 GiB held 27.7 GiB of a 30 GiB container and were killed."""
    hw = replace(T4, ram_total_gb=ram, ram_available_gb=ram - 1.7)
    for cap in (0.0, 8.0):
        gp = plan_gpus(QWEN4, [hw, hw], max_vram_gb=[cap, cap], tokens_per_step=tokens, preset=preset)
        alone = auto_plan(QWEN4, hw, max_vram_gb=cap, tokens_per_step=tokens, preset=preset)
        assert gp.ram_overcommit_gb() <= 0.25 or gp.keep == [0] or alone.ram_overcommit_gb() > 0.25
        if not gp.keep and gp.plans[0].act_quant == "bf16":
            held = 2 * 3.65 + 2 * 8.9 * gp.tokens_per_step / 16384  # as measured, with the arena's present size
            assert held < ram - 3
    if ram == 12.0 and tokens == 16384:
        assert gp.keep == [0] or gp.ram_overcommit_gb() > 0.25


@pytest.mark.parametrize("cap, preset, tokens, peak_gb", [(0.0, "standard", 16384, 23.8), (0.0, "fast", 16384, 17.1),
                                                          (8.0, "standard", 4096, 24.1), (8.0, "fast", 8192, 23.7)])
def test_ram_estimate_covers_what_two_processes_were_measured_to_hold(cap, preset, tokens, peak_gb):
    """Peak use of a 30 GiB container (without file cache) on 2x T4."""
    hw = replace(T4, ram_total_gb=30.0, ram_available_gb=28.3)
    gp = plan_gpus(QWEN4, [hw, hw], max_vram_gb=[cap, cap], tokens_per_step=tokens, preset=preset)
    assert 0.95 * peak_gb < gp.plans[0].est_ram_gb < 1.15 * peak_gb


def test_plan_says_when_the_step_is_smaller_than_on_one_gpu():
    def text(ram, **kw):
        hw = replace(T4, ram_total_gb=ram, ram_available_gb=ram - 1.7)
        gp = plan_gpus(QWEN4, [hw, hw], **kw)
        return gp.tokens_per_step, format_gpu_plans(gp, [hw, hw], QWEN4)
    size, out = text(24.0)
    assert size == 6144 and "6144 tokens per step, not 16384 as on one GPU" in out and "2.7x as many updates" in out
    assert "as on one GPU" not in text(64.0)[1] and "as on one GPU" not in text(24.0, tokens_per_step=6144)[1]


def test_plan_unequal_gpus():
    big = HardwareProfile("NVIDIA GeForce RTX 3090", 24.0, 23.5, 64.0, 58.0, 8, 6, True, 71.0, 780.0, 20.0, 3.0, 142.0, cpu_count=16)
    small = replace(T4, ram_total_gb=64.0, ram_available_gb=58.0, cpu_count=16)
    gp = plan_gpus(QWEN4, [small, big])
    assert sum(gp.shares) == pytest.approx(1) and gp.shares[1] > gp.shares[0]
    if not gp.keep:  # both should finish at about the same time
        t = [p.tokens_per_step / p.est_tok_s for p in gp.plans]
        assert max(t) < 1.5 * min(t)
    assert len({p.expert_tier for p in gp.plans} - {"gpu"}) <= 1
    # memory only: the 8 GB half gets fewer slots, not the same plan
    gp = plan_gpus(QWEN4, [small, small], max_vram_gb=[8.0, 14.0])
    assert gp.plans[0].slots < gp.plans[1].slots and all(p.est_vram_gb <= c for p, c in zip(gp.plans, (8.05, 14.05)))


def test_plan_leaves_out_a_gpu_that_slows_the_step_down():
    fast = HardwareProfile("NVIDIA H100", 80.0, 79.0, 64.0, 58.0, 9, 0, False, 989.0, 2800.0, 46.0, 3.0, 989.0, cpu_count=16)
    slow = replace(T4, ram_total_gb=64.0, ram_available_gb=58.0, pcie_gbs=1.0, cpu_count=16)
    gp = plan_gpus(QWEN4, [slow, fast])
    assert gp.keep == [1] and gp.keep_tok_s > 1.1 * gp.est_tok_s
    assert plan_gpus(QWEN4, [slow, fast], tokens_per_step=8192).keep == [1]
    assert "without the rest" in format_gpu_plans(gp, [slow, fast], QWEN4)


# ------------------------------------------------------------------------------------------------ whole runs, two processes on one GPU

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("dp")
    rng = random.Random(0)
    with open(d / "d.jsonl", "w") as f:
        for i in range(80):
            text = "".join(rng.choice("abcdef ") for _ in range(rng.randint(5, 60)))
            f.write(json.dumps({"prompt": "q" * rng.randint(3, 20) + str(i), "completion": text}) + "\n")
    return _make_synthetic_qwen35moe_gguf(d / "tiny.gguf", n_layers=4, E=16, byte_tokens=True), d / "d.jsonl"


def _train(tiny, out, *args, env=None, ok=True):
    model, data = tiny
    # The same plan for all runs, whatever RAM is free now (the merge gate caps pytest at 14 GB): else two processes would
    # round the activations (int4), or the run would fall back to one GPU.
    cmd = [sys.executable, "-m", "ruskin", "train", "--act-quant", "bf16", "--no-recompute-mids", "--max-ram-gb", "12", "--model", model, "--data", data, "--out", out, "--examples", "16", "--warmup", "1",
           "--lr", "1e-3", "--eval-every", "2", "--eval-n", "7", "--max-vram-gb", "3", "--ckpt-every", "2", "--max-len", "128", *args]
    r = subprocess.run([str(c) for c in cmd], env=os.environ | {"PYTHONPATH": str(ROOT), "RUSKIN_SHARE_GPU": "1", "RUSKIN_DISK_PROBE": "0"}
                       | (env or {}), capture_output=True, text=True, timeout=900)
    text = r.stdout + r.stderr + "".join(p.read_text() for p in Path(out).glob("gpu*.log"))
    assert (r.returncode == 0) == ok, text[-6000:]
    if not ok:
        return text
    rows = [json.loads(x) for x in (Path(out) / "log.jsonl").read_text().splitlines()]
    from ruskin.export import load_adapter_weights
    return [x for x in rows if "loss" in x], [x for x in rows if "eval_loss" in x], load_adapter_weights(out), text


def _gap(a: dict, b: dict, base: dict) -> float:
    """How far two adapters are apart, relative to how far training moved them."""
    assert a.keys() == b.keys()
    d = sum(float((a[k] - b[k]).double().square().sum()) for k in a)
    return (d / sum(float((a[k] - base[k]).double().square().sum()) for k in a)) ** 0.5


# Runs in every process of a run, before ruskin starts: fail or slow down on purpose, or force the "split" tier.
_PATCH = """
import os, sys
what = os.environ.get("DP_TEST", "")
if what and "-m" in sys.orig_argv:
    import torch, ruskin.trainer as T
    from dataclasses import replace
    step0, plan0, n = T.layer_major_step, T.plan_gpus, [0]
    def me():
        return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    def step(*a, **k):
        r = step0(*a, **k)
        n[0] += 1
        if n[0] == 3 and me() == 1:
            if what == "oom":
                raise torch.OutOfMemoryError("CUDA out of memory. (injected)")
            if what == "bug":
                raise ValueError("injected bug")
        return r
    def plan(*a, **k):
        gp = plan0(*a, **k)
        gp.plans = [replace(p, expert_tier="split", slots=40) for p in gp.plans]
        return gp
    if what in ("oom", "bug"):
        T.layer_major_step = step
    if what == "split":
        T.plan_gpus = plan
"""


@pytest.fixture(scope="module")
def patch_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("patch")
    (d / "sitecustomize.py").write_text(_PATCH)
    return lambda what: {"DP_TEST": what, "PYTHONPATH": f"{d}{os.pathsep}{ROOT}"}


@pytest.fixture(scope="module")
def reference(tiny, tmp_path_factory):
    """One GPU: the run to compare with, the same with other microbatches (rounding noise), and the untrained adapter's stand-in."""
    d = tmp_path_factory.mktemp("ref")
    one = _train(tiny, d / "one", "--steps", "6")
    noise = _train(tiny, d / "noise", "--steps", "6", "--tokens-per-micro", "256")
    start = _train(tiny, d / "start", "--steps", "6", "--lr", "1e-12")[2]
    return one, noise, start


def _assert_same_training(got, reference):
    (log, ev, ad, _), (log_n, ev_n, ad_n, _), start = reference
    gap, noise = _gap(got[2], ad, start), _gap(ad_n, ad, start)
    print(f"adapter gap {gap:.2e}, of repacked microbatches on one GPU {noise:.2e}")
    assert [r["step"] for r in got[0]] == [r["step"] for r in log] and [r["tokens"] for r in got[0]] == [r["tokens"] for r in log]
    assert gap < 3 * noise + 1e-6
    d = max(abs(a["loss"] - b["loss"]) for a, b in zip(got[0], log))
    dn = max(abs(a["loss"] - b["loss"]) for a, b in zip(log_n, log))
    e = max(abs(a["eval_loss"] - b["eval_loss"]) for a, b in zip(got[1], ev))
    en = max(abs(a["eval_loss"] - b["eval_loss"]) for a, b in zip(ev_n, ev))
    print(f"loss gap {d:.2e} (noise {dn:.2e}), eval {e:.2e} (noise {en:.2e})")
    assert d <= 3 * dn + 1e-6 and e <= 3 * en + 1e-6


@pytest.mark.gpu
def test_two_processes_train_like_one(tiny, reference, tmp_path):
    got = _train(tiny, tmp_path / "two", "--steps", "6", "--devices", DEVS)
    _assert_same_training(got, reference)
    assert all(len(r["gpus"]) == 2 and min(g["tokens"] for g in r["gpus"]) > 0 for r in got[0])
    assert "LoRA weights differ" not in got[3]
    assert not (tmp_path / "two" / "gpu0.log").exists() and (tmp_path / "two" / "gpu1.log").exists()


@pytest.mark.gpu
def test_shared_pool_run_trains_like_one(tiny, reference, patch_env, tmp_path):
    got = _train(tiny, tmp_path / "split", "--steps", "6", "--devices", DEVS, env=patch_env("split"))
    assert "shared host pool: experts" in got[3]
    _assert_same_training(got, reference)


@pytest.mark.gpu
def test_oom_on_one_gpu_repeats_the_step_on_all(tiny, reference, patch_env, tmp_path):
    got = _train(tiny, tmp_path / "oom", "--steps", "6", "--devices", DEVS, env=patch_env("oom"))
    assert "repeating the step" in got[3]
    _assert_same_training(got, reference)


@pytest.mark.gpu
def test_too_little_ram_for_two_processes_trains_on_one_gpu(tiny, reference, tmp_path):
    got = _train(tiny, tmp_path / "fewer", "--steps", "6", "--devices", DEVS, "--max-ram-gb", "6")
    assert "note: training on cuda:0 only: 2 processes need" in got[3] and "--max-ram-gb sets it" in got[3]
    assert not any("gpus" in r for r in got[0])
    _assert_same_training(got, reference)


@pytest.mark.gpu
def test_error_on_one_gpu_stops_the_run_with_its_cause(tiny, patch_env, tmp_path):
    text = _train(tiny, tmp_path / "bug", "--steps", "6", "--devices", DEVS, env=patch_env("bug"), ok=False)
    assert "injected bug" in text and "process 1" in text


@pytest.mark.gpu
@pytest.mark.parametrize("first, then", [((), ("--devices", DEVS)), (("--devices", "0,0"), ())])
def test_resume_with_another_number_of_gpus(tiny, reference, tmp_path, first, then):
    out = tmp_path / "r"
    out.mkdir()
    (out / "STOP").touch()  # stops after its first step, with a checkpoint
    assert len(_train(tiny, out, "--steps", "6", *first)[0]) == 1 and not (out / "STOP").exists()
    _assert_same_training(_train(tiny, out, "--steps", "6", "--resume", *then), reference)


@pytest.mark.gpu
@pytest.mark.parametrize("devices", [(), ("--devices", DEVS)])
def test_the_last_step_is_evaluated(tiny, tmp_path, devices):
    evals = _train(tiny, tmp_path / "r", "--steps", "3", *devices)[1]  # --eval-every 2
    assert [e["step"] for e in evals] == [0, 2, 3]


@pytest.mark.gpu
def test_expert_lora_with_two_processes(tiny, tmp_path):
    """Both choose the same experts, and --resume only reads that choice: another process may be reading the file."""
    out = tmp_path / "x"
    out.mkdir()
    (out / "STOP").touch()
    args = ("--steps", "6", "--expert-lora-k", "2", "--devices", DEVS)
    assert len(_train(tiny, out, *args)[0]) == 1
    sel = out / "expert_lora.json"
    os.utime(sel, ns=(1, 1))
    got = _train(tiny, out, *args, "--resume")
    assert sel.stat().st_mtime_ns == 1 and len(got[0]) == 6
    assert got[1][-1]["eval_loss"] < got[1][0]["eval_loss"] and "weights differ" not in got[3]


@pytest.mark.gpu
def test_row_selection_with_two_processes(tiny, tmp_path):
    """"top" picks rows without a random draw, so two processes must back-propagate the same rows as one, "sample" half of them."""
    sel = ("--steps", "6", "--sel-bp", "0.5", "--sel-mode")
    one = _train(tiny, tmp_path / "one", *sel, "top")
    noise = _train(tiny, tmp_path / "noise", *sel, "top", "--tokens-per-micro", "256")
    start = _train(tiny, tmp_path / "start", *sel, "top", "--lr", "1e-12")[2]
    _assert_same_training(_train(tiny, tmp_path / "two", *sel, "top", "--devices", DEVS), (one, noise, start))
    got = _train(tiny, tmp_path / "sample", *sel, "sample", "--devices", DEVS)
    assert got[1][-1]["eval_loss"] < got[1][0]["eval_loss"]


_POOL = """
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[3])
from ruskin.gguf_file import GGUFModel
from ruskin.parallel import Comm
from ruskin.runtime.shared_pool import SharedExperts
rank, tmp = int(sys.argv[1]), sys.argv[2]
torch.distributed.init_process_group("gloo", init_method=f"file://{tmp}/r", rank=rank, world_size=2)
c = Comm(rank, 2)
g = GGUFModel(f"{tmp}/m.gguf")
p = SharedExperts(g, range(4), 3, c, threads=2)
for l in range(4):  # each process filled half of the layers and sees all
    for proj in ("gate", "up", "down"):
        sl = g.expert_slices(l, proj)[0]
        addr, per = p.source(l, proj)
        for e in range(3, 16):
            o = addr + e * per - p.ptr
            assert np.array_equal(p.buf[o:o + per], sl[e]), (l, proj, e)
c.exchange()
if c.main:
    p.buf[0] ^= 255
c.exchange()
seen = c.gather(int(p.buf[0]))
assert seen[0] == seen[1]  # one copy, not two
p.close()
torch.distributed.destroy_process_group()
"""


def test_expert_pool_is_shared_between_processes(tmp_path):
    from test_core import _write_merged_moe_gguf
    _write_merged_moe_gguf(tmp_path / "m.gguf", 4, 16, seed=5)
    env = dict(os.environ, PYTHONPATH=str(ROOT), GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    ps = [subprocess.Popen([sys.executable, "-c", _POOL, str(r), str(tmp_path), str(ROOT / "tests")], env=env, stderr=subprocess.PIPE,
                           text=True) for r in range(2)]
    try:
        errs = [p.communicate(timeout=180)[1] for p in ps]
    finally:
        for p in ps:
            p.kill()
    assert [p.returncode for p in ps] == [0, 0], "\n".join(errs)


@pytest.mark.gpu
def test_first_gradients_match(tiny, tmp_path):
    """At equal weights, the summed gradients differ from one GPU's by no more than other microbatches on one GPU do."""
    d = tmp_path / "p"
    d.mkdir()
    (d / "sitecustomize.py").write_text(
        "import os, sys\n"
        "if '-m' in sys.orig_argv:\n"
        "    import torch, ruskin.trainer as T\n"
        "    opt0 = torch.optim.AdamW.step\n"
        "    def step(self, *a, **k):\n"
        "        f = os.environ['GRADS'] + str(os.getpid())\n"
        "        if not os.path.exists(f):\n"
        "            torch.save([None if p.grad is None else p.grad.cpu() for g in self.param_groups for p in g['params']], f)\n"
        "        return opt0(self, *a, **k)\n"
        "    torch.optim.AdamW.step = step\n")
    grads, norm = {}, {}
    for name, args in (("one", ()), ("noise", ("--tokens-per-micro", "256")), ("two", ("--devices", DEVS))):
        env = {"GRADS": str(tmp_path / f"{name}-"), "PYTHONPATH": f"{d}{os.pathsep}{ROOT}"}
        norm[name] = _train(tiny, tmp_path / name, "--steps", "1", "--no-opt-cpu", *args, env=env)[0][0]["grad_norm"]
        grads[name] = [torch.load(f) for f in sorted(tmp_path.glob(f"{name}-*"))]
    assert [len(grads[k]) for k in ("one", "noise", "two")] == [1, 1, 2]
    a, b = grads["two"]
    assert all(torch.equal(x, y) for x, y in zip(a, b) if x is not None)  # every process updates with the same bits

    def rel(x, y):
        assert [g is None for g in x] == [g is None for g in y]
        pairs = [(p.double(), q.double()) for p, q in zip(x, y) if p is not None]
        return (sum(float((p - q).square().sum()) for p, q in pairs) / sum(float(q.square().sum()) for _, q in pairs)) ** 0.5

    got, noise = rel(a, grads["one"][0]), rel(grads["noise"][0], grads["one"][0])
    print(f"gradient gap {got:.2e}, of repacked microbatches on one GPU {noise:.2e}")
    assert got <= 3 * noise + 1e-6 and noise < 0.05
    # the gradients above were clipped, which would hide a wrong scale
    assert abs(norm["two"] / norm["one"] - 1) <= 3 * noise + 1e-6
