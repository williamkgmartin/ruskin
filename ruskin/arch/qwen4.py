"""Qwen4-35B-A3B (``qwen4exp``) modules for ruskin: hyper-connections, PLE n-gram layers, QSA sparse attention, and decoder block."""
from __future__ import annotations

import math
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import ggml
from .._env import env_bool, env_int
from ..gguf_file import GGUFModel
from ..runtime.packed import seqs_of
from ..runtime.pinned import copy_to_pinned
from ..kernels.hc_triton import (
    GroupedRMSNormFn,
    HCCombineFn,
    HCGateMixFn,
    ResidualGroupedRMSNormFn,
    _cfg as _hc_cfg,
    _group_rms_bwd,
    _group_rms_fwd,
    _hc_gate_mix_bwd_raw,
)
from ..kernels import f16 as f16_mod
from ..kernels.act_quant import pack_act, unpack_act
from .layers import (
    GatedDeltaNet,
    LoRALinear,
    MoE,
    QLinear,
    QWeight,
    _fp32_split_k,
    _QLinearBypassFn,
    apply_rope,
    rms_norm,
    rope_cos_sin,
)

HC_TRITON = env_bool("HC_TRITON", True)
HC_TAPE = env_bool("HC_TAPE", True)  # keep the mix's small results for the backward instead of recomputing them
PLE_CACHE_MB = env_int("PLE_CACHE_MB", 192)


def group_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int) -> torch.Tensor:
    if HC_TRITON and x.is_cuda and x.shape[-1] // num_groups <= 4096:
        return GroupedRMSNormFn.apply(x, weight, eps, num_groups)
    xf = x.float().unflatten(-1, (num_groups, -1))
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf.flatten(-2) * weight.float()).to(x.dtype)


class _Packed:
    """An fp8 activation on its way to or from host RAM."""

    def __init__(self, q, s):
        self.parts = (q, s)

    def to(self, device, non_blocking=False):
        return _Packed(*(a.to(device, non_blocking=non_blocking) for a in self.parts))


def _tape_store(x, arena, fmt: str):
    """The tape's wide tensors (mix output, mixer output): ``fmt`` "bf16" keeps the backward exact, "fp8" halves them."""
    if fmt == "bf16":
        return copy_to_pinned(x, arena)
    return _Packed(*(copy_to_pinned(a, arena) for a in pack_act(x, fmt)))


def _tape_load(x, dtype):
    return unpack_act(x.parts, "fp8", dtype) if isinstance(x, _Packed) else x


def _tensors(xs) -> list:
    return [a for x in xs for a in (x.parts if isinstance(x, _Packed) else (x,))]


class _HCMixFn(torch.autograd.Function):
    """``(r, x, s)`` of ``GatedResidual.mix_residual`` as one node, the same operations in the same order. ``tape`` holds
    ``(rms, lora, s, x)`` from an earlier run on this ``r``: only the gate is then rebuilt, for the backward."""

    @staticmethod
    def up(hc, lora):
        with _fp32_split_k():
            return F.linear(F.silu(lora / hc.hc_count), hc.up.qw.get(lora.dtype))

    @staticmethod
    def run(hc, r):
        G, W = hc.hc_count, r.shape[-1]
        rn, rms = torch.empty_like(r), torch.empty(r.shape[0] * G, device=r.device, dtype=torch.float32)
        block, nw = _hc_cfg(W // G)
        if r.shape[0]:
            _group_rms_fwd[(r.shape[0] * G,)](r, hc.hc_norm, rn, rms, W // G, G, hc.eps, BLOCK=block, num_warps=nw)
        with _fp32_split_k():
            di = F.linear(rn, hc.down_inject.qw.get(r.dtype))
        lora, s = di[:, : hc.lowrank].contiguous(), di[:, hc.lowrank : hc.lowrank + G].contiguous()
        gate = _HCMixFn.up(hc, lora)
        x = HCGateMixFn.apply(rn, gate, G)
        return rms, lora, s, x, gate

    @staticmethod
    def forward(ctx, r, hc, tape):
        ctx.set_materialize_grads(False)
        rc = r.reshape(-1, r.shape[-1]).contiguous()
        with torch.no_grad():
            rms, lora, s, x, gate = (*tape, None) if tape is not None else _HCMixFn.run(hc, rc)
        # the gate is as wide as the stream: for a big batch rebuild it in the backward rather than hold it
        ctx.save_for_backward(rc, rms, lora, gate if rc.shape[0] <= 8192 else None)
        ctx.hc, ctx.shape = hc, r.shape
        return r.view_as(r), x.view(*r.shape[:-1], x.shape[-1]), s.view(*r.shape[:-1], s.shape[-1])

    @staticmethod
    def backward(ctx, gr, gx, gs):
        if gx is None and gs is None:
            return gr, None, None
        hc, (r, rms, lora, gate) = ctx.hc, ctx.saved_tensors
        G, W, n = hc.hc_count, r.shape[-1], r.shape[0]
        block, nw = _hc_cfg(W // G)
        dlora = torch.zeros_like(lora)
        drn = torch.empty_like(r)
        if gx is None:
            drn.zero_()
        elif n:
            gate = _HCMixFn.up(hc, lora) if gate is None else gate
            dgate = torch.empty_like(gate)
            _hc_gate_mix_bwd_raw[(n,)](r, hc.hc_norm, rms, gate, gx.reshape(n, W // G).contiguous(), drn, dgate, W // G, G,
                                       BLOCK=block, num_warps=nw)
            del gate
            with _fp32_split_k():
                dz = dgate @ hc.up.qw.get(dgate.dtype)
            del dgate
            dlora = torch.ops.aten.silu_backward(dz, lora / G) / G
        ds = torch.zeros(n, G, dtype=r.dtype, device=r.device) if gs is None else gs.reshape(n, G)
        if n:
            with _fp32_split_k():
                W_di = hc.down_inject.qw.get(r.dtype)
                drn.addmm_(torch.cat([dlora, ds], 1), W_di[: hc.lowrank + G])
        into, hc.grad_into = hc.grad_into, None
        dx = torch.empty_like(r) if into is None else into.view(r.shape)
        if n:
            acc = gr is not None
            _group_rms_bwd[(n * G,)](r, hc.hc_norm, gr.reshape(n, W).contiguous() if acc else drn, drn, dx, W // G, G, hc.eps,
                                     BLOCK=block, ACC=acc, num_warps=nw)
        return dx.view(ctx.shape), None, None


class GatedResidual(nn.Module):
    """Hyper-connection mix & combine over ``hc_count`` packed residual streams."""

    def __init__(self, g: GGUFModel, prefix: str, *, use_combine: bool = True, device="cuda"):
        super().__init__()
        c = g.config
        self.hc_count = c.hc_count
        self.hidden = c.hidden
        self.lowrank = c.hc_lowrank
        self.eps = c.eps
        self.use_combine = use_combine
        self.register_buffer("hc_norm", g.dequant(f"{prefix}_norm", torch.float32, device).reshape(-1), persistent=False)
        if use_combine:
            if g.has(f"{prefix}_down_inject"):
                self.down_inject = QLinear(QWeight.load(g, f"{prefix}_down_inject", device))
                self.down = self.inject = None
            else:
                self.down_inject = None
                self.down = QLinear(QWeight.load(g, f"{prefix}_down", device))
                self.inject = QLinear(QWeight.load(g, f"{prefix}_inject", device))
        else:
            self.down_inject = self.inject = None
            self.down = QLinear(QWeight.load(g, f"{prefix}_down", device))
        self.up = QLinear(QWeight.load(g, f"{prefix}_up", device))
        # One training step's (rms, lora, s, x) per micro-batch, in call order: "record" appends, "replay" consumes.
        self.tape: list = []
        self.tape_mode, self.tape_arena, self.tape_fmt = None, None, "bf16"
        self.grad_into: torch.Tensor | None = None  # memory for the next taped backward's gradient of r (one use)

    def mix_residual(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(r, *mix(r))``: use the returned ``r`` for ``combine`` so that both gradients of ``r`` meet in one kernel."""
        if self.tape_mode is not None and self._fused(r):
            if self.tape_mode == "replay" and self.tape:
                rows = r.shape[:-1].numel()
                t = [a.to(r.device, non_blocking=True) for a in self.tape.pop(0)]
                t[3] = _tape_load(t[3], r.dtype)
                assert t[3].shape[0] == rows, f"hyper-connection tape has {t[3].shape[0]} rows, the backward {rows}"
                return _HCMixFn.apply(r, self, t)
            if self.tape_mode == "record":
                rms, lora, s, x, _ = _HCMixFn.run(self, r.reshape(-1, r.shape[-1]).contiguous())
                self.tape.append((*(copy_to_pinned(a, self.tape_arena) for a in (rms, lora, s)),
                                  _tape_store(x, self.tape_arena, self.tape_fmt)))
                return r, x.view(*r.shape[:-1], -1), s.view(*r.shape[:-1], -1)
        if HC_TRITON and r.is_cuda and self.hidden <= 4096:
            r, rn = ResidualGroupedRMSNormFn.apply(r, self.hc_norm, self.eps, self.hc_count)
            return r, *self._mix(rn)
        return r, *self.mix(r)

    @property
    def can_tape(self) -> bool:
        """Whether ``mix_residual`` runs as the one fused node that the tape can record."""
        return HC_TRITON and self.hidden <= 4096 and self.down_inject is not None and not f16_mod.ENABLED

    def _fused(self, r: torch.Tensor) -> bool:
        return self.can_tape and r.is_cuda and r.numel() > 0

    def mix(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._mix(group_rms_norm(r, self.hc_norm, self.eps, self.hc_count))

    def _mix(self, rn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_combine:
            if self.down_inject is not None:
                if HC_TRITON and rn.is_cuda and self.hidden <= 4096 and not f16_mod.ENABLED:
                    rn, di = _QLinearBypassFn.apply(rn, self.down_inject.qw)  # HCGateMixFn.backward's d rn is fresh
                else:
                    di = self.down_inject(rn)
                lora, s = di[..., : self.lowrank], di[..., self.lowrank : self.lowrank + self.hc_count]
            else:
                lora, s = self.down(rn), self.inject(rn)
        else:
            lora, s = self.down(rn), None
        gate = self.up(F.silu(lora / self.hc_count))
        if HC_TRITON and rn.is_cuda and self.hidden <= 4096:
            x = HCGateMixFn.apply(rn, gate, self.hc_count)
        else:
            x = (torch.sigmoid(gate) * rn).unflatten(-1, (self.hc_count, self.hidden)).mean(dim=-2)
        return x, s

    def combine(self, r: torch.Tensor, y: torch.Tensor, s: torch.Tensor, into: torch.Tensor | None = None) -> torch.Tensor:
        """``into``: memory the result may be written to (a hint; not under autograd)."""
        if HC_TRITON and r.is_cuda and self.hidden <= 4096:
            return HCCombineFn.apply(r, y, s, self.hc_count, self.tape_mode == "replay", None if torch.is_grad_enabled() else into)
        scale = 2.0 * torch.sigmoid(s.float() / self.hc_count)
        return r + (scale.unsqueeze(-1) * y.float().unsqueeze(-2)).flatten(-2).to(r.dtype)


def ple_hash_rows(
    ids: torch.Tensor,
    multipliers: tuple[int, ...] | list[int],
    head_sizes: tuple[int, ...] | list[int],
    head_offsets: tuple[int, ...] | list[int],
    eos_id: int,
    starts: np.ndarray | None = None,
) -> torch.Tensor:
    """``starts``: first column of every example when ``ids`` is one packed row."""
    ids_np = ids.detach().cpu().numpy().astype(np.int64, copy=False)
    B, T = ids_np.shape
    prev1 = np.empty_like(ids_np)
    prev1[:, 0] = eos_id
    if T > 1:
        prev1[:, 1:] = ids_np[:, :-1]
    prev2 = np.empty_like(ids_np)
    prev2[:, :2] = eos_id
    if T > 2:
        prev2[:, 2:] = ids_np[:, :-2]
    if starts is not None:
        prev1[0, starts] = eos_id  # which also clears prev2 there, below
        nxt = starts + 1
        prev2[0, nxt[nxt < T]] = eos_id
    prev2 = np.where(prev1 == eos_id, np.int64(eos_id), prev2)

    m0, m1, m2 = np.int64(multipliers[0]), np.int64(multipliers[1]), np.int64(multipliers[2])
    with np.errstate(over="ignore"):
        bigram = (ids_np * m0) ^ (prev1 * m1)
        trigram = bigram ^ (prev2 * m2)

    heads = len(head_sizes)
    half = heads // 2
    rows = np.empty((B, T, heads), dtype=np.int64)
    for h in range(heads):
        val = bigram if h < half else trigram
        sz = np.int64(head_sizes[h])
        rows[:, :, h] = np.mod(val, sz) + np.int64(head_offsets[h])
    return torch.from_numpy(rows)


PLE_PRELOAD = env_bool("PLE_PRELOAD", True)
PLE_PREFETCH = env_bool("PLE_PREFETCH", True)


def _load_private(path, off: int, nbytes: int, on_done, chunk: int = 16 << 20, workers: int = 6) -> None:
    """Copy a file range into private memory on daemon threads and call ``on_done(uint8 array)`` once all of it is there.
    Each chunk's page-cache copy is dropped after it is read. Best effort: on an error ``on_done`` is never called."""
    dst = np.empty(nbytes, dtype=np.uint8)
    todo = iter(range(0, nbytes, chunk))
    lock = threading.Lock()
    left = [-(-nbytes // chunk)]

    def _run() -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            while True:
                with lock:
                    a = next(todo, None)
                if a is None:
                    return
                view = memoryview(dst)[a:min(a + chunk, nbytes)]
                n = 0
                while n < len(view):  # preadv drops the GIL
                    got = os.preadv(fd, [view[n:]], off + a + n)
                    if got <= 0:
                        return
                    n += got
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, off + a, n, os.POSIX_FADV_DONTNEED)
                with lock:
                    left[0] -= 1
                    last = left[0] == 0
                if last:
                    on_done(dst)
        except OSError:
            return
        finally:
            os.close(fd)

    for i in range(workers):
        threading.Thread(target=_run, name=f"ple-load-{i}", daemon=True).start()


def _mem_available() -> int:
    try:
        with open("/proc/meminfo") as f:
            return next(int(ln.split()[1]) << 10 for ln in f if ln.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return 0


def _read_sorted_rows(path, base: int, rb: int, rows: np.ndarray, stop, span: int = 8 << 20, gap: int = 128 << 10,
                      workers: int = 4) -> np.ndarray | None:
    """Bytes of the sorted table rows ``rows``, read in file order: rows less than ``gap`` apart share one read of at
    most ``span`` bytes. None on an I/O error or once ``stop`` is set."""
    out = np.empty((rows.size, rb), dtype=np.uint8)
    off = rows * rb
    cut = [0]
    near = np.flatnonzero(np.diff(off) > gap) + 1
    for a, b in zip([0, *near.tolist()], [*near.tolist(), rows.size]):
        while a < b:
            a = min(b, max(a + 1, int(np.searchsorted(off, off[a] + span - rb))))
            cut.append(a)
    todo, lock, failed = iter(range(len(cut) - 1)), threading.Lock(), threading.Event()

    def _run() -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            failed.set()
            return
        buf = np.empty(span + gap + rb, dtype=np.uint8)
        try:
            while not (stop.is_set() or failed.is_set()):
                with lock:
                    i = next(todo, None)
                if i is None:
                    return
                a, b = cut[i], cut[i + 1]
                lo, n = int(off[a]), int(off[b - 1] - off[a]) + rb
                got = 0
                while got < n:  # preadv drops the GIL
                    r = os.preadv(fd, [memoryview(buf)[got:n]], base + lo + got)
                    if r <= 0:
                        failed.set()
                        return
                    got += r
                src = torch.from_numpy(buf[:n]).unfold(0, rb, 1)  # row at any byte offset
                torch.index_select(src, 0, torch.from_numpy(off[a:b] - lo), out=torch.from_numpy(out[a:b]))
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, base + lo, n, os.POSIX_FADV_DONTNEED)
        except OSError:
            failed.set()
        finally:
            os.close(fd)

    ts = [threading.Thread(target=_run, name=f"ple-rows-{i}", daemon=True) for i in range(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return None if failed.is_set() or stop.is_set() else out


class PLETable:
    """Quantized PLE table (``per_layer_token_embd.weight``): bounded RAM cache or full RAM-resident mode."""

    keep_pages = False  # set when the experts do not live in the page cache: leave rows read once to the kernel's LRU

    def __init__(self, g: GGUFModel, cache_mb: int | None = None, ram_resident: bool = False):
        ref = g.ref("per_layer_token_embd")
        self.qtype = ref.qtype
        self.k = ref.k
        self.rb = ggml.row_bytes(self.qtype, self.k)
        self.multipliers = g.config.ple_multipliers
        self.head_sizes = g.config.ple_head_vocab_sizes
        self.head_offsets = g.config.ple_head_offsets
        self.eos_id = g.config.ple_eos_token_id
        t = g.tensors["per_layer_token_embd.weight"]
        self._path = g.tensor_path["per_layer_token_embd.weight"]
        self._base_off = int(t.data_offset)
        self._nbytes = int(t.data.nbytes)
        self._ram_view: np.ndarray | None = None
        self._fd = -1
        self._pool = None
        self._bg = None
        self._ready: dict[int, tuple] = {}
        self._next: list | None = None  # token ids of the following step (see hint_next)
        self._warmed = False  # the page cache holds rows read ahead for the following step
        self._lock = threading.Lock()
        self._held: tuple | None = None  # (sorted row ids, their bytes) once ``preload`` is done
        self._stop = threading.Event()
        self._preloader: threading.Thread | None = None
        self._mask = np.int64(0)
        self._tags = None
        self._cache = None
        self.cache_hits = 0
        self.cache_misses = 0
        if ram_resident:
            self._fd = os.open(self._path, os.O_RDONLY)  # for read-ahead hints
            self._ram_view = g.raw_bytes(ref).reshape(-1, self.rb)
            self._private = False
            if PLE_PRELOAD and _mem_available() > self._nbytes + (2 << 30):
                # A private copy, as the plan budgets. Page-cache pages are not resident memory: other files' reads (the
                # experts, another process) evict them, and hashed lookups then fault them back one 4 KiB disk read at a
                # time, for the rest of the run. Lookups use the mapped file until the copy is complete.
                me = weakref.ref(self)

                def _swap(buf):
                    t = me()
                    if t is not None:
                        t._ram_view, t._private = buf.reshape(-1, t.rb), True
                _load_private(self._path, self._base_off, self._nbytes, _swap)
            return

        self._fd = os.open(self._path, os.O_RDONLY)
        try:
            os.posix_fadvise(self._fd, self._base_off, self._nbytes, os.POSIX_FADV_RANDOM)
            os.posix_fadvise(self._fd, self._base_off, self._nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        mb = PLE_CACHE_MB if cache_mb is None else int(cache_mb)
        if mb > 0:
            raw_slots = max(1024, (mb * (1 << 20)) // (self.rb + 8))
            n_slots = 1 << (raw_slots.bit_length() - 1)
            self._mask = np.int64(n_slots - 1)
            self._tags = np.full(n_slots, -1, dtype=np.int64)
            self._cache = np.empty((n_slots, self.rb), dtype=np.uint8)
        self._pool = ThreadPoolExecutor(max_workers=4)

    def close(self) -> None:
        if getattr(self, "_stop", None) is not None:
            self._stop.set()
        self._held = None
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if getattr(self, "_bg", None) is not None:
            self._bg.shutdown(wait=True)  # its reads use the fd closed below
            self._bg = None
        self._ready = {}
        if getattr(self, "_fd", -1) >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __del__(self) -> None:
        self.close()

    def _pread_rows(self, row_ids: np.ndarray, out: np.ndarray) -> None:
        fd, base, rb = self._fd, self._base_off, self.rb
        n = int(row_ids.size)
        if n == 0:
            return
        # Rows are scattered: without the read-ahead each one is a 4 KiB read at the pool's queue depth of 4.
        self._read_ahead(row_ids)

        def _chunk(lo: int, hi: int) -> None:
            for i in range(lo, hi):
                out[i] = np.frombuffer(os.pread(fd, rb, base + int(row_ids[i]) * rb), dtype=np.uint8)

        if n >= 256 and self._pool is not None:
            step = (n + 3) // 4
            futs = [self._pool.submit(_chunk, lo, min(lo + step, n)) for lo in range(0, n, step)]
            for f in futs:
                f.result()
        else:
            _chunk(0, n)

    def _drop_pages(self) -> None:
        """Hand the table's page cache back to the experts (bounded-cache mode only)."""
        if self._ram_view is None and not self.keep_pages:
            try:
                os.posix_fadvise(self._fd, self._base_off, self._nbytes, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def preload(self, ids_list: list, max_bytes: int) -> None:
        """Collect, on background threads, the table rows of these token sequences (in order, until ``max_bytes``) into
        one compact sorted array. A step looks up tens of thousands of hashed rows, each its own 4 KiB random read; all
        rows of a dataset together are one sequential pass over the file, and a small part of it to hold. Lookups use
        the disk path until the pass is done, and for rows outside it."""
        if self._ram_view is not None or not ids_list:
            return
        me, stop = weakref.ref(self), self._stop
        args = (self.multipliers, self.head_sizes, self.head_offsets, self.eos_id)
        path, base, rb = self._path, self._base_off, self.rb

        def _run() -> None:
            rows, i, chunk = np.empty(0, dtype=np.int64), 0, 1 << 18
            while i < len(ids_list) and not stop.is_set():
                part, n, i0 = [], 0, i
                while i < len(ids_list) and n < chunk:
                    if len(ids_list[i]):
                        part.append(torch.as_tensor(ids_list[i]).view(-1))
                        n += part[-1].numel()
                    i += 1
                if not part:
                    break
                starts = np.cumsum([0] + [p.numel() for p in part[:-1]])
                more = np.union1d(rows, ple_hash_rows(torch.cat(part)[None], *args, starts=starts).numpy().reshape(-1))
                if more.size * (rb + 8) > max_bytes:
                    if len(part) == 1:
                        break
                    i, chunk = i0, min(chunk, n) // 2
                    continue
                rows = more
            data = _read_sorted_rows(path, base, rb, rows, stop) if rows.size else None
            t = me()
            if data is not None and t is not None:
                t._held = (rows, torch.from_numpy(data))

        self._preloader = threading.Thread(target=_run, name="ple-preload", daemon=True)
        self._preloader.start()

    def _held_at(self, uniq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(is ``uniq[i]`` preloaded, its position there)."""
        rows = self._held[0]
        at = np.minimum(np.searchsorted(rows, uniq), rows.size - 1)
        return rows[at] == uniq, at

    def hint_next(self, ids_list: list | None) -> None:
        """Token id sequences of the step after the coming one. The next ``prefetch`` starts reading their rows into the
        page cache once its own are gathered, so the disk works during the step instead of ahead of the PLE layer. Only
        a hint: rows it misses (or a wrong guess) are read when gathered."""
        self._next = ids_list

    def _warm(self, ids_list: list) -> None:
        with self._lock:
            self._drop_pages()
            self._warmed = bool(ids_list)
            if not ids_list or (self._ram_view is not None and self._private):
                return
            rows = np.unique(np.concatenate([
                ple_hash_rows(torch.as_tensor(i).view(1, -1), self.multipliers, self.head_sizes, self.head_offsets,
                              self.eos_id).numpy().reshape(-1)
                for i in ids_list if len(i)
            ]))
            if self._held is not None:
                rows = rows[~self._held_at(rows)[0]]
            if self._cache is not None:
                rows = rows[self._tags[rows & self._mask] != rows]
            self._read_ahead(rows)

    def _read_ahead(self, rows: np.ndarray) -> None:
        """Queue reads of every page holding ``rows`` (sorted) at once: evicted pages would otherwise be faulted in one
        4 KiB synchronous read at a time. Costs one cheap syscall per run of pages if they are resident."""
        if not rows.size:
            return
        a = self._base_off + rows.astype(np.int64) * self.rb
        pages = np.unique(np.concatenate([a >> 12, (a + self.rb - 1) >> 12]))
        cut = np.flatnonzero(np.diff(pages) != 1) + 1
        first, last = pages[np.r_[0, cut]], pages[np.r_[cut - 1, pages.size - 1]]
        try:
            for p, q in zip(first.tolist(), last.tolist()):
                os.posix_fadvise(self._fd, p << 12, (q - p + 1) << 12, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass

    def prefetch(self, ids_list: list) -> None:
        """Hash and read the rows of a step's micro-batches on a background thread, so the training thread never waits on
        them at the PLE layer. The rows stay in host memory for the step's backward; the next call drops them."""
        self._ready = {}
        if not PLE_PREFETCH:
            return
        if self._bg is None:
            self._bg = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-prefetch")
        for ids in ids_list:
            if ids is not None and not ids.is_cuda:
                self._ready[id(ids)] = (ids, self._bg.submit(self._gather, ids))
        nxt, self._next = self._next, None
        self._bg.submit(self._warm, nxt or [])

    def lookup(self, ids: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        hit = self._ready.get(id(ids))
        if hit is not None and hit[0] is ids:
            raw, inv, shape = hit[1].result()
        else:
            raw, inv, shape = self._gather(ids)
            if not self._warmed:
                self._drop_pages()
        nb = device.type == "cuda"
        deq = ggml.dequantize(raw.to(device, non_blocking=nb), self.qtype, self.k, dtype)
        return deq[inv.to(device, non_blocking=nb)].view(*shape[:-1], -1)

    def _gather(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """(raw rows, index of each head's row, row-id shape) in host memory. Not reentrant: the row cache is unlocked."""
        with self._lock:
            return self._gather_locked(ids)

    def _gather_locked(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        seqs = seqs_of(ids)
        row_ids = ple_hash_rows(ids, self.multipliers, self.head_sizes, self.head_offsets, self.eos_id,
                                None if seqs is None else seqs.starts.numpy())
        flat = row_ids.numpy().reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        if self._ram_view is not None:
            self.cache_hits += int(uniq.size)
            if not self._private:
                self._read_ahead(uniq)
            # torch's index_select is threaded and drops the GIL (numpy's fancy indexing does neither)
            out = torch.from_numpy(self._ram_view).index_select(0, torch.from_numpy(uniq)).numpy()
        elif self._held is not None:
            have, at = self._held_at(uniq)
            self.cache_hits += int(have.sum())
            out = self._held[1].index_select(0, torch.from_numpy(at)).numpy()
            if not have.all():
                miss = np.flatnonzero(~have)
                self.cache_misses += int(miss.size)
                buf = np.empty((miss.size, self.rb), dtype=np.uint8)
                self._pread_rows(uniq[miss], buf)
                out[miss] = buf
        else:
            out = np.empty((uniq.size, self.rb), dtype=np.uint8)
            if self._cache is not None:
                slots = uniq & self._mask
                hit = self._tags[slots] == uniq
                n_hit = int(hit.sum())
                self.cache_hits += n_hit
                self.cache_misses += int(uniq.size) - n_hit
                if n_hit:
                    out[hit] = self._cache[slots[hit]]
                miss_idx = np.nonzero(~hit)[0]
                if miss_idx.size:
                    miss_rows = uniq[miss_idx]
                    miss_buf = np.empty((miss_idx.size, self.rb), dtype=np.uint8)
                    self._pread_rows(miss_rows, miss_buf)
                    out[miss_idx] = miss_buf
                    miss_slots = slots[miss_idx]
                    self._cache[miss_slots] = miss_buf
                    self._tags[miss_slots] = miss_rows
            else:
                self.cache_misses += int(uniq.size)
                self._pread_rows(uniq, out)
        return torch.from_numpy(out), torch.from_numpy(inv.astype(np.int64, copy=False)), row_ids.shape


class PLELayer(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, table: PLETable, rank: int, dtype: torch.dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.table = table
        self.hc_count = c.hc_count
        self.hidden = c.hidden
        self.eps = c.eps
        self.dilation = max(1, c.ple_ngram_size)
        self.left_pad = max(0, (c.ple_conv_kernel - 1) * self.dilation)
        self.key_proj = LoRALinear(QWeight.load(g, f"{p}ple_key", device), rank)
        self.value_proj = LoRALinear(QWeight.load(g, f"{p}ple_value", device), rank)
        self.register_buffer("norm_key", g.dequant(f"{p}ple_norm_key", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("norm_query", g.dequant(f"{p}ple_norm_query", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("norm_conv", g.dequant(f"{p}ple_norm_conv", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("conv_w", g.dequant(f"{p}ple_conv1d", torch.float32, device).unsqueeze(1), persistent=False)

    def forward(self, r: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb = self.table.lookup(ids, r.dtype, r.device)
        key = group_rms_norm(self.key_proj(emb), self.norm_key, self.eps, self.hc_count)
        val = self.value_proj(emb)
        qry = group_rms_norm(r, self.norm_query, self.eps, self.hc_count)
        kf = key.unflatten(-1, (self.hc_count, self.hidden)).float()
        qf = qry.unflatten(-1, (self.hc_count, self.hidden)).float()
        gate = (kf * qf).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
        gated = (gate * val.float().unsqueeze(-2)).flatten(-2).to(r.dtype)
        xc = group_rms_norm(gated, self.norm_conv, self.eps, self.hc_count)
        seqs = seqs_of(ids)
        conv = self._conv(xc) if seqs is None else seqs.unpad([self._conv(p) for p, in seqs.padded(xc)])
        return gated + F.silu(conv)

    def _conv(self, xc: torch.Tensor) -> torch.Tensor:
        xc_t = F.pad(xc.transpose(1, 2), (self.left_pad, 0))
        return F.conv1d(xc_t, self.conv_w.to(xc.dtype), groups=xc.shape[-1], dilation=self.dilation).transpose(1, 2)


class QSAAttention(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype: torch.dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c = c
        self.q = LoRALinear(QWeight.load(g, f"{p}attn_q", device), rank)
        self.k = LoRALinear(QWeight.load(g, f"{p}attn_k", device), rank)
        self.v = LoRALinear(QWeight.load(g, f"{p}attn_v", device), rank)
        self.o = LoRALinear(QWeight.load(g, f"{p}attn_output", device), rank)
        self.register_buffer("q_norm", g.dequant(f"{p}attn_q_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("k_norm", g.dequant(f"{p}attn_k_norm", torch.float32, device).reshape(-1), persistent=False)
        self.idx_q = QLinear(QWeight.load(g, f"{p}indexer.q_proj", device))
        self.idx_k = QLinear(QWeight.load(g, f"{p}indexer.k_proj", device))
        self.register_buffer("idx_q_norm", g.dequant(f"{p}indexer.q_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("idx_k_norm", g.dequant(f"{p}indexer.k_norm", torch.float32, device).reshape(-1), persistent=False)

    def _sparse_mask(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
        c = self.c
        B, T, _ = x.shape
        if T <= c.indexer_topk or c.compress_ratio <= 1:
            return None
        R = c.compress_ratio
        n_full = T // R
        if n_full * R <= c.indexer_topk:
            return None
        with torch.no_grad():
            iq = rms_norm(
                self.idx_q(x).view(B, T, c.indexer_heads, c.indexer_key_dim),
                self.idx_q_norm,
                c.eps,
            )
            iq = apply_rope(iq.transpose(1, 2), cos, sin).transpose(1, 2)
            ik_raw = self.idx_k(x)[:, : n_full * R].view(B, n_full, R, c.indexer_key_dim).float().mean(dim=2)
            kbar = rms_norm(ik_raw, self.idx_k_norm, c.eps).to(x.dtype)
            b_idx = torch.arange(n_full, device=x.device) * R
            kbar = apply_rope(kbar, cos[b_idx], sin[b_idx])
            scores = torch.einsum("bthd,bsd->bths", iq.float(), kbar.float()).clamp_min(0.0).sum(dim=2)
            scores = scores / math.sqrt(c.indexer_key_dim)
            q_pos = torch.arange(T, device=x.device)[:, None]
            blk_end = (torch.arange(n_full, device=x.device)[None, :] + 1) * R - 1
            causal_blk = blk_end <= q_pos
            scores = scores.masked_fill(~causal_blk[None, :, :], float("-inf"))
            k_blk = min(n_full, max(1, c.indexer_topk // R))
            top_blk = torch.topk(scores, k_blk, dim=-1).indices
            keep_blk = torch.zeros(B, T, n_full, dtype=torch.bool, device=x.device)
            keep_blk.scatter_(2, top_blk, True)
            keep_blk = keep_blk & causal_blk[None, :, :]
            mask = torch.zeros(B, T, T, dtype=torch.bool, device=x.device)
            mask[:, :, : n_full * R] = keep_blk.repeat_interleave(R, dim=-1)
            cur_blk = q_pos // R
            same_or_tail = (torch.arange(T, device=x.device)[None, :] // R >= cur_blk) & (
                torch.arange(T, device=x.device)[None, :] <= q_pos
            )
            mask = mask | same_or_tail[None, :, :]
            return mask.unsqueeze(1)

    def forward(self, x: torch.Tensor, seqs=None) -> torch.Tensor:
        c = self.c
        B, T, _ = x.shape
        hd = c.head_dim
        qx, kx, vx = self.q(x), self.k(x), self.v(x)
        q, gate = qx.view(B, T, c.n_heads, 2 * hd).chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rms_norm(q, self.q_norm, c.eps)
        k = rms_norm(kx.view(B, T, c.n_kv_heads, hd), self.k_norm, c.eps)
        v = vx.view(B, T, c.n_kv_heads, hd)
        if seqs is None:
            o = self._attend(x, q, k, v)
        else:
            o = seqs.unpad([self._attend(*p) for p in seqs.padded(x.detach(), q, k, v)])
        return self.o(o * torch.sigmoid(gate))

    def _attend(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Causal (block-sparse) attention over right-padded [B, T, heads, head_dim]; ``x`` feeds the block indexer."""
        c = self.c
        B, T, _ = x.shape
        hd = c.head_dim
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = rope_cos_sin(c, T, x.device, x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        mask = self._sparse_mask(x, cos, sin)
        if mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=hd**-0.5)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True, scale=hd**-0.5)
        return o.transpose(1, 2).reshape(B, T, -1)


class _SwapValue(torch.autograd.Function):
    """Return ``value`` as the output of the op that produced ``y``: the gradient goes to ``y`` unchanged."""

    @staticmethod
    def forward(ctx, y, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, g):
        return g, None


class Qwen4Layer(nn.Module):
    """Single ``qwen4exp`` decoder layer: optional PLE + HC + (GDN | QSA) + HC + MoE."""

    def __init__(self, g: GGUFModel, layer: int, rank: int = 16, dtype=torch.bfloat16,
                 ple_table: PLETable | None = None, device="cuda"):
        super().__init__()
        c = g.config
        self.c, self.layer, self.kind = c, layer, c.layer_types[layer]
        self.ple = PLELayer(g, layer, ple_table, rank, dtype, device=device) if (
            ple_table is not None and layer in c.ple_layers
        ) else None
        self.attn_hc = GatedResidual(g, f"blk.{layer}.hc_attn", use_combine=True, device=device)
        self.mixer = (
            GatedDeltaNet(g, layer, rank, dtype, device=device)
            if self.kind == "linear"
            else QSAAttention(g, layer, rank, dtype, device=device)
        )
        self.mlp_hc = GatedResidual(g, f"blk.{layer}.hc_ffn", use_combine=True, device=device)
        self.mlp = MoE(g, layer, rank, dtype, device=device)
        self.mix_y: list = []  # the tape's mixer outputs, one per micro-batch
        self.host_arena = None  # the training step's PinnedArena while a step runs (model._layer_major_step)

    def set_tape(self, mode: str | None, arena=None, fmt: str = "bf16") -> None:
        """"record" in a step's forward, "replay" in its backward (which must run the same rows in the same order and use
        only the gradients of ``mix`` / ``ffn``, not their values), None to drop the tape."""
        for hc in (self.attn_hc, self.mlp_hc):
            hc.tape_mode, hc.tape_arena = mode, arena
            if mode != "replay":
                hc.tape, hc.tape_fmt = [], fmt
        if mode != "replay":
            self.mix_y = []

    def fetch_tape(self, device) -> list:
        out = []
        for hc in (self.attn_hc, self.mlp_hc):
            hc.tape = [tuple(a.to(device, non_blocking=True) for a in t) for t in hc.tape]
            out += _tensors(a for t in hc.tape for a in t)
        self.mix_y = [y.to(device, non_blocking=True) for y in self.mix_y]
        return out + _tensors(self.mix_y)

    @property
    def rebuilds_mid(self) -> bool:
        """Whether ``mid`` can stand in for a stored copy of ``mix``'s output."""
        return self.ple is None and self.attn_hc.tape_mode is not None and self.attn_hc.can_tape

    @torch.no_grad()
    def mid(self, r: torch.Tensor, m: int, into: torch.Tensor | None = None) -> torch.Tensor:
        """``mix(r)`` for micro-batch ``m`` from the tape: the same combine on the same inputs."""
        y, s = _tape_load(self.mix_y[m].to(r.device, non_blocking=True), r.dtype), self.attn_hc.tape[m][2].to(r.device, non_blocking=True)
        return HCCombineFn.apply(r, y, s, self.attn_hc.hc_count, False, into)

    def mix(self, r: torch.Tensor, ids: torch.Tensor | None = None, into: torch.Tensor | None = None) -> torch.Tensor:
        if self.ple is not None:
            assert ids is not None, f"layer {self.layer} has PLE and requires token ids"
            r = r + self.ple(r, ids)
        r, x, s = self.attn_hc.mix_residual(r)
        mode = self.attn_hc.tape_mode
        if mode == "replay" and self.mix_y:
            out = self.mixer.out if self.kind == "linear" else self.mixer.o
            y = _tape_load(self.mix_y.pop(0).to(x.device, non_blocking=True), x.dtype)
            out.known = y.view(-1, y.shape[-1])
        y = self.mixer(x, seqs_of(ids))
        if mode == "record":
            self.mix_y.append(_tape_store(y, self.attn_hc.tape_arena, self.attn_hc.tape_fmt))
        return self.attn_hc.combine(r, y, s, into)

    def ffn(self, h: torch.Tensor) -> torch.Tensor:
        if h.requires_grad and h.shape[0] > 8192 and not (self.mlp_hc.tape_mode == "replay" and self.mlp_hc.tape):
            h, x, s = torch.utils.checkpoint.checkpoint(self.mlp_hc.mix_residual, h, use_reentrant=False)
        else:
            h, x, s = self.mlp_hc.mix_residual(h)
        y = self.mlp(x)
        plans = self.mlp.plans
        if plans is not None:
            if not self.mlp.skip_expert_forward:
                plans["_hc_y"] = copy_to_pinned(y.detach(), self.host_arena)
            elif "_hc_y" in plans:
                y_val = plans.pop("_hc_y").to(y.device, dtype=y.dtype, non_blocking=True)
                y = _SwapValue.apply(y, y_val)
        return self.mlp_hc.combine(h, y, s)

    def forward(self, r: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.mix(r, ids=ids)
        B, T, W = h.shape
        return self.ffn(h.reshape(-1, W)).view(B, T, W)

    def lora_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
