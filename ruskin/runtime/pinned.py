"""Exact-size pinned host memory.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching host allocator, which rounds every allocation up
to a power of two. Here a plain tensor is page-locked in place with ``cudaHostRegister`` so it costs exactly its size.
Large allocations (>= 2 MiB) are 2 MiB-aligned. ``RUSKIN_HUGE_PAGES=1`` also hints them with ``MADV_HUGEPAGE``. That is off
by default: with little free RAM each fault can stall on memory compaction, and systemd-oomd kills apps on that pressure.
"""
from __future__ import annotations

import ctypes
import torch

from .._env import env_bool

_PORTABLE = 1  # cudaHostRegisterPortable
_HUGE = 2 * 1024 * 1024
_MADV_HUGEPAGE = 14
HUGE_PAGES = env_bool("HUGE_PAGES", False)

try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.madvise.restype = ctypes.c_int
except OSError:
    _libc = None


class _Registered:
    def __init__(self, nbytes: int):
        n = max(nbytes, 1)
        if n >= _HUGE:
            self.buf = torch.empty(n + _HUGE, dtype=torch.uint8)
            base = self.buf.data_ptr()
            skip = (_HUGE - (base % _HUGE)) % _HUGE
            self.view = self.buf[skip:skip + n]
            if _libc is not None and HUGE_PAGES:
                _libc.madvise(ctypes.c_void_p(self.view.data_ptr()), n, _MADV_HUGEPAGE)
            self.ptr = base  # register from storage base so torch Tensor.is_pinned() is True for views
            reg_len = skip + n
        else:
            self.buf = torch.empty(n, dtype=torch.uint8)
            self.view = self.buf
            self.ptr = self.buf.data_ptr()
            reg_len = n
        err = torch.cuda.cudart().cudaHostRegister(self.ptr, reg_len, _PORTABLE)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister({nbytes} bytes) failed: {err}")

    def __del__(self):
        try:
            torch.cuda.cudart().cudaHostUnregister(self.ptr)
        except Exception:
            pass


def _empty_host_cache() -> None:
    """Free the unused blocks PyTorch's caching host allocator holds (no public API in torch 2.14)."""
    fn = getattr(torch._C, "_host_emptyCache", None)
    if fn is not None:
        fn()


def pinned_bytes(nbytes: int) -> torch.Tensor:
    reg = _Registered(nbytes)
    t = reg.view[:nbytes]
    t._ruskin_pin = reg
    return t


def copy_to_pinned(t: torch.Tensor, arena: "PinnedArena | None") -> torch.Tensor:
    """Asynchronous copy of ``t`` into pinned host memory: the step's arena when given, else PyTorch's pinned
    allocator (which keeps the block, rounded up to a power of two, for the life of the process)."""
    out = arena.empty(t.shape, t.dtype) if arena is not None else torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    s = D2H_STREAM[0]
    if s is None or not t.is_cuda:
        out.copy_(t, non_blocking=True)
        return out
    # Off the compute stream: a D2H on the compute stream makes every later kernel wait for the copy engine.
    s.wait_stream(torch.cuda.current_stream(t.device))
    with torch.cuda.stream(s):
        out.copy_(t, non_blocking=True)
    t.record_stream(s)  # keep the source alive until the copy has run
    return out


# Side stream for activation offload during a training step (set/cleared by model._layer_major_step). Readers of the
# host copies must be ordered after it: the backward fetches run on this same stream, others wait on it explicitly.
D2H_STREAM: list = [None]


class PinnedArena:
    """Bump allocator over one exact-size pinned buffer, reset once per step."""

    def __init__(self, headroom: float = 0.1):
        self.buf: torch.Tensor | None = None
        self.cap = self.used = self.high = 0
        self.headroom = headroom
        self.overflowed = 0  # bytes this step allocated past the arena (from PyTorch's pinned allocator)
        self.overflows = 0  # steps whose activations outgrew the arena

    def reserve(self, nbytes: int):
        self.high = max(self.high, nbytes)
        self.reset()

    def reset(self):
        if self.high > self.cap:
            self.buf = None
            if self.overflowed:
                # the step's overflow tensors (freed by now) went to PyTorch's caching host allocator, which keeps them
                # for good: cudaHostAlloc'd, power-of-two rounded and charged as shmem, outside any RAM budget. The
                # arena is about to cover these bytes itself, so hand them back instead of holding them twice.
                _empty_host_cache()
                self.overflows += 1
                self.overflowed = 0
            self.cap = int(self.high * (1 + self.headroom)) // 4096 * 4096 + 4096
            self.buf = pinned_bytes(self.cap)
        elif self.buf is not None:
            from .. import guards
            if guards.POISON:
                self.buf.fill_(0xFF)
        self.used = self.high = 0

    def empty(self, shape, dtype) -> torch.Tensor:
        n = int(torch.Size(shape).numel()) * torch.empty((), dtype=dtype).element_size()
        start = -(-self.used // 256) * 256
        self.high = max(self.high, start + n)
        if self.buf is None or start + n > self.cap:
            self.used = start + n
            self.overflowed += n
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        self.used = start + n
        return self.buf[start:start + n].view(dtype).view(shape)
