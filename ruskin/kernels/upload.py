"""Small pinned host arrays -> device, read over PCIe by a kernel instead of the copy engine."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _upload(SRC, DST, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    tl.store(DST + i, tl.load(SRC + i, mask=m, other=0), mask=m)


def upload_small(h: torch.Tensor, dev) -> torch.Tensor:
    """``h.to(dev, non_blocking=True)`` for a small 1-D tensor in memory from ``pin_memory=True`` (device-visible at its
    host address). The GPU has one host->device copy queue for all streams: a few KB of offsets sent through it wait for
    every activation or expert copy queued earlier, and the compute stream waits with them."""
    out = torch.empty(h.shape, dtype=h.dtype, device=dev)
    if h.numel():
        _upload[(triton.cdiv(h.numel(), 128),)](h, out, h.numel(), BLOCK=128, num_warps=4)
    return out
