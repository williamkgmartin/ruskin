"""Combining routed experts' outputs: ``y[t] = sum_j w[t, j] * rows[pos[t, j]]`` in one Triton kernel."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _combine(SRC, POS, W, S, Y, H, K: tl.constexpr, WEIGHTED: tl.constexpr, SCALED: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(K):
        p = tl.load(POS + t * K + j).to(tl.int64)
        v = tl.load(SRC + p * H + cols, mask=m, other=0.0).to(tl.float32)
        if WEIGHTED:
            v = v * tl.load(W + t * K + j).to(tl.float32)
        if SCALED:
            v = v * tl.load(S + p).to(tl.float32)
        acc += v
    tl.store(Y + t * H + cols, acc.to(Y.dtype.element_ty), mask=m)


def combine(rows: torch.Tensor, pos: torch.Tensor, w: torch.Tensor | None, k: int, dtype=None,
            scale: torch.Tensor | None = None) -> torch.Tensor:
    R, H = rows.shape
    N = R // k
    y = rows.new_empty(N, H, dtype=dtype or rows.dtype)
    if N == 0:
        return y
    BLOCK = 1024
    _combine[(N, triton.cdiv(H, BLOCK))](rows.contiguous(), pos.contiguous(), w.contiguous() if w is not None else rows,
                                         scale.contiguous() if scale is not None else rows, y, H, K=k, WEIGHTED=w is not None,
                                         SCALED=scale is not None, BLOCK=BLOCK, num_warps=4)
    return y
