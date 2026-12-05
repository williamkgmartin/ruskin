"""Deterministic Triton RMSNorm forward & backward kernels (one fixed fp32 reduction order)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(X, W, Y, R, H, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < H
    x = tl.load(X + row * H + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(Y + row * H + cols, (x * r * w).to(Y.dtype.element_ty), mask=m)
    tl.store(R + row, r)


@triton.jit
def _bwd(X, W, R, GY, DX, H, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < H
    x = tl.load(X + row * H + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(GY + row * H + cols, mask=m, other=0.0).to(tl.float32) * w
    r = tl.load(R + row)
    dx = r * (g - x * (r * r) * (tl.sum(g * x, axis=0) / H))
    tl.store(DX + row * H + cols, dx.to(DX.dtype.element_ty), mask=m)


def _cfg(H):
    block = triton.next_power_of_2(H)
    return block, 4 if block <= 1024 else 8


class RMSNormFn(torch.autograd.Function):
    """``x * rsqrt(mean(x^2) + eps) * w`` over the last dim; ``w`` is frozen (no gradient)."""

    @staticmethod
    def forward(ctx, x, w, eps):
        H = x.shape[-1]
        xc = x.contiguous()
        y = torch.empty_like(xc)
        rows = xc.numel() // H
        r = torch.empty(rows, device=x.device, dtype=torch.float32)
        block, nw = _cfg(H)
        if rows:
            _fwd[(rows,)](xc, w.contiguous(), y, r, H, eps, BLOCK=block, num_warps=nw)
        ctx.save_for_backward(xc, w, r)
        return y

    @staticmethod
    def backward(ctx, gy):
        x, w, r = ctx.saved_tensors
        H = x.shape[-1]
        gy = gy.contiguous()
        dx = torch.empty_like(x)
        rows = x.numel() // H
        block, nw = _cfg(H)
        if rows:
            _bwd[(rows,)](x, w.contiguous(), r, gy, dx, H, BLOCK=block, num_warps=nw)
        return dx, None, None
