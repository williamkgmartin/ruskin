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


# Error-free transforms need every operation rounded on its own: Triton lets LLVM contract a*b+c into an FMA, which
# silently breaks them, and libdevice's *_rn functions compile to .ftz forms here (subnormals flushed to zero). So
# these are opaque PTX instructions: IEEE round-to-nearest, subnormals kept, never contracted.
@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _fma_rn(a, b, c):
    return tl.inline_asm_elementwise("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, c], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sub_rn(a, b):
    return tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _two_sum(a_hi, a_lo, b_hi, b_lo):
    s = _add_rn(a_hi, b_hi)
    bb = _sub_rn(s, a_hi)
    err = _add_rn(_sub_rn(a_hi, _sub_rn(s, bb)), _sub_rn(b_hi, bb))
    return s, _add_rn(_add_rn(a_lo, b_lo), err)


@triton.jit
def _dot2(a, b):
    """``sum(a * b)`` over axis 0 as an unevaluated pair ``hi + lo`` (compensated: ~fp32^2 accuracy)."""
    p = _mul_rn(a, b)
    return tl.reduce((p, _fma_rn(a, b, -p)), 0, _two_sum)


@triton.jit
def rms_bwd(x, g, n, eps):
    """dx of ``x * rsqrt(mean(x^2) + eps)`` for upstream ``g`` (already times the weight), along axis 0 of length n.

    The textbook ``r * (g - x r^2 mean(g x))`` cancels catastrophically whenever ``g`` is nearly parallel to ``x``
    (always, for n == 1), and a rounded ``r`` then dominates the result. Instead:
    ``dx = B / ((S + n eps) sqrt(S / n + eps))`` with ``S = sum x^2`` and ``B = g (S + n eps) - x sum(g x)``, where
    both sums are compensated and B's leading difference is formed with FMA error terms."""
    e = eps.to(tl.float32)
    if n == 1:  # B = g * eps exactly (1 - x^2 r^2 = eps r^2): the closed form avoids even the residual rounding
        r1 = tl.div_rn(1.0, tl.sqrt_rn(x * x + e))
        dx = g * e * r1 * r1 * r1
    else:
        nf = n * 1.0
        s_hi, s_lo = _dot2(x, x)
        t_hi, t_lo = _dot2(g, x)
        c = _mul_rn(x, t_hi)
        c_err = _fma_rn(x, t_hi, -c)
        ne = nf * e
        B = (_fma_rn(g, s_hi, -c) - c_err) + (g * s_lo - x * t_lo) + g * ne
        S = s_hi + s_lo + ne
        dx = tl.div_rn(B, S * tl.sqrt_rn(tl.div_rn(S, nf)))
    return dx


@triton.jit
def _bwd(X, W, R, GY, DX, H, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < H
    x = tl.load(X + row * H + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(GY + row * H + cols, mask=m, other=0.0).to(tl.float32) * w
    dx = rms_bwd(x, g, H, eps)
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
        ctx.eps = eps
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
            _bwd[(rows,)](x, w.contiguous(), r, gy, dx, H, ctx.eps, BLOCK=block, num_warps=nw)
        return dx, None, None
