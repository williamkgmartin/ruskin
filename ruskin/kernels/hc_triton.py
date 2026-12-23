"""Fused Triton forward & backward kernels for Qwen4 Hyper-Connections (``qwen4exp``)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .rmsnorm import _dot2, _fma_rn, _mul_rn, _two_sum, rms_bwd


@triton.jit
def _sig2(x):
    """(sigmoid(x), sigmoid(-x)) to ~1 ulp over the whole range: exp of -|x| only (no overflow, no 1 - s cancellation),
    accurate exp and correctly rounded division (tl.sigmoid is an approximation)."""
    z = libdevice.exp(-tl.abs(x))
    hi = tl.div_rn(1.0, 1.0 + z)
    lo = tl.div_rn(z, 1.0 + z)
    pos = x >= 0
    return tl.where(pos, hi, lo), tl.where(pos, lo, hi)


@triton.jit
def _hc_alpha(S, A, n, HC: tl.constexpr, BLOCK: tl.constexpr):
    """Per (row, c) scalar: alpha = 2 sigmoid(s / HC) in fp64, stored as an fp32 pair (A[0] hi, A[1] lo) plus the
    derivative factor d alpha / d s (A[2]). alpha multiplies whole rows whose sums can cancel, so even its 1-ulp fp32
    rounding shows in the result; fp64 is affordable here (one value per (row, c), not per element)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(S + i, mask=m, other=0.0).to(tl.float64) / HC
    z = libdevice.exp(-tl.abs(x))
    hi = 1.0 / (1.0 + z)
    lo = z / (1.0 + z)
    a64 = 2.0 * tl.where(x >= 0, hi, lo)
    a_hi = a64.to(tl.float32)
    tl.store(A + i, a_hi, mask=m)
    tl.store(A + n + i, (a64 - a_hi.to(tl.float64)).to(tl.float32), mask=m)
    tl.store(A + 2 * n + i, (2.0 / HC * hi * lo).to(tl.float32), mask=m)  # (2/HC) sig(x) sig(-x)


@triton.jit
def _group_rms_fwd(X, W, Y, R, D, G: tl.constexpr, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // G
    grp = pid % G
    cols = tl.arange(0, BLOCK)
    m = cols < D
    off_x = row * (G * D) + grp * D + cols
    off_w = grp * D + cols
    x = tl.load(X + off_x, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + off_w, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(Y + off_x, (x * r * w).to(Y.dtype.element_ty), mask=m)
    tl.store(R + pid, r)


@triton.jit
def _group_rms_bwd(X, W, GR, GY, DX, D, G: tl.constexpr, eps, BLOCK: tl.constexpr, ACC: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // G
    grp = pid % G
    cols = tl.arange(0, BLOCK)
    m = cols < D
    off_x = row * (G * D) + grp * D + cols
    off_w = grp * D + cols
    x = tl.load(X + off_x, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + off_w, mask=m, other=0.0).to(tl.float32)
    g = tl.load(GY + off_x, mask=m, other=0.0).to(tl.float32) * w
    dx = rms_bwd(x, g, D, eps)
    if ACC:
        dx += tl.load(GR + off_x, mask=m, other=0.0).to(tl.float32)
    tl.store(DX + off_x, dx.to(DX.dtype.element_ty), mask=m)


@triton.jit
def _hc_gate_mix_bwd_raw(X, W, R, GATE, GX, DRN, DGATE, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    """``_hc_gate_mix_bwd`` with the normed stream rebuilt from ``X`` exactly as ``_group_rms_fwd`` stores it."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    g = tl.div_rn(tl.load(GX + row * D + cols, mask=m, other=0.0).to(tl.float32), HC * 1.0)
    base = row * (HC * D)
    for c in tl.static_range(HC):
        off = base + c * D + cols
        x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + c * D + cols, mask=m, other=0.0).to(tl.float32)
        r_val = (x * tl.load(R + row * HC + c) * w).to(X.dtype.element_ty).to(tl.float32)
        gate_val = tl.load(GATE + off, mask=m, other=0.0).to(tl.float32)
        sig, sig_neg = _sig2(gate_val)
        drn = g * sig
        dgate = drn * r_val * sig_neg
        tl.store(DRN + off, drn.to(DRN.dtype.element_ty), mask=m)
        tl.store(DGATE + off, dgate.to(DGATE.dtype.element_ty), mask=m)


@triton.jit
def _hc_gate_mix_fwd(RN, GATE, OUT, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    # compensated sum of exact products: the HC terms can cancel (rows of mixed sign / outliers)
    hi = tl.zeros([BLOCK], dtype=tl.float32)
    lo = tl.zeros([BLOCK], dtype=tl.float32)
    base = row * (HC * D)
    for c in tl.static_range(HC):
        off = base + c * D + cols
        r_val = tl.load(RN + off, mask=m, other=0.0).to(tl.float32)
        g_val = tl.load(GATE + off, mask=m, other=0.0).to(tl.float32)
        sg, _ = _sig2(g_val)
        p = _mul_rn(sg, r_val)
        hi, lo = _two_sum(hi, lo, p, _fma_rn(sg, r_val, -p))
    tl.store(OUT + row * D + cols, tl.div_rn(hi + lo, HC * 1.0).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _hc_gate_mix_bwd(RN, GATE, GX, DRN, DGATE, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    g = tl.div_rn(tl.load(GX + row * D + cols, mask=m, other=0.0).to(tl.float32), HC * 1.0)
    base = row * (HC * D)
    for c in tl.static_range(HC):
        off = base + c * D + cols
        r_val = tl.load(RN + off, mask=m, other=0.0).to(tl.float32)
        gate_val = tl.load(GATE + off, mask=m, other=0.0).to(tl.float32)
        sig, sig_neg = _sig2(gate_val)
        drn = g * sig
        dgate = drn * r_val * sig_neg
        tl.store(DRN + off, drn.to(DRN.dtype.element_ty), mask=m)
        tl.store(DGATE + off, dgate.to(DGATE.dtype.element_ty), mask=m)


@triton.jit
def _hc_combine_fwd(R, Y, A, OUT, D, n, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    y_val = tl.load(Y + row * D + cols, mask=m, other=0.0).to(tl.float32)
    base = row * (HC * D)
    s_base = row * HC
    for c in tl.static_range(HC):
        a_hi = tl.load(A + s_base + c)
        a_lo = tl.load(A + n + s_base + c)
        off = base + c * D + cols
        r_val = tl.load(R + off, mask=m, other=0.0).to(tl.float32)
        out = _fma_rn(a_hi, y_val, _fma_rn(a_lo, y_val, r_val))
        tl.store(OUT + off, out.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _hc_combine_bwd(Y, A, GOUT, DY, DS, D, n, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    y_val = tl.load(Y + row * D + cols, mask=m, other=0.0).to(tl.float32)
    dy = tl.zeros([BLOCK], dtype=tl.float32)
    dy_lo = tl.zeros([BLOCK], dtype=tl.float32)  # compensated: the HC terms can cancel
    base = row * (HC * D)
    s_base = row * HC
    for c in tl.static_range(HC):
        a_hi = tl.load(A + s_base + c)
        a_lo = tl.load(A + n + s_base + c)
        off = base + c * D + cols
        go = tl.load(GOUT + off, mask=m, other=0.0).to(tl.float32)
        p = _mul_rn(a_hi, go)
        dy, dy_lo = _two_sum(dy, dy_lo, p, _fma_rn(a_hi, go, -p) + a_lo * go)
        d_hi, d_lo = _dot2(go, y_val)  # compensated: the D products can cancel
        ds_c = tl.load(A + 2 * n + s_base + c) * (d_hi + d_lo)
        tl.store(DS + s_base + c, ds_c.to(DS.dtype.element_ty))
    tl.store(DY + row * D + cols, (dy + dy_lo).to(DY.dtype.element_ty), mask=m)


def _check_split(W: int, n: int, what: str) -> int:
    if n < 1 or W % n:
        raise ValueError(f"{what}: last dim {W} is not divisible by {n}")
    return W // n


def _cfg(D: int) -> tuple[int, int]:
    block = triton.next_power_of_2(D)
    return block, 4 if block <= 1024 else 8


class GroupedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float, num_groups: int):
        xc = x.contiguous()
        wc = w.contiguous()
        W = xc.shape[-1]
        D = _check_split(W, num_groups, "GroupedRMSNorm")
        if wc.numel() != W:
            raise ValueError(f"GroupedRMSNorm: weight has {wc.numel()} elements, expected {W}")
        rows = xc.numel() // W
        y = torch.empty_like(xc)
        r = torch.empty(rows * num_groups, device=xc.device, dtype=torch.float32)
        block, nw = _cfg(D)
        if rows:
            _group_rms_fwd[(rows * num_groups,)](xc, wc, y, r, D, num_groups, eps, BLOCK=block, num_warps=nw)
        ctx.save_for_backward(xc, wc, r)
        ctx.num_groups = num_groups
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        xc, wc, r = ctx.saved_tensors
        num_groups = ctx.num_groups
        gyc = gy.contiguous()
        W = xc.shape[-1]
        D = W // num_groups
        rows = xc.numel() // W
        dx = torch.empty_like(xc)
        block, nw = _cfg(D)
        if rows:
            _group_rms_bwd[(rows * num_groups,)](xc, wc, gyc, gyc, dx, D, num_groups, ctx.eps, BLOCK=block,
                                                    ACC=False, num_warps=nw)
        return dx, None, None, None


class ResidualGroupedRMSNormFn(torch.autograd.Function):
    """``(x, grouped_rms_norm(x))`` for a stream that also bypasses the norm: the backward adds the bypass gradient
    inside the norm's kernel (one rounding, one pass) instead of in a separate full-width add."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float, num_groups: int):
        ctx.set_materialize_grads(False)
        return x.view_as(x), GroupedRMSNormFn.forward(ctx, x, w, eps, num_groups)

    @staticmethod
    def backward(ctx, gr, gy):
        if gy is None:
            return gr, None, None, None
        if gr is None:
            return GroupedRMSNormFn.backward(ctx, gy)
        xc, wc, _ = ctx.saved_tensors
        W, G = xc.shape[-1], ctx.num_groups
        rows = xc.numel() // W
        dx = torch.empty_like(xc)
        block, nw = _cfg(W // G)
        if rows:
            _group_rms_bwd[(rows * G,)](xc, wc, gr.contiguous(), gy.contiguous(), dx, W // G, G, ctx.eps, BLOCK=block,
                                        ACC=True, num_warps=nw)
        return dx, None, None, None


class HCGateMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rn: torch.Tensor, gate: torch.Tensor, hc_count: int):
        rnc = rn.contiguous()
        gc = gate.contiguous()
        W = rnc.shape[-1]
        D = _check_split(W, hc_count, "HCGateMix")
        if gc.shape != rnc.shape:
            raise ValueError(f"HCGateMix: gate shape {tuple(gc.shape)} != rn shape {tuple(rnc.shape)}")
        rows = rnc.numel() // W
        out = torch.empty((*rnc.shape[:-1], D), device=rnc.device, dtype=rnc.dtype)
        block, nw = _cfg(D)
        if rows:
            _hc_gate_mix_fwd[(rows,)](rnc, gc, out, D, hc_count, BLOCK=block, num_warps=nw)
        ctx.save_for_backward(rnc, gc)
        ctx.hc_count = hc_count
        return out

    @staticmethod
    def backward(ctx, gx: torch.Tensor):
        rnc, gc = ctx.saved_tensors
        hc_count = ctx.hc_count
        gxc = gx.contiguous()
        W = rnc.shape[-1]
        D = W // hc_count
        rows = rnc.numel() // W
        drn = torch.empty_like(rnc)
        dgate = torch.empty_like(gc)
        block, nw = _cfg(D)
        if rows:
            _hc_gate_mix_bwd[(rows,)](rnc, gc, gxc, drn, dgate, D, hc_count, BLOCK=block, num_warps=nw)
        return drn, dgate, None


class HCCombineFn(torch.autograd.Function):
    """``grad_only``: the caller only runs the backward, so the output's value is not computed (it is ``r``'s).
    ``into``: contiguous memory for the output, without autograd."""

    @staticmethod
    def forward(ctx, r: torch.Tensor, y: torch.Tensor, s: torch.Tensor, hc_count: int, grad_only: bool = False,
                into: torch.Tensor | None = None):
        rc = r.contiguous()
        yc = y.contiguous()
        sc = s.contiguous()
        W = rc.shape[-1]
        D = _check_split(W, hc_count, "HCCombine")
        rows = rc.numel() // W
        if yc.numel() != rows * D or sc.numel() != rows * hc_count:
            raise ValueError(f"HCCombine: y {tuple(yc.shape)} / s {tuple(sc.shape)} do not match r {tuple(rc.shape)} "
                             f"with hc_count={hc_count}")
        out = rc.view_as(rc) if grad_only else torch.empty_like(rc) if into is None else into.view(rc.shape)
        n = rows * hc_count
        alpha = torch.empty(3 * n, device=rc.device, dtype=torch.float32)
        block, nw = _cfg(D)
        if rows:
            _hc_alpha[(triton.cdiv(n, 1024),)](sc, alpha, n, hc_count, BLOCK=1024, num_warps=4)
            if not grad_only:
                _hc_combine_fwd[(rows,)](rc, yc, alpha, out, D, n, hc_count, BLOCK=block, num_warps=nw)
        ctx.save_for_backward(yc, sc, alpha)
        ctx.hc_count = hc_count
        return out

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        yc, sc, alpha = ctx.saved_tensors
        hc_count = ctx.hc_count
        goc = gout.contiguous()
        W = goc.shape[-1]
        D = W // hc_count
        rows = goc.numel() // W
        dy = torch.empty_like(yc)
        ds = torch.empty_like(sc)
        block, nw = _cfg(D)
        if rows:
            _hc_combine_bwd[(rows,)](yc, alpha, goc, dy, ds, D, rows * hc_count, hc_count, BLOCK=block,
                                     num_warps=nw)
        return gout, dy, ds, None, None, None
