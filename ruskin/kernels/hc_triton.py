"""Fused Triton forward & backward kernels for Qwen4 Hyper-Connections (``qwen4exp``)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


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
def _group_rms_bwd(X, W, R, GY, DX, D, G: tl.constexpr, BLOCK: tl.constexpr):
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
    r = tl.load(R + pid)
    dx = r * (g - x * (r * r) * (tl.sum(g * x, axis=0) / D))
    tl.store(DX + off_x, dx.to(DX.dtype.element_ty), mask=m)


@triton.jit
def _hc_gate_mix_fwd(RN, GATE, OUT, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = row * (HC * D)
    for c in tl.static_range(HC):
        off = base + c * D + cols
        r_val = tl.load(RN + off, mask=m, other=0.0).to(tl.float32)
        g_val = tl.load(GATE + off, mask=m, other=0.0).to(tl.float32)
        acc += tl.sigmoid(g_val) * r_val
    tl.store(OUT + row * D + cols, (acc / HC).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _hc_gate_mix_bwd(RN, GATE, GX, DRN, DGATE, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    g = tl.load(GX + row * D + cols, mask=m, other=0.0).to(tl.float32) / HC
    base = row * (HC * D)
    for c in tl.static_range(HC):
        off = base + c * D + cols
        r_val = tl.load(RN + off, mask=m, other=0.0).to(tl.float32)
        gate_val = tl.load(GATE + off, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate_val)
        drn = g * sig
        dgate = drn * r_val * (1.0 - sig)
        tl.store(DRN + off, drn.to(DRN.dtype.element_ty), mask=m)
        tl.store(DGATE + off, dgate.to(DGATE.dtype.element_ty), mask=m)


@triton.jit
def _hc_combine_fwd(R, Y, S, OUT, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    y_val = tl.load(Y + row * D + cols, mask=m, other=0.0).to(tl.float32)
    base = row * (HC * D)
    s_base = row * HC
    for c in tl.static_range(HC):
        sc = tl.load(S + s_base + c).to(tl.float32)
        alpha = 2.0 * tl.sigmoid(sc / HC)
        off = base + c * D + cols
        r_val = tl.load(R + off, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + off, (r_val + alpha * y_val).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _hc_combine_bwd(Y, S, GOUT, DY, DS, D, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    y_val = tl.load(Y + row * D + cols, mask=m, other=0.0).to(tl.float32)
    dy = tl.zeros([BLOCK], dtype=tl.float32)
    base = row * (HC * D)
    s_base = row * HC
    for c in tl.static_range(HC):
        sc = tl.load(S + s_base + c).to(tl.float32)
        sig = tl.sigmoid(sc / HC)
        alpha = 2.0 * sig
        off = base + c * D + cols
        go = tl.load(GOUT + off, mask=m, other=0.0).to(tl.float32)
        dy += alpha * go
        dot = tl.sum(go * y_val, axis=0)
        ds_c = (2.0 / HC) * sig * (1.0 - sig) * dot
        tl.store(DS + s_base + c, ds_c.to(DS.dtype.element_ty))
    tl.store(DY + row * D + cols, dy.to(DY.dtype.element_ty), mask=m)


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
            _group_rms_bwd[(rows * num_groups,)](xc, wc, r, gyc, dx, D, num_groups, BLOCK=block, num_warps=nw)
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
    @staticmethod
    def forward(ctx, r: torch.Tensor, y: torch.Tensor, s: torch.Tensor, hc_count: int):
        rc = r.contiguous()
        yc = y.contiguous()
        sc = s.contiguous()
        W = rc.shape[-1]
        D = _check_split(W, hc_count, "HCCombine")
        rows = rc.numel() // W
        if yc.numel() != rows * D or sc.numel() != rows * hc_count:
            raise ValueError(f"HCCombine: y {tuple(yc.shape)} / s {tuple(sc.shape)} do not match r {tuple(rc.shape)} "
                             f"with hc_count={hc_count}")
        out = torch.empty_like(rc)
        block, nw = _cfg(D)
        if rows:
            _hc_combine_fwd[(rows,)](rc, yc, sc, out, D, hc_count, BLOCK=block, num_warps=nw)
        ctx.save_for_backward(yc, sc)
        ctx.hc_count = hc_count
        return out

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        yc, sc = ctx.saved_tensors
        hc_count = ctx.hc_count
        goc = gout.contiguous()
        W = goc.shape[-1]
        D = W // hc_count
        rows = goc.numel() // W
        dy = torch.empty_like(yc)
        ds = torch.empty_like(sc)
        block, nw = _cfg(D)
        if rows:
            _hc_combine_bwd[(rows,)](yc, sc, goc, dy, ds, D, hc_count, BLOCK=block, num_warps=nw)
        return gout, dy, ds, None
