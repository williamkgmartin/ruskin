"""Fused dequant + grouped GEMM over ggml-quantized expert weights (Triton)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

Q8_0, Q4_K, Q6_K, IQ4_XS = 8, 12, 14, 23
BLOCK_BYTES = {Q8_0: 272, Q4_K: 144, Q6_K: 210, IQ4_XS: 136}  # per 256 weights (Q8_0: eight 34-byte blocks of 32)
IQ4_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
# IQ4_KVALUES as four little-endian words of int8: a 32-bit select + shift is cheaper than a 64-bit variable shift
IQ4_W0, IQ4_W1, IQ4_W2, IQ4_W3 = (
    tl.constexpr(int.from_bytes(bytes(v & 255 for v in IQ4_KVALUES[i:i + 4]), "little", signed=True)) for i in range(0, 16, 4))

SUPPORTED = set(BLOCK_BYTES)
FAST = {Q8_0, Q4_K, Q6_K, IQ4_XS}


@triton.jit
def _f16_at(p):
    lo = tl.load(p).to(tl.uint16)
    hi = tl.load(p + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _decode32(wbase, rows, k0, RB: tl.constexpr, QT: tl.constexpr):
    l = tl.arange(0, 32)
    bb: tl.constexpr = 272 if QT == 8 else 144 if QT == 12 else 210 if QT == 14 else 136
    base = wbase + rows[:, None].to(tl.int64) * RB + (k0 // 256) * bb
    j = (k0 % 256) // 32
    if QT == 8:
        q = tl.load(base + 34 * j + 2 + l[None, :]).to(tl.int8, bitcast=True).to(tl.float32)
        return _f16_at(base + 34 * j) * q
    elif QT == 12:
        d = _f16_at(base)
        dmin = _f16_at(base + 2)
        q = tl.load(base + 16 + 32 * (j // 2) + l[None, :])
        nib = ((q >> 4) if j % 2 == 1 else (q & 15)).to(tl.float32)
        if j < 4:
            sc = (tl.load(base + 4 + j) & 63).to(tl.float32)
            mn = (tl.load(base + 8 + j) & 63).to(tl.float32)
        else:
            a = tl.load(base + 4 + j + 4).to(tl.int32)
            b = tl.load(base + 4 + j - 4).to(tl.int32)
            c = tl.load(base + 4 + j).to(tl.int32)
            sc = ((a & 15) | ((b >> 6) << 4)).to(tl.float32)
            mn = ((a >> 4) | ((c >> 6) << 4)).to(tl.float32)
        return (d * sc) * nib - dmin * mn
    elif QT == 23:
        d = _f16_at(base)
        sh = (tl.load(base + 2).to(tl.int32) | (tl.load(base + 3).to(tl.int32) << 8))
        sl = tl.load(base + 4 + j // 2).to(tl.int32)
        sc = (((sl >> (4 * (j % 2))) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32
        q = tl.load(base + 8 + 16 * j + (l % 16)[None, :]).to(tl.int32)
        nib = tl.where((l < 16)[None, :], q & 15, q >> 4)
        lo = tl.where((nib & 4) != 0, IQ4_W1, IQ4_W0)
        hi = tl.where((nib & 4) != 0, IQ4_W3, IQ4_W2)
        w = tl.where(nib >= 8, hi, lo)
        v = (w << (24 - 8 * (nib & 3))) >> 24
        return (d * sc.to(tl.float32)) * v.to(tl.float32)
    else:
        half = j // 4
        qu = j % 4
        ql = tl.load(base + 64 * half + 32 * (qu % 2) + l[None, :]).to(tl.int32)
        nib = (ql >> 4) if qu >= 2 else (ql & 15)
        qh = tl.load(base + 128 + 32 * half + l[None, :]).to(tl.int32)
        q = (nib | (((qh >> (2 * qu)) & 3) << 4)) - 32
        sc = tl.load(base + 192 + 8 * half + 2 * qu + (l // 16)[None, :]).to(tl.int8, bitcast=True).to(tl.float32)
        d = _f16_at(base + 208)
        return (d * sc) * q.to(tl.float32)


@triton.jit
def _decode(wbase, rows, k0, RB: tl.constexpr, QT: tl.constexpr, BK: tl.constexpr):
    if BK == 32:
        return _decode32(wbase, rows, k0, RB, QT)
    elif BK == 64:
        w = tl.join(_decode32(wbase, rows, k0, RB, QT), _decode32(wbase, rows, k0 + 32, RB, QT))
        return tl.reshape(tl.permute(w, (0, 2, 1)), (w.shape[0], 64))
    else:
        w = tl.join(_decode(wbase, rows, k0, RB, QT, 64), _decode(wbase, rows, k0 + 64, RB, QT, 64))
        return tl.reshape(tl.permute(w, (0, 2, 1)), (w.shape[0], 128))


@triton.jit
def _xrows(X, sel, i, nm, sx, SEL: tl.constexpr):
    if SEL:
        i = tl.load(sel + i, mask=nm, other=0)
    return X + i[:, None].to(tl.int64) * sx


@triton.jit
def _qgemm_nt(X, Y, W, woff, xoff, sel, R, K, sx, sy, RB: tl.constexpr, QT: tl.constexpr,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, SEL: tl.constexpr):
    e = tl.program_id(0)
    pn = tl.program_id(1)
    pr = tl.program_id(2)
    s = tl.load(xoff + e)
    n_e = tl.load(xoff + e + 1) - s
    if pn * BN >= n_e:
        return
    wbase = W + tl.load(woff + e)
    ns = pn * BN + tl.arange(0, BN)
    nm = ns < n_e
    rows = pr * BR + tl.arange(0, BR)
    px = _xrows(X, sel, s + ns, nm, sx, SEL)
    acc = tl.zeros([BN, BR], dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(px + (k0 + tl.arange(0, BK))[None, :], mask=nm[:, None], other=0.0)
        w = _decode(wbase, rows, k0, RB, QT, BK).to(x.dtype)
        acc += tl.dot(x, tl.trans(w), input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + rows[None, :], acc.to(Y.dtype.element_ty), mask=nm[:, None])


@triton.jit
def _qgemm_nn(X, Y, W, woff, xoff, sel, R, K, sx, sy, RB: tl.constexpr, QT: tl.constexpr,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, SEL: tl.constexpr):
    e = tl.program_id(0)
    pn = tl.program_id(1)
    pk = tl.program_id(2)
    s = tl.load(xoff + e)
    n_e = tl.load(xoff + e + 1) - s
    if pn * BN >= n_e:
        return
    wbase = W + tl.load(woff + e)
    ns = pn * BN + tl.arange(0, BN)
    nm = ns < n_e
    k0 = pk * BK
    px = _xrows(X, sel, s + ns, nm, sx, SEL)
    acc = tl.zeros([BN, BK], dtype=tl.float32)
    for r0 in range(0, R, BR):
        x = tl.load(px + (r0 + tl.arange(0, BR))[None, :], mask=nm[:, None], other=0.0)
        w = _decode(wbase, r0 + tl.arange(0, BR), k0, RB, QT, BK).to(x.dtype)
        acc += tl.dot(x, w, input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + (k0 + tl.arange(0, BK))[None, :], acc.to(Y.dtype.element_ty),
             mask=nm[:, None])


@triton.jit
def _dequant_many(W, OUT, woff, R, K, RB: tl.constexpr, QT: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(0)
    rows = tl.program_id(1) * BR + tl.arange(0, BR)
    k0 = tl.program_id(2) * BK
    w = _decode(W + tl.load(woff + e), rows, k0, RB, QT, BK)
    out = OUT + e.to(tl.int64) * R * K + rows[:, None] * K + (k0 + tl.arange(0, BK))[None, :]
    tl.store(out, w.to(OUT.dtype.element_ty))


@triton.jit
def _ggemm_nt(X, Y, W, xoff, sel, R, K, sx, sy,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, SEL: tl.constexpr):
    e = tl.program_id(0)
    pn = tl.program_id(1)
    pr = tl.program_id(2)
    s = tl.load(xoff + e)
    n_e = tl.load(xoff + e + 1) - s
    if pn * BN >= n_e:
        return
    ns = pn * BN + tl.arange(0, BN)
    nm = ns < n_e
    rows = pr * BR + tl.arange(0, BR)
    px = _xrows(X, sel, s + ns, nm, sx, SEL)
    pw = W + e.to(tl.int64) * R * K + rows[None, :] * K
    acc = tl.zeros([BN, BR], dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(px + ks[None, :], mask=nm[:, None], other=0.0)
        w = tl.load(pw + ks[:, None])
        acc += tl.dot(x, w, input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + rows[None, :], acc.to(Y.dtype.element_ty), mask=nm[:, None])


@triton.jit
def _ggemm_nn(X, Y, W, xoff, sel, R, K, sx, sy,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, SEL: tl.constexpr):
    e = tl.program_id(0)
    pn = tl.program_id(1)
    pk = tl.program_id(2)
    s = tl.load(xoff + e)
    n_e = tl.load(xoff + e + 1) - s
    if pn * BN >= n_e:
        return
    ns = pn * BN + tl.arange(0, BN)
    nm = ns < n_e
    ks = pk * BK + tl.arange(0, BK)
    px = _xrows(X, sel, s + ns, nm, sx, SEL)
    pw = W + e.to(tl.int64) * R * K + ks[None, :]
    acc = tl.zeros([BN, BK], dtype=tl.float32)
    for r0 in range(0, R, BR):
        rs = r0 + tl.arange(0, BR)
        x = tl.load(px + rs[None, :], mask=nm[:, None], other=0.0)
        w = tl.load(pw + rs[:, None] * K)
        acc += tl.dot(x, w, input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + ks[None, :], acc.to(Y.dtype.element_ty), mask=nm[:, None])


def dequant_many(buf: torch.Tensor, woff: torch.Tensor, R: int, K: int, qtype: int, dtype) -> torch.Tensor:
    """Dequantize ``woff.numel()`` equally shaped [R, K] tensors at byte offsets ``woff`` of ``buf`` in one launch."""
    assert qtype in SUPPORTED and K % 256 == 0 and R % 16 == 0
    m = woff.numel()
    out = torch.empty(m, R, K, dtype=dtype, device=buf.device)
    if m:
        _dequant_many[(m, R // 16, K // 128)](buf, out, woff, R, K, RB=K // 256 * BLOCK_BYTES[qtype], QT=qtype,
                                              BR=16, BK=128, num_warps=4)
    return out


def ggemm(x: torch.Tensor, W: torch.Tensor, xoff: torch.Tensor, max_n: int, trans: bool,
          out: torch.Tensor | None = None, sel: torch.Tensor | None = None) -> torch.Tensor:
    """Grouped GEMM: rows ``xoff[e]:xoff[e + 1]`` of ``x`` (of ``x[sel]`` if given) times ``W[e].T`` (``trans``) or
    ``W[e]``; W is [m, R, K]."""
    m, R, K = W.shape
    y = out if out is not None else x.new_empty(x.shape[0] if sel is None else sel.numel(), R if trans else K)
    if m == 0 or max_n == 0:
        return y
    # 4-byte operands double the staging buffers: use the small tiles that also fit GPUs with 64 KiB of shared memory
    low_smem = (x.element_size() > 2 or
                torch.cuda.get_device_properties(x.device).shared_memory_per_block_optin < 80000)
    BN = min(_bn(max_n), 64)
    nt = triton.cdiv(max_n, BN)
    kw = dict(BN=BN, PREC=_prec(x), num_warps=4, num_stages=1 if low_smem else 3, SEL=sel is not None)
    sel = xoff if sel is None else sel
    if trans:
        BR = 128 if R % 128 == 0 and not low_smem else 64
        assert R % BR == 0 and K % 64 == 0
        _ggemm_nt[(m, nt, R // BR)](x, y, W, xoff, sel, R, K, x.stride(0), y.stride(0), BR=BR,
                                    BK=64 if low_smem else 32, **kw)
    else:
        BK = 128 if K % 128 == 0 and not low_smem else 64
        assert K % BK == 0 and R % 64 == 0
        _ggemm_nn[(m, nt, K // BK)](x, y, W, xoff, sel, R, K, x.stride(0), y.stride(0),
                                    BR=64 if low_smem else 32, BK=BK, **kw)
    return y


def _bn(max_n: int) -> int:
    return 16 if max_n <= 16 else 32 if max_n <= 32 else 64 if max_n <= 64 else BN_LARGE


BN_LARGE = 128


def tf32_enabled() -> bool:
    """Whether fp32 cuBLAS matmuls may use TF32. Reads only the new ``fp32_precision`` API: since torch 2.9 the legacy
    ``allow_tf32`` / ``get_float32_matmul_precision`` getters raise once anything in the process (inductor, user code)
    has used the new one, while the new getter also reflects legacy writes."""
    p = torch.backends.cuda.matmul.fp32_precision
    return p == "tf32" or (p == "none" and torch.backends.fp32_precision == "tf32")


def _prec(x: torch.Tensor) -> str:
    return "ieee" if x.dtype == torch.float32 and not tf32_enabled() else "tf32"


def qgemm(x: torch.Tensor, buf: torch.Tensor, woff: torch.Tensor, xoff: torch.Tensor, max_n: int, R: int, K: int,
          qtype: int, trans: bool, out: torch.Tensor | None = None, sel: torch.Tensor | None = None) -> torch.Tensor:
    assert qtype in SUPPORTED and K % 256 == 0 and x.is_contiguous()
    RB = K // 256 * BLOCK_BYTES[qtype]
    m = woff.numel()
    low_smem = x.is_cuda and torch.cuda.get_device_properties(x.device).shared_memory_per_block_optin < 80000
    BN = min(_bn(max_n), 64) if low_smem else _bn(max_n)
    nt = triton.cdiv(max_n, BN)
    N, SEL = (x.shape[0] if sel is None else sel.numel()), sel is not None
    sel = sel if SEL else xoff
    if trans:
        BR, BK = 64, 64
        assert R % BR == 0
        y = out if out is not None else x.new_empty(N, R)
        if m == 0 or max_n == 0:
            return y
        _qgemm_nt[(m, nt, R // BR)](x, y, buf, woff, xoff, sel, R, K, x.stride(0), y.stride(0), RB=RB, QT=qtype,
                                    BN=BN, BR=BR, BK=BK, PREC=_prec(x), SEL=SEL,
                                    num_warps=4 if (low_smem or BN <= 64) else 8, num_stages=1 if low_smem else 2)
    else:
        BR, BK = 64, 64 if low_smem else (128 if K % 128 == 0 else 64)
        assert R % BR == 0
        y = out if out is not None else x.new_empty(N, K)
        if m == 0 or max_n == 0:
            return y
        _qgemm_nn[(m, nt, K // BK)](x, y, buf, woff, xoff, sel, R, K, x.stride(0), y.stride(0), RB=RB, QT=qtype,
                                    BN=BN, BR=BR, BK=BK, PREC=_prec(x), SEL=SEL,
                                    num_warps=4 if low_smem else 8, num_stages=1 if low_smem else (3 if BN <= 64 else 2))
    return y
