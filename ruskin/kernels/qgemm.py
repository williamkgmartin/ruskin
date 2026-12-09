"""Fused dequant + grouped GEMM over ggml-quantized expert weights (Triton)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

Q4_K, Q6_K, IQ4_XS = 12, 14, 23
BLOCK_BYTES = {Q4_K: 144, Q6_K: 210, IQ4_XS: 136}
IQ4_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
IQ4_KV_LO = tl.constexpr(-654466911485192063)
IQ4_KV_HI = tl.constexpr(8167635493787864321)

SUPPORTED = set(BLOCK_BYTES)
FAST = {Q4_K, Q6_K, IQ4_XS}


@triton.jit
def _f16_at(p):
    lo = tl.load(p).to(tl.uint16)
    hi = tl.load(p + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _decode32(wbase, rows, k0, RB: tl.constexpr, QT: tl.constexpr):
    l = tl.arange(0, 32)
    bb: tl.constexpr = 144 if QT == 12 else 210 if QT == 14 else 136
    base = wbase + rows[:, None].to(tl.int64) * RB + (k0 // 256) * bb
    j = (k0 % 256) // 32
    if QT == 12:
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
        n = nib.to(tl.int64)
        b = (tl.where(n >= 8, IQ4_KV_HI, IQ4_KV_LO) >> ((n & 7) * 8)) & 255
        return (d * sc.to(tl.float32)) * tl.where(b >= 128, b - 256, b).to(tl.float32)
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
def _qgemm_nt(X, Y, W, woff, xoff, R, K, sx, sy, RB: tl.constexpr, QT: tl.constexpr,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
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
    acc = tl.zeros([BN, BR], dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + (s + ns)[:, None].to(tl.int64) * sx + (k0 + tl.arange(0, BK))[None, :], mask=nm[:, None], other=0.0)
        w = _decode(wbase, rows, k0, RB, QT, BK).to(x.dtype)
        acc += tl.dot(x, tl.trans(w), input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + rows[None, :], acc.to(Y.dtype.element_ty), mask=nm[:, None])


@triton.jit
def _qgemm_nn(X, Y, W, woff, xoff, R, K, sx, sy, RB: tl.constexpr, QT: tl.constexpr,
              BN: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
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
    acc = tl.zeros([BN, BK], dtype=tl.float32)
    for r0 in range(0, R, BR):
        x = tl.load(X + (s + ns)[:, None].to(tl.int64) * sx + (r0 + tl.arange(0, BR))[None, :], mask=nm[:, None], other=0.0)
        w = _decode(wbase, r0 + tl.arange(0, BR), k0, RB, QT, BK).to(x.dtype)
        acc += tl.dot(x, w, input_precision=PREC)
    tl.store(Y + (s + ns)[:, None].to(tl.int64) * sy + (k0 + tl.arange(0, BK))[None, :], acc.to(Y.dtype.element_ty),
             mask=nm[:, None])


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
          qtype: int, trans: bool, out: torch.Tensor | None = None) -> torch.Tensor:
    assert qtype in SUPPORTED and K % 256 == 0 and x.is_contiguous()
    RB = K // 256 * BLOCK_BYTES[qtype]
    m = woff.numel()
    low_smem = x.is_cuda and torch.cuda.get_device_properties(x.device).shared_memory_per_block_optin < 80000
    BN = min(_bn(max_n), 64) if low_smem else _bn(max_n)
    nt = triton.cdiv(max_n, BN)
    if trans:
        BR, BK = 64, 64
        assert R % BR == 0
        y = out if out is not None else x.new_empty(x.shape[0], R)
        if m == 0 or max_n == 0:
            return y
        _qgemm_nt[(m, nt, R // BR)](x, y, buf, woff, xoff, R, K, x.stride(0), y.stride(0), RB=RB, QT=qtype,
                                    BN=BN, BR=BR, BK=BK, PREC=_prec(x),
                                    num_warps=4 if (low_smem or BN <= 64) else 8, num_stages=1 if low_smem else 2)
    else:
        BR, BK = 64, 64 if low_smem else (128 if K % 128 == 0 else 64)
        assert R % BR == 0
        y = out if out is not None else x.new_empty(x.shape[0], K)
        if m == 0 or max_n == 0:
            return y
        _qgemm_nn[(m, nt, K // BK)](x, y, buf, woff, xoff, R, K, x.stride(0), y.stride(0), RB=RB, QT=qtype,
                                    BN=BN, BR=BR, BK=BK, PREC=_prec(x),
                                    num_warps=4 if low_smem else 8, num_stages=1 if low_smem else (3 if BN <= 64 else 2))
    return y
