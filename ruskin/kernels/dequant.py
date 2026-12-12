"""Standalone, bit-exact Triton GPU dequantization kernels for ggml block formats.

Zero dependency on FreeToken, tvm-ffi, or CUDA-13-only prebuilt wheels: works across PyTorch 2.x + Triton 3.x on
any NVIDIA GPU. Covers all 19 ggml quantization formats used by Qwen4, Inkling 2 Mini, Qwen3.5/3.6, Qwen3-Next,
Qwen3-MoE, and FP4 models:

  Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
  Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
  IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS,
  MXFP4, NVFP4

Every kernel matches ``gguf.quants.dequantize`` bit-for-bit in float32 (and exact float32->bf16/fp16 rounding).
"""
from __future__ import annotations

import functools
import numpy as np
import torch
import triton
import triton.language as tl

# Register-packed 16-entry signed int8 LUTs (zero memory lookups!)
_IQ4_KV_LO = tl.constexpr(-654466911485192063)
_IQ4_KV_HI = tl.constexpr(8167635493787864321)
_FP4_KV_LO = tl.constexpr(866949542568919296)
_FP4_KV_HI = tl.constexpr(-794609369730842880)


@functools.cache
def _tables(device_str: str) -> dict[str, torch.Tensor]:
    """Lazily build and cache compact GPU constant tables derived directly from ``gguf.quants``."""
    from ..third_party import gguf
    from ..third_party.gguf import quants as q

    dev = torch.device(device_str)
    # Trigger lazy grid construction in gguf.quants
    for name in ("IQ3_S", "IQ2_S", "IQ3_XXS", "IQ2_XS", "IQ2_XXS"):
        qt = getattr(gguf.GGMLQuantizationType, name)
        _, ts = gguf.GGML_QUANT_SIZES[qt]
        q.dequantize(np.zeros((1, ts), dtype=np.uint8), qt)

    def pack_u32(grid_f32: np.ndarray) -> torch.Tensor:
        g = np.ascontiguousarray(grid_f32.reshape(-1, 4).astype(np.uint8))
        return torch.from_numpy(g.view(np.uint32).reshape(-1).astype(np.int32)).to(dev)

    def pack_u64(grid_f32: np.ndarray) -> torch.Tensor:
        g = np.ascontiguousarray(grid_f32.reshape(-1, 8).astype(np.uint8))
        return torch.from_numpy(g.view(np.int64).reshape(-1)).to(dev)

    ue4m3 = q.NVFP4.ue4m3_to_fp32(np.arange(256, dtype=np.uint8)).astype(np.float32)
    ksigns = np.frombuffer(q.IQ2_XXS.ksigns, dtype=np.uint8).copy()

    return {
        "ue4m3": torch.from_numpy(ue4m3).to(dev),
        "ksigns": torch.from_numpy(ksigns).to(dev),
        "iq3_s": pack_u32(q.IQ3_S.grid),
        "iq3_xxs": pack_u32(q.IQ3_XXS.grid),
        "iq2_s": pack_u64(q.IQ2_S.grid),
        "iq2_xs": pack_u64(q.IQ2_XS.grid),
        "iq2_xxs": pack_u64(q.IQ2_XXS.grid),
    }


@triton.jit
def _f16_le(ptr, mask):
    lo = tl.load(ptr, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(ptr + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _u16_le(ptr, mask):
    lo = tl.load(ptr, mask=mask, other=0).to(tl.int32)
    hi = tl.load(ptr + 1, mask=mask, other=0).to(tl.int32)
    return lo | (hi << 8)


@triton.jit
def _u32_le(ptr, mask):
    b0 = tl.load(ptr, mask=mask, other=0).to(tl.uint32)
    b1 = tl.load(ptr + 1, mask=mask, other=0).to(tl.uint32)
    b2 = tl.load(ptr + 2, mask=mask, other=0).to(tl.uint32)
    b3 = tl.load(ptr + 3, mask=mask, other=0).to(tl.uint32)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@triton.jit
def _lut16_i8(nib, LO: tl.constexpr, HI: tl.constexpr):
    n = nib.to(tl.int64)
    b = (tl.where(n >= 8, HI, LO) >> ((n & 7) * 8)) & 255
    return tl.where(b >= 128, b - 256, b).to(tl.float32)


# ---------------------------------------------------------------------------- small-block formats (32 / 64 vals)

@triton.jit
def _deq_q4_0(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 18
    d = _f16_le(base, bm)
    qb = tl.load(base + 2 + l, mask=bm, other=0).to(tl.int32)
    v0 = ((qb & 15) - 8).to(tl.float32) * d
    v1 = ((qb >> 4) - 8).to(tl.float32) * d
    tl.store(OUT + b * 32 + l, v0.to(OUT.dtype.element_ty), mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v1.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q4_1(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 20
    d = _f16_le(base, bm)
    m = _f16_le(base + 2, bm)
    qb = tl.load(base + 4 + l, mask=bm, other=0).to(tl.int32)
    v0 = (qb & 15).to(tl.float32) * d + m
    v1 = (qb >> 4).to(tl.float32) * d + m
    tl.store(OUT + b * 32 + l, v0.to(OUT.dtype.element_ty), mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v1.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q5_0(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 22
    d = _f16_le(base, bm)
    qh = _u32_le(base + 2, bm)
    qb = tl.load(base + 6 + l, mask=bm, other=0).to(tl.int32)
    h0 = ((qh >> l.to(tl.uint32)) & 1).to(tl.int32) << 4
    h1 = ((qh >> (l + 16).to(tl.uint32)) & 1).to(tl.int32) << 4
    v0 = (((qb & 15) | h0) - 16).to(tl.float32) * d
    v1 = (((qb >> 4) | h1) - 16).to(tl.float32) * d
    tl.store(OUT + b * 32 + l, v0.to(OUT.dtype.element_ty), mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v1.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q5_1(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 24
    d = _f16_le(base, bm)
    m = _f16_le(base + 2, bm)
    qh = _u32_le(base + 4, bm)
    qb = tl.load(base + 8 + l, mask=bm, other=0).to(tl.int32)
    h0 = ((qh >> l.to(tl.uint32)) & 1).to(tl.int32) << 4
    h1 = ((qh >> (l + 16).to(tl.uint32)) & 1).to(tl.int32) << 4
    v0 = ((qb & 15) | h0).to(tl.float32) * d + m
    v1 = ((qb >> 4) | h1).to(tl.float32) * d + m
    tl.store(OUT + b * 32 + l, v0.to(OUT.dtype.element_ty), mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v1.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q2_k(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    base = RAW + b * 84
    d = _f16_le(base + 80, bm)
    dmin = _f16_le(base + 82, bm)
    # 16 sub-blocks of 16 values: scales[0..15] has 4-bit scale (lo) and 4-bit min (hi)
    sb = i // 16
    sc_b = tl.load(base + sb, mask=bm, other=0).to(tl.int32)
    sc = (sc_b & 15).to(tl.float32)
    mn = (sc_b >> 4).to(tl.float32)
    # Two 128-val halves, each using 32 bytes of qs:
    # shift = 0,2,4,6 for 32-val quarters within each 128-val half
    half = i // 128
    in_half = i % 128
    q_quarter = in_half // 32
    q_idx = in_half % 32
    qbyte = tl.load(base + 16 + half * 32 + q_idx, mask=bm, other=0).to(tl.int32)
    q = ((qbyte >> (2 * q_quarter)) & 3).to(tl.float32)
    val = (d * sc) * q - (dmin * mn)
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q8_0(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 32)[None, :]
    base = RAW + b * 34
    d = _f16_le(base, bm)
    x = tl.load(base + 2 + l, mask=bm, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    tl.store(OUT + b * 32 + l, (x * d).to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q2_0(RAW, OUT, n_blocks, BPB: tl.constexpr):
    # 64 values: f16 d, then 16 bytes of 2-bit codes, element j in byte j // 4 at bits 2 * (j % 4); value (code - 1) * d
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 18
    d = _f16_le(base, bm)
    qb = tl.load(base + 2 + l, mask=bm, other=0).to(tl.int32)
    for s in tl.static_range(4):
        v = (((qb >> (2 * s)) & 3) - 1).to(tl.float32) * d
        tl.store(OUT + b * 64 + l * 4 + s, v.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_iq4_nl(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 18
    d = _f16_le(base, bm)
    qb = tl.load(base + 2 + l, mask=bm, other=0).to(tl.int32)
    v_lo = (d * _lut16_i8(qb & 15, _IQ4_KV_LO, _IQ4_KV_HI)).to(OUT.dtype.element_ty)
    v_hi = (d * _lut16_i8(qb >> 4, _IQ4_KV_LO, _IQ4_KV_HI)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 32 + l, v_lo, mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v_hi, mask=bm)


@triton.jit
def _deq_mxfp4(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l = tl.arange(0, 16)[None, :]
    base = RAW + b * 17
    e = tl.load(base, mask=bm, other=0).to(tl.uint32)
    bits = tl.where(e < 2, (tl.full(e.shape, 0x00200000, tl.uint32) << e), (e - 1) << 23)
    d = bits.to(tl.float32, bitcast=True)
    qb = tl.load(base + 1 + l, mask=bm, other=0).to(tl.int32)
    v_lo = (d * _lut16_i8(qb & 15, _FP4_KV_LO, _FP4_KV_HI)).to(OUT.dtype.element_ty)
    v_hi = (d * _lut16_i8(qb >> 4, _FP4_KV_LO, _FP4_KV_HI)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 32 + l, v_lo, mask=bm)
    tl.store(OUT + b * 32 + 16 + l, v_hi, mask=bm)


@triton.jit
def _deq_nvfp4(RAW, OUT, UE4M3, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    l32 = tl.arange(0, 32)[None, :]
    sb = l32 >> 3       # 0..3
    lane = l32 & 7      # 0..7
    base = RAW + b * 36
    d32 = _u32_le(base, bm)
    d_byte = ((d32 >> (8 * sb).to(tl.uint32)) & 0xFF).to(tl.int32)
    d = tl.load(UE4M3 + d_byte)
    qb = tl.load(base + 4 + l32, mask=bm, other=0).to(tl.int32)
    v_lo = (d * _lut16_i8(qb & 15, _FP4_KV_LO, _FP4_KV_HI)).to(OUT.dtype.element_ty)
    v_hi = (d * _lut16_i8(qb >> 4, _FP4_KV_LO, _FP4_KV_HI)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 64 + sb * 16 + lane, v_lo, mask=bm)
    tl.store(OUT + b * 64 + sb * 16 + 8 + lane, v_hi, mask=bm)


# ---------------------------------------------------------------------------- K-quant super-blocks (256 vals)

@triton.jit
def _deq_q4_k(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i128 = tl.arange(0, 128)[None, :]
    g = i128 >> 5       # 0..3 (pair of sub-blocks: j_lo=2g, j_hi=2g+1)
    l = i128 & 31
    base = RAW + b * 144
    d = _f16_le(base, bm)
    dmin = _f16_le(base + 2, bm)
    s0 = _u32_le(base + 4, bm)
    s1 = _u32_le(base + 8, bm)
    s2 = _u32_le(base + 12, bm)
    # Sub-block j_lo = 2*g (even: 0, 2, 4, 6) and j_hi = 2*g + 1 (odd: 1, 3, 5, 7)
    j0 = 2 * g
    j1 = j0 + 1
    sh0 = (8 * (j0 & 3)).to(tl.uint32)
    sh1 = (8 * (j1 & 3)).to(tl.uint32)
    b0_lo = (s0 >> sh0) & 0xFF
    b1_lo = (s1 >> sh0) & 0xFF
    b2_lo = (s2 >> sh0) & 0xFF
    sc0 = tl.where(j0 < 4, b0_lo & 63, (b2_lo & 15) | ((b0_lo >> 6) << 4)).to(tl.float32)
    mn0 = tl.where(j0 < 4, b1_lo & 63, (b2_lo >> 4) | ((b1_lo >> 6) << 4)).to(tl.float32)
    b0_hi = (s0 >> sh1) & 0xFF
    b1_hi = (s1 >> sh1) & 0xFF
    b2_hi = (s2 >> sh1) & 0xFF
    sc1 = tl.where(j1 < 4, b0_hi & 63, (b2_hi & 15) | ((b0_hi >> 6) << 4)).to(tl.float32)
    mn1 = tl.where(j1 < 4, b1_hi & 63, (b2_hi >> 4) | ((b1_hi >> 6) << 4)).to(tl.float32)
    qb = tl.load(base + 16 + i128, mask=bm, other=0).to(tl.int32)
    v0 = ((d * sc0) * (qb & 15).to(tl.float32) - (dmin * mn0)).to(OUT.dtype.element_ty)
    v1 = ((d * sc1) * (qb >> 4).to(tl.float32) - (dmin * mn1)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 256 + g * 64 + l, v0, mask=bm)
    tl.store(OUT + b * 256 + g * 64 + 32 + l, v1, mask=bm)


@triton.jit
def _deq_q5_k(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i128 = tl.arange(0, 128)[None, :]
    g = i128 >> 5
    l = i128 & 31
    base = RAW + b * 176
    d = _f16_le(base, bm)
    dmin = _f16_le(base + 2, bm)
    s0 = _u32_le(base + 4, bm)
    s1 = _u32_le(base + 8, bm)
    s2 = _u32_le(base + 12, bm)
    j0 = 2 * g
    j1 = j0 + 1
    sh0 = (8 * (j0 & 3)).to(tl.uint32)
    sh1 = (8 * (j1 & 3)).to(tl.uint32)
    b0_lo = (s0 >> sh0) & 0xFF
    b1_lo = (s1 >> sh0) & 0xFF
    b2_lo = (s2 >> sh0) & 0xFF
    sc0 = tl.where(j0 < 4, b0_lo & 63, (b2_lo & 15) | ((b0_lo >> 6) << 4)).to(tl.float32)
    mn0 = tl.where(j0 < 4, b1_lo & 63, (b2_lo >> 4) | ((b1_lo >> 6) << 4)).to(tl.float32)
    b0_hi = (s0 >> sh1) & 0xFF
    b1_hi = (s1 >> sh1) & 0xFF
    b2_hi = (s2 >> sh1) & 0xFF
    sc1 = tl.where(j1 < 4, b0_hi & 63, (b2_hi & 15) | ((b0_hi >> 6) << 4)).to(tl.float32)
    mn1 = tl.where(j1 < 4, b1_hi & 63, (b2_hi >> 4) | ((b1_hi >> 6) << 4)).to(tl.float32)
    qh_b = tl.load(base + 16 + l, mask=bm, other=0).to(tl.int32)
    qb = tl.load(base + 48 + i128, mask=bm, other=0).to(tl.int32)
    q0 = ((qb & 15) | (((qh_b >> j0) & 1) << 4)).to(tl.float32)
    q1 = ((qb >> 4) | (((qh_b >> j1) & 1) << 4)).to(tl.float32)
    v0 = ((d * sc0) * q0 - (dmin * mn0)).to(OUT.dtype.element_ty)
    v1 = ((d * sc1) * q1 - (dmin * mn1)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 256 + g * 64 + l, v0, mask=bm)
    tl.store(OUT + b * 256 + g * 64 + 32 + l, v1, mask=bm)


@triton.jit
def _deq_q6_k(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i128 = tl.arange(0, 128)[None, :]
    half = i128 >> 6    # 0..1
    q2 = (i128 >> 5) & 1  # 0..1 (qu_lo=q2, qu_hi=q2+2)
    l = i128 & 31
    base = RAW + b * 210
    d = _f16_le(base + 208, bm)
    ql_b = tl.load(base + i128, mask=bm, other=0).to(tl.int32)
    qh_b = tl.load(base + 128 + 32 * half + l, mask=bm, other=0).to(tl.int32)
    sb_lo = 8 * half + 2 * q2 + (l >> 4)
    sb_hi = sb_lo + 4
    sc_lo = tl.load(base + 192 + sb_lo, mask=bm, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    sc_hi = tl.load(base + 192 + sb_hi, mask=bm, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    q_lo = ((ql_b & 15) | (((qh_b >> (2 * q2)) & 3) << 4)) - 32
    q_hi = ((ql_b >> 4) | (((qh_b >> (2 * q2 + 4)) & 3) << 4)) - 32
    tl.store(OUT + b * 256 + 128 * half + 32 * q2 + l, ((d * sc_lo) * q_lo.to(tl.float32)).to(OUT.dtype.element_ty), mask=bm)
    tl.store(OUT + b * 256 + 128 * half + 32 * (q2 + 2) + l, ((d * sc_hi) * q_hi.to(tl.float32)).to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_q3_k(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 4
    l32 = i & 31
    grp = i >> 7
    shift2 = ((i & 127) >> 5) * 2
    bit_h = i >> 5
    base = RAW + b * 110
    d = _f16_le(base + 108, bm)
    lsc = (tl.load(base + 96 + (sb & 7), mask=bm, other=0).to(tl.int32) >> (4 * (sb >> 3))) & 15
    hsc = (tl.load(base + 104 + (sb & 3), mask=bm, other=0).to(tl.int32) >> (2 * (sb >> 2))) & 3
    sc = ((lsc | (hsc << 4)) - 32).to(tl.float32)
    ql = (tl.load(base + 32 + 32 * grp + l32, mask=bm, other=0).to(tl.int32) >> shift2) & 3
    qh = ((tl.load(base + l32, mask=bm, other=0).to(tl.int32) >> bit_h) & 1) ^ 1
    q = (ql - (qh << 2)).to(tl.float32)
    val = (d * sc) * q
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


# ---------------------------------------------------------------------------- IQ super-blocks (256 vals)

@triton.jit
def _deq_iq4_xs(RAW, OUT, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i128 = tl.arange(0, 128)[None, :]
    j = i128 >> 4       # 0..7
    l16 = i128 & 15     # 0..15
    base = RAW + b * 136
    d = _f16_le(base, bm)
    sh = _u16_le(base + 2, bm)
    sl32 = _u32_le(base + 4, bm)
    sl = ((sl32 >> (4 * j).to(tl.uint32)) & 15).to(tl.int32)
    sc = (sl | (((sh >> (2 * j)) & 3) << 4)) - 32
    dl = d * sc.to(tl.float32)
    qb = tl.load(base + 8 + i128, mask=bm, other=0).to(tl.int32)
    v_lo = (dl * _lut16_i8(qb & 15, _IQ4_KV_LO, _IQ4_KV_HI)).to(OUT.dtype.element_ty)
    v_hi = (dl * _lut16_i8(qb >> 4, _IQ4_KV_LO, _IQ4_KV_HI)).to(OUT.dtype.element_ty)
    tl.store(OUT + b * 256 + j * 32 + l16, v_lo, mask=bm)
    tl.store(OUT + b * 256 + j * 32 + 16 + l16, v_hi, mask=bm)


@triton.jit
def _deq_iq3_s(RAW, OUT, GRID, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 5
    g4 = i >> 2
    lane4 = i & 3
    g8 = i >> 3
    lane8 = i & 7
    base = RAW + b * 110
    d = _f16_le(base, bm)
    sc_b = tl.load(base + 106 + (sb >> 1), mask=bm, other=0).to(tl.int32)
    sc = ((sc_b >> (4 * (sb & 1))) & 15).to(tl.float32)
    db = d * (1.0 + 2.0 * sc)
    qs_b = tl.load(base + 2 + g4, mask=bm, other=0).to(tl.int32)
    qh_b = tl.load(base + 66 + (g4 >> 3), mask=bm, other=0).to(tl.int32)
    gidx = qs_b | (((qh_b >> (g4 & 7)) & 1) << 8)
    packed = tl.load(GRID + gidx).to(tl.uint32, bitcast=True)
    gv = ((packed >> (8 * lane4).to(tl.uint32)) & 0xFF).to(tl.float32)
    sb_sgn = tl.load(base + 74 + g8, mask=bm, other=0).to(tl.int32)
    sgn = tl.where(((sb_sgn >> lane8) & 1) == 0, 1.0, -1.0)
    val = (db * gv) * sgn
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_iq2_s(RAW, OUT, GRID, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 4
    g8 = i >> 3
    lane8 = i & 7
    base = RAW + b * 82
    d = _f16_le(base, bm)
    sc_b = tl.load(base + 74 + (sb >> 1), mask=bm, other=0).to(tl.int32)
    sc = ((sc_b >> (4 * (sb & 1))) & 15).to(tl.float32)
    db = d * (0.5 + sc) * 0.25
    qs_b = tl.load(base + 2 + g8, mask=bm, other=0).to(tl.int32)
    qh_b = tl.load(base + 66 + (g8 >> 2), mask=bm, other=0).to(tl.int32)
    gidx = qs_b | (((qh_b >> (2 * (g8 & 3))) & 3) << 8)
    packed = tl.load(GRID + gidx).to(tl.uint64, bitcast=True)
    gv = ((packed >> (8 * lane8).to(tl.uint64)) & 0xFF).to(tl.float32)
    sb_sgn = tl.load(base + 34 + g8, mask=bm, other=0).to(tl.int32)
    sgn = tl.where(((sb_sgn >> lane8) & 1) == 0, 1.0, -1.0)
    val = (db * gv) * sgn
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_iq3_xxs(RAW, OUT, GRID, KSIGNS, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 5
    g4 = i >> 2
    lane4 = i & 3
    g8_sb = (i & 31) >> 3
    lane8 = i & 7
    base = RAW + b * 98
    d = _f16_le(base, bm)
    sc32 = _u32_le(base + 66 + 4 * sb, bm)
    db = d * (0.5 + (sc32 >> 28).to(tl.float32)) * 0.5
    sidx = ((sc32 >> (7 * g8_sb).to(tl.uint32)) & 0x7F).to(tl.int32)
    sbyte = tl.load(KSIGNS + sidx).to(tl.int32)
    sgn = tl.where(((sbyte >> lane8) & 1) == 0, 1.0, -1.0)
    gidx = tl.load(base + 2 + g4, mask=bm, other=0).to(tl.int32)
    packed = tl.load(GRID + gidx).to(tl.uint32, bitcast=True)
    gv = ((packed >> (8 * lane4).to(tl.uint32)) & 0xFF).to(tl.float32)
    val = (db * gv) * sgn
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_iq2_xs(RAW, OUT, GRID, KSIGNS, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 4
    g8 = i >> 3
    lane8 = i & 7
    base = RAW + b * 74
    d = _f16_le(base, bm)
    sc_b = tl.load(base + 66 + (sb >> 1), mask=bm, other=0).to(tl.int32)
    sc = ((sc_b >> (4 * (sb & 1))) & 15).to(tl.float32)
    db = d * (0.5 + sc) * 0.25
    q16 = _u16_le(base + 2 + 2 * g8, bm)
    gidx = q16 & 511
    sidx = q16 >> 9
    sbyte = tl.load(KSIGNS + sidx).to(tl.int32)
    sgn = tl.where(((sbyte >> lane8) & 1) == 0, 1.0, -1.0)
    packed = tl.load(GRID + gidx).to(tl.uint64, bitcast=True)
    gv = ((packed >> (8 * lane8).to(tl.uint64)) & 0xFF).to(tl.float32)
    val = (db * gv) * sgn
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


@triton.jit
def _deq_iq2_xxs(RAW, OUT, GRID, KSIGNS, n_blocks, BPB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid * BPB + tl.arange(0, BPB)[:, None]
    bm = b < n_blocks
    i = tl.arange(0, 256)[None, :]
    sb = i >> 5
    g8_sb = (i & 31) >> 3
    lane8 = i & 7
    base = RAW + b * 66
    d = _f16_le(base, bm)
    w1 = _u32_le(base + 2 + 8 * sb + 4, bm)
    db = d * (0.5 + (w1 >> 28).to(tl.float32)) * 0.25
    sidx = ((w1 >> (7 * g8_sb).to(tl.uint32)) & 0x7F).to(tl.int32)
    sbyte = tl.load(KSIGNS + sidx).to(tl.int32)
    sgn = tl.where(((sbyte >> lane8) & 1) == 0, 1.0, -1.0)
    gidx = tl.load(base + 2 + 8 * sb + g8_sb, mask=bm, other=0).to(tl.int32)
    packed = tl.load(GRID + gidx).to(tl.uint64, bitcast=True)
    gv = ((packed >> (8 * lane8).to(tl.uint64)) & 0xFF).to(tl.float32)
    val = (db * gv) * sgn
    tl.store(OUT + b * 256 + i, val.to(OUT.dtype.element_ty), mask=bm)


# ---------------------------------------------------------------------------- dispatch

# ggml type ids
F32, F16, BF16 = 0, 1, 30
Q4_0, Q4_1, Q5_0, Q5_1 = 2, 3, 6, 7
Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 8, 10, 11, 12, 13, 14
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS = 16, 17, 18, 20, 21, 22, 23
MXFP4, NVFP4, Q2_0 = 39, 40, 42

BLOCK: dict[int, tuple[int, int]] = {
    F32: (1, 4),
    F16: (1, 2),
    BF16: (1, 2),
    Q4_0: (32, 18),
    Q4_1: (32, 20),
    Q5_0: (32, 22),
    Q5_1: (32, 24),
    Q8_0: (32, 34),
    Q2_K: (256, 84),
    Q3_K: (256, 110),
    Q4_K: (256, 144),
    Q5_K: (256, 176),
    Q6_K: (256, 210),
    IQ2_XXS: (256, 66),
    IQ2_XS: (256, 74),
    IQ3_XXS: (256, 98),
    IQ4_NL: (32, 18),
    IQ3_S: (256, 110),
    IQ2_S: (256, 82),
    IQ4_XS: (256, 136),
    MXFP4: (32, 17),
    NVFP4: (64, 36),
    Q2_0: (64, 18),
}


def dequantize_cuda(raw_flat: torch.Tensor, qtype: int, n_blocks: int, out_flat: torch.Tensor) -> None:
    """Dequantize ``n_blocks`` contiguous blocks of ``qtype`` from ``raw_flat`` (uint8 CUDA) into ``out_flat``."""
    if n_blocks == 0:
        return
    if qtype == Q4_0:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_q4_0[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q4_1:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_q4_1[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q5_0:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_q5_0[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q5_1:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_q5_1[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q2_K:
        bpb = 4
        _deq_q2_k[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=4)
    elif qtype == Q8_0:
        bpb = 16 if n_blocks >= 4096 else 8
        _deq_q8_0[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ4_NL:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_iq4_nl[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q2_0:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_q2_0[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == MXFP4:
        bpb, nw = (32, 8) if n_blocks >= 4096 else (8, 2)
        _deq_mxfp4[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == NVFP4:
        bpb = 4
        t = _tables(str(raw_flat.device))
        _deq_nvfp4[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["ue4m3"], n_blocks, BPB=bpb, num_warps=4)
    elif qtype == Q4_K:
        bpb = 4
        _deq_q4_k[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=4)
    elif qtype == Q5_K:
        bpb = 4
        _deq_q5_k[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=4)
    elif qtype == Q6_K:
        bpb, nw = (4, 8) if n_blocks >= 512 else (2, 4)
        _deq_q6_k[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == Q3_K:
        bpb = 2
        _deq_q3_k[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ4_XS:
        bpb, nw = (8, 8) if n_blocks >= 1024 else (2, 4)
        _deq_iq4_xs[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, n_blocks, BPB=bpb, num_warps=nw)
    elif qtype == IQ3_S:
        bpb = 2
        t = _tables(str(raw_flat.device))
        _deq_iq3_s[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["iq3_s"], n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ2_S:
        bpb = 2
        t = _tables(str(raw_flat.device))
        _deq_iq2_s[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["iq2_s"], n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ3_XXS:
        bpb = 2
        t = _tables(str(raw_flat.device))
        _deq_iq3_xxs[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["iq3_xxs"], t["ksigns"], n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ2_XS:
        bpb = 2
        t = _tables(str(raw_flat.device))
        _deq_iq2_xs[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["iq2_xs"], t["ksigns"], n_blocks, BPB=bpb, num_warps=4)
    elif qtype == IQ2_XXS:
        bpb = 2
        t = _tables(str(raw_flat.device))
        _deq_iq2_xxs[(triton.cdiv(n_blocks, bpb),)](raw_flat, out_flat, t["iq2_xxs"], t["ksigns"], n_blocks, BPB=bpb, num_warps=4)
    else:
        raise NotImplementedError(f"unsupported ggml qtype {qtype}")
