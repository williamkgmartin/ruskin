"""Layer-boundary activation compression for host RAM offload (``--act-quant {bf16,fp8,int4}``).

Forward computation stays exact BF16 on the GPU; only layer inputs (and mixer outputs when not recomputing mids)
copied to pinned host RAM are quantized on the GPU before D2H and dequantized after H2D.

- ``bf16``: identity (2.00 B/elem).
- ``fp8``: per-row absmax scaled ``torch.float8_e4m3fn`` + fp32 row scale (1.001 B/elem at H=4096, 2.0x RAM savings).
- ``int4``: per-group-64 FWHT symmetric signed INT4 (2 values/byte) + bf16 group scale (0.531 B/elem, 3.76x savings).
  The scale is rounded *up* to bf16 and the encoder divides by that stored value, so encoder and decoder agree and no
  coefficient clips; bf16 (unlike fp16) keeps tiny groups (< ~5e-4) out of the subnormal range.

Both encoders divide by the scale (``div_rn``) instead of multiplying by ``1 / scale``: for rows with amax below
~5e-36 the scale is subnormal and its reciprocal overflows to inf.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

FORMATS = ("bf16", "fp8", "int4")
_FP8_MAX = 448.0
_INT4_GROUP = 64


@triton.jit
def _round_e4m3(u):
    """Round fp32 ``u`` (|u| <= 448) to the nearest e4m3 value, ties to even, exactly in fp32.

    Triton's fp32 -> float8e4nv cast double-rounds on sm_89 (~0.3% of values land a full e4m3 ulp away from the
    nearest code); after this the cast is exact."""
    bits = u.to(tl.int32, bitcast=True)
    e = tl.maximum(((bits >> 23) & 0xFF) - 127, -6)
    step = ((e - 3 + 127) << 23).to(tl.float32, bitcast=True)
    return libdevice.rint(u / step) * step


@triton.jit
def _fp8_pack_kernel(X, Q, S, H, sx, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    m = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        v = tl.load(X + r * sx + o, mask=o < H, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.abs(v))
    amax = tl.max(m, 0)
    scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    for k0 in range(0, H, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        v = tl.load(X + r * sx + o, mask=o < H, other=0.0).to(tl.float32)
        q = _round_e4m3(tl.minimum(tl.maximum(tl.math.div_rn(v, scale), -448.0), 448.0))
        tl.store(Q + r * H + o, q.to(Q.dtype.element_ty), mask=o < H)
    tl.store(S + r, scale)


@triton.jit
def _fp8_unpack_kernel(Q, S, Y, H, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(S + r)
    v = tl.load(Q + r * H + c, mask=c < H, other=0.0).to(tl.float32)
    tl.store(Y + r * H + c, (v * s).to(Y.dtype.element_ty), mask=c < H)


@triton.jit
def _wht_step(v, outer: tl.constexpr, stride: tl.constexpr):
    x = tl.reshape(v, (outer, 2, stride))
    x = tl.permute(x, (0, 2, 1))
    a, b = tl.split(x)
    x = tl.join(a + b, a - b)
    x = tl.permute(x, (0, 2, 1))
    return tl.reshape(x, (64,))


@triton.jit
def _fwht64(v):
    """In-register 64-point orthonormal Walsh-Hadamard transform (self-inverse)."""
    v = _wht_step(v, 32, 1)
    v = _wht_step(v, 16, 2)
    v = _wht_step(v, 8, 4)
    v = _wht_step(v, 4, 8)
    v = _wht_step(v, 2, 16)
    v = _wht_step(v, 1, 32)
    return v * 0.125


@triton.jit
def _int4_pack_kernel(X, Q, S):
    pid = tl.program_id(0).to(tl.int64)
    v = tl.load(X + pid * 64 + tl.arange(0, 64)).to(tl.float32)
    v = _fwht64(v)
    e, o = tl.split(tl.reshape(v, (32, 2)))
    amax = tl.maximum(tl.max(tl.abs(e), 0), tl.max(tl.abs(o), 0))
    scale = tl.where(amax > 0.0, amax / 7.5, 0.0)
    sb = scale.to(tl.bfloat16)  # round up to bf16: the stored scale is what both sides use
    sb = tl.where(sb.to(tl.float32) < scale, (sb.to(tl.uint16, bitcast=True) + 1).to(tl.bfloat16, bitcast=True), sb)
    sf = sb.to(tl.float32)
    safe = tl.where(sf > 0.0, sf, 1.0)
    qe = tl.minimum(tl.maximum(tl.floor(tl.math.div_rn(e, safe) + 8.0), 0.0), 15.0).to(tl.int32)
    qo = tl.minimum(tl.maximum(tl.floor(tl.math.div_rn(o, safe) + 8.0), 0.0), 15.0).to(tl.int32)
    tl.store(Q + pid * 32 + tl.arange(0, 32), (qe | (qo << 4)).to(tl.uint8))
    tl.store(S + pid, sb)


@triton.jit
def _int4_unpack_kernel(Q, S, Y):
    pid = tl.program_id(0).to(tl.int64)
    s = tl.load(S + pid).to(tl.float32)
    p = tl.load(Q + pid * 32 + tl.arange(0, 32)).to(tl.int32)
    qe = ((p & 0xF).to(tl.float32) - 7.5) * s
    qo = (((p >> 4) & 0xF).to(tl.float32) - 7.5) * s
    v = tl.reshape(tl.join(qe, qo), (64,))
    v = _fwht64(v)
    tl.store(Y + pid * 64 + tl.arange(0, 64), v.to(Y.dtype.element_ty))


def _has_native_fp8(dev: torch.device) -> bool:
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev) >= (8, 9)


def pack_act(x: torch.Tensor, fmt: str):
    """Pack GPU activation tensor ``x [..., H]`` for host offload. Returns ``x`` for ``bf16``, or ``(data, scale)``."""
    if fmt == "bf16":
        return x
    lead = x.shape[:-1]
    H = x.shape[-1]
    M = x.numel() // H
    x2 = x.reshape(M, H)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    if fmt == "fp8":
        if not _has_native_fp8(x.device):
            xf = x2.float()
            amax = xf.abs().amax(dim=-1)
            s = torch.where(amax > 0.0, amax / _FP8_MAX, torch.ones_like(amax))
            q = (xf / s.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            return q.reshape(*lead, H), s.reshape(*lead)
        q = torch.empty(*lead, H, dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty(*lead, dtype=torch.float32, device=x.device)
        if M:
            _fp8_pack_kernel[(M,)](x2, q, s, H, x2.stride(0), BLOCK=min(4096, triton.next_power_of_2(H)), num_warps=4)
        return q, s
    if fmt == "int4":
        assert H % _INT4_GROUP == 0, f"int4 act quant requires H % {_INT4_GROUP} == 0, got {H}"
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        G = H // _INT4_GROUP
        q = torch.empty(*lead, H // 2, dtype=torch.uint8, device=x.device)
        s = torch.empty(*lead, G, dtype=torch.bfloat16, device=x.device)
        if M:
            _int4_pack_kernel[(M * G,)](x2, q, s, num_warps=1)
        return q, s
    raise ValueError(f"unknown act_quant format: {fmt}")


def unpack_act(packed, fmt: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack GPU activation (either a tensor for ``bf16`` or ``(data, scale)`` for ``fp8``/``int4``) to ``dtype``."""
    if fmt == "bf16":
        return packed.to(dtype) if packed.dtype != dtype else packed
    q, s = packed
    lead = q.shape[:-1]
    if fmt == "fp8":
        if not _has_native_fp8(q.device):
            return (q.float() * s.unsqueeze(-1)).to(dtype)
        H = q.shape[-1]
        M = q.numel() // H
        if not q.is_contiguous():
            q = q.contiguous()
        if not s.is_contiguous():
            s = s.contiguous()
        y = torch.empty(*lead, H, dtype=dtype, device=q.device)
        if M:
            BLOCK = 1024
            _fp8_unpack_kernel[(M, triton.cdiv(H, BLOCK))](q, s, y, H, BLOCK=BLOCK, num_warps=4)
        return y
    if fmt == "int4":
        H = q.shape[-1] * 2
        G = H // _INT4_GROUP
        M = s.numel() // G
        if not q.is_contiguous():
            q = q.contiguous()
        if not s.is_contiguous():
            s = s.contiguous()
        y = torch.empty(*lead, H, dtype=dtype, device=q.device)
        if M:
            _int4_unpack_kernel[(M * G,)](q, s, y, num_warps=1)
        return y
    raise ValueError(f"unknown act_quant format: {fmt}")
