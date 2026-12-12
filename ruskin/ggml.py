"""Standalone GPU/CPU dequantization for ggml quantized tensors.

Uses ruskin's standalone Triton kernels (``ruskin/kernels/dequant.py``) on CUDA — no FreeToken, tvm-ffi, or nvcc
toolchain required — and the vendored ``gguf.quants.dequantize`` (ruskin/third_party/gguf) on CPU.
"""
from __future__ import annotations

import torch

from .kernels.dequant import (
    BF16,
    BLOCK,
    F16,
    F32,
    IQ2_S,
    IQ2_XS,
    IQ2_XXS,
    IQ3_S,
    IQ3_XXS,
    IQ4_NL,
    IQ4_XS,
    MXFP4,
    NVFP4,
    Q2_K,
    Q3_K,
    Q4_0,
    Q4_1,
    Q4_K,
    Q5_0,
    Q5_1,
    Q5_K,
    Q6_K,
    Q8_0,
    Q2_0,
    dequantize_cuda,
)

__all__ = [
    "F32", "F16", "BF16",
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS",
    "MXFP4", "NVFP4", "Q2_0",
    "BLOCK", "row_bytes", "dequantize",
]


def row_bytes(qtype: int, k: int) -> int:
    n, b = BLOCK[qtype]
    assert k % n == 0, f"k={k} is not divisible by block size {n} for qtype {qtype}"
    return (k // n) * b


def dequantize(raw: torch.Tensor, qtype: int, k: int, dtype: torch.dtype = torch.bfloat16,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """``raw``: uint8 tensor holding whole rows (any shape whose last dim is row_bytes, or flat).
    Returns ``[rows, k]`` in ``dtype``, always new memory (or ``out``): never a view of ``raw``.
    """
    if out is not None and qtype not in (F32, F16, BF16) and not out.is_contiguous():
        # the kernels write a flat contiguous block: a strided ``out`` would be over-run (or, after reshape's
        # silent copy, never written), so go through a temporary
        return out.copy_(dequantize(raw, qtype, k, out.dtype).view(out.shape))
    if qtype in (F32, F16, BF16):
        src = {F32: torch.float32, F16: torch.float16, BF16: torch.bfloat16}[qtype]
        flat = raw.contiguous().reshape(-1)
        if flat.storage_offset() % src.itemsize:  # bytes at an unaligned offset cannot be reinterpreted in place
            flat = flat.clone()
        w = flat.view(src).view(-1, k)
        return w.to(dtype, copy=True) if out is None else out.copy_(w)
    rb = row_bytes(qtype, k)
    raw2 = raw.contiguous().reshape(-1, rb)
    rows = raw2.shape[0]
    if not raw2.is_cuda:
        import numpy as np

        from .third_party import gguf

        arr = gguf.quants.dequantize(np.ascontiguousarray(raw2.numpy()), gguf.GGMLQuantizationType(qtype))
        res = torch.from_numpy(arr.reshape(rows, k).astype(np.float32)).to(dtype)
        return res if out is None else out.copy_(res)
    if out is None:
        out = torch.empty(rows, k, dtype=dtype, device=raw2.device)
    bs, _ = BLOCK[qtype]
    n_blocks = (rows * k) // bs
    dequantize_cuda(raw2.reshape(-1), qtype, n_blocks, out.reshape(-1))
    return out
