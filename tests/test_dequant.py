"""Bit-exactness and edge-case tests for ruskin's standalone Triton GPU dequantization kernels."""
from __future__ import annotations

import gguf
import numpy as np
import pytest
import torch

from ruskin import ggml

pytestmark = pytest.mark.gpu

ALL_QUANT_TYPES = [
    ("Q8_0", ggml.Q8_0),
    ("Q3_K", ggml.Q3_K),
    ("Q4_K", ggml.Q4_K),
    ("Q5_K", ggml.Q5_K),
    ("Q6_K", ggml.Q6_K),
    ("IQ2_XXS", ggml.IQ2_XXS),
    ("IQ2_XS", ggml.IQ2_XS),
    ("IQ3_XXS", ggml.IQ3_XXS),
    ("IQ4_NL", ggml.IQ4_NL),
    ("IQ3_S", ggml.IQ3_S),
    ("IQ2_S", ggml.IQ2_S),
    ("IQ4_XS", ggml.IQ4_XS),
    ("MXFP4", ggml.MXFP4),
    ("NVFP4", ggml.NVFP4),
]


def _make_valid_blocks(qtype: int, n_blocks: int, seed: int) -> np.ndarray:
    """Random quantized blocks with finite fp16 scale fields (no NaN/Inf scales) plus edge-case patterns."""
    rng = np.random.default_rng(seed)
    _, tb = ggml.BLOCK[qtype]
    raw = rng.integers(0, 256, size=(n_blocks, tb), dtype=np.uint8)
    # Replace fp16 scale bytes with finite normal/subnormal fp16 values (including negative & zero)
    scales = rng.uniform(-2.0, 2.0, size=(n_blocks, 2)).astype(np.float16)
    scales[0] = np.float16(0.0)
    if n_blocks > 1:
        scales[1] = np.float16(-1e-4)
    if n_blocks > 2:
        scales[2] = np.float16(1e-6)  # subnormal fp16
    sbytes = scales.view(np.uint8)
    if qtype in (ggml.Q8_0, ggml.IQ4_NL, ggml.IQ4_XS, ggml.IQ3_S, ggml.IQ2_S, ggml.IQ3_XXS, ggml.IQ2_XS, ggml.IQ2_XXS):
        raw[:, 0:2] = sbytes[:, 0:2]
    elif qtype in (ggml.Q4_K, ggml.Q5_K):
        raw[:, 0:4] = sbytes[:, 0:4]
    elif qtype == ggml.Q6_K:
        raw[:, 208:210] = sbytes[:, 0:2]
    elif qtype == ggml.Q3_K:
        raw[:, 108:110] = sbytes[:, 0:2]
    elif qtype == ggml.NVFP4:
        # Exercise every byte 0..255 including 0x00, 0x7F, subnormals, and bit-7 set
        all_bytes = np.arange(256, dtype=np.uint8)
        for i in range(min(n_blocks, 64)):
            raw[i, 0:4] = all_bytes[4 * i : 4 * i + 4]
    elif qtype == ggml.MXFP4:
        # Exercise e=0, 1, 2, ..., 250 (251..254 * 12 overflows fp32 to inf; 255 is NaN)
        raw[: min(n_blocks, 251), 0] = np.arange(min(n_blocks, 251), dtype=np.uint8)
        raw[:, 0] = np.minimum(raw[:, 0], 250)
    return np.ascontiguousarray(raw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name,qtype", ALL_QUANT_TYPES)
@pytest.mark.parametrize("rows,k_mult", [(1, 1), (3, 1), (17, 3), (64, 8)])
def test_dequant_bit_exact_fp32_and_bf16(name: str, qtype: int, rows: int, k_mult: int):
    bs, _ = ggml.BLOCK[qtype]
    k = bs * k_mult
    n_blocks = rows * k_mult
    raw_np = _make_valid_blocks(qtype, n_blocks, seed=1000 + qtype * 31 + rows)
    ref_np = gguf.quants.dequantize(raw_np, gguf.GGMLQuantizationType(qtype)).reshape(rows, k).astype(np.float32)
    ref_f32 = torch.from_numpy(ref_np).cuda()

    raw_gpu = torch.from_numpy(raw_np.reshape(rows, -1)).cuda()
    got_f32 = ggml.dequantize(raw_gpu, qtype, k, torch.float32)
    assert got_f32.shape == (rows, k)
    max_err = (got_f32 - ref_f32).abs().max().item()
    assert max_err == 0.0, f"{name} ({rows}x{k}): max_abs_err={max_err}"

    got_bf16 = ggml.dequantize(raw_gpu, qtype, k, torch.bfloat16)
    assert torch.equal(got_bf16, ref_f32.to(torch.bfloat16)), f"{name}: bf16 rounding mismatch"

    got_f16 = ggml.dequantize(raw_gpu, qtype, k, torch.float16)
    assert torch.equal(got_f16, ref_f32.to(torch.float16)), f"{name}: fp16 rounding mismatch"

    # Preallocated `out` buffer path
    out_buf = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
    ret = ggml.dequantize(raw_gpu, qtype, k, torch.bfloat16, out=out_buf)
    assert ret.data_ptr() == out_buf.data_ptr()
    assert torch.equal(out_buf, ref_f32.to(torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("qtype,src_dtype", [(ggml.F32, torch.float32), (ggml.F16, torch.float16), (ggml.BF16, torch.bfloat16)])
def test_dequant_float_types_copy_not_alias(qtype: int, src_dtype: torch.dtype):
    x = torch.randn(32, 128, dtype=src_dtype, device="cuda")
    raw = x.view(torch.uint8)
    y = ggml.dequantize(raw, qtype, 128, src_dtype)
    assert torch.equal(y, x)
    assert y.data_ptr() != x.data_ptr()
