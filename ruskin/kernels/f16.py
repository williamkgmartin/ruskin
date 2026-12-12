"""fp16 GEMMs with fp16 accumulation for frozen weights (``RUSKIN_F16=1`` or ``set_enabled(True)``).

Consumer GeForce tensor cores (RTX 30/40/50 series) run fp16/bf16 with fp32 accumulate at half the rate of fp16
accumulate. Row-scaling each left operand by an exact power of two into [1, 2) prevents fp16 overflow and subnormal
underflow while delivering ~1.7-1.9x GEMM speedup on consumer GPUs. Data-center GPUs (A100/H100/B200) already run
bf16/fp32-acc at full speed, so the auto-planner keeps this off there.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .._env import env_bool

ENABLED = env_bool("F16", False)
# RUSKIN_F16_ACC=0 keeps fp16 operands but accumulates in fp32 (the Turing path) on cc >= 8.0 too: half the fp16-acc
# GEMM rate on GeForce, but no fp16 accumulation error. Experimental; compared against bf16 and fp16-acc in docs.
F16_ACC = env_bool("F16_ACC", True)


def set_enabled(flag: bool) -> None:
    global ENABLED
    ENABLED = bool(flag)
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        # Turing (sm_75) uses rowscale16 + FP16-in/FP32-acc Tensor Cores (same speed on 70W T4, zero fp16-acc error).
        torch.backends.cuda.matmul.allow_fp16_accumulation = bool(ENABLED and F16_ACC and cc >= (8, 0))


if ENABLED and torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_fp16_accumulation = F16_ACC and torch.cuda.get_device_capability() >= (8, 0)


@triton.jit
def _rowscale_kernel(x, y, inv, K, sx, sy, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    m = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        v = tl.load(x + r * sx + o, mask=o < K, other=0.).to(tl.float32)
        m = tl.maximum(m, tl.abs(v))
    amax = tl.max(m, 0)
    e = tl.where(amax > 0, tl.floor(tl.log2(amax)), 0.)
    e = tl.minimum(tl.maximum(e, -126.), 126.)
    s = tl.exp2(-e)
    for k0 in range(0, K, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        v = tl.load(x + r * sx + o, mask=o < K, other=0.).to(tl.float32)
        tl.store(y + r * sy + o, (v * s).to(tl.float16), mask=o < K)
    tl.store(inv + r, tl.exp2(e))


def rowscale16(x: torch.Tensor):
    M, K = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    y = torch.empty(M, K, dtype=torch.float16, device=x.device)
    inv = torch.empty(M, dtype=torch.float32, device=x.device)
    if M:
        _rowscale_kernel[(M,)](x, y, inv, K, x.stride(0), K, BLOCK=min(4096, triton.next_power_of_2(K)), num_warps=4)
    return y, inv


@triton.jit
def _unscale_kernel(y, out, inv, N, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(inv + r)
    v = tl.load(y + r * N + c, mask=c < N, other=0.).to(tl.float32)
    tl.store(out + r * N + c, (v * s).to(out.dtype.element_ty), mask=c < N)


def unscale(y16: torch.Tensor, inv: torch.Tensor, dtype=torch.bfloat16, out: torch.Tensor | None = None):
    M, N = y16.shape
    if out is None:
        out = torch.empty(M, N, dtype=dtype, device=y16.device)
    if M:
        BLOCK = 1024
        _unscale_kernel[(M, triton.cdiv(N, BLOCK))](y16, out, inv, N, BLOCK=BLOCK, num_warps=4)
    return out


class _Scope:
    depth = 0
    entry = None


def _key(a):
    return a.data_ptr(), a.shape, a.stride(), a.dtype


class shared_input:
    def __enter__(self):
        _Scope.depth += 1
        return self

    def __exit__(self, *exc):
        _Scope.depth -= 1
        if _Scope.depth == 0:
            _Scope.entry = None
        return False


def rowscale16_cached(a: torch.Tensor):
    if _Scope.depth == 0:
        return rowscale16(a)
    k = _key(a)
    e = _Scope.entry
    if e is not None and e[1] == k:
        return e[2]
    r = rowscale16(a)
    _Scope.entry = (a, k, r)
    return r


def check_fp16_range(W: torch.Tensor, name: str = "", limit: float = 32768.0):
    Wf = W.float()
    b = 2 * max(float(Wf.abs().sum(1).max()), float(Wf.abs().sum(0).max()))
    if not b < limit:
        raise ValueError(f"RUSKIN_F16: {name or 'weight'} can overflow fp16 accumulation (bound {b:.0f} >= {limit:.0f}); "
                         "run without RUSKIN_F16")
    return b


def mm_scaled(a: torch.Tensor, W16: torch.Tensor, trans: bool, dtype=torch.bfloat16, out=None, cache: bool = False):
    a16, inv = rowscale16_cached(a) if cache else rowscale16(a)
    y16 = a16 @ (W16.t() if trans else W16)
    return unscale(y16, inv, dtype, out)
