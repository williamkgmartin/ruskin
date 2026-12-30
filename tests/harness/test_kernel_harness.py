"""ruskin: property-based verification of every custom forward/backward op against fp64 eager oracles.

Run: ``pytest -v tests/harness/test_kernel_harness.py`` (``HARNESS_PROFILE=thorough`` for 200 examples/property).
See ``kernel_harness.py`` for the acceptance rules; do not loosen them to make a kernel pass.
"""
from __future__ import annotations

import contextlib
import math
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("hypothesis")
gguf = pytest.importorskip("gguf")

import kernel_harness as kh  # noqa: E402
from kernel_harness import CFG, Dim, KernelSpec, make_tests, too_big  # noqa: E402

from ruskin import ggml  # noqa: E402

pytestmark = pytest.mark.gpu

F32, BF16, F64 = torch.float32, torch.bfloat16, torch.float64


# ------------------------------------------------------------------------------------------------- quantized bytes

_SCALE_FIELDS = {  # byte ranges of fp16 scale fields per block (kept finite so outputs are meaningful)
    ggml.Q4_0: [(0, 2)], ggml.Q5_0: [(0, 2)], ggml.Q8_0: [(0, 2)], ggml.IQ4_NL: [(0, 2)], ggml.IQ4_XS: [(0, 2)],
    ggml.IQ3_S: [(0, 2)], ggml.IQ2_S: [(0, 2)], ggml.IQ3_XXS: [(0, 2)], ggml.IQ2_XS: [(0, 2)],
    ggml.IQ2_XXS: [(0, 2)], ggml.Q4_1: [(0, 2), (2, 4)], ggml.Q5_1: [(0, 2), (2, 4)], ggml.Q4_K: [(0, 2), (2, 4)],
    ggml.Q5_K: [(0, 2), (2, 4)], ggml.Q2_K: [(80, 82), (82, 84)], ggml.Q6_K: [(208, 210)], ggml.Q3_K: [(108, 110)],
}
QTYPES = {n: getattr(ggml, n) for n in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                                        "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "MXFP4",
                                        "NVFP4", "F16", "BF16", "F32")}


def rand_blocks(g, qtype: int, rows: int, k: int, scale=(1e-3, 2.0)) -> torch.Tensor:
    """``[rows, row_bytes]`` uint8 of random ggml blocks with finite, sign-mixed fp16 scales (incl. 0 / subnormal)."""
    if qtype in (ggml.F32, ggml.F16, ggml.BF16):
        dt = {ggml.F32: F32, ggml.F16: torch.float16, ggml.BF16: BF16}[qtype]
        return (g.randn(rows, k) * 0.05).to(dt).view(torch.uint8).reshape(rows, -1)
    bs, tb = ggml.BLOCK[qtype]
    nb = rows * (k // bs)
    raw = g.randint(0, 256, (nb, tb), dtype=torch.int32).to(torch.uint8)
    for a, b in _SCALE_FIELDS.get(qtype, []):
        lo, hi = scale
        mag = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * g.rand(nb))
        sgn = torch.where(g.rand(nb) < 0.5, -1.0, 1.0)
        v = (mag * sgn)
        v[:: 97] = 0.0
        v[5:: 101] = 3e-6  # fp16 subnormal
        raw[:, a:b] = v.to(torch.float16).view(torch.uint8).view(nb, 2)
    return raw.reshape(rows, -1)


def deq_ref(raw: torch.Tensor, qtype: int, k: int) -> torch.Tensor:
    """gguf-py's numpy reference dequantizer -> fp64 on raw's device."""
    arr = np.ascontiguousarray(raw.detach().cpu().contiguous().numpy()).reshape(raw.shape[0], -1)
    out = gguf.quants.dequantize(arr, gguf.GGMLQuantizationType(qtype)).astype(np.float64)
    return torch.from_numpy(out.reshape(raw.shape[0], k)).to(raw.device)


# ------------------------------------------------------------------------------------------------- norms


def _rms_ref(x, w, eps):
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w).to(x.dtype)


def _rms_fn(x, w, eps):
    from ruskin.kernels.rmsnorm import RMSNormFn
    return RMSNormFn.apply(x, w, eps)


def _rms_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    return dict(x=g.act(N, H, dtype=g.dt("x")), w=g.weight(H, dtype=g.dt("w"), center=1.0, spread=0.2), eps=1e-6)


def _grms_inputs(g):
    N, G, D = g.d["N"], g.d["G"], g.d["D"]
    too_big(N * G * D)
    return dict(x=g.act(N, G * D, dtype=g.dt("x")), w=g.weight(G * D, dtype=g.dt("w"), center=1.0, spread=0.2),
                eps=1e-6, num_groups=G)


def _grms_ref(x, w, eps, num_groups):
    N, W = x.shape
    xv = x.reshape(N, num_groups, W // num_groups)
    y = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + eps) * w.reshape(num_groups, -1)
    return y.reshape(N, W).to(x.dtype)


def _grms_fn(x, w, eps, num_groups):
    from ruskin.kernels.hc_triton import GroupedRMSNormFn
    return GroupedRMSNormFn.apply(x, w, eps, num_groups)


def _grms_invalid(g):
    N, G, D = g.d["N"], g.d["G"], g.d["D"]
    if G < 2:
        return None
    return dict(x=g.act(N, G * D + 1), w=g.weight(G * D + 1, center=1.0), eps=1e-6, num_groups=G)


# ------------------------------------------------------------------------------------------------- hyper-connections


def _gate_mix_inputs(g):
    N, HC, D = g.d["N"], g.v["HC"], g.d["D"]
    too_big(N * HC * D)
    return dict(rn=g.act(N, HC * D, dtype=g.dt("rn")), gate=g.act(N, HC * D, dtype=g.dt("gate"), logits=True),
                hc_count=HC)


class _Sigmoid(torch.autograd.Function):
    """torch.sigmoid with the derivative evaluated as s(x) s(-x). Autograd's own s (1 - s) is exactly 0 in fp64 once
    x > ~37 (1 - s cancels), while the true derivative ~exp(-x) stays representable to x ~ 745: an oracle that says 0
    there would fail a kernel for being right."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sigmoid(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.sigmoid(x) * torch.sigmoid(-x)


def _sigmoid(x):
    return _Sigmoid.apply(x)


class _Tanh(torch.autograd.Function):
    """torch.tanh with the derivative evaluated as 1 / cosh(x)^2: autograd's 1 - tanh^2 is exactly 0 in fp64 once
    |x| > ~19, while the true derivative ~4 exp(-2|x|) stays representable far beyond."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.tanh(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.cosh(x).reciprocal().square()


def _tanh(x):
    return _Tanh.apply(x)


def _gate_mix_ref(rn, gate, hc_count):
    N, W = rn.shape
    D = W // hc_count
    return (_sigmoid(gate.reshape(N, hc_count, D).to(rn.dtype)) * rn.reshape(N, hc_count, D)).mean(1).to(rn.dtype)


def _gate_mix_fn(rn, gate, hc_count):
    from ruskin.kernels.hc_triton import HCGateMixFn
    return HCGateMixFn.apply(rn, gate, hc_count)


def _combine_hc_inputs(g):
    N, HC, D = g.d["N"], g.v["HC"], g.d["D"]
    too_big(N * HC * D)
    return dict(r=g.act(N, HC * D, dtype=g.dt("r")), y=g.act(N, D, dtype=g.dt("y")),
                s=g.act(N, HC, dtype=g.dt("s"), logits=True), hc_count=HC)


def _combine_hc_ref(r, y, s, hc_count):
    N, W = r.shape
    D = W // hc_count
    alpha = 2.0 * _sigmoid(s.to(r.dtype) / hc_count)
    return (r.reshape(N, hc_count, D) + alpha[..., None] * y.to(r.dtype)[:, None, :]).reshape(N, W).to(r.dtype)


def _combine_hc_fn(r, y, s, hc_count):
    from ruskin.kernels.hc_triton import HCCombineFn
    return HCCombineFn.apply(r, y, s, hc_count)


# ------------------------------------------------------------------------------------------------- MoE combine


def _combine_inputs(g):
    N, H, k = g.d["N"], g.d["H"], g.v["k"]
    too_big(N * k * H)
    pos = g.randperm(N * k).view(N, k)
    return dict(rows=g.act(N * k, H, dtype=g.dt("rows")), pos=pos,
                w=g.rand(N, k, dtype=g.dt("w")) if g.v["weighted"] else None,
                scale=(g.rand(N * k) * 4).to(F32) if g.v["scaled"] else None, k=k,
                dtype=F32 if g.v["out"] else None)


def _combine_ref(rows, pos, w, k, dtype, scale):
    v = rows[pos]  # [N, k, H]
    if w is not None:
        v = v * w.to(v.dtype)[..., None]
    if scale is not None:
        v = v * scale.to(v.dtype)[pos][..., None]
    out = v.sum(1)
    return out if rows.dtype == F64 else out.to(dtype or rows.dtype)


def _combine_fn(rows, pos, w, k, dtype, scale):
    from ruskin.kernels.combine import combine
    return combine(rows, pos, w, k, dtype, scale)


# ------------------------------------------------------------------------------------------------- fp16 row-scaled GEMM


@contextlib.contextmanager
def _f16(enabled: bool, fp16_acc: bool | None = None):
    from ruskin.kernels import f16 as f16_mod
    prev_en, prev_acc = f16_mod.ENABLED, torch.backends.cuda.matmul.allow_fp16_accumulation
    f16_mod.set_enabled(enabled)
    if fp16_acc is not None:
        torch.backends.cuda.matmul.allow_fp16_accumulation = fp16_acc
    try:
        yield
    finally:
        f16_mod.ENABLED = prev_en
        torch.backends.cuda.matmul.allow_fp16_accumulation = prev_acc


F16 = torch.float16


def _f16_mm_model(a, Wt):
    """a @ Wt as ruskin.kernels.f16 computes it: each row of ``a`` scaled by a power of two into [1, 2) and rounded to
    fp16, an fp16 tensor-core GEMM whose result is stored in fp16, then unscaled (``Wt`` holds fp16 values)."""
    amax = a.abs().amax(-1, keepdim=True)
    e = torch.where(amax > 0, torch.floor(torch.log2(torch.where(amax > 0, amax, torch.ones_like(amax)))),
                    torch.zeros_like(amax))
    s = torch.exp2(-e.clamp(-126, 126))
    return kh.store(kh.store(a * s, F16) @ Wt, F16) / s


class _F16Linear(torch.autograd.Function):
    """x @ W.t() with RUSKIN_F16 numerics in both directions (mm_scaled forward and backward)."""

    @staticmethod
    def forward(ctx, x, W):
        ctx.save_for_backward(W)
        return _f16_mm_model(x, W.t())

    @staticmethod
    def backward(ctx, g):
        (W,) = ctx.saved_tensors
        return _f16_mm_model(g, W), None


_F16_DECISIONS = (
    "RUSKIN_F16: each left GEMM operand is scaled by a power of two per row and rounded to fp16",
    "RUSKIN_F16: the GEMM result is stored in fp16 before unscaling",
)


def _mm_scaled_inputs(g):
    M, K, N = g.d["M"], g.d["K"], g.d["N"]
    too_big(max(M * K, N * K, M * N))
    W = (g.randn(N, K) / math.sqrt(K)).to(torch.float16)
    return dict(a=g.act(M, K, dtype=g.dt("a")), W=W if g.v["trans"] else W.t().contiguous(),
                trans=g.v["trans"], dtype=BF16 if g.v["out"] == "bf16" else F32, fp16_acc=g.v["fp16_acc"])


def _mm_scaled_ref(a, W, trans, dtype, fp16_acc):
    Wt = W.to(a.dtype)
    out = _f16_mm_model(a, Wt.t() if trans else Wt)
    return out if a.dtype == F64 else out.to(dtype)


def _mm_scaled_fn(a, W, trans, dtype, fp16_acc):
    from ruskin.kernels.f16 import mm_scaled
    with _f16(True, fp16_acc):
        return mm_scaled(a, W, trans, dtype)


def _mm_scaled_contract(case):
    if case.variant["fp16_acc"]:
        return kh.Contract(accum=F16, decisions=_F16_DECISIONS + (
            "RUSKIN_F16 with fp16 accumulation: the K-length dot products accumulate in fp16",))
    return kh.Contract(decisions=_F16_DECISIONS)


# ------------------------------------------------------------------------------------------------- activation offload quant

E4M3_MAX = 448.0


def _fp8_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    return dict(x=g.act(N, H, dtype=g.dt("x")))


def _fp8_fn(x):
    from ruskin.kernels.act_quant import pack_act, unpack_act
    q, s = pack_act(x, "fp8")
    return q.float(), s, unpack_act((q, s), "fp8", x.dtype)


def _fp8_ref(x):
    xf = x.double()
    amax = xf.abs().amax(-1)
    s = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax))
    u = (xf / s[:, None]).clamp(-E4M3_MAX, E4M3_MAX)
    return u, s, u * s[:, None]


def _ulp32(x: torch.Tensor) -> torch.Tensor:
    """fp32 ulp at |x| (2^-149 in the subnormal range)."""
    e = torch.floor(torch.log2(x.abs().clamp_min(2.0 ** -126)))
    return torch.pow(2.0, e - 23).to(torch.float64)


def _fp8_compare(k, ref, base, case):
    """Quantizer contract: scale = amax/448 within 2 fp32 ulps (subnormal-aware); every code within half an e4m3 ulp
    of x / (the kernel's own scale); unpack == code * scale rounded once to the output dtype."""
    from kernel_harness import HarnessFailure
    qk, sk, yk = k.outs
    u, s, _ = ref.outs
    x = u * s[:, None]
    sk64 = sk.double()
    if bool(((sk64 - s).abs() > 2 * _ulp32(s)).any()):
        i = int(((sk64 - s).abs() / _ulp32(s)).argmax())
        raise HarnessFailure(f"fp8 row scale {sk[i].item()!r} != amax/448 = {s[i].item()!r}", case)
    if not torch.isfinite(qk).all() or not torch.isfinite(yk).all():
        raise HarnessFailure("fp8 pack/unpack produced non-finite values from finite input", case)
    uk = (x / sk64[:, None]).clamp(-E4M3_MAX, E4M3_MAX)
    half_ulp = torch.where(uk.abs() >= 2 ** -6, uk.abs() * 2 ** -4, torch.full_like(uk, 2 ** -10))
    cerr = (qk.double() - uk).abs()
    if bool((cerr > half_ulp * (1 + 2 ** -20)).any()):
        j = int((cerr - half_ulp).flatten().argmax())
        raise HarnessFailure(f"fp8 code {qk.flatten()[j].item()} is more than half an e4m3 ulp from "
                             f"{uk.flatten()[j].item()} (err {cerr.flatten()[j].item():.4g})", case)
    exp = (qk.double() * sk64[:, None]).to(yk.dtype)
    if not torch.equal(yk, exp):
        j = int((yk.double() - exp.double()).abs().flatten().argmax())
        raise HarnessFailure(f"fp8 unpack {yk.flatten()[j].item()} != q*s {exp.flatten()[j].item()}", case)


def _int4_inputs(g):
    N, G = g.d["N"], g.d["G"]
    too_big(N * G * 64)
    return dict(x=g.act(N, G * 64, dtype=g.dt("x")))


def _int4_fn(x):
    from ruskin.kernels.act_quant import pack_act, unpack_act
    q, s = pack_act(x, "int4")
    return unpack_act((q, s), "int4", x.dtype), s.float()


def _hadamard64(dtype, device):
    H = torch.ones(1, 1, dtype=dtype, device=device)
    for _ in range(6):
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / 8.0


def _int4_ref(x):
    N, W = x.shape
    Hd = _hadamard64(F64, x.device)
    h = x.double().reshape(N, W // 64, 64) @ Hd
    amax = h.abs().amax(-1)
    s = amax / 7.5
    return x.double(), s


def _ulp_bf16(x: torch.Tensor) -> torch.Tensor:
    """bf16 ulp at |x| (2^-133 in the subnormal range)."""
    e = torch.floor(torch.log2(x.abs().clamp_min(2.0 ** -126)))
    return torch.pow(2.0, e - 7).to(torch.float64)


def _int4_compare(k, ref, base, case):
    """Format contract: group scale = amax(FWHT(x))/7.5 rounded up to bf16 (at most one bf16 ulp above); the FWHT is
    orthonormal and every coefficient lies within scale/2 of its code, so a group's L2 roundtrip error is at most
    8 * scale / 2, plus the output rounding."""
    from kernel_harness import HarnessFailure
    yk, sk = k.outs
    x, s = ref.outs
    N, W = x.shape
    sk64 = sk.double()
    lo, hi = s * (1 - 2 ** -20), (s + _ulp_bf16(s)) * (1 + 2 ** -20)  # at most one bf16 ulp above
    if bool(((sk64 < lo) | (sk64 > hi)).any()):
        j = int(((sk64 < lo) | (sk64 > hi)).flatten().nonzero()[0])
        raise HarnessFailure(f"int4 group scale {sk.flatten()[j].item()!r} is not amax/7.5 = {s.flatten()[j].item()!r} "
                             "rounded up to bf16", case)
    if not torch.isfinite(yk).all():
        raise HarnessFailure("int4 roundtrip produced non-finite values from finite input", case)
    e = (yk.double() - x).reshape(N, W // 64, 64)
    l2 = e.norm(dim=-1)
    out_round = torch.finfo(yk.dtype).eps * x.reshape(N, W // 64, 64).abs().amax(-1) * 8
    bound = 8 * sk64 * 0.5 * (1 + 1e-6) + out_round + 1e-300
    if bool((l2 > bound).any()):
        j = int((l2 / bound).flatten().argmax())
        raise HarnessFailure(f"int4 group {j}: roundtrip L2 error {l2.flatten()[j].item():.4g} exceeds the "
                             f"quantizer bound {bound.flatten()[j].item():.4g}", case)


# ------------------------------------------------------------------------------------------------- dequant


def _deq_inputs(g):
    q = QTYPES[g.v["qtype"]]
    bs = ggml.BLOCK[q][0] if q in ggml.BLOCK else 1
    rows, k = g.d["rows"], g.d["nb"] * (bs if q not in (ggml.F32, ggml.F16, ggml.BF16) else 32)
    too_big(rows * k)
    dt = {"fp32": F32, "bf16": BF16, "fp16": torch.float16}[g.case.dtype]
    return dict(raw=rand_blocks(g, q, rows, k), qtype=q, k=k, dtype=dt,
                out=torch.zeros(rows, k, dtype=dt, device="cuda") if g.v["out"] else None)


def _deq_fn(raw, qtype, k, dtype, out):
    y = ggml.dequantize(raw, qtype, k, dtype, out=out)
    return out if out is not None else y  # the caller's ``out`` must hold the result


def _deq_ref(raw, qtype, k, dtype, out):
    return deq_ref(raw, qtype, k)


def _deq_compare(k, ref, base, case):
    from kernel_harness import HarnessFailure
    (y,), (r,) = k.outs, ref.outs
    if y.dtype == F32:  # fp32 output must match the numpy reference bit for bit (NaN == NaN)
        rr = r.to(F32)
        same = (y == rr) | (torch.isnan(y) & torch.isnan(rr))
    else:
        rr = r.to(F32).to(y.dtype)  # one rounding from the exact fp32 value
        same = (y == rr) | (torch.isnan(y) & torch.isnan(rr))
    if not bool(same.all()):
        bad = (~same).nonzero()[:4].tolist()
        raise HarnessFailure(f"dequant mismatch at {(~same).sum().item()}/{same.numel()} elements; "
                             f"(idx, kernel, ref): {[(i, y[tuple(i)].item(), rr[tuple(i)].item()) for i in bad]}", case)


# ------------------------------------------------------------------------------------------------- grouped quant GEMM

QG_SCALE = (1e-4, 3e-3)


def _qgemm_inputs(g):
    from ruskin.kernels.qgemm import BLOCK_BYTES
    q = QTYPES[g.v["qtype"]]
    m, R, K, nmax = g.d["experts"], g.d["R"], g.d["K"], g.d["n"]
    counts = g.randint(0, nmax + 1, (m,)).tolist()
    counts[0] = nmax
    total = sum(counts)
    too_big(max(total * max(R, K), m * R * K))
    RB = K // 256 * BLOCK_BYTES[q]
    buf = torch.cat([rand_blocks(g, q, R, K, QG_SCALE).reshape(-1) for _ in range(m)])
    woff = torch.arange(m, dtype=torch.int64, device="cuda") * (R * RB)
    xoff = torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int32, device="cuda")
    trans = g.v["trans"]
    x = g.act(total, K if trans else R, dtype=g.dt("x"))
    return dict(x=x, buf=buf, woff=woff, xoff=xoff, max_n=nmax, R=R, K=K, qtype=q, trans=trans)


def _qgemm_fn(x, buf, woff, xoff, max_n, R, K, qtype, trans):
    from ruskin.kernels.qgemm import qgemm
    return qgemm(x, buf, woff, xoff, max_n, R, K, qtype, trans)


_DEQ_DECISION = "dequantized weights are rounded to the activation dtype (bf16/fp16) for the tensor-core GEMM"


def _qgemm_ref(x, buf, woff, xoff, max_n, R, K, qtype, trans):
    from ruskin.kernels.qgemm import BLOCK_BYTES
    RB = K // 256 * BLOCK_BYTES[qtype]
    out = []
    xo = xoff.tolist()
    for e, off in enumerate(woff.tolist()):
        W = kh.store(deq_ref(buf[off: off + R * RB].view(R, RB), qtype, K).to(x.dtype), kh.dtype_of(x))  # [R, K]
        xe = x[xo[e]: xo[e + 1]]
        out.append(xe @ W.t() if trans else xe @ W)
    return torch.cat(out) if out else x.new_zeros(0, R if trans else K)


# ------------------------------------------------------------------------------------------------- LM head loss

_HEAD_Q = ("F32", "F16", "BF16", "Q8_0", "Q4_K", "Q6_K")


def _head_contract(case):
    from ruskin.arch.model import HEAD_BF16
    if HEAD_BF16 and case.dtype in ("bf16", "fp16"):
        return kh.Contract(decisions=(
            "HEAD_BF16: LM-head weights are dequantized to the activation dtype",
            "HEAD_BF16: the logit gradient is rounded to the activation dtype before the backward GEMM"))
    return kh.Contract()


def _head_inputs(g):
    q = QTYPES[g.v["qtype"]]
    N, V = g.d["N"], g.d["V"]
    H = g.d["H"]
    if q in (ggml.Q4_K, ggml.Q6_K):
        H = -(-H // 256) * 256
    too_big(N * V)
    too_big(V * H)
    tw = g.v["weights"]
    w = g.rand(N) + 0.1 if tw == "pos" else (g.rand(N) * 2 - 1)
    if N:
        w[0] = 0.0 if tw == "signed" else w[0]
    unp = g.v["unpadded"]
    Vu = max(1, V - unp) if unp else 0
    tgt_hi = Vu if Vu else V
    return dict(h=g.act(N, H, dtype=g.dt("h"), logits=False) if g.case.magnitude != "large" else g.randn(N, H).to(g.dt("h")) * 30,
                targets=g.randint(0, tgt_hi, (N,)), weights=w,
                raw=rand_blocks(g, q, V, H, (1e-3, 1e-1)), qtype=q, chunk=g.v["chunk"], softcap=g.v["softcap"],
                unpadded_vocab=Vu)


def _head_fn(h, targets, weights, raw, qtype, chunk, softcap, unpadded_vocab):
    from ruskin.arch.layers import QWeight
    from ruskin.arch.model import HeadLossFn
    tok = torch.zeros(h.shape[0], device=h.device)
    qw = QWeight(raw.reshape(-1), qtype, h.shape[1])
    loss = HeadLossFn.apply(h, targets, weights, qw, chunk, tok, softcap, unpadded_vocab)
    return loss, tok


def _head_ref(h, targets, weights, raw, qtype, chunk, softcap, unpadded_vocab):
    from ruskin.arch.model import HEAD_BF16
    lp = HEAD_BF16 and kh.dtype_of(h) in (BF16, F16)
    W = deq_ref(raw, qtype, h.shape[1]).to(h.dtype)
    if lp:  # HEAD_BF16: weights dequantized to the activation dtype; logit gradients rounded to it in backward
        W = kh.store(W, kh.dtype_of(h))
    V = unpadded_vocab or W.shape[0]
    z = h @ W[:V].t()
    if lp:
        z = kh.store_grad(z, kh.dtype_of(h))
    if softcap > 0:
        z = _tanh(z / softcap) * softcap
    lse = torch.logsumexp(z, -1)
    tgt = z.gather(1, targets[:, None])[:, 0]
    tok = lse - tgt
    return (tok * weights.to(tok.dtype)).sum(), tok.detach().to(torch.float32 if h.dtype != F64 else F64)


# ------------------------------------------------------------------------------------------------- expert activations


def _act_inputs(g):
    N, I = g.d["N"], g.d["I"]
    too_big(N * 2 * I)
    gu = g.act(N, 2 * I, dtype=g.dt("gu"), logits=True) if g.case.magnitude == "large" else g.act(N, 2 * I, dtype=g.dt("gu"))
    s = (torch.pow(2.0, g.randint(-8, 8, (N,)).float()) * (0.75 + 0.5 * g.rand(N))) if g.v["scaled"] else None
    return dict(gu=gu, p=g.randn(N, I, dtype=g.dt("p")), ws=g.rand(N, dtype=F32), s=s, kind=g.v["act"],
                out_dtype=F32 if g.v["out_fp32"] else None)


_SOFTCAP = (7.0, 9.0)  # (gate_softcap alpha, up_softcap limit) as in Inkling 2


def _act_value(gu, kind, s):
    I = gu.shape[1] // 2
    g, u = gu[:, :I], gu[:, I:]
    if s is not None:
        g, u = g * s[:, None], u * s[:, None]
    if kind == "swiglu":
        return F.silu(g) * u
    a, lim = _SOFTCAP
    return (a * _tanh(g / a) * _sigmoid(g)) * (lim * _tanh(u / lim))


def _act_bwd_ref(gu, p, ws, s, kind, out_dtype):
    """dL/d(gu*s) and dL/dws for L = sum(p * ws * act(gu * s)), by autograd."""
    with torch.enable_grad():
        I = gu.shape[1] // 2
        sc = s.to(gu.dtype) if s is not None else None
        g = (gu * sc[:, None] if sc is not None else gu).detach().requires_grad_(True)
        wsd = ws.to(gu.dtype).detach().requires_grad_(True)
        h = _act_value(g, kind, None)
        L = (p.to(gu.dtype) * wsd[:, None] * h).sum()
        dg, dws = torch.autograd.grad(L, (g, wsd))
    dt = out_dtype or gu.dtype
    if gu.dtype == F64:
        return dg, dws
    return dg.to(dt), dws.to(F32)


def _act_bwd_fn(gu, p, ws, s, kind, out_dtype):
    from ruskin.arch import layers as L
    if kind == "swiglu":
        dgu, dws = L._swiglu_backward(gu, p, ws, s, out_dtype)
    else:
        dgu, dws = L._situ_backward(gu, p, ws, *_SOFTCAP, s, out_dtype)
    return dgu, dws.float()


def _act_fwd_ref(gu, p, ws, s, kind, out_dtype):
    h = _act_value(gu.to(F64) if gu.dtype == F64 else gu.float(), kind, s.double() if (s is not None and gu.dtype == F64) else s)
    if gu.dtype == F64:
        return h
    # unscaled ops return gu.dtype; the scaled ones return fp32 for the following rowscale16
    return h.float() if s is not None else h.to(gu.dtype)


def _act_fwd_fn(gu, p, ws, s, kind, out_dtype):
    from ruskin.arch import layers as L
    if kind == "swiglu":
        return L._swiglu_scaled(gu, s) if s is not None else L._swiglu(gu)
    return L._situ_scaled(gu, s, *_SOFTCAP) if s is not None else L._situ(gu, *_SOFTCAP)


# ------------------------------------------------------------------------------------------------- frozen quantized linear


def _qlin_inputs(g):
    q = QTYPES[g.v["qtype"]]
    N, K, R = g.d["N"], g.d["K"], g.d["R"]
    if q in (ggml.Q4_K, ggml.Q6_K):
        K = -(-K // 256) * 256
    too_big(max(N * K, R * K, N * R))
    return dict(x=g.act(N, K, dtype=g.dt("x")), raw=rand_blocks(g, q, R, K, (1e-4, 2e-3)), qtype=q,
                f16=g.v["f16"])


def _qlin_fn(x, raw, qtype, f16):
    from ruskin.arch import layers as L

    class Fn(L._QLinearFn):  # autograd runs the backward after this function has returned: set the mode there too
        @staticmethod
        def backward(ctx, gy):
            with _f16(f16):
                return L._QLinearFn.backward(ctx, gy)

    with _f16(f16):
        L._DEQ.clear()
        return Fn.apply(x, L.QWeight(raw.reshape(-1), qtype, x.shape[-1]))


def _qlin_ref(x, raw, qtype, f16):
    W = deq_ref(raw, qtype, x.shape[-1]).to(x.dtype)
    if f16 and kh.dtype_of(x) != F32:  # _QLinearFn's RUSKIN_F16 path: fp16 weights, mm_scaled both ways
        return _F16Linear.apply(x, kh.store(W, F16))
    return x @ kh.store(W, kh.dtype_of(x)).t()


def _qlin_contract(case):
    if case.variant["f16"] and case.dtype != "fp32":
        return kh.Contract(accum=F16, decisions=_F16_DECISIONS + (
            "RUSKIN_F16 enables fp16 accumulation in cuBLAS on sm_80+: GEMMs accumulate in fp16",
            "RUSKIN_F16: frozen weights are dequantized to fp16"))
    return kh.Contract(decisions=(_DEQ_DECISION,))


# ------------------------------------------------------------------------------------------------- specs

_ROWS = Dim(0, 2048)
_RES = ("x", "w")

KERNEL_SPECS: list[KernelSpec] = [
    KernelSpec("rmsnorm", _rms_inputs, _rms_fn, _rms_ref, dims={"N": _ROWS, "H": Dim(1, 16384)},
               mixed={"w": ("fp32", "bf16", "fp16")}, grads=("x",), layout=_RES, train=True,
               notes="w is frozen by design (no gradient)."),
    KernelSpec("grouped_rmsnorm", _grms_inputs, _grms_fn, _grms_ref,
               dims={"N": _ROWS, "G": Dim(1, 8), "D": Dim(1, 4096)}, mixed={"w": ("fp32", "bf16")}, grads=("x",),
               layout=_RES, invalid=_grms_invalid, train=True),
    KernelSpec("hc_gate_mix", _gate_mix_inputs, _gate_mix_fn, _gate_mix_ref, dims={"N": _ROWS, "D": Dim(1, 4096)},
               variants={"HC": (1, 2, 3, 4)}, mixed={"gate": ("fp32", "bf16")}, grads=("rn", "gate"),
               layout=("rn", "gate"), train=True),
    KernelSpec("hc_combine", _combine_hc_inputs, _combine_hc_fn, _combine_hc_ref, dims={"N": _ROWS, "D": Dim(1, 4096)},
               variants={"HC": (1, 2, 3, 4)}, mixed={"s": ("fp32", "bf16"), "y": ("fp32", "bf16")},
               grads=("r", "y", "s"), layout=("r", "y", "s"), train=True),
    KernelSpec("moe_combine", _combine_inputs, _combine_fn, _combine_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               variants={"k": (1, 2, 4, 8), "weighted": (True, False), "scaled": (False, True), "out": (False, True)},
               mixed={"w": ("fp32", "bf16")}, layout=("rows", "pos", "w", "scale")),
    KernelSpec("f16_mm_scaled", _mm_scaled_inputs, _mm_scaled_fn, _mm_scaled_ref,
               dims={"M": Dim(0, 1024), "K": Dim(1, 4096), "N": Dim(1, 2048)}, dtypes=("bf16", "fp16", "fp32"),
               variants={"trans": (True, False), "out": ("bf16", "fp32"), "fp16_acc": (False, True)},
               layout=("a",), contract=_mm_scaled_contract),
    KernelSpec("act_quant_fp8", _fp8_inputs, _fp8_fn, _fp8_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               layout=("x",), compare=_fp8_compare,
               requires=lambda: None if torch.cuda.get_device_capability() >= (8, 9) else "fp8 Triton path needs sm_89+"),
    KernelSpec("act_quant_int4", _int4_inputs, _int4_fn, _int4_ref, dims={"N": _ROWS, "G": Dim(1, 128)},
               layout=("x",), compare=_int4_compare),
    KernelSpec("dequant", _deq_inputs, _deq_fn, _deq_ref, dims={"rows": Dim(1, 257), "nb": Dim(1, 24)},
               variants={"qtype": tuple(QTYPES), "out": (False, True)}, layout=("raw", "out"), inplace=("out",),
               magnitudes=("normal",), compare=_deq_compare),
    KernelSpec("qgemm", _qgemm_inputs, _qgemm_fn, _qgemm_ref,
               dims={"experts": Dim(1, 6), "n": Dim(0, 300), "R": Dim(64, 1024, 64), "K": Dim(256, 2048, 256)},
               variants={"qtype": ("Q4_K", "Q6_K", "IQ4_XS"), "trans": (True, False)}, layout=("x",),
               strided="either", contract=kh.Contract(decisions=(_DEQ_DECISION,))),
    KernelSpec("head_loss", _head_inputs, _head_fn, _head_ref,
               dims={"N": Dim(1, 384), "H": Dim(32, 1024, 32), "V": Dim(1, 40000)},
               variants={"qtype": _HEAD_Q, "chunk": (16384, 4093, 61, 1), "softcap": (0.0, 30.0),
                         "unpadded": (0, 7), "weights": ("pos", "signed")},
               grads=("h",), layout=("h", "targets", "weights"), contract=_head_contract,
               train=True),
    KernelSpec("expert_act_bwd", _act_inputs, _act_bwd_fn, _act_bwd_ref, dims={"N": _ROWS, "I": Dim(1, 4096)},
               variants={"act": ("swiglu", "situ"), "scaled": (False, True), "out_fp32": (False, True)},
               layout=("gu", "p"),
               contract=lambda case: kh.Contract(
                   fn_ulps=4.0,
                   decisions=("torch.compile lowers split-sigmoid + cosh-reciprocal in situ backward (~3-4 ULP)",),
               ) if case.variant["act"] == "situ" else kh.Contract()),
    KernelSpec("expert_act_fwd", _act_inputs, _act_fwd_fn, _act_fwd_ref, dims={"N": _ROWS, "I": Dim(1, 4096)},
               variants={"act": ("swiglu", "situ"), "scaled": (False, True), "out_fp32": (False,)}, layout=("gu",)),
    KernelSpec("qlinear", _qlin_inputs, _qlin_fn, _qlin_ref,
               dims={"N": Dim(0, 512), "K": Dim(32, 2048, 32), "R": Dim(1, 1024)},
               variants={"qtype": ("Q8_0", "Q4_K", "Q6_K", "BF16"), "f16": (False, True)}, grads=("x",),
               layout=("x",), train=True, contract=_qlin_contract),
]


# ------------------------------------------------------------------------------------------------- preference (DPO/SPIN)
# Only on branches that ship ruskin/preference.py (feat/preference-loss). The DPO gradient is implemented as a per-row
# reweighting of the plain next-token loss (PreferenceStep) followed by the ordinary HeadLossFn backward; the oracle is
# fp64 autograd of the DPO(+RPO-NLL) objective itself.

try:
    import ruskin.preference as _pref  # noqa: F401
except ImportError:
    _pref = None


def _pref_inputs(g):
    P, T, H, V = g.d["pairs"], g.d["T"], g.d["H"], g.d["V"]
    B = 2 * P
    too_big(B * T * max(H, V))
    ids = g.randint(0, V, (B, T))
    start = g.randint(1, T, (B,))  # scored region [start, T): at least one scored token per row
    if g.v["ragged"]:
        end = torch.minimum(start + 1 + g.randint(0, T, (B,)), torch.full_like(start, T))
    else:
        end = torch.full_like(start, T)
    pos = torch.arange(T, device="cuda")[None, :]
    wmask = ((pos >= start[:, None]) & (pos < end[:, None])).float()
    h = g.act(B, T, H, dtype=g.dt("h")) if g.case.magnitude != "large" else (g.randn(B, T, H) * 6).to(g.dt("h"))
    W = g.randn(V, H) * (1.0 / math.sqrt(H))
    # reference log-probs: the policy at a nearby point, so z is non-trivial and both sigmoid tails get exercised
    ref = (_seq_logps(h.double() + 0.3 * g.randn(B, T, H).double(), ids, wmask, W.double())
           + g.randn(B).double() * g.v["ref_spread"])
    return dict(h=h, ids=ids, wmask=wmask, W=W, ref=ref, beta=g.v["beta"], nll=g.v["nll"], split=g.v["split"])


def _seq_logps(h, ids, wmask, W):
    logp = torch.log_softmax(h[:, :-1] @ W.t().to(h.dtype), -1)
    tok = logp.gather(-1, ids[:, 1:, None])[..., 0]
    m = (wmask[:, 1:] != 0).to(tok.dtype)
    return (tok * m).sum(1)


def _pref_ref(h, ids, wmask, W, ref, beta, nll, split):
    with torch.enable_grad():
        hh = h.detach().requires_grad_(True)
        lp = _seq_logps(hh, ids, wmask, W)
        ntok = (wmask[:, 1:] != 0).sum(1).clamp_min(1).to(lp.dtype)
        r = ref.to(lp.dtype)
        z = beta * ((lp[0::2] - r[0::2]) - (lp[1::2] - r[1::2]))
        dpo = -F.logsigmoid(z).mean()
        L = dpo + nll * (-(lp[0::2] / ntok[0::2])).mean()
        (dh,) = torch.autograd.grad(L, hh)
    return dh, dpo.detach()


def _pref_fn(h, ids, wmask, W, ref, beta, nll, split):
    from ruskin.arch.layers import QWeight
    from ruskin.arch.model import lm_loss
    from ruskin.data import Micro
    from ruskin.preference import PreferenceStep
    B, T, _ = h.shape
    head = QWeight(W.contiguous().view(torch.uint8).flatten(), ggml.F32, W.shape[1])
    model = types.SimpleNamespace(head=head, c=types.SimpleNamespace(final_logit_softcap=0.0, unpadded_vocab=0),
                                  final_hidden=lambda x, blocks=None: x)
    # micro boundaries: one micro, one row per micro (every pair straddles), or a split inside the first pair
    cuts = {"one": [0, B], "rows": list(range(B + 1)), "odd": [0, 1, B] if B > 1 else [0, B]}[split]
    micros, ex_ids, hs = [], [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        micros.append(Micro(ids[a:b].cpu(), wmask[a:b].cpu(), (b - a) * T, torch.full((b - a,), T)))
        ex_ids.append(list(range(a, b)))
        hs.append(h[a:b])
    step = PreferenceStep(model, ref.cpu(), beta, nll)
    step(micros, ex_ids)(hs)
    grads = [lm_loss(model, hm, mb.ids, wm)[1] for hm, mb, wm in zip(hs, micros, step.weights)]
    return torch.cat(grads), torch.tensor(step.stats["pref_loss"], dtype=torch.float32, device=h.device)


if _pref is not None:
    KERNEL_SPECS.append(KernelSpec(
        "preference_dpo_grad", _pref_inputs, _pref_fn, _pref_ref,
        dims={"pairs": Dim(1, 6), "T": Dim(2, 96), "H": Dim(8, 256), "V": Dim(2, 4096)},
        dtypes=("bf16", "fp32"), layout=("h",),
        variants={"beta": (0.1, 1.0, 10.0), "nll": (0.0, 0.5), "split": ("one", "rows", "odd"),
                  "ragged": (False, True), "ref_spread": (0.0, 5.0, 200.0)},
        magnitudes=("normal", "large", "tiny", "zeros")))


def _pref_train(case, impl):
    """50 AdamW steps on a perturbation of h. kernel: PreferenceStep + lm_loss gradients; oracle/baseline: autograd
    of the DPO objective (fp64 / target dtype). Returns the per-step DPO losses and the final perturbation."""
    from kernel_harness import Gen, DTYPES
    spec = next(s for s in KERNEL_SPECS if s.name == "preference_dpo_grad")
    inp = spec.make_inputs(Gen(case))
    wdt = F64 if impl == "oracle" else F32
    delta = torch.zeros(inp["h"].shape, dtype=wdt, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=CFG.drift_lr, weight_decay=0.0)
    losses = []
    for _ in range(CFG.drift_steps):
        kw = dict(inp)
        if impl == "oracle":
            kw = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in kw.items()}
            kw["h"] = kw["h"] + delta
        else:
            kw["h"] = (inp["h"].float() + delta).to(DTYPES[case.dtype])
        if impl == "kernel":
            dh, L = _pref_fn(**{**kw, "h": kw["h"].detach()})
            grad = dh.to(wdt)
        else:
            dh, L = _pref_ref(**{**kw, "h": kw["h"].detach()})
            grad = dh.to(wdt)
        opt.zero_grad(set_to_none=True)
        delta.grad = grad
        opt.step()
        losses.append(float(L))
    return torch.tensor(losses, dtype=F64), delta.detach().double()


@pytest.mark.skipif(_pref is None, reason="ruskin.preference not on this branch")
def test_preference_training_parity():
    """Multi-step parity: DPO loss trajectory and final parameter norm through ruskin's reweighted-NLL path vs fp64."""
    from hypothesis import given, settings, HealthCheck
    from kernel_harness import case_strategy, eps_of, DTYPES, HarnessFailure
    spec = next(s for s in KERNEL_SPECS if s.name == "preference_dpo_grad")

    @settings(max_examples=max(2, CFG.max_examples // 6), deadline=None, suppress_health_check=list(HealthCheck))
    @given(case_strategy(spec))
    def prop(case):
        lo, po = _pref_train(case, "oracle")
        lb, pb = _pref_train(case, "baseline")
        lk, pk = _pref_train(case, "kernel")
        if not torch.isfinite(lk).all():
            raise HarnessFailure("preference loss became non-finite", case)
        floor = CFG.drift_floor_ulps * eps_of(DTYPES[case.dtype])
        rel = lambda a: ((a - lo).abs() / lo.abs().clamp_min(1e-12)).max().item()  # noqa: E731
        dk, db = rel(lk), rel(lb)
        if dk > max(CFG.drift_factor * db, floor):
            raise HarnessFailure(f"DPO loss drift {dk:.3g} vs eager-{case.dtype} {db:.3g}; kernel "
                                 f"{lk[[0, -1]].tolist()} oracle {lo[[0, -1]].tolist()}", case)
        nk, nb, no = pk.norm().item(), pb.norm().item(), po.norm().item()
        ek, eb = abs(nk - no) / max(no, 1e-12), abs(nb - no) / max(no, 1e-12)
        if ek > max(CFG.drift_factor * eb, floor):
            raise HarnessFailure(f"final |delta h| drifts {ek:.3g} from fp64 (eager {eb:.3g})", case)

    prop()


make_tests(KERNEL_SPECS, globals())
