"""Core MoE decoder layers built straight from GGUF bytes, with LoRA and custom MoE autograd.

Frozen base matrices stay packed as ggml bytes on the GPU and are dequantized on use. Routed experts come from
an ``ExpertProvider`` (resident or streamed from RAM / NVMe). Supports Qwen3/3.5/3.6/3-Next/4 and Inkling 2 Mini
(merged gate_up, per-expert global scales, sigmoid+bias routing, and SiTU softcapped SwiGLU).
"""
from __future__ import annotations

import collections
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .. import ggml, guards
from .._env import env_bool, env_float, env_int, env_str
from ..gguf_file import Config, GGUFModel
from ..kernels import f16 as f16_mod
from ..kernels.f16 import check_fp16_range, mm_scaled, rowscale16, shared_input, unscale
from ..kernels.upload import upload_small
from ..runtime.pinned import copy_to_pinned


# --------------------------------------------------------------------------------------------- frozen weights + LoRA

DEQ_CACHE = [env_int("DEQ_CACHE", 8)]
_DEQ: collections.OrderedDict = collections.OrderedDict()


class QWeight:
    """A frozen ``[n, k]`` matrix as raw ggml rows on the GPU."""

    def __init__(self, raw: torch.Tensor, qtype: int, k: int):
        self.raw, self.qtype, self.k = raw, qtype, k
        self.n = raw.numel() // ggml.row_bytes(qtype, k)

    @classmethod
    def load(cls, g: GGUFModel, name: str, device="cuda") -> "QWeight":
        raw, ref = g.to_gpu_raw(name, device)
        return cls(raw, ref.qtype, ref.k)

    def get(self, dtype) -> torch.Tensor:
        if dtype == torch.float16 and f16_mod.ENABLED and not getattr(self, "_f16_checked", False):
            check_fp16_range(ggml.dequantize(self.raw, self.qtype, self.k, torch.float16), "a dense weight")
            self._f16_checked = True
        if not DEQ_CACHE[0] or not self.raw.is_cuda:
            return ggml.dequantize(self.raw, self.qtype, self.k, dtype)
        key = (id(self), dtype)
        hit = _DEQ.get(key)
        if hit is not None and hit[0] is self.raw:
            _DEQ.move_to_end(key)
            return hit[1]
        w = ggml.dequantize(self.raw, self.qtype, self.k, dtype)
        _DEQ[key] = (self.raw, w, self)
        while len(_DEQ) > DEQ_CACHE[0]:
            _DEQ.popitem(last=False)
        return w

    @property
    def nbytes(self) -> int:
        return self.raw.numel()


class _fp32_split_k:
    """cuBLAS may reduce split-K partial sums of an fp16/bf16 GEMM in that dtype (torch's defaults
    ``allow_{fp16,bf16}_reduced_precision_reduction=True``). fp16 partials overflow with ~1e4 outlier activations (a
    representable output, e.g. -10326, comes back NaN); bf16 partials keep 8 bits, which costs up to ~13x the error of
    an fp32-accumulated GEMM. Force fp32 reduction for the call (0-6% on most shapes, up to ~13% on some mid-size
    ones on an RTX 4060)."""

    def __enter__(self):
        m = torch.backends.cuda.matmul
        self.prev = (m.allow_fp16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction)
        m.allow_fp16_reduced_precision_reduction = False
        m.allow_bf16_reduced_precision_reduction = False

    def __exit__(self, *exc):
        m = torch.backends.cuda.matmul
        m.allow_fp16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction = self.prev


class _QLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, qw: QWeight):
        ctx.qw = qw
        if f16_mod.ENABLED and x.is_cuda and x.dtype != torch.float32:
            return mm_scaled(x.reshape(-1, x.shape[-1]), qw.get(torch.float16), True, x.dtype, cache=True).view(
                *x.shape[:-1], qw.n)  # explicit width: view(..., -1) is ambiguous for an empty batch
        with _fp32_split_k():
            return F.linear(x, qw.get(x.dtype))

    @staticmethod
    def backward(ctx, gy):
        if f16_mod.ENABLED and gy.is_cuda and gy.dtype != torch.float32:
            return mm_scaled(gy.reshape(-1, gy.shape[-1]), ctx.qw.get(torch.float16), False, gy.dtype).view(
                *gy.shape[:-1], ctx.qw.k), None
        with _fp32_split_k():
            return gy @ ctx.qw.get(gy.dtype), None


class _QLinearBypassFn(torch.autograd.Function):
    """``(x, x W^T)`` for an ``x`` that also has one other consumer: the backward accumulates the linear's input gradient
    into the other consumer's instead of adding two full-width tensors. That gradient is overwritten, so the other
    consumer's backward must return a tensor nothing else holds."""

    @staticmethod
    def forward(ctx, x, qw: QWeight):
        ctx.set_materialize_grads(False)
        ctx.qw, ctx.shape = qw, x.shape
        with _fp32_split_k():
            return x.view_as(x), F.linear(x, qw.get(x.dtype))

    @staticmethod
    def backward(ctx, gx, gy):
        if gy is None:
            return gx, None
        with _fp32_split_k():
            g, W = gy.reshape(-1, gy.shape[-1]), ctx.qw.get(gy.dtype)
            if gx is None:
                return (g @ W).view(ctx.shape), None
            gx = gx.contiguous()
            gx.view(-1, gx.shape[-1]).addmm_(g, W)
        return gx, None


class _LoRALinearFn(torch.autograd.Function):
    """``x W^T + scale (x A^T) B^T`` as one node: the LoRA parts of the output and of the input gradient are accumulated
    into the frozen part's GEMM result, instead of a second full-size tensor and an add."""

    @staticmethod
    def forward(ctx, x, A, B, qw: QWeight, scale: float, y=None):
        x2, a, b = x.reshape(-1, x.shape[-1]), A.to(x.dtype), B.to(x.dtype)
        xa = F.linear(x2, a)
        if y is None:
            with _fp32_split_k():
                y = F.linear(x2, qw.get(x.dtype))
            y.addmm_(xa, b.t(), alpha=scale)
        ctx.save_for_backward(x2, xa, a, b)
        ctx.qw, ctx.scale, ctx.shape, ctx.param_dtype = qw, scale, x.shape, A.dtype
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, gy):
        x2, xa, a, b = ctx.saved_tensors
        g = gy.reshape(-1, gy.shape[-1])
        gx = gA = gB = None
        if ctx.needs_input_grad[2]:
            gB = (g.t() @ xa).mul_(ctx.scale).to(ctx.param_dtype)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            gxa = (g @ b).mul_(ctx.scale)
            if ctx.needs_input_grad[1]:
                gA = (gxa.t() @ x2).to(ctx.param_dtype)
            if ctx.needs_input_grad[0]:
                with _fp32_split_k():
                    gx = g @ ctx.qw.get(g.dtype)
                gx = gx.addmm_(gxa, a).view(ctx.shape)
        return gx, gA, gB, None, None, None


class _LoRALinearSplitFn(torch.autograd.Function):
    """``LoRALinear(x).split([n1, n - n1], -1)`` with two contiguous outputs: no copy after the split, and no
    concatenation of the two output gradients."""

    @staticmethod
    def forward(ctx, x, A, B, qw: QWeight, scale: float, n1: int):
        ctx.set_materialize_grads(False)
        x2, a, b = x.reshape(-1, x.shape[-1]), A.to(x.dtype), B.to(x.dtype)
        xa, W, ys = F.linear(x2, a), qw.get(x.dtype), []
        for sl in (slice(0, n1), slice(n1, None)):
            with _fp32_split_k():
                y = F.linear(x2, W[sl])
            ys.append(y.addmm_(xa, b[sl].t(), alpha=scale).view(*x.shape[:-1], -1))
        ctx.save_for_backward(x2, xa, a, b)
        ctx.qw, ctx.scale, ctx.shape, ctx.param_dtype, ctx.n1 = qw, scale, x.shape, A.dtype, n1
        return tuple(ys)

    @staticmethod
    def backward(ctx, g1, g2):
        x2, xa, a, b = ctx.saved_tensors
        gs = [(g.reshape(-1, g.shape[-1]), sl) for g, sl in ((g1, slice(0, ctx.n1)), (g2, slice(ctx.n1, None))) if g is not None]
        if not gs:
            return (None,) * 6
        gx = gA = gB = None
        if ctx.needs_input_grad[2]:
            gB = b.new_zeros(b.shape, dtype=ctx.param_dtype)
            for g, sl in gs:
                gB[sl] = (g.t() @ xa).mul_(ctx.scale).to(ctx.param_dtype)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            gxa = None
            for g, sl in gs:
                gxa = g @ b[sl] if gxa is None else gxa.addmm_(g, b[sl])
            gxa.mul_(ctx.scale)
            if ctx.needs_input_grad[1]:
                gA = (gxa.t() @ x2).to(ctx.param_dtype)
            if ctx.needs_input_grad[0]:
                W = ctx.qw.get(gs[0][0].dtype)
                with _fp32_split_k():
                    for g, sl in gs:
                        gx = g @ W[sl] if gx is None else gx.addmm_(g, W[sl])
                gx = gx.addmm_(gxa, a).view(ctx.shape)
        return gx, gA, gB, None, None, None


class QLinear(nn.Module):
    """Frozen quantized linear layer without LoRA (auto-handled by ``DenseOffload`` via ``self.qw``)."""

    def __init__(self, qw: QWeight):
        super().__init__()
        self.qw = qw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _QLinearFn.apply(x, self.qw)


class LoRALinear(nn.Module):
    """``x W^T + scale * (x A^T) B^T`` with W frozen and quantized. LoRA params are fp32 masters."""

    known = None  # this input's output from an earlier run, for the next forward to return (one use)

    def __init__(self, qw: QWeight, rank: int = 0, alpha: float = 32.0):
        super().__init__()
        self.qw = qw
        self.rank = rank
        if rank:
            self.A = nn.Parameter(torch.empty(rank, qw.k, device=qw.raw.device))
            self.B = nn.Parameter(torch.zeros(qw.n, rank, device=qw.raw.device))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.scale = alpha / rank

    def forward(self, x):
        fused = LORA_FUSED and self.rank and x.is_cuda and not f16_mod.ENABLED
        known, self.known = self.known, None
        y = _LoRALinearFn.apply(x, self.A, self.B, self.qw, self.scale, known) if fused else _QLinearFn.apply(x, self.qw)
        if self.rank and not fused:
            xa = F.linear(x, self.A.to(x.dtype))
            y = torch.addmm(y.reshape(-1, y.shape[-1]), xa.reshape(-1, self.rank), self.B.to(x.dtype).t(),
                            alpha=self.scale).view(y.shape)
        m = GRAD_ROW_MASK[0]
        if m is not None and y.requires_grad and y.shape[:-1] == m.shape:
            y.register_hook(lambda g: g * m[..., None].to(g.dtype))
        return y


    def split2(self, x, n1: int):
        """``self(x).split([n1, n - n1], -1)``"""
        if LORA_FUSED and self.rank and x.is_cuda and not f16_mod.ENABLED and GRAD_ROW_MASK[0] is None:
            return _LoRALinearSplitFn.apply(x, self.A, self.B, self.qw, self.scale, n1)
        return self(x).split([n1, self.qw.n - n1], dim=-1)


GRAD_ROW_MASK = [None]
LORA_FUSED = env_bool("LORA_FUSED", True)
_FUSED_RMS = env_bool("FUSED_RMS", True)
FLA_FUSED = env_bool("FLA_FUSED", True)
GDN_KEEP_STATES = env_bool("GDN_KEEP_STATES", True)


def rms_norm(x, w, eps):
    if _FUSED_RMS and x.is_cuda:
        from ..kernels.rmsnorm import RMSNormFn
        return RMSNormFn.apply(x, w, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).type_as(x)


# --------------------------------------------------------------------------------------------- token mixers

def _gdn_cpu(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gdecay: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    B, T, nv, dk = q.shape
    dv = v.shape[-1]
    qf = F.normalize(q.float(), p=2, dim=-1, eps=1e-12) * (dk ** -0.5)
    kf = F.normalize(k.float(), p=2, dim=-1, eps=1e-12)
    vf = v.float()
    gf = gdecay.float().exp()
    bf = beta.float()
    state = qf.new_zeros(B, nv, dk, dv)
    outs = []
    for t in range(T):
        state = state * gf[:, t, :, None, None]
        kv_mem = (state * kf[:, t, :, :, None]).sum(dim=-2)
        delta = (vf[:, t] - kv_mem) * bf[:, t, :, None]
        state = state + kf[:, t, :, :, None] * delta[:, :, None, :]
        outs.append((state * qf[:, t, :, :, None]).sum(dim=-2))
    return torch.stack(outs, dim=1).to(v.dtype)


def _gdn_chunk_torch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gdecay: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64
) -> torch.Tensor:
    """Exact chunked WY Gated Delta Rule in pure PyTorch (for GPUs with <80 KiB shared memory such as Turing sm_75,
    where fla's Triton backward kernel exceeds the 64 KiB hardware shared-memory limit)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    out_dt = v.dtype
    qf = F.normalize(q.float(), p=2, dim=-1, eps=1e-12) * (K ** -0.5)
    kf = F.normalize(k.float(), p=2, dim=-1, eps=1e-12)
    vf = v.float()
    gf = gdecay.float()
    bf = beta.float()

    qf, kf, vf = qf.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2)
    gf, bf = gf.transpose(1, 2), bf.transpose(1, 2)

    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))
        bf = F.pad(bf, (0, pad))
    N = (T + pad) // chunk_size
    C = chunk_size
    qc = qf.reshape(B, H, N, C, K)
    kc = kf.reshape(B, H, N, C, K)
    vc = vf.reshape(B, H, N, C, V)
    gc = gf.reshape(B, H, N, C).cumsum(dim=-1)
    bc = bf.reshape(B, H, N, C)

    tril_strict = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    tril_incl = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(0)
    g_diff = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp(max=0.0)
    decay_mat = torch.where(tril_incl, g_diff.exp(), torch.zeros_like(g_diff))

    kb = kc * bc.unsqueeze(-1)
    L = (kb @ kc.transpose(-1, -2)) * torch.where(tril_strict, decay_mat, torch.zeros_like(decay_mat))
    eye = torch.eye(C, dtype=torch.float32, device=q.device)
    rhs_w = kc * (bc * gc.exp()).unsqueeze(-1)
    rhs_u = vc * bc.unsqueeze(-1)
    wu = torch.linalg.solve_triangular(eye + L, torch.cat([rhs_w, rhs_u], dim=-1), upper=False, unitriangular=True)
    w, u = wu.split([K, V], dim=-1)

    A_qk = (qc @ kc.transpose(-1, -2)) * decay_mat
    q_dec = qc * gc.exp().unsqueeze(-1)
    g_end = gc[..., -1:]
    k_dec = kc * (g_end - gc).exp().unsqueeze(-1)
    decay_end = g_end.exp().unsqueeze(-1)

    S = qf.new_zeros(B, H, K, V)
    outs = []
    for n in range(N):
        v_new = u[:, :, n] - w[:, :, n] @ S
        o_n = q_dec[:, :, n] @ S + A_qk[:, :, n] @ v_new
        outs.append(o_n)
        S = S * decay_end[:, :, n] + k_dec[:, :, n].transpose(-1, -2) @ v_new

    out = torch.cat(outs, dim=2)[:, :, :T].transpose(1, 2).contiguous()
    return out.to(out_dt)


def _gpu_supports_fla(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin >= 80000


def _fla_l2norm():
    try:
        from fla.modules.norm.l2norm import l2norm
    except ImportError:  # other fla versions keep it elsewhere: use the GDN kernel's own
        return None
    return l2norm


class GatedDeltaNet(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c = c
        self.grouped = g.meta["general.architecture"] == "qwen3next"
        self.fused_qkv_gate = g.has(p + "attn_qkv_gate")
        self.fused_in = (not self.fused_qkv_gate) and g.has(p + "ssm_in")
        if self.fused_qkv_gate:
            self.qkvz = LoRALinear(QWeight.load(g, p + "attn_qkv_gate", device), rank)
        elif self.fused_in:
            self.qkvz = LoRALinear(QWeight.load(g, p + "ssm_in", device), rank)
        else:
            self.qkv = LoRALinear(QWeight.load(g, p + "attn_qkv", device), rank)
            self.z = LoRALinear(QWeight.load(g, p + "attn_gate", device), rank)
        ba = next((n for n in ("ssm_ba", "ssm_beta_alpha", "ssm_beta_alpha_cat") if g.has(p + n)), None)
        self.fused_ba = ba is not None
        self.concat_ba = ba in ("ssm_beta_alpha", "ssm_beta_alpha_cat") and c.arch == "qwen4exp"
        if self.fused_ba:
            self.register_buffer("w_ba", g.dequant(p + ba, dtype, device), persistent=False)
        else:
            self.register_buffer("w_beta", g.dequant(p + "ssm_beta", dtype, device), persistent=False)
            self.register_buffer("w_alpha", g.dequant(p + "ssm_alpha", dtype, device), persistent=False)
        self.out = LoRALinear(QWeight.load(g, p + "ssm_out", device), rank)
        self.register_buffer("conv_w", g.dequant(p + "ssm_conv1d", dtype, device), persistent=False)
        self.register_buffer("ssm_a", g.dequant(p + "ssm_a", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("dt_bias", g.dequant(p + "ssm_dt.bias", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("norm_w", g.dequant(p + "ssm_norm", dtype, device).reshape(-1), persistent=False)

    def forward(self, x, seqs=None):
        """``seqs``: x is one packed row holding these examples (needs fla; see runtime/packed.py)."""
        c = self.c
        B, T, _ = x.shape
        nk, nv, dk, dv = c.n_k_heads, c.n_v_heads, c.k_head_dim, c.v_head_dim
        r = nv // nk
        if self.fused_qkv_gate:
            qkv, z = self.qkvz.split2(x, 2 * nk * dk + nv * dv)
        elif self.fused_in:
            q, k, v, z = self.qkvz(x).view(B, T, nk, 2 * dk + 2 * r * dv).split([dk, dk, r * dv, r * dv], dim=-1)
            qkv = torch.cat([q.reshape(B, T, -1), k.reshape(B, T, -1), v.reshape(B, T, -1)], -1)
        else:
            with shared_input():
                qkv, z = self.qkv(x), self.z(x)
        if self.concat_ba:
            b, a = F.linear(x, self.w_ba).split([nv, nv], dim=-1)
        elif self.fused_ba:
            b, a = F.linear(x, self.w_ba).view(B, T, nk, 2 * r).split([r, r], dim=-1)
            b, a = b.reshape(B, T, nv), a.reshape(B, T, nv)
        else:
            b, a = F.linear(x, self.w_beta), F.linear(x, self.w_alpha)
        use_fla = x.is_cuda and _gpu_supports_fla(x.device)
        var = {} if seqs is None else seqs.fla(x.device)
        assert not var or (FLA_FUSED and use_fla)
        if FLA_FUSED and use_fla:
            from fla.modules.causal_conv1d import causal_conv1d
            qkv = causal_conv1d(qkv.contiguous(), weight=self.conv_w, activation="silu", **var)[0]
        else:
            qkv = qkv.transpose(1, 2)
            C = qkv.shape[1]
            qkv = F.silu(F.conv1d(qkv, self.conv_w.unsqueeze(1), padding=c.conv_kernel - 1, groups=C)[..., :T]).transpose(1, 2)
        q, k, v = qkv.split([nk * dk, nk * dk, nv * dv], dim=-1)
        q, k = q.reshape(B, T, nk, dk), k.reshape(B, T, nk, dk)
        l2norm = _fla_l2norm() if use_fla and r > 1 else None
        if l2norm is not None:  # the r copies of a head have one norm: normalize before copying, not after
            q, k = l2norm(q.contiguous()), l2norm(k.contiguous())
        if self.grouped:
            q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
        else:
            q, k = q.repeat(1, 1, r, 1), k.repeat(1, 1, r, 1)
        v = v.reshape(B, T, nv, dv)
        z = z.reshape(B, T, nv, dv)
        beta = b.sigmoid()
        gdecay = self.ssm_a * F.softplus(a.float() + self.dt_bias)
        if use_fla:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            # Under autograd the backward follows at once: keep the chunk states instead of computing them a second time.
            o, _ = chunk_gated_delta_rule(q, k, v, g=gdecay, beta=beta, use_qk_l2norm_in_kernel=l2norm is None,
                                          disable_recompute=GDN_KEEP_STATES and torch.is_grad_enabled(), **var)
        elif x.is_cuda:
            o = _gdn_chunk_torch(q, k, v, gdecay, beta)
        else:
            o = _gdn_cpu(q, k, v, gdecay, beta)
        gate_act = "sigmoid" if c.arch == "qwen4exp" else "swish"
        if FLA_FUSED and use_fla:
            from fla.modules.norm.fused_norm_gate import rms_norm_gated
            o = rms_norm_gated(o, z, self.norm_w, None, activation=gate_act, eps=c.eps).to(x.dtype)
        else:
            of = o.float()
            of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + c.eps)
            gz = torch.sigmoid(z.float()) if gate_act == "sigmoid" else F.silu(z.float())
            o = (self.norm_w * of.to(x.dtype) * gz).to(x.dtype)
        return self.out(o.reshape(B, T, nv * dv))


def rope_cos_sin(c: Config, T: int, device, dtype, offset: int = 0):
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, device=device, dtype=torch.float32) / c.rope_dim))
    f = torch.arange(offset, offset + T, device=device, dtype=torch.float32)[:, None] * inv
    emb = torch.cat([f, f], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def apply_rope(x, cos, sin):
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], -1)


class Attention(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c = c
        self.q = LoRALinear(QWeight.load(g, p + "attn_q", device), rank)
        self.k = LoRALinear(QWeight.load(g, p + "attn_k", device), rank)
        self.v = LoRALinear(QWeight.load(g, p + "attn_v", device), rank)
        self.o = LoRALinear(QWeight.load(g, p + "attn_output", device), rank)
        self.register_buffer("q_norm", g.dequant(p + "attn_q_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("k_norm", g.dequant(p + "attn_k_norm", torch.float32, device).reshape(-1), persistent=False)
        self.gated = self.q.qw.n == 2 * c.n_heads * c.head_dim

    def forward(self, x):
        c = self.c
        B, T, _ = x.shape
        hd = c.head_dim
        with shared_input():
            qx, kx, vx = self.q(x), self.k(x), self.v(x)
        if self.gated:
            q, gate = qx.view(B, T, c.n_heads, 2 * hd).chunk(2, dim=-1)
            gate = gate.reshape(B, T, -1)
        else:
            q, gate = qx.view(B, T, c.n_heads, hd), None
        q = rms_norm(q, self.q_norm, c.eps).transpose(1, 2)
        k = rms_norm(kx.view(B, T, c.n_kv_heads, hd), self.k_norm, c.eps).transpose(1, 2)
        v = vx.view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        cos, sin = rope_cos_sin(c, T, x.device, x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=hd**-0.5)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.o(o * torch.sigmoid(gate) if gate is not None else o)


# --------------------------------------------------------------------------------------------- MoE

class ExpertProvider:
    def prepare(self, layer: int, experts: list[int]) -> None:
        pass

    def prefetch(self, layer: int, experts, reserve: int = 0) -> None:
        pass

    def get(self, layer: int, e: int, dtype, part: str) -> torch.Tensor:
        raise NotImplementedError


class ResidentExperts(ExpertProvider):
    """All experts of the given layers resident on the GPU as raw ggml bytes."""

    def __init__(self, g: GGUFModel, layers, device="cuda"):
        self.w = {}
        for l in layers:
            for proj in ("gate", "up", "down"):
                sl, ref = g.expert_slices(l, proj)
                self.w[l, proj] = (torch.from_numpy(sl.copy()).to(device), ref.qtype, ref.k)

    def get(self, layer, e, dtype, part):
        deq = lambda p: ggml.dequantize(self.w[layer, p][0][e], self.w[layer, p][1], self.w[layer, p][2], dtype)
        return torch.cat([deq("gate"), deq("up")]) if part == "gu" else deq("down")


def _bincount(flat: torch.Tensor, n: int) -> torch.Tensor:
    """``torch.bincount(flat, minlength=n)`` for values < n, without its device->host syncs (it reads min and max)."""
    return torch.zeros(n, dtype=torch.int64, device=flat.device).scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int64))


def _group(idx: torch.Tensor, n_experts: int):
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = _bincount(flat, n_experts).tolist()
    segs, s = [], 0
    for e, n in enumerate(counts):
        if n:
            segs.append((e, s, n))
        s += n
    return order, segs


def _group_by_count(idx: torch.Tensor, n_experts: int):
    flat = idx.reshape(-1)
    counts = _bincount(flat, n_experts)
    rank = torch.empty_like(counts)
    ids = torch.arange(n_experts, device=idx.device)
    by = torch.argsort(counts * n_experts + ids, stable=True)
    # one device->host sync instead of two, and the row sort runs on the device while the host builds the chunks
    read = _d2h_async(torch.stack((counts, by)))
    rank[by] = ids
    order = torch.argsort(rank[flat], stable=True)
    cl, bl = read()
    segs, s = [], 0
    for e in bl:
        if cl[e]:
            segs.append((e, s, cl[e]))
        s += cl[e]
    return order, segs


_SIG_TAIL = 64.0
_E_TAIL = math.exp(-_SIG_TAIL)


def _sig_split(g):
    """sigmoid(g) as ``sh * sc`` with ``sh`` never subnormal. For g < -64, sigmoid(g) = e^g / (1 + e^g) equals
    e^(g + 64) * e^-64 to within e^g (< 2e-28) relative; ``sc = e^-64`` there, else 1. Callers multiply by ``sc``
    last, so only a final result below the smallest normal can underflow -- not sigmoid(g) itself, whose flushed
    subnormal values (g < -87) a later |g * u| factor would otherwise turn into whole normal-range outputs of 0."""
    tail = g < -_SIG_TAIL
    sh = torch.where(tail, torch.exp(torch.where(tail, g + _SIG_TAIL, 0.0)), torch.sigmoid(g))
    return sh, torch.where(tail, _E_TAIL, 1.0)


@torch.compile(dynamic=True)
def _swiglu(gu):
    # fp32 math, one rounding to gu's dtype: silu(g) * u evaluated in bf16 rounds twice (silu, then the product)
    I = gu.shape[1] // 2
    g, u = gu[:, :I].float(), gu[:, I:].float()
    sh, sc = _sig_split(g)
    return (g * sh * u * sc).to(gu.dtype)


@torch.compile(dynamic=True)
def _swiglu_scaled(gu, s):
    I = gu.shape[1] // 2
    sf = s[:, None]
    g, u = gu[:, :I].float() * sf, gu[:, I:].float() * sf
    sh, sc = _sig_split(g)
    return g * sh * u * sc


@torch.compile(dynamic=True)
def _swiglu_backward(gu, p, ws, s=None, out_dtype=None):
    I = gu.shape[1] // 2
    g, u = gu[:, :I].float(), gu[:, I:].float()
    if s is not None:
        g, u = g * s[:, None], u * s[:, None]
    pf = p.float()
    sh, sc = _sig_split(g)
    gsh = g * sh  # silu(g) / sc
    dws = (pf * gsh * u * sc).sum(-1)
    dh = pf * ws[:, None]
    # 1 - sigmoid(g) as sigmoid(-g): no cancellation for large g
    dgu = torch.cat([dh * u * (sh * (1 + g * torch.sigmoid(-g))) * sc, dh * gsh * sc], -1).to(out_dtype or gu.dtype)
    return dgu, dws


def _situ(gu, alpha: float, limit: float):
    """Inkling 2 softcapped SwiGLU (SiTU): ``alpha*tanh(g/alpha) * sigmoid(g) * limit*tanh(u/limit)``."""
    I = gu.shape[1] // 2
    g, u = gu[:, :I].float(), gu[:, I:].float()
    sh, sc = _sig_split(g)
    h = (alpha * torch.tanh(g / alpha) * sh) * (limit * torch.tanh(u / limit)) * sc
    return h.to(gu.dtype)


def _situ_scaled(gu, s, alpha: float, limit: float):
    I = gu.shape[1] // 2
    sf = s[:, None]
    g, u = gu[:, :I].float() * sf, gu[:, I:].float() * sf
    sh, sc = _sig_split(g)
    return (alpha * torch.tanh(g / alpha) * sh) * (limit * torch.tanh(u / limit)) * sc


def _sech2(z):
    """1 - tanh(z)^2 without cancellation."""
    return torch.cosh(z).reciprocal().square()


def _situ_backward(gu, p, ws, alpha: float, limit: float, s=None, out_dtype=None):
    I = gu.shape[1] // 2
    g, u = gu[:, :I].float(), gu[:, I:].float()
    if s is not None:
        g, u = g * s[:, None], u * s[:, None]
    pf = p.float()
    tg = torch.tanh(g / alpha)
    tu = torch.tanh(u / limit)
    sg = alpha * tg
    su = limit * tu
    sh, sc = _sig_split(g)  # sigmoid(g) = sh * sc
    ash = sg * sh  # a / sc, a = sg * sigmoid(g)
    dws = (pf * ash * su * sc).sum(-1)
    dh = pf * ws[:, None]
    # d(alpha*tanh(g/alpha)*sigmoid(g))/dg = (1 - tg^2)*sig + sg*sig*(1 - sig). Evaluated as sech^2 and sigmoid(-g):
    # 1 - tanh^2 and 1 - sigmoid cancel to nothing in fp32 well before the true values stop mattering.
    dg = dh * su * (sh * (_sech2(g / alpha) + sg * torch.sigmoid(-g))) * sc
    du = dh * ash * _sech2(u / limit) * sc
    dgu = torch.cat([dg, du], -1).to(out_dtype or gu.dtype)
    return dgu, dws


def _act_fwd(gu, c: Config, s=None):
    if c.gate_softcap > 0 and c.up_softcap > 0:
        return _situ_scaled(gu, s, c.gate_softcap, c.up_softcap) if s is not None else _situ(gu, c.gate_softcap, c.up_softcap)
    return _swiglu_scaled(gu, s) if s is not None else _swiglu(gu)


def _act_bwd(gu, p, ws, c: Config, s=None, out_dtype=None):
    if c.gate_softcap > 0 and c.up_softcap > 0:
        return _situ_backward(gu, p, ws, c.gate_softcap, c.up_softcap, s, out_dtype)
    return _swiglu_backward(gu, p, ws, s, out_dtype)


def _per_expert(provider, layer, segs, dtype, part, fn, scales=None):
    provider.prepare(layer, [e for e, _, _ in segs])
    for e, s, n in segs:
        if scales is not None:
            W = (provider.get(layer, e, torch.float32, part) * scales[e]).to(dtype)
        else:
            W = provider.get(layer, e, dtype, part)
        fn(e, W, s, n)


class ExpertLoRA(nn.Module):
    """LoRA on selected routed experts, stacked at one rank per layer."""

    def __init__(self, experts, H: int, I: int, rank: int, alpha: float, device):
        super().__init__()
        self.experts = [int(e) for e in experts]
        self.slot = {e: i for i, e in enumerate(self.experts)}
        self.rank, self.scale = rank, alpha / rank
        K = len(self.experts)
        self.A_gu = nn.Parameter(torch.empty(K, rank, H, device=device))
        self.B_gu = nn.Parameter(torch.zeros(K, 2 * I, rank, device=device))
        self.A_d = nn.Parameter(torch.empty(K, rank, I, device=device))
        self.B_d = nn.Parameter(torch.zeros(K, H, rank, device=device))
        with torch.no_grad():
            for i in range(K):
                nn.init.kaiming_uniform_(self.A_gu[i], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.A_d[i], a=math.sqrt(5))

    def weights(self, e: int, dtype, part: str) -> torch.Tensor:
        i, sc = self.slot[e], self.scale
        return (sc * self.B_gu[i] @ self.A_gu[i] if part == "gu" else sc * self.B_d[i] @ self.A_d[i]).to(dtype)


EXPERTS_MODE = env_str("EXPERTS", "fused")
assert EXPERTS_MODE in ("loop", "grouped", "fused"), EXPERTS_MODE
HOST_SEQ = env_bool("HOST_SEQ", True)
FUSED_MAX_N = env_int("FUSED_MAX_N", 128)
FUSED_SPLITS = tuple(int(t) for t in env_str("FUSED_SPLITS", "32").split(",") if t)
GROUP_BYTES = int(env_float("GROUP_MB", 32.0) * (1 << 20))
GROUP_BYTES_FWD = int(env_float("GROUP_MB_FWD", GROUP_BYTES / (1 << 20)) * (1 << 20))
CHUNK_ROWS = env_int("CHUNK_ROWS", 16384)
STREAM_MOE = env_bool("STREAM_MOE", True)
DIRECT_MOE = env_bool("DIRECT_MOE", True)


def _chunks(segs, c: Config, device: torch.device | str = "cuda", fused: bool = False, group_bytes: int | None = None):
    """Split ``segs`` into launch groups ``(segments, first row, end row, row offsets [len + 1])``. A group's experts are
    limited by the bytes of their dequantized weights. ``fused``: groups whose segments are all <= FUSED_MAX_N rows
    never materialize weights, so only CHUNK_ROWS limits them (needs a pool that holds the whole layer)."""
    C = max(1, (group_bytes or GROUP_BYTES) // (2 * c.expert_dim * c.hidden * 2))
    groups, ch, rows, small = [], [], 0, 0
    dev = torch.device(device)

    for seg in segs:
        # 0: weights materialized; else fused, one launch per size class (a launch pads every expert to its row tile)
        sm = 1 + sum(seg[2] > t for t in FUSED_SPLITS) if fused and seg[2] <= FUSED_MAX_N else 0
        if ch and (sm != small or (not sm and len(ch) >= C) or rows + seg[2] > CHUNK_ROWS):
            groups.append(ch)
            ch, rows = [], 0
        small = sm
        ch.append(seg)
        rows += seg[2]
    if ch:
        groups.append(ch)
    # One host->device copy for every chunk's offsets, staged through pinned memory so it is truly async:
    # a pageable .to(cuda) blocks the host until the GPU stream drains, once per chunk.
    flat, spans = [], []
    for g in groups:
        s0 = g[0][1]
        spans.append((len(flat), len(flat) + len(g) + 1))
        flat.append(0)
        flat.extend(s + n - s0 for _, s, n in g)
    allo = _h2d_i32(flat, dev)
    return [(g, g[0][1], g[-1][1] + g[-1][2], allo[a:b]) for g, (a, b) in zip(groups, spans)]


class _LayerSlots:
    """Pool slots and byte offsets of the experts of ``es``: one acquire, one release and one small host->device copy.
    ``off[0/1/2]`` are the gate / up / down byte offsets into the pool."""

    def __init__(self, provider, layer, es):
        self.p, self.layer, self.es = provider, layer, es
        self.slots = provider.acquire_many(layer, es)
        sb = provider.slot_bytes
        (og, *_), (ou, *_), (od, *_) = provider.layout[layer]
        self.off = _h2d_i32([sl * sb + o for o in (og, ou, od) for sl in self.slots], provider.pool.device,
                            torch.int64).view(3, -1)
        self.at = 0

    def take(self, n):
        """Offsets of the next ``n`` experts, in ``es`` order."""
        self.at += n
        return self.off[:, self.at - n:self.at]

    def release(self):
        self.p.release_many(self.layer, self.es, self.slots)


def _layer_slots(provider, layer, segs, scales):
    """All of a layer's experts at once, if the pool holds the whole model (nothing can be evicted for them)."""
    if scales is not None or not getattr(provider, "holds_all", False):
        return None
    return _LayerSlots(provider, layer, [e for e, _, _ in segs])


UPLOAD_KERNEL = env_bool("UPLOAD_KERNEL", True)
_SMALL_PIN = {"buf": None, "pos": 0}
_SMALL_PIN_BYTES = 8 << 20


def small_pin_reset() -> None:
    """Rewind the small-transfer staging buffer. Call only after the device is synchronized (start of a step)."""
    _SMALL_PIN["pos"] = 0


def _h2d_i32(vals, dev, dtype=torch.int32):
    """Small host int list -> device tensor without a host sync. Staged through ONE pinned buffer allocated once and
    bump-allocated per step (per-call pin_memory() hits cudaHostAlloc for every new size, which syncs the device)."""
    t = torch.tensor(vals, dtype=dtype)
    if dev.type != "cuda":
        return t
    nb = t.numel() * t.element_size()
    st = _SMALL_PIN
    if st["buf"] is None:
        st["buf"] = torch.empty(_SMALL_PIN_BYTES, dtype=torch.uint8, pin_memory=True)
    a = -(-st["pos"] // 16) * 16
    if a + nb > _SMALL_PIN_BYTES:  # overflow (not expected within a step): fall back to one blocking copy
        return t.to(dev)
    st["pos"] = a + nb
    h = st["buf"][a:a + nb].view(dtype)
    h.copy_(t)
    return upload_small(h, dev) if UPLOAD_KERNEL else h.to(dev, non_blocking=True)


def _d2h_async(t):
    """Start copying ``t`` to the host; the returned function waits for that copy only and gives ``t.tolist()``."""
    if t.device.type != "cuda":
        return t.tolist
    nb = t.numel() * t.element_size()
    st = _SMALL_PIN
    if st["buf"] is None:
        st["buf"] = torch.empty(_SMALL_PIN_BYTES, dtype=torch.uint8, pin_memory=True)
    a = -(-st["pos"] // 16) * 16
    if a + nb > _SMALL_PIN_BYTES:
        return t.tolist
    st["pos"] = a + nb
    h = st["buf"][a:a + nb].view(t.dtype).view(t.shape)
    h.copy_(t, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()

    def read():
        ev.synchronize()
        return h.tolist()
    return read


_F16_CHECKED: set = set()


def _check_experts(layer, es, Ws, part, dtype):
    if dtype != torch.float16:
        return
    for e, W in zip(es, Ws):
        if (layer, e, part) not in _F16_CHECKED:
            check_fp16_range(W, f"layer {layer} expert {e} {part}")
            _F16_CHECKED.add((layer, e, part))


class _DenseChunk:
    def __init__(self, provider, layer, es, dtype, ch, s0, offs, scales=None, woff=None):
        self.p, self.layer, self.es, self.dtype, self.ch, self.s0 = provider, layer, es, dtype, ch, s0
        self.scale_gu, self.scale_d = scales if scales is not None else (None, None)
        self.Wgu = self.Wd = None

    def _w(self, part):
        if part == "gu":
            if self.Wgu is None:
                if self.scale_gu is not None:
                    self.Wgu = [(self.p.get(self.layer, e, torch.float32, "gu") * self.scale_gu[e]).to(self.dtype) for e in self.es]
                else:
                    self.Wgu = [self.p.get(self.layer, e, self.dtype, "gu") for e in self.es]
                _check_experts(self.layer, self.es, self.Wgu, "gu", self.dtype)
            return self.Wgu
        if self.Wd is None:
            if self.scale_d is not None:
                self.Wd = [(self.p.get(self.layer, e, torch.float32, "d") * self.scale_d[e]).to(self.dtype) for e in self.es]
            else:
                self.Wd = [self.p.get(self.layer, e, self.dtype, "d") for e in self.es]
            _check_experts(self.layer, self.es, self.Wd, "d", self.dtype)
        return self.Wd

    def _mm(self, x, Ws, trans, out=None, sel=None):
        x = x if sel is None else x[sel]
        if len(Ws) == 1:
            return torch.mm(x, Ws[0].t() if trans else Ws[0], out=out)
        if out is None:
            out = x.new_empty(x.shape[0], Ws[0].shape[0] if trans else Ws[0].shape[1])
        for (_, s, n), W in zip(self.ch, Ws):
            a = s - self.s0
            torch.mm(x[a:a + n], W.t() if trans else W, out=out[a:a + n])
        return out

    def gu(self, x, out=None, sel=None):
        return self._mm(x, self._w("gu"), True, out, sel)

    def gu_t(self, x, out=None, sel=None):
        return self._mm(x, self._w("gu"), False, out, sel)

    def d(self, x, out=None, sel=None):
        return self._mm(x, self._w("d"), True, out, sel)

    def d_t(self, x, out=None, sel=None):
        return self._mm(x, self._w("d"), False, out, sel)

    def release_gu(self):
        self.Wgu = None

    def release_d(self):
        self.Wd = None

    def close(self):
        self.Wgu = self.Wd = None


class _PoolChunk(_DenseChunk):
    """Dequantizes a chunk straight from ``StreamingExperts.pool`` into contiguous GPU buffers."""

    def __init__(self, provider, layer, es, dtype, ch, s0, offs, scales=None, woff=None):
        super().__init__(provider, layer, es, dtype, ch, s0, offs, scales=scales)
        p = provider
        (og, ng, qg, kg, rg), (ou, nu, qu, ku, ru), (od, nd, qd, kd, rd) = p.layout[layer]
        slots = p.acquire_many(layer, es)
        flat, sb = p.pool.view(-1), p.slot_bytes
        n = len(es)
        dev = p.pool.device
        Wgu = torch.empty(n, rg + ru, kg, dtype=dtype, device=dev)
        Wd = torch.empty(n, rd, kd, dtype=dtype, device=dev)
        rbg, rbd = ggml.row_bytes(qg, kg), ggml.row_bytes(qd, kd)
        s_gu, s_d = self.scale_gu, self.scale_d
        tmp_gu = torch.empty(rg + ru, kg, dtype=torch.float32, device=dev) if s_gu is not None else None
        tmp_d = torch.empty(rd, kd, dtype=torch.float32, device=dev) if s_d is not None else None
        for i, (e, sl) in enumerate(zip(es, slots)):
            b = sl * sb
            if s_gu is not None:
                ggml.dequantize(flat.narrow(0, b + og, ng + nu).view(-1, rbg), qg, kg, torch.float32, out=tmp_gu)
                Wgu[i].copy_(tmp_gu * s_gu[e])
            else:
                ggml.dequantize(flat.narrow(0, b + og, ng + nu).view(-1, rbg), qg, kg, dtype, out=Wgu[i])
            if s_d is not None:
                ggml.dequantize(flat.narrow(0, b + od, nd).view(-1, rbd), qd, kd, torch.float32, out=tmp_d)
                Wd[i].copy_(tmp_d * s_d[e])
            else:
                ggml.dequantize(flat.narrow(0, b + od, nd).view(-1, rbd), qd, kd, dtype, out=Wd[i])
        p.release_many(layer, es, slots)
        self.Wgu, self.Wd = Wgu, Wd
        _check_experts(layer, es, Wgu, "gu", dtype)
        _check_experts(layer, es, Wd, "d", dtype)

    def _w(self, part):
        return self.Wgu if part == "gu" else self.Wd


class _BatchChunk(_DenseChunk):
    """``_PoolChunk`` with one dequant launch and one grouped GEMM per chunk instead of one of each per expert."""

    def __init__(self, provider, layer, es, dtype, ch, s0, offs, scales=None, woff=None):
        from ..kernels.qgemm import dequant_many, ggemm
        super().__init__(provider, layer, es, dtype, ch, s0, offs, scales=scales)
        self.ggemm = ggemm
        p = provider
        (_, _, qg, kg, rg), (_, _, _, _, ru), (_, _, qd, kd, rd) = p.layout[layer]
        own = _LayerSlots(p, layer, es) if woff is None else None
        woff = own.off if own is not None else woff
        self.Wgu = dequant_many(p.pool, woff[0], rg + ru, kg, qg, dtype)
        self.Wd = dequant_many(p.pool, woff[2], rd, kd, qd, dtype)
        if own is not None:
            own.release()
        self.xoff = offs
        self.max_n = max(n for _, _, n in ch)
        _check_experts(layer, es, self.Wgu, "gu", dtype)
        _check_experts(layer, es, self.Wd, "d", dtype)

    def _w(self, part):
        return self.Wgu if part == "gu" else self.Wd

    def _mm(self, x, Ws, trans, out=None, sel=None):
        return self.ggemm(x.contiguous(), Ws, self.xoff, self.max_n, trans, out, sel)


def _pool_ok(provider, layer) -> bool:
    if not hasattr(provider, "acquire_many"):
        return False
    (og, ng, qg, kg, _), (ou, nu, qu, ku, _), (od, nd, qd, kd, _) = provider.layout[layer]
    return qg == qu and kg == ku and og + ng == ou


class _FusedChunk:
    def __init__(self, provider, layer, es, dtype, ch, s0, offs, scales=None, woff=None):
        from ..kernels.qgemm import qgemm
        self.qgemm = qgemm
        self.p, self.layer, self.es = provider, layer, es
        self.own = _LayerSlots(provider, layer, es) if woff is None else None
        self.woff = self.own.off if woff is None else woff
        self.xoff = offs
        self.max_n = max(n for _, _, n in ch)
        (self.og, self.ng, self.qg, self.kg, self.rg), (self.ou, self.nu, self.qu, self.ku, self.ru), \
            (self.od, self.nd, self.qd, self.kd, self.rd) = provider.layout[layer]
        self.joint = self.qg == self.qu and self.kg == self.ku and self.og + self.ng == self.ou

    def _q(self, x, off, R, K, qt, trans, out=None, sel=None):
        return self.qgemm(x.contiguous(), self.p.pool, off, self.xoff, self.max_n, R, K, qt, trans, out, sel)

    def gu(self, x, out=None, sel=None):
        if self.joint:
            return self._q(x, self.woff[0], self.rg + self.ru, self.kg, self.qg, True, out, sel)
        y = out if out is not None else x.new_empty(x.shape[0] if sel is None else sel.numel(), self.rg + self.ru)
        self._q(x, self.woff[0], self.rg, self.kg, self.qg, True, y[:, :self.rg], sel)
        self._q(x, self.woff[1], self.ru, self.ku, self.qu, True, y[:, self.rg:], sel)
        return y

    def gu_t(self, x, out=None, sel=None):
        if self.joint:
            return self._q(x, self.woff[0], self.rg + self.ru, self.kg, self.qg, False, out, sel)
        y = self._q(x[:, :self.rg], self.woff[0], self.rg, self.kg, self.qg, False, out, sel)
        return y.add_(self._q(x[:, self.rg:], self.woff[1], self.ru, self.ku, self.qu, False, None, sel))

    def d(self, x, out=None, sel=None):
        return self._q(x, self.woff[2], self.rd, self.kd, self.qd, True, out, sel)

    def d_t(self, x, out=None, sel=None):
        return self._q(x, self.woff[2], self.rd, self.kd, self.qd, False, out, sel)

    def release_gu(self):
        pass

    def release_d(self):
        pass

    def close(self):
        if self.own is not None:
            self.own.release()


def _fused_ok(provider, layer, scales=None) -> bool:
    if scales is not None and (scales[0] is not None or scales[1] is not None):
        return False
    if EXPERTS_MODE != "fused" or not hasattr(provider, "acquire_many"):
        return False
    from ..kernels.qgemm import FAST
    return all(q in FAST and k % 256 == 0 for _, _, q, k, _ in provider.layout[layer])


def _combine_rows(rows, order, w, k, dtype=None, scale=None):
    if rows.is_cuda:
        from ..kernels.combine import combine
        pos = torch.empty_like(order)
        pos[order] = torch.arange(order.numel(), device=order.device)
        return combine(rows, pos, w, k, dtype, scale)
    if w is not None:
        rows = rows * w.reshape(-1)[order, None]
    y = torch.empty_like(rows)
    y[order] = rows
    return y.view(-1, k, rows.shape[1]).sum(1)


POOL_CHUNK = env_bool("POOL_CHUNK", True)
BALANCE_CHUNKS = env_bool("BALANCE_CHUNKS", True)
BATCH_CHUNK = env_bool("BATCH_CHUNK", True)


def _chunk_kind(fused: bool, ch, pool: bool = False, dtype=torch.bfloat16):
    if fused and max(n for _, _, n in ch) <= FUSED_MAX_N:
        return _FusedChunk
    if fused and pool and BATCH_CHUNK and len(ch) > 1 and dtype.itemsize == 2:
        return _BatchChunk
    return _PoolChunk if pool else _DenseChunk


def _subchunks(ch, s0, s1, fused):
    if not fused and len(ch) == 1 and s1 - s0 > CHUNK_ROWS:
        e = ch[0][0]
        return [(a, min(a + CHUNK_ROWS, s1), [(e, a, min(a + CHUNK_ROWS, s1) - a)]) for a in range(s0, s1, CHUNK_ROWS)]
    return [(s0, s1, ch)]


def _direct_ok(x, f16: bool, lora) -> bool:
    return DIRECT_MOE and x.is_cuda and not f16 and lora is None


def _direct_forward(x, w, order, segs, layer, provider, c, k, scales, fused, pool, gu_all=None):
    """Every routed row is read straight from ``x`` inside the expert GEMM and written once to ``rows``; one kernel then
    weights and sums the k rows of each token. No per-chunk gather, fp32 conversion or scatter-add. The gate/up
    projections are left in ``gu_all`` [rows, 2 * expert_dim] if given."""
    tok = order // k
    rows = x.new_empty(order.numel(), x.shape[1])
    slots = _layer_slots(provider, layer, segs, scales)
    for ch, s0, s1, offs in _chunks(segs, c, x.device, fused and slots is not None, GROUP_BYTES_FWD):
        kind = _chunk_kind(fused, ch, pool, x.dtype)
        woff = slots.take(len(ch)) if slots is not None else None
        W = kind(provider, layer, [e for e, _, _ in ch], x.dtype, ch, s0, offs, scales=scales, woff=woff)
        gu = W.gu(x, sel=tok[s0:s1], out=None if gu_all is None else gu_all[s0:s1])
        W.release_gu()
        h = _act_fwd(gu, c)
        del gu
        W.d(h, out=rows[s0:s1])
        W.close()
    if slots is not None:
        slots.release()
    return _combine_rows(rows, order, w, k, x.dtype)


def _direct_backward(x, gy, ws, order, segs, layer, provider, c, k, scales, fused, pool, gu_all=None):
    tok = order // k
    gy = gy.to(x.dtype)
    rows, dws = x.new_empty(order.numel(), x.shape[1]), ws.new_empty(order.numel())
    slots = _layer_slots(provider, layer, segs, scales)
    for ch, s0, s1, offs in _chunks(segs, c, x.device, fused and slots is not None):
        kind = _chunk_kind(fused, ch, pool, x.dtype)
        woff = slots.take(len(ch)) if slots is not None else None
        W = kind(provider, layer, [e for e, _, _ in ch], x.dtype, ch, s0, offs, scales=scales, woff=woff)
        sel = tok[s0:s1]
        gu, p = W.gu(x, sel=sel) if gu_all is None else gu_all[s0:s1], W.d_t(gy, sel=sel)
        W.release_d()
        dgu, dws[s0:s1] = _act_bwd(gu, p, ws[s0:s1], c)
        del gu, p
        W.gu_t(dgu, out=rows[s0:s1])
        del dgu
        W.close()
    if slots is not None:
        slots.release()
    return rows, dws


class ExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, idx, A_gu, B_gu, A_d, B_d, layer: int, provider: ExpertProvider, c: Config,
                skip: bool = False, lora: ExpertLoRA | None = None, plans: dict | None = None, key=None,
                bwd_keep=None, scales=None):
        N, H = x.shape
        k = idx.shape[1]
        ctx.save_for_backward(x, w, idx)
        ctx.layer, ctx.provider, ctx.c, ctx.lora = layer, provider, c, lora
        ctx.bwd_keep = None if bwd_keep is None else (bwd_keep if isinstance(bwd_keep, (set, frozenset)) else set(bwd_keep))
        ctx.scales = scales
        ctx.plan = ctx.gu = None
        if skip:
            if plans is not None:
                plan, gu = plans.pop(key, None), plans.pop(("gu", key), None)
                if plan is not None:
                    order, segs, idx16 = plan
                    if idx16.shape == idx.shape:
                        guards.flag(f"layer {layer}: backward-phase routing differs from forward", idx16 != idx.to(torch.int16))
                        ctx.plan = (order, segs)
                        ctx.gu = gu
                    else:
                        guards.flag(f"layer {layer}: backward-phase MoE chunk shape differs from forward",
                                    torch.ones((), dtype=torch.bool, device=x.device))
            return x.new_zeros(N, H)
        group = _group if (HOST_SEQ and not _fused_ok(provider, layer, scales)) else _group_by_count
        order, segs = group(idx, c.n_experts)
        if plans is not None:
            plans[key] = (order, segs, idx.to(torch.int16))
        f16 = f16_mod.ENABLED and x.is_cuda and x.dtype != torch.float32
        xdtype = torch.float16 if f16 else x.dtype
        if _direct_ok(x, f16, lora):
            provider.prepare(layer, [e for e, _, _ in segs])
            keep = plans is not None and "gu_arena" in plans  # for the backward, which would compute them again
            gu_all = x.new_empty(order.numel(), 2 * c.expert_dim) if keep else None
            y = _direct_forward(x, w, order, segs, layer, provider, c, k, scales, _fused_ok(provider, layer, scales),
                                POOL_CHUNK and _pool_ok(provider, layer), gu_all)
            if keep:
                plans["gu", key] = copy_to_pinned(gu_all, plans["gu_arena"])
            return y
        lw = _lora_cast(lora, xdtype)
        tok = order // k
        if STREAM_MOE:
            w_ord = w.reshape(-1)[order].float()
            y = torch.zeros(N, H, dtype=torch.float32, device=x.device)
        else:
            if f16:
                xs, xinv = rowscale16(x[tok])
                oscale = xinv.new_empty(xinv.shape)
            else:
                xs = x[tok]
            out = xs.new_empty(xs.shape[0], H)
        provider.prepare(layer, [e for e, _, _ in segs])
        fused = _fused_ok(provider, layer, scales) and not f16
        pool = POOL_CHUNK and _pool_ok(provider, layer)
        for ch, s0, s1, offs in _chunks(segs, c, x.device):
            es = [e for e, _, _ in ch]
            W = _chunk_kind(fused, ch, pool, xdtype)(provider, layer, es, xdtype, ch, s0, offs, scales=scales)
            sub = _subchunks(ch, s0, s1, fused)
            for si, (ss0, ss1, sch) in enumerate(sub):
                if STREAM_MOE:
                    tok_c = tok[ss0:ss1]
                    xc, xinv_c = rowscale16(x[tok_c]) if f16 else (x[tok_c], None)
                else:
                    xc, xinv_c = xs[ss0:ss1], (xinv[ss0:ss1] if f16 else None)
                gu = W.gu(xc)
                if si == len(sub) - 1:
                    W.release_gu()
                if lw:
                    for e, s, n in sch:
                        if e in lora.slot:
                            i, a = lora.slot[e], s - ss0
                            gu[a:a + n].addmm_(xc[a:a + n] @ lw[0][i].t(), lw[1][i].t(), alpha=lora.scale)
                if f16:
                    h, oscale_c = rowscale16(_act_fwd(gu, c, xinv_c))
                else:
                    h, oscale_c = _act_fwd(gu, c), None
                del gu
                o = W.d(h)
                if lw:
                    for e, s, n in sch:
                        if e in lora.slot:
                            i, a = lora.slot[e], s - ss0
                            o[a:a + n].addmm_(h[a:a + n] @ lw[2][i].t(), lw[3][i].t(), alpha=lora.scale)
                if STREAM_MOE:
                    scale_c = w_ord[ss0:ss1] * oscale_c if f16 else w_ord[ss0:ss1]
                    o_f = unscale(o, scale_c, torch.float32) if o.is_cuda else o.float() * scale_c[:, None]
                    del o
                    y.index_add_(0, tok_c, o_f)
                    del h, o_f
                else:
                    if f16:
                        oscale[ss0:ss1] = oscale_c
                    out[ss0:ss1] = o
                    del h, o
            W.close()
        if STREAM_MOE:
            return y.to(x.dtype)
        del xs
        return _combine_rows(out, order, w, k, x.dtype, oscale if f16 else None)

    @staticmethod
    def backward(ctx, gy):
        x, w, idx = ctx.saved_tensors
        N, H = x.shape
        k = idx.shape[1]
        layer, provider, lora, scales = ctx.layer, ctx.provider, ctx.lora, ctx.scales
        group = _group if (HOST_SEQ and not _fused_ok(provider, layer, scales)) else _group_by_count
        order, segs = ctx.plan if ctx.plan is not None else group(idx, ctx.c.n_experts)
        gu_all, ctx.plan, ctx.gu = ctx.gu, None, None
        if ctx.bwd_keep is not None:
            kept_segs, chunks, pos = [], [], 0
            for e, s, n in segs:
                if e in ctx.bwd_keep:
                    chunks.append(order[s:s + n])
                    kept_segs.append((e, pos, n))
                    pos += n
            order = torch.cat(chunks) if chunks else order[:0]
            segs = kept_segs
        tok = order // k
        f16 = f16_mod.ENABLED and x.is_cuda and x.dtype != torch.float32
        xdtype = torch.float16 if f16 else x.dtype
        ws = w.reshape(-1)[order].float()
        R = order.numel()
        lw = _lora_cast(lora, xdtype)
        g = [torch.zeros_like(t) for t in (lora.A_gu, lora.B_gu, lora.A_d, lora.B_d)] if lw else None
        if not segs:
            ga = g if g else [None] * 4
            return (torch.zeros_like(x), torch.zeros_like(w), None, *ga, None, None, None, None, None, None, None, None, None)
        if R == N * k and _direct_ok(x, f16, lora):
            provider.prepare(layer, [e for e, _, _ in segs])
            rows, dws = _direct_backward(x, gy, ws, order, segs, layer, provider, ctx.c, k, scales,
                                         _fused_ok(provider, layer, scales), POOL_CHUNK and _pool_ok(provider, layer),
                                         None if gu_all is None else gu_all.to(x.device, non_blocking=True))
            dw = torch.empty_like(dws)
            dw[order] = dws
            return (_combine_rows(rows, order, None, k, x.dtype), dw.view(N, k).to(w.dtype), None, *[None] * 13)
        dws = ws.new_empty(R)
        if STREAM_MOE:
            dx_tok = torch.zeros(N, H, dtype=torch.float32, device=x.device)
        else:
            if f16:
                xs, xinv = rowscale16(x[tok])
                gys, ginv = rowscale16(gy[tok])
                dscale = ginv.new_empty(ginv.shape)
            else:
                xs, gys = x[tok], gy[tok].to(x.dtype)
            dxs = xs.new_empty(R, H)
        provider.prepare(layer, [e for e, _, _ in segs])
        fused = _fused_ok(provider, layer, scales) and not f16
        pool = POOL_CHUNK and _pool_ok(provider, layer)
        for ch, s0, s1, offs in _chunks(segs, ctx.c, x.device):
            es = [e for e, _, _ in ch]
            W = _chunk_kind(fused, ch, pool, xdtype)(provider, layer, es, xdtype, ch, s0, offs, scales=scales)
            sub = _subchunks(ch, s0, s1, fused)
            for si, (ss0, ss1, sch) in enumerate(sub):
                wc = ws[ss0:ss1]
                if STREAM_MOE:
                    tok_c = tok[ss0:ss1]
                    if f16:
                        xc, xinv_c = rowscale16(x[tok_c])
                        gc, ginv_c = rowscale16(gy[tok_c])
                    else:
                        xc, gc = x[tok_c], gy[tok_c].to(x.dtype)
                        xinv_c = ginv_c = None
                else:
                    xc, gc = xs[ss0:ss1], gys[ss0:ss1]
                    xinv_c = xinv[ss0:ss1] if f16 else None
                    ginv_c = ginv[ss0:ss1] if f16 else None
                gu = W.gu(xc)
                p = W.d_t(gc)
                if si == len(sub) - 1:
                    W.release_d()
                a1 = {}
                if lw:
                    for e, s, n in sch:
                        if e not in lora.slot:
                            continue
                        i, a, sc = lora.slot[e], s - ss0, lora.scale
                        a1[e] = xc[a:a + n] @ lw[0][i].t()
                        gu[a:a + n].addmm_(a1[e], lw[1][i].t(), alpha=sc)
                        gB = gc[a:a + n] @ lw[3][i]
                        p[a:a + n].addmm_(gB, lw[2][i], alpha=sc)
                        if f16:
                            hs = _act_fwd(gu[a:a + n], ctx.c, xinv_c[a:a + n])
                            wr_g = (wc[a:a + n] * ginv_c[a:a + n])[:, None]
                            g[3][i] += sc * (gc[a:a + n].float().t() @ ((hs @ lw[2][i].float().t()) * wr_g))
                            g[2][i] += sc * ((gB.float() * wr_g).t() @ hs)
                        else:
                            hs = _act_fwd(gu[a:a + n], ctx.c)
                            wr = wc[a:a + n, None].to(x.dtype)
                            g[3][i] += (sc * gc[a:a + n].t() @ ((hs @ lw[2][i].t()) * wr)).float()
                            g[2][i] += (sc * (gB * wr).t() @ hs).float()
                if f16:
                    dgu, dws_c = _act_bwd(gu, p, wc, ctx.c, xinv_c, torch.float32)
                    dgu, dscale_c = rowscale16(dgu)
                    dscale_c = dscale_c * ginv_c
                    dws[ss0:ss1] = dws_c * ginv_c
                else:
                    dgu, dws[ss0:ss1] = _act_bwd(gu, p, wc, ctx.c)
                    dscale_c = None
                del gu, p
                dx = W.gu_t(dgu)
                if lw:
                    for e, s, n in sch:
                        if e not in lora.slot:
                            continue
                        i, a, sc = lora.slot[e], s - ss0, lora.scale
                        t = dgu[a:a + n] @ lw[1][i]
                        dx[a:a + n].addmm_(t, lw[0][i], alpha=sc)
                        a1_e = a1.pop(e)
                        if f16:
                            sx = (dscale_c[a:a + n] * xinv_c[a:a + n])[:, None]
                            g[1][i] += sc * (dgu[a:a + n].float().t() @ (a1_e.float() * sx))
                            g[0][i] += sc * ((t.float() * sx).t() @ xc[a:a + n].float())
                        else:
                            g[1][i] += (sc * dgu[a:a + n].t() @ a1_e).float()
                            g[0][i] += (sc * t.t() @ xc[a:a + n]).float()
                if STREAM_MOE:
                    dx_f = unscale(dx, dscale_c, torch.float32) if f16 else dx.float()
                    del dgu, dx
                    dx_tok.index_add_(0, tok_c, dx_f)
                    del dx_f
                else:
                    if f16:
                        dscale[ss0:ss1] = dscale_c
                    dxs[ss0:ss1] = dx
                    del dgu, dx
            W.close()
            del W
        dw = torch.zeros(N * k, dtype=dws.dtype, device=dws.device)
        dw[order] = dws
        ga = g if g else [None] * 4
        if STREAM_MOE:
            dx_out = dx_tok.to(x.dtype)
        else:
            del xs, gys
            if ctx.bwd_keep is not None and order.numel() < N * k:
                dx_tok = torch.zeros(N, H, dtype=torch.float32, device=x.device)
                dx_f = unscale(dxs, dscale, torch.float32) if f16 else dxs.float()
                dx_tok.index_add_(0, tok, dx_f)
                dx_out = dx_tok.to(x.dtype)
            else:
                dx_out = _combine_rows(dxs, order, None, k, x.dtype, dscale if f16 else None)
        return (dx_out, dw.view(N, k).to(w.dtype), None, *ga, None, None, None, None, None, None, None, None, None)


class ExpertsFnLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, idx, A_gu, B_gu, A_d, B_d, layer: int, provider: ExpertProvider, c: Config,
                skip: bool = False, lora: ExpertLoRA | None = None, scales=None):
        N, H = x.shape
        k = idx.shape[1]
        ctx.save_for_backward(x, w, idx)
        ctx.layer, ctx.provider, ctx.c, ctx.lora, ctx.scales = layer, provider, c, lora, scales
        if skip:
            return x.new_zeros(N, H)
        order, segs = _group(idx, c.n_experts)
        xs = x[order // k]
        R = xs.shape[0]
        lw = _lora_cast(lora, x.dtype)
        gu = x.new_empty(R, 2 * c.expert_dim)
        s_gu, s_d = scales if scales is not None else (None, None)

        def gu_pass(e, W, s, n):
            torch.mm(xs[s:s + n], W.t(), out=gu[s:s + n])
            if lw and e in lora.slot:
                i = lora.slot[e]
                gu[s:s + n].addmm_(xs[s:s + n] @ lw[0][i].t(), lw[1][i].t(), alpha=lora.scale)

        _per_expert(provider, layer, segs, x.dtype, "gu", gu_pass, s_gu)
        xs = None
        h = _act_fwd(gu, c)
        gu = None
        out = x.new_empty(R, H)

        def d_pass(e, W, s, n):
            torch.mm(h[s:s + n], W.t(), out=out[s:s + n])
            if lw and e in lora.slot:
                i = lora.slot[e]
                out[s:s + n].addmm_(h[s:s + n] @ lw[2][i].t(), lw[3][i].t(), alpha=lora.scale)

        _per_expert(provider, layer, segs, x.dtype, "d", d_pass, s_d)
        out *= w.reshape(-1)[order, None]
        y = torch.empty_like(out)
        y[order] = out
        return y.view(N, k, H).sum(1)

    @staticmethod
    def backward(ctx, gy):
        x, w, idx = ctx.saved_tensors
        N, H = x.shape
        k = idx.shape[1]
        layer, provider, lora, scales = ctx.layer, ctx.provider, ctx.lora, ctx.scales
        s_gu, s_d = scales if scales is not None else (None, None)
        order, segs = _group(idx, ctx.c.n_experts)
        tok = order // k
        xs, gys = x[tok], gy[tok].to(x.dtype)
        ws = w.reshape(-1)[order]
        R = xs.shape[0]
        I = ctx.c.expert_dim
        gu = x.new_empty(R, 2 * I)
        p = x.new_empty(R, I)
        lw = _lora_cast(lora, x.dtype)
        g = [torch.zeros_like(t) for t in (lora.A_gu, lora.B_gu, lora.A_d, lora.B_d)] if lw else None
        a1 = {}

        def pass_a_gu(e, W, s, n):
            torch.mm(xs[s:s + n], W.t(), out=gu[s:s + n])
            if lw and e in lora.slot:
                i = lora.slot[e]
                a1[e] = xs[s:s + n] @ lw[0][i].t()
                gu[s:s + n].addmm_(a1[e], lw[1][i].t(), alpha=lora.scale)

        def pass_a_d(e, W, s, n):
            torch.mm(gys[s:s + n], W, out=p[s:s + n])
            if lw and e in lora.slot:
                i, sc = lora.slot[e], lora.scale
                gB = gys[s:s + n] @ lw[3][i]
                p[s:s + n].addmm_(gB, lw[2][i], alpha=sc)
                hs = _act_fwd(gu[s:s + n], ctx.c)
                wr = ws[s:s + n, None]
                g[3][i] += (sc * gys[s:s + n].t() @ ((hs @ lw[2][i].t()) * wr)).float()
                g[2][i] += (sc * (gB * wr).t() @ hs).float()

        _per_expert(provider, layer, segs, x.dtype, "gu", pass_a_gu, s_gu)
        _per_expert(provider, layer, segs, x.dtype, "d", pass_a_d, s_d)
        gys = None
        dgu, dws = _act_bwd(gu, p, ws.float(), ctx.c)
        gu = p = None
        dxs = x.new_empty(R, H)

        def pass_b(e, W, s, n):
            torch.mm(dgu[s:s + n], W, out=dxs[s:s + n])
            if lw and e in lora.slot:
                i, sc = lora.slot[e], lora.scale
                t = dgu[s:s + n] @ lw[1][i]
                dxs[s:s + n].addmm_(t, lw[0][i], alpha=sc)
                g[1][i] += (sc * dgu[s:s + n].t() @ a1.pop(e)).float()
                g[0][i] += (sc * t.t() @ xs[s:s + n]).float()

        _per_expert(provider, layer, segs, x.dtype, "gu", pass_b, s_gu)
        dgu = xs = None
        dx = torch.empty_like(dxs)
        dx[order] = dxs
        dw = torch.empty_like(dws)
        dw[order] = dws
        ga = g if g else [None] * 4
        return (dx.view(N, k, H).sum(1), dw.view(N, k).to(w.dtype), None, *ga, None, None, None, None, None, None)


def _lora_cast(lora, dtype):
    return None if lora is None else [t.detach().to(dtype) for t in (lora.A_gu, lora.B_gu, lora.A_d, lora.B_d)]


class MoE(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c, self.layer = c, layer
        self.sigmoid_router = c.arch == "inkling2_loop"
        router_dt = torch.float32 if self.sigmoid_router else dtype
        self.register_buffer("router", g.dequant(p + "ffn_gate_inp", router_dt, device), persistent=False)
        if self.sigmoid_router:
            bname = p + "exp_probs_b.bias"
            rb = g.dequant(bname, torch.float32, device).reshape(-1) if g.has(bname) else torch.zeros(c.n_experts, dtype=torch.float32, device=device)
            self.register_buffer("router_bias", rb, persistent=False)
        else:
            self.router_bias = None
        s_gu, s_d = g.expert_scales(layer, device)
        self.register_buffer("scale_gu", s_gu, persistent=False)
        self.register_buffer("scale_d", s_d, persistent=False)

        self.has_shared = g.has(p + "ffn_gate_shexp")
        if self.has_shared:
            self.register_buffer("shared_gate", g.dequant(p + "ffn_gate_inp_shexp", dtype, device).reshape(1, -1), persistent=False)
            self.sg = LoRALinear(QWeight.load(g, p + "ffn_gate_shexp", device), rank)
            self.su = LoRALinear(QWeight.load(g, p + "ffn_up_shexp", device), rank)
            self.sd = LoRALinear(QWeight.load(g, p + "ffn_down_shexp", device), rank)
        self.experts: ExpertProvider | None = None
        self.record_used: set | None = None
        self.skip_expert_forward = False
        self.token_chunk = env_int("MOE_CHUNK", 8192)
        self.route_counts: torch.Tensor | None = None
        self.route_gates: torch.Tensor | None = None
        self.expert_lora: ExpertLoRA | None = None
        self.plans: dict | None = None
        self.bwd_topk_mass: int = 0
        self.record_bwd_used: set | None = None
        self.expert_mask: torch.Tensor | None = None
        self.eval_exact: bool = False
        self.train_topk: int = 0

    def add_expert_lora(self, experts, rank: int, alpha: float):
        if self.has_shared and self.sg.rank:
            dev = self.sg.A.device
        elif self.router.is_cuda or torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = self.router.device
        self.expert_lora = ExpertLoRA(sorted(experts), self.c.hidden, self.c.expert_dim, rank, alpha, dev) if experts else None

    def _compute_bwd_keep(self, w: torch.Tensor, idx: torch.Tensor) -> list[int] | None:
        if self.bwd_topk_mass <= 0 or self.bwd_topk_mass >= self.c.n_experts:
            return None
        mass = torch.zeros(self.c.n_experts, device=w.device, dtype=torch.float32)
        mass.index_add_(0, idx.reshape(-1), w.reshape(-1).float())
        keep_set = set(torch.topk(mass, self.bwd_topk_mass).indices.tolist())
        if self.expert_lora is not None:
            keep_set.update(self.expert_lora.experts)
        return sorted(keep_set)

    def _scores(self, x):
        if self.sigmoid_router:
            return torch.sigmoid(F.linear(x.float(), self.router.float()))
        logits = F.linear(x, self.router)
        if self.expert_mask is not None and not self.eval_exact:
            logits = logits.masked_fill(~self.expert_mask.to(logits.device), float("-inf"))
        return F.softmax(logits, dim=-1, dtype=torch.float)

    def route(self, x):
        k = self.train_topk if (0 < self.train_topk < self.c.top_k and not self.eval_exact) else self.c.top_k
        if self.sigmoid_router:
            scores = self._scores(x)
            sel = scores + self.router_bias
            if self.expert_mask is not None and not self.eval_exact:
                sel = sel.masked_fill(~self.expert_mask.to(sel.device), float("-inf"))
            idx = torch.topk(sel, k, dim=-1).indices
            top = scores.gather(-1, idx)
            top = (top / (top.sum(-1, keepdim=True) + 1e-20)) * self.c.route_scale
            return top.to(x.dtype), idx
        probs = self._scores(x)
        top, idx = torch.topk(probs, k, dim=-1)
        top = top / top.sum(-1, keepdim=True)
        return top.to(x.dtype), idx

    def forward(self, x):
        if self.has_shared:
            def _run_shared(inp):
                with shared_input():
                    sg, su = self.sg(inp), self.su(inp)
                return torch.sigmoid(F.linear(inp, self.shared_gate)) * self.sd(F.silu(sg) * su)

            if self.skip_expert_forward and x.shape[0] > 16384:
                shared_out = torch.utils.checkpoint.checkpoint(_run_shared, x, use_reentrant=False)
            else:
                shared_out = _run_shared(x)
        else:
            shared_out = None
        if self.skip_expert_forward and self.plans is not None and "_idx" in self.plans:
            idx = self.plans.pop("_idx").long()
            scores = self._scores(x)
            top = scores.gather(-1, idx)
            if self.sigmoid_router:
                w = ((top / (top.sum(-1, keepdim=True) + 1e-20)) * self.c.route_scale).to(x.dtype)
            else:
                w = (top / top.sum(-1, keepdim=True)).to(x.dtype)
        else:
            w, idx = self.route(x)
            if not self.skip_expert_forward and self.plans is not None:
                self.plans["_idx"] = idx.to(torch.int16)
        if self.skip_expert_forward:
            bwd_keep = self.plans.pop("_bwd_keep", None) if (self.plans is not None and "_bwd_keep" in self.plans) else self._compute_bwd_keep(w, idx)
        else:
            bwd_keep = self._compute_bwd_keep(w, idx)
            if self.plans is not None and bwd_keep is not None:
                self.plans["_bwd_keep"] = bwd_keep
            if self.record_bwd_used is not None and bwd_keep is not None:
                self.record_bwd_used.update(bwd_keep)
        plans = self.plans if EXPERTS_MODE != "loop" and not self.skip_expert_forward and self.plans is not None else None
        if self.record_used is not None and plans is None:
            self.record_used.update(torch.unique(idx).tolist())
        if not self.skip_expert_forward:
            if self.route_counts is not None:
                self.route_counts += torch.bincount(idx.reshape(-1), minlength=self.c.n_experts)
            if self.route_gates is not None:
                self.route_gates.index_add_(0, idx.reshape(-1), w.reshape(-1).float())
        C = self.token_chunk
        if BALANCE_CHUNKS and x.shape[0] > C:
            C = -(-x.shape[0] // max(1, round(x.shape[0] / C)))
        el = self.expert_lora
        lp = (el.A_gu, el.B_gu, el.A_d, el.B_d) if el is not None else (None,) * 4
        scales = (self.scale_gu, self.scale_d) if (self.scale_gu is not None or self.scale_d is not None) else None
        fn = ExpertsFnLoop if ((EXPERTS_MODE == "loop" or not x.is_cuda) and bwd_keep is None) else ExpertsFn
        if x.shape[0] <= C:
            args = (self.layer, self.experts, self.c, self.skip_expert_forward, el)
            if fn is ExpertsFn:
                args = (*args, self.plans, 0, bwd_keep, scales)
            else:
                args = (*args, scales)
            y = fn.apply(x, w, idx, *lp, *args)
        elif fn is ExpertsFnLoop:
            y = torch.cat([ExpertsFnLoop.apply(x[i:i + C], w[i:i + C], idx[i:i + C], *lp, self.layer, self.experts,
                                               self.c, self.skip_expert_forward, el, scales) for i in range(0, x.shape[0], C)])
        else:
            y = torch.cat([ExpertsFn.apply(x[i:i + C], w[i:i + C], idx[i:i + C], *lp, self.layer, self.experts, self.c,
                                           self.skip_expert_forward, el, self.plans, i, bwd_keep, scales) for i in range(0, x.shape[0], C)])
        if fn is ExpertsFn and plans is not None and self.record_used is not None:
            for i in range(0, x.shape[0], C):
                self.record_used.update(e for e, _, _ in plans[i][1])
        return y + shared_out if shared_out is not None else y


class DecoderLayer(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int = 16, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c, self.layer, self.kind = c, layer, c.layer_types[layer]
        self.mixer = GatedDeltaNet(g, layer, rank, dtype, device=device) if self.kind == "linear" else Attention(g, layer, rank, dtype, device=device)
        self.mlp = MoE(g, layer, rank, dtype, device=device)
        self.register_buffer("in_norm", g.dequant(p + "attn_norm", torch.float32, device).reshape(-1), persistent=False)
        post = p + ("post_attention_norm" if g.has(p + "post_attention_norm") else "ffn_norm")
        self.register_buffer("post_norm", g.dequant(post, torch.float32, device).reshape(-1), persistent=False)

    def mix(self, x, ids=None):
        return x + self.mixer(rms_norm(x, self.in_norm, self.c.eps))

    def ffn(self, h):
        return h + self.mlp(rms_norm(h, self.post_norm, self.c.eps))

    def forward(self, x, ids=None):
        h = self.mix(x, ids=ids)
        B, T, H = h.shape
        return self.ffn(h.reshape(-1, H)).view(B, T, H)

    def lora_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
