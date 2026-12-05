"""Inkling 2 Mini (``inkling2_loop``) modules for ruskin.

Implements the exact Inkling 2 Mini architecture from llama.cpp GGUF checkpoints (``UD-Q4_K_XL`` NVFP4,
``UD-Q3_K_XL``, etc.):
- Block attention residuals (``depth_attention`` over normalized closed block states + running sum).
- 3-pass looped middle core (layers 6..17 shared physically across passes 0, 1, 2) with learned cross-pass
  ``MessageGate`` modules (``loop_{q,k,v,ffn}_ctrl_{down,forget,gain}``).
- Hybrid sliding-window + global attention with L2-clipped Q/K, unweighted-RMS V, data-dependent relative position
  bias, per-head learned sink logits, log-length scaling, sigmoid output gate, and 4 causal short convolutions
  (static on sliding layers, dynamic per-head taps on global layers).
- Sigmoid + bias MoE router, merged ``ffn_gate_up_exps`` + per-expert global ``.scale`` tensors, and SiTU
  softcapped SwiGLU activation.
- Softcapped LM head over the unpadded vocabulary.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_file import Config, GGUFModel
from .layers import LoRALinear, MoE, QLinear, QWeight, rms_norm

_DEPTH_EPS = 1e-6


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


def depth_normalized(x: torch.Tensor) -> torch.Tensor:
    return unweighted_rms_norm(x, _DEPTH_EPS)


def depth_attention(sources: list[torch.Tensor], queries: torch.Tensor) -> torch.Tensor:
    """``sources``: list of ``[..., H]`` fp32 RMS-normalized states; ``queries``: ``[Q, H]`` fp32.
    Returns ``[..., Q, H]`` fp32 weighted sum over depth."""
    H = sources[0].shape[-1]
    scale = H ** -0.5
    logits = torch.stack([F.linear(s.float(), queries.float()) for s in sources], dim=-1) * scale  # [..., Q, N]
    p = torch.softmax(logits, dim=-1)
    out = p[..., 0:1] * sources[0].float().unsqueeze(-2)
    for j in range(1, len(sources)):
        out = out + p[..., j : j + 1] * sources[j].float().unsqueeze(-2)
    return out


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    if scale is not None:
        x = x * scale
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def log_scale(T: int, n_floor: int, alpha: float, device: torch.device) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)
    tau = 1.0 + alpha * torch.log(((pos + 1.0) / n_floor).clamp(min=1.0))
    return tau.view(1, T, 1, 1)


def short_conv_seq(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    dynamic: torch.Tensor | None = None,
    head_dim: int = 1,
) -> torch.Tensor:
    """Causal short convolution over ``x [B, T, C]``.

    ``weight`` is ``[K, C]`` fp32 with lag 0 = current token (already undone from GGUF's oldest-tap-first layout).
    ``dynamic`` (global layers only) is ``[B, T, kv_heads, K]`` fp32, repeated across ``head_dim`` channels.
    Returns ``(x + sum_lag (weight[lag] + dyn[..., lag]) * x_{t-lag}) / sqrt(2K+1 if dyn else K+1)`` in ``x.dtype``.
    """
    B, T, C = x.shape
    K = weight.shape[0]
    xf = x.float()
    acc = None
    for lag in range(K):
        w = weight[lag].float()  # [C]
        if dynamic is not None:
            w = w.view(1, 1, C) + dynamic[:, :, :, lag].repeat_interleave(head_dim, dim=-1)
        if lag == 0:
            shifted = xf
        elif lag < T:
            shifted = F.pad(xf[:, :-lag], (0, 0, lag, 0))
        else:
            shifted = torch.zeros_like(xf)
        term = shifted * w
        acc = term if acc is None else acc + term
    scale = 1.0 / math.sqrt((2 * K + 1) if dynamic is not None else (K + 1))
    return ((acc + xf) * scale).to(x.dtype)


def _conv_from_gguf(g: GGUFModel, name: str, device) -> torch.Tensor:
    """GGUF ``[C, K]`` oldest-tap-first -> ``[K, C]`` fp32 with lag 0 = current token."""
    return g.dequant(name, torch.float32, device).flip(-1).t().contiguous()


class MessageGate(nn.Module):
    """Cross-pass loop message gate: ``(1 - tanh(f)) * h + tanh(g) * m``."""

    def __init__(self, g: GGUFModel, prefix: str, eps: float, device="cuda"):
        super().__init__()
        self.eps = eps
        self.down_proj = QLinear(QWeight.load(g, f"{prefix}_down", device))
        self.register_buffer("forget_proj", g.dequant(f"{prefix}_forget", torch.float32, device), persistent=False)
        self.register_buffer("gain_proj", g.dequant(f"{prefix}_gain", torch.float32, device), persistent=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        hf, mf = h.float(), m.float()
        mix = torch.cat([unweighted_rms_norm(hf, self.eps), unweighted_rms_norm(mf, self.eps)], dim=-1)
        mix = self.down_proj(mix.to(dtype)).float()
        forget = torch.tanh(F.linear(mix, self.forget_proj))
        gain = torch.tanh(F.linear(mix, self.gain_proj))
        return (1.0 - forget) * hf + gain * mf


def _inkling2_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    table: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float,
    sliding_window: int | None = None,
    q_chunk: int = 512,
) -> torch.Tensor:
    """Exact differentiable Inkling 2 attention with relative bias, sink logit, causal mask, and optional SWA.

    ``q [B, T, H, D]``, ``k/v [B, T, KVH, D]``, ``rel [B, T, H, R]``, ``table [R, E]``, ``sinks [B, T, H]``.
    Chunks along the query dimension to bound ``[B, H, Q, T]`` memory while staying exact for autograd.
    """
    B, T, H, D = q.shape
    KVH = k.shape[2]
    extent = table.shape[1]
    group = H // KVH
    kf = k.float().repeat_interleave(group, dim=2) if group > 1 else k.float()  # [B, T, H, D]
    vf = v.float().repeat_interleave(group, dim=2) if group > 1 else v.float()  # [B, T, H, D]
    qf = q.float()
    relf = rel.float()
    tabf = table.float()
    sinkf = sinks.float()
    k_pos = torch.arange(T, device=q.device)

    outs = []
    for q0 in range(0, T, q_chunk):
        q1 = min(T, q0 + q_chunk)
        q_pos = torch.arange(q0, q1, device=q.device)
        # Key range needed for this query chunk: causal upper bound is q1, lower bound is max(0, q0 - window + 1)
        k_lo = max(0, q0 - sliding_window + 1) if sliding_window is not None else 0
        k_hi = q1
        k_slice = kf[:, k_lo:k_hi]  # [B, Klen, H, D]
        v_slice = vf[:, k_lo:k_hi]  # [B, Klen, H, D]
        kp = k_pos[k_lo:k_hi]

        # [B, H, Q, Klen]
        s = torch.einsum("bqhd,bkhd->bhqk", qf[:, q0:q1], k_slice) * sm_scale
        dist = q_pos[:, None] - kp[None, :]  # [Q, Klen]
        in_ext = (dist >= 0) & (dist < extent)
        if in_ext.any():
            prof = tabf[:, dist.clamp(0, extent - 1)]  # [R, Q, Klen]
            bias = torch.einsum("bqhr,rqk->bhqk", relf[:, q0:q1], prof)
            s = s + bias.masked_fill(~in_ext[None, None, :, :], 0.0)

        valid = dist >= 0
        if sliding_window is not None:
            valid = valid & (dist < sliding_window)
        s = s.masked_fill(~valid[None, None, :, :], float("-inf"))

        # Append per-token per-head sink logit (value = 0)
        sink_col = sinkf[:, q0:q1].transpose(1, 2).unsqueeze(-1)  # [B, H, Q, 1]
        probs = torch.softmax(torch.cat([s, sink_col], dim=-1), dim=-1)[..., :-1]  # [B, H, Q, Klen]
        o_blk = torch.einsum("bhqk,bkhd->bqhd", probs, v_slice)
        outs.append(o_blk)
    return torch.cat(outs, dim=1).to(q.dtype)


class Inkling2Attention(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c = c
        self.layer = layer
        self.is_sliding = c.layer_types[layer] == "sliding"
        self.num_heads = c.n_heads
        self.num_kv_heads = c.swa_n_kv_heads if self.is_sliding else c.n_kv_heads
        self.head_dim = c.head_dim
        self.sm_scale = self.head_dim ** -0.5

        self.q = LoRALinear(QWeight.load(g, p + "attn_q", device), rank)
        self.k = LoRALinear(QWeight.load(g, p + "attn_k", device), rank)
        self.v = LoRALinear(QWeight.load(g, p + "attn_v", device), rank)
        self.o = LoRALinear(QWeight.load(g, p + "attn_output", device), rank)
        self.rel = LoRALinear(QWeight.load(g, p + "attn_rel", device), rank)
        self.gate = LoRALinear(QWeight.load(g, p + "attn_gate", device), rank)
        self.sink = QLinear(QWeight.load(g, p + "attn_sink_proj", device))

        self.register_buffer("q_scale", g.dequant(p + "attn_q_clip", torch.float32, device).reshape(self.num_heads, self.head_dim), persistent=False)
        self.register_buffer("rel_scale", g.dequant(p + "attn_rel_clip", torch.float32, device).reshape(self.num_heads, c.d_rel), persistent=False)
        self.register_buffer("rel_table", g.dequant(p + "attn_rel_bias", torch.float32, device).t().contiguous(), persistent=False)
        self.register_buffer("k_conv", _conv_from_gguf(g, p + "attn_k_conv", device), persistent=False)
        self.register_buffer("v_conv", _conv_from_gguf(g, p + "attn_v_conv", device), persistent=False)
        if not self.is_sliding:
            self.k_conv_proj = QLinear(QWeight.load(g, p + "attn_k_conv_proj", device))
            self.v_conv_proj = QLinear(QWeight.load(g, p + "attn_v_conv_proj", device))
        else:
            self.k_conv_proj = self.v_conv_proj = None

    def forward(self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor) -> torch.Tensor:
        c = self.c
        B, T, _ = xq.shape
        H, KVH, D = self.num_heads, self.num_kv_heads, self.head_dim
        dt = xq.dtype

        q = l2_clip(self.q(xq).view(B, T, H, D).float(), c.qk_clip, self.q_scale).to(dt)
        rel = l2_clip(self.rel(xq).view(B, T, H, c.d_rel).float(), c.rel_clip, self.rel_scale).to(dt)
        if not self.is_sliding:
            tau = log_scale(T, c.log_n_floor, c.log_alpha, xq.device)
            q = (q.float() * tau).to(dt)
            rel = (rel.float() * tau).to(dt)

        k_raw = self.k(xk)
        v_raw = self.v(xv)
        k_dyn = None if self.is_sliding else self.k_conv_proj(xk).float().view(B, T, KVH, c.sconv_kernel)
        v_dyn = None if self.is_sliding else self.v_conv_proj(xv).float().view(B, T, KVH, c.sconv_kernel)
        k = short_conv_seq(k_raw, self.k_conv, dynamic=k_dyn, head_dim=D)
        v = short_conv_seq(v_raw, self.v_conv, dynamic=v_dyn, head_dim=D)
        k = l2_clip(k.view(B, T, KVH, D).float(), c.qk_clip).to(dt)
        v = unweighted_rms_norm(v.view(B, T, KVH, D), c.eps).to(dt)
        sinks = self.sink(xq)  # [B, T, H]

        o = _inkling2_sdpa(
            q, k, v, rel, self.rel_table, sinks, self.sm_scale,
            sliding_window=c.sliding_window if self.is_sliding else None,
        )
        g_out = torch.sigmoid(self.gate(xq).float())
        o = (o.reshape(B, T, H * D).float() * g_out).to(dt)
        return self.o(o)


class Inkling2Layer(nn.Module):
    """Single physical ``inkling2_loop`` decoder layer (may execute up to ``loop_count`` passes)."""

    def __init__(self, g: GGUFModel, layer: int, rank: int = 16, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c, self.layer, self.kind = c, layer, c.layer_types[layer]
        self.is_sliding = self.kind == "sliding"
        self.is_block_boundary = (layer % c.attn_res_block_size) == 0
        self.is_loop_layer = c.loop_start <= layer < c.loop_end

        if layer > 0:
            self.register_buffer("attention_query", g.dequant(p + "attn_res_query", torch.float32, device).view(-1, c.hidden), persistent=False)
        else:
            self.attention_query = None
        self.register_buffer("mlp_query", g.dequant(p + "ffn_res_query", torch.float32, device).view(1, c.hidden), persistent=False)

        if self.is_sliding:
            self.register_buffer("in_norm", g.dequant(p + "attn_norm", torch.float32, device).reshape(-1), persistent=False)
        else:
            self.register_buffer("q_norm", g.dequant(p + "attn_q_inp_norm", torch.float32, device).reshape(-1), persistent=False)
            self.register_buffer("k_norm", g.dequant(p + "attn_k_inp_norm", torch.float32, device).reshape(-1), persistent=False)
            self.register_buffer("v_norm", g.dequant(p + "attn_v_inp_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("post_norm", g.dequant(p + "ffn_norm", torch.float32, device).reshape(-1), persistent=False)

        self.register_buffer("attn_conv", _conv_from_gguf(g, p + "attn_post_conv", device), persistent=False)
        self.register_buffer("mlp_conv", _conv_from_gguf(g, p + "ffn_post_conv", device), persistent=False)

        self.mixer = Inkling2Attention(g, layer, rank, dtype, device=device)
        self.mlp = MoE(g, layer, rank, dtype, device=device)

        if self.is_loop_layer:
            self.q_message_gate = MessageGate(g, p + "loop_q_ctrl", c.eps, device=device)
            self.k_message_gate = MessageGate(g, p + "loop_k_ctrl", c.eps, device=device)
            self.v_message_gate = MessageGate(g, p + "loop_v_ctrl", c.eps, device=device)
            self.mlp_message_gate = MessageGate(g, p + "loop_ffn_ctrl", c.eps, device=device)
        else:
            self.q_message_gate = self.k_message_gate = self.v_message_gate = self.mlp_message_gate = None

    def _attn_inputs(self, h: torch.Tensor, blocks: list[torch.Tensor], messages: torch.Tensor | None):
        eps, dt = self.c.eps, h.dtype
        if self.attention_query is None:
            heads = [h.float()] * (1 if self.is_sliding else 3)
        else:
            mixed = depth_attention(blocks + [depth_normalized(h)], self.attention_query)  # [B, T, Q, H]
            heads = list(mixed.unbind(-2))
        if self.is_sliding:
            if messages is None:
                x = rms_norm(heads[0], self.in_norm, eps).to(dt)
                return x, x, x
            gates = (self.q_message_gate, self.k_message_gate, self.v_message_gate)
            return tuple(rms_norm(g(heads[0], messages[..., i, :], dt), self.in_norm, eps).to(dt) for i, g in enumerate(gates))
        if messages is not None:
            gates = (self.q_message_gate, self.k_message_gate, self.v_message_gate)
            heads = [g(x, messages[..., i, :], dt) for i, (g, x) in enumerate(zip(gates, heads))]
        norms = (self.q_norm, self.k_norm, self.v_norm)
        return tuple(rms_norm(x, w, eps).to(dt) for x, w in zip(heads, norms))

    def pre_moe(
        self,
        h: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Run attention + post-attn short conv + depth-attention MLP input prep.

        Returns ``(residual_f32 [B, T, H], mlp_in [B, T, H], next_blocks)``.
        """
        dt = h.dtype
        xq, xk, xv = self._attn_inputs(h, blocks, messages)
        a = self.mixer(xq, xk, xv)
        a = short_conv_seq(a, self.attn_conv)
        residual = a.float()
        if self.is_block_boundary:
            next_blocks = blocks + [depth_normalized(h)]
        else:
            next_blocks = blocks
            residual = h.float() + residual
        m = depth_attention(next_blocks + [depth_normalized(residual)], self.mlp_query)[..., 0, :]
        if messages is not None:
            m = self.mlp_message_gate(m, messages[..., 3, :], dt)
        mlp_in = rms_norm(m, self.post_norm, self.c.eps).to(dt)
        return residual, mlp_in, next_blocks

    def post_moe(self, residual: torch.Tensor, y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Apply post-MLP short conv and add to running block residual."""
        y = short_conv_seq(y, self.mlp_conv)
        return (residual + y.float()).to(dtype)

    def forward(
        self,
        h: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        dt = h.dtype
        residual, mlp_in, next_blocks = self.pre_moe(h, blocks, messages)
        B, T, H = mlp_in.shape
        y = self.mlp(mlp_in.reshape(-1, H)).view(B, T, H)
        out = self.post_moe(residual, y, dt)
        return out, next_blocks

    def lora_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
