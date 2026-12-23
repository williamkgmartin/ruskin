"""Make Ruskin's forward reproduce llama.cpp's CPU precision choices, so a per-layer comparison isolates logic.

Each patch emulates one documented llama.cpp/ggml behaviour (llama.cpp b13552):

1. Activation quantization before quantized matmuls (ggml-cpu ``type_traits_cpu[...].vec_dot_type``):
   Q8_0 weights -> activations as q8_0 (32-value blocks, fp16 scale, ``quantize_row_q8_0_ref``);
   K-quants and IQ* weights -> q8_K (256-value blocks, scale from the signed max, ``quantize_row_q8_K_ref``);
   BF16 weights -> bf16 activations; F16/F32 weights -> none.
2. Flash attention casts F32 K/V to F16 (``llm_graph_context::build_attn_mha``, ``ggml_cast(k, GGML_TYPE_F16)``).
3. Full IEEE fp32 on the GPU (TF32 off), so Ruskin's own rounding stays at fp32 level. Triton reads
   ``TRITON_F32_DEFAULT=ieee`` from the environment; the caller must set it before Triton compiles anything.

Patches are process-global and never undone: import this only in a dedicated subprocess.
"""
from __future__ import annotations

import torch
import torch.nn.functional as TF

import ruskin.arch.layers as RL
import ruskin.arch.qwen4 as Q4

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

Q8_0, BF16 = 8, 30
KQUANT_LIKE = {10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}  # Q2_K..Q6_K, IQ*: vec_dot_type q8_K


def q8_0(x: torch.Tensor) -> torch.Tensor:
    sh, b = x.shape, x.float().reshape(-1, 32)
    d = b.abs().amax(-1, keepdim=True) / 127.0
    q = torch.round(b * torch.where(d > 0, 1.0 / d, torch.zeros_like(d)))
    return (q * d.half().float()).reshape(sh).to(x.dtype)


def q8_K(x: torch.Tensor) -> torch.Tensor:
    sh, b = x.shape, x.float().reshape(-1, 256)
    mx = b.gather(-1, b.abs().argmax(-1, keepdim=True))
    iscale = torch.where(mx == 0, torch.zeros_like(mx), -127.0 / mx)
    q = torch.clamp(torch.round(iscale * b), max=127)
    d = torch.where(mx == 0, torch.zeros_like(mx), 1.0 / iscale)
    return (q * d).reshape(sh).to(x.dtype)


def activation(x: torch.Tensor, qtype: int) -> torch.Tensor:
    if qtype == Q8_0:
        return q8_0(x)
    if qtype in KQUANT_LIKE:
        return q8_K(x)
    if qtype == BF16:
        return x.to(torch.bfloat16).to(x.dtype)
    return x


CALLS: dict[int, int] = {}  # QLinear calls per weight qtype, so the caller can check the patch was exercised
_GDN_BA: set[int] = set()   # ids of GatedDeltaNet beta/alpha buffers (Q8_0 in the GGUF, applied with F.linear)


def _patch() -> None:
    orig = RL._QLinearFn.forward

    def qlinear_forward(ctx, x, qw):
        CALLS[qw.qtype] = CALLS.get(qw.qtype, 0) + 1
        return orig(ctx, activation(x, qw.qtype), qw)

    RL._QLinearFn.forward = staticmethod(qlinear_forward)

    bypass = Q4._QLinearBypassFn.forward  # the hyper-connection's down + inject projection: (x, x @ W.t())

    def qlinear_bypass_forward(ctx, x, qw):
        CALLS[qw.qtype] = CALLS.get(qw.qtype, 0) + 1
        return x, bypass(ctx, activation(x, qw.qtype), qw)[1]

    Q4._QLinearBypassFn.forward = staticmethod(qlinear_bypass_forward)

    class _F:
        def __getattr__(self, k):
            return getattr(TF, k)

        @staticmethod
        def linear(x, w, b=None):
            return TF.linear(q8_0(x) if id(w) in _GDN_BA else x, w, b)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, *a, **kw):
            return TF.scaled_dot_product_attention(q, k.half().to(k.dtype), v.half().to(v.dtype), *a, **kw)

    RL.F = Q4.F = _F()

    # routed experts: the loop path, with gate/up (IQ4_XS) and down (Q4_K) inputs as q8_K
    def experts_loop_forward(ctx, x, w, idx, A_gu, B_gu, A_d, B_d, layer, provider, c, skip=False, lora=None,
                             scales=None):
        N, H = x.shape
        k = idx.shape[1]
        ctx.save_for_backward(x, w, idx)
        order, segs = RL._group(idx, c.n_experts)
        xs = q8_K(x)[order // k]
        gu = x.new_empty(xs.shape[0], 2 * c.expert_dim)
        RL._per_expert(provider, layer, segs, x.dtype, "gu",
                       lambda e, W, s, n: torch.mm(xs[s:s + n], W.t(), out=gu[s:s + n]), None)
        h = q8_K(RL._act_fwd(gu, c))
        out = x.new_empty(xs.shape[0], H)
        RL._per_expert(provider, layer, segs, x.dtype, "d",
                       lambda e, W, s, n: torch.mm(h[s:s + n], W.t(), out=out[s:s + n]), None)
        out *= w.reshape(-1)[order, None]
        y = torch.empty_like(out)
        y[order] = out
        return y.view(N, k, H).sum(1)

    RL.ExpertsFnLoop.forward = staticmethod(experts_loop_forward)
    RL.EXPERTS_MODE = "loop"


def install(model) -> None:
    """Apply every patch; call after the model is built (registers its GDN beta/alpha buffers)."""
    _patch()
    for m in model.modules():
        for n in ("w_ba", "w_beta", "w_alpha"):
            t = getattr(m, n, None)
            if isinstance(t, torch.Tensor):
                _GDN_BA.add(id(t))
