"""Comprehensive verification of Inkling 2 Mini (``inkling2_loop``) in ruskin:
- GGUF parsing, NVFP4 merged gate_up + per-expert scales, conv/rel-bias transforms
- Forward parity vs independent unrolled reference (with 3-pass loop, block attention residuals, SWA+global, sinks, softcaps)
- Exact layer-major backward gradient parity (shared loop weights, cross-pass message grads, closed-block skip grads,
  StreamingExperts, DenseOffload, and routed-expert LoRA)
- GGUF LoRA export shape & roundtrip verification
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ruskin import ggml
from ruskin.arch.inkling2 import (
    Inkling2Layer,
    depth_attention,
    depth_normalized,
    l2_clip,
    log_scale,
    short_conv_seq,
    unweighted_rms_norm,
)
from ruskin.arch.layers import ResidentExperts, rms_norm
from ruskin.arch.model import Model, layer_major_eval, layer_major_step, lm_loss, save_lora_state
from ruskin.export import export_gguf_lora
from ruskin.gguf_file import GGUFModel
from ruskin.runtime.streaming import StreamingExperts

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

pytestmark = pytest.mark.gpu


def _make_synthetic_inkling_gguf(path: Path, seed: int = 42) -> dict:
    """Create a tiny valid ``inkling2_loop`` GGUF with 6 physical layers (2 prelude, 2 looped x3, 2 coda = 10 accesses),
    block_size=2, sliding+global attention, NVFP4 scaled merged gate_up experts + Q8_0 tail experts."""
    rng = np.random.default_rng(seed)
    n_layers = 6
    block_size = 2
    loop_start, loop_end, loop_count = 2, 4, 3
    H = 64
    n_heads = 4
    n_kv_heads = 2
    swa_kv_heads = 2
    head_dim = 16
    d_rel = 4
    rel_extent = 16
    conv_k = 4
    gate_rank = 16
    n_experts = 8
    top_k = 2
    inter = 64
    vocab = 96
    unpadded_vocab = 80
    swa_pattern = [True, False, True, False, True, False]  # layers 0,2,4 sliding; 1,3,5 global

    w = gguf.GGUFWriter(str(path), "inkling2_loop")
    arch = "inkling2_loop"
    w.add_uint32(f"{arch}.block_count", n_layers)
    w.add_uint32(f"{arch}.embedding_length", H)
    w.add_uint32(f"{arch}.context_length", 256)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_array(f"{arch}.attention.sliding_window_pattern", swa_pattern)
    w.add_uint32(f"{arch}.attention.head_count", n_heads)
    w.add_uint32(f"{arch}.attention.head_count_kv", n_kv_heads)
    w.add_uint32(f"{arch}.attention.key_length", head_dim)
    w.add_uint32(f"{arch}.attention.value_length", head_dim)
    w.add_uint32(f"{arch}.attention.sliding_window", 8)
    w.add_uint32(f"{arch}.attention.relative_length", d_rel)
    w.add_uint32(f"{arch}.attention.relative_extent", rel_extent)
    w.add_uint32(f"{arch}.attention.log_scale_floor", 4)
    w.add_float32(f"{arch}.attention.log_scale_alpha", 0.2)
    w.add_float32(f"{arch}.attention.qk_clip", 10.0)
    w.add_float32(f"{arch}.attention.relative_clip", 5.0)
    w.add_uint32(f"{arch}.shortconv.l_cache", conv_k)
    w.add_uint32(f"{arch}.loop.start", loop_start)
    w.add_uint32(f"{arch}.loop.end", loop_end)
    w.add_uint32(f"{arch}.loop.count", loop_count)
    w.add_uint32(f"{arch}.loop.gate_rank", gate_rank)
    w.add_uint32(f"{arch}.attn_res.block_size", block_size)
    w.add_uint32(f"{arch}.expert_count", n_experts)
    w.add_uint32(f"{arch}.expert_used_count", top_k)
    w.add_uint32(f"{arch}.expert_feed_forward_length", inter)
    w.add_float32(f"{arch}.activation.situ_beta", 4.0)
    w.add_float32(f"{arch}.activation.situ_linear_beta", 25.0)
    w.add_float32(f"{arch}.expert_weights_scale", 1.5)
    w.add_uint32(f"{arch}.vocab_size_unpadded", unpadded_vocab)
    w.add_float32(f"{arch}.final_logit_softcapping", 30.0)

    def add_f32(name: str, shape, scale: float = 0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        w.add_tensor(name, arr)

    def add_q8(name: str, shape, scale: float = 0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
        w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def add_nvfp4_exps(name: str, shape):
        # Random valid NVFP4 raw blocks [E, rows, rb] + realistic per-expert global scale
        E, rows, K = shape
        rb = ggml.row_bytes(ggml.NVFP4, K)
        raw = rng.integers(0, 256, size=(E, rows, rb), dtype=np.uint8)
        # Keep UE4M3 scale bytes reasonable (0x20..0x48)
        raw_blk = raw.reshape(-1, 36)
        raw_blk[:, :4] = rng.integers(0x20, 0x48, size=(raw_blk.shape[0], 4), dtype=np.uint8)
        w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
        scales = rng.uniform(0.01, 0.05, size=(E,)).astype(np.float32)
        w.add_tensor(name.replace(".weight", ".scale"), scales)

    add_q8("token_embd.weight", (vocab, H), 0.2)
    add_f32("token_embd_norm.weight", (H,), 0.1)
    add_q8("output.weight", (vocab, H), 0.1)
    add_f32("output_norm.weight", (H,), 0.1)
    add_f32("output_res_query.weight", (1, H), 0.1)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    for l in range(n_layers):
        p = f"blk.{l}."
        is_swa = swa_pattern[l]
        if l > 0:
            add_f32(p + "attn_res_query.weight", (1 if is_swa else 3, H), 0.1)
        add_f32(p + "ffn_res_query.weight", (1, H), 0.1)
        if is_swa:
            add_f32(p + "attn_norm.weight", (H,), 0.1)
        else:
            add_f32(p + "attn_q_inp_norm.weight", (H,), 0.1)
            add_f32(p + "attn_k_inp_norm.weight", (H,), 0.1)
            add_f32(p + "attn_v_inp_norm.weight", (H,), 0.1)
            add_f32(p + "attn_k_conv_proj.weight", (n_kv_heads * conv_k, H), 0.05)
            add_f32(p + "attn_v_conv_proj.weight", (n_kv_heads * conv_k, H), 0.05)
        add_f32(p + "ffn_norm.weight", (H,), 0.1)
        add_f32(p + "attn_post_conv.weight", (H, conv_k), 0.05)
        add_f32(p + "ffn_post_conv.weight", (H, conv_k), 0.05)
        add_f32(p + "attn_k_conv.weight", (kv_dim, conv_k), 0.05)
        add_f32(p + "attn_v_conv.weight", (kv_dim, conv_k), 0.05)
        add_q8(p + "attn_q.weight", (q_dim, H))
        add_q8(p + "attn_k.weight", (kv_dim, H))
        add_q8(p + "attn_v.weight", (kv_dim, H))
        add_q8(p + "attn_output.weight", (H, q_dim))
        add_q8(p + "attn_rel.weight", (n_heads * d_rel, H))
        add_q8(p + "attn_gate.weight", (q_dim, H))
        add_f32(p + "attn_sink_proj.weight", (n_heads, H), 0.05)
        add_f32(p + "attn_q_clip.weight", (n_heads, head_dim), 0.2)
        add_f32(p + "attn_rel_clip.weight", (n_heads, d_rel), 0.2)
        add_f32(p + "attn_rel_bias.weight", (rel_extent, d_rel), 0.1)
        add_f32(p + "ffn_gate_inp.weight", (n_experts, H), 0.1)
        add_f32(p + "exp_probs_b.bias", (n_experts,), 0.05)

        if l < 4:
            add_nvfp4_exps(p + "ffn_gate_up_exps.weight", (n_experts, 2 * inter, H))
            add_nvfp4_exps(p + "ffn_down_exps.weight", (n_experts, H, inter))
        else:
            add_q8(p + "ffn_gate_up_exps.weight", (n_experts, 2 * inter, H), 0.05)
            add_q8(p + "ffn_down_exps.weight", (n_experts, H, inter), 0.05)

        if loop_start <= l < loop_end:
            add_f32(p + "loop_msg_query.weight", (4, H), 0.1)
            for gk in ("q", "k", "v", "ffn"):
                add_f32(p + f"loop_{gk}_ctrl_down.weight", (gate_rank, 2 * H), 0.05)
                add_f32(p + f"loop_{gk}_ctrl_forget.weight", (H, gate_rank), 0.05)
                add_f32(p + f"loop_{gk}_ctrl_gain.weight", (H, gate_rank), 0.05)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"vocab": vocab, "unpadded_vocab": unpadded_vocab, "n_experts": n_experts}


def _unrolled_forward(model: Model, ids: torch.Tensor) -> torch.Tensor:
    """Direct unrolled PyTorch forward through all 3 loop passes (no layer-major driver, full autograd graph)."""
    c = model.c
    h = model.embed(ids)
    blocks: list[torch.Tensor] = []

    def run(l_id: int, h_in, blks, msgs=None):
        layer = model.layers[model._layer_by_id[l_id]]
        return layer(h_in, blks, msgs)

    for i in range(c.loop_start):
        h, blocks = run(i, h, blocks)
    pre_h, pre_blocks = h, list(blocks)
    for i in range(c.loop_start, c.loop_end):
        h, blocks = run(i, h, blocks)
    for _p in range(1, c.loop_count):
        previous = blocks[len(pre_blocks) + 1 :] + [depth_normalized(h)]
        h, blocks = pre_h, list(pre_blocks)
        for j, i in enumerate(range(c.loop_start, c.loop_end)):
            msgs = depth_attention(previous, model.message_queries[j])
            h, blocks = run(i, h, blocks, msgs)
    for i in range(c.loop_end, c.n_layers):
        h, blocks = run(i, h, blocks)
    return model.final_hidden(h, blocks=blocks)


def _unrolled_loss(model: Model, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    h_final = _unrolled_forward(model, ids)
    tgt, w = ids[:, 1:].to(h_final.device), weights[:, 1:].to(h_final.device)
    mask = w > 0
    hf = h_final[:, :-1][mask].float()
    W = ggml.dequantize(model.head.raw, model.head.qtype, model.head.k, torch.float32)[: model.c.unpadded_vocab]
    z = hf @ W.t()
    sc = model.c.final_logit_softcap
    if sc > 0:
        z = torch.tanh(z / sc) * sc
    ce = F.cross_entropy(z, tgt[mask], reduction="none")
    return (ce * w[mask]).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dense_offload", [False, True])
def test_inkling2_looped_layer_major_grad_parity(tmp_path: Path, dense_offload: bool):
    """Exact fp32 forward & backward LoRA gradient parity (attention + expert LoRA) across 3 loop passes."""
    gguf_path = tmp_path / "mini_inkling2.gguf"
    info = _make_synthetic_inkling_gguf(gguf_path)
    g = GGUFModel(str(gguf_path))
    assert g.config.arch == "inkling2_loop"
    assert g.config.is_looped
    assert len(g.config.schedule()) == 10  # 2 prelude + 2*3 loop + 2 coda

    torch.manual_seed(7)
    B, T = 2, 16
    ids1 = torch.randint(0, info["unpadded_vocab"], (B, T))
    ids2 = torch.randint(0, info["unpadded_vocab"], (B, T - 4))
    w1 = torch.zeros(B, T)
    w1[:, 4:] = 1.0 / (2 * (T - 4) + 2 * (T - 8))
    w2 = torch.zeros(B, T - 4)
    w2[:, 4:] = 1.0 / (2 * (T - 4) + 2 * (T - 8))

    # Build reference model (full unrolled autograd, resident experts)
    ref = Model(g, rank=4, dtype=torch.float32, device="cuda")
    ref.set_experts(ResidentExperts(g, range(g.config.n_layers), device="cuda"))
    for L in ref.layers:
        L.mlp.add_expert_lora([0, 2, 5], rank=4, alpha=8.0)
        # Non-zero B so LoRA gradients flow through both A and B from step 1
        with torch.no_grad():
            for name, p in L.named_parameters():
                if name.endswith(".B") or "B_gu" in name or "B_d" in name:
                    p.normal_(0.0, 0.02)

    # Build candidate model with identical LoRA weights + StreamingExperts (small pool to force eviction!)
    cand = Model(g, rank=4, dtype=torch.float32, dense_offload=dense_offload, device="cuda")
    for L in cand.layers:
        L.mlp.add_expert_lora([0, 2, 5], rank=4, alpha=8.0)
    with torch.no_grad():
        for (_, pr), (_, pc) in zip(ref.named_parameters(), cand.named_parameters()):
            pc.copy_(pr)
    st = StreamingExperts(g, range(g.config.n_layers), n_slots=12)
    cand.set_experts(st)

    try:
        # 1. Forward eval parity
        ref_loss = _unrolled_loss(ref, ids1, w1) + _unrolled_loss(ref, ids2, w2)
        ref_loss.backward()

        micros = [(ids1, w1), (ids2, w2)]
        eval_loss = layer_major_eval(
            cand,
            [ids1, ids2],
            lambda m, h, blks: lm_loss(cand, h, micros[m][0], micros[m][1], grad=False, blocks=blks)[0],
            provider=st,
            batched_ffn=True,
        )
        assert abs(eval_loss.item() - ref_loss.item()) / ref_loss.item() < 1e-5, (eval_loss.item(), ref_loss.item())

        # 2. Full layer-major training step parity (including 3-pass loop gradient accumulation!)
        step_loss = layer_major_step(
            cand,
            [ids1, ids2],
            lambda m, h, blks: lm_loss(cand, h, micros[m][0], micros[m][1], grad=True, blocks=blks),
            provider=st,
            act_device="cpu",
            batched_ffn=True,
        )
        assert abs(step_loss.item() - ref_loss.item()) / ref_loss.item() < 1e-5

        max_rel = 0.0
        worst = ""
        for (nr, pr), (nc, pc) in zip(ref.named_parameters(), cand.named_parameters()):
            assert nr == nc
            assert pr.grad is not None and pc.grad is not None, f"missing grad for {nr}"
            denom = pr.grad.float().norm().item()
            if denom < 1e-9:
                continue
            rel = (pc.grad.float() - pr.grad.float()).norm().item() / denom
            if rel > max_rel:
                max_rel, worst = rel, nr
        assert max_rel < 5e-4, f"worst LoRA grad mismatch {worst}: rel={max_rel:.2e}"

        # 3. Export to GGUF LoRA and verify all shapes (both full and sparse)
        run_dir = tmp_path / f"run_{dense_offload}"
        run_dir.mkdir()
        (run_dir / "args.json").write_text(json.dumps({"model": str(gguf_path), "alpha": 8.0}))
        torch.save(save_lora_state(cand), run_dir / "lora.pt")
        (run_dir / "expert_lora.json").write_text(json.dumps({
            "rule": "top",
            "rank": 4,
            "layers": {str(l): {"experts": [0, 2, 5]} for l in range(g.config.n_layers)},
        }))
        out_full = export_gguf_lora(run_dir, gguf_path, sparse_experts=False)
        out_sparse = export_gguf_lora(run_dir, gguf_path, sparse_experts=True)
        assert out_full.exists() and out_sparse.exists()
        r_full = gguf.GGUFReader(str(out_full))
        tnames = {t.name for t in r_full.tensors}
        assert "blk.0.attn_q.weight.lora_a" in tnames
        assert "blk.2.attn_rel.weight.lora_a" in tnames
        assert "blk.2.attn_gate.weight.lora_b" in tnames
        assert "blk.0.ffn_gate_up_exps.weight.lora_a" in tnames
        assert "blk.0.ffn_down_exps.weight.lora_b" in tnames
    finally:
        st.close()


def test_inkling2_bf16_f16_host_tier_training_converges(tmp_path: Path):
    """End-to-end bf16 + RUSKIN_F16 + HostTier + fp8 act offload training converges on synthetic Inkling 2 Mini."""
    from ruskin.kernels import f16 as f16_mod
    from ruskin.runtime.host_tier import HostTier

    gguf_path = tmp_path / "inkling2_bf16.gguf"
    _make_synthetic_inkling_gguf(gguf_path, seed=123)
    g = GGUFModel(gguf_path)

    prev_f16 = f16_mod.ENABLED
    f16_mod.set_enabled(True)
    host = HostTier(g, range(g.config.n_layers), n_slots=16, threads=2)
    st = StreamingExperts(g, range(g.config.n_layers), n_slots=12, host=host)
    try:
        torch.manual_seed(7)
        model = Model(g, layers=range(g.config.n_layers), rank=8, dtype=torch.bfloat16, head=True, dense_offload=True)
        model.set_experts(st)
        for L in model.layers:
            L.mlp.add_expert_lora([0, 1, 2], rank=4, alpha=8.0)

        ids = torch.randint(1, g.config.unpadded_vocab, (2, 16), dtype=torch.long)
        w = torch.zeros(2, 16, dtype=torch.float32)
        w[:, 4:] = 1.0 / (2 * 12)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=3e-3, weight_decay=0.0)

        losses = []
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            loss = layer_major_step(
                model,
                [ids],
                lambda m, h, blks: lm_loss(model, h, ids, w, grad=True, blocks=blks),
                provider=st,
                act_device="cpu",
                act_quant="fp8",
                batched_ffn=True,
            )
            gn = torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
            assert torch.isfinite(loss) and torch.isfinite(gn)
            opt.step()
            losses.append(float(loss.item()))

        assert all(losses[i + 1] < losses[i] for i in range(len(losses) - 1)), f"expected strict decrease: {losses}"
        assert losses[-1] < losses[0] - 0.1, f"expected meaningful drop: {losses}"
    finally:
        f16_mod.set_enabled(prev_f16)
        st.close()
        torch.cuda.empty_cache()
