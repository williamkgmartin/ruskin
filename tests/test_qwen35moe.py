"""Synthetic Qwen3.5-MoE (``qwen35moe``) parity & CPU-only release smoke tests for ruskin."""
from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFWriter, Keys
from gguf.quants import quantize

from ruskin.data import make_step, normalize_spans
from ruskin.doctor import run_doctor
from ruskin.export import export_gguf_lora, load_adapter_weights, save_adapter_weights
from ruskin.gguf_file import ARCH_ALIASES, GGUFModel
from ruskin.planner import HardwareProfile, auto_plan, estimate_run, inspect_gguf


def _make_synthetic_qwen35moe_gguf(path: Path, arch: str = "qwen35moe", seed: int = 123, n_layers: int = 2, E: int = 4,
                                   byte_tokens: bool = False) -> Path:
    """Create a tiny valid ``qwen35moe`` GGUF (2 layers: 1 linear GDN + 1 full attn, 4 experts top-2).
    ``byte_tokens``: with a working tokenizer (one token per byte), so that ``ruskin train`` runs on it."""
    rng = np.random.default_rng(seed)
    H = 64
    n_heads = 2
    n_kv_heads = 2
    head_dim = 32
    rope_dim = 16
    n_k_heads = 2
    n_v_heads = 2
    k_hd = 32
    v_hd = 32
    conv_k = 4
    top_k = 2
    I = 32
    S = 32
    V = 258 if byte_tokens else 64

    w = GGUFWriter(str(path), arch)
    w.add_uint32(f"{arch}.block_count", n_layers)
    w.add_uint32(f"{arch}.embedding_length", H)
    w.add_uint32(f"{arch}.attention.head_count", n_heads)
    w.add_uint32(f"{arch}.attention.head_count_kv", n_kv_heads)
    w.add_uint32(f"{arch}.attention.key_length", head_dim)
    w.add_uint32(f"{arch}.rope.dimension_count", rope_dim)
    w.add_float32(f"{arch}.rope.freq_base", 10000.0)
    w.add_uint32(f"{arch}.ssm.conv_kernel", conv_k)
    w.add_uint32(f"{arch}.ssm.state_size", k_hd)
    w.add_uint32(f"{arch}.ssm.group_count", n_k_heads)
    w.add_uint32(f"{arch}.ssm.time_step_rank", n_v_heads)
    w.add_uint32(f"{arch}.ssm.inner_size", n_v_heads * v_hd)
    w.add_uint32(f"{arch}.full_attention_interval", 2)
    w.add_uint32(f"{arch}.expert_count", E)
    w.add_uint32(f"{arch}.expert_used_count", top_k)
    w.add_uint32(f"{arch}.expert_feed_forward_length", I)
    w.add_uint32(f"{arch}.expert_shared_feed_forward_length", S)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string(Keys.Tokenizer.MODEL, "gpt2")
    if byte_tokens:
        # GPT-2's printable stand-ins for the 256 bytes, then one merge and the end token
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
        rest = [b for b in range(256) if b not in keep]
        w.add_token_list([chr(b) for b in keep] + [chr(256 + i) for i in range(len(rest))] + ["ab", "<end>"])
        w.add_token_types([1] * 257 + [3])
        w.add_token_merges(["a b"])
        w.add_eos_token_id(257)
    else:
        w.add_token_list([f"t{i}" for i in range(V)])

    def _f32(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    def _q8(*shape):
        return quantize(_f32(*shape), GGMLQuantizationType.Q8_0)

    w.add_tensor("token_embd.weight", _q8(V, H), raw_dtype=GGMLQuantizationType.Q8_0)
    w.add_tensor("output.weight", _q8(V, H), raw_dtype=GGMLQuantizationType.Q8_0)
    w.add_tensor("output_norm.weight", np.ones((H,), dtype=np.float32))

    qkv_dim = n_k_heads * k_hd * 2 + n_v_heads * v_hd
    v_dim = n_v_heads * v_hd

    for l in range(n_layers):
        w.add_tensor(f"blk.{l}.attn_norm.weight", np.ones((H,), dtype=np.float32))
        w.add_tensor(f"blk.{l}.post_attention_norm.weight", np.ones((H,), dtype=np.float32))
        if (l + 1) % 2 != 0:
            # Linear GDN layer
            w.add_tensor(f"blk.{l}.attn_qkv.weight", _q8(qkv_dim, H), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.attn_gate.weight", _q8(v_dim, H), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.ssm_out.weight", _q8(H, v_dim), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.ssm_conv1d.weight", _f32(qkv_dim, conv_k))
            w.add_tensor(f"blk.{l}.ssm_alpha.weight", _f32(n_v_heads, H))
            w.add_tensor(f"blk.{l}.ssm_beta.weight", _f32(n_v_heads, H))
            w.add_tensor(f"blk.{l}.ssm_dt.bias", np.zeros((n_v_heads,), dtype=np.float32))
            w.add_tensor(f"blk.{l}.ssm_a", -np.ones((n_v_heads,), dtype=np.float32))
            w.add_tensor(f"blk.{l}.ssm_norm.weight", np.ones((v_hd,), dtype=np.float32))
        else:
            # Full attention layer
            w.add_tensor(f"blk.{l}.attn_q.weight", _q8(2 * n_heads * head_dim, H), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.attn_k.weight", _q8(n_kv_heads * head_dim, H), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.attn_v.weight", _q8(n_kv_heads * head_dim, H), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.attn_output.weight", _q8(H, n_heads * head_dim), raw_dtype=GGMLQuantizationType.Q8_0)
            w.add_tensor(f"blk.{l}.attn_q_norm.weight", np.ones((head_dim,), dtype=np.float32))
            w.add_tensor(f"blk.{l}.attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32))

        # MoE + shared expert
        w.add_tensor(f"blk.{l}.ffn_gate_inp.weight", _f32(E, H))
        w.add_tensor(f"blk.{l}.ffn_gate_exps.weight", _q8(E, I, H), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_up_exps.weight", _q8(E, I, H), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_down_exps.weight", _q8(E, H, I), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_gate_shexp.weight", _q8(S, H), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_up_shexp.weight", _q8(S, H), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_down_shexp.weight", _q8(H, S), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_gate_inp_shexp.weight", _f32(1, H))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_qwen35moe_gguf_parse_plan_and_export_cpu(tmp_path: Path):
    """CPU-only smoke test for qwen35moe parsing, planning, safetensors save/load, and GGUF LoRA export."""
    gguf_path = _make_synthetic_qwen35moe_gguf(tmp_path / "qwen35_tiny.gguf")
    g = GGUFModel(str(gguf_path))
    assert g.config.arch == "qwen35moe"
    assert g.config.n_layers == 2
    assert g.config.layer_types == ("linear", "full")
    assert (g.config.n_experts, g.config.top_k, g.config.expert_dim) == (4, 2, 32)

    fp = inspect_gguf(g)
    hw_ampere = HardwareProfile("NVIDIA RTX A6000", 48.0, 46.0, 64.0, 56.0, 8, 6, False, 150.0, 768.0, 24.0, 3.5)
    plan = auto_plan(fp, hw_ampere, preset="standard")
    assert plan.act_quant != "fp8"  # Ampere sm_86 must never auto-select fp8
    est_s, est_disk = estimate_run(fp, plan, total_steps=10, tokens_per_step=4096)
    assert est_s > 0 and est_disk >= 0

    # Save adapter as safetensors and export to GGUF LoRA (dense + sparse)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "args.json").write_text(json.dumps({"model": str(gguf_path), "alpha": 16.0, "rank": 4}))
    sd = {
        "layers.0.mixer.qkv.A": torch.randn(4, 64),
        "layers.0.mixer.qkv.B": torch.randn(192, 4),
        "layers.1.mixer.q.A": torch.randn(4, 64),
        "layers.1.mixer.q.B": torch.randn(128, 4),
        "layers.0.mlp.expert_lora.A_gu": torch.randn(2, 4, 64),
        "layers.0.mlp.expert_lora.B_gu": torch.randn(2, 64, 4),
        "layers.0.mlp.expert_lora.A_d": torch.randn(2, 4, 32),
        "layers.0.mlp.expert_lora.B_d": torch.randn(2, 64, 4),
    }
    (run_dir / "expert_lora.json").write_text(json.dumps({"rule": "top", "rank": 4, "layers": {"0": {"experts": [0, 2]}}}))
    save_adapter_weights(sd, run_dir / "adapter.safetensors")
    reloaded = load_adapter_weights(run_dir)
    assert set(reloaded) == set(sd)

    dense_out = export_gguf_lora(run_dir, sparse_experts=False)
    sparse_out = export_gguf_lora(run_dir, sparse_experts=True)
    assert dense_out.exists() and sparse_out.exists()
    r_sparse = gguf.GGUFReader(str(sparse_out))
    assert any(t.name.endswith(".lora_map") for t in r_sparse.tensors)


def test_missing_split_gguf_shard_raises(tmp_path: Path):
    shard1 = tmp_path / "model-00001-of-00002.gguf"
    shard1.write_bytes(b"GGUF")
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002.gguf"):
        GGUFModel(str(shard1))


def test_arch_aliases_include_qwen4():
    assert ARCH_ALIASES["qwen4"] == "qwen4exp"
    assert ARCH_ALIASES["qwen4moe"] == "qwen4exp"


def test_multiturn_spans_and_doctor_cpu():
    ids = list(range(20))
    spans = [(4, 8), (12, 20)]
    assert normalize_spans(ids, spans) == [(4, 8), (12, 20)]
    micros = make_step([(ids, spans)], tokens_per_micro=64, pad_id=0)
    w = micros[0].weights[0]
    assert (w[4:8] > 0).all() and (w[12:20] > 0).all()
    assert (w[:4] == 0).all() and (w[8:12] == 0).all()
    assert abs(w.sum().item() - 1.0) < 1e-5

    report = run_doctor()
    assert "Ruskin Doctor Report" in report
    assert "O_DIRECT" in report


@pytest.mark.gpu
def test_qwen35moe_forward_backward_smoke_gpu(tmp_path: Path):
    """GPU smoke test: full layer-major forward + backward step on synthetic qwen35moe."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from ruskin.arch.model import Model, layer_major_step, lm_loss
    from ruskin.runtime.streaming import StreamingExperts

    gguf_path = _make_synthetic_qwen35moe_gguf(tmp_path / "qwen35_gpu.gguf")
    g = GGUFModel(str(gguf_path))
    model = Model(g, [0, 1], rank=4, dtype=torch.bfloat16)
    se = StreamingExperts(g, [0, 1], n_slots=8)
    model.set_experts(se)
    try:
        ids = torch.randint(0, 64, (2, 16), dtype=torch.long)
        w = torch.zeros(2, 16)
        w[:, 8:] = 1.0 / 16.0
        loss = layer_major_step(
            model, [ids], lambda m, h, rows=None: lm_loss(model, h, ids, w),
            provider=se, batched_ffn=True, pad_id=0, lengths=[torch.tensor([16, 16])],
        )
        assert torch.isfinite(loss)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.lora_parameters())
    finally:
        se.close()
        model.close()


def test_doctor_cuda_mismatch_hint_cpu(monkeypatch):
    from ruskin import doctor

    monkeypatch.setattr(doctor, "_nvidia_smi_info", lambda: ("566.26", "12.7", "NVIDIA GeForce RTX 4060 Laptop GPU"))
    monkeypatch.setattr(doctor.torch.version, "cuda", "13.2", raising=False)
    hint = doctor._cuda_mismatch_hint()
    assert "566.26" in hint and "cu126" in hint

    # Matching major/minor should not emit a mismatch hint
    monkeypatch.setattr(doctor.torch.version, "cuda", "12.6", raising=False)
    assert doctor._cuda_mismatch_hint() == ""
