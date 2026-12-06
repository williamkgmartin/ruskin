"""Tests for hardware auto-planner scaling across 8 GB -> 80 GB GPUs and 16 GB -> 256 GB RAM."""
from __future__ import annotations

import pytest

from ruskin.planner import HardwareProfile, ModelFootprint, auto_plan, format_plan

GiB = 1 << 30


def _qwen4_35b_fp() -> ModelFootprint:
    # Qwen4-35B-A3B-UD-IQ4_XS (40 layers, 256 experts top-8, hidden=2048, hc=4 -> stream=8192, 11.5 GiB PLE shard)
    return ModelFootprint(
        arch="qwen4exp",
        n_layers=40,
        n_accesses=40,
        hidden=2048,
        stream_dim=8192,
        n_experts=256,
        top_k=8,
        expert_dim=512,
        total_bytes=int(26.5 * GiB),
        expert_bytes=int(13.2 * GiB),
        expert_shard_bytes=int(15.0 * GiB),
        dense_bytes=int(1.2 * GiB),
        head_bytes=int(0.6 * GiB),
        ple_bytes=int(11.5 * GiB),
        slot_bytes=int(13.2 * GiB) // (40 * 256),
        n_shards=2,
    )


def _inkling2_mini_fp() -> ModelFootprint:
    # Inkling 2 Mini (24 physical layers, 40 accesses via 10-layer x3 loop, 128 experts top-8, ~17.6 GiB Q4_K_XL)
    return ModelFootprint(
        arch="inkling2_loop",
        n_layers=24,
        n_accesses=40,
        hidden=2560,
        stream_dim=2560,
        n_experts=128,
        top_k=8,
        expert_dim=1024,
        total_bytes=int(17.6 * GiB),
        expert_bytes=int(14.5 * GiB),
        expert_shard_bytes=int(17.6 * GiB),
        dense_bytes=int(1.8 * GiB),
        head_bytes=int(0.5 * GiB),
        ple_bytes=0,
        slot_bytes=int(14.5 * GiB) // (24 * 128),
        n_shards=1,
    )


def _qwen35_397b_fp() -> ModelFootprint:
    # Qwen3.5-397B-A17B-IQ2_XXS (60 layers, 512 experts top-10, ~133 GiB total, ~125 GiB experts)
    return ModelFootprint(
        arch="qwen35moe",
        n_layers=60,
        n_accesses=60,
        hidden=4096,
        stream_dim=4096,
        n_experts=512,
        top_k=10,
        expert_dim=1024,
        total_bytes=int(133.0 * GiB),
        expert_bytes=int(125.0 * GiB),
        expert_shard_bytes=int(133.0 * GiB),
        dense_bytes=int(5.5 * GiB),
        head_bytes=int(0.7 * GiB),
        ple_bytes=0,
        slot_bytes=int(125.0 * GiB) // (60 * 512),
        n_shards=3,
    )


HW_8GB_32RAM = HardwareProfile("NVIDIA GeForce RTX 4060 Laptop GPU", 8.0, 7.6, 32.0, 26.0, 8, 9, True, 30.0, 256.0, 13.3, 1.6)
HW_12GB_32RAM = HardwareProfile("NVIDIA GeForce RTX 4070", 12.0, 11.5, 32.0, 28.0, 8, 9, True, 58.0, 504.0, 24.0, 3.5)
HW_16GB_64RAM = HardwareProfile("NVIDIA GeForce RTX 4080", 16.0, 15.5, 64.0, 58.0, 8, 9, True, 95.0, 717.0, 24.0, 4.0)
HW_24GB_64RAM = HardwareProfile("NVIDIA GeForce RTX 4090", 24.0, 23.2, 64.0, 58.0, 8, 9, True, 165.0, 1008.0, 24.0, 5.0)
HW_32GB_128RAM = HardwareProfile("NVIDIA GeForce RTX 5090", 32.0, 31.2, 128.0, 118.0, 12, 0, True, 210.0, 1792.0, 48.0, 6.0)
HW_80GB_H100 = HardwareProfile("NVIDIA H100 80GB HBM3", 80.0, 78.5, 256.0, 240.0, 9, 0, False, 989.0, 3350.0, 50.0, 7.0)


def test_qwen4_scales_from_8gb_to_32gb():
    fp = _qwen4_35b_fp()

    p8 = auto_plan(fp, HW_8GB_32RAM, preset="exact")
    assert p8.use_f16 is True
    assert p8.expert_tier in ("pinned_ram", "page_cache")
    assert p8.ple_ram_resident is False
    assert p8.act_device == "cpu"
    assert p8.act_quant == "int4"
    assert p8.slots < fp.n_layers * fp.n_experts
    assert p8.est_vram_gb <= HW_8GB_32RAM.vram_total_gb

    p16 = auto_plan(fp, HW_16GB_64RAM, preset="exact")
    assert p16.expert_tier == "pinned_ram"
    assert p16.pin_gguf is True
    assert p16.ple_ram_resident is True  # 64 GB RAM easily holds 15 GB experts + 11.5 GB PLE
    assert p16.dense_offload is False
    assert p16.slots > p8.slots

    p24 = auto_plan(fp, HW_24GB_64RAM, preset="exact")
    assert p24.expert_tier == "gpu"  # 13.2 GiB experts + 1.2 GiB dense + 0.6 GiB head fits in 24 GB VRAM!
    assert p24.slots == fp.n_layers * fp.n_experts
    assert p24.pin_gguf is False

    p32 = auto_plan(fp, HW_32GB_128RAM, preset="exact")
    assert p32.expert_tier == "gpu"
    assert p32.slots == fp.n_layers * fp.n_experts
    assert p32.act_device == "cuda"
    assert p32.act_quant == "bf16"
    assert p32.est_tok_s > p24.est_tok_s > p8.est_tok_s


def test_inkling2_mini_presets_and_scaling():
    fp = _inkling2_mini_fp()

    p8_exact = auto_plan(fp, HW_8GB_32RAM, preset="exact")
    p8_fast = auto_plan(fp, HW_8GB_32RAM, preset="fast")
    p8_turbo = auto_plan(fp, HW_8GB_32RAM, preset="turbo")
    assert p8_exact.bwd_topk_mass == 0 and p8_exact.fwd_topm == 0
    assert p8_fast.bwd_topk_mass == 48 and p8_fast.fwd_topm == 80 and p8_fast.train_topk == 6
    assert p8_turbo.prefix_cache_layer == 0  # Looped architecture never enables prefix cache
    assert p8_turbo.sel_bp == 1.0  # Looped architecture keeps sel_bp=1.0
    assert p8_fast.est_tok_s > p8_exact.est_tok_s

    p24 = auto_plan(fp, HW_24GB_64RAM, preset="exact")
    assert p24.expert_tier == "gpu"
    assert p24.slots == fp.n_layers * fp.n_experts


def test_qwen35_397b_nvme_tier_and_datacenter_gpu():
    fp = _qwen35_397b_fp()

    p8 = auto_plan(fp, HW_8GB_32RAM, preset="exact")
    assert p8.expert_tier == "nvme"
    assert p8.dense_offload is True
    assert p8.host_cache_gb > 0
    assert p8.tokens_per_step == 16384  # Amortizes NVMe passes

    p8_turbo = auto_plan(fp, HW_8GB_32RAM, preset="turbo")
    assert p8_turbo.prefix_cache_layer == 30
    assert p8_turbo.sel_bp == 0.5
    assert p8_turbo.est_tok_s > p8.est_tok_s

    p80 = auto_plan(fp, HW_80GB_H100, preset="exact")
    assert p80.use_f16 is False  # Datacenter H100 has full-speed bf16
    assert p80.expert_tier == "pinned_ram"  # 256 GB RAM pins the entire 133 GiB GGUF
    assert p80.pin_gguf is True
    assert p80.dense_offload is False
    assert p80.slots > p8.slots * 10


@pytest.mark.parametrize("preset", ["exact", "fast", "turbo"])
def test_format_plan_smoke(preset):
    fp = _qwen4_35b_fp()
    plan = auto_plan(fp, HW_8GB_32RAM, preset=preset)
    txt = format_plan(fp, HW_8GB_32RAM, plan)
    assert f"Plan [{preset}]" in txt
    assert "PLE=" in txt
    assert "Est" in txt


def test_colab_l4_scaling():
    hw_l4 = HardwareProfile("NVIDIA L4", 22.5, 22.0, 53.0, 48.0, 8, 9, True, 121.0, 300.0, 24.0, 2.0)

    p_q4 = auto_plan(_qwen4_35b_fp(), hw_l4, preset="exact")
    assert p_q4.expert_tier == "gpu"
    assert p_q4.ple_ram_resident is True
    assert p_q4.est_vram_gb <= hw_l4.vram_total_gb

    p_ink = auto_plan(_inkling2_mini_fp(), hw_l4, preset="exact")
    assert p_ink.expert_tier == "gpu"
    assert p_ink.est_vram_gb <= hw_l4.vram_total_gb

    p_397 = auto_plan(_qwen35_397b_fp(), hw_l4, preset="exact")
    assert p_397.expert_tier == "nvme"
    assert p_397.dense_offload is False
    assert p_397.host_cache_gb >= 20.0
    assert p_397.est_vram_gb <= hw_l4.vram_total_gb
