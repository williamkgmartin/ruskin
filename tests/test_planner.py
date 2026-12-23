"""Tests for hardware auto-planner scaling across 8 GB -> 80 GB GPUs and 16 GB -> 256 GB RAM."""
from __future__ import annotations

import dataclasses

import pytest

from ruskin.planner import HardwareProfile, ModelFootprint, auto_plan, format_plan, format_plan_summary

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

    p8 = auto_plan(fp, HW_8GB_32RAM, preset="standard")
    assert p8.use_f16 is False  # standard preset uses lossless native BF16 on sm_80+
    assert p8.expert_tier in ("pinned_ram", "split", "page_cache")
    assert p8.ple_ram_resident is False
    assert p8.act_device == "cpu"
    assert p8.act_quant in ("int4", "fp8")
    assert p8.slots < fp.n_layers * fp.n_experts
    assert p8.est_vram_gb <= HW_8GB_32RAM.vram_total_gb

    p16 = auto_plan(fp, HW_16GB_64RAM, preset="standard")
    assert p16.expert_tier == "pinned_ram"
    assert p16.pin_gguf is True
    assert p16.ple_ram_resident is True  # 64 GB RAM easily holds 15 GB experts + 11.5 GB PLE
    assert p16.dense_offload is False
    assert p16.slots > p8.slots

    p24 = auto_plan(fp, HW_24GB_64RAM, preset="standard")
    assert p24.expert_tier == "gpu"  # 13.2 GiB experts + 1.2 GiB dense + 0.6 GiB head fits in 24 GB VRAM!
    assert p24.slots == fp.n_layers * fp.n_experts
    assert p24.pin_gguf is False

    p32 = auto_plan(fp, HW_32GB_128RAM, preset="standard")
    assert p32.expert_tier == "gpu"
    assert p32.slots == fp.n_layers * fp.n_experts
    # standard's full-backprop reserve pushes its activations to pinned RAM on 32 GB; fast keeps them on the GPU
    p32_fast = auto_plan(fp, HW_32GB_128RAM, preset="fast")
    assert p32_fast.act_device == "cuda"
    assert p32_fast.act_quant == "bf16"
    assert p32.est_tok_s > p24.est_tok_s > p8.est_tok_s


def test_inkling2_mini_presets_and_scaling():
    fp = _inkling2_mini_fp()

    p8_standard = auto_plan(fp, HW_8GB_32RAM, preset="standard")
    p8_fast = auto_plan(fp, HW_8GB_32RAM, preset="fast")
    assert p8_standard.bwd_topk_mass == 0 and p8_standard.fwd_topm == 0
    assert p8_fast.bwd_topk_mass == 48 and p8_fast.fwd_topm == 80 and p8_fast.train_topk == 6
    assert p8_fast.prefix_cache_layer == 0
    assert p8_fast.sel_bp == 1.0  # Looped architecture keeps sel_bp=1.0
    assert p8_fast.est_tok_s > p8_standard.est_tok_s

    p24 = auto_plan(fp, HW_24GB_64RAM, preset="standard")
    assert p24.expert_tier == "gpu"
    assert p24.slots == fp.n_layers * fp.n_experts


def test_qwen35_397b_nvme_tier_and_datacenter_gpu():
    fp = _qwen35_397b_fp()

    p8 = auto_plan(fp, HW_8GB_32RAM, preset="standard")
    assert p8.expert_tier == "nvme"
    assert p8.dense_offload is True
    assert p8.host_cache_gb > 0
    assert p8.tokens_per_step == 16384  # Amortizes NVMe passes

    p8_fast = auto_plan(fp, HW_8GB_32RAM, preset="fast")
    assert p8_fast.prefix_cache_layer == 0
    assert p8_fast.est_tok_s > p8.est_tok_s

    p80 = auto_plan(fp, HW_80GB_H100, preset="standard")
    assert p80.use_f16 is False  # Datacenter H100 has full-speed bf16
    assert p80.expert_tier == "pinned_ram"  # 256 GB RAM pins the entire 133 GiB GGUF
    assert p80.pin_gguf is True
    assert p80.dense_offload is False
    assert p80.slots > p8.slots * 10


@pytest.mark.parametrize("preset", ["standard", "fast"])
def test_format_plan_smoke(preset):
    fp = _qwen4_35b_fp()
    plan = auto_plan(fp, HW_8GB_32RAM, preset=preset)
    txt = format_plan(fp, HW_8GB_32RAM, plan)
    assert f"Plan [{preset}]" in txt
    assert "PLE=" in txt
    assert "Est" in txt


def test_turbo_preset_retired_with_actionable_error():
    fp = _qwen4_35b_fp()
    with pytest.raises(ValueError, match="--preset fast"):
        auto_plan(fp, HW_8GB_32RAM, preset="turbo")


def test_colab_l4_scaling():
    from ruskin.planner import _DATACENTER_PAT

    assert not _DATACENTER_PAT.search("NVIDIA L4"), "L4 has 2:1 fp16-acc vs fp32-acc on Ada and should enable use_f16"
    assert _DATACENTER_PAT.search("NVIDIA H100 80GB HBM3")

    hw_l4 = HardwareProfile("NVIDIA L4", 22.5, 22.0, 53.0, 48.0, 8, 9, True, 60.5, 300.0, 24.0, 2.0)

    p_q4 = auto_plan(_qwen4_35b_fp(), hw_l4, preset="standard")
    assert p_q4.expert_tier == "gpu"
    assert p_q4.use_f16 is False  # standard preset keeps lossless native BF16 on sm_89
    assert p_q4.ple_ram_resident is True
    assert p_q4.est_vram_gb <= hw_l4.vram_total_gb

    p_ink = auto_plan(_inkling2_mini_fp(), hw_l4, preset="standard")
    assert p_ink.expert_tier == "gpu"
    assert p_ink.est_vram_gb <= hw_l4.vram_total_gb

    p_397 = auto_plan(_qwen35_397b_fp(), hw_l4, preset="standard")
    assert p_397.expert_tier == "nvme"
    assert p_397.dense_offload is False
    assert p_397.host_cache_gb >= 20.0
    assert p_397.est_vram_gb <= hw_l4.vram_total_gb


def test_pipeline_model_physics_and_generalization():
    from ruskin.planner import _lookup_gpu_fallback, simulate_step

    fp_q4 = _qwen4_35b_fp()
    fp_397 = _qwen35_397b_fp()

    # 1. GPU fallback table distinguishes 72W power-limited Ada L4 from high-BW Hopper H100
    l4_bf, l4_f16, l4_dram, _, l4_use_f16 = _lookup_gpu_fallback("NVIDIA L4", 8, 9, 58, 22.5)
    assert l4_use_f16 is False and l4_f16 < 1.25 * l4_bf and l4_dram <= 260.0
    h100_bf, h100_f16, h100_dram, _, h100_use_f16 = _lookup_gpu_fallback("NVIDIA H100 80GB HBM3", 9, 0, 132, 80.0)
    assert h100_use_f16 is False and h100_f16 == h100_bf and h100_dram >= 2500.0

    # 2. VRAM bandwidth sensitivity: raising dram_gbs from 270 -> 910 GB/s materially accelerates GPU-resident MoE
    hw_low_bw = HardwareProfile("LowBW", 24.0, 23.0, 64.0, 58.0, 8, 9, True, 120.0, 270.0, 24.0, 2.0, 240.0)
    hw_hi_bw = HardwareProfile("HighBW", 24.0, 23.0, 64.0, 58.0, 8, 9, True, 120.0, 910.0, 24.0, 2.0, 240.0)
    s_low = simulate_step(fp_q4, hw_low_bw, expert_tier="gpu", slots=40 * 256, host_cache_gb=0.0, dense_offload=False,
                          use_f16=True, act_device="cuda", act_quant="int4", recompute_mids=True, opt_cpu=False,
                          tokens_per_step=8192, tokens_per_micro=4096, ple_ram_resident=True)
    s_hi = simulate_step(fp_q4, hw_hi_bw, expert_tier="gpu", slots=40 * 256, host_cache_gb=0.0, dense_offload=False,
                         use_f16=True, act_device="cuda", act_quant="int4", recompute_mids=True, opt_cpu=False,
                         tokens_per_step=8192, tokens_per_micro=4096, ple_ram_resident=True)
    assert s_hi.tok_s > s_low.tok_s * 1.8

    # 3. pinned_ram strictly outperforms unpinned page_cache at identical slot count
    s_pin = simulate_step(fp_q4, HW_8GB_32RAM, expert_tier="pinned_ram", slots=2000, host_cache_gb=0.0, dense_offload=False,
                          use_f16=True, act_device="cpu", act_quant="int4", recompute_mids=True, opt_cpu=False,
                          tokens_per_step=8192, tokens_per_micro=2048)
    s_pgc = simulate_step(fp_q4, HW_8GB_32RAM, expert_tier="page_cache", slots=2000, host_cache_gb=0.0, dense_offload=False,
                          use_f16=True, act_device="cpu", act_quant="int4", recompute_mids=True, opt_cpu=False,
                          tokens_per_step=8192, tokens_per_micro=2048)
    assert s_pin.tok_s > s_pgc.tok_s * 1.2

    # 4. recompute_mids=True measurably increases backward time vs recompute_mids=False
    s_norec = simulate_step(fp_q4, hw_hi_bw, expert_tier="gpu", slots=40 * 256, host_cache_gb=0.0, dense_offload=False,
                            use_f16=True, act_device="cpu", act_quant="bf16", recompute_mids=False, opt_cpu=False,
                            tokens_per_step=8192, tokens_per_micro=4096, ple_ram_resident=True)
    s_rec = simulate_step(fp_q4, hw_hi_bw, expert_tier="gpu", slots=40 * 256, host_cache_gb=0.0, dense_offload=False,
                          use_f16=True, act_device="cpu", act_quant="bf16", recompute_mids=True, opt_cpu=False,
                          tokens_per_step=8192, tokens_per_micro=4096, ple_ram_resident=True)
    assert s_rec.t_bwd > s_norec.t_bwd * 1.10
    assert s_rec.t_fwd < s_norec.t_fwd  # halving saved acts reduces forward D2H

    # 5. LRU cache simulation captures 397B turbo subset-eviction misses (non-zero disk reads even when bwd < cache)
    s_turbo = simulate_step(fp_397, HW_8GB_32RAM, expert_tier="nvme", slots=800, host_cache_gb=19.0, dense_offload=True,
                            use_f16=True, act_device="cpu", act_quant="int4", recompute_mids=True, opt_cpu=False,
                            tokens_per_step=16384, tokens_per_micro=2048, prefix_cache_layer=30,
                            fwd_topm=256, bwd_topk_mass=96, sel_bp=0.5)
    assert s_turbo.disk_gb > 15.0  # forward evicts earlier layers, so backward subset still reads from disk!


def test_colab_t4_turing_plan():
    from ruskin.planner import _lookup_gpu_fallback

    t4_f32, t4_f16, t4_dram, t4_pcie, t4_use_f16 = _lookup_gpu_fallback("Tesla T4", 7, 5, 40, 14.6)
    assert t4_use_f16 is False  # 70W T4 runs FP16-fp32acc (~36 TF) at the same rate as FP16-acc
    assert t4_f32 >= 30.0 and t4_dram >= 220.0 and t4_pcie <= 14.0

    hw_t4_hi = HardwareProfile("Tesla T4", 14.6, 14.4, 51.0, 46.0, 7, 5, False, t4_f32, t4_dram, t4_pcie, 1.6, tflops_f16=t4_f16)
    p_q4 = auto_plan(_qwen4_35b_fp(), hw_t4_hi, preset="standard")
    # Turing (sm_75) keeps BF16 activations for exponent range and always enables rowscale16 FP16-TC GEMMs
    assert p_q4.use_f16 is True
    assert p_q4.act_quant != "fp8"
    assert p_q4.expert_tier in ("pinned_ram", "page_cache")
    assert p_q4.est_vram_gb <= hw_t4_hi.vram_total_gb

    p_ink = auto_plan(_inkling2_mini_fp(), hw_t4_hi, preset="standard")
    assert p_ink.use_f16 is True
    assert p_ink.act_quant != "fp8"
    assert p_ink.est_vram_gb <= hw_t4_hi.vram_total_gb

    hw_t4_std = HardwareProfile("Tesla T4", 14.6, 14.4, 12.7, 10.8, 7, 5, False, t4_f32, t4_dram, t4_pcie, 1.6, tflops_f16=t4_f16, cpu_count=2)
    p_q4_std = auto_plan(_qwen4_35b_fp(), hw_t4_std, preset="fast")
    assert p_q4_std.est_vram_gb <= hw_t4_std.vram_total_gb

    # Verify Turing FP32 GDN fallback and 2-vCPU streaming penalties lower predicted tok/s vs 8-vCPU sm_89 at equal raw specs
    hw_t4_8cpu = HardwareProfile("Tesla T4", 14.6, 14.4, 12.7, 10.8, 7, 5, False, t4_f32, t4_dram, t4_pcie, 2.5, tflops_f16=t4_f16, cpu_count=8)
    hw_t4_2cpu = HardwareProfile("Tesla T4", 14.6, 14.4, 12.7, 10.8, 7, 5, False, t4_f32, t4_dram, t4_pcie, 2.5, tflops_f16=t4_f16, cpu_count=2)
    hw_ada_8cpu = HardwareProfile("Ada-ref", 14.6, 14.4, 12.7, 10.8, 8, 9, False, t4_f32, t4_dram, t4_pcie, 2.5, tflops_f16=t4_f16, cpu_count=8)
    p_turing_fast = auto_plan(_qwen4_35b_fp(), hw_t4_8cpu, preset="fast")
    p_ada_fast = auto_plan(_qwen4_35b_fp(), hw_ada_8cpu, preset="fast")
    assert p_turing_fast.est_tok_s < p_ada_fast.est_tok_s * 0.75
    p_2cpu_nvme = auto_plan(_qwen4_35b_fp(), hw_t4_2cpu, preset="standard", tokens_per_step=8192)
    p_8cpu_nvme = auto_plan(_qwen4_35b_fp(), hw_t4_8cpu, preset="standard", tokens_per_step=8192)
    assert p_2cpu_nvme.est_tok_s < p_8cpu_nvme.est_tok_s * 0.85


def test_max_ram_gb_flag_and_env_cap(monkeypatch):
    fp_q4 = _qwen4_35b_fp()
    fp_397 = _qwen35_397b_fp()

    # Without cap on 64 GB RAM, Qwen4 pins experts and keeps PLE in RAM
    p_uncapped = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard")
    assert p_uncapped.expert_tier == "pinned_ram"
    assert p_uncapped.ple_ram_resident is True

    # max_ram_gb=10 still holds the experts that do not fit on the GPU; a cap below that forces the NVMe tier
    p_split = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard", max_ram_gb=10.0)
    assert p_split.expert_tier == "split" and p_split.pin_gguf is False
    assert 0 < p_split.host_cache_gb < fp_q4.expert_bytes / GiB - p_split.slots * fp_q4.slot_bytes / GiB + 3
    assert p_split.est_ram_gb <= 10.0
    p_tight = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard", max_ram_gb=6.0)
    assert p_tight.expert_tier == "nvme"
    assert p_tight.pin_gguf is False
    assert p_tight.ple_ram_resident is False
    assert p_tight.ram_overcommit_gb() <= 0.25

    # Very tight cap scales host_cache_gb below the old 2.0 GB floor
    p_tiny = auto_plan(fp_397, HW_8GB_32RAM, preset="standard", max_ram_gb=9.0)
    assert p_tiny.expert_tier == "nvme"
    assert p_tiny.host_cache_gb < 2.0

    # RUSKIN_MAX_RAM_GB env var applies when max_ram_gb is unset, and explicit kwarg overrides it
    monkeypatch.setenv("RUSKIN_MAX_RAM_GB", "6")
    p_env = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard")
    assert p_env.expert_tier == "nvme"
    assert p_env.ram_overcommit_gb() <= 0.25

    p_override = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard", max_ram_gb=50.0)
    assert p_override.expert_tier == "pinned_ram"

    # Blank env var (e.g. unset Compose variable) is safely ignored
    monkeypatch.setenv("RUSKIN_MAX_RAM_GB", "")
    p_blank = auto_plan(fp_q4, HW_16GB_64RAM, preset="standard")
    assert p_blank.expert_tier == "pinned_ram"


def test_mixed_quant_padded_pool_prevents_l4_inkling2_oom():
    # Inkling-2-Mini UD-Q4_K_XL on 22 GiB L4: raw expert_bytes ~14.0 GiB, but mixed-quant
    # uniform slot_bytes pads all 3072 slots to ~16.5 GiB (cannot fit 100% GPU + CUDA acts!).
    fp_mixed = ModelFootprint(
        arch="inkling2_loop",
        n_layers=24,
        n_accesses=48,
        hidden=2560,
        stream_dim=2560,
        n_experts=128,
        top_k=8,
        expert_dim=1024,
        total_bytes=int(16.4 * GiB),
        expert_bytes=int(14.0 * GiB),
        expert_shard_bytes=int(16.4 * GiB),
        dense_bytes=int(1.8 * GiB),
        head_bytes=int(0.5 * GiB),
        ple_bytes=0,
        slot_bytes=int(16.5 * GiB) // (24 * 128),
        n_shards=1,
    )
    hw_l4 = HardwareProfile("NVIDIA L4", 22.03, 21.84, 53.0, 50.8, 8, 9, False, 71.9, 230.3, 12.25, 3.59, tflops_f16=81.7)
    for preset in ("standard", "fast"):
        plan = auto_plan(fp_mixed, hw_l4, preset=preset)
        assert plan.act_device == "cpu"
        assert plan.tokens_per_micro == 2048
        assert plan.slots < fp_mixed.n_layers * fp_mixed.n_experts
        assert plan.est_vram_gb <= hw_l4.vram_total_gb


def test_host_tier_victim_aware_eviction():
    import collections
    import threading
    from ruskin.runtime.host_tier import HostStats, HostTier, _Entry

    # Build a minimal HostTier instance without opening files or allocating pinned memory
    ht = HostTier.__new__(HostTier)
    ht.lock = threading.Lock()
    ht.entries = {}
    ht.cold = collections.OrderedDict()
    ht.cold_gpu = collections.OrderedDict()
    ht.hinted = set()
    ht.free = []
    ht.slot_copied = [None] * 4
    ht.backlog = collections.deque()
    ht.stats = HostStats()

    gpu_lru = {(0, 0): 0, (0, 1): 1}
    ht.set_gpu_resident(gpu_lru)

    # Populate 2 GPU-resident keys in cold_gpu and 2 host-only keys in cold
    for idx, key in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ent = _Entry(idx)
        ent.ready.set()
        ht.entries[key] = ent
    ht.cold_gpu[(0, 0)] = None
    ht.cold_gpu[(0, 1)] = None
    ht.cold[(1, 0)] = None
    ht.cold[(1, 1)] = None

    # Evicting from GPU promotes (0, 0) from cold_gpu -> cold
    gpu_lru.pop((0, 0))
    ht.on_gpu_evict((0, 0))
    assert (0, 0) not in ht.cold_gpu and (0, 0) in ht.cold

    # _slot() must evict GPU-resident (0, 1) FIRST, preserving host-only (1, 0), (1, 1), (0, 0)
    evicted_slot = ht._slot()
    assert evicted_slot == 1
    assert (0, 1) not in ht.entries
    assert (1, 0) in ht.entries and (0, 0) in ht.entries


def test_finalize_disk_gbs_calibration():
    from ruskin.cli import _finalize_disk_gbs

    # Existing cold --disk-file: no temp-file discount or warning
    gbs, od, bk, note = _finalize_disk_gbs(
        2.10, 0.0, is_temp_file=False, is_virtual_fs=True, is_wsl=True, odirect_ok=True, backend="io_uring"
    )
    assert gbs == 2.10 and od is True and bk == "io_uring" and note == ""

    # Cloud/VM hypervisor cache (e.g. Colab/GCP PD: 3.59 GB/s read vs 0.36 GB/s write)
    gbs, _, _, note = _finalize_disk_gbs(
        3.59, 0.36, is_temp_file=True, is_virtual_fs=True, is_wsl=False, odirect_ok=True, backend="pread8"
    )
    assert 0.40 <= gbs <= 0.50
    assert "hypervisor cache" in note

    # WSL2 warm host-cache temp file (e.g. 2.55 GB/s warm temp read -> ~1.66 GB/s sustained cold)
    gbs, _, _, note = _finalize_disk_gbs(
        2.55, 1.25, is_temp_file=True, is_virtual_fs=True, is_wsl=True, odirect_ok=True, backend="pread8"
    )
    assert abs(gbs - 2.55 * 0.65) < 1e-6
    assert "WSL2" in note and "--disk-file" in note

    # Bare-metal NVMe warm write-cache temp file (0.75x sustained discount)
    gbs, _, _, note = _finalize_disk_gbs(
        2.20, 1.80, is_temp_file=True, is_virtual_fs=False, is_wsl=False, odirect_ok=True, backend="io_uring"
    )
    assert abs(gbs - 2.20 * 0.75) < 1e-6
    assert "warm write-cache" in note and "--disk-file" in note


def test_bench_disk_read_gbs_temp_and_existing_file(tmp_path):
    from ruskin.cli import _bench_disk_read_gbs

    # Small temp-file run completes cleanly, deletes temp file, and annotates warm-temp discount
    gbs, _od, backend, note = _bench_disk_read_gbs(tmp_path, size_mb=32)
    assert gbs > 0
    assert backend
    assert "--disk-file" in note
    assert list(tmp_path.glob(".ruskin_bench_*")) == []

    # Existing cold file run applies no temp-file discount note
    cold = tmp_path / "cold.bin"
    cold.write_bytes(b"\x5a" * (32 * 1024 * 1024))
    gbs_cold, _od2, _bk2, note_cold = _bench_disk_read_gbs(tmp_path, size_mb=32, disk_file=cold)
    assert gbs_cold > 0
    assert note_cold == ""





def _qfn_fp() -> ModelFootprint:
    # Qwen3.8-Flash-Next UD-IQ3_XXS (48 layers, 512 experts top-10, hidden=2560, hc=4 -> stream=10240, 26.8 GiB PLE)
    return ModelFootprint(
        arch="qwen4exp",
        n_layers=48,
        n_accesses=48,
        hidden=2560,
        stream_dim=10240,
        n_experts=512,
        top_k=10,
        expert_dim=640,
        total_bytes=int(77.9 * GiB),
        expert_bytes=int(46.84 * GiB),
        expert_shard_bytes=int(46.84 * GiB),
        dense_bytes=int(3.24 * GiB),
        head_bytes=int(0.49 * GiB),
        ple_bytes=int(26.82 * GiB),
        slot_bytes=int(46.84 * GiB) // (48 * 512),
        n_shards=4,
    )


def test_plans_fit_the_ram_budget_or_say_how_many_tokens_would():
    fp = _qfn_fp()
    fits = auto_plan(fp, HW_8GB_32RAM, preset="standard", max_ram_gb=18)
    assert fits.ram_budget_gb == 18 and fits.ram_overcommit_gb() <= 0.25
    # an explicit step past the budget (activations are stashed for the whole step) is returned flagged, not silently
    big = auto_plan(fp, HW_8GB_32RAM, preset="standard", max_ram_gb=18, tokens_per_step=65536)
    assert big.ram_overcommit_gb() > 0.25 and big.est_act_ram_gb > 0
    fit = big.max_fitting_tokens_per_step()
    assert 16384 <= fit < 65536
    assert auto_plan(fp, HW_8GB_32RAM, preset="standard", max_ram_gb=18, tokens_per_step=fit).ram_overcommit_gb() <= 0.25


def test_6gb_vram_and_inkling2_micro_and_page_cache_ux():
    from ruskin.planner import format_plan_summary

    # 6 GB VRAM cap selects micro=1024, moe_chunk=4096, and fits within 6.05 GiB
    p6_q4 = auto_plan(_qwen4_35b_fp(), HW_8GB_32RAM, preset="standard", max_vram_gb=6.0)
    assert p6_q4.tokens_per_micro == 1024
    assert p6_q4.moe_chunk == 4096
    assert p6_q4.est_vram_gb <= 6.05
    assert p6_q4.use_f16 is False

    # Inkling 2 Mini on 8 GB card defaults to micro=2048 (prevents O(T^2) SDPA OOM)
    p8_ink = auto_plan(_inkling2_mini_fp(), HW_8GB_32RAM, preset="standard")
    assert p8_ink.tokens_per_micro == 2048

    # Tight RAM automatically steps down tokens_per_step instead of crashing when unset
    p_tight_qfn = auto_plan(_qfn_fp(), HW_8GB_32RAM, preset="standard", max_ram_gb=10.0)
    assert p_tight_qfn.ram_overcommit_gb() <= 0.25
    assert p_tight_qfn.tokens_per_step in (4096, 8192)

    # page_cache tier separately tracks reclaimable OS page cache
    p_pgc = auto_plan(_qwen4_35b_fp(), HW_8GB_32RAM, preset="standard", max_ram_gb=22.0)
    if p_pgc.expert_tier == "page_cache":
        assert p_pgc.est_page_cache_gb > 10.0

    # format_plan_summary prints header once and includes both active presets
    plans = [auto_plan(_qwen4_35b_fp(), HW_8GB_32RAM, preset=pr) for pr in ("standard", "fast")]
    summary = format_plan_summary(_qwen4_35b_fp(), HW_8GB_32RAM, plans)
    assert summary.count("Hardware :") == 1
    assert "standard" in summary and "fast" in summary and "turbo" not in summary
    assert "Placement :" in summary


def test_precision_rule_planner_wiring():
    """fast on a consumer GPU: BF16 without a probe; FP16-acc only when simulated s > 1.1 * k."""
    import math
    fp = _qwen4_35b_fp()
    p_none = auto_plan(fp, HW_8GB_32RAM, preset="fast")
    assert p_none.use_f16 is False and p_none.f16_k == 0.0
    s = p_none.f16_speedup
    assert s > 1.0, "consumer GeForce should simulate an fp16-acc speedup"

    def probe(k):
        return {"bf16": {"a": 3.0, "b": 0.15}, "f16": {"a": 3.0 + 0.15 * math.log(k), "b": 0.15}, "horizon_tokens": 1e5}

    p_fast = auto_plan(fp, HW_8GB_32RAM, preset="fast", f16_probe=probe(1.0))
    assert p_fast.f16_k == pytest.approx(1.0)
    assert p_fast.use_f16 is (s > 1.1)
    p_slow = auto_plan(fp, HW_8GB_32RAM, preset="fast", f16_probe=probe(s))  # wall-clock tie -> BF16
    assert p_slow.use_f16 is False
    # standard never considers fp16-acc on Ampere+, probe or not
    assert auto_plan(fp, HW_8GB_32RAM, preset="standard", f16_probe=probe(1.0)).use_f16 is False


def test_bench_rates_converted_to_gib():
    from ruskin.planner import bench_rates_gib
    old = {"bench_version": 3, "pcie_gbs": 13.27, "disk_gbs": 1.0, "disk_odirect_ok": True, "tflops_bf16": 30.0}
    new = bench_rates_gib(old)
    assert new["pcie_gbs"] == pytest.approx(13.27e9 / (1 << 30))
    assert new["disk_gbs"] == pytest.approx(1e9 / (1 << 30))
    assert new["disk_odirect_ok"] is True and new["tflops_bf16"] == 30.0
    cur = {"bench_version": 4, "pcie_gbs": 12.0}
    assert bench_rates_gib(cur) == cur


def test_standard_reserves_more_vram_than_fast_on_8gb():
    """Full backprop (standard, sel_bp=1) OOMed on Qwen4 at 16k tokens with fast's
    reserve; the planner must reserve more for standard and give it fewer expert slots."""
    fp = _qwen4_35b_fp()
    std = auto_plan(fp, HW_8GB_32RAM, preset="standard", tokens_per_step=16384)
    fast = auto_plan(fp, HW_8GB_32RAM, preset="fast", tokens_per_step=16384)
    assert std.reserve_gb >= fast.reserve_gb + 0.5
    assert std.slots < fast.slots


def test_colab_l4_qwen4_fast_avoids_unnecessary_pin_gguf_and_clamps_micro():
    """On a 22 GiB L4, fast's active working set (40*128=5120 experts) fits inside its ~10k GPU slots:
    it must NOT enable pin_gguf (which stalls startup 5+ min pinning a 30 GiB cloud GGUF for ~0 misses),
    and tokens_per_micro must never exceed tokens_per_step."""
    hw_l4 = HardwareProfile(
        "NVIDIA L4", 22.0, 21.8, 53.0, 48.8, 8, 9, False,
        tflops_bf16=71.9, tflops_f16=81.7, dram_gbs=214.0, pcie_gbs=11.4, disk_gbs=0.45, cpu_count=12,
    )
    fp = ModelFootprint(
        arch="qwen4exp", n_layers=40, n_accesses=40, hidden=2048, stream_dim=8192,
        n_experts=256, top_k=8, expert_dim=512,
        total_bytes=int(29.84 * GiB), expert_bytes=int(16.25 * GiB),
        expert_shard_bytes=int(20.0 * GiB), dense_bytes=int(1.58 * GiB),
        head_bytes=int(0.39 * GiB), ple_bytes=int(10.73 * GiB),
        slot_bytes=int(16.25 * GiB // 10240), n_shards=2, expert_qtype=23,
    )
    p_standard = auto_plan(fp, hw_l4, preset="standard")
    p_fast = auto_plan(fp, hw_l4, preset="fast")
    assert p_standard.tokens_per_micro <= p_standard.tokens_per_step
    assert p_standard.expert_tier == "gpu"
    assert p_standard.pin_gguf is False
    assert p_fast.tokens_per_micro <= p_fast.tokens_per_step
    assert p_fast.pin_gguf is False
    assert p_fast.ple_ram_resident is True
    assert p_fast.est_tok_s > p_standard.est_tok_s


def test_nvme_plan_does_not_trade_expert_cache_for_lossless_activations():
    """Qwen4 standard on an RTX 4060 Laptop with 22.6 GiB of RAM free (measured): keeping bf16 activations in RAM leaves a
    4 GiB expert cache and 20 GiB/step of NVMe reads (408 tok/s); int4 activations leave 12 GiB (654 tok/s). The simulated
    drive used to read arbitrarily far ahead, which made both look equal and flipped the plan with the free RAM."""
    fp = dataclasses.replace(
        _qwen4_35b_fp(), total_bytes=int(29.84 * GiB), expert_bytes=int(16.25 * GiB), expert_shard_bytes=int(19.1 * GiB),
        dense_bytes=int(1.58 * GiB), head_bytes=int(0.39 * GiB), ple_bytes=int(10.73 * GiB), slot_bytes=1703936,
    )
    plans = []
    for avail in (16.0, 18.0, 20.0, 21.0, 22.0, 22.6):
        hw = HardwareProfile("NVIDIA GeForce RTX 4060 Laptop GPU", 7.62, 7.5, 30.6, avail, 8, 9, True, 29.4, 212.2, 12.35, 2.08,
                             tflops_f16=58.3, page_copy_gbs=12.35, launch_us=6.7, cpu_count=12)
        plans.append(auto_plan(fp, hw, preset="standard", tokens_per_step=8192))
    assert {(p.expert_tier, p.act_quant) for p in plans} == {("nvme", "int4")}
    assert [p.host_cache_gb for p in plans] == sorted(p.host_cache_gb for p in plans)
    assert [p.est_tok_s for p in plans] == sorted(p.est_tok_s for p in plans)


def test_exact_is_still_accepted_as_the_old_name_of_standard():
    """0.1.0 called the default preset ``exact``; its commands, saved runs and API callers must keep working."""
    old, new = (auto_plan(_qwen4_35b_fp(), HW_8GB_32RAM, preset=p) for p in ("exact", "standard"))
    assert old == new and old.preset == "standard"
    assert "lossy" in format_plan_summary(_qwen4_35b_fp(), HW_8GB_32RAM, [new, auto_plan(_qwen4_35b_fp(), HW_8GB_32RAM, preset="fast")])
