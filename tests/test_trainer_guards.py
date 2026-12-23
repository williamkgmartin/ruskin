from __future__ import annotations

import pytest
import torch

import ruskin.cli as ruskin_cli
from ruskin.trainer import (
    _spare_ram_layers,
    _extra_step_reserve_gb,
    _resolve_expert_slots,
    _select_step_batch,
    _should_auto_pin_gguf,
)

GiB = 1 << 30


def test_auto_pin_gguf_never_overrides_page_cache_plan():
    """Exact repro from the 30 GB desktop OOM bug: planner chose page_cache for a 20.5 GB
    expert shard; the guard must NOT override it even when plenty of page cache looks 'available'."""
    assert not _should_auto_pin_gguf(
        plan_expert_tier="page_cache",
        plan_est_ram_gb=4.0,
        expert_shard_bytes=int(20.5 * GiB),
        n_slots=1492,
        max_slots=10240,
        pin_gguf=False,
        host_cache_gb=0.0,
        cfg_pin_gguf=None,
        vm_total_bytes=30 * GiB,
        vm_used_non_cache_bytes=5 * GiB,
    )


def test_auto_pin_gguf_enforces_25pct_unlocked_ram_even_for_gpu_plan():
    """Even when planner expected tier='gpu', locking ~20.5 GB on a 30 GB box would leave
    < 25% of total RAM unlocked once base RAM + non-cache usage are accounted for."""
    assert not _should_auto_pin_gguf(
        plan_expert_tier="gpu",
        plan_est_ram_gb=4.0,
        expert_shard_bytes=int(20.5 * GiB),
        n_slots=9000,
        max_slots=10240,
        pin_gguf=False,
        host_cache_gb=0.0,
        cfg_pin_gguf=None,
        vm_total_bytes=30 * GiB,
        vm_used_non_cache_bytes=5 * GiB,
    )
    # On a 64 GB host with 8 GB non-cache used and a 12 GB shard, plenty of headroom remains.
    assert _should_auto_pin_gguf(
        plan_expert_tier="gpu",
        plan_est_ram_gb=4.0,
        expert_shard_bytes=12 * GiB,
        n_slots=9000,
        max_slots=10240,
        pin_gguf=False,
        host_cache_gb=0.0,
        cfg_pin_gguf=None,
        vm_total_bytes=64 * GiB,
        vm_used_non_cache_bytes=8 * GiB,
    )
    # Explicit --no-pin-gguf (cfg_pin_gguf=False) is always respected.
    assert not _should_auto_pin_gguf(
        plan_expert_tier="gpu",
        plan_est_ram_gb=4.0,
        expert_shard_bytes=12 * GiB,
        n_slots=9000,
        max_slots=10240,
        pin_gguf=False,
        host_cache_gb=0.0,
        cfg_pin_gguf=False,
        vm_total_bytes=64 * GiB,
        vm_used_non_cache_bytes=8 * GiB,
    )


def test_reserve_gb_never_removes_planner_slot_cap():
    """Exact repro from --reserve-gb 0.6 bug on 8 GB RTX 4060: plan.slots=2507,
    plan.reserve_gb=2.45; passing --reserve-gb 0.6 must NOT grow the pool to 4030 slots."""
    slot_bytes = int(1.66 * (1 << 20))
    free_vram = int(7.0 * GiB)

    n_slots_small_res, eff_res, note = _resolve_expert_slots(
        plan_slots=2507,
        plan_reserve_gb=2.45,
        cfg_slots=0,
        cfg_reserve_gb=0.6,
        free_vram_bytes=free_vram,
        slot_bytes=slot_bytes,
        expert_lora_bytes=0,
        max_slots=10240,
        min_slots=16,
    )
    assert n_slots_small_res <= 2507
    assert eff_res >= 2.45
    assert note is not None and "below planner activation reserve" in note

    # Passing a larger --reserve-gb (3.5 > 2.45) shrinks the pool below plan.slots
    n_slots_big_res, eff_res_big, note_big = _resolve_expert_slots(
        plan_slots=2507,
        plan_reserve_gb=2.45,
        cfg_slots=0,
        cfg_reserve_gb=3.5,
        free_vram_bytes=free_vram,
        slot_bytes=slot_bytes,
        expert_lora_bytes=0,
        max_slots=10240,
        min_slots=16,
    )
    assert n_slots_big_res < 2507
    assert eff_res_big == pytest.approx(3.5)
    assert note_big is None

    # Explicit --slots N still overrides everything
    n_slots_manual, _, _ = _resolve_expert_slots(
        plan_slots=2507,
        plan_reserve_gb=2.45,
        cfg_slots=3500,
        cfg_reserve_gb=0.6,
        free_vram_bytes=free_vram,
        slot_bytes=slot_bytes,
        expert_lora_bytes=0,
        max_slots=10240,
        min_slots=16,
    )
    assert n_slots_manual == 3500


def test_extra_step_reserve_grows_for_long_sequence_tail_steps():
    assert _extra_step_reserve_gb(16000, 16384, stream_dim=2048, hidden=2048, vram_total_gb=8.0) == 0.0
    extra = _extra_step_reserve_gb(18800, 16384, stream_dim=2048, hidden=2048, vram_total_gb=8.0)
    assert extra >= 0.25


def test_select_step_batch_enforces_max_step_tokens():
    # 6 examples of lengths 1000, 1500, 2000, 1800, 1200, 2500
    train = [([0] * L, []) for L in (1000, 1500, 2000, 1800, 1200, 2500)]
    order = [0, 1, 2, 3, 4, 5]

    b1, pos1 = _select_step_batch(train, order, 0, examples_per_step=4, max_step_tokens=3000)
    assert b1 == [0, 1]  # 1000 + 1500 = 2500 <= 3000; adding 2000 would exceed 3000
    assert pos1 == 2

    # Single example larger than cap is still admitted so training never stalls
    b2, pos2 = _select_step_batch(train, order, 5, examples_per_step=4, max_step_tokens=1500)
    assert b2 == [5]
    assert pos2 == 6


def test_cli_parses_max_step_tokens(monkeypatch):
    seen = {}
    monkeypatch.setattr(ruskin_cli, "_cmd_train", lambda ns: seen.setdefault("ns", ns))
    ruskin_cli.main(["train", "--model", "m.gguf", "--data", "d.jsonl", "--out", "o", "--max-step-tokens", "14000"])
    assert seen["ns"].max_step_tokens == 14000


def test_extra_step_reserve_scales_with_full_backprop():
    half = _extra_step_reserve_gb(18800, 16384, stream_dim=8192, hidden=2048, vram_total_gb=8.0, sel_bp=0.5)
    full = _extra_step_reserve_gb(18800, 16384, stream_dim=8192, hidden=2048, vram_total_gb=8.0, sel_bp=1.0)
    assert full > half


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_get_act_stream_reuses_persistent_stream():
    from types import SimpleNamespace

    from ruskin.arch.model import _get_act_stream

    m = SimpleNamespace(_act_stream=None)
    s1 = _get_act_stream(m, torch.device("cuda"))
    s2 = _get_act_stream(m, torch.device("cuda"))
    s3 = _get_act_stream(m, torch.device("cuda", torch.cuda.current_device()))
    assert s1 is s2 is s3
    assert s1.cuda_stream == s2.cuda_stream == s3.cuda_stream

    m._act_stream = None
    s4 = _get_act_stream(m, torch.device("cuda"))
    assert isinstance(s4, torch.cuda.Stream)
    assert m._act_stream is s4


def test_saved_results_only_use_spare_ram():
    G = 1 << 30
    keep = lambda **kw: _spare_ram_layers(**{**dict(
        n_layers=40, layer_bytes=G // 8, act_bytes=12 * G, pending_bytes=4 * G, available_bytes=47 * G, reserve_bytes=11 * G), **kw})
    assert keep() == 40  # a 53 GB cloud machine with every expert on the GPU
    # a 32 GB laptop whose 14.5 GiB host tier is allocated already, under a 27 GB limit
    laptop = dict(available_bytes=12 * G, limit_bytes=27 * G, own_bytes=15 * G, pending_bytes=2 * G)
    assert keep(**laptop, act_bytes=6 * G, reserve_bytes=8 * G) == 0
    # the same with int4 activations and the smaller fp8 results
    n = keep(**laptop, act_bytes=int(3.5 * G), reserve_bytes=4 * G, layer_bytes=int(0.075 * G))
    assert 20 <= n < 40 and 12 - 2 - 1.1 * (3.5 + 0.075 * n) >= 4 - 0.01
    assert keep(**{**laptop, "pending_bytes": G // 2}, act_bytes=int(3.5 * G), reserve_bytes=2 * G, layer_bytes=int(0.075 * G)) == 40
    assert keep(limit_bytes=20 * G, own_bytes=3 * G) == 0  # plenty of RAM in the machine, little left under the limit
    assert keep(pending_bytes=20 * G) == 20 and keep(pending_bytes=24 * G) == 0  # the GGUF is about to be pinned
