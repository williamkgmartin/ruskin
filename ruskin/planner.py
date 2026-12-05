"""Hardware auto-planner and analytical performance estimator for ruskin.

Inspects any local GGUF together with live GPU VRAM, system/cgroup RAM, cached ``ruskin bench``
measurements, and GPU architecture to choose safe, high-throughput settings across 8 GB -> 80+ GB GPUs.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

import psutil
import torch

from ._env import cache_dir
from .gguf_file import GGUFModel

GB = 1e9
GiB = 1 << 30

# Datacenter & workstation GPUs where bf16 with fp32 accumulate already runs at full tensor-core throughput.
_DATACENTER_PAT = re.compile(
    r"\b(A100|A800|H100|H200|H800|B100|B200|GB200|GH200|L4|L40S?|A10G?|A16|A30|A40|"
    r"RTX\s+A[456]000|RTX\s+[456]000\s+Ada|RTX\s+PRO\s+6000)\b",
    re.IGNORECASE,
)


def read_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    """Return ``(limit_bytes, current_bytes)`` from cgroup v2 or v1, or ``(None, None)`` if unlimited/unavailable."""
    # cgroup v2
    try:
        raw = open("/sys/fs/cgroup/memory.max").read().strip()
        if raw.isdigit():
            limit = int(raw)
            if 0 < limit < (1 << 50):
                cur = None
                try:
                    c_raw = open("/sys/fs/cgroup/memory.current").read().strip()
                    if c_raw.isdigit():
                        cur = int(c_raw)
                except OSError:
                    pass
                return limit, cur
    except OSError:
        pass
    # cgroup v1
    try:
        raw = open("/sys/fs/cgroup/memory/memory.limit_in_bytes").read().strip()
        if raw.isdigit():
            limit = int(raw)
            if 0 < limit < (1 << 50):
                cur = None
                try:
                    c_raw = open("/sys/fs/cgroup/memory/memory.usage_in_bytes").read().strip()
                    if c_raw.isdigit():
                        cur = int(c_raw)
                except OSError:
                    pass
                return limit, cur
    except OSError:
        pass
    return None, None


def bench_cache_path():
    return cache_dir() / "bench.json"


def save_bench_cache(gpu_name: str, data: dict) -> None:
    p = bench_cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(p.read_text()) if p.exists() else {}
        existing[gpu_name] = data
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, indent=2))
        os.replace(tmp, p)
    except OSError:
        pass


def load_bench_cache(gpu_name: str) -> dict | None:
    p = bench_cache_path()
    try:
        if p.exists():
            data = json.loads(p.read_text())
            if isinstance(data, dict) and gpu_name in data:
                return data[gpu_name]
    except (OSError, ValueError):
        pass
    return None


@dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_available_gb: float
    cc_major: int
    cc_minor: int
    is_consumer_geforce: bool
    # Estimated/measured bandwidths for throughput prediction
    tflops_bf16: float = 30.0
    dram_gbs: float = 256.0
    pcie_gbs: float = 13.3
    disk_gbs: float = 1.6


def detect_hardware(device: int = 0) -> HardwareProfile:
    vm = psutil.virtual_memory()
    ram_tot = vm.total / GiB
    ram_avail = vm.available / GiB
    cg_limit, cg_used = read_cgroup_memory_bytes()
    if cg_limit is not None:
        cg_tot = cg_limit / GiB
        ram_tot = min(ram_tot, cg_tot)
        if cg_used is not None:
            ram_avail = min(ram_avail, max(0.0, (cg_limit - cg_used) / GiB))
        else:
            ram_avail = min(ram_avail, ram_tot)
    if not torch.cuda.is_available():
        return HardwareProfile("CPU", 0.0, 0.0, ram_tot, ram_avail, 0, 0, False)
    props = torch.cuda.get_device_properties(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    name = props.name
    is_consumer = (props.major >= 8) and not bool(_DATACENTER_PAT.search(name))
    # Rough bandwidth/compute scaling from GPU properties, overridden by cached `ruskin bench` when present
    sm = props.multi_processor_count
    vram_gb = total_b / GiB
    tflops = max(20.0, 1.25 * sm)
    dram = 1008.0 if vram_gb >= 22 and props.major >= 9 else 936.0 if vram_gb >= 22 else 504.0 if vram_gb >= 11 else 256.0
    pcie = 24.0 if vram_gb >= 12 else 13.3
    disk = 3.5 if vram_gb >= 12 else 1.6

    cached = load_bench_cache(name)
    if cached:
        if cached.get("tflops_bf16", 0) > 0:
            tflops = float(cached["tflops_bf16"])
        if cached.get("pcie_gbs", 0) > 0:
            pcie = float(cached["pcie_gbs"])
        if cached.get("disk_gbs", 0) > 0:
            disk = float(cached["disk_gbs"])
        if "f16_ratio" in cached and props.major >= 8:
            # Prefer fp16-accumulate only when measured speedup is meaningful (>= 1.25x)
            is_consumer = float(cached["f16_ratio"]) >= 1.25

    return HardwareProfile(
        gpu_name=name,
        vram_total_gb=total_b / GiB,
        vram_free_gb=free_b / GiB,
        ram_total_gb=ram_tot,
        ram_available_gb=ram_avail,
        cc_major=props.major,
        cc_minor=props.minor,
        is_consumer_geforce=is_consumer,
        tflops_bf16=tflops,
        dram_gbs=dram,
        pcie_gbs=pcie,
        disk_gbs=disk,
    )


@dataclass(frozen=True)
class ModelFootprint:
    arch: str
    n_layers: int
    n_accesses: int
    hidden: int
    stream_dim: int
    n_experts: int
    top_k: int
    expert_dim: int
    total_bytes: int
    expert_bytes: int
    expert_shard_bytes: int
    dense_bytes: int
    head_bytes: int
    ple_bytes: int
    slot_bytes: int
    n_shards: int


def inspect_gguf(g: GGUFModel, layers: list[int] | None = None) -> ModelFootprint:
    c = g.config
    use_layers = list(range(c.n_layers)) if layers is None else list(layers)
    layer_set = set(use_layers)

    expert_bytes = 0
    expert_shards = set()
    slot_bytes = 0
    for l in use_layers:
        off = 0
        for proj in ("gate", "up", "down"):
            sl, ref = g.expert_slices(l, proj)
            expert_bytes += sl.shape[0] * sl.shape[1]
            off += sl.shape[1]
            if ref.name in g.tensor_path:
                expert_shards.add(g.tensor_path[ref.name])
        slot_bytes = max(slot_bytes, off)
    slot_bytes = (slot_bytes + 255) // 256 * 256

    expert_shard_bytes = sum(os.path.getsize(p) for p in expert_shards if os.path.exists(p))
    total_bytes = sum(os.path.getsize(p) for p in g.shards if os.path.exists(p))
    ple_bytes = int(g.tensors["per_layer_token_embd.weight"].n_bytes) if "per_layer_token_embd.weight" in g.tensors else 0
    head_bytes = int(g.tensors["output.weight"].n_bytes) if "output.weight" in g.tensors else 0

    dense_bytes = 0
    for name, t in g.tensors.items():
        if name in ("token_embd.weight", "output.weight", "per_layer_token_embd.weight"):
            continue
        if "_exps." in name:
            continue
        if name.startswith("blk."):
            try:
                l_idx = int(name.split(".")[1])
            except ValueError:
                continue
            if l_idx not in layer_set:
                continue
        dense_bytes += int(t.n_bytes)

    n_accesses = len([1 for l, _ in c.schedule() if l in layer_set])
    return ModelFootprint(
        arch=c.arch,
        n_layers=len(use_layers),
        n_accesses=n_accesses,
        hidden=c.hidden,
        stream_dim=c.stream_dim,
        n_experts=c.n_experts,
        top_k=c.top_k,
        expert_dim=c.expert_dim,
        total_bytes=total_bytes,
        expert_bytes=expert_bytes,
        expert_shard_bytes=expert_shard_bytes,
        dense_bytes=dense_bytes,
        head_bytes=head_bytes,
        ple_bytes=ple_bytes,
        slot_bytes=slot_bytes,
        n_shards=len(g.shards),
    )


@dataclass
class TrainingPlan:
    preset: str
    expert_tier: str  # "gpu" | "pinned_ram" | "page_cache" | "nvme"
    use_f16: bool
    dense_offload: bool
    opt_cpu: bool
    pin_gguf: bool
    host_cache_gb: float
    slots: int
    reserve_gb: float
    act_device: str
    act_quant: str
    recompute_mids: bool
    tokens_per_step: int
    tokens_per_micro: int
    moe_chunk: int
    ple_ram_resident: bool
    ple_cache_mb: int
    # Preset approximation knobs (all 0 / 1.0 in "exact" preset)
    bwd_topk_mass: int = 0
    fwd_topm: int = 0
    train_topk: int = 0
    sel_bp: float = 1.0
    sel_mode: str = "sample"
    prefix_cache_layer: int = 0
    # Estimates
    est_vram_gb: float = 0.0
    est_ram_gb: float = 0.0
    est_tok_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def auto_plan(
    fp: ModelFootprint,
    hw: HardwareProfile,
    *,
    preset: str = "exact",
    max_ram_gb: float = 0.0,
    max_vram_gb: float = 0.0,
    tokens_per_step: int = 0,
    rank: int = 16,
    expert_lora_k: int = 0,
) -> TrainingPlan:
    """Compute an optimal, OOM-safe training plan for ``fp`` on ``hw`` across 8 GB -> 48+ GB GPUs."""
    assert preset in ("exact", "fast", "turbo"), f"unknown preset {preset!r}"

    # 1. Preset approximation knobs
    bwd_topk_mass = 0
    fwd_topm = 0
    train_topk = 0
    sel_bp = 1.0
    sel_mode = "sample"
    prefix_cache_layer = 0

    if preset in ("fast", "turbo"):
        if fp.arch == "qwen4exp":
            bwd_topk_mass = min(64, fp.n_experts)
            fwd_topm = min(128, fp.n_experts)
            train_topk = min(6, fp.top_k)
            sel_bp = 0.5
        elif fp.arch == "inkling2_loop":
            bwd_topk_mass = min(48, fp.n_experts)
            fwd_topm = min(80, fp.n_experts)
            train_topk = min(6, fp.top_k)
        else:
            bwd_topk_mass = min(96 if fp.n_experts >= 512 else 64, fp.n_experts)
            fwd_topm = min(256 if fp.n_experts >= 512 else 128, fp.n_experts)
            if preset == "turbo":
                sel_bp = 0.5

    if preset == "turbo" and fp.arch != "inkling2_loop" and fp.n_layers >= 8:
        prefix_cache_layer = fp.n_layers // 2

    active_layers = fp.n_layers - prefix_cache_layer
    active_expert_bytes = int(fp.expert_bytes * (active_layers / max(1, fp.n_layers)))
    active_dense_bytes = int(fp.dense_bytes * (active_layers / max(1, fp.n_layers)))
    layer_expert_bytes = fp.n_experts * fp.slot_bytes

    # 2. Hardware budgets
    vram_budget = max_vram_gb if max_vram_gb > 0 else max(4.0, hw.vram_free_gb if hw.vram_free_gb > 0 else hw.vram_total_gb - 0.5)
    # Leave safe headroom for OS / desktop (75% of total RAM or 85% of currently available RAM)
    default_ram = max(8.0, min(hw.ram_total_gb * 0.78, hw.ram_available_gb * 0.88 + 2.0))
    ram_budget = max_ram_gb if max_ram_gb > 0 else default_ram

    use_f16 = hw.is_consumer_geforce
    reserve_gb = 2.0 if vram_budget <= 9.0 else 2.5 if vram_budget <= 17.0 else 3.0
    if fp.hidden >= 3072:
        reserve_gb = max(reserve_gb, 3.2)

    # 3. Dense placement & optimizer placement
    lora_params = active_layers * (12 * rank * fp.hidden + expert_lora_k * rank * (2 * fp.hidden + 3 * fp.expert_dim))
    lora_state_gb = (lora_params * 16) / GiB  # param + grad + 2 Adam moments in fp32
    head_gb = fp.head_bytes / GiB
    dense_gb = active_dense_bytes / GiB

    min_gpu_pool_gb = min(active_expert_bytes / GiB, max(1.0, 1.5 * layer_expert_bytes / GiB))
    dense_offload = (dense_gb + head_gb + lora_state_gb + reserve_gb + min_gpu_pool_gb) > vram_budget
    opt_cpu = lora_state_gb > max(0.8, 0.25 * (vram_budget - reserve_gb))

    vram_used_fixed = head_gb + (0.0 if dense_offload else dense_gb) + (lora_state_gb * 0.5 if opt_cpu else lora_state_gb)
    free_for_slots_gb = max(0.5, vram_budget - reserve_gb - vram_used_fixed)
    total_active_experts = active_layers * fp.n_experts
    max_fit_slots = int((free_for_slots_gb * GiB) // fp.slot_bytes)
    slots = max(fp.top_k * 2, min(total_active_experts, max_fit_slots))
    gpu_pool_gb = (slots * fp.slot_bytes) / GiB

    # 4. Target tokens per step, microbatch, and chunk sizes scaled to VRAM
    if tokens_per_step <= 0:
        # Larger steps amortize NVMe streaming passes
        nvme_likely = (active_expert_bytes / GiB) > (ram_budget * 0.65)
        tokens_per_step = 16384 if nvme_likely else 8192

    if vram_budget <= 10.0:
        tokens_per_micro = 2048 if fp.stream_dim >= 4096 else 4096
        moe_chunk = 8192
    elif vram_budget <= 18.0:
        tokens_per_micro = 4096
        moe_chunk = 12288
    else:
        tokens_per_micro = 8192
        moe_chunk = 16384

    # 5. Activation placement & compression
    act_bf16_gb = (2 * active_layers * fp.stream_dim * 2 * tokens_per_step * 1.15) / GiB
    act_int4_gb = (active_layers * fp.stream_dim * 0.54 * tokens_per_step * 1.15) / GiB
    act_fp8_gb = (active_layers * fp.stream_dim * 1.005 * tokens_per_step * 1.15) / GiB

    spare_vram_gb = vram_budget - reserve_gb - vram_used_fixed - gpu_pool_gb
    if slots >= total_active_experts and spare_vram_gb >= act_bf16_gb + 1.0:
        act_device, act_quant, recompute_mids = "cuda", "bf16", False
        act_ram_gb = 0.0
    else:
        act_device = "cpu"
        # Pick the lightest compression that leaves ample RAM for experts
        rem_for_experts_if_bf16 = ram_budget - (dense_gb if dense_offload else 0.0) - act_bf16_gb - 3.0
        if rem_for_experts_if_bf16 >= (active_expert_bytes / GiB) + 4.0:
            act_quant, recompute_mids = "bf16", False
            act_ram_gb = act_bf16_gb
        elif fp.stream_dim % 64 == 0 and (fp.stream_dim >= 4096 or ram_budget <= 28.0 or (hw.cc_major, hw.cc_minor) < (8, 9)):
            act_quant, recompute_mids = "int4", True
            act_ram_gb = act_int4_gb
        elif (hw.cc_major, hw.cc_minor) >= (8, 9):
            act_quant, recompute_mids = "fp8", True
            act_ram_gb = act_fp8_gb
        else:
            # Ampere (sm_80/86) lacks native fp8e4nv conversion in Triton; keep bf16 when int4 alignment doesn't match
            act_quant, recompute_mids = "bf16", True
            act_ram_gb = act_bf16_gb * 0.5

    # 6. Expert memory tier (GPU resident vs pinned RAM vs page cache vs NVMe HostTier)
    base_ram_gb = 2.5 + act_ram_gb + (dense_gb if dense_offload else 0.0) + (lora_state_gb * 0.5 if opt_cpu else 0.0)
    avail_expert_ram_gb = max(0.0, ram_budget - base_ram_gb)

    pin_gguf = False
    host_cache_gb = 0.0
    if slots >= total_active_experts:
        expert_tier = "gpu"
    elif (fp.expert_shard_bytes / GiB) <= avail_expert_ram_gb - 2.0 and fp.expert_shard_bytes > 0:
        expert_tier = "pinned_ram"
        pin_gguf = True
    elif (active_expert_bytes / GiB) <= avail_expert_ram_gb + 1.5:
        expert_tier = "page_cache"
    else:
        expert_tier = "nvme"
        host_cache_gb = round(max(2.0, min(active_expert_bytes / GB, avail_expert_ram_gb * 0.85)), 1)

    # 7. Qwen4 PLE table placement
    ple_gb = fp.ple_bytes / GiB
    ple_ram_resident = False
    ple_cache_mb = 192
    if ple_gb > 0 and prefix_cache_layer == 0:
        ram_after_experts = avail_expert_ram_gb - (
            fp.expert_shard_bytes / GiB if pin_gguf else active_expert_bytes / GiB if expert_tier == "page_cache" else host_cache_gb
        )
        if ram_after_experts >= ple_gb + 3.0:
            ple_ram_resident = True
            ple_cache_mb = 0
        elif ram_after_experts >= 4.0:
            ple_cache_mb = 1024
        elif ram_after_experts >= 2.0:
            ple_cache_mb = 512
        else:
            ple_cache_mb = 192

    est_vram_gb = round(vram_used_fixed + gpu_pool_gb + reserve_gb * 0.65, 2)
    est_ram_gb = round(
        base_ram_gb
        + (fp.expert_shard_bytes / GiB if pin_gguf else host_cache_gb if expert_tier == "nvme" else 0.0)
        + (ple_gb if ple_ram_resident else ple_cache_mb / 1024.0 if ple_gb > 0 else 0.0),
        2,
    )

    # 8. Analytical throughput estimate (calibrated against RTX 4060 Laptop measurements)
    est_tok_s = _estimate_tok_s(fp, hw, active_layers, slots, expert_tier, host_cache_gb, tokens_per_step,
                                use_f16, bwd_topk_mass, fwd_topm, train_topk, sel_bp)

    return TrainingPlan(
        preset=preset,
        expert_tier=expert_tier,
        use_f16=use_f16,
        dense_offload=dense_offload,
        opt_cpu=opt_cpu,
        pin_gguf=pin_gguf,
        host_cache_gb=host_cache_gb,
        slots=slots,
        reserve_gb=reserve_gb,
        act_device=act_device,
        act_quant=act_quant,
        recompute_mids=recompute_mids,
        tokens_per_step=tokens_per_step,
        tokens_per_micro=tokens_per_micro,
        moe_chunk=moe_chunk,
        ple_ram_resident=ple_ram_resident,
        ple_cache_mb=ple_cache_mb,
        bwd_topk_mass=bwd_topk_mass,
        fwd_topm=fwd_topm,
        train_topk=train_topk,
        sel_bp=sel_bp,
        sel_mode=sel_mode,
        prefix_cache_layer=prefix_cache_layer,
        est_vram_gb=est_vram_gb,
        est_ram_gb=est_ram_gb,
        est_tok_s=est_tok_s,
    )


def _estimate_tok_s(fp: ModelFootprint, hw: HardwareProfile, active_layers: int, slots: int, expert_tier: str,
                    host_cache_gb: float, T: int, use_f16: bool, bwd_topk_mass: int, fwd_topm: int,
                    train_topk: int, sel_bp: float) -> float:
    k_eff = train_topk if (0 < train_topk < fp.top_k) else fp.top_k
    active_accesses = int(fp.n_accesses * (active_layers / max(1, fp.n_layers)))
    # Active FLOPs per token: 2 * active_params * (1 fwd + 2 bwd * sel_bp)
    active_params_per_access = 3 * fp.hidden * fp.expert_dim * k_eff + 4 * fp.hidden * fp.hidden
    eff_tflops = hw.tflops_bf16 * (1.7 if use_f16 else 1.0)
    flops_fwd = 2.0 * active_accesses * active_params_per_access * T
    flops_bwd = 4.0 * active_accesses * active_params_per_access * T * sel_bp
    gpu_fwd = flops_fwd / (eff_tflops * 0.55 * 1e12) + 0.00025 * active_accesses * fp.n_experts
    gpu_bwd = flops_bwd / (eff_tflops * 0.55 * 1e12) + 0.00035 * active_accesses * (bwd_topk_mass or fp.n_experts)

    # Traffic per phase
    exp_bytes_active = fp.expert_bytes * (active_layers / max(1, fp.n_layers)) * (fp.n_accesses / max(1, fp.n_layers))
    fwd_frac = (fwd_topm / fp.n_experts) if fwd_topm > 0 else 1.0
    bwd_frac = (bwd_topk_mass / fp.n_experts) if bwd_topk_mass > 0 else 1.0
    if expert_tier == "gpu":
        pcie_fwd = pcie_bwd = disk_fwd = disk_bwd = 0.0
    else:
        pcie_fwd = (exp_bytes_active * fwd_frac) / (hw.pcie_gbs * GB)
        pcie_bwd = (exp_bytes_active * bwd_frac) / (hw.pcie_gbs * GB)
        if expert_tier == "nvme":
            miss_fwd = max(0.0, exp_bytes_active * fwd_frac - host_cache_gb * GB - slots * fp.slot_bytes)
            miss_bwd = max(0.0, exp_bytes_active * bwd_frac - host_cache_gb * GB - slots * fp.slot_bytes)
            disk_fwd = miss_fwd / (hw.disk_gbs * GB)
            disk_bwd = miss_bwd / (hw.disk_gbs * GB)
        else:
            disk_fwd = disk_bwd = 0.0

    step_s = max(gpu_fwd, pcie_fwd, disk_fwd) + max(gpu_bwd, pcie_bwd, disk_bwd) + 0.35
    return round(T / max(0.05, step_s), 1)


def estimate_run(fp: ModelFootprint, plan: TrainingPlan, total_steps: int, tokens_per_step: float) -> tuple[float, float]:
    """Return ``(est_seconds, est_disk_read_gb)`` for a training run."""
    total_tokens = max(1.0, total_steps * tokens_per_step)
    est_s = total_tokens / max(1.0, plan.est_tok_s)
    if plan.expert_tier != "nvme":
        return est_s, 0.0
    active_layers = fp.n_layers - plan.prefix_cache_layer
    exp_bytes_active = fp.expert_bytes * (active_layers / max(1, fp.n_layers)) * (fp.n_accesses / max(1, fp.n_layers))
    fwd_frac = (plan.fwd_topm / fp.n_experts) if plan.fwd_topm > 0 else 1.0
    bwd_frac = (plan.bwd_topk_mass / fp.n_experts) if plan.bwd_topk_mass > 0 else 1.0
    miss_fwd = max(0.0, exp_bytes_active * fwd_frac - plan.host_cache_gb * GB - plan.slots * fp.slot_bytes)
    miss_bwd = max(0.0, exp_bytes_active * bwd_frac - plan.host_cache_gb * GB - plan.slots * fp.slot_bytes)
    disk_gb = total_steps * (miss_fwd + miss_bwd) / GB
    return est_s, disk_gb


def format_duration(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def format_plan(fp: ModelFootprint, hw: HardwareProfile, plan: TrainingPlan) -> str:
    lines = [
        f"Hardware : {hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, "
        f"{hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB RAM, cc {hw.cc_major}.{hw.cc_minor})",
        f"Model    : arch={fp.arch}, {fp.n_layers} layers ({fp.n_accesses} accesses), hidden={fp.hidden} "
        f"(stream={fp.stream_dim}), {fp.n_experts} experts top-{fp.top_k}",
        f"Footprint: total={fp.total_bytes / GiB:.2f} GiB | experts={fp.expert_bytes / GiB:.2f} GiB | "
        f"dense={fp.dense_bytes / GiB:.2f} GiB | head={fp.head_bytes / GiB:.2f} GiB"
        + (f" | PLE={fp.ple_bytes / GiB:.2f} GiB" if fp.ple_bytes else ""),
        f"Plan [{plan.preset}]: tier={plan.expert_tier} | slots={plan.slots} ({plan.slots * fp.slot_bytes / GiB:.2f} GiB) | "
        f"dense_offload={plan.dense_offload} | f16={plan.use_f16} | opt_cpu={plan.opt_cpu}",
        f"  Memory : est VRAM ~{plan.est_vram_gb:.1f} GiB | est RAM ~{plan.est_ram_gb:.1f} GiB | "
        f"act={plan.act_device}:{plan.act_quant} (recompute_mids={plan.recompute_mids})"
        + (f" | host_cache={plan.host_cache_gb:.1f} GB" if plan.host_cache_gb else "")
        + (" | pin_gguf=True" if plan.pin_gguf else "")
        + (f" | PLE={'RAM' if plan.ple_ram_resident else f'{plan.ple_cache_mb}MB-cache'}" if fp.ple_bytes else ""),
        f"  Step   : target ~{plan.tokens_per_step} tok/step (micro={plan.tokens_per_micro}, moe_chunk={plan.moe_chunk})"
        + (f" | prefix_cache=L{plan.prefix_cache_layer}" if plan.prefix_cache_layer else "")
        + (f" | bwd_topk={plan.bwd_topk_mass} fwd_topm={plan.fwd_topm} train_topk={plan.train_topk} sel_bp={plan.sel_bp}"
           if plan.preset != "exact" else ""),
        f"  Est    : ~{plan.est_tok_s:.0f} tok/s (hardware-scaled analytical estimate)",
    ]
    return "\n".join(lines)
