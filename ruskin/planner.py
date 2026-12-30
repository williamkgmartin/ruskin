"""Hardware auto-planner and first-principles max-plus pipeline cost model for ruskin.

Inspects any local GGUF together with live GPU VRAM, system/cgroup RAM, cached ``ruskin bench``
hardware primitives, and GPU architecture. Evaluates candidate OOM-safe memory/execution plans
through a discrete-event max-plus pipeline simulator (GPU compute/VRAM roofline + 2-level LRU
cache residency + PCIe H2D/D2H + NVMe disk streaming) and selects the highest-throughput plan
across 8 GB laptops -> 24 GB L4/4090 -> 80+ GB A100/H100/B200 systems.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, replace

import psutil
import torch

from ._env import cache_dir, env_float, read_cgroup_memory_bytes, resolve_preset
from .gguf_file import GGUFModel
from .precision import choose_f16
from .runtime.streaming import split_host_slots

GiB = 1 << 30
# Every byte quantity here is GiB and every rate GiB/s, including the bench.json rates (bench_version >= 4).
# The fallback spec table below is in vendor GB/s (decimal); _lookup_gpu_fallback converts it.
GB_PER_GIB = 1e9 / GiB
BENCH_VERSION = 4  # 4: rates stored in GiB/s (3 and older: GB/s)

# Datacenter GPUs where BF16 with FP32 accumulate runs at full FP16 tensor-core throughput
# (sm_80 A100/A30, sm_90 H100/H200, sm_100 B100/B200). Ada (L4/L40/L40S/RTX 40xx), sm_86, and sm_120 are 2:1.
_DATACENTER_PAT = re.compile(
    r"\b(A100|A800|A30|H100|H200|H800|B100|B200|GB200|GH200)\b",
    re.IGNORECASE,
)

# Known GPU fallback specs: (regex, tflops_bf16, tflops_f16, dram_gbs, pcie_gbs, full_rate_fp32_acc)
# Overridden automatically whenever `ruskin bench` measurements exist in bench.json.
_GPU_SPEC_TABLE: tuple[tuple[re.Pattern[str], float, float, float, float, bool], ...] = (
    # Hopper / Blackwell datacenter (full-rate BF16 with FP32 accumulate)
    (re.compile(r"\b(B200|GB200)\b", re.I), 2250.0, 2250.0, 7200.0, 56.0, True),
    (re.compile(r"\bB100\b", re.I), 1750.0, 1750.0, 6500.0, 56.0, True),
    (re.compile(r"\bH200\b", re.I), 989.0, 989.0, 4200.0, 50.0, True),
    (re.compile(r"\b(H100|H800|GH200)\b", re.I), 989.0, 989.0, 3000.0, 50.0, True),
    # Ampere datacenter (sm_80, full-rate BF16 with FP32 accumulate)
    (re.compile(r"\b(A100|A800)\b", re.I), 312.0, 312.0, 1700.0, 25.0, True),
    (re.compile(r"\bA30\b", re.I), 165.0, 165.0, 820.0, 24.0, True),
    # Ada Lovelace datacenter / workstation (sm_89: FP16-acc is 2x FP32-acc!)
    (re.compile(r"\bL40S\b", re.I), 181.0, 362.0, 760.0, 24.0, False),
    (re.compile(r"\bL40\b", re.I), 91.0, 181.0, 760.0, 24.0, False),
    # NVIDIA L4 is 72W power-limited: BF16 (~72 TFLOPS) is within 1.14x of FP16-acc (~82 TFLOPS) -> auto_f16=False.
    (re.compile(r"\bL4\b", re.I), 71.9, 81.7, 230.0, 12.25, True),
    (re.compile(r"\bRTX\s+6000\s+Ada\b", re.I), 181.0, 362.0, 840.0, 24.0, False),
    (re.compile(r"\bRTX\s+5000\s+Ada\b", re.I), 130.0, 260.0, 500.0, 24.0, False),
    (re.compile(r"\bRTX\s+4000\s+Ada\b", re.I), 63.0, 126.0, 320.0, 24.0, False),
    # Ampere workstation / cloud (sm_86: FP16-acc is 2x FP32-acc)
    (re.compile(r"\b(A40|RTX\s+A6000)\b", re.I), 75.0, 150.0, 620.0, 24.0, False),
    (re.compile(r"\b(A10G?|RTX\s+A5000)\b", re.I), 62.0, 125.0, 540.0, 22.0, False),
    (re.compile(r"\bRTX\s+A4000\b", re.I), 38.0, 76.0, 400.0, 22.0, False),
    # Blackwell workstation / consumer (sm_120: FP16-acc is 2x FP32-acc)
    (re.compile(r"\bRTX\s+PRO\s+6000\b", re.I), 250.0, 500.0, 1600.0, 48.0, False),
    (re.compile(r"\bRTX\s+5090\b", re.I), 210.0, 419.0, 1600.0, 48.0, False),
    (re.compile(r"\bRTX\s+5080\b", re.I), 112.0, 225.0, 860.0, 40.0, False),
    (re.compile(r"\bRTX\s+5070\s*Ti\b", re.I), 88.0, 176.0, 800.0, 32.0, False),
    # GeForce RTX 40xx (sm_89)
    (re.compile(r"\bRTX\s+4090\b", re.I), 165.0, 330.0, 910.0, 24.0, False),
    (re.compile(r"\bRTX\s+4080\b", re.I), 97.0, 195.0, 650.0, 24.0, False),
    (re.compile(r"\bRTX\s+4070\s*Ti\b", re.I), 80.0, 160.0, 580.0, 24.0, False),
    (re.compile(r"\bRTX\s+4070\b", re.I), 58.0, 116.0, 450.0, 22.0, False),
    (re.compile(r"\bRTX\s+4060.*Laptop\b", re.I), 30.0, 56.0, 226.0, 13.3, False),
    (re.compile(r"\bRTX\s+4060\b", re.I), 44.0, 88.0, 250.0, 13.3, False),
    # GeForce RTX 30xx (sm_86)
    (re.compile(r"\bRTX\s+3090\b", re.I), 71.0, 142.0, 840.0, 22.0, False),
    (re.compile(r"\bRTX\s+3080\b", re.I), 60.0, 119.0, 680.0, 22.0, False),
    (re.compile(r"\bRTX\s+3060\b", re.I), 25.0, 51.0, 320.0, 13.3, False),
    # Turing datacenter / GeForce RTX 20xx (sm_75: FP16 only, no native BF16)
    # Tesla T4 is 70W power-limited: FP16-fp32acc (~36 TFLOPS) matches FP16-acc (~36 TFLOPS) -> no rowscale needed.
    (re.compile(r"\b(Tesla\s+)?T4\b", re.I), 36.0, 36.0, 245.0, 12.2, True),
    (re.compile(r"\bRTX\s+2080\s*Ti\b", re.I), 53.8, 107.6, 540.0, 12.0, False),
    (re.compile(r"\bRTX\s+2080\b", re.I), 40.3, 80.6, 400.0, 12.0, False),
)


# read_cgroup_memory_bytes is imported from ._env and re-exported here for callers.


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


def bench_rates_gib(cached: dict | None) -> dict | None:
    """A bench.json entry with every ``*_gbs`` rate in GiB/s: entries before bench_version 4 stored GB/s."""
    if not cached or int(cached.get("bench_version", 1)) >= BENCH_VERSION:
        return cached
    return {k: (float(v) * GB_PER_GIB if k.endswith("_gbs") and isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in cached.items()}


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
    is_consumer_geforce: bool  # True when FP16-accumulate tensor cores beat BF16/FP32-acc (>=1.25x)
    # Measured (via `ruskin bench`) or architecture-derived physical primitives
    tflops_bf16: float = 30.0
    dram_gbs: float = 210.0  # GiB/s
    pcie_gbs: float = 12.4  # GiB/s
    disk_gbs: float = 1.5  # GiB/s
    tflops_f16: float = 0.0        # 0.0 -> derived from is_consumer_geforce ? 1.85*tflops_bf16 : tflops_bf16
    page_copy_gbs: float = 0.0     # Effective page_cache CPU->ring->H2D throughput (0.0 -> derived)
    launch_us: float = 16.0        # Measured per-kernel Python+CUDA dispatch latency (us)
    disk_odirect_ok: bool = True
    cpu_count: int = 8             # Logical CPU cores (low <=4 vCPU cloud VMs contend on HostTier + dispatch)
    bench_measured: bool = False   # True when primitives came from cached `ruskin bench` measurements
    disk_iops: float = 0.0         # Scattered 4 KiB reads/s (0.0 -> derived from disk_gbs)
    disk_measured: bool = False    # True when the disk rates were read off the model's own files (disk_probe)

    @property
    def effective_tflops_f16(self) -> float:
        if self.tflops_f16 > 0:
            return self.tflops_f16
        return self.tflops_bf16 * (1.85 if self.is_consumer_geforce else 1.0)

    @property
    def effective_page_copy_gbs(self) -> float:
        if self.page_copy_gbs > 0:
            return self.page_copy_gbs
        # Unpinned page_cache staging runs through Python ring copy (~35-45% of pinned PCIe on typical hosts)
        return min(self.pcie_gbs * 0.75, max(3.5, self.pcie_gbs * 0.35))


def _lookup_gpu_fallback(name: str, cc_major: int, cc_minor: int, sm: int, vram_gb: float):
    for pat, bf16_tf, f16_tf, dram, pcie, full_rate in _GPU_SPEC_TABLE:
        if pat.search(name):
            return bf16_tf, f16_tf, dram * GB_PER_GIB, pcie * GB_PER_GIB, (not full_rate)
    # Architecture rule: only sm_80 (A100/A30), sm_90 (H100/H200), sm_100 (B100/B200) have full-rate FP32-acc.
    # sm_86 (RTX 30xx/A10/A40), sm_89 (RTX 40xx/L4/L40), sm_120 (RTX 50xx) run FP16-acc at 2x FP32-acc.
    full_rate = (cc_major, cc_minor) in ((8, 0), (9, 0), (10, 0))
    tflops_bf16 = max(20.0, 1.15 * sm)
    tflops_f16 = tflops_bf16 if full_rate else tflops_bf16 * 1.85
    dram = 1500.0 if (vram_gb >= 38 and full_rate) else 800.0 if vram_gb >= 22 else 450.0 if vram_gb >= 11 else 226.0
    pcie = 24.0 if vram_gb >= 12 else 13.3
    return tflops_bf16, tflops_f16, dram * GB_PER_GIB, pcie * GB_PER_GIB, (not full_rate)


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
    from .doctor import cuda_available_quiet

    cuda_ok, _ = cuda_available_quiet()
    if not cuda_ok:
        return HardwareProfile("CPU", 0.0, 0.0, ram_tot, ram_avail, 0, 0, False)
    count = torch.cuda.device_count()
    if device < 0 or device >= count:
        raise RuntimeError(f"Requested CUDA device {device}, but only {count} CUDA device(s) are visible.")
    props = torch.cuda.get_device_properties(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    name = props.name
    sm = props.multi_processor_count
    vram_gb = total_b / GiB
    tflops_bf16, tflops_f16, dram, pcie, prefer_f16 = _lookup_gpu_fallback(name, props.major, props.minor, sm, vram_gb)
    disk = 1.5  # GiB/s
    page_copy = 0.0
    launch_us = 16.0
    disk_odirect_ok = True

    cached = load_bench_cache(name)
    cached = bench_rates_gib(cached)
    if cached:
        if cached.get("tflops_bf16", 0) > 0:
            tflops_bf16 = float(cached["tflops_bf16"])
        if cached.get("tflops_f16", 0) > 0:
            tflops_f16 = float(cached["tflops_f16"])
        if cached.get("dram_gbs", 0) > 0:
            dram = float(cached["dram_gbs"])
        if cached.get("pcie_gbs", 0) > 0:
            pcie = float(cached["pcie_gbs"])
        if cached.get("page_copy_gbs", 0) > 0:
            page_copy = float(cached["page_copy_gbs"])
        if cached.get("launch_us", 0) > 0:
            launch_us = float(cached["launch_us"])
        if cached.get("disk_gbs", 0) > 0:
            # Older bench.json entries (without bench_version >= 2) wrote all-zeros which could overreport on WSL2/cloud.
            if int(cached.get("bench_version", 1)) >= 2:
                disk = float(cached["disk_gbs"])
                disk_odirect_ok = bool(cached.get("disk_odirect_ok", True))
            else:
                disk = min(float(cached["disk_gbs"]), 2.5)
        if "f16_ratio" in cached and (props.major, props.minor) >= (7, 5):
            prefer_f16 = float(cached["f16_ratio"]) >= 1.25

    return HardwareProfile(
        gpu_name=name,
        vram_total_gb=total_b / GiB,
        vram_free_gb=free_b / GiB,
        ram_total_gb=ram_tot,
        ram_available_gb=ram_avail,
        cc_major=props.major,
        cc_minor=props.minor,
        is_consumer_geforce=prefer_f16,
        tflops_bf16=tflops_bf16,
        dram_gbs=dram,
        pcie_gbs=pcie,
        disk_gbs=disk,
        tflops_f16=tflops_f16,
        page_copy_gbs=page_copy,
        launch_us=launch_us,
        disk_odirect_ok=disk_odirect_ok,
        cpu_count=os.cpu_count() or 4,
        bench_measured=bool(cached),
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
    # Detailed architectural dimensions for first-principles modeling (safe defaults for callers/tests)
    vocab: int = 0
    shared_dim: int = 0
    n_linear_layers: int = -1
    n_full_layers: int = -1
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    n_k_heads: int = 0
    n_v_heads: int = 0
    k_head_dim: int = 0
    v_head_dim: int = 0
    expert_qtype: int = 0
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 1


def inspect_gguf(g: GGUFModel, layers: list[int] | None = None) -> ModelFootprint:
    c = g.config
    use_layers = list(range(c.n_layers)) if layers is None else list(layers)
    layer_set = set(use_layers)

    expert_bytes = 0
    expert_shards = set()
    slot_bytes = 0
    expert_qtype = 0
    for l in use_layers:
        off = 0
        for proj in ("gate", "up", "down"):
            sl, ref = g.expert_slices(l, proj)
            expert_bytes += sl.shape[0] * sl.shape[1]
            off += sl.shape[1]
            if not expert_qtype:
                expert_qtype = int(ref.qtype)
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
    ltypes = [c.layer_types[l] for l in use_layers if l < len(c.layer_types)]
    n_lin = sum(1 for lt in ltypes if lt == "linear")
    n_full = len(ltypes) - n_lin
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
        vocab=c.unpadded_vocab or c.vocab,
        shared_dim=c.shared_dim,
        n_linear_layers=n_lin,
        n_full_layers=n_full,
        n_heads=c.n_heads,
        n_kv_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        n_k_heads=c.n_k_heads,
        n_v_heads=c.n_v_heads,
        k_head_dim=c.k_head_dim,
        v_head_dim=c.v_head_dim,
        expert_qtype=expert_qtype,
        loop_start=c.loop_start if c.is_looped else 0,
        loop_end=c.loop_end if c.is_looped else 0,
        loop_count=c.loop_count if c.is_looped else 1,
    )


@dataclass(frozen=True)
class StepEstimate:
    """Breakdown from the discrete-event max-plus pipeline simulator (steady-state step)."""
    step_s: float
    tok_s: float
    t_fwd: float
    t_head: float
    t_bwd: float
    t_opt: float
    h2d_gb: float
    disk_gb: float
    bottleneck: str  # "gpu" | "pcie" | "page_cache" | "nvme" | "ple_disk"


@dataclass
class TrainingPlan:
    preset: str
    expert_tier: str  # "gpu" | "pinned_ram" | "split" | "page_cache" | "nvme"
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
    # Preset approximation knobs (all 0 / 1.0 in "standard" preset)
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
    est_disk_gb_per_step: float = 0.0
    bottleneck: str = "gpu"
    # RAM fit: the budget planned against, and the RAM the step's stashed activations take (they scale with
    # tokens_per_step: a step runs layer-major over all its tokens so each expert streams once)
    ram_budget_gb: float = 0.0
    est_act_ram_gb: float = 0.0
    # Reclaimable OS page cache (non-zero in page_cache tier where experts live in Linux file cache, not pinned anon RAM)
    est_page_cache_gb: float = 0.0
    # Precision decision (fast/turbo on consumer GPUs): simulated FP16-acc speedup s and measured token
    # multiplier k (0.0 = no `ruskin precision-probe` result, so BF16 is kept). FP16-acc iff s > margin * k.
    f16_speedup: float = 0.0
    f16_k: float = 0.0

    def ram_overcommit_gb(self) -> float:
        return max(0.0, self.est_ram_gb - self.ram_budget_gb) if self.ram_budget_gb > 0 else 0.0

    def max_fitting_tokens_per_step(self) -> int:
        """Tokens per step that would bring est_ram_gb within ram_budget_gb (activations scale linearly), 0 = none."""
        if self.est_act_ram_gb <= 0 or self.ram_budget_gb <= 0:
            return 0
        room = self.ram_budget_gb - (self.est_ram_gb - self.est_act_ram_gb)
        return max(0, int(self.tokens_per_step * room / self.est_act_ram_gb) // 1024 * 1024)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------- Physics / Max-Plus Pipeline Model

def _resolved_arch_dims(fp: ModelFootprint) -> dict:
    """Fill architectural dimensions from ``fp`` (with safe inferences when constructed synthetically in tests)."""
    H = fp.hidden
    has_gdn = fp.arch in ("qwen4exp", "qwen35moe", "qwen3next")
    if fp.n_linear_layers >= 0 and fp.n_full_layers >= 0:
        n_lin, n_full = fp.n_linear_layers, fp.n_full_layers
    elif has_gdn:
        n_full = max(1, fp.n_layers // 4)
        n_lin = fp.n_layers - n_full
    else:
        n_lin, n_full = 0, fp.n_layers

    vocab = fp.vocab or (248320 if H >= 4096 else 151936)
    shared_dim = fp.shared_dim if fp.shared_dim > 0 else (fp.expert_dim if has_gdn else 0)
    head_dim = fp.head_dim or (256 if has_gdn else 128)
    n_heads = fp.n_heads or max(8, (H * 2) // max(1, head_dim))
    n_kv_heads = fp.n_kv_heads or max(2, n_heads // 4)
    k_hd = fp.k_head_dim or 128
    v_hd = fp.v_head_dim or 128
    n_k_heads = fp.n_k_heads or (16 if has_gdn else 0)
    n_v_heads = fp.n_v_heads or ((H // 64) if has_gdn else 0)

    # Infer expert quant type from average bytes per parameter if not supplied
    qtype = fp.expert_qtype
    if not qtype and fp.slot_bytes > 0 and H > 0 and fp.expert_dim > 0:
        bpp = fp.slot_bytes / max(1.0, 3.0 * H * fp.expert_dim)
        if bpp <= 0.48:
            qtype = 21  # IQ3_S / IQ2_* class
        else:
            qtype = 23  # IQ4_XS / Q4_K class

    loop_start = fp.loop_start
    loop_end = fp.loop_end
    loop_count = fp.loop_count
    if fp.arch == "inkling2_loop" and loop_count <= 1 and fp.n_accesses > fp.n_layers:
        # Infer Inkling 2 Mini default loop (10-layer body x3 -> +20 accesses)
        extra = fp.n_accesses - fp.n_layers
        loop_count = 3
        body = max(1, extra // (loop_count - 1))
        loop_start = min(11, max(0, fp.n_layers - body))
        loop_end = min(fp.n_layers, loop_start + body)

    return {
        "vocab": vocab,
        "shared_dim": shared_dim,
        "n_lin": n_lin,
        "n_full": n_full,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "k_hd": k_hd,
        "v_hd": v_hd,
        "n_k_heads": n_k_heads,
        "n_v_heads": n_v_heads,
        "qtype": qtype,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "loop_count": loop_count,
    }


def _hc_y_ram_gb(fp: ModelFootprint, T: int) -> float:
    """Host RAM for Qwen4's straight-through MoE outputs: every layer keeps y [T, hidden] bf16 for its backward
    (qwen4.py ``_hc_y``), whatever the activation device. It goes in the step's pinned arena with the activations."""
    return (fp.n_accesses * fp.hidden * 2.0 * T * 1.15) / GiB if fp.arch == "qwen4exp" else 0.0


def _dequant_bw_eff(qtype: int) -> float:
    """Measured fraction of peak VRAM copy bandwidth achieved by Triton GGML dequantization."""
    if qtype in (0, 1, 30):  # F32, F16, BF16 passthrough
        return 1.0
    if qtype in (8, 12, 13, 14, 23):  # Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
        return 0.89
    return 0.79  # LUT/grid-heavy IQ2_*, IQ3_*, IQ4_NL, MXFP4, NVFP4


def _roofline(flops: float, nbytes: float, tflops: float, dram_gbs: float) -> float:
    return max(flops / max(1e9, tflops * 1e12), nbytes / max(1e9, dram_gbs * GiB))


def _layer_gpu_times(
    fp: ModelFootprint,
    dims: dict,
    hw: HardwareProfile,
    T: int,
    use_f16: bool,
    k_eff: int,
    e_act: float,
    is_linear: bool,
    phase: str,
    recompute_mids: bool,
    dense_offload: bool,
    act_quant: str,
    act_device: str,
    n_micros: int,
    has_ple: bool,
    ple_ram_resident: bool,
    ple_cache_mb: int,
    mean_seq_len: int = 512,
) -> tuple[float, float, float]:
    """First-principles per-layer compute + VRAM roofline returning ``(t_dense, t_moe, t_ple)`` in seconds."""
    H = fp.hidden
    I = fp.expert_dim
    S_dim = fp.stream_dim
    B_v = max(1e9, hw.dram_gbs * GiB)
    F_bf = max(1.0, hw.tflops_bf16)
    F_eff = max(1.0, hw.effective_tflops_f16 if use_f16 else hw.tflops_bf16)
    # Low-vCPU cloud VMs (e.g., 2-vCPU Colab T4) exhibit higher Python dispatch latency per kernel
    vcpu_tau_mult = 1.6 if hw.cpu_count <= 2 else (1.2 if hw.cpu_count <= 4 else 1.0)
    tau = max(1.0, hw.launch_us) * 1e-6 * vcpu_tau_mult
    is_bwd = (phase == "bwd")

    # 1. Token Mixer (1x forward time) + layer norms (in_norm, post_norm)
    dense_layer_b = fp.dense_bytes / max(1, fp.n_layers)
    # DenseOffload disables DEQ_CACHE so frozen dense matrices dequantize per microbatch
    deq_mult = float(n_micros) if dense_offload else 1.0
    t_dense_deq = deq_mult * (dense_layer_b * 3.5) / (0.88 * B_v)
    t_norms_fwd = (16.0 * T * H) / B_v + n_micros * 4.0 * tau

    if is_linear and dims["n_v_heads"] > 0:
        D_k = dims["n_k_heads"] * dims["k_hd"]
        D_v = dims["n_v_heads"] * dims["v_hd"]
        D_qkv = 2 * D_k + D_v
        D_qkvz = D_qkv + D_v
        t_qkvz = _roofline(2.0 * T * H * D_qkvz, 2.0 * (T * H + H * D_qkvz + T * D_qkvz), F_eff * 0.92, hw.dram_gbs)
        t_out = _roofline(2.0 * T * D_v * H, 2.0 * (T * D_v + D_v * H + T * H), F_eff * 0.92, hw.dram_gbs)
        rs_bytes = T * (H + D_qkvz + D_v + H) * (4.0 if use_f16 else 1.5)
        t_conv_norm = T * (D_qkv * 8.0 + D_v * 8.0) / B_v
        # chunk_gated_delta_rule core (C=64)
        C = 64
        dk, dv, nv = dims["k_hd"], dims["v_hd"], dims["n_v_heads"]
        gdn_flops = T * nv * (4.0 * dk * dv + 4.0 * C * (dk + dv))
        gdn_bytes = T * nv * (6.0 * dk + 6.0 * dv + 2.0 * dk * dv / C) * 2.0
        if hw.cc_major < 8:
            # Turing (sm_75, 64 KiB smem) falls back from fused fla to pure-PyTorch FP32 chunked WY GDN
            # (~0.25x FP16-TC FLOPS on FP32 cores, 2x FP32 memory bytes, plus per-chunk launch overhead).
            n_chunks_gdn = max(1.0, (T / max(1, n_micros)) / C) * n_micros
            t_gdn_core = 4.5 * _roofline(gdn_flops, gdn_bytes * 2.0, F_bf * 0.25, hw.dram_gbs) + n_chunks_gdn * 26.0 * tau
        else:
            t_gdn_core = 1.33 * _roofline(gdn_flops, gdn_bytes, F_bf, hw.dram_gbs)
        t_mix_fwd = t_qkvz + t_out + rs_bytes / B_v + t_conv_norm + t_gdn_core + t_dense_deq + t_norms_fwd + n_micros * 16.0 * tau
    else:
        D_q = dims["n_heads"] * dims["head_dim"]
        D_kv = dims["n_kv_heads"] * dims["head_dim"]
        q_mult = 2.0 if fp.arch in ("qwen4exp", "qwen35moe", "qwen3next") else 1.0
        proj_flops = 2.0 * T * H * (q_mult * D_q + 2.0 * D_kv + D_q)
        proj_bytes = 2.0 * (T * H * 4.0 + H * (q_mult * D_q + 2 * D_kv + D_q) + T * (q_mult * D_q + 2 * D_kv + D_q))
        t_proj = _roofline(proj_flops, proj_bytes, F_eff * 0.92, hw.dram_gbs)
        rs_bytes = T * (H * 2.0 + q_mult * D_q + 2.0 * D_kv + D_q) * (4.0 if use_f16 else 1.5)
        sdpa_flops = 2.0 * T * mean_seq_len * dims["n_heads"] * dims["head_dim"]
        sdpa_bytes = 12.0 * T * dims["n_heads"] * dims["head_dim"]
        # Inkling 2 uses explicit tiled FP32 einsum + relative-bias table gather instead of FlashAttention SDPA,
        # plus per-pass MessageGate & block-attention residual gathers across 48 looped accesses.
        sdpa_mult = (8.0 if hw.cc_major < 8 else 6.5) if fp.arch == "inkling2_loop" else 1.4
        t_sdpa = sdpa_mult * _roofline(sdpa_flops, sdpa_bytes, F_bf * (0.20 if fp.arch == "inkling2_loop" else 1.0), hw.dram_gbs)
        t_mix_fwd = t_proj + rs_bytes / B_v + t_sdpa + t_dense_deq + t_norms_fwd + n_micros * (28.0 if fp.arch == "inkling2_loop" else 14.0) * tau

    # Hyper-connections (Qwen4 hc_count > 1: attn_hc + mlp_hc)
    hc_count = max(1, S_dim // max(1, H))
    t_hc_one_fwd = (10.5 * T * S_dim * 2.0 / B_v + n_micros * 6.0 * tau) if hc_count > 1 else 0.0

    # Shared expert
    Is = dims["shared_dim"]
    if Is > 0:
        t_sh_fwd = (
            _roofline(6.0 * T * H * Is, 2.0 * (2 * T * H + 3 * H * Is + 3 * T * Is), F_eff * 0.95, hw.dram_gbs)
            + T * (4.0 * H + 6.0 * Is) * (2.0 if use_f16 else 1.0) / B_v
            + 6.0 * tau
        )
    else:
        t_sh_fwd = 0.0

    # Activation quant pack / unpack GPU time (runs on compute stream)
    if act_quant == "int4":
        t_act_gpu = 6.0 * T * S_dim / B_v
    elif act_quant == "fp8":
        t_act_gpu = 3.0 * T * S_dim / B_v
    else:
        t_act_gpu = 0.0
    if not is_bwd and not recompute_mids and act_device == "cpu":
        t_act_gpu *= 2.0

    if not is_bwd:
        t_dense = t_mix_fwd + 2.0 * t_hc_one_fwd + t_sh_fwd + t_act_gpu
    else:
        # Backward always recomputes layer.mix (1x grad fwd + 1x bwd ~= 3.0x fwd),
        # PLUS an extra 1x no_grad fwd when recompute_mids=True (~4.0x fwd).
        # (Inkling 2 looped backward runs no_grad pre_moe + one-microbatch-at-a-time pre_moe backward)
        mix_bwd_mult = 4.0 if fp.arch == "inkling2_loop" else (4.0 if recompute_mids else 3.0)
        hc_bwd_mult = 2.9 if recompute_mids else 1.9
        t_dense = mix_bwd_mult * t_mix_fwd + (hc_bwd_mult + 1.9) * t_hc_one_fwd + 2.5 * t_sh_fwd + t_act_gpu

    # 2. Routed MoE (ExpertsFn)
    n_e = max(1.0, (T * k_eff) / max(1.0, e_act))
    # layers.py:720 enables fused Triton qgemm only when not use_f16, supported qtype (Q4_K/Q6_K/IQ4_XS), and max_n <= 128
    use_fused = (not use_f16) and (dims["qtype"] in (12, 14, 23)) and (n_e <= 128) and (fp.arch != "inkling2_loop")
    R = float(T * k_eff)
    if use_fused:
        n_chunks = max(1.0, e_act / 16.0)
        t_gu = _roofline(4.0 * n_e * H * I, fp.slot_bytes * 0.67 + 2.0 * n_e * (H + 2 * I), F_bf * 0.55, hw.dram_gbs)
        t_d = _roofline(2.0 * n_e * H * I, fp.slot_bytes * 0.33 + 2.0 * n_e * (I + H), F_bf * 0.55, hw.dram_gbs)
        t_moe_core = e_act * ((2.0 * t_gu + t_d) if is_bwd else (t_gu + t_d)) + n_chunks * (6.0 if is_bwd else 4.0) * tau
    else:
        # _PoolChunk launches Triton dequant (narrow/view + JIT dispatch ~1.5x bare mm) + per-expert torch.mm
        # Inkling 2 also applies SiTU softcap + per-expert FP32 global scales on every routed expert.
        tau_exp = (3.5 if fp.arch == "inkling2_loop" else 1.5) * tau
        deq_bw_scale = 0.45 if fp.arch == "inkling2_loop" else 1.0
        t_deq = e_act * ((fp.slot_bytes + 6.0 * H * I) / (_dequant_bw_eff(dims["qtype"]) * deq_bw_scale * B_v) + 2.0 * tau_exp)
        t_gu = _roofline(4.0 * n_e * H * I, 2.0 * (n_e * H + 2 * H * I + 2 * n_e * I), F_eff * 0.90, hw.dram_gbs) + tau_exp
        t_d = _roofline(2.0 * n_e * H * I, 2.0 * (n_e * I + H * I + n_e * H), F_eff * 0.90, hw.dram_gbs) + tau_exp
        t_moe_core = t_deq + e_act * ((2.0 * t_gu + t_d) if is_bwd else (t_gu + t_d))

    # STREAM_MOE routing (argsort/bincount) + gather + rowscale + swiglu + index_add_
    if not is_bwd:
        ew_bytes = R * ((15.0 * H + 8.0 * I) if use_f16 else (10.0 * H + 5.0 * I))
    else:
        ew_bytes = R * ((24.0 * H + 14.0 * I) if use_f16 else (17.0 * H + 10.0 * I))
    t_moe = t_moe_core + ew_bytes / B_v

    # 3. Qwen4 Layer-1 PLE random disk reads (when not RAM-resident)
    t_ple = 0.0
    if has_ple and not ple_ram_resident:
        cache_frac = min(0.95, (max(16, ple_cache_mb) * (1 << 20)) / max(1.0, float(fp.ple_bytes)))
        n_unique = T * 16.0 * 0.55
        miss_rate = (0.15 if is_bwd else 0.70) * (1.0 - cache_frac)
        # Unmeasured, assume scattered 4 KiB reads scale with drive speed
        iops = hw.disk_iops if hw.disk_iops > 0 else max(2000.0, 25000.0 * hw.disk_gbs)
        t_ple = (n_unique * miss_rate) / iops

    return t_dense, t_moe, t_ple


def simulate_step(
    fp: ModelFootprint,
    hw: HardwareProfile,
    *,
    expert_tier: str,
    slots: int,
    host_cache_gb: float,
    dense_offload: bool,
    use_f16: bool,
    act_device: str,
    act_quant: str,
    recompute_mids: bool,
    opt_cpu: bool,
    tokens_per_step: int,
    tokens_per_micro: int,
    ple_ram_resident: bool = False,
    ple_cache_mb: int = 192,
    prefix_cache_layer: int = 0,
    fwd_topm: int = 0,
    bwd_topk_mass: int = 0,
    train_topk: int = 0,
    sel_bp: float = 1.0,
    rank: int = 16,
    expert_lora_k: int = 0,
    scored_frac: float = 0.5,
    mean_seq_len: int = 512,
) -> StepEstimate:
    """Simulate two training steps in a max-plus pipeline with 2-level LRU cache; return steady-state step 2."""
    dims = _resolved_arch_dims(fp)
    T = max(1, int(tokens_per_step))
    k_eff = train_topk if (0 < train_topk < fp.top_k) else fp.top_k

    # Execution schedule
    if fp.arch == "inkling2_loop" and dims["loop_count"] > 1 and dims["loop_end"] > dims["loop_start"]:
        ls, le, lc = dims["loop_start"], dims["loop_end"], dims["loop_count"]
        sched = (
            [(i, 0) for i in range(ls)]
            + [(i, p) for p in range(lc) for i in range(ls, le)]
            + [(i, 0) for i in range(le, fp.n_layers)]
        )
    else:
        sched = [(i, 0) for i in range(prefix_cache_layer, fp.n_layers)]
    if not sched:
        sched = [(0, 0)]

    # Expected active experts per access (accounts for Zipfian/finite-batch occupancy)
    E_avail_fwd = min(fp.n_experts, fwd_topm) if fwd_topm > 0 else fp.n_experts
    occ_fwd = 1.0 - (1.0 - min(0.99, k_eff / max(1, E_avail_fwd))) ** max(1, T)
    e_fwd = max(float(k_eff), E_avail_fwd * occ_fwd)

    T_bwd = max(1, int(round(T * sel_bp)))
    E_avail_bwd = min(E_avail_fwd, bwd_topk_mass) if bwd_topk_mass > 0 else E_avail_fwd
    occ_bwd = 1.0 - (1.0 - min(0.99, k_eff / max(1, E_avail_bwd))) ** max(1, T_bwd)
    e_bwd = max(float(k_eff), min(e_fwd, E_avail_bwd * occ_bwd))

    n_micros_fwd = max(1, math.ceil(T / max(1, tokens_per_micro)))
    # select_fn (sel_bp < 1.0) subsamples sequences within each microbatch, keeping the microbatch count unchanged
    n_micros_bwd = n_micros_fwd

    act_bpe = {"bf16": 2.0, "fp8": 1.005, "int4": 0.54}[act_quant]
    act_layer_bytes_fwd = (T * fp.stream_dim * act_bpe * (1.0 if recompute_mids else 2.0)) if act_device == "cpu" else 0.0
    act_layer_bytes_bwd = (T_bwd * fp.stream_dim * act_bpe * (1.0 if recompute_mids else 2.0)) if act_device == "cpu" else 0.0
    # Qwen4 saves straight-through `_hc_y` [T, H] bf16 to host per layer when hc_count > 1 (qwen4.py:386)
    hc_y_bytes = (T * fp.hidden * 2.0) if fp.arch == "qwen4exp" else 0.0
    dense_layer_bytes = (fp.dense_bytes / max(1, fp.n_layers)) if dense_offload else 0.0

    pcie_bw = max(1e9, hw.pcie_gbs * GiB)
    page_bw = max(1e9, hw.effective_page_copy_gbs * GiB)
    disk_bw = max(1e8, hw.disk_gbs * GiB)
    h2d_exp_bw = pcie_bw if expert_tier in ("pinned_ram", "split", "nvme") else page_bw

    # Two-level LRU cache state: physical layer -> cached expert count
    # HostTier 4K-aligns each of the 3 projections (gate/up/down), adding up to ~12 KiB/slot vs GPU slot_bytes.
    gpu_cap = float(slots)
    host_slot_bytes = max(1, fp.slot_bytes + 3 * 4096)
    host_cap = (host_cache_gb * GiB / host_slot_bytes) if expert_tier == "nvme" else float("inf")
    gpu_lru: collections.OrderedDict[int, float] = collections.OrderedDict()
    host_lru: collections.OrderedDict[int, float] = collections.OrderedDict()

    def touch_lru(lru: collections.OrderedDict[int, float], cap: float, layer: int, need: float) -> float:
        if cap == float("inf"):
            return 0.0
        cur = lru.pop(layer, 0.0)
        hit = min(cur, need)
        lru[layer] = max(cur, need)
        total = sum(lru.values())
        while total > cap and len(lru) > 1:
            k_old, v_old = next(iter(lru.items()))
            if k_old == layer:
                break
            excess = total - cap
            if v_old <= excess:
                lru.pop(k_old)
                total -= v_old
            else:
                lru[k_old] = v_old - excess
                total -= excess
        if lru[layer] > cap:
            lru[layer] = cap
        return max(0.0, need - hit)

    def is_linear_layer(l_id: int) -> bool:
        if dims["n_lin"] <= 0:
            return False
        if dims["n_full"] <= 0:
            return True
        interval = max(2, round(fp.n_layers / dims["n_full"]))
        return ((l_id + 1) % interval) != 0

    est = StepEstimate(0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "gpu")
    # Step 0 warms up LRU caches; step 1 is exact steady-state step with turnaround hits
    for _step in range(2):
        t_gpu = 0.0
        t_h2d = 0.0
        t_disk = 0.0
        starts: list[float] = []  # when each layer of the current pass began on the GPU
        tot_h2d_bytes = 0.0
        tot_disk_bytes = 0.0
        raw_gpu_s = 0.0
        raw_h2d_s = 0.0
        raw_pgc_cpu_s = 0.0
        raw_disk_s = 0.0
        raw_ple_s = 0.0

        # --- FORWARD ---
        t_pass = 0.0
        for l_id, _p in sched:
            has_ple = (fp.ple_bytes > 0 and l_id == 1)
            t_dense, t_moe, t_ple = _layer_gpu_times(
                fp, dims, hw, T, use_f16, k_eff, e_fwd, is_linear_layer(l_id), "fwd",
                recompute_mids, dense_offload, act_quant, act_device,
                n_micros_fwd, has_ple, ple_ram_resident, ple_cache_mb, mean_seq_len,
            )

            gpu_miss = 0.0 if expert_tier == "gpu" else touch_lru(gpu_lru, gpu_cap, l_id, e_fwd)
            disk_miss = touch_lru(host_lru, host_cap, l_id, gpu_miss) if expert_tier == "nvme" else 0.0

            h2d_exp_b = gpu_miss * fp.slot_bytes
            disk_exp_b = disk_miss * fp.slot_bytes
            tot_h2d_bytes += h2d_exp_b + dense_layer_bytes
            tot_disk_bytes += disk_exp_b

            d_disk = disk_exp_b / disk_bw if disk_exp_b > 0 else 0.0
            d_h2d_dense = dense_layer_bytes / pcie_bw
            d_h2d_exp = h2d_exp_b / h2d_exp_bw
            # Forward activation D2H runs on the default compute stream (_copy_pinned in model.py:823)
            d_d2h_serial = (act_layer_bytes_fwd + hc_y_bytes) / pcie_bw

            # Unpinned page_cache staging runs Python memcpy in a worker thread under GIL contention
            # with the main thread's Python dispatch loop (~0.55x isolated 4-thread memcpy speed).
            d_pgc_cpu = (h2d_exp_b / (page_bw * 0.55)) if (expert_tier == "page_cache" and h2d_exp_b > 0) else 0.0
            # Exact slot backpressure: prefetch(next, reserve=e_fwd) can only pre-stage (slots - e_fwd) experts
            # while the current layer runs; the un-prefetched tail must transfer after slots are released.
            unpref_frac = max(0.0, 1.0 - max(0.0, slots - e_fwd) / max(1.0, e_fwd)) if expert_tier != "gpu" else 0.0
            d_h2d_contention = (0.04 + 0.55 * unpref_frac) * d_h2d_exp if h2d_exp_b > 0 else 0.0
            # Low-vCPU host contention: HostTier pread/DMA worker threads compete with Python dispatch on <=4 vCPUs
            vcpu_pen = (6.0 / max(1, hw.cpu_count) - 1.0) if (hw.cpu_count < 6 and expert_tier != "gpu") else 0.0
            d_host_vcpu = vcpu_pen * (0.35 * d_h2d_exp + 0.40 * d_disk + e_fwd * 6.5e-5) if vcpu_pen > 0 else 0.0

            # HostTier.prefetch_host queues a layer's reads two layers ahead, no earlier: a layer that misses more than
            # the drive reads in that window stalls, however idle the drive was before
            t_disk_end = max(t_disk, starts[-2] if len(starts) >= 2 else t_pass) + d_disk
            starts.append(t_gpu)
            t_h2d_dense_end = max(t_h2d, t_gpu - t_moe * 0.5) + d_h2d_dense
            t_h2d_end = max(t_h2d_dense_end + d_h2d_exp, t_disk_end + min(d_h2d_exp, d_h2d_exp * 0.15))

            chunk_frac = min(1.0, 16.0 / max(1.0, e_fwd))
            t_mix_end = max(t_gpu, t_h2d_dense_end) + t_dense + t_ple
            t_moe_start = max(t_mix_end, t_h2d_dense_end + d_h2d_exp * chunk_frac)
            t_moe_end = max(t_moe_start + t_moe + d_h2d_contention + d_pgc_cpu + d_host_vcpu, t_h2d_end + t_moe * chunk_frac)
            t_gpu = t_moe_end + d_d2h_serial
            t_h2d = t_h2d_end
            t_disk = t_disk_end

            raw_gpu_s += t_dense + t_moe + d_d2h_serial
            raw_h2d_s += d_h2d_dense + d_h2d_exp
            raw_pgc_cpu_s += d_pgc_cpu
            raw_disk_s += d_disk
            raw_ple_s += t_ple

        t_fwd_end = t_gpu

        # --- LM HEAD (HeadLossFn) ---
        N_sc = max(1.0, T * scored_frac)
        F_eff = hw.effective_tflops_f16 if use_f16 else hw.tflops_bf16
        V = dims["vocab"]
        t_head = (
            (6.0 * N_sc * V * fp.hidden) / max(1e9, F_eff * 1e12)
            + (26.0 * N_sc * V + 2.0 * fp.head_bytes + 4.0 * V * fp.hidden) / max(1e9, hw.dram_gbs * GiB)
        )
        t_gpu = t_fwd_end + t_head
        t_h2d = max(t_h2d, t_fwd_end)
        t_disk = max(t_disk, t_fwd_end)
        raw_gpu_s += t_head

        # --- BACKWARD ---
        t_bwd_start = t_pass = t_gpu
        starts = []
        for l_id, _p in reversed(sched):
            has_ple = (fp.ple_bytes > 0 and l_id == 1)
            t_dense, t_moe, t_ple = _layer_gpu_times(
                fp, dims, hw, T_bwd, use_f16, k_eff, e_bwd, is_linear_layer(l_id), "bwd",
                recompute_mids, dense_offload, act_quant, act_device,
                n_micros_bwd, has_ple, ple_ram_resident, ple_cache_mb, mean_seq_len,
            )

            gpu_miss = 0.0 if expert_tier == "gpu" else touch_lru(gpu_lru, gpu_cap, l_id, e_bwd)
            disk_miss = touch_lru(host_lru, host_cap, l_id, gpu_miss) if expert_tier == "nvme" else 0.0

            h2d_exp_b = gpu_miss * fp.slot_bytes
            disk_exp_b = disk_miss * fp.slot_bytes
            # Backward activation H2D is prefetched on act_stream, sharing PCIe H2D link
            act_h2d_b = act_layer_bytes_bwd + (hc_y_bytes * sel_bp)
            tot_h2d_bytes += h2d_exp_b + dense_layer_bytes + act_h2d_b
            tot_disk_bytes += disk_exp_b

            d_disk = disk_exp_b / disk_bw if disk_exp_b > 0 else 0.0
            d_h2d_pre = (dense_layer_bytes + act_h2d_b) / pcie_bw
            d_h2d_exp = h2d_exp_b / h2d_exp_bw
            d_pgc_cpu = (h2d_exp_b / (page_bw * 0.55)) if (expert_tier == "page_cache" and h2d_exp_b > 0) else 0.0
            unpref_frac = max(0.0, 1.0 - max(0.0, slots - e_bwd) / max(1.0, e_bwd)) if expert_tier != "gpu" else 0.0
            d_h2d_contention = (0.04 + 0.55 * unpref_frac) * d_h2d_exp if h2d_exp_b > 0 else 0.0
            vcpu_pen = (6.0 / max(1, hw.cpu_count) - 1.0) if (hw.cpu_count < 6 and expert_tier != "gpu") else 0.0
            d_host_vcpu = vcpu_pen * (0.35 * d_h2d_exp + 0.40 * d_disk + e_bwd * 6.5e-5) if vcpu_pen > 0 else 0.0

            # HostTier.prefetch_host queues a layer's reads two layers ahead, no earlier: a layer that misses more than
            # the drive reads in that window stalls, however idle the drive was before
            t_disk_end = max(t_disk, starts[-2] if len(starts) >= 2 else t_pass) + d_disk
            starts.append(t_gpu)
            t_h2d_pre_end = t_h2d + d_h2d_pre
            t_h2d_end = max(t_h2d_pre_end + d_h2d_exp, t_disk_end + min(d_h2d_exp, d_h2d_exp * 0.15))

            chunk_frac = min(1.0, 16.0 / max(1.0, e_bwd))
            t_moe_start = max(t_gpu, t_h2d_pre_end + d_h2d_exp * chunk_frac)
            t_moe_end = max(t_moe_start + t_moe + d_h2d_contention + d_pgc_cpu + d_host_vcpu, t_h2d_end + t_moe * chunk_frac)
            t_gpu = t_moe_end + t_dense + t_ple
            t_h2d = t_h2d_end
            t_disk = t_disk_end

            raw_gpu_s += t_dense + t_moe
            raw_h2d_s += d_h2d_pre + d_h2d_exp
            raw_pgc_cpu_s += d_pgc_cpu
            raw_disk_s += d_disk
            raw_ple_s += t_ple

        # --- EMBED + OPTIMIZER ---
        t_embed = (T * fp.stream_dim * 4.0) / max(1e9, hw.dram_gbs * GiB) + 0.02
        active_layers = max(1, fp.n_layers - prefix_cache_layer)
        lora_params = active_layers * (12 * rank * fp.hidden + expert_lora_k * rank * (2 * fp.hidden + 3 * fp.expert_dim))
        t_opt = (16.0 * lora_params / pcie_bw + 0.04) if opt_cpu else (20.0 * lora_params / max(1e9, hw.dram_gbs * GiB) + 0.01)
        step_s = max(0.05, t_embed + t_gpu + t_opt)

        # Identify dominant bottleneck for user visibility
        b_scores = {
            "gpu": raw_gpu_s,
            "nvme": raw_disk_s,
            "page_cache": raw_pgc_cpu_s if raw_pgc_cpu_s > 0.35 * step_s else 0.0,
            "pcie": raw_h2d_s if expert_tier in ("pinned_ram", "split") else 0.0,
            "ple_disk": raw_ple_s if raw_ple_s > 0.25 * step_s else 0.0,
        }
        bottleneck = max(b_scores, key=b_scores.get)

        est = StepEstimate(
            step_s=step_s,
            tok_s=round(T / step_s, 1),
            t_fwd=t_fwd_end,
            t_head=t_head,
            t_bwd=t_gpu - t_bwd_start,
            t_opt=t_opt,
            h2d_gb=tot_h2d_bytes / GiB,
            disk_gb=tot_disk_bytes / GiB,
            bottleneck=bottleneck,
        )

    return est


# --------------------------------------------------------------------------------------------- Exact Peak-VRAM & Model-Driven Auto-Planner

def _estimate_reserve_gb(
    fp: ModelFootprint,
    dims: dict,
    tokens_per_step: int,
    tokens_per_micro: int,
    dense_offload: bool,
    vram_budget: float,
    cc_major: int = 8,
    sel_bp: float = 1.0,
) -> float:
    """Estimate transient GPU workspace + allocator cushion needed beyond fixed weights, pool, and saved acts.

    ``sel_bp`` is the fraction of tokens that backpropagate: full backprop (standard) keeps more step-wide
    gradient tensors live than fast/turbo's sel_bp=0.5."""
    H = fp.hidden
    S_dim = fp.stream_dim
    I = fp.expert_dim

    # 1. Live layer-boundary activations/grads across all M microbatches (cur, grads, hs, X, G)
    live_step_b = 5.0 * tokens_per_step * S_dim * 2.0
    # 1b. Full backprop runs the FFN/hyper-connection backward over the whole step (model.py full-G path): more
    #     step-wide [T, stream] grads live at once than under sel_bp=0.5. Calibrated on Qwen4-35B, RTX 4060 Laptop,
    #     16k tok/step: standard OOMed at 3.20 GiB total reserve on an 18.2k-token step, ran at 3.96 (peak 6.53 GiB)
    #     and at 4.54 (peak 5.95 GiB); this term puts it at ~3.9.
    live_step_b += 4.6 * max(0.0, sel_bp - 0.5) * tokens_per_step * S_dim * 2.0
    # 2. Single-microbatch autograd scratch (GDN/Attn q,k,v,z,o + intermediates)
    inner_dim = max(H, dims["n_v_heads"] * dims["v_hd"], dims["n_heads"] * dims["head_dim"])
    micro_scratch_b = 14.0 * tokens_per_micro * inner_dim * 2.0
    # Turing (sm_75, 64 KiB smem) falls back from fused fla to PyTorch FP32 chunked GDN,
    # keeping chunk intermediates in autograd during backward (~0.85 GiB extra scratch).
    if cc_major < 8 and dims["n_v_heads"] > 0:
        micro_scratch_b += 0.85 * GiB
    # 3. HeadLossFn vocab-chunked FP32 logits [tokens_per_micro, 16384] x 2
    head_logits_b = tokens_per_micro * 16384 * 8.0
    # 4. _PoolChunk dequantized expert buffer (~128 MiB GROUP_BYTES x 1.5) + STREAM_MOE chunk
    moe_ws_b = 192 * (1 << 20) + 4096 * (2 * I) * 8.0 + tokens_per_step * H * 4.0
    # 5. DEQ_CACHE (8 dequantized dense matrices when dense_offload=False) or 2 streamed dense layers when True
    dense_layer_b = fp.dense_bytes / max(1, fp.n_layers)
    deq_or_stream_b = (2.0 * dense_layer_b) if dense_offload else min(600 * (1 << 20), 2.5 * dense_layer_b)
    # 6. Inkling 2 live depth blocks + forward/backward MoE & caching-allocator headroom
    if fp.arch == "inkling2_loop":
        depth_blk_b = (fp.n_layers // 6 + 3) * tokens_per_step * H * 2.0 + (1024 * (1 << 20)) * (tokens_per_step / 16384.0)
    else:
        depth_blk_b = 0.0

    ws_gb = (live_step_b + micro_scratch_b + head_logits_b + moe_ws_b + deq_or_stream_b + depth_blk_b) / GiB
    # Add PyTorch caching allocator fragmentation factor + CUDA context headroom
    reserve = ws_gb * 1.15 + 0.45
    # Clamp sensibly so small 6-8 GB laptops stay within tested OOM-safe floors while larger cards stay conservative
    min_floor = 1.55 if vram_budget <= 6.5 else 2.0 if vram_budget <= 9.0 else 2.5 if vram_budget <= 17.0 else (3.4 if sel_bp > 0.5 else 3.0)
    if H >= 3072:
        min_floor = max(min_floor, 3.2 if vram_budget > 6.5 else 2.4)
    # the cap keeps room for the expert pool; at 0.45 it cut standard's full-backprop reserve below what it needs
    return round(max(min_floor, min(reserve, vram_budget * 0.55)), 2)


def auto_plan(
    fp: ModelFootprint,
    hw: HardwareProfile,
    *,
    preset: str = "standard",
    max_ram_gb: float = 0.0,
    max_vram_gb: float = 0.0,
    tokens_per_step: int = 0,
    rank: int = 16,
    expert_lora_k: int = 0,
    f16_probe: dict | None = None,
    horizon_tokens: float = 0.0,
    n_gpus: int = 1,
    only_tier: str = "",
) -> TrainingPlan:
    """Compute an optimal, OOM-safe training plan by evaluating feasible candidates with ``simulate_step``.

    ``n_gpus`` > 1 plans one process of a data-parallel run (see ``plan_gpus``): ``tokens_per_step`` is this GPU's part,
    while the RAM budget and ``est_ram_gb`` are the machine's, with experts in host RAM counted once. ``only_tier``
    names the one host-side expert tier to consider, since the processes must agree on it.

    ``f16_probe`` is the cached ``ruskin precision-probe`` result for this model + preset (see ``precision.py``);
    ``horizon_tokens`` is the planned run length in train tokens, used to read the probe's k at the right point.
    """
    preset = resolve_preset(preset)
    if preset == "turbo":
        raise ValueError(
            "Preset 'turbo' (upper-half suffix-only training) was retired because full-depth '--preset fast' "
            "reaches lower loss faster in wall-clock time. Use '--preset fast' instead "
            "(or pass '--preset fast --prefix-cache-layer <N>' to explicitly freeze lower layers)."
        )
    if preset not in ("standard", "fast"):
        raise ValueError(f"Unknown preset {preset!r}; expected 'standard' or 'fast'.")
    dims = _resolved_arch_dims(fp)

    # 1. Preset approximation knobs
    bwd_topk_mass = 0
    fwd_topm = 0
    train_topk = 0
    sel_bp = 1.0
    sel_mode = "sample"
    prefix_cache_layer = 0

    if preset == "fast":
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

    active_layers = fp.n_layers - prefix_cache_layer
    active_accesses = max(1, int(round(fp.n_accesses * (active_layers / max(1, fp.n_layers)))))
    active_expert_bytes = int(fp.expert_bytes * (active_layers / max(1, fp.n_layers)))
    active_dense_bytes = int(fp.dense_bytes * (active_layers / max(1, fp.n_layers)))
    layer_expert_bytes = fp.n_experts * fp.slot_bytes
    total_active_experts = active_layers * fp.n_experts

    # 2. Hardware budgets (CLI flags override RUSKIN_MAX_RAM_GB / RUSKIN_MAX_VRAM_GB env vars)
    if max_vram_gb <= 0:
        max_vram_gb = env_float("MAX_VRAM_GB", 0.0)
    if max_ram_gb <= 0:
        max_ram_gb = env_float("MAX_RAM_GB", 0.0)
    vram_budget = max_vram_gb if max_vram_gb > 0 else max(4.0, hw.vram_free_gb if hw.vram_free_gb > 0 else hw.vram_total_gb - 0.5)
    # Keep safe headroom below live available RAM so pinned HostTier allocations never trigger OOM-killer
    # (small <=16 GiB VMs like Colab standard T4 need ~3.5 GiB headroom for OS/CUDA/Triton/CPU-grad buffers)
    ram_headroom = 4.0 if hw.ram_total_gb <= 16.0 else 2.5
    default_ram = max(3.5, min(hw.ram_total_gb * (0.75 if n_gpus == 1 else 0.85), hw.ram_available_gb - ram_headroom))
    # One GPU's estimate is a few GiB low and the budget's margin absorbs that. With several processes the error repeats, so
    # their estimate is made to match what they were measured to hold, and the margin can be smaller.
    proc_ram_gb, act_slack = (2.5, 1.0) if n_gpus == 1 else (PROC_RAM_GB, ACT_ARENA_SLACK)
    ram_budget = max_ram_gb if max_ram_gb > 0 else default_ram

    # Precision policy:
    # - Turing (sm_75, cc < 8.0) lacks native BF16 Tensor Cores: always use rowscale16 + FP16-in/FP32-acc (use_f16=True).
    # - Ampere+ (cc >= 8.0) in `--preset standard`: always use native BF16 with FP32 accumulation (use_f16=False) for
    #   lossless numerical stability.
    # - Ampere+ consumer GPUs in `fast` / `turbo`: evaluate both BF16 (False) and FP16-acc (True) in simulate_step()
    #   and only enable FP16-acc when end-to-end throughput improves by >= 20% (avoids precision loss on I/O- or
    #   VRAM-BW-bound setups where FP16-acc yields <10% end-to-end gain).
    if hw.cc_major < 8:
        f16_candidates = (True,)
    elif preset == "standard" or not hw.is_consumer_geforce:
        f16_candidates = (False,)
    else:
        f16_candidates = (False, True)
    lora_params = active_layers * (12 * rank * fp.hidden + expert_lora_k * rank * (2 * fp.hidden + 3 * fp.expert_dim))
    lora_state_gb = (lora_params * 16) / GiB
    head_gb = fp.head_bytes / GiB
    dense_gb = active_dense_bytes / GiB
    ple_gb = fp.ple_bytes / GiB

    # 3. Microbatch & MoE chunk sizing scaled to VRAM and hidden size
    if vram_budget <= 6.5:
        tokens_per_micro = 1024
        moe_chunk = 4096
    elif vram_budget <= 10.0:
        tokens_per_micro = 2048 if (fp.stream_dim >= 4096 or fp.arch == "inkling2_loop") else 4096
        moe_chunk = 8192
    elif vram_budget <= 18.0:
        tokens_per_micro = 2048 if (fp.arch == "inkling2_loop" or hw.cc_major < 8) else 4096
        moe_chunk = 12288
    else:
        # Keep microbatch <= 2048 on Inkling2 for <=24 GiB GPUs (explicit O(T^2) relative-bias SDPA scratch)
        # and <= 4096 on wide models (H >= 3072) or Inkling2 on larger GPUs.
        if fp.arch == "inkling2_loop" and vram_budget <= 24.5:
            tokens_per_micro = 2048
        elif fp.hidden >= 3072 or fp.arch == "inkling2_loop":
            tokens_per_micro = 4096
        else:
            tokens_per_micro = 8192
        moe_chunk = 16384

    # Target tokens_per_step candidates:
    # - Keep fixed if user passed --tokens-per-step explicitly.
    # - Otherwise try the preferred throughput size first, plus smaller step sizes if RAM is tight so tight-RAM
    #   machines get an automatically fitting plan instead of failing at launch.
    nvme_likely = (active_expert_bytes / GiB) > (ram_budget * 0.65)
    if tokens_per_step > 0:
        t_candidates = [tokens_per_step]
    elif vram_budget <= 6.5:
        t_candidates = [8192, 4096]
    elif nvme_likely:
        t_candidates = [16384, 8192, 4096]
    else:
        t_candidates = [8192, 4096]

    # Candidate activation policies (ordered lossless first for tie-breaking)
    act_candidates: list[tuple[str, str, bool]] = [("cuda", "bf16", False)]
    if (hw.cc_major, hw.cc_minor) >= (8, 9):
        act_candidates.append(("cuda", "fp8", True))
    if fp.stream_dim % 64 == 0:
        act_candidates.append(("cuda", "int4", True))
    act_candidates.append(("cpu", "bf16", False))
    if (hw.cc_major, hw.cc_minor) >= (8, 9):
        act_candidates.append(("cpu", "fp8", True))
    if fp.stream_dim % 64 == 0:
        act_candidates.append(("cpu", "int4", True))
    act_candidates.append(("cpu", "bf16", True))

    pool_all_gb = (total_active_experts * fp.slot_bytes) / GiB if fp.slot_bytes > 0 else (active_expert_bytes / GiB)
    active_working_slots = active_layers * (min(fp.n_experts, fwd_topm) if fwd_topm > 0 else fp.n_experts)
    min_gpu_pool_gb = min(pool_all_gb, max(1.0, 1.5 * layer_expert_bytes / GiB))
    candidates: list[tuple[bool, float, TrainingPlan]] = []  # (is_non_disk, score, plan)

    for T in t_candidates:
        micro_t = min(tokens_per_micro, T)
        for dense_offload in (False, True):
            reserve_gb = _estimate_reserve_gb(fp, dims, T, micro_t, dense_offload, vram_budget, cc_major=hw.cc_major,
                                              sel_bp=sel_bp)
            opt_cpu = lora_state_gb > max(0.8, 0.25 * (vram_budget - reserve_gb))
            vram_used_fixed = head_gb + (0.0 if dense_offload else dense_gb) + (lora_state_gb * 0.5 if opt_cpu else lora_state_gb)
            free_for_pool_and_act_gb = vram_budget - reserve_gb - vram_used_fixed

            # Skip dense_offload=False if it doesn't even leave min_gpu_pool_gb
            if not dense_offload and free_for_pool_and_act_gb < min_gpu_pool_gb:
                continue
            # Skip dense_offload=True if dense_offload=False already fits all experts on GPU (padded pool footprint)
            if dense_offload and (vram_budget - reserve_gb - (head_gb + dense_gb + lora_state_gb)) >= pool_all_gb:
                continue

            hc_y_ram_gb = _hc_y_ram_gb(fp, T)
            for act_device, act_quant, recompute_mids in act_candidates:
                bpe = {"bf16": 2.0, "fp8": 1.005, "int4": 0.54}[act_quant]
                per_layer_acts = 1.0 if recompute_mids else 2.0
                act_gb = (per_layer_acts * active_accesses * fp.stream_dim * bpe * T * 1.15) / GiB
                if fp.arch == "inkling2_loop":
                    # Looped Inkling2 also stores depth-attention block tensors on act_device across all accesses
                    n_depth_blks = fp.n_layers // 6 + 3
                    act_gb += (n_depth_blks * fp.hidden * bpe * T * 1.15) / GiB

                if act_device == "cuda":
                    # Only place activations on CUDA if all active experts ALSO fit on GPU with headroom
                    free_for_slots_gb = free_for_pool_and_act_gb - act_gb
                    if free_for_slots_gb < pool_all_gb + 0.5:
                        continue
                    act_ram_gb = 0.0
                    act_vram_gb = act_gb
                else:
                    free_for_slots_gb = max(0.5, free_for_pool_and_act_gb)
                    act_ram_gb = act_gb
                    act_vram_gb = 0.0

                max_fit_slots = int((free_for_slots_gb * GiB) // max(1, fp.slot_bytes))
                slots = max(fp.top_k * 2, min(total_active_experts, max_fit_slots))
                gpu_pool_gb = (slots * fp.slot_bytes) / GiB

                act_ram_gb = (act_ram_gb + hc_y_ram_gb) * act_slack
                base_ram_gb = n_gpus * (proc_ram_gb + act_ram_gb + (dense_gb if dense_offload else 0.0) + (lora_state_gb * 0.5 if opt_cpu else 0.0))
                if base_ram_gb > ram_budget - 1.0 and act_quant != "int4" and fp.stream_dim % 64 == 0:
                    continue
                avail_expert_ram_gb = max(0.0, ram_budget - base_ram_gb)

                # Pick fastest feasible expert tier for this RAM/VRAM state
                pin_gguf = False
                host_cache_gb = 0.0
                split_gb = (split_host_slots(slots, max(1, total_active_experts // fp.n_experts), fp.n_experts)
                            * (fp.slot_bytes + 3 * 4096) / GiB)
                est_page_cache_gb = 0.0
                if slots >= total_active_experts:
                    expert_tier = "gpu"
                elif only_tier in ("", "page_cache") and slots >= int(active_working_slots * 0.95):
                    # Active training working set fits on GPU (0 steady-state expert misses);
                    # avoid cudaHostRegister pinning a 20-30 GiB GGUF for negligible H2D traffic.
                    expert_tier = "page_cache"
                    est_page_cache_gb = round(max(0.0, (total_active_experts - slots) * fp.slot_bytes) / GiB, 2)
                elif only_tier in ("", "pinned_ram") and (fp.expert_shard_bytes / GiB) <= avail_expert_ram_gb - 2.0 and fp.expert_shard_bytes > 0:
                    expert_tier = "pinned_ram"
                    pin_gguf = True
                elif only_tier in ("", "split") and fwd_topm == 0 and fp.arch != "inkling2_loop" and split_gb <= avail_expert_ram_gb and not (
                    # Locked RAM is not reclaimable: where it would take much of a small machine's, a page cache that
                    # holds the experts is as fast (RTX 4060, 32 GB: 815 vs 825 tok/s). Not with several GPUs: every
                    # process would copy all streamed experts out of it, on its share of the CPU cores
                    n_gpus == 1 and split_gb > 0.4 * hw.ram_available_gb
                    and active_expert_bytes / GiB <= ram_budget - 6.0  # beside int4 activations, dense weights, runtime
                ):
                    expert_tier = "split"
                    host_cache_gb = round(split_gb + 0.05, 1)
                elif only_tier in ("", "page_cache") and (active_expert_bytes / GiB) <= avail_expert_ram_gb + 1.5:
                    expert_tier = "page_cache"
                    est_page_cache_gb = round(active_expert_bytes / GiB, 2)
                else:
                    expert_tier = "nvme"
                    host_cache_gb = round(min(active_expert_bytes / GiB, max(0.5, avail_expert_ram_gb * 0.85 / n_gpus)), 1)

                # PLE placement
                ple_ram_resident = False
                ple_cache_mb = 192
                if ple_gb > 0 and prefix_cache_layer == 0:
                    expert_ram_used = (
                        fp.expert_shard_bytes / GiB if pin_gguf
                        else est_page_cache_gb if expert_tier == "page_cache"
                        else host_cache_gb * (n_gpus if expert_tier == "nvme" else 1) if expert_tier in ("nvme", "split")
                        else 0.0
                    )
                    ram_after_experts = (avail_expert_ram_gb - expert_ram_used) / n_gpus  # each process has its own
                    if ram_after_experts >= ple_gb + 3.0:
                        ple_ram_resident = True
                        ple_cache_mb = 0
                    elif ram_after_experts >= 4.0:
                        ple_cache_mb = 1024
                    elif ram_after_experts >= 2.0:
                        ple_cache_mb = 512
                    else:
                        ple_cache_mb = 192

                est_vram_gb = round(vram_used_fixed + gpu_pool_gb + act_vram_gb + reserve_gb * 0.70, 2)
                if est_vram_gb > vram_budget + 0.05 and max_vram_gb > 0:
                    continue
                if est_vram_gb > hw.vram_total_gb and hw.vram_total_gb > 0:
                    continue
                est_ram_gb = round(
                    base_ram_gb
                    + (fp.expert_shard_bytes / GiB if pin_gguf
                       else host_cache_gb * (n_gpus if expert_tier == "nvme" else 1) if expert_tier in ("nvme", "split") else 0.0)
                    + n_gpus * (ple_gb if ple_ram_resident else ple_cache_mb / 1024.0 if ple_gb > 0 else 0.0),
                    2,
                )

                # The trainer preloads the dataset's own table rows (PLETable.preload), so a step reads next to none
                sim_ple_mb = ple_cache_mb if prefix_cache_layer else int(ple_gb * 1024)

                # Evaluate precision candidates (BF16 vs FP16-acc on consumer GPUs in fast/turbo).
                # FP16-acc only when its simulated speedup s beats margin * k, where k is the measured token
                # multiplier FP16-acc needs to match BF16's loss (precision.choose_f16). No probe -> BF16.
                chosen_f16 = f16_candidates[0]
                f16_speedup = 0.0
                f16_k = 0.0
                sim = simulate_step(
                    fp, hw,
                    expert_tier=expert_tier,
                    slots=slots,
                    host_cache_gb=host_cache_gb,
                    dense_offload=dense_offload,
                    use_f16=chosen_f16,
                    act_device=act_device,
                    act_quant=act_quant,
                    recompute_mids=recompute_mids,
                    opt_cpu=opt_cpu,
                    tokens_per_step=T,
                    tokens_per_micro=micro_t,
                    ple_ram_resident=ple_ram_resident,
                    ple_cache_mb=sim_ple_mb,
                    prefix_cache_layer=prefix_cache_layer,
                    fwd_topm=fwd_topm,
                    bwd_topk_mass=bwd_topk_mass,
                    train_topk=train_topk,
                    sel_bp=sel_bp,
                    rank=rank,
                    expert_lora_k=expert_lora_k,
                )
                if len(f16_candidates) > 1:
                    sim_f16 = simulate_step(
                        fp, hw,
                        expert_tier=expert_tier,
                        slots=slots,
                        host_cache_gb=host_cache_gb,
                        dense_offload=dense_offload,
                        use_f16=True,
                        act_device=act_device,
                        act_quant=act_quant,
                        recompute_mids=recompute_mids,
                        opt_cpu=opt_cpu,
                        tokens_per_step=T,
                        tokens_per_micro=micro_t,
                        ple_ram_resident=ple_ram_resident,
                        ple_cache_mb=sim_ple_mb,
                        prefix_cache_layer=prefix_cache_layer,
                        fwd_topm=fwd_topm,
                        bwd_topk_mass=bwd_topk_mass,
                        train_topk=train_topk,
                        sel_bp=sel_bp,
                        rank=rank,
                        expert_lora_k=expert_lora_k,
                    )
                    f16_speedup = sim_f16.tok_s / max(1e-9, sim.tok_s)
                    use_it, k = choose_f16(f16_speedup, f16_probe, horizon_tokens)
                    f16_k = k if k is not None else 0.0
                    if use_it:
                        chosen_f16 = True
                        sim = sim_f16

                # Small tie-breaker favoring lossless bf16 activations when within 1.5% speed,
                # and favoring RAM headroom when uncompressed acts would push RAM past 88% of budget.
                # Not on the nvme tier: there the RAM comes out of the expert cache, and a near-tie in the model is a loss.
                quality_mult = 1.015 if act_quant == "bf16" and expert_tier != "nvme" else 1.0
                ram_headroom_mult = 0.96 if (ram_budget > 0 and est_ram_gb > ram_budget * 0.88 and act_quant != "int4") else 1.0
                score = sim.tok_s * quality_mult * ram_headroom_mult

                plan = TrainingPlan(
                    preset=preset,
                    expert_tier=expert_tier,
                    use_f16=chosen_f16,
                    dense_offload=dense_offload,
                    opt_cpu=opt_cpu,
                    pin_gguf=pin_gguf,
                    host_cache_gb=host_cache_gb,
                    slots=slots,
                    reserve_gb=reserve_gb,
                    act_device=act_device,
                    act_quant=act_quant,
                    recompute_mids=recompute_mids,
                    tokens_per_step=T,
                    tokens_per_micro=micro_t,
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
                    est_tok_s=sim.tok_s,
                    est_disk_gb_per_step=round(sim.disk_gb, 1),
                    bottleneck=sim.bottleneck,
                    ram_budget_gb=round(ram_budget, 2),
                    est_act_ram_gb=round(n_gpus * act_ram_gb, 2),
                    est_page_cache_gb=est_page_cache_gb,
                    f16_speedup=round(f16_speedup, 3),
                    f16_k=round(f16_k, 3) if f16_k != float("inf") else f16_k,
                )
                candidates.append((expert_tier != "nvme", score, plan))

    # Never spill weights to NVMe disk if any feasible RAM/GPU-resident plan exists;
    # among feasible plans in that tier class, pick the one maximizing pipeline throughput.
    best_plan: TrainingPlan | None = None
    if candidates:
        # a plan past the RAM budget is OOM-killed (or reclaim-throttled) mid-run: only when nothing fits is one returned,
        # and then the trainer refuses it (TrainingPlan.ram_overcommit_gb)
        fitting = [c for c in candidates if c[2].ram_overcommit_gb() <= 0.25]
        candidates = fitting or candidates
        non_disk = [c for c in candidates if c[0]]
        pool = non_disk if non_disk else candidates
        best = max(pool, key=lambda c: c[1])
        if not non_disk:
            # NVMe reads are the least certain term of the model: within 3%, take the plan that reads least
            best = min((c for c in pool if c[1] >= 0.97 * best[1]), key=lambda c: (c[2].est_disk_gb_per_step, -c[1]))
        best_plan = best[2]

    if best_plan is None:
        # Extreme fallback (e.g., tiny synthetic VRAM cap): force dense_offload + cpu:int4/bf16
        T = t_candidates[-1]
        micro_t = min(tokens_per_micro, T)
        use_f16_fb = f16_candidates[0]
        reserve_gb = _estimate_reserve_gb(fp, dims, T, micro_t, True, vram_budget, sel_bp=sel_bp)
        opt_cpu = lora_state_gb > max(0.8, 0.25 * max(1.0, vram_budget - reserve_gb))
        vram_used_fixed = head_gb + (lora_state_gb * 0.5 if opt_cpu else lora_state_gb)
        free_for_slots_gb = max(0.5, vram_budget - reserve_gb - vram_used_fixed)
        slots = max(fp.top_k * 2, min(total_active_experts, int((free_for_slots_gb * GiB) // max(1, fp.slot_bytes))))
        act_quant = "int4" if fp.stream_dim % 64 == 0 else "bf16"
        act_ram_gb = (active_accesses * fp.stream_dim * (0.54 if act_quant == "int4" else 2.0) * T * 1.15) / GiB
        act_ram_gb = (act_ram_gb + _hc_y_ram_gb(fp, T)) * act_slack
        base_ram_gb = n_gpus * (proc_ram_gb + act_ram_gb + dense_gb + (lora_state_gb * 0.5 if opt_cpu else 0.0))
        avail_expert_ram_gb = max(0.0, ram_budget - base_ram_gb)
        host_cache_gb = round(min(active_expert_bytes / GiB, max(0.5, avail_expert_ram_gb * 0.85 / n_gpus)), 1)
        sim = simulate_step(
            fp, hw, expert_tier="nvme", slots=slots, host_cache_gb=host_cache_gb, dense_offload=True,
            use_f16=use_f16_fb, act_device="cpu", act_quant=act_quant, recompute_mids=True, opt_cpu=opt_cpu,
            tokens_per_step=T, tokens_per_micro=micro_t, prefix_cache_layer=prefix_cache_layer,
            fwd_topm=fwd_topm, bwd_topk_mass=bwd_topk_mass, train_topk=train_topk, sel_bp=sel_bp,
            rank=rank, expert_lora_k=expert_lora_k,
        )
        best_plan = TrainingPlan(
            preset=preset, expert_tier="nvme", use_f16=use_f16_fb, dense_offload=True, opt_cpu=opt_cpu,
            pin_gguf=False, host_cache_gb=host_cache_gb, slots=slots, reserve_gb=reserve_gb,
            act_device="cpu", act_quant=act_quant, recompute_mids=True, tokens_per_step=T,
            tokens_per_micro=micro_t, moe_chunk=moe_chunk, ple_ram_resident=False, ple_cache_mb=192,
            bwd_topk_mass=bwd_topk_mass, fwd_topm=fwd_topm, train_topk=train_topk, sel_bp=sel_bp,
            sel_mode=sel_mode, prefix_cache_layer=prefix_cache_layer,
            est_vram_gb=round(vram_used_fixed + (slots * fp.slot_bytes) / GiB + reserve_gb * 0.70, 2),
            est_ram_gb=round(base_ram_gb + n_gpus * host_cache_gb, 2),
            est_tok_s=sim.tok_s, est_disk_gb_per_step=round(sim.disk_gb, 1), bottleneck=sim.bottleneck,
            ram_budget_gb=round(ram_budget, 2), est_act_ram_gb=round(n_gpus * act_ram_gb, 2),
        )

    return best_plan


@dataclass
class GpuPlans:
    """A data-parallel run: one plan and one share of the step's tokens per GPU."""
    plans: list[TrainingPlan]
    shares: list[float]
    tokens_per_step: int  # over all GPUs
    keep: list[int] = field(default_factory=list)  # set when a part of the GPUs is estimated to be faster than all of them
    keep_tok_s: float = 0.0
    alone_tokens_per_step: int = 0  # set when the step is smaller than one GPU would get

    def ram_overcommit_gb(self) -> float:
        return max(p.ram_overcommit_gb() for p in self.plans)

    @property
    def step_s(self) -> float:
        return max(p.tokens_per_step / max(1e-9, p.est_tok_s) for p in self.plans)

    @property
    def est_tok_s(self) -> float:
        return round(self.tokens_per_step / max(1e-9, self.step_s), 1)


PROC_RAM_GB = 4.5  # per process of a multi-GPU run, besides activations and experts (Qwen4, 2x T4)
ACT_ARENA_SLACK = 1.25  # its activation arena, sized for the longest step, relative to the planned step's activations
MIN_SHARE = 0.02  # a GPU that would only slow the step down still gets some work; the plan says to leave it out


def _even_shares(cost: list[tuple[float, float]], total: float) -> list[float]:
    """Shares of ``total`` tokens that let GPUs with step times ``a + b * tokens`` finish together."""
    on = list(range(len(cost)))
    while True:
        t = (total + sum(cost[i][0] / cost[i][1] for i in on)) / sum(1.0 / cost[i][1] for i in on)
        late = [i for i in on if (t - cost[i][0]) / cost[i][1] < MIN_SHARE * total]
        if not late or len(late) == len(on):
            break
        on = [i for i in on if i not in late]
    raw = [max(MIN_SHARE, (t - a) / b / total) if i in on else MIN_SHARE for i, (a, b) in enumerate(cost)]
    return [r / sum(raw) for r in raw]


def plan_gpus(fp: ModelFootprint, hws: list[HardwareProfile], *, tokens_per_step: int = 0, max_vram_gb: list[float] | None = None,
              **kw) -> GpuPlans:
    """Plan a data-parallel run on ``hws`` (``ruskin/parallel.py``); ``kw`` goes to :func:`auto_plan`.

    The step keeps the size that the largest GPU alone would get, so results stay comparable, unless only a smaller one
    keeps the experts in RAM. Equal cards get equal shares, others such that they should finish together. The processes
    share the experts in host RAM, so all use the same tier for them: the one that the most demanding GPU needs."""
    n = len(hws)
    caps = max_vram_gb or [0.0] * n
    cpus = max(1, hws[0].cpu_count // n)
    hw_n = [replace(h, cpu_count=cpus, page_copy_gbs=h.effective_page_copy_gbs * min(1.0, h.cpu_count / (4.0 * n))) for h in hws]
    same = all(h.gpu_name == hws[0].gpu_name and abs(h.vram_free_gb - hws[0].vram_free_gb) < 0.5 and c == caps[0]
               for h, c in zip(hws, caps))

    def one(r, tokens, tier=""):
        return auto_plan(fp, hw_n[r], max_vram_gb=caps[r], tokens_per_step=max(1, round(tokens)), n_gpus=n, only_tier=tier, **kw)

    def solve(total: int) -> GpuPlans:
        shares = [1.0 / n] * n
        if not same:
            cost = []
            for r in range(n):
                lo, hi = one(r, total / (2 * n)), one(r, min(total, 1.5 * total / n))
                t_lo, t_hi = (p.tokens_per_step / max(1e-9, p.est_tok_s) for p in (lo, hi))
                b = max(1e-9, (t_hi - t_lo) / max(1, hi.tokens_per_step - lo.tokens_per_step))
                cost.append((max(0.0, t_lo - b * lo.tokens_per_step), b))
            shares = _even_shares(cost, total)
        plans = [one(r, total * s) for r, s in enumerate(shares)]
        host = {p.expert_tier for p in plans} - {"gpu"}
        if len(host) > 1:
            tier = next(t for t in ("nvme", "page_cache", "split", "pinned_ram") if t in host)
            plans = [one(r, total * s, tier) for r, s in enumerate(shares)]
        return GpuPlans(plans, shares, total)

    best = max(range(n), key=lambda i: caps[i] or hws[i].vram_total_gb)
    alone = auto_plan(fp, hws[best], max_vram_gb=caps[best], tokens_per_step=tokens_per_step, **kw)

    def pruned(gp: GpuPlans) -> GpuPlans:
        """Note a part of the GPUs that should be clearly faster than all (a slow one still streams every expert), or that
        fits in RAM when all of them do not."""
        over = gp.ram_overcommit_gb() > 0.25
        options = [(best,), tuple(i for i, s in enumerate(gp.shares) if s > 1.5 * MIN_SHARE)]
        for ids in options:
            if not 0 < len(ids) < n:
                continue
            p = (alone if ids == (best,) else
                 plan_gpus(fp, [hws[i] for i in ids], max_vram_gb=[caps[i] for i in ids], tokens_per_step=tokens_per_step, **kw))
            if p.ram_overcommit_gb() <= 0.25 and (over or p.est_tok_s > 1.1 * gp.est_tok_s) and p.est_tok_s > gp.keep_tok_s:
                gp.keep, gp.keep_tok_s = list(ids), p.est_tok_s
        return gp

    if tokens_per_step:
        return pruned(solve(tokens_per_step))
    gp = solve(alone.tokens_per_step)

    def poor(gp: GpuPlans) -> bool:
        return gp.ram_overcommit_gb() > 0.25 or (alone.expert_tier != "nvme" and any(p.expert_tier == "nvme" for p in gp.plans))

    if poor(gp):
        for total in (alone.tokens_per_step * k // 8 for k in (6, 4, 3, 2)):
            less = solve(total) if total >= 2048 * n else gp  # the activations of a smaller step leave more RAM
            if not poor(less):
                less.alone_tokens_per_step = alone.tokens_per_step
                return pruned(less)
    return pruned(gp)


def format_gpu_plans(gp: GpuPlans, hws: list[HardwareProfile], fp: ModelFootprint) -> str:
    lines = [f"Several GPUs [experimental, data parallel]: ~{gp.tokens_per_step} tok/step in total, est ~{gp.est_tok_s:.0f} tok/s"]
    for i, (p, h, s) in enumerate(zip(gp.plans, hws, gp.shares)):
        lines.append(f"  GPU {i} : {h.gpu_name}, {s:.0%} of the tokens | tier={p.expert_tier} slots={p.slots} "
                     f"({p.slots * fp.slot_bytes / GiB:.1f} GiB) | act={p.act_device}:{p.act_quant} | est VRAM ~{p.est_vram_gb:.1f} GiB, "
                     f"~{p.est_tok_s:.0f} tok/s")
    if gp.alone_tokens_per_step > gp.tokens_per_step and not gp.keep:
        lines.append(f"  NOTE: {gp.tokens_per_step} tokens per step, not {gp.alone_tokens_per_step} as on one GPU, so that {len(hws)} processes "
                     f"fit in RAM: {gp.alone_tokens_per_step / gp.tokens_per_step:.1f}x as many updates per epoch. "
                     "--tokens-per-step sets the size.")
    if gp.keep:
        why = "all together do not fit in RAM" if gp.ram_overcommit_gb() > 0.25 else "estimated to be faster without the rest"
        lines.append(f"  WARNING: only GPU {', '.join(map(str, gp.keep))} will be used (~{gp.keep_tok_s:.0f} tok/s): {why}")
    if any(p.expert_tier == "nvme" for p in gp.plans):
        lines.append("  WARNING: the experts do not fit in RAM. Every GPU reads all of them from the same disk, so more GPUs "
                     "may not be faster than one.")
    return "\n".join(lines)


def estimate_run(fp: ModelFootprint, plan: TrainingPlan, total_steps: int, tokens_per_step: float) -> tuple[float, float]:
    """Return ``(est_seconds, est_disk_read_gb)`` for a training run."""
    total_tokens = max(1.0, total_steps * tokens_per_step)
    est_s = total_tokens / max(1.0, plan.est_tok_s)
    if plan.expert_tier != "nvme":
        return est_s, 0.0
    disk_gb = total_steps * max(0.0, plan.est_disk_gb_per_step)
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


def _precision_label(hw: HardwareProfile, plan: TrainingPlan) -> str:
    if hw.cc_major < 8:
        return "fp16-fp32acc" if plan.use_f16 else "fp16"
    return "fp16-acc" if plan.use_f16 else "bf16"


def _tier_summary(plan: TrainingPlan) -> str:
    if plan.expert_tier == "gpu":
        return "100% GPU-resident experts (zero host streaming)"
    if plan.expert_tier == "pinned_ram":
        return "Pinned RAM experts (zero-copy PCIe DMA, zero disk reads)"
    if plan.expert_tier == "split":
        return f"Part of every layer's experts fixed on the GPU, the rest in {plan.host_cache_gb:.1f} GiB pinned RAM (zero disk reads)"
    if plan.expert_tier == "page_cache":
        return f"OS page-cache experts (~{plan.est_page_cache_gb:.1f} GiB reclaimable file cache, zero NVMe spill)"
    return f"NVMe io_uring O_DIRECT + {plan.host_cache_gb:.1f} GiB pinned host cache"


def _header_lines(fp: ModelFootprint, hw: HardwareProfile) -> list[str]:
    cal = "calibrated via `ruskin bench`" if hw.bench_measured else "estimated (run `ruskin bench` to calibrate)"
    return [
        f"Hardware : {hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, "
        f"{hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB RAM, cc {hw.cc_major}.{hw.cc_minor}) [{cal}]",
        f"Model    : arch={fp.arch}, {fp.n_layers} layers ({fp.n_accesses} accesses), hidden={fp.hidden} "
        f"(stream={fp.stream_dim}), {fp.n_experts} experts top-{fp.top_k}",
        f"Footprint: total={fp.total_bytes / GiB:.2f} GiB | experts={fp.expert_bytes / GiB:.2f} GiB | "
        f"dense={fp.dense_bytes / GiB:.2f} GiB | head={fp.head_bytes / GiB:.2f} GiB"
        + (f" | PLE={fp.ple_bytes / GiB:.2f} GiB" if fp.ple_bytes else ""),
        f"Disk     : {hw.disk_gbs:.2f} GiB/s expert reads"
        + (f", {hw.disk_iops / 1000:.0f}k scattered reads/s" if hw.disk_iops else "")
        + (" [measured on the model's drive]" if hw.disk_measured else " [not measured on this model's drive]"),
    ]


def format_plan(fp: ModelFootprint, hw: HardwareProfile, plan: TrainingPlan) -> str:
    prec = _precision_label(hw, plan)
    ram_str = f"~{plan.est_ram_gb:.1f} GiB"
    if plan.est_page_cache_gb > 0:
        ram_str += f" (+ ~{plan.est_page_cache_gb:.1f} GiB OS page cache)"
    lines = _header_lines(fp, hw) + [
        f"Plan [{plan.preset}]: tier={plan.expert_tier} | slots={plan.slots} ({plan.slots * fp.slot_bytes / GiB:.2f} GiB) | "
        f"dense_offload={plan.dense_offload} | precision={prec} | opt_cpu={plan.opt_cpu}",
        f"  Memory : est VRAM ~{plan.est_vram_gb:.1f} GiB | est RAM {ram_str} | "
        f"act={plan.act_device}:{plan.act_quant} (recompute_mids={plan.recompute_mids})"
        + (f" | host_cache={plan.host_cache_gb:.1f} GiB" if plan.host_cache_gb else "")
        + (" | pin_gguf=True" if plan.pin_gguf else "")
        + (f" | PLE={'RAM' if plan.ple_ram_resident else f'{plan.ple_cache_mb}MiB-cache'}" if fp.ple_bytes else ""),
        f"  Step   : target ~{plan.tokens_per_step} tok/step (micro={plan.tokens_per_micro}, moe_chunk={plan.moe_chunk})"
        + (f" | prefix_cache=L{plan.prefix_cache_layer}" if plan.prefix_cache_layer else "")
        + (f" | bwd_topk={plan.bwd_topk_mass} fwd_topm={plan.fwd_topm} train_topk={plan.train_topk} sel_bp={plan.sel_bp}"
           if plan.preset != "standard" else ""),
        f"  Est    : ~{plan.est_tok_s:.0f} tok/s (pipeline model; bottleneck={plan.bottleneck}"
        + (f", ~{plan.est_disk_gb_per_step:.0f} GiB/step NVMe)" if plan.est_disk_gb_per_step > 0 else ")"),
    ]
    return "\n".join(lines)


def format_plan_summary(fp: ModelFootprint, hw: HardwareProfile, plans: list[TrainingPlan]) -> str:
    """Concise, deduplicated multi-preset comparison table for `ruskin plan <model>`."""
    if len(plans) == 1:
        return format_plan(fp, hw, plans[0])
    lines = _header_lines(fp, hw)
    lines.append("")
    hdr = f"{'Preset':<8} {'Est Speed':>11} {'Precision':<12} {'Tier':<11} {'VRAM':>8} {'Process RAM':>13} {'NVMe/step':>10}  {'Notes'}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for p in plans:
        prec = _precision_label(hw, p)
        nvme = f"~{p.est_disk_gb_per_step:.0f} GiB" if p.est_disk_gb_per_step > 0 else "0 GiB"
        notes = []
        if p.preset == "standard":
            notes.append("full routing")
        elif p.preset == "fast":
            notes.append("full depth, fewer experts per token")
        if p.act_quant != "bf16":
            notes.append(f"{p.act_quant} stored activations (lossy)")
        if p.f16_speedup > 0 and p.f16_k > 0:
            notes.append(f"fp16-acc {p.f16_speedup:.2f}x vs 1.1*k={1.1 * p.f16_k:.2f}")
        if p.est_page_cache_gb > 0:
            notes.append(f"+{p.est_page_cache_gb:.1f} GiB page cache")
        if p.host_cache_gb > 0:
            notes.append(f"{p.host_cache_gb:.1f} GiB host cache")
        if p.dense_offload:
            notes.append("dense_offload")
        if p.ram_overcommit_gb() > 0.25:
            notes.append(f"OVER RAM BUDGET (+{p.ram_overcommit_gb():.1f} GiB)")
        lines.append(
            f"{p.preset:<8} {f'~{p.est_tok_s:.0f} tok/s':>11} {prec:<12} {p.expert_tier:<11} "
            f"{f'~{p.est_vram_gb:.1f} GiB':>8} {f'~{p.est_ram_gb:.1f} GiB':>13} {nvme:>10}  {', '.join(notes)}"
        )
    lines.append("")
    p0 = plans[0]
    lines.append(f"Placement : {_tier_summary(p0)}")
    if fp.ple_bytes:
        ple_note = "RAM-resident" if p0.ple_ram_resident else f"disk-backed ({p0.ple_cache_mb} MiB direct-mapped cache)"
        lines.append(f"PLE table : {fp.ple_bytes / GiB:.2f} GiB ({ple_note})")
    step_parts = []
    for p in plans:
        desc = f"~{p.tokens_per_step} tok/step (micro={p.tokens_per_micro}, act={p.act_device}:{p.act_quant})"
        if not step_parts or step_parts[-1][1] != desc:
            step_parts.append((p.preset, desc))
    if len(step_parts) == 1:
        lines.append(f"Step size : {step_parts[0][1]}")
    else:
        lines.append("Step size : " + " | ".join(f"{name} {desc}" for name, desc in step_parts))
    probe_cands = [p for p in plans if p.f16_speedup >= 1.25 and p.f16_k <= 0]
    if probe_cands:
        best_s = max(p.f16_speedup for p in probe_cands)
        lines.append(f"Precision : BF16 default (fp16-acc est. {best_s:.2f}x; run `ruskin precision-probe` to verify quality)")
    return "\n".join(lines)
