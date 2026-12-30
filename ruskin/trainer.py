"""Main training engine for ruskin (library API + CLI backend).

Handles Qwen4-35B, Inkling 2 Mini, Qwen3.5/3.6 (35B/122B/397B), Qwen3-Next, and Qwen3-MoE directly from GGUF,
with automatic hardware planning, dynamic NVMe telemetry, checkpoint/resume, and optional WandB logging.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import math
import os
import random
import signal
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import psutil
import torch

from . import ggml
from .arch import qwen4
from .arch.layers import FLA_FUSED, _gpu_supports_fla
from .arch.model import (
    GU_KEEP_LAYERS,
    TAPE_LAYERS,
    Model,
    Timer,
    layer_major_eval,
    layer_major_step,
    lm_loss,
    loss_rows,
    load_lora_state,
    row_losses,
    save_lora_state,
)
from .data import encode_chat, load_hf_dataset, load_jsonl, load_tokenizer, scored_token_count
from .doctor import check_cuda_support, default_compute_dtype, parse_device
from .export import export_gguf_lora, load_adapter_weights, save_adapter_weights
from .gguf_file import GGUFModel
from .hf_hub import resolve_model_path
from ._env import env_bool, env_float, env_int, resolve_preset
from .kernels import f16 as f16_mod
from .precision import load_probe, probe_key
from .disk_probe import with_model_disk
from .parallel import MAX_SHARE_GROWTH, SOLO, Balancer, Comm, PeerFailed, UseFewer, check_supported, launch, parse_devices, split_examples
from .planner import auto_plan, detect_hardware, estimate_run, format_duration, format_gpu_plans, format_plan, inspect_gguf, plan_gpus
from .runtime.host_tier import HostTier
from .runtime.offload_adam import OffloadAdamW
from .runtime.packed import pack_micros
from .runtime.prefix_cache import PrefixCacheReader, build_prefix_cache, loss_norm, make_indexed_step
from .runtime.shared_pool import SharedExperts
from .runtime.streaming import StreamingExperts, split_host_slots, split_static
from .select import select as select_experts, share as select_share


def _nvme_block_dev(path: str) -> str | None:
    """Resolve the NVMe block device name backing ``path`` (e.g. ``nvme0n1``), or None if not NVMe."""
    try:
        st = os.stat(path)
        maj, min_ = os.major(st.st_dev), os.minor(st.st_dev)
        sys_dev = os.path.realpath(f"/sys/dev/block/{maj}:{min_}")
        name = os.path.basename(sys_dev)
        # Partition (e.g. nvme0n1p2) -> parent block device (nvme0n1)
        parent = os.path.basename(os.path.dirname(sys_dev))
        if parent.startswith("nvme"):
            return parent
        return name if name.startswith("nvme") else None
    except OSError:
        return None


def _nvme_read_gb(dev: str | None) -> float:
    if not dev:
        return float("nan")
    try:
        return int(open(f"/sys/block/{dev}/stat").read().split()[2]) * 512 / (1 << 30)
    except OSError:
        return float("nan")


def _nvme_temp_c(dev: str | None) -> float:
    if not dev:
        return float("nan")
    ctrl = dev.split("n")[0] if "n" in dev else "nvme0"
    for f in glob.glob(f"/sys/class/nvme/{ctrl}/hwmon*/temp1_input"):
        try:
            return int(open(f).read()) / 1000.0
        except OSError:
            pass
    return float("nan")


def _on_ac() -> bool | None:
    for d in Path("/sys/class/power_supply").glob("*"):
        try:
            if (d / "type").read_text().strip() == "Mains":
                return (d / "online").read_text().strip() == "1"
        except OSError:
            pass
    return None


def _rss_anon_gb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return float("nan")


@torch.no_grad()
def head_argmax(model: Model, h: torch.Tensor, chunk: int = 16384, blocks=None) -> torch.Tensor:
    hf = model.final_hidden(h, blocks=blocks).float()
    best_v = torch.full((hf.shape[0],), -float("inf"), device=h.device)
    best_i = torch.zeros(hf.shape[0], dtype=torch.long, device=h.device)
    head = model.head
    raw = head.raw.view(-1, ggml.row_bytes(head.qtype, head.k))
    V = model.c.unpadded_vocab if (0 < model.c.unpadded_vocab < raw.shape[0]) else raw.shape[0]
    for v0 in range(0, V, chunk):
        v1 = min(V, v0 + chunk)
        z = hf @ ggml.dequantize(raw[v0:v1], head.qtype, head.k, torch.float32).t()
        v, i = z.max(-1)
        better = v > best_v
        best_v, best_i = torch.where(better, v, best_v), torch.where(better, i + v0, best_i)
    return best_i


PACK_MICROS = env_bool("PACK_MICROS", True)  # padding-free training rows where the model supports them
PLE_ROWS_GB = env_float("PLE_ROWS_GB", 4.0)  # at most this much RAM for the dataset's own PLE table rows; 0 disables
PACK_TOKENS = env_int("PACK_TOKENS", 4096)  # per packed row: longer ones save little time and raise peak VRAM


def evaluate(model: Model, provider, examples, tokens_per_micro: int, pad_id: int, micro_cost: int = 256,
             token_mean: bool = False, cache: PrefixCacheReader | None = None, comm: Comm = SOLO,
             shares: list[float] | None = None) -> dict:
    """With several GPUs, each evaluates its part of ``examples`` and all get the result over the whole."""
    idx = list(range(len(examples)))
    norm = loss_norm(examples)
    if comm.size > 1:
        idx = split_examples([len(ex[0]) for ex in examples], shares)[comm.rank]
    micros, micro_ex_ids = make_indexed_step([examples[i] for i in idx], idx, tokens_per_micro, pad_id, token_mean, micro_cost, norm)
    stats = {"correct": 0, "tokens": 0, "exact": 0, "n": 0}
    dev = model._device

    def loss_fn(m, h, blocks=None):
        mb = micros[m]
        loss, _ = lm_loss(model, h, mb.ids, mb.weights, grad=False, blocks=blocks)
        w = mb.weights[:, 1:].to(dev)
        mask = w > 0
        b_masked = [b[:, :-1][mask] for b in blocks] if blocks is not None else None
        pred = head_argmax(model, h[:, :-1][mask], blocks=b_masked)
        ok = torch.zeros_like(w, dtype=torch.bool)
        ok[mask] = pred == mb.ids[:, 1:].to(dev)[mask]
        stats["correct"] += ok.sum().item()
        stats["tokens"] += mask.sum().item()
        stats["exact"] += ((ok | ~mask).all(1)).sum().item()
        stats["n"] += mask.shape[0]
        return loss

    loss, i = 0.0, 0
    while i < len(micros):
        j, n = i, 0
        while j < len(micros) and (j == i or n + micros[j].ids.numel() <= 16384):
            n += micros[j].ids.numel()
            j += 1
        fn = (lambda m, h, blks=None, i=i: loss_fn(i + m, h, blks)) if model.c.arch == "inkling2_loop" else (lambda m, h, i=i: loss_fn(i + m, h))
        inputs = ([cache.load_microbatch(ex_ids) for ex_ids in micro_ex_ids[i:j]]
                  if cache is not None else [mb.ids for mb in micros[i:j]])
        loss = loss + layer_major_eval(model, inputs, fn, provider, batched_ffn=True, pad_id=pad_id,
                                       lengths=[mb.lengths for mb in micros[i:j]])
        i = j
    if comm.size > 1:
        parts = comm.exchange((float(loss), stats))
        loss = sum(x for x, _ in parts)
        stats = {k: sum(st[k] for _, st in parts) for k in stats}
    return {
        "eval_loss": float(loss),
        "eval_tok_acc": stats["correct"] / max(1, stats["tokens"]),
        "eval_exact": stats["exact"] / max(1, stats["n"]),
    }


@dataclass
class TrainConfig:
    model: str
    data: str
    out: str
    eval_data: str = ""
    preset: str = "standard"
    thinking: bool = False
    layers: int = 0
    steps: int = 0
    epochs: float = 0.0
    time_budget_min: float = 0.0  # >0: stop after this much wall time (load + prefix build count, eval does not)
    examples: int = 0  # 0 = auto from tokens_per_step
    tokens_per_step: int = 0  # 0 = auto from planner
    max_step_tokens: int = 0  # 0 = no hard cap per step
    tokens_per_micro: int = 0
    max_examples: int = 0
    max_len: int = 1024
    loss_on: str = "all_assistant"
    truncate: bool = False
    lr: float = 2e-4
    warmup: int = 10
    rank: int = 16
    alpha: float = 32.0
    token_mean: bool = False
    micro_cost: int = 256
    device: str = "cuda"
    devices: str = ""  # EXPERIMENTAL: several GPUs, e.g. "0,1" or "all" (parallel.py); replaces ``device``
    # Optional explicit hardware overrides (None / 0 = auto from planner)
    max_ram_gb: float = 0.0
    max_vram_gb: float = 0.0
    slots: int = 0
    reserve_gb: float = 0.0
    dense_offload: bool | None = None
    host_cache_gb: float | None = None
    pin_gguf: bool | None = None
    opt_cpu: bool | None = None
    use_f16: bool | None = None
    act_device: str = ""
    act_quant: str = ""
    recompute_mids: bool | None = None
    moe_chunk: int = 0
    disk_threads: int = 8
    # Routed expert LoRA
    expert_lora_k: int = 0
    expert_lora_rank: int = 16
    expert_lora_select: str = "top"
    profile_n: int = 128
    expert_lora_from: str = ""
    routing_from: str = ""
    # Approximation overrides (None = use preset)
    bwd_topk_mass: int | None = None
    fwd_topm: int | None = None
    train_topk: int | None = None
    sel_bp: float | None = None
    sel_mode: str = ""
    prefix_cache_layer: int | None = None
    prefix_cache_dir: str = ""
    # Checkpointing & eval
    eval_every: int = 50
    eval_n: int = 64
    save_every: int = 50
    ckpt_every: int = 25
    resume: bool = False
    force: bool = False
    auto_export: bool = True
    init_lora: str = ""
    seed: int = 0
    wandb_project: str = ""


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg and ("cuda" in msg or "triton" in msg or "hip" in msg)
    return False


def _extra_step_reserve_gb(
    worst_step_tokens: int,
    planned_tokens_per_step: int,
    stream_dim: int,
    hidden: int,
    vram_total_gb: float,
    sel_bp: float = 0.5,
) -> float:
    """Extra VRAM cushion when variable-length dataset batches can exceed ``planned_tokens_per_step``."""
    extra_toks = max(0, worst_step_tokens - planned_tokens_per_step)
    if extra_toks <= 0:
        return 0.0
    # Live layer-boundary activations/grads + MoE/allocator drift proportional to tail token excess. Peak VRAM
    # grows ~1.6x faster per token under full backprop (Qwen4 standard vs fast: 2.15 vs 1.38 GiB per 16k tokens).
    bwd_scale = 1.0 + 0.6 * max(0.0, min(1.0, sel_bp) - 0.5)
    extra_bytes = extra_toks * (10 * stream_dim + 4 * hidden) * 1.25 * bwd_scale
    extra_gb = extra_bytes / (1 << 30)
    if vram_total_gb > 0 and vram_total_gb <= 10.0:
        # On 8 GB cards, allocator fragmentation amplifies tail-batch spikes; add a small floor.
        extra_gb = max(extra_gb, 0.25)
    return round(min(extra_gb, 1.0), 2)


def _resolve_expert_slots(
    *,
    plan_slots: int,
    plan_reserve_gb: float,
    cfg_slots: int,
    cfg_reserve_gb: float,
    free_vram_bytes: int,
    slot_bytes: int,
    expert_lora_bytes: int,
    max_slots: int,
    min_slots: int,
    extra_reserve_gb: float = 0.0,
) -> tuple[int, float, str | None]:
    """Compute final GPU expert-pool slot count, effective reserve GiB, and an optional warning.

    Rules:
    - Explicit ``cfg_slots`` overrides everything.
    - ``cfg_reserve_gb`` NEVER lifts the planner's ``plan_slots`` cap or reduces the reserve below
      ``plan_reserve_gb`` (asking for headroom must never allocate *more* slots than the plan).
    - ``extra_reserve_gb`` accounts for worst-case variable-length steps exceeding ``plan.tokens_per_step``.
    """
    note = None
    if cfg_slots:
        eff_reserve = cfg_reserve_gb or plan_reserve_gb
        return cfg_slots, eff_reserve, None
    if cfg_reserve_gb > 0 and cfg_reserve_gb < plan_reserve_gb:
        note = (
            f"note: --reserve-gb {cfg_reserve_gb:.2f} is below planner activation reserve "
            f"({plan_reserve_gb:.2f} GiB); keeping plan reserve and cap ({plan_slots} slots; "
            f"pass --slots N to override)"
        )
    eff_reserve = max(plan_reserve_gb, cfg_reserve_gb) + max(0.0, extra_reserve_gb)
    live_slots = int((free_vram_bytes - eff_reserve * (1 << 30) - expert_lora_bytes) // max(1, slot_bytes))
    n_slots = min(max_slots, plan_slots, max(min_slots, live_slots))
    return n_slots, eff_reserve, note


def _should_auto_pin_gguf(
    *,
    plan_expert_tier: str,
    plan_est_ram_gb: float,
    expert_shard_bytes: int,
    n_slots: int,
    max_slots: int,
    pin_gguf: bool,
    host_cache_gb: float,
    cfg_pin_gguf: bool | None,
    vm_total_bytes: int,
    vm_used_non_cache_bytes: int,
    max_ram_gb: float = 0.0,
    active_working_slots: int = 0,
) -> bool:
    """Decide whether to auto-enable ``pin_gguf=True`` after model build.

    Guards against locking reclaimable page cache (which can starve the desktop / trigger
    systemd-oomd):
    1. Only promotes when the planner itself expected 100% GPU residency (``expert_tier == "gpu"``);
       never overrides an intentional ``page_cache`` or ``nvme`` plan.
    2. Computes headroom from ``total - non_cache_used`` (never ``vm.available``, which counts
       reclaimable GGUF page cache as free until it is page-locked).
    3. Always leaves at least ``max(4.0 GiB, 25% of total RAM)`` unlocked for the OS/desktop,
       plus ``plan_est_ram_gb + 2.0 GiB`` for activations and runtime overhead.
    """
    if (
        plan_expert_tier != "gpu"
        or n_slots >= max_slots
        or (active_working_slots > 0 and n_slots >= int(active_working_slots * 0.95))
        or pin_gguf
        or host_cache_gb > 0
        or cfg_pin_gguf is not None
        or expert_shard_bytes <= 0
        or vm_total_bytes <= 0
    ):
        return False
    GiB = float(1 << 30)
    total_gb = vm_total_bytes / GiB
    used_gb = max(0.0, vm_used_non_cache_bytes / GiB)
    shard_gb = expert_shard_bytes / GiB
    # Require >= 25% of total RAM (and at least 4 GiB) to stay unlocked after pinning.
    min_unlocked_gb = max(4.0, total_gb * 0.25)
    safe_pin_budget_gb = total_gb - used_gb - min_unlocked_gb - max(0.0, plan_est_ram_gb) - 2.0
    if max_ram_gb > 0:
        safe_pin_budget_gb = min(safe_pin_budget_gb, max_ram_gb - max(0.0, plan_est_ram_gb) - 2.0)
    return shard_gb <= safe_pin_budget_gb


def _spare_ram_layers(
    n_layers: int,
    layer_bytes: int,
    act_bytes: int,
    pending_bytes: int,
    available_bytes: int,
    reserve_bytes: int,
    limit_bytes: int = 0,
    own_bytes: int = 0,
) -> int:
    """Layers whose extra ``layer_bytes`` of saved results fit in spare RAM; they only save time, so when in doubt none.

    ``act_bytes`` (the activation arena) and ``pending_bytes`` are still to be allocated. ``available_bytes`` counts page
    cache as free. ``limit_bytes``: the tightest cgroup or user limit (0: none), of which this process already uses
    ``own_bytes``. ``reserve_bytes`` of the machine, and 2 GiB below the limit, stay free."""
    free = available_bytes - reserve_bytes
    if limit_bytes > 0:
        free = min(free, limit_bytes - own_bytes - (2 << 30))
    free -= int(1.1 * act_bytes) + pending_bytes  # 1.1: PinnedArena's headroom
    return max(0, min(n_layers, int(free // max(1, int(1.1 * layer_bytes)))))


def _select_step_batch(
    train: list,
    order: list[int],
    pos: int,
    examples_per_step: int,
    max_step_tokens: int = 0,
) -> tuple[list[int], int]:
    """Slice one step's example indices, respecting ``max_step_tokens`` when > 0."""
    if pos >= len(order) or (max_step_tokens <= 0 and pos + examples_per_step > len(order)):
        random.shuffle(order)
        pos = 0
    if max_step_tokens <= 0:
        batch_indices = order[pos:pos + examples_per_step]
        return batch_indices, pos + len(batch_indices)
    batch_indices: list[int] = []
    tok_sum = 0
    while len(batch_indices) < examples_per_step:
        if pos >= len(order):
            if batch_indices:
                break
            random.shuffle(order)
            pos = 0
        idx = order[pos]
        ex_len = len(train[idx][0])
        if batch_indices and tok_sum + ex_len > max_step_tokens:
            break
        batch_indices.append(idx)
        tok_sum += ex_len
        pos += 1
    return batch_indices, pos


def _peek_step_batch(train: list, order: list[int], pos: int, examples_per_step: int, max_step_tokens: int = 0) -> list[int]:
    """The indices the next ``_select_step_batch`` call will return, without touching the RNG or ``order`` (both are
    checkpointed); empty when that call would reshuffle first."""
    if pos >= len(order) or (max_step_tokens <= 0 and pos + examples_per_step > len(order)):
        return []
    return _select_step_batch(train, order, pos, examples_per_step, max_step_tokens)[0]


def _data_fingerprint(spec: str) -> str:
    if spec.startswith("hf:"):
        return spec
    p = Path(spec).expanduser()
    if not p.exists():
        return spec
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()[:16]}"


def _run_fingerprint(cfg: TrainConfig, g: GGUFModel) -> dict:
    return {
        "model_shards": [(os.path.basename(p), os.path.getsize(p)) for p in g.shards],
        "data": _data_fingerprint(cfg.data),
        "eval_data": _data_fingerprint(cfg.eval_data) if cfg.eval_data else "",
        "max_len": cfg.max_len,
        "loss_on": cfg.loss_on,
        "truncate": cfg.truncate,
        "max_examples": cfg.max_examples,
        "rank": cfg.rank,
        "alpha": cfg.alpha,
        "expert_lora_k": cfg.expert_lora_k,
        "preset": cfg.preset,
        "layers": cfg.layers,
        "seed": cfg.seed,
    }


def _filter_or_truncate(encoded: list[tuple[list[int], list[tuple[int, int]]]],
                        max_len: int, truncate: bool) -> tuple[list[tuple[list[int], list[tuple[int, int]]]], int, int]:
    kept = []
    dropped = 0
    truncated = 0
    for ids, spans in encoded:
        if len(ids) > max_len:
            if truncate:
                ids = ids[:max_len]
                spans = [(s, min(e, max_len)) for s, e in spans if s < max_len and min(e, max_len) > s]
                truncated += 1
            else:
                dropped += 1
                continue
        if scored_token_count(ids, spans) <= 0:
            dropped += 1
            continue
        kept.append((ids, spans))
    return kept, dropped, truncated


def _load_examples(cfg: TrainConfig, tok):
    if cfg.data.startswith("hf:"):
        # Request enough rows to cover train + held-out eval split consistently after deterministic shuffle
        fetch_n = 0
        if cfg.max_examples > 0:
            fetch_n = cfg.max_examples if cfg.eval_data else int(math.ceil(cfg.max_examples * 1.15)) + cfg.eval_n
        rows = load_hf_dataset(cfg.data, max_examples=fetch_n, seed=cfg.seed)
    else:
        rows = load_jsonl(cfg.data)
        rng = random.Random(cfg.seed)
        rng.shuffle(rows)
    if cfg.eval_data:
        held_rows = (
            load_hf_dataset(cfg.eval_data, max_examples=cfg.eval_n, seed=cfg.seed)
            if cfg.eval_data.startswith("hf:")
            else load_jsonl(cfg.eval_data)[: cfg.eval_n]
        )
    else:
        n_eval = min(cfg.eval_n, max(0, len(rows) // 10))
        held_rows, rows = rows[:n_eval], rows[n_eval:]
    if cfg.max_examples > 0:
        rows = rows[: cfg.max_examples]
    enc = lambda r: encode_chat(tok, r, enable_thinking=cfg.thinking, loss_on=cfg.loss_on)
    train_raw = list(map(enc, rows))
    test_raw = list(map(enc, held_rows))
    train, n_drop, n_trunc = _filter_or_truncate(train_raw, cfg.max_len, cfg.truncate)
    test, _, _ = _filter_or_truncate(test_raw, cfg.max_len, cfg.truncate)
    if n_trunc > 0:
        pct = 100.0 * n_trunc / max(1, len(rows))
        print(f"truncated {n_trunc}/{len(rows)} ({pct:.1f}%) training examples to --max-len {cfg.max_len}", flush=True)
    if n_drop > 0:
        pct = 100.0 * n_drop / max(1, len(rows))
        msg = f"dropped {n_drop}/{len(rows)} ({pct:.1f}%) training examples (> --max-len {cfg.max_len} or empty assistant turn)"
        if pct > 5.0:
            warnings.warn(f"{msg} — consider raising --max-len or passing --truncate", RuntimeWarning)
        print(f"WARNING: {msg}" if pct > 5.0 else msg, flush=True)
    if not train:
        if not rows:
            raise ValueError(f"Dataset '{cfg.data}' contains no training examples.")
        raise ValueError(
            f"All {len(rows)} training example(s) were filtered out (> --max-len {cfg.max_len} or empty assistant turn). "
            "Raise --max-len or pass --truncate."
        )
    return train, test


def _choose_rows(allr: torch.Tensor, allw: torch.Tensor, sel_bp: float, sel_mode: str,
                 gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of a step to back-propagate, given every row's loss and loss weight: (keep mask, factor on their weights)."""
    n = allr.numel()
    k = max(1, math.ceil(sel_bp * n))
    if sel_mode == "top":
        keep = torch.zeros(n, dtype=torch.bool, device=allr.device)
        keep[allr.topk(k).indices] = True
        f = torch.where(keep, allw.sum() / allw[keep].sum(), 0.0)
    else:
        if k >= n:
            p_val = torch.ones(n, dtype=allr.dtype, device=allr.device)
            keep = torch.ones(n, dtype=torch.bool, device=allr.device)
        else:
            l = allr.clamp_min(1e-6)
            capped = torch.zeros(n, dtype=torch.bool, device=l.device)
            c_val = torch.ones((), dtype=l.dtype, device=l.device)
            for _ in range(n):
                if capped.all():
                    break
                c_val = (k - capped.sum()) / l[~capped].sum()
                new = ~capped & (c_val * l >= 1)
                if not new.any():
                    break
                capped |= new
            p_val = torch.where(capped, torch.ones_like(l), c_val * l).clamp_max(1.0)
            # Systematic PPS (Madow) sampling over a random permutation:
            # exact marginal inclusion probability p_val[i] (unbiased HT) with deterministic
            # sample size == k (avoids step-to-step batch-size jitter and Triton/fla re-tuning).
            perm = torch.randperm(n, device=allr.device, generator=gen)
            cs = p_val[perm].double().cumsum(0)
            u = torch.rand((), device=allr.device, dtype=torch.float64, generator=gen)
            targets = (u + torch.arange(k, device=allr.device, dtype=torch.float64)) * (cs[-1] / float(k))
            picked = torch.searchsorted(cs, targets).clamp_max(n - 1)
            keep = torch.zeros(n, dtype=torch.bool, device=allr.device)
            keep[perm[picked]] = True
        f = torch.where(keep, 1.0 / p_val, 0.0)
    return keep, f


def _validate_train_config(cfg: TrainConfig) -> None:
    cfg.preset = resolve_preset(cfg.preset)
    if cfg.preset == "turbo":
        raise ValueError(
            "Preset 'turbo' (upper-half suffix-only training) was retired because full-depth '--preset fast' "
            "reaches lower loss faster in wall-clock time. Use '--preset fast' instead "
            "(or pass '--preset fast --prefix-cache-layer <N>' to explicitly freeze lower layers)."
        )
    if cfg.preset not in ("standard", "fast"):
        raise ValueError(f"Unknown preset {cfg.preset!r}; expected 'standard' or 'fast'.")
    if cfg.rank < 1:
        raise ValueError(f"--rank must be >= 1, got {cfg.rank}")
    if cfg.alpha < 0:
        raise ValueError(f"--alpha must be >= 0, got {cfg.alpha}")
    if cfg.lr <= 0 or not math.isfinite(cfg.lr):
        raise ValueError(f"--lr must be > 0, got {cfg.lr}")
    if cfg.max_len < 16:
        raise ValueError(f"--max-len must be >= 16, got {cfg.max_len}")
    if cfg.steps < 0:
        raise ValueError(f"--steps must be >= 0, got {cfg.steps}")
    if cfg.epochs < 0:
        raise ValueError(f"--epochs must be >= 0, got {cfg.epochs}")
    if cfg.time_budget_min < 0:
        raise ValueError(f"--time-budget-min must be >= 0, got {cfg.time_budget_min}")
    if cfg.expert_lora_k < 0:
        raise ValueError(f"--expert-lora-k must be >= 0, got {cfg.expert_lora_k}")
    if cfg.expert_lora_rank < 1:
        raise ValueError(f"--expert-lora-rank must be >= 1, got {cfg.expert_lora_rank}")
    if cfg.sel_bp is not None and not (0.0 < cfg.sel_bp <= 1.0):
        raise ValueError(f"--sel-bp must be in (0, 1], got {cfg.sel_bp}")
    if not cfg.data.startswith("hf:"):
        data_p = Path(cfg.data).expanduser()
        if not data_p.is_file():
            raise FileNotFoundError(f"Training dataset file not found: {data_p}")
    if cfg.eval_data and not cfg.eval_data.startswith("hf:"):
        eval_p = Path(cfg.eval_data).expanduser()
        if not eval_p.is_file():
            raise FileNotFoundError(f"Eval dataset file not found: {eval_p}")


def run_train(cfg: TrainConfig, comm: Comm | None = None) -> dict:
    """Train; ``comm`` is set in the processes that ``parallel.launch`` starts for ``cfg.devices``."""
    _validate_train_config(cfg)
    if comm is None:
        comm = SOLO
        if cfg.devices:
            if cfg.device not in ("", "cuda"):
                raise ValueError("pass either --device or --devices, not both")
            devs = parse_devices(cfg.devices)
            if len(devs) > 1:
                return launch(cfg, devs)
            cfg.device = f"cuda:{devs[0]}"
    dev_idx = parse_device(cfg.device)
    check_cuda_support(dev_idx)
    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)

    # Optional hard CUDA allocator cap (e.g. RUSKIN_ENFORCE_VRAM_CAP=1 with --max-vram-gb 6.0)
    # for simulating smaller GPUs under a real physical OOM ceiling.
    from ._env import env_bool, env_float
    if env_bool("ENFORCE_VRAM_CAP", False):
        cap_gb = cfg.max_vram_gb if cfg.max_vram_gb > 0 else env_float("MAX_VRAM_GB", 0.0)
        if cap_gb > 0:
            _, total_b = torch.cuda.mem_get_info(dev_idx)
            frac = max(0.1, min(1.0, (cap_gb * (1 << 30)) / max(1, total_b)))
            torch.cuda.set_per_process_memory_fraction(frac, dev_idx)
            print(f"note: enforcing hard CUDA VRAM cap of {cap_gb:.2f} GiB ({frac:.1%} of {total_b / (1 << 30):.2f} GiB)", flush=True)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out = Path(cfg.out).expanduser()
    ckpt_path = out / "ckpt.pt"
    ckpt = None
    if cfg.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--resume was specified, but no checkpoint exists at {ckpt_path}. "
                "Remove --resume to start a fresh run."
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if cfg.expert_lora_k or cfg.expert_lora_from:
            cfg.expert_lora_from = str(out / "expert_lora.json")

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    resolved_model = resolve_model_path(cfg.model)
    g = GGUFModel(resolved_model)
    fingerprint = _run_fingerprint(cfg, g)
    if ckpt is not None and "fingerprint" in ckpt and not cfg.force:
        prev_fp = {**ckpt["fingerprint"], "preset": resolve_preset(ckpt["fingerprint"].get("preset", ""))}
        diffs = [k for k in fingerprint if prev_fp.get(k) != fingerprint[k]]
        if diffs:
            detail = "; ".join(f"{k}: checkpoint={prev_fp.get(k)!r} vs current={fingerprint[k]!r}" for k in diffs)
            raise ValueError(
                f"Checkpoint {ckpt_path} does not match current run settings ({detail}). "
                "Pass --force to resume anyway."
            )

    tok = load_tokenizer(g.path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    train, test = _load_examples(cfg, tok)
    if comm.size > 1:
        check_supported(cfg, comm.size)
    out.mkdir(parents=True, exist_ok=True)

    total_layers = cfg.layers or g.config.n_layers
    hw = detect_hardware(dev_idx)
    if comm.size > 1:
        gpus = comm.gather(str(torch.cuda.get_device_properties(dev_idx).uuid))
        if (dup := gpus.count(gpus[comm.rank])) > 1:  # RUSKIN_SHARE_GPU=1, for tests: processes share one card
            hw = replace(hw, vram_free_gb=hw.vram_free_gb / dup)
    if comm.main:  # one process at a time measures the drive
        hw = with_model_disk(hw, g, list(range(total_layers)))
    if comm.size > 1:
        # what the processes already hold is part of the plan's estimate, so do not count it as taken as well
        held = sum(comm.gather(_rss_anon_gb()))
        hw = replace(hw, ram_available_gb=min(hw.ram_total_gb, hw.ram_available_gb + held))
    hws = comm.gather(hw)
    if not comm.main:
        hw = replace(hw, **{k: getattr(hws[0], k) for k in ("disk_gbs", "disk_iops", "disk_odirect_ok", "disk_measured",
                                                            "ram_total_gb", "ram_available_gb")})
        hws[comm.rank] = hw
    fp = inspect_gguf(g, list(range(total_layers)))
    # Planned run length in train tokens, so the precision rule reads the probe's k at the right horizon.
    train_tokens = sum(len(ids) for ids, _ in train)
    if cfg.steps:
        horizon_tokens = cfg.steps * (cfg.tokens_per_step or 16384)
    else:
        horizon_tokens = train_tokens * (cfg.epochs if cfg.epochs > 0 else 1.0)
    plan_kw = dict(preset=cfg.preset, max_ram_gb=cfg.max_ram_gb, tokens_per_step=cfg.tokens_per_step, rank=cfg.rank,
                   expert_lora_k=cfg.expert_lora_k, f16_probe=load_probe(probe_key(g.path, cfg.preset)), horizon_tokens=horizon_tokens)
    if comm.size > 1:
        hws, caps = comm.gather(hw), comm.gather(cfg.max_vram_gb)
        gpu_plans = comm.from_main(plan_gpus(fp, hws, max_vram_gb=caps, **plan_kw) if comm.main else None)
        if gpu_plans.keep and not env_bool("KEEP_ALL_GPUS", False):
            raise UseFewer(gpu_plans.keep, f"{comm.size} processes need ~{gpu_plans.plans[0].est_ram_gb:.0f} GiB RAM at "
                           f"{gpu_plans.tokens_per_step} tokens per step, past the budget of {gpu_plans.plans[0].ram_budget_gb:.0f} GiB (--max-ram-gb sets it)"
                           if gpu_plans.ram_overcommit_gb() > 0.25 else
                           f"estimated ~{gpu_plans.keep_tok_s:.0f} tok/s, but ~{gpu_plans.est_tok_s:.0f} tok/s with all GPUs "
                           "(RUSKIN_KEEP_ALL_GPUS=1 uses all)")
        plan, balancer = gpu_plans.plans[comm.rank], Balancer(gpu_plans.shares)
        planned_step_tokens = gpu_plans.tokens_per_step
    else:
        gpu_plans, balancer = None, Balancer([1.0])
        plan = auto_plan(fp, hw, max_vram_gb=cfg.max_vram_gb, **plan_kw)
        planned_step_tokens = plan.tokens_per_step

    # Apply explicit user overrides cleanly on top of auto-plan
    use_f16 = plan.use_f16 if cfg.use_f16 is None else cfg.use_f16
    dense_offload = plan.dense_offload if cfg.dense_offload is None else cfg.dense_offload
    host_cache_gb = plan.host_cache_gb if cfg.host_cache_gb is None else cfg.host_cache_gb
    pin_gguf = plan.pin_gguf if cfg.pin_gguf is None else cfg.pin_gguf
    opt_cpu = plan.opt_cpu if cfg.opt_cpu is None else cfg.opt_cpu
    if comm.size > 1 and cfg.opt_cpu is None:
        opt_cpu = any(p.opt_cpu for p in gpu_plans.plans)  # the checkpoint holds one optimizer state for all
    if ckpt is not None and cfg.opt_cpu is None:
        opt_cpu = isinstance(ckpt["opt"]["state"], list)  # OffloadAdamW's layout: a plan for other GPUs may differ
    act_device = cfg.act_device or plan.act_device
    act_quant = cfg.act_quant or plan.act_quant
    recompute_mids = plan.recompute_mids if cfg.recompute_mids is None else cfg.recompute_mids
    reserve_gb = max(plan.reserve_gb, cfg.reserve_gb) if not cfg.slots else (cfg.reserve_gb or plan.reserve_gb)
    tokens_per_micro = cfg.tokens_per_micro or plan.tokens_per_micro
    moe_chunk = cfg.moe_chunk or plan.moe_chunk
    bwd_topk_mass = plan.bwd_topk_mass if cfg.bwd_topk_mass is None else cfg.bwd_topk_mass
    fwd_topm = plan.fwd_topm if cfg.fwd_topm is None else cfg.fwd_topm
    train_topk = plan.train_topk if cfg.train_topk is None else cfg.train_topk
    sel_bp = plan.sel_bp if cfg.sel_bp is None else cfg.sel_bp
    sel_mode = cfg.sel_mode or plan.sel_mode
    prefix_K = plan.prefix_cache_layer if cfg.prefix_cache_layer is None else cfg.prefix_cache_layer
    if g.config.arch == "inkling2_loop" and prefix_K > 0:
        raise ValueError("--prefix-cache-layer is not supported for looped architecture inkling2_loop")
    if prefix_K > 0 and g.config.ple_layers and prefix_K <= max(g.config.ple_layers):
        raise ValueError(
            f"--prefix-cache-layer {prefix_K} must be > max PLE layer {max(g.config.ple_layers)} "
            f"(PLE layers {g.config.ple_layers} require token ids)"
        )

    compute_dtype = default_compute_dtype(dev_idx)
    f16_mod.set_enabled(use_f16)
    mean_len = sum(len(t[0]) for t in train) / len(train)
    target_tps = cfg.tokens_per_step or planned_step_tokens
    examples_per_step = cfg.examples or max(1, min(len(train), round(target_tps / max(1.0, mean_len))))
    if examples_per_step < comm.size:
        raise ValueError(f"a step of ~{target_tps} tokens holds {examples_per_step} example(s) (mean {mean_len:.0f} tokens), but {comm.size} "
                         "GPUs need at least one each: raise --tokens-per-step or --examples, or use fewer GPUs")
    sorted_lens = sorted((len(t[0]) for t in train), reverse=True)
    # Prevent random long-sequence batches from spiking far past planned tokens_per_step (which overflows
    # PinnedArena and triggers CUDA expandable_segments retries) when the user did not fix --examples or --max-step-tokens.
    effective_max_step_tokens = cfg.max_step_tokens
    if effective_max_step_tokens <= 0 and cfg.examples <= 0 and target_tps > 0:
        effective_max_step_tokens = max(target_tps, int(round(target_tps * 1.15)))
    worst_step_tokens = sum(sorted_lens[:examples_per_step])
    if effective_max_step_tokens > 0:
        worst_step_tokens = min(worst_step_tokens, max(effective_max_step_tokens, sorted_lens[0]))
    my_share, arena_step_tokens = balancer.shares[comm.rank], worst_step_tokens
    if comm.size > 1:  # this GPU's part of the worst step: its share may grow, and examples are not divisible
        # The RAM arena is not sized for a grown share: it can grow later, and N processes would reserve that slack N times.
        arena_step_tokens = min(worst_step_tokens, int(worst_step_tokens * my_share) + sorted_lens[0] // 2)
        worst_step_tokens = min(worst_step_tokens, int(worst_step_tokens * my_share * MAX_SHARE_GROWTH) + sorted_lens[0] // 2)
    extra_step_res_gb = _extra_step_reserve_gb(
        worst_step_tokens, plan.tokens_per_step, g.config.stream_dim, g.config.hidden, hw.vram_total_gb,
        sel_bp=sel_bp if sel_bp > 0 else 1.0,
    )
    if cfg.steps > 0:
        total_steps = cfg.steps
    elif cfg.time_budget_min > 0:
        total_steps = 10**6  # the time budget ends the run
    elif cfg.epochs > 0:
        total_steps = max(1, math.ceil(cfg.epochs * len(train) / examples_per_step))
    else:
        total_steps = max(1, math.ceil(len(train) / examples_per_step))

    est_s, est_disk_gb = estimate_run(fp, plan, total_steps, examples_per_step * mean_len * my_share)
    est_disk_gb *= comm.size
    print(format_plan(fp, hw, plan), flush=True)
    if comm.size > 1:
        print(format_gpu_plans(gpu_plans, hws, fp), flush=True)
    if use_f16 != plan.use_f16:
        acc = "fp16 accumulation" if torch.backends.cuda.matmul.allow_fp16_accumulation else "fp32 accumulation"
        print(f"Override : precision={'fp16 (' + acc + ')' if use_f16 else 'bf16'} (--{'' if use_f16 else 'no-'}f16; plan picked "
              f"{'fp16' if plan.use_f16 else 'bf16'})", flush=True)
    if plan.ram_overcommit_gb() > 0.25:
        fit = int(plan.max_fitting_tokens_per_step() / my_share) // 1024 * 1024
        raise SystemExit(
            f"error: this plan needs ~{plan.est_ram_gb:.1f} GiB RAM, past the {plan.ram_budget_gb:.1f} GiB budget "
            f"(the step's stashed activations alone are ~{plan.est_act_ram_gb:.1f} GiB at {planned_step_tokens} tok/step); "
            + (f"use --tokens-per-step {fit} or less" if fit >= 1024 else "no tokens-per-step fits: raise --max-ram-gb")
            + " (it would be OOM-killed mid-run)"
        )
    budget_run = cfg.time_budget_min > 0 and cfg.steps <= 0
    if budget_run:
        # the step count is open-ended: scale the estimate to the steps that fit in the budget
        per_step_s = est_s / max(1, total_steps)
        fit_steps = max(1, int(cfg.time_budget_min * 60.0 / max(1e-6, per_step_s)))
        est_disk_gb = est_disk_gb / max(1, total_steps) * fit_steps
        est_s = cfg.time_budget_min * 60.0
        steps_str = f"until {cfg.time_budget_min:g} min (~{fit_steps} steps est)"
    else:
        steps_str = f"{total_steps} steps"
    print(f"Dataset  : {len(train)} train (mean {mean_len:.0f} tok, loss_on={cfg.loss_on}), {len(test)} eval | "
          f"{examples_per_step} ex/step (~{examples_per_step * mean_len:.0f} tok/step) x {steps_str}", flush=True)
    if est_disk_gb >= 1024.0:
        disk_msg = f" | est SSD reads ~{est_disk_gb / 1024.0:.2f} TiB (NVMe streaming; reads do not consume flash write endurance)"
    elif est_disk_gb >= 1.0:
        disk_msg = f" | est SSD reads ~{est_disk_gb:.0f} GiB"
    else:
        disk_msg = ""
    print(f"Estimate : ~{format_duration(est_s)} wall time{' (time budget)' if budget_run else ''}{disk_msg}", flush=True)

    run_t0 = time.perf_counter()
    saved_args = {
        **cfg.__dict__,
        "model": resolved_model,
        "resolved_arch": g.config.arch,
        "gpu_name": hw.gpu_name,
        "resolved_plan": plan.to_dict(),
        "examples_per_step": examples_per_step,
        "total_steps": total_steps,
    }
    if comm.size > 1:
        saved_args["gpu_plans"] = [asdict(p) for p in gpu_plans.plans]
        saved_args["gpu_shares"], saved_args["gpu_names"] = gpu_plans.shares, [h.gpu_name for h in hws]
    if comm.main:
        (out / ("args_resume.json" if ckpt is not None else "args.json")).write_text(json.dumps(saved_args, indent=2))

    routing_data = None
    routing_src = cfg.routing_from or (
        str(Path(cfg.expert_lora_from).with_name("routing.pt"))
        if cfg.expert_lora_from and Path(cfg.expert_lora_from).with_name("routing.pt").exists()
        else ""
    )
    if routing_src:
        routing_data = torch.load(routing_src, map_location="cpu", weights_only=False)

    train_cache: PrefixCacheReader | None = None
    eval_cache: PrefixCacheReader | None = None
    if prefix_K > 0:
        cache_dir = Path(cfg.prefix_cache_dir) if cfg.prefix_cache_dir else (out / f"prefix_cache_l{prefix_K}")
        meta_key = {
            "gguf_name": Path(g.path).name,
            "shard_sizes": [Path(p).stat().st_size for p in g.shards],
            "prefix_layer": prefix_K,
            "data": cfg.data,
            "max_examples": cfg.max_examples,
            "eval_n": cfg.eval_n,
            "max_len": cfg.max_len,
            "seed": cfg.seed,
        }
        build_prefix_cache(
            g, prefix_K, cache_dir, meta_key, train, test, pad,
            n_slots=cfg.slots, reserve_gb=reserve_gb, dense_offload=dense_offload,
            host_cache_gb=host_cache_gb, disk_threads=cfg.disk_threads, moe_chunk=moe_chunk,
            tokens_per_micro=tokens_per_micro, micro_cost=cfg.micro_cost,
            batch_tokens=max(16384, moe_chunk),
            routing_counts=routing_data.get("counts") if routing_data else None,
            ple_cache_mb=plan.ple_cache_mb, ple_ram_resident=plan.ple_ram_resident,
            dtype=compute_dtype,
        )
        train_cache = PrefixCacheReader(cache_dir, "train")
        eval_cache = PrefixCacheReader(cache_dir, "eval") if test else None

    layers = list(range(prefix_K, total_layers))
    t0 = time.perf_counter()
    model = Model(
        g, layers, rank=cfg.rank, dtype=compute_dtype, dense_offload=dense_offload, device=dev,
        ple_cache_mb=plan.ple_cache_mb, ple_ram_resident=plan.ple_ram_resident,
    )
    for mod in model.modules():
        if getattr(mod, "rank", 0):
            mod.scale = cfg.alpha / mod.rank
    for L in model.layers:
        L.mlp.token_chunk = moe_chunk
        L.mlp.bwd_topk_mass = bwd_topk_mass
        L.mlp.train_topk = train_topk
    torch.cuda.synchronize()
    print(f"model built in {time.perf_counter() - t0:.1f}s, VRAM {torch.cuda.memory_allocated() / (1 << 30):.2f} GiB, "
          f"LoRA params {sum(p.numel() for p in model.lora_parameters()) / 1e6:.1f}M", flush=True)

    torch.cuda.empty_cache()
    free_vram, _ = torch.cuda.mem_get_info()
    slot_bytes = max(sum(g.expert_slices(l, p)[0].shape[1] for p in ("gate", "up", "down")) for l in layers)
    slot_bytes = (slot_bytes + 255) // 256 * 256
    c = g.config
    expert_lora_bytes = 16 * cfg.expert_lora_k * len(layers) * cfg.expert_lora_rank * (2 * c.hidden + 3 * c.expert_dim)
    max_slots = len(layers) * c.n_experts
    n_slots, effective_reserve_gb, slot_note = _resolve_expert_slots(
        plan_slots=plan.slots,
        plan_reserve_gb=plan.reserve_gb,
        cfg_slots=cfg.slots,
        cfg_reserve_gb=cfg.reserve_gb,
        free_vram_bytes=free_vram,
        slot_bytes=slot_bytes,
        expert_lora_bytes=expert_lora_bytes,
        max_slots=max_slots,
        min_slots=c.top_k * 2,
        extra_reserve_gb=extra_step_res_gb,
    )
    if slot_note:
        print(slot_note, flush=True)
    elif extra_step_res_gb > 0 and not cfg.slots:
        print(
            f"note: reserving +{extra_step_res_gb:.2f} GiB headroom for long-sequence steps "
            f"(worst step ~{worst_step_tokens} tok vs planned {plan.tokens_per_step} tok; "
            f"effective reserve {effective_reserve_gb:.2f} GiB)",
            flush=True,
        )
    # Guard against silent tier downgrade: only when planner expected 100% GPU residency
    # (expert_tier == "gpu") and live free VRAM fell short of max_slots, promote to pinned_ram
    # if non-cache RAM permits leaving >= 25% of total RAM unlocked.
    vm = psutil.virtual_memory()
    vm_total = vm.total
    vm_non_cache_used = getattr(vm, "used", vm.total - vm.available)
    from ._env import read_cgroup_memory_bytes

    cg_limit, cg_used = read_cgroup_memory_bytes()
    if cg_limit is not None and cg_limit < vm_total:
        vm_total = cg_limit
        if cg_used is not None:
            vm_non_cache_used = max(vm_non_cache_used, cg_used)
    active_working_slots = len(layers) * (min(c.n_experts, fwd_topm) if fwd_topm > 0 else c.n_experts)
    if _should_auto_pin_gguf(
        plan_expert_tier=plan.expert_tier,
        plan_est_ram_gb=plan.est_ram_gb,
        expert_shard_bytes=fp.expert_shard_bytes,
        n_slots=n_slots,
        max_slots=max_slots,
        pin_gguf=pin_gguf,
        host_cache_gb=host_cache_gb,
        cfg_pin_gguf=cfg.pin_gguf,
        vm_total_bytes=vm_total,
        vm_used_non_cache_bytes=vm_non_cache_used,
        max_ram_gb=cfg.max_ram_gb,
        active_working_slots=active_working_slots,
    ):
        pin_gguf = True
        print(f"note: live VRAM fits {n_slots}/{max_slots} expert slots; auto-enabling pin_gguf=True for fast DMA streaming", flush=True)

    host, split, shared = None, False, None
    if comm.size > 1 and any(p.expert_tier == "split" for p in gpu_plans.plans) and cfg.host_cache_gb is None and not cfg.pin_gguf:
        pin_gguf = False
        first = min(comm.gather(split_static(n_slots, len(layers), c.n_experts) if n_slots < max_slots else c.n_experts))
        t_pool = time.perf_counter()
        shared = SharedExperts(g, layers, first, comm, threads=cfg.disk_threads)
        print(f"shared host pool: experts {first}..{c.n_experts - 1} of every layer ({shared.nbytes / (1 << 30):.1f} GiB pinned, once for all "
              f"GPUs, read in {time.perf_counter() - t_pool:.0f}s)", flush=True)
    elif host_cache_gb > 0:
        if cfg.host_cache_gb is not None:
            host_cache_gb /= comm.size  # --host-cache-gb is for the machine; each process has its own cache
        hsb = HostTier.compute_slot_bytes(g, layers)
        split = plan.expert_tier == "split" and cfg.host_cache_gb is None
        host_slots = (split_host_slots(n_slots, len(layers), c.n_experts) if split
                      else max(c.top_k * 2, int(host_cache_gb * (1 << 30) // max(1, hsb))))
        host = HostTier(g, layers, n_slots=host_slots, threads=cfg.disk_threads)
        print(f"host tier: {host.n_slots} slots ({host.nbytes / (1 << 30):.1f} GiB pinned, "
              f"{host.n_slots / c.n_experts:.1f} layers)", flush=True)

    # Before any process of a multi-GPU run takes its part of it (a message, so not in a branch that some may skip)
    avail_now = comm.from_main(psutil.virtual_memory().available)
    if model.act_arena is not None:
        per_layer = 1 if recompute_mids else 2
        bpe = {"bf16": 2.0, "fp8": 1.005, "int4": 0.54}[act_quant]
        n_act_layers = len(g.config.schedule()) if g.config.arch == "inkling2_loop" else len(layers)
        # Pre-size from the capped worst-case step tokens so variable-length steps do not overflow mid-run.
        # Reserve before cudaHostRegister(pin_gguf) so pinned host allocations never contend with a multi-GiB mmap pin.
        step_tok = (max(examples_per_step * mean_len * my_share, float(arena_step_tokens)) if effective_max_step_tokens > 0 or comm.size > 1
                    else examples_per_step * mean_len)
        est = int((per_layer * n_act_layers + 2) * c.stream_dim * bpe * 1.05 * step_tok) if act_device == "cpu" else 0
        if g.config.arch == "inkling2_loop" and act_device == "cpu":
            # Looped Inkling 2 also stashes depth-attention block tensors in the step arena.
            n_depth_blks = len(layers) // 6 + 3
            est += int(n_depth_blks * c.hidden * bpe * 1.05 * step_tok)
        if g.config.arch == "qwen4exp":  # each layer keeps its MoE output [T, hidden] bf16 on host for backward (_hc_y)
            est += int(len(layers) * c.hidden * 2 * 1.05 * step_tok)
            if qwen4.HC_TAPE and act_quant == "bf16" and not recompute_mids:  # and two hyper-connection mixes' results (_HCMixFn)
                est += int(2 * len(layers) * (c.hidden + c.hc_lowrank + 3 * c.hc_count) * 2 * 1.05 * step_tok)
                est += int(len(layers) * (c.hidden - c.stream_dim) * 2 * 1.05 * step_tok)  # mixer outputs instead of mids
        if g.config.arch == "qwen4exp" and act_device == "cpu":
            # With RAM to spare, more of the forward's results stay there for the backward instead of being computed twice.
            # Read it now: the host tier above is allocated, unlike when vm_non_cache_used was taken.
            cg_limit, _ = read_cgroup_memory_bytes()
            limits = [lim for lim in (cg_limit, int(cfg.max_ram_gb * (1 << 30))) if lim]
            avail = avail_now // comm.size
            limits = [(lim - (shared.nbytes if shared else 0)) // comm.size for lim in limits]
            ple = 0
            if model._ple_table is not None:  # the dataset's own table rows, preloaded below: at most one per token and head
                t = model._ple_table
                ple = sum(len(ex[0]) for ex in (*train, *(test or []))) * len(t.head_sizes) * (t.rb + 8)
                ple = int(min(ple, PLE_ROWS_GB * (1 << 30) / comm.size, 0.25 * max(0, avail - est)))
            spare = dict(act_bytes=est, pending_bytes=(fp.expert_shard_bytes // comm.size if pin_gguf else 0) + ple, available_bytes=avail,
                         limit_bytes=min(limits, default=0), own_bytes=int(_rss_anon_gb() * (1 << 30)))
            exact_acts = act_quant == "bf16" and not recompute_mids
            pinned = plan.expert_tier in ("gpu", "split", "pinned_ram")  # else experts are read through the page cache
            if not exact_acts:
                per = int((3 * c.hidden * 1.005 + 4 * (c.hc_lowrank + 3 * c.hc_count)) * 1.05 * step_tok)
                if TAPE_LAYERS[0] < 0:
                    TAPE_LAYERS[0] = (_spare_ram_layers(len(layers), per, reserve_bytes=(2 << 30) // comm.size, **spare)
                                      if pinned and qwen4.HC_TAPE and not use_f16 else 0)
                first = max(0, len(layers) - TAPE_LAYERS[0])
                kept = sum(getattr(layer, "ple", None) is None for layer in model.layers[first:])  # as layer_major_step picks them
                est += kept * per
                print(f"mixer results kept for the backward: {kept}/{len(layers)} layers (fp8)", flush=True)
            per = int(c.top_k * 2 * c.expert_dim * 2 * 1.05 * step_tok)
            if GU_KEEP_LAYERS[0] < 0 and exact_acts and pinned and bwd_topk_mass == 0:
                GU_KEEP_LAYERS[0] = _spare_ram_layers(len(layers), per, reserve_bytes=max(8 << 30, vm_total // 5) // comm.size, **spare)
                print(f"expert projections kept for the backward: {GU_KEEP_LAYERS[0]}/{len(layers)} layers", flush=True)
            est += min(max(0, GU_KEEP_LAYERS[0]), len(layers)) * per
        if est > 0:
            model.act_arena.reserve(est)

    provider = StreamingExperts(g, layers, n_slots=n_slots, device=dev, host=host, pin_gguf=pin_gguf, split=split, shared=shared)
    model.set_experts(provider)
    if (split or shared is not None) and model._ple_table is not None:
        model._ple_table.keep_pages = True
    print(f"expert pool: {n_slots}/{max_slots} slots ({n_slots * provider.slot_bytes / (1 << 30):.2f} GiB)", flush=True)

    # Optional routed-expert LoRA selection
    profile_gates = None
    if cfg.expert_lora_from:
        sel = json.loads(Path(cfg.expert_lora_from).read_text())
        for L in model.layers:
            L.mlp.add_expert_lora(sel["layers"][str(L.layer)]["experts"], sel["rank"], cfg.alpha)
        sel_path = out / "expert_lora.json"
        # on --resume it is the file just read, which the processes for other GPUs may still be reading
        if comm.main and not (sel_path.exists() and sel_path.samefile(cfg.expert_lora_from)):
            sel_path.write_text(json.dumps(sel))
    elif cfg.expert_lora_k > 0:
        n_prof = min(cfg.profile_n, len(train))
        prof, prof_ids = make_indexed_step([train[i] for i in range(n_prof)], list(range(n_prof)),
                                           tokens_per_micro, pad, cfg.token_mean, cfg.micro_cost)
        prof, prof_ids = prof[comm.rank::comm.size], prof_ids[comm.rank::comm.size]
        for L in model.layers:
            L.mlp.route_counts = torch.zeros(c.n_experts, dtype=torch.long, device=dev)
            L.mlp.route_gates = torch.zeros(c.n_experts, dtype=torch.float32, device=dev)
        for i in range(0, len(prof), 4):
            p_inputs = ([train_cache.load_microbatch(ex_ids) for ex_ids in prof_ids[i:i + 4]]
                        if train_cache is not None else [mb.ids for mb in prof[i:i + 4]])
            layer_major_eval(model, p_inputs, lambda m, h, *_: torch.zeros((), device=dev), provider,
                             batched_ffn=True, pad_id=pad, lengths=[mb.lengths for mb in prof[i:i + 4]])
        counts = {L.layer: L.mlp.route_counts.cpu() for L in model.layers}
        gates = {L.layer: L.mlp.route_gates.cpu() for L in model.layers}
        if comm.size > 1:
            parts = comm.exchange((counts, gates))
            counts, gates = ({l: sum(p[k][l] for p in parts) for l in counts} for k in (0, 1))
        profile_gates = gates
        for L in model.layers:
            L.mlp.route_counts = L.mlp.route_gates = None
        if comm.main:
            torch.save({"counts": counts, "gates": gates}, out / "routing.pt")
        model.seed_active_experts(counts)
        chosen, erank = select_experts(counts, gates, cfg.expert_lora_select, cfg.expert_lora_k, cfg.expert_lora_rank, cfg.seed)
        for L in model.layers:
            L.mlp.add_expert_lora(chosen[L.layer], erank, cfg.alpha)
        sel = {l: {"experts": e, "share": counts[l][e].sum().item() / max(1, counts[l].sum().item())} for l, e in chosen.items()}
        if comm.main:
            (out / "expert_lora.json").write_text(json.dumps({"rule": cfg.expert_lora_select, "rank": erank, "layers": sel}))
        print(f"expert LoRA ({cfg.expert_lora_select}, r={erank}): {sum(len(e) for e in chosen.values())} experts, "
              f"{select_share(counts, chosen):.1%} routed share", flush=True)

    if routing_data is not None and "counts" in routing_data:
        model.seed_active_experts(routing_data["counts"])

    need_step1_topm = False
    if 0 < fwd_topm < c.n_experts:
        if routing_data is not None:
            model.set_fwd_topm(fwd_topm, routing_data.get("gates", routing_data["counts"]))
        elif profile_gates is not None:
            model.set_fwd_topm(fwd_topm, profile_gates)
        else:
            need_step1_topm = True
    if host is not None and model.allowed_experts:
        host.set_working_set(model.allowed_experts)

    if cfg.init_lora:
        load_lora_state(model, load_adapter_weights(cfg.init_lora))

    params = model.lora_parameters()
    comm.copy_from_main(params)  # the initial weights are drawn on the GPU, whose generator may depend on the model
    opt = OffloadAdamW(params, lr=cfg.lr, weight_decay=0.0) if opt_cpu else torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    eval_s_total = [0.0]

    def train_clock() -> float:
        return time.perf_counter() - run_t0 - eval_s_total[0]

    budget_s = cfg.time_budget_min * 60.0

    train_t0 = [None]  # train clock at the first optimizer step

    def progress(s: int) -> float:
        # With a time budget the cosine decays over the training part of the budget: from the first step to the end.
        # Setup (load, prefix-cache build) still counts against the budget, but not against the schedule, so a preset
        # with a long setup starts at the peak LR like the others instead of partway down the decay.
        if budget_s > 0 and cfg.steps <= 0:
            if train_t0[0] is None:
                return 0.0
            span = budget_s - train_t0[0]
            return 1.0 if span <= 0 else min(1.0, (train_clock() - train_t0[0]) / span)
        return min(1.0, s / max(1, total_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, cfg.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress(s)))),
    )

    wb = None
    if cfg.wandb_project and comm.main:
        import wandb
        wb = wandb.init(project=cfg.wandb_project, config=saved_args, dir=str(out))

    nvme_dev = _nvme_block_dev(g.path)
    log = open(out / "log.jsonl" if comm.main else os.devnull, "a")
    order = list(range(len(train)))
    random.shuffle(order)
    proc = psutil.Process()
    pos, start = 0, 1

    if ckpt is not None:
        load_lora_state(model, ckpt["lora"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        order, pos, start = ckpt["order"], ckpt["pos"], ckpt["step"] + 1
        random.setstate(ckpt["py_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
        print(f"resumed from {ckpt_path} at step {ckpt['step']}", flush=True)
        del ckpt

    def same_weights(step):
        """The GPUs apply equal updates to equal weights. Should rounding ever differ between models of GPU, say so and repair."""
        if not comm.in_sync(params):
            print(f"WARNING: step {step}: LoRA weights differ between GPUs; continuing with those of the first", flush=True)
            comm.copy_from_main(params)

    def save_ckpt(step):
        if not comm.main:
            return
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({
            "fingerprint": fingerprint,
            "lora": save_lora_state(model),
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "order": order, "pos": pos, "step": step,
            "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        }, tmp)
        os.replace(tmp, ckpt_path)

    first_eval_rec: list[dict | None] = [None]
    last_eval_rec: list[dict | None] = [None]
    verbose_host = env_bool("VERBOSE", False) or env_bool("DEBUG", False)

    def do_eval(step):
        if not test:
            return None
        if step == 0:
            print(f"running step-0 eval on {len(test)} examples (first run compiles Triton kernels once)...", flush=True)
        provider.stats.reset()
        t = time.perf_counter()
        r = evaluate(model, provider, test, tokens_per_micro, pad, cfg.micro_cost, cfg.token_mean, cache=eval_cache,
                     comm=comm, shares=balancer.shares)
        torch.cuda.empty_cache()
        r |= {"step": step, "eval_examples": len(test), "eval_s": time.perf_counter() - t, "train_clock_s": train_clock()}
        eval_s_total[0] += r["eval_s"]
        if first_eval_rec[0] is None:
            first_eval_rec[0] = r
        last_eval_rec[0] = r
        print(
            f"eval  step {step} | loss {r['eval_loss']:.4f} | acc {100.0 * r['eval_tok_acc']:.1f}% "
            f"| exact {100.0 * r['eval_exact']:.1f}% | {r['eval_s']:.1f}s",
            flush=True,
        )
        log.write(json.dumps(r) + "\n")
        log.flush()
        if wb is not None:
            wb.log(r, step=step)
        return r

    if cfg.eval_every and start == 1:
        do_eval(0)

    stop_sig = [None]
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum, _frame):
        if stop_sig[0] is None:
            stop_sig[0] = signum
            print(f"\n[signal {signum}] finishing current step and saving checkpoint...", flush=True)
        else:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            raise KeyboardInterrupt if signum == signal.SIGINT else SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    # Padding-free rows need the whole step back-propagated (row selection indexes padded rows) and fla's varlen kernels.
    packed = (PACK_MICROS and g.config.arch == "qwen4exp" and train_cache is None and sel_bp >= 1.0
              and FLA_FUSED and _gpu_supports_fla(torch.device(dev)))
    last_rec = {}
    try:
        train_t0[0] = train_clock()
        if model._ple_table is not None and train_cache is None and PLE_ROWS_GB > 0:
            todo = order[pos:] + order[:pos]
            model._ple_table.preload([train[i][0] for i in todo] + [t[0] for t in (test or [])],
                                     int(min(PLE_ROWS_GB * (1 << 30), 0.25 * psutil.virtual_memory().available) / comm.size))
        # Everything alive now (dataset, model, imported modules) stays alive for the whole run. Keep the garbage collector
        # from walking it again: under RAM pressure the kernel swaps this cold heap out, and one automatic full collection
        # then reads it back a page at a time with the GIL held and the GPU idle.
        gc.collect()
        gc.freeze()
        for step in range(start, total_steps + 1):
            batch_indices, pos = _select_step_batch(train, order, pos, examples_per_step, effective_max_step_tokens)
            batch = [train[i] for i in batch_indices]
            if model._ple_table is not None and step < total_steps:
                peek = _peek_step_batch(train, order, pos, examples_per_step, effective_max_step_tokens)
                if comm.size > 1:
                    peek = [peek[j] for j in split_examples([len(train[i][0]) for i in peek], balancer.shares)[comm.rank]]
                model._ple_table.hint_next([train[i][0] for i in peek])

            max_oom_retries = 4
            t_step = time.perf_counter()  # includes attempts that ran out of VRAM; ``t`` restarts on every attempt
            for oom_attempt in range(max_oom_retries + 1):
                # this GPU's part of the step, weighted as in the whole step
                mine = split_examples([len(ex[0]) for ex in batch], balancer.shares)[comm.rank] if comm.size > 1 else range(len(batch))
                micros, micro_ex_ids = make_indexed_step([batch[j] for j in mine], [batch_indices[j] for j in mine], tokens_per_micro,
                                                         pad, cfg.token_mean, cfg.micro_cost, loss_norm(batch))
                max_micro_rows = max((mb.ids.shape[0] for mb in micros), default=0)
                if packed:
                    micros = pack_micros(micros, min(tokens_per_micro, PACK_TOKENS))
                step_inputs = ([train_cache.load_microbatch(ex_ids) for ex_ids in micro_ex_ids]
                               if train_cache is not None else [mb.ids for mb in micros])
                provider.stats.reset()
                if host is not None:
                    host.stats.reset()
                if model.dense is not None:
                    model.dense.bytes_h2d = 0
                torch.cuda.reset_peak_memory_stats()
                timer = Timer()
                comm.wait_s = 0.0
                t = time.perf_counter()
                disk0 = _nvme_read_gb(nvme_dev)
                opt.zero_grad(set_to_none=True)
                mult = [None] * len(micros)

                def select_fn(last):
                    rl = [row_losses(model, h, mb.ids, mb.weights) for h, mb in zip(last, micros)]
                    wsum = [mb.weights.sum(1).to(rl[0].device) for mb in micros]
                    allr = torch.cat(rl) if rl else torch.zeros(0)
                    allw = torch.cat(wsum) if wsum else torch.zeros(0)
                    if comm.size > 1:
                        # over the rows of all GPUs, computed alike by every process
                        parts = comm.exchange((allr.cpu(), allw.cpu()))
                        gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + step)
                        keep, f = _choose_rows(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), sel_bp, sel_mode, gen)
                        o0 = sum(p[0].numel() for p in parts[:comm.rank])
                        keep, f = keep[o0:o0 + allr.numel()], f[o0:o0 + allr.numel()]
                    else:
                        keep, f = _choose_rows(allr, allw, sel_bp, sel_mode)
                    out_rows, o = [], 0
                    for m, r in enumerate(rl):
                        kk = keep[o:o + r.numel()]
                        mult[m] = f[o:o + r.numel()].cpu()
                        out_rows.append(kk.nonzero().flatten().cpu())
                        o += r.numel()
                    return out_rows

                if g.config.arch == "inkling2_loop":
                    def loss_grad(m, h, blocks=None):
                        mb = micros[m]
                        return lm_loss(model, h, mb.ids, mb.weights, grad=True, blocks=blocks)
                else:
                    def loss_grad(m, h, rows=None):
                        mb = micros[m]
                        if rows is None:
                            return lm_loss(model, h, mb.ids, mb.weights)
                        return lm_loss(model, h, mb.ids[rows], mb.weights[rows] * mult[m][rows, None])

                if need_step1_topm:
                    for L in model.layers:
                        L.mlp.route_gates = torch.zeros(c.n_experts, dtype=torch.float32, device=dev)

                use_select = select_fn if (sel_bp < 1.0 and g.config.arch != "inkling2_loop") else None
                try:
                    if micros:
                        loss = layer_major_step(
                            model, step_inputs, loss_grad,
                            provider=provider, act_device=act_device, timer=timer, batched_ffn=True, pad_id=pad,
                            lengths=[mb.lengths for mb in micros], recompute_mids=recompute_mids,
                            select=use_select, act_quant=act_quant,
                            live=[loss_rows(mb.weights) for mb in micros] if use_select is None else None,
                        )
                    else:  # fewer examples than GPUs in this step: nothing to add, but take part in the messages
                        loss = torch.zeros((), device=dev)
                        if use_select is not None:
                            select_fn([])
                    busy_s = time.perf_counter() - t - comm.wait_s
                    comm.exchange()  # all GPUs finished the attempt
                    break
                except Exception as exc:
                    # Either every GPU retries the step or none does: one that failed tells the others at their next message.
                    oom = exc.oom if isinstance(exc, PeerFailed) else _is_cuda_oom(exc)
                    if not isinstance(exc, PeerFailed):
                        oom = comm.fail(oom, f"{type(exc).__name__}: {exc}") and oom
                    if not oom or oom_attempt >= max_oom_retries:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    if hasattr(provider, "release_all_pending"):
                        provider.release_all_pending()
                    gc.collect()
                    torch.cuda.empty_cache()
                    step_tok = sum(len(ex[0]) for ex in batch)
                    if oom_attempt >= 1 and len(batch) > 1 and target_tps > 0 and step_tok > target_tps:
                        # Step-wide tensors ([step tokens, stream]) don't shrink with tokens_per_micro: after one
                        # micro halving, drop this step's longest examples down to the planned step size.
                        order_by_len = sorted(range(len(batch)), key=lambda j: len(batch[j][0]))
                        keep, tot = [], 0
                        for j in order_by_len:
                            if keep and tot + len(batch[j][0]) > target_tps:
                                continue
                            keep.append(j)
                            tot += len(batch[j][0])
                        keep.sort()
                        print(
                            f"WARNING: step {step} hit CUDA OOM ({exc}); retrying with {len(keep)}/{len(batch)} "
                            f"examples ({step_tok} -> {tot} tokens, planned {target_tps})",
                            flush=True,
                        )
                        batch_indices = [batch_indices[j] for j in keep]
                        batch = [batch[j] for j in keep]
                    elif isinstance(exc, PeerFailed):
                        print(f"WARNING: step {step}: {exc}; repeating the step with it", flush=True)
                    elif max_micro_rows > 1 and tokens_per_micro > 1:
                        new_tpm = max(1, tokens_per_micro // 2)
                        print(
                            f"WARNING: step {step} hit CUDA OOM ({exc}); retrying with "
                            f"tokens_per_micro {tokens_per_micro} -> {new_tpm}",
                            flush=True,
                        )
                        tokens_per_micro = new_tpm
                    elif moe_chunk > 2048:
                        new_chunk = max(2048, moe_chunk // 2)
                        print(
                            f"WARNING: step {step} hit CUDA OOM ({exc}); retrying with "
                            f"moe_chunk {moe_chunk} -> {new_chunk}",
                            flush=True,
                        )
                        moe_chunk = new_chunk
                        for L in model.layers:
                            L.mlp.token_chunk = moe_chunk
                    else:
                        print(
                            f"WARNING: step {step} hit CUDA OOM ({exc}); retrying once after empty_cache()",
                            flush=True,
                        )

            if need_step1_topm:
                step1_gates = {L.layer: L.mlp.route_gates.cpu() for L in model.layers}
                if comm.size > 1:
                    parts = comm.exchange(step1_gates)
                    step1_gates = {l: sum(p[l] for p in parts) for l in step1_gates}
                for L in model.layers:
                    L.mlp.route_gates = None
                model.set_fwd_topm(fwd_topm, step1_gates)
                need_step1_topm = False
                if host is not None:
                    host.set_working_set(model.allowed_experts)

            with timer("optim"):
                if comm.size > 1:
                    comm.sum_grads(params)
                    # one norm for all: summed on GPUs of different models it could differ in the last bit
                    gnorm = torch.tensor(comm.from_main(torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None]).item()))
                    torch.nn.utils.clip_grads_with_norm_(params, 1.0, gnorm)
                else:
                    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(gnorm):
                    raise RuntimeError(f"step {step}: non-finite gradient norm")
                opt.step()
                sched.step()
                if comm.size > 1 and budget_s > 0:  # a time budget sets the rate by the clock: use one clock
                    sched._last_lr = comm.from_main(sched.get_last_lr())
                    for pg, lr in zip(opt.param_groups, sched._last_lr):
                        pg["lr"] = lr

            now = time.perf_counter()
            dt = now - t_step
            retry_s = t - t_step
            st = provider.stats
            provider.tune(dt - retry_s)
            ntok = sum(mb.n_tokens for mb in micros)
            loss = loss.item()
            peers = comm.gather({"tokens": ntok, "busy_s": round(busy_s, 3), "peak_vram_gb": torch.cuda.max_memory_allocated() / (1 << 30),
                                 "h2d_gb": st.bytes_h2d / (1 << 30), "rss_anon_gb": _rss_anon_gb(), "loss": loss})
            if comm.size > 1:
                ntok, loss = sum(p["tokens"] for p in peers), sum(p["loss"] for p in peers)
                if balancer.update([p["tokens"] for p in peers], [p["busy_s"] for p in peers]):
                    print("rebalanced: " + " / ".join(f"{x:.0%}" for x in balancer.shares) + " of the tokens per GPU", flush=True)
            disk_gb = _nvme_read_gb(nvme_dev) - disk0
            host_read_gbs = float("nan")
            if host is not None:
                if not math.isfinite(disk_gb):
                    disk_gb = host.stats.disk_bytes / (1 << 30)
                if host.stats.read_s > 0 and host.stats.disk_bytes > 0:
                    host_read_gbs = (host.stats.disk_bytes / host.stats.read_s) / (1 << 30)
            rec = {
                "train_clock_s": train_clock(),
                "step": step, "total_steps": total_steps if budget_s <= 0 else None, "loss": loss, "grad_norm": gnorm.item(), "lr": sched.get_last_lr()[0],
                "tokens": ntok, "step_s": dt, "tok_s": ntok / dt,
                "oom_retry_s": retry_s if oom_attempt else 0.0, "tokens_per_micro": tokens_per_micro,
                "t_forward": timer.t["forward"], "t_backward": timer.t["backward"], "t_loss": timer.t["loss"],
                "h2d_gb": st.bytes_h2d / (1 << 30), "hit_rate": st.hits / max(1, st.hits + st.misses),
                "expert_stall_s": st.stall_s, "expert_host_copy_s": st.host_copy_s,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / (1 << 30),
                "rss_anon_gb": _rss_anon_gb(), "disk_gb": disk_gb, "host_read_gbs": host_read_gbs,
                # the step's pinned host stash (activations, Qwen4 _hc_y): bytes used vs the arena's size
                "act_host_gb": (model.act_arena.high / (1 << 30)) if model.act_arena is not None else 0.0,
                "act_arena_gb": (model.act_arena.cap / (1 << 30)) if model.act_arena is not None else 0.0,
                "nvme_c": _nvme_temp_c(nvme_dev),
                "ac": _on_ac(), "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0),
            }
            if comm.size > 1:
                rec.update(peak_vram_gb=max(p["peak_vram_gb"] for p in peers), h2d_gb=sum(p["h2d_gb"] for p in peers),
                           rss_anon_gb=sum(p["rss_anon_gb"] for p in peers), wait_s=comm.wait_s, gpus=peers)
            if host is not None:
                hs = host.stats
                rec.update({
                    "host_hits": hs.hits, "host_misses": hs.misses, "host_reads": hs.reads,
                    "host_rereads": hs.rereads, "host_evict_gpu": hs.evict_gpu, "host_evict_cold": hs.evict_cold, "host_evict_stale": hs.evict_stale,
                    "host_lost": hs.lost, "host_prefetch_dropped": hs.prefetch_dropped,
                    "host_disk_gb": hs.disk_bytes / (1 << 30),
                    **{f"host_{k}": v for k, v in host.residency(getattr(model, "allowed_experts", None)).items()},
                })
            last_rec = rec
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if wb is not None:
                wb.log(rec, step=step)
            disk_str = f" disk {disk_gb:.1f}GiB" if math.isfinite(disk_gb) else ""
            if math.isfinite(host_read_gbs):
                disk_str += f" ({host_read_gbs:.2f}GiB/s)"
            temp_str = f" nvme {rec['nvme_c']:.0f}C" if math.isfinite(rec["nvme_c"]) else ""
            print(
                f"step {step}{'' if budget_s > 0 and cfg.steps <= 0 else f'/{total_steps}'} loss {rec['loss']:.4f} tok {ntok} {dt:.1f}s {rec['tok_s']:.0f} tok/s "
                f"h2d {rec['h2d_gb']:.1f}GiB hit {rec['hit_rate']:.2f} "
                f"vram {rec['peak_vram_gb']:.2f}GiB anon {rec['rss_anon_gb']:.1f}GiB"
                + (f" act {rec['act_host_gb']:.1f}/{rec['act_arena_gb']:.1f}GiB" if rec["act_arena_gb"] > 0 else "")
                + f"{disk_str}{temp_str}"
                + ("" if rec["ac"] is not False else " ON BATTERY"),
                flush=True,
            )
            if host is not None and verbose_host:
                print(
                    f"  host: hit {rec['host_hits']} miss {rec['host_misses']} | read {rec['host_reads']} "
                    f"({rec['host_rereads']} reread, {rec['host_disk_gb']:.1f}GiB) | evict gpu-dup {rec['host_evict_gpu']} "
                    f"cold {rec['host_evict_cold']} stale {rec['host_evict_stale']} | lost {rec['host_lost']} | pf-drop {rec['host_prefetch_dropped']} | "
                    f"resident {rec['host_resident']}/{host.n_slots}"
                    + (f" (working-set {rec['host_resident_allowed']}/{rec['host_working_set']}, stale {rec['host_resident_stale']})"
                       if "host_working_set" in rec else ""),
                    flush=True,
                )
            if step == start + 1 and total_steps > step and budget_s <= 0:
                rem_s = (total_steps - step) * dt
                print(f"Calibrated ETA (from steady-state step {step}): ~{format_duration(rem_s)} remaining ({rec['tok_s']:.0f} tok/s vs est {(gpu_plans or plan).est_tok_s:.0f} tok/s)", flush=True)
            # The last step too: otherwise a run shorter than eval_every never compares itself with the base model
            evaluated = bool(cfg.eval_every and (step % cfg.eval_every == 0 or step == total_steps))
            if evaluated:
                do_eval(step)
            stop_file = out / "STOP"
            over_budget, stop_asked = budget_s > 0 and train_clock() >= budget_s, stop_file.exists()
            if comm.size > 1:  # all stop after the same step
                votes = comm.gather((over_budget, stop_asked, stop_sig[0]))
                over_budget, stop_asked = votes[0][:2]
                stop_sig[0] = next((v[2] for v in votes if v[2] is not None), None)
            if over_budget:
                print(f"time budget reached ({cfg.time_budget_min:g} min) after step {step}", flush=True)
                if not evaluated and cfg.eval_every:
                    do_eval(step)
            stopping = stop_asked or stop_sig[0] is not None or over_budget
            saving = bool(cfg.save_every and (step % cfg.save_every == 0 or step == total_steps)) or stopping
            if comm.size > 1 and (saving or (cfg.ckpt_every and step % cfg.ckpt_every == 0)):
                same_weights(step)
            if saving and comm.main:
                save_adapter_weights(save_lora_state(model), out / "adapter.safetensors")
            if (cfg.ckpt_every and step % cfg.ckpt_every == 0) or stopping:
                save_ckpt(step)
            if stopping:
                if stop_asked and comm.main:
                    stop_file.unlink(missing_ok=True)
                break
        if last_rec and comm.main:
            saved_args["elapsed_str"] = format_duration(time.perf_counter() - run_t0)
            (out / "args.json").write_text(json.dumps(saved_args, indent=2))
            if not (out / "adapter.safetensors").exists():
                save_adapter_weights(save_lora_state(model), out / "adapter.safetensors")
    finally:
        gc.unfreeze()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        log.close()
        provider.close()
        model.close()
        if train_cache is not None:
            train_cache.close()
        if eval_cache is not None:
            eval_cache.close()
        if wb is not None:
            wb.finish()
    if not comm.main:
        return last_rec
    exported_path: Path | None = None
    if last_rec and cfg.auto_export:
        # only after the model, host tier and caches are released: the export parses the base GGUF's metadata (GBs
        # of Python objects for a big vocab), and stacked on the training peak it ran past the RAM cap (OOM kill, or
        # silent reclaim throttling under MemoryHigh)
        use_sparse_export = (out / "expert_lora.json").exists()
        target_name = "adapter_sparse.gguf" if use_sparse_export else "adapter.gguf"
        print(f"exporting {target_name} ...", flush=True)
        del model, provider, train_cache, eval_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        exported_path = export_gguf_lora(out, gguf_path=resolved_model, sparse_experts=use_sparse_export)
    if last_rec:
        from ._ui import Style

        st_ui = Style()
        elapsed_s = time.perf_counter() - run_t0
        summary_parts = [f"step {last_rec['step']}", f"loss {last_rec['loss']:.4f}"]
        if first_eval_rec[0] is not None and last_eval_rec[0] is not None and last_eval_rec[0] is not first_eval_rec[0]:
            summary_parts.append(
                f"eval {first_eval_rec[0]['eval_loss']:.4f} -> {last_eval_rec[0]['eval_loss']:.4f}"
            )
        summary_parts.append(f"{last_rec['tok_s']:.0f} tok/s")
        print()
        print(st_ui.bold(f"Done in {format_duration(elapsed_s)}") + f" ({' | '.join(summary_parts)})", flush=True)
        print(st_ui.hint("Sample:", f"ruskin sample {out} \"Hello!\" --compare"), flush=True)
        if exported_path is not None:
            adapter_name = out.name.replace(" ", "-") or "my-adapter"
            print(st_ui.hint("Serve: ", f"ruskin serve --model {resolved_model} --lora {adapter_name}={exported_path}"), flush=True)
    return last_rec
