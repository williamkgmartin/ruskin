"""Prefix activation cache for frozen lower layers (``--prefix-cache-layer K``)."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..arch.model import Model, Timer, _forward_phase, _masks
from ..data import Micro, _pack, _pack_greedy, normalize_spans
from ..gguf_file import GGUFModel
from ..kernels.act_quant import pack_act
from .host_tier import HostTier
from .streaming import StreamingExperts


def loss_norm(examples) -> tuple[int, int]:
    """(examples with a scored token, scored tokens): what ``make_indexed_step`` divides the loss weights by."""
    counts = [sum(e - s for s, e in normalize_spans(i, p)) for i, p in examples]
    return sum(1 for n in counts if n), sum(counts)


def make_indexed_step(examples: list[tuple[list[int], int | list[tuple[int, int]]]], indices: list[int],
                      tokens_per_micro: int, pad_id: int, token_mean: bool = False,
                      micro_cost: int = 256, norm: tuple[int, int] | None = None) -> tuple[list[Micro], list[list[int]]]:
    """``norm``: ``loss_norm`` of the whole step when ``examples`` are only one GPU's part of it."""
    normed = [(i, normalize_spans(i, p)) for i, p in examples]
    n_ex, n_scored = norm or loss_norm(examples)
    paired = sorted(zip(indices, normed), key=lambda t: len(t[1][0]))
    ex_only = [ex for _, ex in paired]
    packed_ex = _pack(ex_only, tokens_per_micro, micro_cost) if micro_cost else _pack_greedy(ex_only, tokens_per_micro)
    micros_items, o = [], 0
    for grp in packed_ex:
        micros_items.append(paired[o:o + len(grp)])
        o += len(grp)

    out_micros, out_ids = [], []
    for mb in micros_items:
        T = max(len(ex[0]) for _, ex in mb)
        ids = torch.full((len(mb), T), pad_id, dtype=torch.long)
        w = torch.zeros(len(mb), T)
        ex_idxs = []
        for b, (ex_idx, (i, spans)) in enumerate(mb):
            ex_idxs.append(ex_idx)
            ids[b, : len(i)] = torch.tensor(i)
            ex_toks = sum(e - s for s, e in spans)
            if ex_toks > 0:
                val = 1.0 / n_scored if token_mean else 1.0 / (n_ex * ex_toks)
                for s, e in spans:
                    w[b, s:e] = val
        lengths = torch.tensor([len(ex[0]) for _, ex in mb], dtype=torch.long)
        out_micros.append(Micro(ids, w, sum(len(ex[0]) for _, ex in mb), lengths))
        out_ids.append(ex_idxs)
    return out_micros, out_ids


def is_cache_valid(cache_dir: Path, meta_key: dict, has_eval: bool) -> bool:
    for split, required in [("train", True), ("eval", has_eval)]:
        if not required:
            continue
        mp = cache_dir / f"{split}_meta.json"
        bp = cache_dir / f"{split}_data.bin"
        if not mp.exists() or not bp.exists():
            return False
        try:
            meta = json.loads(mp.read_text())
            if meta.get("version") != 1 or meta.get("key") != meta_key:
                return False
            if bp.stat().st_size != meta.get("total_bytes"):
                return False
        except Exception:
            return False
    return True


def _write_split_cache(model: Model, provider, examples: list[tuple[list[int], int]], split: str, cache_dir: Path,
                       meta_key: dict, pad_id: int, tokens_per_micro: int, micro_cost: int,
                       batch_tokens: int) -> dict:
    H = model.c.stream_dim
    lengths = [len(ex[0]) for ex in examples]
    offsets, total_bytes = [], 0
    for ln in lengths:
        offsets.append(total_bytes)
        total_bytes += ln * (H + 4)

    tmp_bin = cache_dir / f"{split}_data.bin.tmp"
    final_bin = cache_dir / f"{split}_data.bin"
    final_meta = cache_dir / f"{split}_meta.json"

    micros, micro_ex_ids = make_indexed_step(examples, list(range(len(examples))), tokens_per_micro, pad_id,
                                             token_mean=False, micro_cost=micro_cost)
    t_split = time.perf_counter()
    done_ex = 0
    with open(tmp_bin, "wb") as f:
        if total_bytes > 0:
            f.truncate(total_bytes)
        i = 0
        while i < len(micros):
            j, n = i, 0
            while j < len(micros) and (j == i or n + micros[j].ids.numel() <= batch_tokens):
                n += micros[j].ids.numel()
                j += 1
            grp_inputs = [mb.ids for mb in micros[i:j]]
            grp_lengths = [mb.lengths for mb in micros[i:j]]
            _, _, used, last, _ = _forward_phase(
                model, grp_inputs, provider, "cuda", Timer(), keep=False, batched_ffn=True,
                masks=_masks(grp_inputs, pad_id, grp_lengths), act_quant="bf16", update_active=True,
            )
            del used
            for m, ex_ids in enumerate(micro_ex_ids[i:j]):
                act_m = last[m]
                for b, ex_idx in enumerate(ex_ids):
                    T_real = lengths[ex_idx]
                    q, s = pack_act(act_m[b, :T_real], "fp8")
                    f.seek(offsets[ex_idx])
                    f.write(q.view(torch.uint8).cpu().numpy().tobytes())
                    f.write(s.cpu().numpy().tobytes())
                done_ex += len(ex_ids)
            del last
            i = j
            print(f"  prefix cache [{split}]: {done_ex}/{len(examples)} examples ({time.perf_counter() - t_split:.0f}s)", flush=True)

    os.replace(tmp_bin, final_bin)
    meta = {
        "version": 1,
        "key": meta_key,
        "hidden": H,
        "n_examples": len(examples),
        "total_tokens": sum(lengths),
        "total_bytes": total_bytes,
        "offsets": offsets,
        "lengths": lengths,
    }
    final_meta.write_text(json.dumps(meta))
    return {"tokens": sum(lengths), "bytes": total_bytes}


def build_prefix_cache(g: GGUFModel, prefix_layer: int, cache_dir: Path, meta_key: dict,
                       train_examples: list[tuple[list[int], int]], eval_examples: list[tuple[list[int], int]],
                       pad_id: int, n_slots: int = 0, reserve_gb: float = 2.5, dense_offload: bool = False,
                       host_cache_gb: float = 0.0, disk_threads: int = 8, moe_chunk: int = 8192,
                       tokens_per_micro: int = 4096, micro_cost: int = 256, batch_tokens: int = 32768,
                       routing_counts: dict | None = None, ple_cache_mb: int | None = None,
                       ple_ram_resident: bool = False, dtype: torch.dtype = torch.bfloat16) -> dict:
    cache_dir = Path(cache_dir)
    if is_cache_valid(cache_dir, meta_key, bool(eval_examples)):
        t_meta = json.loads((cache_dir / "train_meta.json").read_text())
        e_bytes = json.loads((cache_dir / "eval_meta.json").read_text())["total_bytes"] if eval_examples else 0
        print(f"prefix cache HIT in {cache_dir} (L0..{prefix_layer - 1}, "
              f"train {t_meta['total_bytes'] / (1 << 30):.2f} GiB, eval {e_bytes / (1 << 30):.2f} GiB)", flush=True)
        return {"skipped": True, "build_s": 0.0, "train_bytes": t_meta["total_bytes"], "eval_bytes": e_bytes}

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    layers = list(range(prefix_layer))
    model = Model(g, layers, rank=0, dtype=dtype, head=False, dense_offload=dense_offload,
                  ple_cache_mb=ple_cache_mb, ple_ram_resident=ple_ram_resident)
    for L in model.layers:
        L.mlp.token_chunk = moe_chunk
    del L  # it would keep the last layer, and through its provider the whole expert pool, alive past the cleanup below
    torch.cuda.synchronize()
    free, _ = torch.cuda.mem_get_info()
    slot_bytes = max(sum(g.expert_slices(l, p)[0].shape[1] for p in ("gate", "up", "down")) for l in layers)
    slot_bytes = (slot_bytes + 255) // 256 * 256
    max_slots = len(layers) * g.config.n_experts
    use_slots = n_slots or min(max_slots, max(g.config.top_k, int((free - reserve_gb * 2**30) // slot_bytes)))
    host = None
    if host_cache_gb:
        h0 = HostTier(g, layers, n_slots=1, threads=disk_threads)
        sb = h0.slot_bytes
        h0.close()
        host = HostTier(g, layers, n_slots=max(g.config.top_k * 2, int(host_cache_gb * (1 << 30) // sb)), threads=disk_threads)
    provider = StreamingExperts(g, layers, n_slots=use_slots, host=host)
    model.set_experts(provider)
    if routing_counts is not None:
        model.seed_active_experts(routing_counts)

    print(f"building prefix cache L0..{prefix_layer - 1} in {cache_dir} "
          f"(slots={use_slots}, batch_tokens={batch_tokens})...", flush=True)
    try:
        tr = _write_split_cache(model, provider, train_examples, "train", cache_dir, meta_key, pad_id,
                                tokens_per_micro, micro_cost, batch_tokens)
        ev = _write_split_cache(model, provider, eval_examples, "eval", cache_dir, meta_key, pad_id,
                                tokens_per_micro, micro_cost, batch_tokens) if eval_examples else {"tokens": 0, "bytes": 0}
    finally:
        provider.close()
        model.close()
        del model, provider, host
        gc.collect()
        torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    print(f"prefix cache built in {dt:.1f}s: train {tr['tokens']} tok ({tr['bytes'] / (1 << 30):.2f} GiB), "
          f"eval {ev['tokens']} tok ({ev['bytes'] / (1 << 30):.2f} GiB)", flush=True)
    return {"skipped": False, "build_s": dt, "train_bytes": tr["bytes"], "eval_bytes": ev["bytes"]}


class PrefixCacheReader:
    def __init__(self, cache_dir: Path, split: str):
        cache_dir = Path(cache_dir)
        meta = json.loads((cache_dir / f"{split}_meta.json").read_text())
        self.H: int = meta["hidden"]
        self.offsets: list[int] = meta["offsets"]
        self.lengths: list[int] = meta["lengths"]
        self.fd: int | None = os.open(cache_dir / f"{split}_data.bin", os.O_RDONLY)

    def load_microbatch(self, ex_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(ex_indices)
        T_max = max(self.lengths[idx] for idx in ex_indices)
        q = torch.zeros(B, T_max, self.H, dtype=torch.uint8)
        s = torch.zeros(B, T_max, dtype=torch.float32)
        q_np = q.numpy()
        s_np = s.numpy()
        for b, idx in enumerate(ex_indices):
            T = self.lengths[idx]
            qb = T * self.H
            sb = T * 4
            raw = os.pread(self.fd, qb + sb, self.offsets[idx])
            q_np[b, :T] = np.frombuffer(raw, dtype=np.uint8, count=qb).reshape(T, self.H)
            s_np[b, :T] = np.frombuffer(raw, dtype=np.float32, count=T, offset=qb)
        return q.view(torch.float8_e4m3fn), s

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
