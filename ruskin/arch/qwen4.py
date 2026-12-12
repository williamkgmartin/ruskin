"""Qwen4-35B-A3B (``qwen4exp``) modules for ruskin: hyper-connections, PLE n-gram layers, QSA sparse attention, and decoder block."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import ggml
from .._env import env_bool, env_int
from ..gguf_file import GGUFModel
from ..runtime.pinned import copy_to_pinned
from ..kernels.hc_triton import GroupedRMSNormFn, HCCombineFn, HCGateMixFn
from .layers import (
    GatedDeltaNet,
    LoRALinear,
    MoE,
    QLinear,
    QWeight,
    apply_rope,
    rms_norm,
    rope_cos_sin,
)

HC_TRITON = env_bool("HC_TRITON", True)
PLE_CACHE_MB = env_int("PLE_CACHE_MB", 192)


def group_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int) -> torch.Tensor:
    if HC_TRITON and x.is_cuda and x.shape[-1] // num_groups <= 4096:
        return GroupedRMSNormFn.apply(x, weight, eps, num_groups)
    xf = x.float().unflatten(-1, (num_groups, -1))
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf.flatten(-2) * weight.float()).to(x.dtype)


class GatedResidual(nn.Module):
    """Hyper-connection mix & combine over ``hc_count`` packed residual streams."""

    def __init__(self, g: GGUFModel, prefix: str, *, use_combine: bool = True, device="cuda"):
        super().__init__()
        c = g.config
        self.hc_count = c.hc_count
        self.hidden = c.hidden
        self.lowrank = c.hc_lowrank
        self.eps = c.eps
        self.use_combine = use_combine
        self.register_buffer("hc_norm", g.dequant(f"{prefix}_norm", torch.float32, device).reshape(-1), persistent=False)
        if use_combine:
            if g.has(f"{prefix}_down_inject"):
                self.down_inject = QLinear(QWeight.load(g, f"{prefix}_down_inject", device))
                self.down = self.inject = None
            else:
                self.down_inject = None
                self.down = QLinear(QWeight.load(g, f"{prefix}_down", device))
                self.inject = QLinear(QWeight.load(g, f"{prefix}_inject", device))
        else:
            self.down_inject = self.inject = None
            self.down = QLinear(QWeight.load(g, f"{prefix}_down", device))
        self.up = QLinear(QWeight.load(g, f"{prefix}_up", device))

    def mix(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        rn = group_rms_norm(r, self.hc_norm, self.eps, self.hc_count)
        if self.use_combine:
            if self.down_inject is not None:
                di = self.down_inject(rn)
                lora, s = di[..., : self.lowrank], di[..., self.lowrank : self.lowrank + self.hc_count]
            else:
                lora, s = self.down(rn), self.inject(rn)
        else:
            lora, s = self.down(rn), None
        gate = self.up(F.silu(lora / self.hc_count))
        if HC_TRITON and rn.is_cuda and self.hidden <= 4096:
            x = HCGateMixFn.apply(rn, gate, self.hc_count)
        else:
            x = (torch.sigmoid(gate) * rn).unflatten(-1, (self.hc_count, self.hidden)).mean(dim=-2)
        return x, s

    def combine(self, r: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if HC_TRITON and r.is_cuda and self.hidden <= 4096:
            return HCCombineFn.apply(r, y, s, self.hc_count)
        scale = 2.0 * torch.sigmoid(s.float() / self.hc_count)
        return r + (scale.unsqueeze(-1) * y.float().unsqueeze(-2)).flatten(-2).to(r.dtype)


def ple_hash_rows(
    ids: torch.Tensor,
    multipliers: tuple[int, ...] | list[int],
    head_sizes: tuple[int, ...] | list[int],
    head_offsets: tuple[int, ...] | list[int],
    eos_id: int,
) -> torch.Tensor:
    ids_np = ids.detach().cpu().numpy().astype(np.int64, copy=False)
    B, T = ids_np.shape
    prev1 = np.empty_like(ids_np)
    prev1[:, 0] = eos_id
    if T > 1:
        prev1[:, 1:] = ids_np[:, :-1]
    prev2 = np.empty_like(ids_np)
    prev2[:, :2] = eos_id
    if T > 2:
        prev2[:, 2:] = ids_np[:, :-2]
    prev2 = np.where(prev1 == eos_id, np.int64(eos_id), prev2)

    m0, m1, m2 = np.int64(multipliers[0]), np.int64(multipliers[1]), np.int64(multipliers[2])
    with np.errstate(over="ignore"):
        bigram = (ids_np * m0) ^ (prev1 * m1)
        trigram = bigram ^ (prev2 * m2)

    heads = len(head_sizes)
    half = heads // 2
    rows = np.empty((B, T, heads), dtype=np.int64)
    for h in range(heads):
        val = bigram if h < half else trigram
        sz = np.int64(head_sizes[h])
        rows[:, :, h] = np.mod(val, sz) + np.int64(head_offsets[h])
    return torch.from_numpy(rows)


class PLETable:
    """Quantized PLE table (``per_layer_token_embd.weight``): bounded RAM cache or full RAM-resident mode."""

    def __init__(self, g: GGUFModel, cache_mb: int | None = None, ram_resident: bool = False):
        ref = g.ref("per_layer_token_embd")
        self.qtype = ref.qtype
        self.k = ref.k
        self.rb = ggml.row_bytes(self.qtype, self.k)
        self.multipliers = g.config.ple_multipliers
        self.head_sizes = g.config.ple_head_vocab_sizes
        self.head_offsets = g.config.ple_head_offsets
        self.eos_id = g.config.ple_eos_token_id
        t = g.tensors["per_layer_token_embd.weight"]
        self._path = g.tensor_path["per_layer_token_embd.weight"]
        self._base_off = int(t.data_offset)
        self._nbytes = int(t.data.nbytes)
        self._ram_view: np.ndarray | None = None
        self._fd = -1
        self._pool = None
        self._mask = np.int64(0)
        self._tags = None
        self._cache = None
        self.cache_hits = 0
        self.cache_misses = 0

        if ram_resident:
            # High-RAM machines (64 GB+): read straight from the mmapped shard without POSIX_FADV_DONTNEED
            self._ram_view = g.raw_bytes(ref).reshape(-1, self.rb)
            return

        self._fd = os.open(self._path, os.O_RDONLY)
        try:
            os.posix_fadvise(self._fd, self._base_off, self._nbytes, os.POSIX_FADV_RANDOM)
            os.posix_fadvise(self._fd, self._base_off, self._nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        mb = PLE_CACHE_MB if cache_mb is None else int(cache_mb)
        if mb > 0:
            raw_slots = max(1024, (mb * (1 << 20)) // (self.rb + 8))
            n_slots = 1 << (raw_slots.bit_length() - 1)
            self._mask = np.int64(n_slots - 1)
            self._tags = np.full(n_slots, -1, dtype=np.int64)
            self._cache = np.empty((n_slots, self.rb), dtype=np.uint8)
        self._pool = ThreadPoolExecutor(max_workers=4)

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if getattr(self, "_fd", -1) >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __del__(self) -> None:
        self.close()

    def _pread_rows(self, row_ids: np.ndarray, out: np.ndarray) -> None:
        fd, base, rb = self._fd, self._base_off, self.rb
        n = int(row_ids.size)
        if n == 0:
            return

        def _chunk(lo: int, hi: int) -> None:
            for i in range(lo, hi):
                out[i] = np.frombuffer(os.pread(fd, rb, base + int(row_ids[i]) * rb), dtype=np.uint8)

        if n >= 256 and self._pool is not None:
            step = (n + 3) // 4
            futs = [self._pool.submit(_chunk, lo, min(lo + step, n)) for lo in range(0, n, step)]
            for f in futs:
                f.result()
        else:
            _chunk(0, n)
        try:
            os.posix_fadvise(fd, base, self._nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    def lookup(self, ids: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        row_ids = ple_hash_rows(ids, self.multipliers, self.head_sizes, self.head_offsets, self.eos_id)
        flat = row_ids.numpy().reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        if self._ram_view is not None:
            self.cache_hits += int(uniq.size)
            out = np.ascontiguousarray(self._ram_view[uniq])
        else:
            out = np.empty((uniq.size, self.rb), dtype=np.uint8)
            if self._cache is not None:
                slots = uniq & self._mask
                hit = self._tags[slots] == uniq
                n_hit = int(hit.sum())
                self.cache_hits += n_hit
                self.cache_misses += int(uniq.size) - n_hit
                if n_hit:
                    out[hit] = self._cache[slots[hit]]
                miss_idx = np.nonzero(~hit)[0]
                if miss_idx.size:
                    miss_rows = uniq[miss_idx]
                    miss_buf = np.empty((miss_idx.size, self.rb), dtype=np.uint8)
                    self._pread_rows(miss_rows, miss_buf)
                    out[miss_idx] = miss_buf
                    miss_slots = slots[miss_idx]
                    self._cache[miss_slots] = miss_buf
                    self._tags[miss_slots] = miss_rows
            else:
                self.cache_misses += int(uniq.size)
                self._pread_rows(uniq, out)
        raw = torch.from_numpy(out).to(device, non_blocking=device.type == "cuda")
        deq = ggml.dequantize(raw, self.qtype, self.k, dtype)
        inv_t = torch.from_numpy(inv.astype(np.int64, copy=False)).to(device, non_blocking=device.type == "cuda")
        return deq[inv_t].view(*row_ids.shape[:-1], -1)


class PLELayer(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, table: PLETable, rank: int, dtype: torch.dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.table = table
        self.hc_count = c.hc_count
        self.hidden = c.hidden
        self.eps = c.eps
        self.dilation = max(1, c.ple_ngram_size)
        self.left_pad = max(0, (c.ple_conv_kernel - 1) * self.dilation)
        self.key_proj = LoRALinear(QWeight.load(g, f"{p}ple_key", device), rank)
        self.value_proj = LoRALinear(QWeight.load(g, f"{p}ple_value", device), rank)
        self.register_buffer("norm_key", g.dequant(f"{p}ple_norm_key", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("norm_query", g.dequant(f"{p}ple_norm_query", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("norm_conv", g.dequant(f"{p}ple_norm_conv", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("conv_w", g.dequant(f"{p}ple_conv1d", torch.float32, device).unsqueeze(1), persistent=False)

    def forward(self, r: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb = self.table.lookup(ids, r.dtype, r.device)
        key = group_rms_norm(self.key_proj(emb), self.norm_key, self.eps, self.hc_count)
        val = self.value_proj(emb)
        qry = group_rms_norm(r, self.norm_query, self.eps, self.hc_count)
        kf = key.unflatten(-1, (self.hc_count, self.hidden)).float()
        qf = qry.unflatten(-1, (self.hc_count, self.hidden)).float()
        gate = (kf * qf).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
        gated = (gate * val.float().unsqueeze(-2)).flatten(-2).to(r.dtype)
        xc = group_rms_norm(gated, self.norm_conv, self.eps, self.hc_count)
        xc_t = F.pad(xc.transpose(1, 2), (self.left_pad, 0))
        conv = F.conv1d(xc_t, self.conv_w.to(xc.dtype), groups=r.shape[-1], dilation=self.dilation)
        return gated + F.silu(conv.transpose(1, 2))


class QSAAttention(nn.Module):
    def __init__(self, g: GGUFModel, layer: int, rank: int, dtype: torch.dtype, device="cuda"):
        super().__init__()
        c, p = g.config, f"blk.{layer}."
        self.c = c
        self.q = LoRALinear(QWeight.load(g, f"{p}attn_q", device), rank)
        self.k = LoRALinear(QWeight.load(g, f"{p}attn_k", device), rank)
        self.v = LoRALinear(QWeight.load(g, f"{p}attn_v", device), rank)
        self.o = LoRALinear(QWeight.load(g, f"{p}attn_output", device), rank)
        self.register_buffer("q_norm", g.dequant(f"{p}attn_q_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("k_norm", g.dequant(f"{p}attn_k_norm", torch.float32, device).reshape(-1), persistent=False)
        self.idx_q = QLinear(QWeight.load(g, f"{p}indexer.q_proj", device))
        self.idx_k = QLinear(QWeight.load(g, f"{p}indexer.k_proj", device))
        self.register_buffer("idx_q_norm", g.dequant(f"{p}indexer.q_norm", torch.float32, device).reshape(-1), persistent=False)
        self.register_buffer("idx_k_norm", g.dequant(f"{p}indexer.k_norm", torch.float32, device).reshape(-1), persistent=False)

    def _sparse_mask(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
        c = self.c
        B, T, _ = x.shape
        if T <= c.indexer_topk or c.compress_ratio <= 1:
            return None
        R = c.compress_ratio
        n_full = T // R
        if n_full * R <= c.indexer_topk:
            return None
        with torch.no_grad():
            iq = rms_norm(
                self.idx_q(x).view(B, T, c.indexer_heads, c.indexer_key_dim),
                self.idx_q_norm,
                c.eps,
            )
            iq = apply_rope(iq.transpose(1, 2), cos, sin).transpose(1, 2)
            ik_raw = self.idx_k(x)[:, : n_full * R].view(B, n_full, R, c.indexer_key_dim).float().mean(dim=2)
            kbar = rms_norm(ik_raw, self.idx_k_norm, c.eps).to(x.dtype)
            b_idx = torch.arange(n_full, device=x.device) * R
            kbar = apply_rope(kbar, cos[b_idx], sin[b_idx])
            scores = torch.einsum("bthd,bsd->bths", iq.float(), kbar.float()).clamp_min(0.0).sum(dim=2)
            scores = scores / math.sqrt(c.indexer_key_dim)
            q_pos = torch.arange(T, device=x.device)[:, None]
            blk_end = (torch.arange(n_full, device=x.device)[None, :] + 1) * R - 1
            causal_blk = blk_end <= q_pos
            scores = scores.masked_fill(~causal_blk[None, :, :], float("-inf"))
            k_blk = min(n_full, max(1, c.indexer_topk // R))
            top_blk = torch.topk(scores, k_blk, dim=-1).indices
            keep_blk = torch.zeros(B, T, n_full, dtype=torch.bool, device=x.device)
            keep_blk.scatter_(2, top_blk, True)
            keep_blk = keep_blk & causal_blk[None, :, :]
            mask = torch.zeros(B, T, T, dtype=torch.bool, device=x.device)
            mask[:, :, : n_full * R] = keep_blk.repeat_interleave(R, dim=-1)
            cur_blk = q_pos // R
            same_or_tail = (torch.arange(T, device=x.device)[None, :] // R >= cur_blk) & (
                torch.arange(T, device=x.device)[None, :] <= q_pos
            )
            mask = mask | same_or_tail[None, :, :]
            return mask.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c
        B, T, _ = x.shape
        hd = c.head_dim
        qx, kx, vx = self.q(x), self.k(x), self.v(x)
        q, gate = qx.view(B, T, c.n_heads, 2 * hd).chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rms_norm(q, self.q_norm, c.eps).transpose(1, 2)
        k = rms_norm(kx.view(B, T, c.n_kv_heads, hd), self.k_norm, c.eps).transpose(1, 2)
        v = vx.view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        cos, sin = rope_cos_sin(c, T, x.device, x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        mask = self._sparse_mask(x, cos, sin)
        if mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=hd**-0.5)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True, scale=hd**-0.5)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.o(o * torch.sigmoid(gate))


class Qwen4Layer(nn.Module):
    """Single ``qwen4exp`` decoder layer: optional PLE + HC + (GDN | QSA) + HC + MoE."""

    def __init__(self, g: GGUFModel, layer: int, rank: int = 16, dtype=torch.bfloat16,
                 ple_table: PLETable | None = None, device="cuda"):
        super().__init__()
        c = g.config
        self.c, self.layer, self.kind = c, layer, c.layer_types[layer]
        self.ple = PLELayer(g, layer, ple_table, rank, dtype, device=device) if (
            ple_table is not None and layer in c.ple_layers
        ) else None
        self.attn_hc = GatedResidual(g, f"blk.{layer}.hc_attn", use_combine=True, device=device)
        self.mixer = (
            GatedDeltaNet(g, layer, rank, dtype, device=device)
            if self.kind == "linear"
            else QSAAttention(g, layer, rank, dtype, device=device)
        )
        self.mlp_hc = GatedResidual(g, f"blk.{layer}.hc_ffn", use_combine=True, device=device)
        self.mlp = MoE(g, layer, rank, dtype, device=device)
        self.host_arena = None  # the training step's PinnedArena while a step runs (model._layer_major_step)

    def mix(self, r: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.ple is not None:
            assert ids is not None, f"layer {self.layer} has PLE and requires token ids"
            r = r + self.ple(r, ids)
        x, s = self.attn_hc.mix(r)
        return self.attn_hc.combine(r, self.mixer(x), s)

    def ffn(self, h: torch.Tensor) -> torch.Tensor:
        if h.requires_grad and h.shape[0] > 8192:
            x, s = torch.utils.checkpoint.checkpoint(self.mlp_hc.mix, h, use_reentrant=False)
        else:
            x, s = self.mlp_hc.mix(h)
        y = self.mlp(x)
        plans = self.mlp.plans
        if plans is not None:
            if not self.mlp.skip_expert_forward:
                plans["_hc_y"] = copy_to_pinned(y.detach(), self.host_arena)
            elif "_hc_y" in plans:
                y_val = plans.pop("_hc_y").to(y.device, dtype=y.dtype, non_blocking=True)
                y = y + (y_val - y.detach())
        return self.mlp_hc.combine(h, y, s)

    def forward(self, r: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.mix(r, ids=ids)
        B, T, W = h.shape
        return self.ffn(h.reshape(-1, W)).view(B, T, W)

    def lora_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
