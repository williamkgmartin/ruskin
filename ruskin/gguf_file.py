"""Read a llama.cpp MoE GGUF without loading it into RAM: config from metadata, tensors as mmapped byte views.

Supported GGUF architectures:
- ``qwen4exp`` (Qwen4-35B-A3B: GDN w/ sigmoid gate, QSA sparse attention, 4-stream hyper-connections, PLE)
- ``inkling2_loop`` (Inkling 2 Mini: block attention residuals, 3-pass looped core, rel-bias+sink attn, NVFP4/SiTU MoE)
- ``qwen35moe`` (Qwen3.5-397B-A17B, Qwen3.5-122B-A10B, Qwen3.6-35B-A3B)
- ``qwen3next`` (Qwen3-Next-80B-A3B)
- ``qwen3moe`` (Qwen3-30B-A3B)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .third_party import gguf
import numpy as np
import torch

from . import ggml

SUPPORTED_ARCHS = ("qwen4exp", "inkling2_loop", "qwen35moe", "qwen3next", "qwen3moe")
# Upstream llama.cpp PRs may rename experimental architectures on merge; map aliases to canonical names.
ARCH_ALIASES = {
    "qwen4": "qwen4exp",
    "qwen4moe": "qwen4exp",
    "qwen4_moe": "qwen4exp",
    "inkling2": "inkling2_loop",
}


@dataclass(frozen=True)
class Config:
    n_layers: int
    hidden: int
    vocab: int
    eps: float
    layer_types: tuple[str, ...]  # "linear" | "full" | "sliding"
    # full / sliding attention
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    # GatedDeltaNet (qwen35moe / qwen3next / qwen4exp)
    n_k_heads: int
    n_v_heads: int
    k_head_dim: int
    v_head_dim: int
    conv_kernel: int
    # MoE
    n_experts: int
    top_k: int
    expert_dim: int
    shared_dim: int
    special: dict = field(default_factory=dict)
    arch: str = "qwen35moe"
    # Qwen4 / hyper-connection / PLE / QSA fields
    hc_count: int = 1
    hc_lowrank: int = 0
    ple_dim: int = 0
    ple_layers: tuple[int, ...] = ()
    ple_ngram_size: int = 0
    ple_heads_per_ngram: int = 0
    ple_conv_kernel: int = 0
    ple_eos_token_id: int = 0
    ple_image_token_id: int = 0
    ple_multipliers: tuple[int, ...] = ()
    ple_head_offsets: tuple[int, ...] = ()
    ple_head_vocab_sizes: tuple[int, ...] = ()
    indexer_heads: int = 0
    indexer_key_dim: int = 0
    indexer_topk: int = 0
    compress_ratio: int = 0
    # Inkling 2 Mini (inkling2_loop) fields
    swa_n_kv_heads: int = 0
    sliding_window: int = 0
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 1
    loop_gate_rank: int = 0
    attn_res_block_size: int = 6
    d_rel: int = 0
    rel_extent: int = 0
    log_n_floor: int = 0
    log_alpha: float = 0.0
    qk_clip: float = 0.0
    rel_clip: float = 0.0
    sconv_kernel: int = 0
    gate_softcap: float = 0.0
    up_softcap: float = 0.0
    route_scale: float = 1.0
    unpadded_vocab: int = 0
    final_logit_softcap: float = 0.0

    @property
    def stream_dim(self) -> int:
        return self.hidden * self.hc_count

    @property
    def is_looped(self) -> bool:
        return self.arch == "inkling2_loop" and self.loop_count > 1 and self.loop_end > self.loop_start

    def schedule(self) -> tuple[tuple[int, int], ...]:
        """Logical execution schedule ``((physical_layer, pass_idx), ...)``."""
        if not self.is_looped:
            return tuple((i, 0) for i in range(self.n_layers))
        pre = [(i, 0) for i in range(self.loop_start)]
        mid = [(i, p) for p in range(self.loop_count) for i in range(self.loop_start, self.loop_end)]
        post = [(i, 0) for i in range(self.loop_end, self.n_layers)]
        return tuple(pre + mid + post)


def _shard_paths(path: str) -> list[str]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        if not os.path.exists(path):
            raise FileNotFoundError(f"GGUF file not found: {path}")
        return [path]
    n = int(m.group(3))
    paths = [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        names = ", ".join(os.path.basename(p) for p in missing)
        raise FileNotFoundError(
            f"Incomplete split GGUF: {len(missing)} of {n} shard(s) missing ({names}). "
            f"Ensure all {n} shards are downloaded into {os.path.dirname(os.path.abspath(path)) or '.'}."
        )
    return paths


@dataclass
class TensorRef:
    name: str
    qtype: int
    shape: tuple[int, ...]  # ggml order: ne0 (row length) first
    data: np.ndarray  # mmapped; uint8 rows for quantized types

    @property
    def k(self) -> int:
        return self.shape[0]

    @property
    def rows(self) -> int:
        return int(np.prod(self.shape[1:]))


def _scalar_int(val) -> int:
    return int(val[0]) if isinstance(val, (tuple, list)) else int(val)


class GGUFModel:
    def __init__(self, path: str):
        """``path``: a GGUF, or the first shard of a split GGUF (``*-00001-of-0000N.gguf``)."""
        self.path = os.path.expanduser(path)
        self.shards = _shard_paths(self.path)
        self.readers = [gguf.GGUFReader(p, "r") for p in self.shards]
        self.reader = self.readers[0]
        self.tensors, self.tensor_path = {}, {}
        for p, r in zip(self.shards, self.readers):
            for t in r.tensors:
                self.tensors[t.name] = t
                self.tensor_path[t.name] = p
        self.meta = {}
        for k, v in self.reader.fields.items():
            if not v.data:
                continue
            if v.types[0] == gguf.GGUFValueType.STRING and len(v.data) == 1:
                self.meta[k] = bytes(v.parts[v.data[0]]).decode()
            elif v.types[0] == gguf.GGUFValueType.ARRAY and len(v.types) > 1 and v.types[1] != gguf.GGUFValueType.STRING:
                self.meta[k] = tuple(v.parts[idx].tolist()[0] for idx in v.data)
            elif len(v.data) == 1 and v.types[0] != gguf.GGUFValueType.ARRAY:
                self.meta[k] = v.parts[v.data[0]].tolist()[0]
        self.config = self._config()

    def _config(self) -> Config:
        m = self.meta
        raw_a = m["general.architecture"]
        a = ARCH_ALIASES.get(raw_a, raw_a)
        if a not in SUPPORTED_ARCHS:
            raise ValueError(f"unsupported architecture {raw_a!r}; supported: {', '.join(SUPPORTED_ARCHS)}")
        kv = lambda key, default=None: m[f"{raw_a}.{key}"] if default is None else m.get(f"{raw_a}.{key}", default)
        special = {k.split(".")[-1]: v for k, v in m.items() if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}

        if a == "inkling2_loop":
            n = int(kv("block_count"))
            swa_pat = [bool(x) for x in kv("attention.sliding_window_pattern")]
            layer_types = tuple("sliding" if s else "full" for s in swa_pat)
            hc = kv("attention.head_count")
            hckv = kv("attention.head_count_kv")
            full_ids = [i for i, s in enumerate(swa_pat) if not s] or list(range(n))
            swa_ids = [i for i, s in enumerate(swa_pat) if s] or list(range(n))
            n_heads = int(hc[full_ids[0]]) if isinstance(hc, tuple) else int(hc)
            n_kv_heads = int(hckv[full_ids[0]]) if isinstance(hckv, tuple) else int(hckv)
            swa_n_kv_heads = int(hckv[swa_ids[0]]) if isinstance(hckv, tuple) else int(hckv)
            vocab = int(self.tensors["token_embd.weight"].shape[1].item())
            return Config(
                n_layers=n,
                hidden=int(kv("embedding_length")),
                vocab=vocab,
                eps=float(kv("attention.layer_norm_rms_epsilon", 1e-6)),
                layer_types=layer_types,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=int(kv("attention.key_length")),
                rope_dim=0,
                rope_theta=1.0,
                n_k_heads=0,
                n_v_heads=0,
                k_head_dim=0,
                v_head_dim=0,
                conv_kernel=0,
                n_experts=int(kv("expert_count")),
                top_k=int(kv("expert_used_count")),
                expert_dim=_scalar_int(kv("expert_feed_forward_length")),
                shared_dim=0,
                special=special,
                arch=a,
                swa_n_kv_heads=swa_n_kv_heads,
                sliding_window=int(kv("attention.sliding_window")),
                loop_start=int(kv("loop.start")),
                loop_end=int(kv("loop.end")),
                loop_count=int(kv("loop.count")),
                loop_gate_rank=int(kv("loop.gate_rank")),
                attn_res_block_size=int(kv("attn_res.block_size", 6)),
                d_rel=int(kv("attention.relative_length")),
                rel_extent=int(kv("attention.relative_extent")),
                log_n_floor=int(kv("attention.log_scale_floor")),
                log_alpha=float(kv("attention.log_scale_alpha")),
                qk_clip=float(kv("attention.qk_clip")),
                rel_clip=float(kv("attention.relative_clip")),
                sconv_kernel=int(kv("shortconv.l_cache", 4)),
                gate_softcap=float(kv("activation.situ_beta")),
                up_softcap=float(kv("activation.situ_linear_beta")),
                route_scale=float(kv("expert_weights_scale", 1.0)),
                unpadded_vocab=int(kv("vocab_size_unpadded", vocab)),
                final_logit_softcap=float(kv("final_logit_softcapping", 0.0)),
            )

        n = kv("block_count") - m.get(f"{a}.nextn_predict_layers", 0)
        fai = m.get(f"{a}.full_attention_interval")
        recurrent = m.get(f"{a}.attention.recurrent_layers")
        if recurrent and len(recurrent) >= n:
            full = [not bool(r) for r in recurrent[:n]]
        elif len(self.shards) > 1 and fai:
            full = [(i + 1) % fai == 0 for i in range(n)]
        else:
            full = [self.has(f"blk.{i}.attn_q") for i in range(n)]
        ssm = a != "qwen3moe"
        n_v = kv("ssm.time_step_rank") if ssm else 0
        q4 = a == "qwen4exp"
        ngram_size = kv("ple.ngram_size", 0) if q4 else 0
        heads_per_ngram = kv("ple.heads_per_ngram", 0) if q4 else 0
        ple_per_head = kv("embedding_length_per_layer_input", 0) if q4 else 0
        ratios = kv("attention.compress_ratios", ()) if q4 else ()
        return Config(
            n_layers=n,
            hidden=kv("embedding_length"),
            vocab=self.tensors["token_embd.weight"].shape[1].item(),
            eps=kv("attention.layer_norm_rms_epsilon"),
            layer_types=tuple("full" if f else "linear" for f in full),
            n_heads=kv("attention.head_count"),
            n_kv_heads=kv("attention.head_count_kv"),
            head_dim=kv("attention.key_length"),
            rope_dim=kv("rope.dimension_count", kv("attention.key_length")),
            rope_theta=kv("rope.freq_base"),
            n_k_heads=kv("ssm.group_count") if ssm else 0,
            n_v_heads=n_v,
            k_head_dim=kv("ssm.state_size") if ssm else 0,
            v_head_dim=kv("ssm.inner_size") // n_v if ssm else 0,
            conv_kernel=kv("ssm.conv_kernel") if ssm else 0,
            n_experts=kv("expert_count"),
            top_k=kv("expert_used_count"),
            expert_dim=kv("expert_feed_forward_length"),
            shared_dim=kv("expert_shared_feed_forward_length", 0),
            special=special,
            arch=a,
            hc_count=kv("hyper_connection.count", 1) if q4 else 1,
            hc_lowrank=kv("hyper_connection.low_rank", 0) if q4 else 0,
            ple_dim=ple_per_head * max(0, ngram_size - 1) * heads_per_ngram if q4 else 0,
            ple_layers=tuple(int(i) for i in kv("ple.layers", ())) if q4 else (),
            ple_ngram_size=ngram_size,
            ple_heads_per_ngram=heads_per_ngram,
            ple_conv_kernel=kv("ple.conv_kernel", 0) if q4 else 0,
            ple_eos_token_id=kv("ple.eos_token_id", 0) if q4 else 0,
            ple_image_token_id=kv("ple.image_token_id", 0) if q4 else 0,
            ple_multipliers=tuple(int(x) for x in kv("ple.layer_multipliers", ())) if q4 else (),
            ple_head_offsets=tuple(int(x) for x in kv("ple.head_offsets", ())) if q4 else (),
            ple_head_vocab_sizes=tuple(int(x) for x in kv("ple.head_vocab_sizes", ())) if q4 else (),
            indexer_heads=kv("attention.indexer.head_count", 0) if q4 else 0,
            indexer_key_dim=kv("attention.indexer.key_length", 0) if q4 else 0,
            indexer_topk=kv("attention.indexer.top_k", 0) if q4 else 0,
            compress_ratio=max(int(r) for r in ratios) if ratios else 0,
        )

    def ref(self, name: str) -> TensorRef:
        t = self.tensors[name if name in self.tensors else f"{name}.weight"]
        return TensorRef(t.name, int(t.tensor_type), tuple(int(s) for s in t.shape), t.data)

    def has(self, name: str) -> bool:
        return name in self.tensors or f"{name}.weight" in self.tensors

    def raw_bytes(self, ref: TensorRef) -> np.ndarray:
        return ref.data.reshape(-1).view(np.uint8)

    def to_gpu_raw(self, name: str, device="cuda") -> tuple[torch.Tensor, TensorRef]:
        ref = self.ref(name)
        return torch.from_numpy(np.array(self.raw_bytes(ref), copy=True)).to(device), ref

    def dequant(self, name: str, dtype=torch.bfloat16, device="cuda") -> torch.Tensor:
        raw, ref = self.to_gpu_raw(name, device)
        w = ggml.dequantize(raw, ref.qtype, ref.k, dtype)
        return w.view(*reversed(ref.shape))

    def expert_slices(self, layer: int, proj: str) -> tuple[np.ndarray, TensorRef]:
        """``[n_experts, bytes_per_expert]`` uint8 view of ``ffn_{proj}_exps`` (handles merged ``ffn_gate_up_exps``)."""
        if proj in ("gate", "up") and self.has(f"blk.{layer}.ffn_gate_up_exps"):
            ref = self.ref(f"blk.{layer}.ffn_gate_up_exps")
            arr = self.raw_bytes(ref).reshape(ref.shape[2], -1)
            half_bytes = arr.shape[1] // 2
            half_rows = ref.shape[1] // 2
            sub_ref = TensorRef(ref.name, ref.qtype, (ref.shape[0], half_rows, ref.shape[2]), ref.data)
            return (arr[:, :half_bytes] if proj == "gate" else arr[:, half_bytes:]), sub_ref
        ref = self.ref(f"blk.{layer}.ffn_{proj}_exps")
        return self.raw_bytes(ref).reshape(ref.shape[2], -1), ref

    def expert_scales(self, layer: int, device="cuda") -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Optional per-expert fp32 global weight scales ``(scale_gu [E], scale_down [E])`` (e.g. NVFP4 / Q3_K_XL)."""
        gu_name = f"blk.{layer}.ffn_gate_up_exps.scale"
        d_name = f"blk.{layer}.ffn_down_exps.scale"
        s_gu = self.dequant(gu_name, torch.float32, device).reshape(-1) if gu_name in self.tensors else None
        s_d = self.dequant(d_name, torch.float32, device).reshape(-1) if d_name in self.tensors else None
        return s_gu, s_d


def numpy_dequant(ref: TensorRef, rows: slice | None = None) -> np.ndarray:
    """CPU oracle (gguf-py): ``[rows, k]`` float32."""
    data = ref.data.reshape(-1, ref.data.shape[-1]) if ref.qtype not in (ggml.F32,) else ref.data.reshape(-1, ref.k)
    if rows is not None:
        data = data[rows]
    out = gguf.quants.dequantize(np.ascontiguousarray(data), gguf.GGMLQuantizationType(ref.qtype))
    return out.reshape(-1, ref.k).astype(np.float32)
