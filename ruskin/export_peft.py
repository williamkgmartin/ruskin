"""Export a trained Ruskin LoRA adapter as a Hugging Face PEFT adapter (``adapter_config.json`` +
``adapter_model.safetensors``), the format vLLM, PEFT and ``llama.cpp/convert_lora_to_gguf.py`` load.

Ruskin trains against the GGUF base, whose tensors ``convert_hf_to_gguf.py`` has renamed, split, fused and reordered
from the Hugging Face checkpoint. This module undoes those layout changes so that each delta lands on the HF module
whose weight became the GGUF tensor:

- Gated DeltaNet, Qwen3.5 / Qwen4 (``qwen35moe``, ``qwen4exp``): GGUF stores V heads tiled (``[K0, K1, K0, K1, ...]``),
  HF stores them grouped by K head. The rows of ``in_proj_qkv`` (V part) and ``in_proj_z`` and the columns of
  ``out_proj`` are permuted back. A fused ``attn_qkv_gate`` LoRA is split into ``in_proj_qkv`` + ``in_proj_z``; both
  share its ``A``, so the split is exact.
- Gated DeltaNet, Qwen3-Next (``qwen3next``): HF's single ``in_proj_qkvz`` interleaves ``[q, k, v, z]`` per K head.
  A legacy ``ssm_in`` already has that layout; split ``attn_qkv`` + ``attn_gate`` (or fused ``attn_qkv_gate``) LoRAs
  are interleaved back. Two separate LoRAs become one of rank ``r1 + r2`` (``A`` stacked, ``B`` block-diagonal).
- Attention, shared experts and PLE projections keep their layout and only change name.

PEFT applies ``lora_alpha / r`` with one ``r`` per adapter; to stay loadable by servers that do not read
``rank_pattern`` (vLLM), every module is zero-padded to the largest rank and the per-module scale difference is folded
into ``B``. The delta ``scale * B @ A`` of every module is unchanged.

Routed-expert LoRA (``--expert-lora-k``) is not exported here yet; ``skip_experts=True`` drops it explicitly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from gguf import Keys
from safetensors.torch import save_file as save_safetensors

from .export import _encode, adapter_tensors, load_adapter_weights
from .gguf_file import ARCH_ALIASES
from .hf_hub import resolve_model_path
from .third_party.gguf import GGUFReader

# Architectures whose HF checkpoint lays out the GDN input projection as Qwen3.5 does (separate in_proj_qkv and
# in_proj_z, V heads grouped by K head) vs. Qwen3-Next's interleaved in_proj_qkvz.
QWEN35_GDN = ("qwen35moe", "qwen35", "qwen4exp")
QWEN3NEXT_GDN = ("qwen3next",)
SUPPORTED = QWEN35_GDN + QWEN3NEXT_GDN + ("qwen3moe",)

# Default HF prefix of the decoder layers: the Qwen3.5 / Qwen4 checkpoints are ``*ForConditionalGeneration``
# (text model under ``model.language_model``); Qwen3-Next and Qwen3-MoE are plain causal LMs.
DEFAULT_PREFIX = {"qwen35moe": "model.language_model.layers", "qwen35": "model.language_model.layers",
                  "qwen4exp": "model.language_model.layers",
                  "qwen3next": "model.layers", "qwen3moe": "model.layers"}

# GGUF tensor (without ``blk.{i}.`` / ``.weight``) -> HF module, for tensors whose layout is unchanged.
PLAIN = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ple_key": "ple.key_proj",
    "ple_value": "ple.value_proj",
}
GDN_IN = ("attn_qkv", "attn_gate", "attn_qkv_gate", "ssm_in")
PEFT_DTYPES = ("f32", "f16", "bf16")


class GDNDims:
    """Gated DeltaNet head geometry, from the base GGUF's ssm.* keys (convert_hf_to_gguf copies them from the HF
    config)."""

    def __init__(self, n_k: int, n_v: int, d_k: int, d_v: int):
        if n_k <= 0 or n_v % n_k:
            raise ValueError(f"GDN: num_v_heads {n_v} must be a positive multiple of num_k_heads {n_k}")
        self.n_k, self.n_v, self.d_k, self.d_v = n_k, n_v, d_k, d_v
        self.r = n_v // n_k
        self.qk = n_k * d_k  # rows of q (and of k)
        self.v = n_v * d_v  # rows of v (and of z)

    @classmethod
    def from_gguf(cls, reader: GGUFReader, arch: str) -> "GDNDims | None":
        def get(key):
            f = reader.fields.get(f"{arch}.{key}")
            return None if f is None else int(f.parts[-1][0])

        n_k, n_v, d_k, inner = (get(k) for k in ("ssm.group_count", "ssm.time_step_rank", "ssm.state_size",
                                                  "ssm.inner_size"))
        if not (n_k and n_v and d_k and inner):
            return None
        return cls(n_k, n_v, d_k, inner // n_v)

    def untile_v(self, head_dim: int) -> np.ndarray:
        """Index ``p`` with ``grouped = tiled[p]``: inverse of convert_hf_to_gguf's ``_reorder_v_heads``."""
        n = self.n_v * head_dim
        tiled_from_grouped = np.arange(n).reshape(self.n_k, self.r, head_dim).transpose(1, 0, 2).reshape(n)
        return np.argsort(tiled_from_grouped)

    def qkvz_rows(self) -> np.ndarray:
        """Index ``p`` with ``in_proj_qkvz = concat(qkv, z)[p]``: interleave ``[q, k, v, z]`` per K head (the inverse
        of convert_hf_to_gguf's Qwen3-Next ``_split_qkvz``)."""
        dk, vg = self.d_k, self.r * self.d_v  # per K head: dk rows of q and of k, r * dv rows of v and of z
        q0, k0, v0, z0 = 0, self.qk, 2 * self.qk, 2 * self.qk + self.v
        rows = []
        for h in range(self.n_k):
            rows += [np.arange(q0 + h * dk, q0 + (h + 1) * dk), np.arange(k0 + h * dk, k0 + (h + 1) * dk),
                     np.arange(v0 + h * vg, v0 + (h + 1) * vg), np.arange(z0 + h * vg, z0 + (h + 1) * vg)]
        return np.concatenate(rows)


def _gdn_modules(i: int, parts: dict[str, tuple[np.ndarray, np.ndarray]], canon: str, dims: GDNDims | None):
    """HF modules for one layer's GDN input/output LoRAs. ``parts`` maps the GGUF tensor kind to ``(A, scale * B)``."""
    out = {}
    if "ssm_out" in parts:
        a, b = parts.pop("ssm_out")
        if canon in QWEN35_GDN and dims is not None and dims.r > 1:
            a = a[:, dims.untile_v(dims.d_v)]  # out_proj reads V heads: GGUF permuted its columns
        out["linear_attn.out_proj"] = (a, b)
    if not any(k in parts for k in GDN_IN):
        return out
    if dims is None:
        raise ValueError(f"layer {i}: base GGUF has no ssm.* head metadata; cannot map the GDN projection to HF")

    if canon in QWEN35_GDN:
        if "ssm_in" in parts:
            raise ValueError(f"layer {i}: ssm_in in a {canon} base; expected attn_qkv(+attn_gate) or attn_qkv_gate")
        if "attn_qkv_gate" in parts:
            a, b = parts.pop("attn_qkv_gate")
            n_qkv = 2 * dims.qk + dims.v
            if b.shape[0] != n_qkv + dims.v:
                raise ValueError(f"layer {i}: attn_qkv_gate has {b.shape[0]} rows, expected {n_qkv + dims.v}")
            parts["attn_qkv"], parts["attn_gate"] = (a, b[:n_qkv]), (a, b[n_qkv:])
        if "attn_qkv" in parts:
            a, b = parts.pop("attn_qkv")
            if dims.r > 1:
                b = np.concatenate([b[: 2 * dims.qk], b[2 * dims.qk:][dims.untile_v(dims.d_v)]])
            out["linear_attn.in_proj_qkv"] = (a, b)
        if "attn_gate" in parts:
            a, b = parts.pop("attn_gate")
            if dims.r > 1:
                b = b[dims.untile_v(dims.d_v)]
            out["linear_attn.in_proj_z"] = (a, b)
        return out

    # Qwen3-Next: one interleaved in_proj_qkvz
    n_rows = 2 * dims.qk + 2 * dims.v
    if "ssm_in" in parts:
        a, b = parts.pop("ssm_in")  # legacy GGUFs keep HF's interleaved layout
    elif "attn_qkv_gate" in parts:
        a, b = parts.pop("attn_qkv_gate")
        b = b[dims.qkvz_rows()]
    else:
        missing = {"attn_qkv", "attn_gate"} - set(parts)
        if missing:
            raise ValueError(f"layer {i}: in_proj_qkvz needs LoRAs on both attn_qkv and attn_gate; missing {missing}")
        (a1, b1), (a2, b2) = parts.pop("attn_qkv"), parts.pop("attn_gate")
        a = np.concatenate([a1, a2])
        b = np.zeros((b1.shape[0] + b2.shape[0], a.shape[0]), dtype=np.float32)
        b[: b1.shape[0], : a1.shape[0]], b[b1.shape[0]:, a1.shape[0]:] = b1, b2
        b = b[dims.qkvz_rows()]
    if b.shape[0] != n_rows:
        raise ValueError(f"layer {i}: in_proj_qkvz LoRA has {b.shape[0]} rows, expected {n_rows}")
    out["linear_attn.in_proj_qkvz"] = (a, b)
    return out


def peft_modules(sd: dict[str, torch.Tensor], arch: str, alpha: float, shapes: dict[str, list[int]],
                 dims: GDNDims | None) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """``{(layer, hf_module): (A, scale * B)}`` for every dense Ruskin LoRA target, in HF layout."""
    canon = ARCH_ALIASES.get(arch, arch)
    by_layer: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for name, a, b, _ in adapter_tensors(sd, arch=arch, base_shapes=shapes):
        _, i, kind, _ = name.split(".")
        by_layer.setdefault(int(i), {})[kind] = (a, b * (alpha / a.shape[0]))

    out: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for i, parts in sorted(by_layer.items()):
        for kind in [k for k in parts if k in PLAIN]:
            if kind.startswith("ple_") and canon != "qwen4exp":
                raise ValueError(f"layer {i}: {kind} LoRA in a {canon} base")
            out[(i, PLAIN[kind])] = parts.pop(kind)
        for mod, ab in _gdn_modules(i, parts, canon, dims).items():
            out[(i, mod)] = ab
        if parts:
            raise ValueError(f"layer {i}: no HF module for GGUF tensors {sorted(parts)}")
    return out


def export_peft_lora(
    run_dir: str | Path,
    gguf_path: str | Path = "",
    out_dir: str | Path = "",
    *,
    from_ckpt: bool = False,
    base_model_id: str = "",
    hf_prefix: str = "",
    skip_experts: bool = False,
    dtype: str = "f32",
) -> Path:
    """Write ``adapter_config.json`` + ``adapter_model.safetensors`` to ``out_dir`` (default ``<run>/peft``)."""
    if dtype not in PEFT_DTYPES:
        raise ValueError(f"dtype must be one of {PEFT_DTYPES}, got {dtype!r}")
    run = Path(run_dir).expanduser()
    args_path = run / "args.json"
    if not args_path.exists():
        raise FileNotFoundError(f"Not a valid Ruskin run directory (missing args.json): {run}")
    args = json.loads(args_path.read_text())
    alpha = float(args["alpha"])
    base_spec = str(gguf_path or args.get("model") or args.get("gguf") or "")
    if not base_spec:
        raise ValueError(f"Base model path not found in {args_path}; pass --model")
    base_path = Path(resolve_model_path(base_spec)).expanduser()

    sd = load_adapter_weights(run, from_ckpt=from_ckpt)
    expert_keys = [k for k in sd if ".expert_lora." in k]
    if expert_keys:
        if not skip_experts:
            raise ValueError(
                "this adapter has routed-expert LoRA (--expert-lora-k), which PEFT export does not support yet; "
                "pass --skip-experts to export only the dense targets (the result is then a different adapter: "
                "the expert deltas are dropped), or use the GGUF export")
        sd = {k: v for k, v in sd.items() if k not in expert_keys}

    reader = GGUFReader(str(base_path))
    arch = bytes(reader.fields[Keys.General.ARCHITECTURE].parts[-1]).decode()
    canon = ARCH_ALIASES.get(arch, arch)
    if canon not in SUPPORTED:
        raise ValueError(f"PEFT export supports {', '.join(SUPPORTED)}; base architecture is {arch!r}")
    # every shard's tensor shapes: adapter_tensors picks the GDN layout (attn_qkv_gate vs ssm_in) from them
    m = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", base_path.name)
    readers = [reader]
    if m:
        for k in range(1, int(m[3]) + 1):
            p = base_path.with_name(f"{m[1]}-{k:05d}-of-{m[3]}.gguf")
            if p != base_path and p.exists():
                readers.append(GGUFReader(str(p)))
    shapes = {t.name: [int(x) for x in t.shape] for r in readers for t in r.tensors}

    mods = peft_modules(sd, arch, alpha, shapes, GDNDims.from_gguf(reader, arch))
    if not mods:
        raise ValueError(f"{run}: no LoRA targets to export")
    r_max = max(a.shape[0] for a, _ in mods.values())
    s_out = alpha / r_max  # the scale PEFT / vLLM apply: lora_alpha / r
    prefix = hf_prefix or DEFAULT_PREFIX[canon]

    tensors: dict[str, torch.Tensor] = {}
    torch_dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    for (i, mod), (a, sb) in sorted(mods.items()):
        r = a.shape[0]
        A = np.zeros((r_max, a.shape[1]), np.float32)
        B = np.zeros((sb.shape[0], r_max), np.float32)
        A[:r], B[:, :r] = a, sb / s_out
        key = f"base_model.model.{prefix}.{i}.{mod}"
        for suffix, t in ((".lora_A.weight", A), (".lora_B.weight", B)):
            _encode(key + suffix, t, "f16" if dtype == "f16" else "f32")  # NaN / F16-range refusal
            tensors[key + suffix] = torch.from_numpy(t).to(torch_dtype).contiguous()

    out = Path(out_dir) if out_dir else run / "peft"
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_id or None,
        "r": r_max,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "inference_mode": True,
        "target_modules": sorted({mod.rsplit(".", 1)[1] for _, mod in mods}),
        "modules_to_save": None,
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_safetensors(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    dropped = f", dropped {len(expert_keys)} routed-expert tensors" if expert_keys else ""
    print(f"exported {out}: {len(mods)} modules, arch={arch}, r={r_max}, alpha={alpha}, dtype={dtype}, "
          f"prefix={prefix}{dropped}")
    if not base_model_id:
        print("  note: base_model_name_or_path is unset; pass --base-model-id <hf repo> so PEFT/vLLM know the base")
    return out
