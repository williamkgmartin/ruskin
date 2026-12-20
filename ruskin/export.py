"""Export a trained ruskin LoRA adapter (``adapter.safetensors``, ``lora.pt``, or ``ckpt.pt``) to llama.cpp / ruskinfer GGUF LoRA format.

Supports all ruskin architectures:
- ``qwen4exp`` (GDN, QSA, PLE, shared MoE, routed experts)
- ``inkling2_loop`` (attn_q/k/v/output/rel/gate, merged ``ffn_gate_up_exps`` + ``ffn_down_exps`` routed experts)
- ``qwen35moe``, ``qwen3next``, ``qwen3moe``
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter, Keys

from gguf import GGMLQuantizationType

from .third_party.gguf import GGUFReader  # reads every ggml type the base may use (PyPI gguf lags: no Q2_0)
from .third_party.gguf.quants import quantize as _gguf_quantize
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

from .gguf_file import ARCH_ALIASES
from .hf_hub import resolve_model_path

MIXER = {
    "qkvz": "ssm_in",
    "qkv": "attn_qkv",
    "z": "attn_gate",
    "out": "ssm_out",
    "q": "attn_q",
    "k": "attn_k",
    "v": "attn_v",
    "o": "attn_output",
    "rel": "attn_rel",
    "gate": "attn_gate",
}
SHARED = {"sg": "ffn_gate_shexp", "su": "ffn_up_shexp", "sd": "ffn_down_shexp"}
PLE = {"key_proj": "ple_key", "value_proj": "ple_value"}

# ``.lora_map`` (sparse routed-expert LoRA) is a Ruskin extension, not part of llama.cpp's adapter format, so its
# version lives under our own namespace. Bump it on any change to the map's layout or meaning; readers refuse a
# version newer than they know. Files written before this key existed carry no key and are version 1.
LORA_MAP_VERSION_KEY = "ruskin.lora_map.version"
LORA_MAP_VERSION = 1

# On-disk dtype of exported ``lora_a`` / ``lora_b`` (``lora_map`` always stays F32: it holds exact integer slots).
EXPORT_DTYPES = ("f32", "f16", "bf16")
_F16_MAX = float(np.finfo(np.float16).max)


def adapter_tensors(sd: dict, layers_used: dict | None = None, sparse: bool = False, arch: str = "",
                    base_shapes: dict[str, list[int]] | None = None):
    """Yield ``(gguf_base_tensor_name, lora_a, lora_b, expert_map_or_None)`` as numpy arrays."""
    for key in sorted(sd):
        parts = key.split(".")
        if parts[0] != "layers" or parts[-1] != "A":
            continue
        i = int(parts[1])
        if len(parts) == 5 and (
            (parts[2] == "mixer" and parts[3] in MIXER)
            or (parts[2] == "mlp" and parts[3] in SHARED)
            or (parts[2] == "ple" and parts[3] in PLE)
        ):
            if parts[2] == "mixer":
                canon_arch = ARCH_ALIASES.get(arch, arch)
                base = MIXER[parts[3]]
                if parts[3] == "qkvz":
                    # ``qkvz`` wraps the fused GDN input projection the trainer loaded: ``attn_qkv_gate`` when the base
                    # has it, else ``ssm_in`` (GatedDeltaNet's order). Without shapes, keep the per-arch default.
                    if base_shapes is not None:
                        base = "attn_qkv_gate" if f"blk.{i}.attn_qkv_gate.weight" in base_shapes else "ssm_in"
                    elif canon_arch == "qwen4exp":
                        base = "attn_qkv_gate"
            elif parts[2] == "mlp":
                base = SHARED[parts[3]]
            else:
                base = PLE[parts[3]]
            a, b = sd[key], sd[key[:-1] + "B"]
            yield f"blk.{i}.{base}.weight", a.float().numpy(), b.float().numpy(), None

    for key in sorted(sd):
        if not key.endswith("expert_lora.A_gu"):
            continue
        pre = key[: -len("A_gu")]
        i = int(key.split(".")[1])
        experts = layers_used[i]
        A_gu, B_gu, A_d, B_d = (sd[pre + n].float() for n in ("A_gu", "B_gu", "A_d", "B_d"))
        n_exp = layers_used["n_experts"]
        r, H = A_gu.shape[1:]
        I = A_d.shape[2]

        emap = None
        n_used = layers_used.get("n_used", 1)
        if sparse:
            K = len(experts)
            emap = np.zeros((n_exp, 2), dtype=np.float32)
            emap[:, 0], emap[:, 1] = K, 1
            emap[experts, 0], emap[experts, 1] = np.arange(K), 0

        def scatter(t, shape):
            if sparse:
                return torch.cat([t, torch.zeros(n_used, *shape)]).numpy()
            full = torch.zeros(n_exp, *shape)
            full[experts] = t
            return full.numpy()

        merged_name = f"blk.{i}.ffn_gate_up_exps.weight"
        if base_shapes is not None and merged_name in base_shapes:
            yield merged_name, scatter(A_gu, (r, H)), scatter(B_gu, (2 * I, r)), emap
        else:
            a_gu = scatter(A_gu, (r, H))
            yield f"blk.{i}.ffn_gate_exps.weight", a_gu, scatter(B_gu[:, :I], (I, r)), emap
            yield f"blk.{i}.ffn_up_exps.weight", a_gu, scatter(B_gu[:, I:], (I, r)), emap
        yield f"blk.{i}.ffn_down_exps.weight", scatter(A_d, (r, I)), scatter(B_d, (H, r)), emap


def _encode(name: str, x: np.ndarray, dtype: str) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Convert one fp32 LoRA tensor to the export dtype, refusing values the dtype cannot hold."""
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: adapter holds NaN/Inf values; refusing to export a broken adapter")
    if dtype == "f32":
        return np.ascontiguousarray(x, dtype=np.float32), None
    if dtype == "f16":
        peak = float(np.abs(x).max(initial=0.0))
        if peak > _F16_MAX:
            raise ValueError(f"{name}: |value| {peak:.4g} exceeds the F16 range ({_F16_MAX:.0f}); export with --dtype bf16 or f32")
        return np.ascontiguousarray(x, dtype=np.float16), None
    if dtype == "bf16":
        return _gguf_quantize(np.ascontiguousarray(x, dtype=np.float32), GGMLQuantizationType.BF16), GGMLQuantizationType.BF16
    raise ValueError(f"dtype must be one of {EXPORT_DTYPES}, got {dtype!r}")


def save_adapter_weights(sd: dict[str, torch.Tensor], path: str | Path) -> Path:
    """Save LoRA state dict safely as ``adapter.safetensors`` (no pickle)."""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    save_safetensors({k: v.detach().contiguous().cpu() for k, v in sd.items()}, str(tmp))
    tmp.replace(p)
    return p


def load_adapter_weights(path_or_dir: str | Path, *, from_ckpt: bool = False) -> dict[str, torch.Tensor]:
    """Load LoRA weights safely from ``adapter.safetensors`` (preferred), ``lora.pt`` (weights_only=True), or ``ckpt.pt``."""
    p = Path(path_or_dir).expanduser()
    if p.is_dir():
        if from_ckpt:
            ck = torch.load(p / "ckpt.pt", map_location="cpu", weights_only=False)
            return ck["lora"]
        sf = p / "adapter.safetensors"
        if sf.exists():
            return load_safetensors(str(sf), device="cpu")
        pt = p / "lora.pt"
        if pt.exists():
            return torch.load(pt, map_location="cpu", weights_only=True)
        raise FileNotFoundError(f"No adapter.safetensors or lora.pt found in {p}")
    if p.suffix == ".safetensors":
        return load_safetensors(str(p), device="cpu")
    return torch.load(p, map_location="cpu", weights_only=True)


def export_gguf_lora(
    run_dir: str | Path,
    gguf_path: str | Path = "",
    out_path: str | Path = "",
    *,
    from_ckpt: bool = False,
    sparse_experts: bool = False,
    dtype: str = "f32",
) -> Path:
    if dtype not in EXPORT_DTYPES:
        raise ValueError(f"dtype must be one of {EXPORT_DTYPES}, got {dtype!r}")
    run = Path(run_dir).expanduser()
    if not run.exists():
        raise FileNotFoundError(f"Run directory not found: {run}")
    args_path = run / "args.json"
    if not args_path.exists():
        raise FileNotFoundError(f"Not a valid Ruskin run directory (missing args.json): {run}")
    args = json.loads(args_path.read_text())
    base_spec = str(gguf_path or args.get("model") or args.get("gguf") or "")
    if not base_spec:
        raise ValueError(f"Base model path not found in {args_path}; pass --model")
    base_path = Path(resolve_model_path(base_spec)).expanduser()
    sd = load_adapter_weights(run, from_ckpt=from_ckpt)

    base = GGUFReader(str(base_path))
    arch = bytes(base.fields[Keys.General.ARCHITECTURE].parts[-1]).decode()
    m = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", base_path.name)
    if m:
        shard_paths = [base_path.with_name(f"{m[1]}-{k:05d}-of-{m[3]}.gguf") for k in range(1, int(m[3]) + 1)]
        # shard 1 is ``base``: parse it once (its metadata holds the vocab, the bulk of a reader's memory)
        readers = [base if p == base_path else GGUFReader(str(p)) for p in shard_paths if p.exists()]
    else:
        readers = [base]
    shapes = {t.name: [int(x) for x in t.shape] for r in readers for t in r.tensors}

    used = None
    if (run / "expert_lora.json").exists():
        sel = json.loads((run / "expert_lora.json").read_text())["layers"]
        used = {int(l): sorted(v["experts"]) for l, v in sel.items()}
        exp_field = base.fields.get(f"{arch}.expert_count")
        used["n_experts"] = int(exp_field.parts[-1][0]) if exp_field is not None else shapes["blk.0.ffn_gate_inp.weight"][1]
        used["n_used"] = int(base.fields[f"{arch}.expert_used_count"].parts[-1][0])

    out = Path(out_path) if out_path else (run / ("adapter_sparse.gguf" if sparse_experts else "adapter.gguf"))
    w = GGUFWriter(str(out), arch)
    w.add_string(Keys.General.TYPE, "adapter")
    w.add_string(Keys.Adapter.TYPE, "lora")
    w.add_float32(Keys.Adapter.LORA_ALPHA, float(args["alpha"]))
    if sparse_experts:
        w.add_uint32(LORA_MAP_VERSION_KEY, LORA_MAP_VERSION)

    n = 0
    for name, la, lb, emap in adapter_tensors(sd, used, sparse_experts, arch=arch, base_shapes=shapes):
        want = shapes.get(name)
        if want is None:
            raise ValueError(f"{name}: not in base GGUF {base_path}")
        if la.shape[-1] != want[0] or lb.shape[-2] != want[1] or la.shape[-2] != lb.shape[-1]:
            raise ValueError(f"{name}: base {want}, lora_a {la.shape}, lora_b {lb.shape}")
        for suffix, t in ((".lora_a", la), (".lora_b", lb)):
            data, raw_dtype = _encode(name + suffix, t, dtype)
            w.add_tensor(name + suffix, data, raw_dtype=raw_dtype)
        if emap is not None:
            w.add_tensor(name + ".lora_map", emap)
        n += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    extra = " (sparse .lora_map — requires ruskinfer)" if sparse_experts else ""
    print(f"exported {out}: {n} adapted tensors, arch={arch}, alpha={args['alpha']}, dtype={dtype}, "
          f"{out.stat().st_size / (1 << 20):.1f} MiB{extra}")
    return out
