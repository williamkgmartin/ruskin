"""Export a trained ruskin LoRA adapter (``lora.pt`` or ``ckpt.pt``) to llama.cpp / ruskin-infer GGUF LoRA format.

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
from gguf import GGUFReader, GGUFWriter, Keys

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
                base = "attn_qkv_gate" if (arch == "qwen4exp" and parts[3] == "qkvz") else MIXER[parts[3]]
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


def export_gguf_lora(
    run_dir: str | Path,
    gguf_path: str | Path = "",
    out_path: str | Path = "",
    *,
    from_ckpt: bool = False,
    sparse_experts: bool = False,
) -> Path:
    run = Path(run_dir).expanduser()
    args = json.loads((run / "args.json").read_text())
    base_path = Path(gguf_path or args.get("model") or args.get("gguf")).expanduser()
    if from_ckpt:
        ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
        sd = ck["lora"]
        del ck
    else:
        sd = torch.load(run / "lora.pt", map_location="cpu", weights_only=False)

    base = GGUFReader(str(base_path))
    arch = bytes(base.fields[Keys.General.ARCHITECTURE].parts[-1]).decode()
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", base_path.name)
    readers = [base] + (
        [GGUFReader(str(base_path.with_name(f"{m[1]}-{k:05d}-of-{m[2]}.gguf"))) for k in range(2, int(m[2]) + 1)]
        if m else []
    )
    shapes = {t.name: [int(x) for x in t.shape] for r in readers for t in r.tensors}

    used = None
    if (run / "expert_lora.json").exists():
        sel = json.loads((run / "expert_lora.json").read_text())["layers"]
        used = {int(l): sorted(v["experts"]) for l, v in sel.items()}
        used["n_experts"] = shapes["blk.0.ffn_gate_inp.weight"][1]
        used["n_used"] = int(base.fields[f"{arch}.expert_used_count"].parts[-1][0])

    out = Path(out_path) if out_path else (run / ("adapter_sparse.gguf" if sparse_experts else "adapter.gguf"))
    w = GGUFWriter(str(out), arch)
    w.add_string(Keys.General.TYPE, "adapter")
    w.add_string(Keys.Adapter.TYPE, "lora")
    w.add_float32(Keys.Adapter.LORA_ALPHA, float(args["alpha"]))

    n = 0
    for name, la, lb, emap in adapter_tensors(sd, used, sparse_experts, arch=arch, base_shapes=shapes):
        want = shapes.get(name)
        if want is None:
            raise ValueError(f"{name}: not in base GGUF {base_path}")
        if la.shape[-1] != want[0] or lb.shape[-2] != want[1] or la.shape[-2] != lb.shape[-1]:
            raise ValueError(f"{name}: base {want}, lora_a {la.shape}, lora_b {lb.shape}")
        w.add_tensor(name + ".lora_a", np.ascontiguousarray(la))
        w.add_tensor(name + ".lora_b", np.ascontiguousarray(lb))
        if emap is not None:
            w.add_tensor(name + ".lora_map", emap)
        n += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"exported {out}: {n} adapted tensors, arch={arch}, alpha={args['alpha']}, {out.stat().st_size / 1e6:.1f} MB")
    return out
