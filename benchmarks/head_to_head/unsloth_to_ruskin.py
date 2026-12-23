#!/usr/bin/env python3
"""Convert an Unsloth/PEFT Qwen4 adapter (trained with in_proj_z's lora_A tied to in_proj_qkv's) into a Ruskin
adapter state dict, so it can be (a) scored by Ruskin's own eval for a cross-engine check and (b) exported to GGUF
by the SAME exporter Ruskin's adapters go through (ruskin.export.export_gguf_lora), for the llama.cpp judge.

With the tie, the fused GDN projection is an exact rank-r LoRA: A shared, B = [B_qkv; B_z] in GGUF row order
(the value / z heads of the GGUF are tiled, see _tile). An untied adapter is refused rather than
approximated.

  python unsloth_to_ruskin.py --peft <snap_dir> --base-gguf <shard1> --template-run <ruskin run dir> --out <dir>
writes <dir>/adapter.safetensors + <dir>/args.json (copied from the template run, for export_gguf_lora).
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


# Mapping HF submodule suffix -> GGUF base tensor name (relative to blk.{i}.)
HF_TO_GGUF = {
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "ple.key_proj": "ple_key.weight",
    "ple.value_proj": "ple_value.weight",
}


def _tile(t: torch.Tensor, num_k_heads: int, head_dim: int, dim: int = 0) -> torch.Tensor:
    """Inverse of ruskinfer `_untile`: grouped (nk, r, dv) -> tiled (r, nk, dv)."""
    n = t.shape[dim]
    r = n // (num_k_heads * head_dim)
    idx = torch.arange(n).view(num_k_heads, r, head_dim).transpose(0, 1).reshape(n)
    return t.index_select(dim, idx)


def _extract_lora_pairs(sd: dict[str, torch.Tensor]) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    """Return {(layer_idx, suffix_path): (A, B)} from PEFT safetensors keys."""
    pairs_a, pairs_b = {}, {}
    pat = re.compile(r"(?:base_model\.model\.)?(?:model\.)?layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight$")
    for k, v in sd.items():
        m = pat.search(k)
        if not m:
            continue
        li, sub, ab = int(m.group(1)), m.group(2), m.group(3)
        if ab == "A":
            pairs_a[(li, sub)] = v.detach().float().cpu()
        else:
            pairs_b[(li, sub)] = v.detach().float().cpu()
    out = {}
    for key in sorted(pairs_a):
        if key in pairs_b:
            out[key] = (pairs_a[key], pairs_b[key])
    return out

GGUF_TO_RUSKIN = {
    "attn_qkv_gate": ("mixer", "qkvz"), "ssm_out": ("mixer", "out"),
    "attn_q": ("mixer", "q"), "attn_k": ("mixer", "k"), "attn_v": ("mixer", "v"), "attn_output": ("mixer", "o"),
    "ffn_gate_shexp": ("mlp", "sg"), "ffn_up_shexp": ("mlp", "su"), "ffn_down_shexp": ("mlp", "sd"),
    "ple_key": ("ple", "key_proj"), "ple_value": ("ple", "value_proj"),
}


RUSKIN_TO_HF = {}
for hf, g in HF_TO_GGUF.items():
    base = g.split(".")[0]
    if base in GGUF_TO_RUSKIN:
        RUSKIN_TO_HF[GGUF_TO_RUSKIN[base]] = hf


def _untile(t: torch.Tensor, nk: int, dv: int) -> torch.Tensor:
    n = t.shape[0]
    r = n // (nk * dv)
    idx = torch.arange(n).view(nk, r, dv).transpose(0, 1).reshape(n)  # _tile: out[j] = in[idx[j]]
    inv = torch.empty_like(idx)
    inv[idx] = torch.arange(n)
    return t.index_select(0, inv)


def ruskin_to_peft(sd: dict, nk: int, dv: int, v0: int, qkv_rows: int) -> dict[str, torch.Tensor]:
    """Ruskin adapter -> {'layers.{i}.<hf module>': (A, B)}."""
    out = {}
    for k in sd:
        if not k.endswith(".A"):
            continue
        _, li, grp, name, _ = k.split(".")
        A, B = sd[k].float(), sd[k[:-1] + "B"].float()
        if (grp, name) == ("mixer", "qkvz"):
            Bq, Bz = B[:qkv_rows], B[qkv_rows:]
            Bq = torch.cat([Bq[:v0], _untile(Bq[v0:], nk, dv)], 0)
            Bz = _untile(Bz, nk, dv)
            out[f"layers.{li}.linear_attn.in_proj_qkv"] = (A, Bq)
            out[f"layers.{li}.linear_attn.in_proj_z"] = (A, Bz)
        else:
            out[f"layers.{li}.{RUSKIN_TO_HF[(grp, name)]}"] = (A, B)
    return out


def peft_pairs(sd: dict) -> dict[str, tuple]:
    """PEFT safetensors -> {'layers.{i}.<hf module>': (A, B)}."""
    pairs: dict = {}
    for k, v in sd.items():
        i = k.find("layers.")
        if i < 0 or ".lora_" not in k:
            continue
        mod, ab = k[i:].split(".lora_")
        pairs.setdefault(mod, [None, None])["AB".index(ab[0])] = v.float()
    return {m: tuple(p) for m, p in pairs.items()}


def gdn_geometry(base_gguf: str):
    from ruskin.third_party.gguf import GGUFReader
    r = GGUFReader(base_gguf)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    f = lambda k: int(r.fields[f"{arch}.{k}"].parts[-1][0])  # noqa: E731
    nk, dk, nv, inner = f("ssm.group_count"), f("ssm.state_size"), f("ssm.time_step_rank"), f("ssm.inner_size")
    return nk, inner // nv, 2 * nk * dk


def convert(peft_dir: Path, base_gguf: str, tile: bool = True) -> dict[str, torch.Tensor]:
    sd = load_file(str(peft_dir / "adapter_model.safetensors"))
    pairs = _extract_lora_pairs(sd)
    nk, dv, v0 = gdn_geometry(base_gguf)
    out: dict[str, torch.Tensor] = {}
    gdn: dict[int, dict] = {}
    for (li, sub), (A, B) in pairs.items():
        if sub in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"):
            gdn.setdefault(li, {})[sub] = (A, B)
            continue
        if sub not in HF_TO_GGUF:
            raise SystemExit(f"unmapped PEFT module layers.{li}.{sub}")
        g = HF_TO_GGUF[sub].split(".")[0]
        grp, name = GGUF_TO_RUSKIN[g]
        out[f"layers.{li}.{grp}.{name}.A"] = A.contiguous()
        out[f"layers.{li}.{grp}.{name}.B"] = B.contiguous()
    for li, d in gdn.items():
        (Aq, Bq), (Az, Bz) = d["linear_attn.in_proj_qkv"], d["linear_attn.in_proj_z"]
        if not torch.equal(Aq, Az):
            raise SystemExit(f"layer {li}: in_proj_qkv / in_proj_z lora_A differ (adapter not trained with the tie)")
        if tile:
            Bq = torch.cat([Bq[:v0], _tile(Bq[v0:], nk, dv, dim=0)], dim=0)
            Bz = _tile(Bz, nk, dv, dim=0)
        out[f"layers.{li}.mixer.qkvz.A"] = Aq.contiguous()
        out[f"layers.{li}.mixer.qkvz.B"] = torch.cat([Bq, Bz], dim=0).contiguous()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft", required=True)
    ap.add_argument("--base-gguf", required=True)
    ap.add_argument("--template-run", required=True, help="a Ruskin run dir: its args.json + adapter key set are the template")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-tile", action="store_true")
    args = ap.parse_args()
    sd = convert(Path(args.peft), args.base_gguf, tile=not args.no_tile)
    tmpl = load_file(str(Path(args.template_run) / "adapter.safetensors"))
    missing, extra = set(tmpl) - set(sd), set(sd) - set(tmpl)
    if missing or extra:
        raise SystemExit(f"key mismatch vs Ruskin template: missing {sorted(missing)[:4]} extra {sorted(extra)[:4]}")
    for k, v in tmpl.items():
        if tuple(v.shape) != tuple(sd[k].shape):
            raise SystemExit(f"{k}: shape {tuple(sd[k].shape)} vs Ruskin {tuple(v.shape)}")
        sd[k] = sd[k].to(v.dtype)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "adapter.safetensors"))
    shutil.copy2(Path(args.template_run) / "args.json", out / "args.json")
    print(f"converted {len(sd)} tensors -> {out}")


if __name__ == "__main__":
    main()
