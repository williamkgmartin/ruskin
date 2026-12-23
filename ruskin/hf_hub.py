"""Hugging Face Hub integration for ``ruskin``: selective GGUF shard download & adapter publishing."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ._env import resolve_preset


def _strip_hf_prefix(spec: str) -> str:
    if spec.startswith("hf://"):
        return spec[5:]
    if spec.startswith("hf:"):
        return spec[3:]
    return spec


def _is_hf_model_spec(spec: str) -> bool:
    if not spec:
        return False
    p = Path(spec).expanduser()
    if p.exists():
        return False
    if spec.startswith("hf:"):
        return True
    # Match "owner/repo:quant" (at least one slash and a colon not part of a drive/path)
    return "/" in spec and ":" in spec and not spec.startswith(("/", ".", "~"))


def resolve_model_path(spec: str) -> str:
    """Resolve a local GGUF path or Hugging Face spec (``hf:<repo>:<quant>`` or ``<owner>/<repo>:<quant>``).

    When downloading from Hugging Face Hub, only the ``.gguf`` shard(s) matching ``<quant>`` are fetched.
    """
    if not _is_hf_model_spec(spec):
        return os.path.expanduser(spec)

    body = _strip_hf_prefix(spec)
    if ":" not in body:
        raise ValueError(
            f"Hugging Face model spec {spec!r} must include a quant selector, e.g. "
            "'unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS' or 'hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL'"
        )
    repo_id, quant = body.rsplit(":", 1)
    quant = quant.strip()
    if not repo_id or not quant:
        raise ValueError(f"Invalid Hugging Face model spec: {spec!r}")

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError("Downloading models from Hugging Face requires `huggingface-hub` (`pip install huggingface-hub`).") from exc

    api = HfApi()
    all_files = [f for f in api.list_repo_files(repo_id) if f.lower().endswith(".gguf")]
    if not all_files:
        raise FileNotFoundError(f"No .gguf files found in Hugging Face repo {repo_id!r}")

    q_low = quant.lower()
    # Prefer exact filename match, then exact quant-folder match, then token/substring match
    matches = [f for f in all_files if f.lower() == q_low or os.path.basename(f).lower() == q_low]
    if not matches:
        matches = [f for f in all_files if any(part.lower() == q_low for part in f.split("/")[:-1])]
    if not matches:
        # Match quant token bounded by separator or end-of-stem
        pat = re.compile(rf"(^|[-_/\.]){re.escape(q_low)}([-_/\.]|$|\d{{5}}-of-\d{{5}})", re.IGNORECASE)
        matches = [f for f in all_files if pat.search(f)]
    if not matches:
        matches = [f for f in all_files if q_low in f.lower()]

    if not matches:
        sample = ", ".join(sorted(all_files)[:12])
        raise FileNotFoundError(
            f"No GGUF matching quant {quant!r} in {repo_id!r}. Available files include: {sample}"
        )

    # If multiple distinct quant families matched (e.g. Q4_K matching Q4_K_M and Q4_K_XL), pick shortest stem group
    split_groups: dict[str, list[str]] = {}
    singles: list[str] = []
    for f in sorted(matches):
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", f)
        if m:
            split_groups.setdefault(m.group(1), []).append(f)
        else:
            singles.append(f)

    if len(singles) == 1 and not split_groups:
        chosen = singles
    elif len(split_groups) == 1 and not singles:
        chosen = sorted(next(iter(split_groups.values())))
    elif singles:
        chosen = [min(singles, key=len)]
    else:
        best_prefix = min(split_groups, key=len)
        chosen = sorted(split_groups[best_prefix])

    print(f"Downloading {len(chosen)} GGUF file(s) from {repo_id} ({quant})...", flush=True)
    local_paths = [hf_hub_download(repo_id=repo_id, filename=f) for f in chosen]
    # Ensure shard 1 is returned first
    local_paths.sort()
    return local_paths[0]


def push_adapter(
    run_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    sparse_experts: bool = False,
) -> str:
    """Upload a trained ruskin adapter (GGUF + safetensors + auto-generated model card) to Hugging Face Hub."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("Pushing adapters requires `huggingface-hub` (`pip install huggingface-hub`).") from exc

    run = Path(run_dir).expanduser()
    if not run.exists():
        raise FileNotFoundError(f"Run directory not found: {run}")
    if not (run / "args.json").exists():
        raise FileNotFoundError(f"Not a valid Ruskin run directory (missing args.json): {run}")
    clean_repo = _strip_hf_prefix(repo_id)

    gguf_name = "adapter_sparse.gguf" if sparse_experts else "adapter.gguf"
    gguf_file = run / gguf_name
    if not gguf_file.exists():
        from .export import export_gguf_lora
        gguf_file = export_gguf_lora(run, sparse_experts=sparse_experts)

    args = json.loads((run / "args.json").read_text()) if (run / "args.json").exists() else {}
    arch = args.get("resolved_arch", "")
    base_model = args.get("model", "")
    gpu_name = args.get("gpu_name", "NVIDIA GPU")
    elapsed_str = args.get("elapsed_str", "")
    preset = resolve_preset(args.get("preset", "standard"))
    rank = args.get("rank", 16)
    alpha = args.get("alpha", 32.0)

    tags = ["ruskin", "lora", "gguf", "moe"]
    if arch:
        tags.append(arch)
    tag_yaml = "\n".join(f"  - {t}" for t in tags)
    trained_line = f"Trained with **[Ruskin](https://github.com/williamkgmartin/ruskin)** on `{gpu_name}`"
    if elapsed_str:
        trained_line += f" in {elapsed_str}"
    trained_line += "."

    card = f"""---
tags:
{tag_yaml}
library_name: ruskin
---

# {clean_repo}

{trained_line}

## Adapter Details

- **Base model**: `{base_model}`
- **Preset**: `{preset}`
- **LoRA rank / alpha**: `r={rank}`, `alpha={alpha}`
- **Format**: GGUF LoRA (`{gguf_file.name}`)

## Usage

Serve directly with **RuskInfer** (`ruskinfer`):

```bash
ruskin serve --model /path/to/base.gguf --lora my-adapter={gguf_file.name}
```
"""
    card_path = run / "README.md"
    card_path.write_text(card, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=clean_repo, exist_ok=True, private=private)
    for fname in (gguf_file.name, "adapter.safetensors", "args.json", "expert_lora.json", "README.md"):
        fpath = run / fname
        if fpath.exists():
            api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=clean_repo)

    url = f"https://huggingface.co/{clean_repo}"
    print(f"Pushed adapter to {url}", flush=True)
    return url
