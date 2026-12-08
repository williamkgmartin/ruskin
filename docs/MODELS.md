# Supported Models & Recipes

`ruskin` auto-detects the model architecture from GGUF metadata (`general.architecture`). Below are the supported architectures, adapted LoRA modules, and recommended training recipes.

---

## 1. Qwen4-35B-A3B (`qwen4exp`) — Daily Driver

- **Recommended GGUF**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 2 shards: 20.5 GB trunk + 11.5 GB `IQ4_NL` PLE table).
- **Architecture**: 40 layers (30 GatedDeltaNet linear layers with `sigmoid` output gate + 10 QSA sparse full-attention layers), 4-stream gated hyper-connections (`stream_dim=8192`), layer-1 n-gram PLE table (16 hash heads), 256 routed experts top-8 + shared expert.
- **LoRA targets**:
  - Linear layers: `attn_qkv_gate`, `ssm_out`
  - Full-attention layers: `attn_q`, `attn_k`, `attn_v`, `attn_output`
  - PLE layer: `ple_key`, `ple_value`
  - MoE: `ffn_{gate,up,down}_shexp` + optional top-`K` routed experts (`ffn_{gate,up,down}_exps`)
- **PLE placement**: On 32 GB RAM laptops, `ruskin` serves the 11.5 GB PLE shard via a bounded 192 MB direct-mapped cache + `os.pread` (`POSIX_FADV_RANDOM`) so it never evicts expert weights from page cache. On 53–64+ GB RAM machines (such as Colab L4), the planner automatically switches `PLETable` to `ram_resident=True` under `fast`.
- **Recommended command**:
  ```bash
  # Full 40 layers, near-lossless (~680–720 tok/s on 8 GB RTX 4060 Laptop; 704–916 tok/s on 22 GB Colab L4, or 1,676–1,747 tok/s turbo)
  ruskin train --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --data train.jsonl --preset fast --out runs/qwen4
  ruskin export runs/qwen4
  ```

---

## 2. Inkling 2 Mini (`inkling2_loop`) — Daily Driver

- **Recommended GGUF**: `Inkling-2-Mini-UD-Q4_K_XL.gguf` (or NVFP4 / Q3_K_XL requants; ~17.6 GB single shard).
- **Architecture**: 24 physical layers executed as 40 logical accesses (10-layer body looped 3× with per-pass `MessageGate` cross-pass residual injection), block attention residuals (`block_size=6`), alternating sliding-window and global GQA with relative positional bias + per-head sinks, causal short convolutions, 128 routed experts top-8 (`ffn_gate_up_exps` merged + `ffn_down_exps`, sigmoid+bias routing, SiTU softcapped SwiGLU, per-expert FP32 `.scale`), and final logit softcapping.
- **LoRA targets**:
  - Attention: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_rel`, `attn_gate`
  - Routed MoE (`--expert-lora-k K`): merged `ffn_gate_up_exps` + `ffn_down_exps`
- **Notes**: Prefix caching (`--prefix-cache-layer`) is intentionally disabled for looped models since shared physical weights span passes 1–3; `--preset fast` accelerates training via `bwd_topk_mass=48`, `fwd_topm=80`, and `train_topk=6`. Verified at **192 tok/s** (`exact`) and **253 tok/s** (`fast`) on 22 GiB Colab L4 (`UD-Q4_K_XL`, using `--reserve-gb 4.5` / `6.0`).
- **Recommended command**:
  ```bash
  ruskin train --model Inkling-2-Mini-UD-Q4_K_XL.gguf --data train.jsonl --preset exact --expert-lora-k 8 --out runs/inkling2
  ruskin export runs/inkling2 --sparse-experts
  ```

---

## 3. Qwen3.5-397B-A17B (`qwen35moe`) — Extreme-Scale Flagship

- **Recommended GGUF**: `unsloth/Qwen3.5-397B-A17B-GGUF` (`UD-IQ3_S`, 4 shards, ~146 GB total / 138 GB experts).
- **Architecture**: 60 layers (45 GatedDeltaNet + 15 full attention), `hidden=4096`, 512 routed experts top-10 + shared expert.
- **Behavior**: On 32 GB RAM machines, `ruskin` automatically activates `HostTier` (`io_uring` `O_DIRECT`), `dense_offload=True`, `int4` host activations, and `16384`-token steps to amortize NVMe passes (**156 tok/s** exact, **161–220 tok/s** full-60L `fast`, **256–339 tok/s** `turbo` on a 1.6 GB/s laptop NVMe). On 22 GiB Colab L4 (`UD-IQ2_XXS`, 107 GiB, ~0.4 GB/s sustained GCP Persistent Disk), verified throughput is **40.8 tok/s** (`exact`), **76.7 tok/s** (`fast`), and **201 tok/s** (`turbo`). On 256 GB RAM workstations, it pins the full GGUF in RAM.
- **Recommended command**:
  ```bash
  ruskin train --model Qwen3.5-397B-A17B-UD-IQ3_S-00001-of-00004.gguf --data train.jsonl --preset fast --steps 30 --out runs/qwen397b
  ruskin export runs/qwen397b
  ```

---

## 4. Other Supported Architectures

| Architecture | Example Models | Notes |
|---|---|---|
| `qwen35moe` | Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B | Full GDN + full attention + shared/routed MoE support |
| `qwen3next` | Qwen3-Next-80B-A3B-Instruct | Full GDN + full attention + shared/routed MoE support |
| `qwen3moe` | Qwen3-30B-A3B | Pure attention + routed MoE support |
