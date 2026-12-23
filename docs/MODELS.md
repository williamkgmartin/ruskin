# Supported Models & Recipes

**Ruskin** (`ruskin`) detects the model architecture automatically from GGUF metadata (`general.architecture`).

---

## 1. Qwen4-35B-A3B (`qwen4exp`)

- **Recommended GGUF**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 2 shards: 29.8 GiB total — 16.25 GiB experts + 10.73 GiB `IQ4_NL` per-layer embedding (PLE) table).
- **Architecture**: 40 layers (30 GatedDeltaNet (GDN) linear layers with `sigmoid` output gate + 10 Qwen Sparse Attention (QSA) full-attention layers), 4-stream gated hyper-connections (`stream_dim=8192`), layer-1 n-gram PLE table (16 hash heads), 256 routed experts top-8 + shared expert.
- **LoRA targets**:
  - Linear layers: `attn_qkv_gate`, `ssm_out`
  - Full-attention layers: `attn_q`, `attn_k`, `attn_v`, `attn_output`
  - PLE layer: `ple_key`, `ple_value`
  - MoE: `ffn_{gate,up,down}_shexp` + optional top-`K` routed experts (`ffn_{gate,up,down}_exps`)
- **PLE placement**: On 32 GB RAM laptops, Ruskin streams the 10.73 GiB PLE shard through a bounded 192 MiB direct-mapped cache + `os.pread` (`POSIX_FADV_RANDOM`) so expert weights remain in page cache. On 53–64+ GB RAM machines (such as Colab L4), the planner enables `ram_resident=True` automatically.
- **Recommended commands**:
  ```bash
  # Fast preset (auto-exports adapter.gguf on finish)
  ruskin train --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --data train.jsonl --preset fast --out runs/qwen4

  # Standard preset + top-8 routed experts (auto-exports compact adapter_sparse.gguf for RuskInfer)
  ruskin train --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --data train.jsonl --preset standard --expert-lora-k 8 --out runs/qwen4_exp
  ```

---

## 2. Inkling 2 Mini (`inkling2_loop`)

- **Recommended GGUF**: `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL` (or `UD-IQ4_XS` / NVFP4 requants; ~14.7–16.4 GiB single shard).
- **Architecture**: 24 physical layers executed as 48 logical passes (12-layer body looped 3× with per-pass `MessageGate` cross-pass residual injection), block attention residuals (`block_size=6`), alternating sliding-window and global GQA with relative positional bias and per-head sinks, causal short convolutions, 128 routed experts top-8 (`ffn_gate_up_exps` merged + `ffn_down_exps`, sigmoid+bias routing, SiTU softcapped SwiGLU, per-expert FP32 `.scale`), and final logit softcapping.
- **LoRA targets**:
  - Attention: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_rel`, `attn_gate`
  - Routed MoE (`--expert-lora-k K`): merged `ffn_gate_up_exps` + `ffn_down_exps`
- **Notes**: Prefix caching (`--prefix-cache-layer`) is disabled for looped models because shared physical weights span passes 1–3. `--preset fast` reduces per-step expert traffic by keeping the top-48 routing-mass experts in backward (`bwd_topk_mass=48`), restricting forward routing to the top-80 profiled experts (`fwd_topm=80`), and using 6 active experts during training (`train_topk=6`); evaluation always runs exact full routing. Adding `--expert-lora-k 8` adapts the top-8 routed experts per layer and lowers held-out eval loss (`0.825` vs. `0.854` on UltraChat).
- **Recommended command**:
  ```bash
  # Auto-exports compact adapter_sparse.gguf (with .lora_map for RuskInfer)
  ruskin train --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL --data train.jsonl --preset standard --expert-lora-k 8 --out runs/inkling2
  ```

---

## 3. Qwen3.5-397B-A17B (`qwen35moe`) & Qwen3.8-Flash-Next (`qwen4exp`)

- **Qwen3.5-397B-A17B**: `unsloth/Qwen3.5-397B-A17B-GGUF` (`UD-IQ3_S`, 4 shards, ~146 GiB total / 138 GiB experts). 60 layers (45 GatedDeltaNet + 15 full attention), `hidden=4096`, 512 routed experts top-10 + shared expert.
- **Qwen3.8-Flash-Next**: `unsloth/Qwen3.8-Flash-Next-GGUF` (`UD-IQ3_XXS`, 77.9 GiB incl. 26.8 GiB PLE, 48 layers, 512 experts).
- **Tier behavior**: On 32 GB RAM laptops, Ruskin automatically activates `HostTier` (`io_uring` `O_DIRECT`), dense-weight offloading (`dense_offload=True`), `int4` host activations, and `16384`-token steps to amortize NVMe streaming passes (see [README.md](../README.md#benchmarks) for measured throughput on 8 GB laptops, Colab L4, and Colab T4). On 256 GB RAM workstations, the planner pins the full GGUF in RAM.
- **Recommended command**:
  ```bash
  ruskin train --model unsloth/Qwen3.5-397B-A17B-GGUF:UD-IQ3_S --data train.jsonl --preset fast --steps 30 --out runs/qwen397b
  ```

---

## 4. Other Supported Architectures

| Architecture | Example Models | Notes |
|---|---|---|
| `qwen35moe` | Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B | Full GDN + full attention + shared/routed MoE support |
| `qwen3next` | Qwen3-Next-80B-A3B-Instruct | Full GDN + full attention + shared/routed MoE support |
| `qwen3moe` | Qwen3-30B-A3B | Pure attention + routed MoE support |
