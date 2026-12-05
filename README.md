# ruskin

**Fast, low-VRAM LoRA fine-tuning of Mixture-of-Experts (MoE) models straight from GGUF — scaling seamlessly from an 8 GB laptop GPU to 24–80 GB workstations.**

`ruskin` fine-tunes quantized GGUF MoE checkpoints directly without converting to FP16/BF16 safetensors, without external inference-engine kernel wheels, and without hand-tuning offload flags. It inspects your GGUF and hardware (VRAM, system RAM, GPU architecture), automatically places experts across **GPU VRAM → pinned RAM → page cache → NVMe (`io_uring` `O_DIRECT`)**, and exports standard GGUF LoRA adapters ready for **`ruskin-infer`** and **`llama.cpp`**.

---

## Highlights

- **First-class daily drivers**:
  - **Qwen4-35B-A3B (`qwen4exp`)** — full 40-layer training (GatedDeltaNet, QSA sparse attention, 4-stream hyper-connections, n-gram PLE table, shared + routed MoE LoRA).
  - **Inkling 2 Mini (`inkling2_loop`)** — full 3-pass looped architecture training (block attention residuals, sliding + global attention with relative bias & sinks, SiTU softcap, NVFP4 / Q4_K_XL merged `ffn_gate_up_exps` + per-expert `.scale`).
- **Flagship extreme-scale support**:
  - **Qwen3.5-397B-A17B (`qwen35moe`)** — stream 138 GB of routed experts straight from NVMe on an **8 GB VRAM** laptop, plus Qwen3.5/3.6 (35B / 122B), Qwen3-Next (80B), and Qwen3-MoE (30B).
- **Zero-dependency standalone Triton dequantization**: Bit-exact (`max_abs_err == 0.0` vs `gguf.quants`) GPU dequantization for all 14 GGML quant formats (`Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `MXFP4`, `NVFP4`) — works on any PyTorch 2.5+ / Triton 3.0+ CUDA setup.
- **Hardware-aware auto-planner (`ruskin plan`)**: Automatically sizes GPU expert cache slots, picks the fastest safe memory tier, switches on row-scaled FP16-accumulate GEMMs on consumer GeForce GPUs (RTX 30/40/50) while keeping native BF16 on datacenter GPUs (A100/H100/B200), and tunes activation compression (`bf16` / `fp8` / `int4`).
- **Three quality/speed presets**:
  - `--preset exact` — mathematically lossless full-depth training.
  - `--preset fast` — full-depth near-lossless training (cuts PCIe/NVMe traffic 60–70% with `< +0.01` eval loss delta).
  - `--preset turbo` — prefix-cached upper-half suffix training for rapid multi-epoch iteration.

---

## Verified Performance (Single RTX 4060 Laptop — 8 GB VRAM, 32 GB RAM, 1.6 GB/s NVMe)

Even on one of the most constrained modern NVIDIA GPUs (8 GB VRAM, PCIe 4.0 x8), `ruskin` delivers practical SFT throughput:

| Model (GGUF) | Expert Tier | `exact` | `fast` (full-depth) | `turbo` (suffix) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 30 GiB incl. PLE) | RAM page cache + disk PLE | **450 tok/s** | **680–720 tok/s** | **1,770–2,118 tok/s** | 4.2–6.1 GiB |
| **Qwen3.5-397B-A17B** (`UD-IQ3_S`, 138 GB experts) | NVMe `io_uring` `O_DIRECT` | **156 tok/s** | **161–220 tok/s** | **256–339 tok/s** | 5.9–6.5 GiB |

*Desktop GPUs with 16–32+ GB VRAM and 64+ GB RAM run significantly faster because `ruskin` automatically upgrades to GPU-resident experts or pinned-RAM zero-copy streaming and RAM-resident Qwen4 PLE.*

### Hardware Scaling Matrix (Automatic)

| Hardware Class | Qwen4-35B (`UD-IQ4_XS`) | Inkling 2 Mini (`Q4_K_XL`) | Qwen3.5-397B (`UD-IQ3_S`) |
|---|---|---|---|
| **8 GB VRAM + 32 GB RAM** | Page-cache experts + disk PLE + `int4` acts | Page-cache experts + `int4`/`fp8` acts | NVMe `io_uring` `O_DIRECT` + `dense_offload` |
| **16 GB VRAM + 64 GB RAM** | Pinned-RAM experts + RAM-resident PLE | Pinned-RAM experts (zero-copy H2D) | NVMe + large GPU/host cache |
| **24–32 GB VRAM + 64+ GB RAM** | **100% GPU-resident experts** + RAM PLE | **100% GPU-resident experts** | NVMe / large pinned host pool |
| **80 GB H100/A100 + 256 GB RAM** | 100% GPU-resident, native BF16 | 100% GPU-resident, native BF16 | Pinned-RAM full 138 GB GGUF, native BF16 |

---

## Quickstart

### 1. Install

Requires **Linux**, **Python 3.11+**, **NVIDIA GPU (Ampere / Ada / Hopper / Blackwell, 8 GB+ VRAM)**, and `gcc` (for the tiny `io_uring` / `pread` C helpers compiled on first use into `~/.cache/ruskin`).

```bash
git clone https://github.com/williamkgmartin/ruskin.git
cd ruskin
uv venv && source .venv/bin/activate
uv pip install -e .
```

Optional extras:
```bash
uv pip install -e ".[datasets]"   # Hugging Face hf:<dataset> loader & Parquet support
uv pip install -e ".[wandb]"      # Weights & Biases logging
uv pip install -e ".[dev]"        # pytest test suite
```

### 2. Inspect your machine & model

```bash
# Measure your GPU's BF16 / FP16-acc TFLOPS and PCIe H2D bandwidth
ruskin bench

# See auto-tuned exact / fast / turbo training plans for any GGUF
ruskin plan /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

### 3. Prepare training data

`ruskin` accepts **JSONL**, **Parquet**, or **`hf:<dataset>`** and automatically normalizes standard formats:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
{"prompt": "...", "completion": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

The tokenizer and chat template are loaded directly from the GGUF header (no separate `tokenizer.json` required). Loss is masked to the final assistant turn only.

### 4. Fine-tune

```bash
# Qwen4-35B-A3B (full 40 layers, near-lossless fast preset)
ruskin train \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --data my_data.jsonl \
  --preset fast \
  --epochs 1 \
  --out runs/qwen4_sft

# Inkling 2 Mini (exact lossless preset + top-8 routed-expert LoRA)
ruskin train \
  --model /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --data my_data.jsonl \
  --preset exact \
  --expert-lora-k 8 \
  --out runs/inkling2_sft

# Qwen3.5-397B-A17B streaming from NVMe
ruskin train \
  --model /path/to/Qwen3.5-397B-A17B-UD-IQ3_S-00001-of-00004.gguf \
  --data my_data.jsonl \
  --preset fast \
  --steps 50 \
  --out runs/qwen397b_sft
```

> **Tip for tight-RAM laptops**: Wrapping long jobs with `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 ruskin train ...` guarantees any unexpected RAM spike stops the training job cleanly without touching your desktop session.

### 5. Export to GGUF LoRA & Serve

```bash
# Exports runs/qwen4_sft/adapter.gguf (shape-checked against the base GGUF)
ruskin export runs/qwen4_sft

# Compact sparse export when using --expert-lora-k
ruskin export runs/inkling2_sft --sparse-experts
```

Load the exported `adapter.gguf` directly in **`ruskin-infer`** (low-VRAM MoE serving with LoRA adapters for Qwen4-35B & Inkling 2 Mini) or **`llama.cpp`** (`llama-server -m model.gguf --lora runs/qwen4_sft/adapter.gguf`).

---

## CLI Reference

| Command | Purpose |
|---|---|
| `ruskin bench` | Measure GPU VRAM, system RAM, PCIe H2D GB/s, and BF16 vs FP16-acc TFLOPS |
| `ruskin plan <model.gguf>` | Inspect GGUF footprint and display auto-tuned `exact` / `fast` / `turbo` plans (`--json` supported) |
| `ruskin train --model ... --data ... --out ...` | Run LoRA fine-tuning (all auto-planned settings can be explicitly overridden) |
| `ruskin export <run_dir>` | Convert `lora.pt` (or `--ckpt`) to a verified GGUF LoRA adapter (`--sparse-experts` optional) |

Common `ruskin train` overrides:
- `--preset {exact,fast,turbo}` — quality/speed trade-off (default `exact`)
- `--rank 16 --alpha 32 --lr 2e-4` — LoRA rank, alpha, peak cosine LR
- `--expert-lora-k 8` — also adapt the top-`K` most-routed experts per layer (`--expert-lora-select {top,esft-token,esft-gate,uniform,random}`)
- `--max-vram-gb` / `--max-ram-gb` — cap memory budgets for the auto-planner
- `--ckpt-every 25 --resume` — full optimizer/RNG checkpointing & graceful `SIGINT`/`SIGTERM` stop (or `touch runs/.../STOP`)
- `--wandb-project <name>` — optional Weights & Biases telemetry

---

## Documentation

- [Architecture & Kernels](docs/ARCHITECTURE.md) — layer-major execution, standalone Triton GGML dequantizers, 3-tier streaming (`io_uring` / `pread` `O_DIRECT`), activation quantization, and Inkling 2 looped backprop.
- [Supported Models & Recipes](docs/MODELS.md) — details for Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.5-397B-A17B, and Qwen3.5/3.6/3-Next/3-MoE.

## Testing

```bash
pytest -q                                  # Runs all standalone kernel, planner, runtime, and Inkling 2 tests
RUSKIN_QWEN4_GGUF=/path/to/qwen4.gguf pytest # Also runs real Qwen4-35B parity & 40-layer KLD checks
```

## License

MIT — see [LICENSE](LICENSE).
