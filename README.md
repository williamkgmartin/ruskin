# Ruskin

[![Open L4 in Colab](https://img.shields.io/badge/Colab-L4%20(22%20GB)-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_l4_benchmark.ipynb)
[![Open T4 in Colab](https://img.shields.io/badge/Colab-T4%20(Free%20Tier)-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_t4_benchmark.ipynb)

**Fine-tune a 397B parameter MoE model on your laptop, fast.**

**Ruskin** (`ruskin`) is a QLoRA fine-tuning engine that trains Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8-Flash-Next, and **Qwen3.5-397B-A17B** on a **6–8 GB VRAM laptop GPU** or **free-tier Colab T4**, direct from GGUF and fast enough for practical use. The base weights stay frozen in their GGUF quantization (e.g. 3–4-bit `IQ3_XXS` / `IQ4_XS`) and are dequantized on the GPU only for the matmul; the computation runs in BF16 (or FP16 where it measurably pays off), and only the LoRA adapters are trained, so every run is QLoRA-style training on quantized weights, not BF16 full-precision training. Ruskin inspects your GGUF and hardware (VRAM, system/cgroup RAM, GPU architecture, cached disk/PCIe benchmarks), automatically places experts across **GPU VRAM → pinned RAM → page cache → NVMe (`io_uring` `O_DIRECT`)**, saves safe `adapter.safetensors` weights, and auto-exports GGUF LoRA adapters (`adapter.gguf`) ready to serve immediately in **RuskInfer** (`ruskinfer`) (and `llama.cpp` / Ollama for supported architectures).

---

## Quickstart

Requires **Linux** (or **WSL2**), **Python 3.11+**, **NVIDIA GPU (Turing / Ampere / Ada / Hopper / Blackwell, compute capability ≥ 7.5, 8 GB+ VRAM)**, PyTorch 2.14+, Triton 3.8+, Transformers 5.18+. (`gcc` + Linux kernel headers are recommended for native `io_uring` / `pread` helpers, with automatic Python fallbacks if absent.)

### 1. Install

```bash
pip install ruskin
# or from source:
git clone https://github.com/williamkgmartin/ruskin.git
cd ruskin
uv venv && source .venv/bin/activate
uv pip install -e .
```

<details>
<summary>Platform-specific installs: CUDA 12.x, WSL2, Google Colab, Docker, and optional extras</summary>

**CUDA 12.x drivers (`r550–r575`, common on Windows/WSL2 and older Linux hosts)**: PyPI's default PyTorch wheel targets CUDA 13 (`r580+`). If `nvidia-smi` reports CUDA `< 13.0`, install PyTorch's `cu126` wheel first:
```bash
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126"
uv pip install -e .
```

**WSL2 tips**:
- Raise WSL2's default 50% host RAM cap in `%USERPROFILE%\.wslconfig` on Windows (e.g., `[wsl2]` → `memory=24GB`, `swap=16GB`), then run `wsl --shutdown`.
- Keep GGUF files on WSL's Linux filesystem (`~/models`) rather than `/mnt/c` or `/mnt/d` for full NVMe speed.

**Google Colab (L4 or Free-Tier T4 — CUDA 13.0 + `torch 2.14.1+cu130` + `uv` preinstalled)**:
```bash
# Colab already ships Driver 580+ / nvcc 13.0 / torch 2.14.1+cu130 / uv + io_uring & O_DIRECT
# (Note: /content bursts ~3.6 GB/s from GCP hypervisor cache, ~0.4 GB/s on sustained cold reads)
uv pip install --system -q "git+https://github.com/williamkgmartin/ruskin.git"
ruskin doctor
ruskin bench --disk-mb 512
```
See [`notebooks/colab_l4_benchmark.ipynb`](notebooks/colab_l4_benchmark.ipynb) (L4) and [`notebooks/colab_t4_benchmark.ipynb`](notebooks/colab_t4_benchmark.ipynb) (T4) for end-to-end Colab benchmark notebooks.

**Docker / Cloud GPU (Linux + NVIDIA Container Toolkit)**:
```bash
# Build (defaults to cu126 for r550+ drivers; set CUDA_WHEEL=cu130 for r580+ / Blackwell)
docker compose build

# Verify GPU, cgroup RAM, gcc, io_uring, and O_DIRECT
RUSKIN_RAM=24g docker compose run --rm ruskin doctor

# Fine-tune (set RUSKIN_RAM to host RAM minus 6-8 GiB on desktops; planner reads cgroup RAM automatically)
RUSKIN_RAM=24g RUSKIN_MODELS_DIR=/path/to/models RUSKIN_DATA_DIR=/path/to/data \
  docker compose run --rm ruskin train \
    --model /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --data /data/my_data.jsonl --preset fast --out /runs/qwen4_sft
```
See [`Dockerfile`](Dockerfile) and [`compose.yaml`](compose.yaml) for raw `docker run` flags (`--gpus all --ipc=host --ulimit memlock=-1`), optional `RUSKIN_EXTRAS="[datasets,wandb]"`, and `--security-opt seccomp=unconfined` for `io_uring` on ext4/xfs/btrfs NVMe hosts.

**Optional extras**:
```bash
pip install "ruskin[datasets]"   # Hugging Face hf:<dataset> loader
pip install "ruskin[wandb]"      # Weights & Biases logging
pip install "ruskin[dev]"        # pytest test suite
```

</details>

### 2. Check & benchmark your machine

```bash
# Verify GPU, driver, gcc, io_uring, O_DIRECT, cgroup RAM, and disk space
ruskin doctor

# Measure BF16 vs FP16-acc TFLOPS, PCIe H2D, and disk read speed (cached for auto-planner)
ruskin bench

# Inspect auto-tuned exact / fast / turbo plans (supports local path or hf:<repo>:<quant>)
ruskin plan unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

### 3. Prepare training data

Ruskin accepts **JSONL**, **Parquet**, or **`hf:<dataset>`** and automatically normalizes standard formats:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
{"prompt": "...", "completion": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

The tokenizer and chat template are loaded directly from the GGUF header. By default, loss is computed over **all assistant turns** (`--loss-on all_assistant`; pass `--loss-on last_assistant` for final-turn-only masking).

### 4. Fine-tune

```bash
# Qwen4-35B-A3B (downloads only UD-IQ4_XS shards, auto-exports adapter.gguf on finish)
ruskin train \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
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
```

### 5. Sanity-check, Export & Serve

`ruskin train` automatically saves `adapter.safetensors` and exports `adapter.gguf` when training completes.

```bash
# Instant before/after sanity check (works on every architecture with zero extra installs)
ruskin sample runs/qwen4_sft "Explain Mixture-of-Experts routing in two sentences." --compare

# Serve immediately with RuskInfer (OpenAI-compatible API, routes by model name)
ruskin serve --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --lora qwen4-sft=runs/qwen4_sft/adapter.gguf

# Optional: re-export compact sparse expert LoRA (for --expert-lora-k with RuskInfer)
ruskin export runs/inkling2_sft --sparse-experts

# Optional: publish adapter + auto-generated model card to Hugging Face Hub
ruskin push runs/qwen4_sft hf://your-user/qwen4-my-adapter
```

For mainline architectures (`qwen35moe`, `qwen3moe`, `qwen3next`), `adapter.gguf` also loads directly in `llama-server -m model.gguf --lora runs/.../adapter.gguf` or Ollama (`ADAPTER ./adapter.gguf`).

---

## Highlights

- **First-class daily drivers**:
  - **Qwen4-35B-A3B (`qwen4exp`)** — full 40-layer training (GatedDeltaNet, QSA sparse attention, 4-stream hyper-connections, n-gram PLE table, shared + routed MoE LoRA).
  - **Inkling 2 Mini (`inkling2_loop`)** — full 3-pass looped architecture training (block attention residuals, sliding + global attention with relative bias & sinks, SiTU softcap, NVFP4 / Q4_K_XL merged `ffn_gate_up_exps` + per-expert `.scale`).
- **Flagship extreme-scale support**:
  - **Qwen3.5-397B-A17B (`qwen35moe`)** — stream 138 GB of routed experts from NVMe on an **8 GB VRAM** laptop, plus Qwen3.5/3.6 (35B / 122B), Qwen3-Next (80B), and Qwen3-MoE (30B).
- **Zero-dependency standalone Triton dequantization**: Bit-exact (`max_abs_err == 0.0` vs `gguf.quants`) GPU dequantization for all 19 GGML quant formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `MXFP4`, `NVFP4`).
- **Hardware-aware auto-planner (`ruskin plan` + `ruskin bench`)**: Measures your actual GPU TFLOPS (BF16 vs FP16-acc), PCIe H2D bandwidth, and disk read speed, respects Linux cgroup container memory limits, and picks safe, high-throughput tiers automatically.
- **Three quality/speed presets**:
  - `--preset exact` — full-depth training with no approximations beyond the quantized base itself (every routed expert, every layer, full backprop).
  - `--preset fast` — full-depth near-lossless training (cuts PCIe/NVMe traffic 60–70% with `< +0.01` eval loss delta).
  - `--preset turbo` — prefix-cached upper-half suffix training: the highest tok/s, but only the upper half of the layers learns (see the fixed-time comparison below).

---

## Serving Compatibility Matrix

| Architecture | Models | **RuskInfer** (`ruskin serve`) | Mainline `llama.cpp` / Ollama | `ruskin sample --compare` |
|---|---|---|---|---|
| `qwen4exp` (`qwen4`) | Qwen4-35B-A3B, Qwen3.8-Flash-Next | **Yes** (dense + `--sparse-experts`) | Fork only (`llama.cpp` PR #33626) | **Yes** |
| `inkling2_loop` | Inkling 2 Mini | **Yes** (dense + `--sparse-experts`) | No | **Yes** |
| `qwen35moe` | Qwen3.5 / 3.6 (35B, 122B, 397B) | **Yes** | **Yes** (dense `adapter.gguf`) | **Yes** |
| `qwen3next` / `qwen3moe` | Qwen3-Next-80B, Qwen3-30B-A3B | **Yes** | **Yes** (dense `adapter.gguf`) | **Yes** |

> **Routed-expert LoRA trade-off (`--expert-lora-k`)**: Adapting routed experts gives extra task capacity, and `--sparse-experts` keeps the exported adapter tiny (using `.lora_map`, supported by RuskInfer). Note that in RuskInfer, routed-expert LoRA forces the offload serving path rather than hybrid GPU/CPU serving, which reduces serving throughput compared to attention/shared-only LoRA.

---

## Verified Performance

### Single RTX 4060 Laptop — 8 GB VRAM, 32 GB RAM, 1.6 GB/s NVMe

| Model (GGUF) | Expert Tier | `exact` | `fast` (full-depth) | `turbo` (suffix) | Peak VRAM | Status |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 30 GiB incl. PLE) | RAM page cache + disk PLE | **450 tok/s** | **680–720 tok/s** | **1,770–2,118 tok/s** | 4.2–6.1 GiB | **Measured** |
| **Qwen3.5-397B-A17B** (`UD-IQ3_S`, 138 GB experts) | NVMe `io_uring` `O_DIRECT` | **156 tok/s** | **161–220 tok/s** | **256–339 tok/s** | 5.9–6.5 GiB | **Measured** |
| **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 77.9 GiB incl. 26.8 GiB PLE) | NVMe `io_uring` `O_DIRECT` + 4.5–7.9 GiB HostTier | **197 tok/s** | **468 tok/s** | **923 tok/s**² | 5.2–6.7 GiB | **Measured** |

² *Qwen3.8-Flash-Next: gsm8k, ~16.3k tokens/step, `--max-len 512`, BF16 compute, mean of steps 5–12. Read these numbers with three caveats:*
- *The frozen weights are the 3-bit `IQ3_XXS` GGUF, dequantized on the fly; only the computation is BF16. This is QLoRA-style training on quantized weights, not BF16 training. Of the 77.9 GiB, 26.8 GiB is the per-layer-embedding table, which is looked up per token, not streamed.*
- *`exact` reads ~92 GB per step from NVMe (drive-bound at ~1.4 GB/s); `fast` reads 17.5 GB; `turbo` reads none after step 2 once its working set is in the host cache.*
- *`turbo`'s tok/s excludes the one-time prefix-cache pass over layers 0–23 (113 s for 359 examples; it scales with the dataset). Each turbo step also backpropagates through only about half the tokens (`sel_bp=0.5`), 6 of the 10 routed experts per token (`train_topk=6`), and the upper 24 of 48 layers. The prefix cache is tied to the dataset: training on a different dataset rebuilds it.*

Reproducing the **Qwen3.5-397B-A17B (156 tok/s on 8 GB VRAM)** run:
```bash
ruskin train \
  --model unsloth/Qwen3.5-397B-A17B-GGUF:UD-IQ3_S \
  --data my_sft_data.jsonl \
  --preset exact \
  --max-len 1024 \
  --steps 50 \
  --out runs/qwen397b_exact
```
*(NVMe streaming reads ~130–200 GB per step; note that SSD **reads** do not consume flash write endurance / TBW, though sustained reads will warm the drive — `ruskin` prints live NVMe temperature and read GB per step.)*

### Preset quality at fixed wall time (Qwen4-35B-A3B, RTX 4060 Laptop)

20 minutes per preset on gsm8k (7,473 examples), BF16 compute, eval loss on 128 held-out test problems with full routing; the 20 minutes include model load and turbo's prefix-cache build. Each adapter was then served on the full model by RuskInfer and scored on 300 other held-out problems.

| Preset | tok/s | Tokens in 20 min | Final eval loss | gsm8k accuracy | `#### N` answer format |
|---|---:|---:|---:|---:|---:|
| *(base model)* | | | 0.747 | 91.7% | 0% |
| `exact` | 473 | 574k | 0.337 | 92.3% | 99.7% |
| `fast` | 766 | 905k | **0.335** | 90.3% | 99.7% |
| `turbo` (first run: 11 min prefix build) | 1,671 | 872k | 0.379 | 90.3% | 99.0% |
| `turbo` (prefix cache reused) | 1,663 | 1.97M | 0.357 | 93.3% | 100% |

- `fast` reaches the lowest loss and leads at every point in time. `turbo` sees 2.2× more tokens with a reused cache and still trails: training only the upper layers flattens its curve near 0.36.
- All adapters, turbo's included, work on the full model in inference: they learn the answer format, and their accuracy differences are not significant (paired McNemar, every p > 0.06). The base model already solves ~92% of gsm8k, so this task measures format learning more than reasoning gains.
- With the GPU's BF16 rate at half its FP16-acc rate (RTX 40 GeForce), FP16-acc compute ran 6% faster than BF16 on `fast` and reached a similar final loss (0.332 vs 0.335). FP16 storage with FP32 accumulation ran 7% slower than BF16 at the same loss, so it is not offered as a setting.

### Google Colab L4 — 22.0 GiB VRAM, 53.0 GiB RAM, 12 vCPUs, Ada `sm_89` 72W

[![Open L4 Benchmark in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_l4_benchmark.ipynb)

| Model (GGUF) | Expert Tier | `exact` | `fast` (full-depth) | `turbo` (suffix) | Peak VRAM / RAM | Status |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.8 GiB incl. PLE) | 100% GPU (`exact`/`turbo`) · Pinned RAM + RAM PLE (`fast`) | **680 tok/s** (**`705`** peak) | **704 tok/s** (**`916`** peak) | **1,676 tok/s** (**`1,747`** peak) | 15.5–19.9 GiB / 3.1–18.4 GB | **Measured** |
| **Inkling 2 Mini** (`UD-Q4_K_XL`, 16.4 GiB, 48 looped passes)¹ | Pinned RAM (`1843–2033/3072` GPU slots) | **192 tok/s** | **253 tok/s** | *(disabled for looped arch)* | 20.1 GiB / 2.6–5.7 GB | **Measured** |
| **Qwen3.5-397B-A17B** (`UD-IQ2_XXS`, 107.0 GiB, 60L) | Cloud SSD `O_DIRECT` + 17–24 GB HostTier | **40.8 tok/s** | **76.7 tok/s** | **201 tok/s** (**`204`** peak) | 19.7–21.0 GiB / 36.3–39.3 GB | **Measured** |

¹ *On 22.0 GiB L4 VRAM, `Inkling-2-Mini-UD-Q4_K_XL` used `--reserve-gb 4.5` (`exact`) and `--reserve-gb 6.0` (`fast`). All three models converged cleanly on held-out eval (`Qwen4 fast`: loss `2.582 → 2.059`, acc `55.1% → 59.3%`; `Inkling 2 fast`: loss `2.294 → 1.954`, acc `57.4% → 60.1%`; `Qwen3.5-397B turbo`: loss `2.756 → 2.138`, acc `53.1% → 58.4%`).*

> **L4 Hardware, Cloud Disk & Serving Takeaways:**
> - **BF16 compute under 72W TDP**: `ruskin bench` measured **71.9 TFLOPS** BF16 vs. **81.7 TFLOPS** FP16-acc (`1.14×` ratio due to L4's 72W power cap), so the planner keeps BF16 compute (no FP16-acc) while enabling fused `flash-linear-attention` (`fla`) via L4's 99 KiB shared memory.
> - **Local NVMe vs. Colab Cloud SSD**: On `Qwen3.5-397B` `exact`/`fast`, the 8 GB RTX 4060 Laptop (156 / 161–220 tok/s) still outperforms Colab L4 (40.8 / 76.7 tok/s) because local consumer NVMe sustains **1.6 GB/s**, whereas Colab's `/content` disk drops from ~3.6–5.0 GB/s hypervisor-cached bursts to a **~0.38–0.46 GB/s** GCP Persistent Disk ceiling on sustained 107 GiB cold reads.
> - **End-to-end LoRA serving on L4 (`ruskinfer`)**: `Inkling-2-Mini` (`UD-Q4_K_XL`, `fused` 100% GPU) served at **41.9–42.0 tok/s** decode (zero LoRA overhead) and **1,611–1,980 tok/s** prefill on ~1.8k-token prompts; `Qwen4-35B-A3B` (`UD-IQ4_XS`, `--moe-strategy hybrid --moe-cache-auto --moe-prefill-hit-d2d`) served at **49.4–57.0 tok/s** decode and **723–2,347 tok/s** prefill.

### Google Colab Free-Tier Tesla T4 — 14.6 GiB VRAM, 12.7 GiB RAM, 2 vCPUs, 2.8 GB/s Cloud SSD

[![Open T4 Benchmark in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_t4_benchmark.ipynb)

| Model (GGUF) | Expert Tier | `exact` | `fast` (full-depth) | `turbo` (suffix) | Peak VRAM / RAM | Status |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.8 GiB incl. PLE) | Cloud SSD `O_DIRECT` (`exact`/`fast`) · 100% GPU (`turbo`) | **91 tok/s** (8k/step) | **182 tok/s** (8k/step, `187` peak) | **676 tok/s** (**`700`** peak) | 11.8–14.0 GiB / 5.2–6.6 GB | **Measured** |
| **Inkling 2 Mini** (`UD-IQ4_XS`, 14.7 GiB, 48 looped passes) | Cloud SSD `O_DIRECT` + 2 GB HostTier | **111 tok/s** | **134 tok/s** | *(disabled for looped arch)* | 13.3–13.5 GiB / 7.5–7.7 GB | **Measured** |
| **Qwen3.5-397B-A17B** (`UD-IQ2_XXS`, 107.0 GiB, 60L) | Cloud SSD `O_DIRECT` streaming | **20.8 tok/s** *(step 1 cold)* | **28.4 tok/s** *(step 1 cold)* | *~95–135 tok/s est.* | 13.4 GiB / 5.7 GB | **Measured (PoC)** |

> **Why T4 is slower than Ada/Ampere (vs. Colab L4 & upcoming Blackwell benchmarks):**
> Free-tier Colab T4 runs on a 70W Turing (`sm_75`) GPU with only **~33–38 TFLOPS** FP16 Tensor Cores, no native BF16/FP8 Tensor Cores, and **64 KiB shared memory/SM** — below the 73.7 KiB required by `flash-linear-attention` (`fla`), forcing `ruskin` onto a pure-PyTorch FP32 GatedDeltaNet fallback (`_gdn_chunk_torch`) across 30/40 layers of Qwen4-35B and 45/60 layers of Qwen3.5-397B. On top of that, standard Colab T4 provides only **2 vCPUs and 12.7 GiB RAM**, preventing RAM-pinned experts and causing CPU thread contention during streaming (by contrast, `Qwen4-35B turbo` jumps to **676–700 tok/s** because its upper 20 layers fit 100% resident in T4 VRAM with zero host streaming). Upgrading to **Colab L4** (above) delivers **1.7×–7.7×** higher measured throughput across all models (**7.5×–7.7×** on `Qwen4 exact`, **3.9×–5.0×** on `Qwen4 fast`, **2.5×** on `Qwen4 turbo`, **1.7×–1.9×** on `Inkling 2 Mini` even at larger `UD-Q4_K_XL`, and **2.0×–2.7×** on `Qwen3.5-397B`). **Blackwell** benchmarks remain queued as cloud capacity becomes available.

### Hardware Scaling Matrix (Automatic)

| Hardware Class | Qwen4-35B (`UD-IQ4_XS`) | Inkling 2 Mini (`UD-IQ4_XS` / `Q4_K_XL`) | Qwen3.5-397B (`UD-IQ2_XXS` / `UD-IQ3_S`) | Status |
|---|---|---|---|---|
| **8 GB VRAM + 32 GB RAM** (RTX 4060 Laptop) | Page-cache experts + disk PLE + `int4` acts | Page-cache experts + `int4`/`fp8` acts | NVMe `io_uring` `O_DIRECT` + `dense_offload` | **Measured** |
| **15 GB VRAM + 13 GB RAM** (Colab Free T4, `sm_75`) | Cloud SSD `O_DIRECT` (`turbo`: 100% GPU pool) | Cloud SSD `O_DIRECT` + 2 GB HostTier | Cloud SSD `O_DIRECT` streaming (BF16+FP16-TC) | **Measured** |
| **16 GB VRAM + 64 GB RAM** | Pinned-RAM experts + RAM-resident PLE | Pinned-RAM experts (zero-copy H2D) | NVMe + large GPU/host cache | *Planned / extrapolated* |
| **22–32 GB VRAM + 53–64+ GB RAM** (Colab L4 / RTX 4090) | **100% GPU-resident** (`exact`/`turbo`) · pinned RAM + RAM PLE (`fast`) | Pinned-RAM experts (`60–66%` GPU pool on 22G L4; 100% on 24–32G) | Cloud SSD / NVMe + 17–24 GB HostTier + GPU pool | **Measured (L4)** |
| **80–96+ GB H100/A100/Blackwell + 256 GB RAM** | 100% GPU-resident, BF16 compute | 100% GPU-resident, BF16 compute | Pinned-RAM full GGUF, BF16 compute | *Planned (Blackwell queued)* |

---

## CLI Reference

| Command | Purpose |
|---|---|
| `ruskin doctor [--model ...]` | Check GPU, driver, `gcc`, `io_uring`, `O_DIRECT`, cgroup RAM, and disk space |
| `ruskin bench [--disk-dir ...]` | Benchmark GPU TFLOPS, PCIe H2D, and disk read speed (cached for planner) |
| `ruskin plan <model>` | Inspect GGUF footprint and display auto-tuned `exact` / `fast` / `turbo` plans |
| `ruskin train --model ... --data ... --out ...` | Run LoRA fine-tuning (auto-checkpoints every 25 steps, auto-exports `adapter.gguf`) |
| `ruskin sample <run_dir> "<prompt>" [--compare]` | Generate greedy completions from a trained adapter (optionally vs. base model) |
| `ruskin export <run_dir>` | Re-export `adapter.safetensors` (or `--ckpt`) to GGUF LoRA (`--sparse-experts` optional) |
| `ruskin serve --model ... [--lora ...]` | Serve a GGUF model + LoRA adapter via RuskInfer (`ruskin-serve`) |
| `ruskin push <run_dir> <hf-repo>` | Upload adapter + auto-generated model card to Hugging Face Hub |

Key `ruskin train` flags:
- `--preset {exact,fast,turbo}` — quality/speed trade-off (default `exact`)
- `--device cuda:0` — select GPU on multi-GPU machines (or use `CUDA_VISIBLE_DEVICES`)
- `--loss-on {all_assistant,last_assistant}` — multi-turn assistant loss masking (default `all_assistant`)
- `--max-len 1024 [--truncate]` — sequence length limit (warns if >5% dropped)
- `--ckpt-every 25 --resume [--force]` — resumable checkpointing with dataset/settings fingerprint validation & graceful `SIGINT`/`SIGTERM` stop (or `touch runs/.../STOP`)
- `--expert-lora-k 8` — adapt the top-`K` most-routed experts per layer (`--expert-lora-select {top,esft-token,esft-gate,uniform,random}`)

---

## Not Supported

- **Windows native**
- **macOS / Apple Silicon** and **AMD ROCm** (CUDA + Triton required)
- **GPUs older than Turing (`sm < 75`)** (e.g., Pascal GTX 10xx / Volta V100) — Turing `sm_75` (Colab T4 / RTX 20xx) is supported via BF16 activations + `rowscale16` FP16-FP32acc Tensor Cores, though slower than Ampere+ due to 64 KiB shared memory and lack of native BF16/FP8 Tensor Cores
- **Dense (non-MoE) models** and **full fine-tuning** (LoRA on MoE GGUF architectures only)

---

## Troubleshooting & Tight-RAM Recipes

- **8 GB laptop / desktop VRAM contention**: The expert pool is sized from free VRAM at startup. Close browser tabs / Electron apps before launching, or raise `--reserve-gb 2.8` (or cap `--max-vram-gb 6.5`) if your desktop compositor grows mid-run.
- **System RAM cap (`--max-ram-gb` / `RUSKIN_MAX_RAM_GB`)**: Works identically for native and Docker runs across `ruskin plan`, `ruskin train`, and `ruskin sample` (e.g., `--max-ram-gb 16` or `RUSKIN_MAX_RAM_GB=16`) to force lower-RAM tiers (`page_cache` or smaller NVMe `host_cache`) without risking host OOMs.
- **Hard RAM ceiling on Linux / Docker**: Combine `--max-ram-gb` with a cgroup ceiling so an unexpected spike can never freeze your desktop (`ruskin`'s planner also reads cgroup limits automatically):
  ```bash
  # Native Linux (systemd)
  systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 ruskin train ...
  # Docker
  RUSKIN_RAM=24g docker compose run --rm ruskin train ...
  ```
- **WSL2**: WSL2 caps VM RAM at 50% of host RAM by default (raise via `%UserProfile%\.wslconfig`). If `cudaHostRegister` fails on file-backed mmaps, `ruskin` automatically falls back to unpinned page-cache streaming.
- **Environment variables**: `RUSKIN_CACHE_DIR` (overrides `XDG_CACHE_HOME/ruskin`), `RUSKIN_MAX_RAM_GB`, `RUSKIN_MAX_VRAM_GB`, `RUSKIN_GUARDS=0`, `RUSKIN_POISON=1`, `RUSKIN_F16=1`, `RUSKIN_HOST_QD`, `RUSKIN_COPY_THREADS`, `RUSKIN_STREAM_SYNC=1`.

---

## Prior Work & Acknowledgements

Ruskin builds on ideas and tooling from the open-source MoE and GGUF ecosystem:
- **[FreeToken](https://github.com/FlashML-org/FreeToken)** — foundation for RuskInfer's high-throughput low-VRAM MoE serving engine.
- **[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora)** — an earlier 4-bit MoE expert offloading system for QLoRA.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** — GGUF container format, quantization layouts, and LoRA adapter specification.

## Documentation & Testing

- [Architecture & Kernels](docs/ARCHITECTURE.md)
- [Supported Models & Recipes](docs/MODELS.md)

```bash
pytest -q -m "not gpu"                     # Fast CPU-only test suite (runs in CI)
pytest -q                                  # Full GPU + kernel + Inkling 2 + synthetic Qwen3.5-MoE suite
RUSKIN_QWEN4_GGUF=/path/to/qwen4.gguf pytest tests/test_qwen4.py
```

## License

MIT — see [LICENSE](LICENSE).
