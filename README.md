<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/williamkgmartin/ruskin/main/docs/assets/ruskin-logo-dark.svg">
    <img alt="Ruskin" src="https://raw.githubusercontent.com/williamkgmartin/ruskin/main/docs/assets/ruskin-logo-light.svg" height="110">
  </picture>
</h1>

[![Fine-Tune on Free Colab T4](https://img.shields.io/badge/Colab-Fine--Tune%20on%20T4%20(Free)-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_t4_train.ipynb)
[![Fine-Tune on Colab L4](https://img.shields.io/badge/Colab-Fine--Tune%20on%20L4%20(22%20GB)-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/williamkgmartin/ruskin/blob/main/notebooks/colab_l4_train.ipynb)

**Fine-tune 35B–397B Mixture-of-Experts models directly from GGUF on a 6–8 GB laptop GPU or Google Colab.**

**Ruskin** (`ruskin`) is a direct-GGUF QLoRA trainer for Mixture-of-Experts models including **Qwen4-35B-A3B**, **Inkling 2 Mini**, **Qwen3.8-Flash-Next**, and **Qwen3.5-397B-A17B**. Frozen base weights remain in their GGUF quantization (such as 3-bit `IQ3_XXS` or 4-bit `IQ4_XS`) and dequantize on the GPU on demand for BF16 matmuls while only the LoRA adapters train.

Ruskin benchmarks your GPU, memory (including Linux cgroup limits), PCIe bandwidth, and disk speed, then automatically streams experts across **GPU VRAM → pinned RAM → page cache → NVMe (`io_uring` `O_DIRECT`)**. Finished runs save `adapter.safetensors` and export standard GGUF LoRA adapters that load in **RuskInfer** (`ruskinfer`) and upstream `llama.cpp` (`llama-server --lora`).

---

## Quickstart

Requires **Linux** (or **WSL2**), **Python 3.11+**, **NVIDIA GPU (Turing `sm_75` through Blackwell `sm_120`, 6–8 GB+ VRAM)**, PyTorch 2.14+, Triton 3.8+, and Transformers 5.18+. `gcc` and Linux kernel headers enable native `io_uring` and `pread` helpers (with automatic Python fallbacks if absent).

### 1. Install

```bash
pip install ruskin
# or from source:
git clone https://github.com/williamkgmartin/ruskin.git
cd ruskin
uv venv && source .venv/bin/activate
uv pip install -e .
```

> **CUDA 12.x drivers (`r550–r575`, common on WSL2 and older Linux hosts)**: PyPI's default PyTorch wheel targets CUDA 13 (`r580+`). If `nvidia-smi` reports CUDA `< 13.0`, install `torch==2.14.1+cu126` first (see platform details below).

<details>
<summary>Platform-specific installs: CUDA 12.x, WSL2, Google Colab, Docker, and optional extras</summary>

**CUDA 12.x drivers (`r550–r575`)**:
```bash
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126"
uv pip install ruskin   # or `uv pip install -e .` from source
```

**WSL2 tips**:
- Raise WSL2's default 50% host RAM cap in `%USERPROFILE%\.wslconfig` on Windows (for example, `[wsl2]` → `memory=24GB`, `swap=16GB`), then run `wsl --shutdown`.
- Keep GGUF files on WSL's Linux filesystem (`~/models`) for full NVMe throughput.

**Google Colab (L4 or Free-Tier T4 — CUDA 13.0 + `torch 2.14.1+cu130` + `uv` preinstalled)**:
```bash
uv pip install --system -q "git+https://github.com/williamkgmartin/ruskin.git"
ruskin doctor
ruskin bench --disk-mb 512
```
Start training in minutes with [`notebooks/colab_t4_train.ipynb`](notebooks/colab_t4_train.ipynb) (Free T4) or [`notebooks/colab_l4_train.ipynb`](notebooks/colab_l4_train.ipynb) (L4). Benchmark reproduction notebooks are also kept in [`notebooks/`](notebooks/).

**Docker / Cloud GPU (Linux + NVIDIA Container Toolkit)**:
```bash
# Build (defaults to cu126 for r550+ drivers; set CUDA_WHEEL=cu130 for r580+ / Blackwell)
docker compose build

# Verify GPU, cgroup RAM, gcc, io_uring, and O_DIRECT
RUSKIN_RAM=24g docker compose run --rm ruskin doctor

# Fine-tune (planner reads container cgroup RAM limits automatically)
RUSKIN_RAM=24g RUSKIN_MODELS_DIR=/path/to/models RUSKIN_DATA_DIR=/path/to/data \
  docker compose run --rm ruskin train \
    --model /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --data /data/my_data.jsonl --preset fast --out /runs/qwen4_sft
```
See [`Dockerfile`](Dockerfile) and [`compose.yaml`](compose.yaml) for raw `docker run` flags (`--gpus all --ipc=host --ulimit memlock=-1`), optional `RUSKIN_EXTRAS="[datasets,wandb]"`, and `--security-opt seccomp=unconfined` for `io_uring` on ext4/xfs/btrfs NVMe hosts.

**Optional extras**:
```bash
pip install "ruskin[serve]"      # companion RuskInfer (`ruskin-serve`)
pip install "ruskin[datasets]"   # Hugging Face hf:<dataset> loader
pip install "ruskin[wandb]"      # Weights & Biases logging
pip install "ruskin[dev]"        # pytest test suite
```

</details>

### 2. Check & benchmark your machine

```bash
# Verify GPU, driver, gcc, io_uring, O_DIRECT, cgroup RAM, and disk space
ruskin doctor

# Measure GPU TFLOPS (BF16 vs FP16-acc), PCIe H2D, and disk read speed (cached for auto-planner)
ruskin bench

# Inspect auto-tuned standard and fast plans (local GGUF path or <hf-repo>:<quant>)
ruskin plan unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

### 3. Prepare training data

Ruskin accepts **JSONL**, **Parquet**, or **`hf:<dataset>`** and normalizes standard chat and instruction schemas automatically:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
{"prompt": "...", "completion": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

The tokenizer and chat template load directly from the GGUF header. Loss is computed over **all assistant turns** by default (`--loss-on all_assistant`; pass `--loss-on last_assistant` for final-turn-only masking).

### 4. Fine-tune

```bash
# Qwen4-35B-A3B (downloads only UD-IQ4_XS shards to ~/.cache/huggingface/hub, auto-exports adapter.gguf)
ruskin train \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --data my_data.jsonl \
  --preset fast \
  --epochs 1 \
  --out runs/qwen4_sft

# Inkling 2 Mini (standard preset + top-8 routed-expert LoRA, auto-exports adapter_sparse.gguf)
ruskin train \
  --model /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --data my_data.jsonl \
  --preset standard \
  --expert-lora-k 8 \
  --out runs/inkling2_sft
```

### 5. Sanity-check, Export & Serve

When training finishes, `ruskin train` saves `adapter.safetensors` and auto-exports **`adapter.gguf`** (attention + shared expert) — or compact **`adapter_sparse.gguf`** (with `.lora_map`) when `--expert-lora-k` is enabled.

```bash
# Before/after sanity check with live token streaming (no extra packages needed)
ruskin sample runs/qwen4_sft "Explain Mixture-of-Experts routing in two sentences." --compare

# Serve dense adapter.gguf in mainline llama.cpp
# (If you downloaded via <hf-repo>:<quant>, pass the resolved local .gguf path printed at training start)
llama-server -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --lora runs/qwen4_sft/adapter.gguf

# Serve dense or sparse routed-expert adapters in RuskInfer (`pip install "ruskin[serve]"` or `pip install ruskinfer`)
ruskin serve --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --lora qwen4-sft=runs/qwen4_sft/adapter.gguf

# Optional: publish adapter + generated model card to Hugging Face Hub
ruskin push runs/qwen4_sft your-user/qwen4-my-adapter
```

---

## Key Capabilities

- **Supported MoE architectures** (see [docs/MODELS.md](docs/MODELS.md) for adapted modules and recipes):
  - **Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp`)** — GatedDeltaNet (GDN), Qwen Sparse Attention (QSA), 4-stream hyper-connections, per-layer n-gram embedding (PLE) table, shared and routed MoE LoRA.
  - **Inkling 2 Mini (`inkling2_loop`)** — 3-pass looped transformer (24 physical layers executed as 48 logical passes), block attention residuals, sliding + global attention, NVFP4 / Q4_K_XL routed MoE LoRA.
  - **Qwen3.5 / 3.6 (`qwen35moe`, up to 397B-A17B)**, **Qwen3-Next (`qwen3next`, 80B)**, and **Qwen3-MoE (`qwen3moe`, 30B)**.
- **Standalone Triton GGML dequantization**: Bit-exact (`max_abs_err == 0.0` vs. `gguf.quants` in FP32) GPU dequantization for all 19 GGML quant formats (`Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ2_*`–`IQ4_*`, `MXFP4`, `NVFP4`) with no custom CUDA wheel build required.
- **Hardware-aware auto-planner (`ruskin plan` + `ruskin bench`)**: Calibrates GPU TFLOPS (BF16 vs. FP16-acc), PCIe H2D bandwidth, and disk read speed, reads Linux cgroup memory limits, and selects expert tiers, batch sizes, and activation compression automatically.
- **Two training presets**:
  - `--preset standard` — QLoRA in BF16 across every layer and every routed expert. When memory is short, the activations kept for the backward pass are stored rounded (`fp8` or `int4`), which makes the gradients approximate; `ruskin plan` shows when, and `--act-quant bf16` turns it off.
  - `--preset fast` — accelerates training 1.5–2.4× by restricting forward routing to the top-`M` profiled experts (`fwd_topm`), reducing training active experts (`train_topk`), and backpropagating through the top-`K` routing-mass experts (`bwd_topk_mass`, always keeping adapted experts). Held-out evaluation always runs exact full routing.
- **Routing-profiled sparse expert LoRA (`--expert-lora-k`)**: Adapts the top-`K` most-routed experts per layer (with near-zero throughput overhead on PCIe-streamed laptops and ~10% overhead on GPU-resident L4) and auto-exports compact `adapter_sparse.gguf` (`.lora_map`) for RuskInfer.

---

## Serving Compatibility

| Architecture | Models | **RuskInfer** (`ruskin serve`) | `llama.cpp` (`--lora`) | `ruskin sample --compare` |
|---|---|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B, Qwen3.8-Flash-Next | **Yes** (`adapter.gguf` + `adapter_sparse.gguf`) | **Yes**¹ (`adapter.gguf`, `llama.cpp` `b12969+` / PR #33626) | **Yes** |
| `inkling2_loop` | Inkling 2 Mini | **Yes** (`adapter.gguf` + `adapter_sparse.gguf`) | Format-compatible, not yet verified² (`adapter.gguf`, `llama.cpp` `b12600+` / PR #32694) | **Yes** |
| `qwen35moe` | Qwen3.5 / 3.6 (35B, 122B, 397B) | **Yes** (`adapter.gguf` + `adapter_sparse.gguf`) | **Yes**¹ (`adapter.gguf`) | **Yes** |
| `qwen3next` / `qwen3moe` | Qwen3-Next-80B, Qwen3-30B-A3B | **Yes** (`adapter.gguf` + `adapter_sparse.gguf`) | **Yes**¹ (`adapter.gguf`) | **Yes** |

¹ *Verified against llama.cpp `b13552` by `tests/test_llamacpp_adapter.py`: every tensor Ruskin trains (attention, GDN in split, fused `attn_qkv_gate` and legacy `ssm_in` layouts, PLE, shared and routed experts), exported in F32/F16/BF16, applies in llama.cpp as the same delta merged into the base weights (exact to float rounding). A real Qwen4-35B-A3B `UD-IQ4_XS` adapter also loads in llama.cpp and moves its output the way it moves Ruskin's own forward pass.*
² *llama.cpp's test fixtures cannot generate an `inkling2_loop` model, so this path has no end-to-end check yet.*

> **Dense vs. sparse GGUF adapters**: Standard `adapter.gguf` files (exported when `--expert-lora-k 0`) contain attention and shared-expert LoRAs and load in both RuskInfer and mainline `llama.cpp`. Routed-expert LoRAs also load in `llama.cpp` when exported dense (`ruskin export <run_dir>`), but every expert slot is stored, so the file grows by `n_experts / K`. Compact `adapter_sparse.gguf` files (auto-exported when `--expert-lora-k > 0`, using `.lora_map`) require [RuskInfer](https://github.com/williamkgmartin/ruskinfer), and llama.cpp refuses them at load. See [RuskInfer's LoRA guide](https://github.com/williamkgmartin/ruskinfer/blob/main/docs/LORA.md) for serving strategy details. `ruskin export --dtype f16|bf16` halves adapter size.
>
> **Ollama**: current Ollama no longer loads LoRA adapters (its Modelfile has no `ADAPTER` instruction and its API marks adapters as unsupported). To use a Ruskin adapter in Ollama you would have to merge it into the base weights first; we have not verified a merge path for these architectures.

---

## Benchmarks

### 1. Head-to-Head vs. Unsloth — RTX 4060 Laptop (8 GB VRAM / ~7.6 GiB usable, 32 GB RAM, 1.6 GiB/s NVMe)

Identical GGUF checkpoints, UltraChat split (2,000 train / 64 eval¹, `--max-len 1024`), LoRA `r=16, α=32, lr=2e-4`, BF16 compute, against **Unsloth `2026.12.7`** (`gguf_packed=True`, `offload_layers="auto"`).

| Model (GGUF) | Engine / Config | Trainable Params | Steady tok/s | Speedup vs. Unsloth | Step-1 / Compile | Held-Out Eval Loss | Routed-Expert LoRA | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.8 GiB) | Unsloth std SFT (`bs=1, ga=8`) | 19.4M | 101.9 | 1.0× | 490s *(16.5m total)* | 1.121 → 0.998 *(8 steps)* | No | 5.00 GiB |
| | Unsloth packed (`--packing`) | 19.4M | 228.5 | 1.0× (packed) | 187s | — | No | 5.01 GiB |
| | **Ruskin `standard`** | 18.4M | **410.3** | **4.0×** / **1.8×** | 108s *(cold)* | 1.096 → **0.830** *(20 steps)* | No | 6.74 GiB |
| | **Ruskin `standard --expert-lora-k 8`** | 61.7M | **419.0** | **4.1×** / **1.8×** | 38s *(warm)* | 1.096 → **0.825** *(20 steps)* | **Yes (top-8)** | 6.74 GiB |
| | **Ruskin `fast`** | 18.4M | **627.8** | **6.2×** / **2.75×** | 29s *(warm)* | 1.096 → **0.833** *(20 steps)* | No | **5.47 GiB** |
| **Inkling 2 Mini** (`UD-Q4_K_XL`, 16.4 GiB) | Unsloth default / `offload_layers=24` | 405M | **CUDA OOM** | — | — | — | Crashes | > 7.6 GiB |
| | Unsloth attn-only packed | 7.72M | 67.8 | 1.0× | 134s | — | No | 6.90 GiB |
| | **Ruskin `standard`** | 9.8M | **146.2** | **2.16×** | 62s | 1.164 → **0.854** *(15 steps)* | No | 6.68 GiB |
| | **Ruskin `standard --expert-lora-k 8`** | ~50M | **145.2** | **2.14×** | 62s | 1.164 → **0.825** *(15 steps)* | **Yes (top-8)** | 6.66 GiB |
| | **Ruskin `fast`** | 9.8M | **169.5** | **2.50×** | 54s | 1.164 → **0.872** *(15 steps)* | No | 6.84 GiB |
| **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 77.9 GiB)² | Unsloth | — | **CPU+GPU OOM** | — | — | — | Crashes | > 100 GiB RAM |
| | **Ruskin `standard` / `fast`** (NVMe `io_uring`) | — | **197 / 468** | — | — | —² | Optional (`-k`) | 5.2–6.7 GiB |
| **Qwen3.5-397B-A17B** (`UD-IQ3_S`, 146 GiB / 138 GiB exp.)³ | Unsloth | — | Unsupported | — | — | — | — | — |
| | **Ruskin `standard` / `fast`** (NVMe `io_uring`) | 54.3M | **156 / 161–220** | — | — | 1.39 → 1.24 *(Alpaca)*³ | Optional (`-k`) | 5.9–6.5 GiB |

¹ *4060 evaluation notes: Both Unsloth std SFT (HF/TRL tokenization, `1.121` step-0) and Ruskin 4060 runs (GGUF tokenization, `1.096` step-0) evaluated on the first 64 examples. Unsloth std SFT steady tok/s is the post-compile mean of steps 4–8 (`101.5` tok/s token-weighted; steps 1–3 included Dynamo compilation). Unsloth's 4060 runs did not have `causal_conv1d` installed (PyTorch reference fallback) and pinned 2.7/15.1 GiB host RAM in the 24 GiB cgroup (though Unsloth logged 0.0% copy stall on Qwen4). Step-1 times marked `(cold)` include one-time Triton kernel compilation; `(warm)` reuses the compiled Triton cache. Unsloth packed runs logged throughput only.*
² *Qwen3.8-Flash-Next throughput measured on `gsm8k` (`--max-len 512`, ~16.3k tok/step, mean of steps 5–12; `standard` reads ~92 GiB/step from NVMe, `fast` reads 17.5 GiB/step). Separate 20-step UltraChat validation lowered held-out eval loss `1.313 → 0.819`.*
³ *Qwen3.5-397B-A17B throughput measured on Alpaca (`156 tok/s` `standard` / `217–220 tok/s` `fast`, ~32k tok/step) and Risk (`161 tok/s` `fast`, ~17k tok/step; 24-min held-out eval loss `0.563 → 0.306` exact-eval). Interactive serving of 397B still requires higher RAM/VRAM than an 8 GB / 32 GB laptop.*

**Verified under hard CUDA VRAM caps (`RUSKIN_ENFORCE_VRAM_CAP=1`, 0 OOMs on RTX 4060 Laptop):**
- **6.0 GiB cap**: Qwen4-35B `standard` **370 tok/s** (5.57 GiB peak) · Qwen4-35B `fast` **554 tok/s** (5.06 GiB peak) · Inkling 2 Mini `standard` **153 tok/s** (5.14 GiB peak).
- **5.0 GiB cap**: Qwen4-35B `fast` **453 tok/s** (**4.11 GiB** peak).

Reproducing the **Qwen3.5-397B-A17B** run on 8 GB VRAM:
```bash
ruskin train \
  --model unsloth/Qwen3.5-397B-A17B-GGUF:UD-IQ3_S \
  --data my_sft_data.jsonl \
  --preset standard \
  --max-len 1024 \
  --steps 50 \
  --out runs/qwen397b_standard
```
*(NVMe streaming reads ~130–200 GiB per step. SSD reads consume zero flash write endurance / TBW, and `ruskin` logs live NVMe temperature and GiB read per step.)*

### 2. Head-to-Head vs. Unsloth — Google Colab L4 (22.0 GiB VRAM, 53.0 GiB RAM, Ada `sm_89` 72W)

*Reproduce with [`notebooks/colab_l4_benchmark.ipynb`](notebooks/colab_l4_benchmark.ipynb).*

Fixed wall-clock races on UltraChat (same GGUF, `max_len=1024, r=16, α=32, lr=2e-4, bf16`), plus Qwen3.5-397B cloud-SSD streaming:

| Model (GGUF) | Engine / Config | Trainable Params | Load | Steady tok/s | Tokens Trained | Eval Loss (Start → End) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 8-min race) | Unsloth packed (`no_routed`) | 19.4M | 91.6s | 389.7 *(403 peak)* | 82.9k *(10 steps)* | 1.154 → 1.028 *(−0.126)* | 18.31 GiB |
| | Unsloth routed (`--target-mode routed`) | 931M | 98.6s | — *(step 1 + compile: 469s)* | 5.1k *(1 step)* | — | 18.06 GiB |
| | **Ruskin `standard`** (100% GPU pool)⁴ | 18.4M | **13.3s** | **618** *(673 peak)* | 185.7k *(45 steps)* | 1.140 → **0.887** *(−0.254)* | 18.77 GiB |
| | **Ruskin `standard --expert-lora-k 8`** (routed)⁴ | 61.7M | **3.4s** | **553** *(606 peak)* | 234.4k *(57 steps)* | 1.140 → **0.876** *(−0.264)* | 19.19 GiB |
| | **Ruskin `fast`**⁴ | 18.4M | **6.6s** | **923** *(1,072 peak)* | **343.8k** *(43 steps)* | 1.108 → **0.825** *(−0.282)* | 19.78 GiB |
| **Inkling 2 Mini** (`UD-Q4_K_XL`, 5-min race) | Unsloth default | 405M | 82.2s | **CUDA OOM step 2** *(57.5 step 1)* | — | — | > 22.0 GiB |
| | Unsloth attn-only (`--offload-layers 8`) | 7.72M | 80.4s | 125.0 *(125 peak)* | 21.5k *(5 steps)* | — | 16.88 GiB |
| | **Ruskin `fast`** | 9.8M | **0.8s** | **208** *(220 peak)* | **69.1k** *(9 steps)* | 1.163 → **1.078** *(−0.084)* | 20.18 GiB |
| **Qwen3.5-397B-A17B** (`UD-IQ2_XXS`, 107.0 GiB) | **Ruskin `standard` / `fast`** (Cloud SSD `O_DIRECT`) | 54.3M | — | **40.8 / 76.7** | — | — | 19.7–21.0 GiB |

⁴ *L4 race notes: `Ruskin standard` ran first and absorbed a one-time 164s cold Triton backward compile on step 1 inside the 8-min clock; `standard --expert-lora-k 8` ran warm (15s step 1), which is why it completed more steps despite ~10% lower steady tok/s. `Unsloth packed`, `Ruskin standard`, and `standard+k8` evaluated all 128 held-out examples (`25.5s` for Ruskin vs. `102.6s` for Unsloth; slight step-0 difference `1.154` vs. `1.140` comes from HF/TRL vs. GGUF tokenization); `Ruskin fast` evaluated 64 examples (`12.3s`, `1.108` step-0). `Unsloth routed` (931M) finished 1 step (`5.1k` tokens) in `469s` including `torch.compile` before hitting the 8-minute budget, so steady-state throughput wasn't reached. Over the 8-minute wall-clock budget, Ruskin trained **2.2×–4.1× more tokens** and achieved **2.0×–2.2× larger eval-loss reduction** (reflecting both higher throughput and more optimizer steps within the fixed time budget).*

- **Local NVMe vs. Colab Cloud SSD**: On 397B, the 8 GB RTX 4060 Laptop (`UD-IQ3_S`, 156 / 161–220 tok/s) beats Colab L4 (`UD-IQ2_XXS`, 40.8 / 76.7 tok/s) because local NVMe sustains **1.6 GiB/s**, whereas Colab's `/content` persistent disk throttles to **~0.38–0.46 GiB/s** on sustained 107 GiB cold reads.

### 3. Google Colab Free-Tier Tesla T4 (14.6 GiB VRAM, 12.7 GiB RAM, 2 vCPUs, Turing `sm_75`)

*Reproduce with [`notebooks/colab_t4_benchmark.ipynb`](notebooks/colab_t4_benchmark.ipynb).*

| Model (GGUF) | Expert Tier | `standard` | `fast` | Peak VRAM / RAM |
|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.8 GiB) | Cloud SSD `O_DIRECT` | **91 tok/s** | **182 tok/s** *(187 peak)* | 11.8–14.0 GiB / 5.2–6.6 GiB |
| **Inkling 2 Mini** (`UD-IQ4_XS`, 14.7 GiB) | Cloud SSD `O_DIRECT` + 2 GiB HostTier | **111 tok/s** | **134 tok/s** | 13.3–13.5 GiB / 7.5–7.7 GiB |
| **Qwen3.5-397B-A17B** (`UD-IQ2_XXS`, 107.0 GiB) | Cloud SSD `O_DIRECT` | **20.8 tok/s** *(step 1)* | **28.4 tok/s** *(step 1)* | 13.4 GiB / 5.7 GiB |

*(T4 is limited by 70W Turing FP16 Tensor Cores, 64 KiB shared memory/SM forcing the pure-PyTorch GatedDeltaNet fallback, 2 vCPUs, and 12.7 GiB RAM. Upgrading to Colab L4 yields **1.7×–7.5×** higher throughput.)*

### 4. Fixed Wall-Time Quality Comparison (`standard` vs. `fast`)

20 minutes per run on `gsm8k` (7,473 examples, Qwen4-35B-A3B `UD-IQ4_XS`, RTX 4060 Laptop, BF16 compute), including model load. Eval loss is measured on 128 held-out problems with full routing; each adapter was then served in RuskInfer and scored on 300 held-out problems.

| Configuration | tok/s | Tokens in 20 min | Final eval loss | gsm8k accuracy *(n=300)* | `#### N` format |
|---|---:|---:|---:|---:|---:|
| *(base model)* | — | — | 0.747 | 91.7% | 0% |
| `--preset standard` | 473 | 574k | 0.337 | 92.3% | 99.7% |
| `--preset fast` | 766 | 905k | **0.335** | 90.3% | 99.7% |

`--preset fast` trains 1.6× more tokens than `standard` in the same 20 minutes and reaches the same held-out eval loss (`0.335` vs. `0.337`). On 300 problems at ~91% accuracy, binomial standard error is `±1.6%` (~5 problems), placing all trained accuracies within normal sampling variance while `#### N` formatting jumped from `0%` to `99.7–100%`.

### 5. Automatic Hardware Scaling

| Hardware Class | Qwen4-35B (`UD-IQ4_XS`) | Inkling 2 Mini (`UD-Q4_K_XL`) | Qwen3.5-397B (`UD-IQ2_XXS` / `UD-IQ3_S`) |
|---|---|---|---|
| **6–8 GB VRAM + 16–32 GB RAM** (RTX 4060 Laptop) | Page-cache experts + disk PLE + `int4` activations | Page-cache experts + `int4`/`fp8` activations | NVMe `io_uring` `O_DIRECT` + dense weight offload |
| **15 GB VRAM + 13 GB RAM** (Colab T4, `sm_75`) | Cloud SSD `O_DIRECT` | Cloud SSD `O_DIRECT` + 2 GiB HostTier | Cloud SSD `O_DIRECT` (FP16-FP32acc) |
| **22–32 GB VRAM + 53–64+ GB RAM** (Colab L4 / RTX 4090) | 100% GPU (`standard`) · GPU pool + RAM PLE (`fast`) | GPU pool + RAM experts (`70%` GPU on 22G; 100% on 24G+) | SSD / NVMe + 17–24 GiB HostTier + GPU pool |
| **80+ GB VRAM + 256 GB RAM** (A100 / H100) | 100% GPU-resident | 100% GPU-resident | Pinned-RAM GGUF |

---

## CLI Reference

| Command | Purpose |
|---|---|
| `ruskin doctor [--model ...]` | Check GPU, driver, `gcc`, `io_uring`, `O_DIRECT`, cgroup RAM, `ruskin-serve`, and disk space |
| `ruskin bench [--disk-file model.gguf]` | Benchmark GPU TFLOPS, PCIe H2D, and disk read speed (cached for planner). The first `plan`, `train` or `sample` of an MoE model also times ~2 s of reads on its own file; `--disk-file` repeats that measurement |
| `ruskin plan <model>` | Inspect GGUF footprint and display auto-tuned `standard` and `fast` plans |
| `ruskin precision-probe --model ... --data ...` | Compare BF16 vs. FP16-acc eval loss on consumer GeForce GPUs (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#4-precision-qlora-on-gguf-weights-ruskinkernelsf16py-ruskinprecisionpy)) |
| `ruskin train --model ... --data ... --out ...` | Run QLoRA fine-tuning (auto-checkpoints every 25 steps, auto-exports GGUF LoRA) |
| `ruskin sample <run_dir> "<prompt>" [--compare]` | Stream greedy completions from a trained adapter (optionally side-by-side vs. base model) |
| `ruskin export <run_dir>` | Re-export `adapter.safetensors` (or `--ckpt`) to GGUF LoRA (`--sparse-experts` for compact `.lora_map`; `--dtype f32\|f16\|bf16`, default `f32`) |
| `ruskin serve --model ... [--lora ...]` | Serve a GGUF model + LoRA adapter via [RuskInfer](https://github.com/williamkgmartin/ruskinfer) (`ruskin-serve`) |
| `ruskin push <run_dir> <hf-repo>` | Upload adapter + generated model card to Hugging Face Hub |

Key `ruskin train` flags:
- `--preset {standard,fast}` — quality/speed trade-off (default `standard`)
- `--time-budget-min <M>` — wall-clock budget with cosine LR decay and final eval
- `--device cuda:0` — select GPU on multi-GPU hosts (or set `CUDA_VISIBLE_DEVICES`)
- `--loss-on {all_assistant,last_assistant}` — multi-turn assistant loss masking (default `all_assistant`)
- `--max-len 1024 [--truncate]` — sequence length limit (warns if >5% of examples drop)
- `--ckpt-every 25 --resume [--force]` — resumable checkpointing with dataset/settings fingerprint checks and graceful `SIGINT`/`SIGTERM` stop (or `touch runs/.../STOP`)
- `--expert-lora-k 8` — adapt the top-`K` most-routed experts per layer (`--expert-lora-select {top,esft-token,esft-gate,uniform,random}`; auto-exports compact `adapter_sparse.gguf`)

---

## Scope & Requirements

- **OS**: Linux or WSL2 (Windows native, macOS/Apple Silicon, and AMD ROCm are unsupported).
- **GPU**: NVIDIA Turing (`sm_75`, e.g., Colab T4 / RTX 20xx) through Blackwell (`sm_120`).
- **Models**: QLoRA on supported MoE GGUF architectures (dense models and full fine-tuning are out of scope).

### Known Limitations

- **Single GPU per run.** There is no multi-GPU or distributed training; `--device` picks one GPU.
- **Supervised fine-tuning only.** Training uses next-token loss on assistant turns. Preference training (DPO and similar) and RL are not supported yet.
- **Storage speed decides what fits.** When a model is larger than RAM, experts stream from disk at every step, so throughput follows disk read speed. The 397B results above need a local NVMe SSD (about 1.6 GiB/s) and 32 GB of RAM. USB hard drives and network storage are too slow to train from, and Colab's persistent disk runs 397B about 4× slower than local NVMe.
- **Training a model is not the same as serving it.** A 397B adapter trains on an 8 GB / 32 GB laptop, but serving 397B at interactive speed needs much more RAM and VRAM. Plan to serve it on a larger machine with RuskInfer or llama.cpp.
- **Adapter portability.** Compact `adapter_sparse.gguf` files (from `--expert-lora-k`) load only in RuskInfer; llama.cpp refuses them. `inkling2_loop` adapters have not been verified in llama.cpp. Current Ollama does not load LoRA adapters.
- **`--preset fast` changes training routing.** It trains on a subset of experts per token to save time; evaluation always uses full routing. Use `--preset standard` when you need training to match the model's routing exactly.
- **Tested dependencies.** Python `3.11+` with PyTorch `2.14.x`. Other PyTorch versions (including newer ones pip may pick) are untested.
- **Experimental flags.** `--prefix-cache-layer` (freeze lower layers, train upper layers from cached activations) is experimental. In our fixed-time tests it reached higher eval loss than `--preset fast`.

---

## Troubleshooting & Tight-RAM Recipes

- **8 GB laptop / desktop VRAM contention**: The expert pool sizes itself from free VRAM at startup. Close browser tabs or Electron apps before launching, or raise `--reserve-gb 2.8` / cap `--max-vram-gb 6.5` if your desktop compositor grows mid-run.
- **System RAM cap (`--max-ram-gb` / `RUSKIN_MAX_RAM_GB`)**: Applies across `ruskin plan`, `ruskin train`, and `ruskin sample` (for example, `--max-ram-gb 16` or `RUSKIN_MAX_RAM_GB=16`) to bound memory usage.
- **Hard RAM ceiling on Linux / Docker**: Combine `--max-ram-gb` with a cgroup ceiling so spikes stay contained (`ruskin`'s planner reads cgroup limits automatically):
  ```bash
  # Native Linux (systemd)
  systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 ruskin train ...
  # Docker
  RUSKIN_RAM=24g docker compose run --rm ruskin train ...
  ```
- **WSL2**: If `cudaHostRegister` fails on file-backed mmaps, `ruskin` falls back to unpinned page-cache streaming automatically.
- **Common environment overrides**: `RUSKIN_CACHE_DIR` (cache location, default `XDG_CACHE_HOME/ruskin`), `RUSKIN_MAX_RAM_GB` / `RUSKIN_MAX_VRAM_GB` (memory caps), `RUSKIN_F16=1` (force FP16-acc compute), `RUSKIN_HOST_QD` (NVMe `io_uring` queue depth), `RUSKIN_COPY_THREADS` (page-cache memcpy threads).

---

## Prior Work & Acknowledgements

Ruskin builds on ideas and tooling from the open-source MoE and GGUF ecosystem:
- **[FreeToken](https://github.com/FlashML-org/FreeToken)** — foundation for RuskInfer's low-VRAM MoE serving engine.
- **[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora)** — earlier 4-bit MoE expert offloading system introducing layer-major execution.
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
