# Ruskin Architecture

**Ruskin** (`ruskin`) is built around one observation: **a token activates only 2–10% of an MoE model's parameters, so the entire model fits through a small GPU by streaming experts on demand.** By scheduling each optimizer step **layer-major** across all microbatches and keeping frozen weights in their native GGUF quantized blocks until compute time, Ruskin fine-tunes 35B–397B MoE models on **6–8 GB VRAM** GPUs while scaling automatically to full GPU residency on 22–80+ GB cards.

---

## 1. Layer-Major Execution

Standard training runs `microbatch 0 (L0..LN) -> microbatch 1 (L0..LN) -> ...`, forcing every routed expert across PCIe or NVMe `M` times per step. `ruskin` flips the loop:

1. **Forward**: For `layer = 0 .. N-1`, run all `M` microbatches through `layer` (loading each active expert once into the GPU pool), and offload layer-boundary activations to pinned host RAM (optionally compressed with `fp8` or 64-point Fast Walsh-Hadamard Transform `int4`).
2. **Head Loss**: Compute vocab-chunked cross-entropy loss (`HeadLossFn`, supporting logit softcapping and unpadded vocabularies) and obtain top-layer gradients without materializing `[T, V]` logits.
3. **Backward**: For `layer = N-1 .. 0`, recompute the layer's forward pass per microbatch while reusing cached routing plans (`skip_expert_forward=True` when the residual combine is linear or saved via straight-through hyper-connection caches), accumulate LoRA gradients, and release the layer's experts.

Result: each expert crosses PCIe or NVMe **at most twice per optimizer step** regardless of microbatch count `M`.

---

## 2. Standalone Triton GGML Dequantization (`ruskin/kernels/dequant.py`)

`ruskin` dequantizes raw GGML byte blocks directly on the GPU in pure Triton (`max_abs_err == 0.0` in FP32 against `gguf.quants` across all 19 formats):

- **Legacy / K-quants**: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`
- **Importance quants**: `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`
- **FP4 quants**: `MXFP4` (E8M0 shared exponent), `NVFP4` (UE4M3 sub-block scale + optional per-expert FP32 `.scale` tensor)
- **Float passthrough**: `F32`, `F16`, `BF16`

Hot LUTs (`IQ4`, `FP4` codebooks) are bit-packed into 64-bit integer registers; larger IQ grid tables and NVFP4 UE4M3 scale tables materialize lazily once per GPU device and stay in L1 cache. For `Q4_K`, `Q6_K`, and `IQ4_XS`, `ruskin/kernels/qgemm.py` provides fused dequant+grouped-GEMM kernels.

---

## 3. Expert Streaming Tiers (`ruskin/runtime/`)

`ruskin/planner.py` selects the fastest tier that fits your hardware:

1. **`gpu` (VRAM-resident)**: All active experts fit in the GPU pool (`slots == n_layers * n_experts`). Zero PCIe expert traffic after step 1.
2. **`pinned_ram` (`--pin-gguf`)**: Page-locks expert GGUF shards via `cudaHostRegister` (`pinned.py`, skipping Qwen4's 10.7 GiB per-layer embedding (PLE) shard automatically) for asynchronous DMA onto the GPU copy stream.
3. **`page_cache`**: Streams experts from the OS page cache through a pinned double-buffered staging ring using parallel C memcpy (`csrc/_copy.c`).
4. **`nvme` (`HostTier`)**: When experts exceed host RAM (such as Qwen3.5-397B on 32 GB RAM), `HostTier` issues offset-sorted `O_DIRECT` reads into a pinned host pool using raw Linux `io_uring` (`csrc/_io.c`) on `ext4`/`xfs`/`btrfs`, with automatic fallback to a persistent pthread `pread` pool on `ntfs3` or restricted containers.

Dense weights (`DenseOffload`) and AdamW optimizer moments (`OffloadAdamW`) can also reside in pinned host RAM and stream on demand when VRAM is tight.

---

### Several GPUs (`ruskin/parallel.py`, experimental)

`ruskin train --devices 0,1` trains data-parallel: one process per GPU, each running the ordinary single-GPU step on its share of the step's examples. Loss weights are normalized over the whole step, so the sum of the LoRA gradients is that of the same step on one GPU, up to rounding. The sum goes through host memory (gloo) once per step, then every process applies the same update.

Why this split, and not another:

- With enough microbatches per step, the GPU's compute limits training, not the expert stream: each expert crosses PCIe at most twice per step however many tokens there are. Data parallelism divides the compute; the streaming is repeated on each GPU, over its own PCIe link.
- A **layer split** (a pipeline) leaves one GPU idle while the other runs its half, because the backward pass can only start at the last layer, after the whole forward pass. With two groups of microbatches the step is at most 1.33 times as fast, and it loads the experts twice as often.
- An **expert split** makes the GPUs meet in every layer, on consumer boards through host memory, and does not divide attention. It would win where reading the experts is the limit (a model much larger than RAM), which this feature does not speed up.

Details that matter:

- **Host RAM.** With the split tier, all processes map one copy of the streamed experts (`runtime/shared_pool.py`) and page-lock it, each for its own GPU. The pinned and page-cache tiers share the kernel's page cache in the same way. Stored activations grow with the tokens, so they are divided, not doubled. An NVMe cache is private to each process, and the drive is shared: expect little gain there. Each process also needs about 4.5 GiB for itself. If all do not fit, the planner tries smaller steps (unless `--tokens-per-step` is set) and says so (the same data then gives more updates); else it falls back to the best single GPU. `--max-ram-gb` sets the budget for all processes together.
- **Unequal GPUs.** `planner.plan_gpus` gives each GPU the tokens it should finish in the same time, and leaves a GPU out if training would be at least 10% faster without it (`RUSKIN_KEEP_ALL_GPUS=1` overrides). While training, `Balancer` corrects the shares with the measured rates when that shortens the step by at least 5%, to at most 1.15 times the planned share, which the VRAM reserve covers.
- **Failures.** A step ends at a message in which every process reports success. If one runs out of VRAM, all repeat the step, and only that one uses smaller microbatches. Any other error stops the run, and the launcher reports the process that caused it.
- **State.** Process 0 writes the log, checkpoints and adapter. They have the single-GPU format, so a run can resume on another number of GPUs. Before each save the processes compare checksums of the LoRA weights.

**Measured** on 2026-12-30 on one Kaggle machine: two Tesla T4s (FP16), 4 CPU threads, 30 GiB RAM; Qwen4-35B-A3B UD-IQ4_XS, gsm8k. Training tokens per second after the first two steps, in runs of a few steps. A range covers repeated runs.

| VRAM used | preset | one GPU | two GPUs | gain |
|---|---|---|---|---|
| all (peak 12.3–13.0 GiB per GPU) | `standard` | 194–205 (16k-token step) | 361–378 (16k) | 1.8–1.9× |
| all | `fast` | 320–328 (16k) | 570–598 (16k) | 1.7–1.9× |
| capped at 8 GB (peak 6.5–7.0 GiB) | `standard` | 186–192 (8k and 16k) | 250–260 (4k) | 1.3–1.4× |
| capped at 8 GB | `fast` | 309 (8k) | 434–477 (8k) | 1.4–1.5× |

- With 8 GB cards, host RAM is the limit: less of the model fits in VRAM, and two processes with 8k-token steps do not fit in 30 GiB. The planner therefore chose 4k-token steps for `standard`. At 4k, one GPU reaches 159 tok/s, so the gain at equal steps is about 1.6×. This setup is at the limit: with 1.5 GiB less free RAM, the planner chose one GPU.
- In the capped `fast` run, part of the experts came from disk, so its speed varied with the disk.
- Not measured: cards other than the T4 (an RTX 2070 SUPER, for example), unequal cards (planner tests only), more than two GPUs, BF16 on two real GPUs, models other than Qwen4, and routed-expert LoRA on several GPUs.

## 4. Precision: QLoRA on GGUF Weights (`ruskin/kernels/f16.py`, `ruskin/precision.py`)

Base weights remain frozen in their GGUF quantization (e.g., 3-bit `IQ3_XXS` or 4-bit `IQ4_XS`) and dequantize on the GPU for each matmul; LoRA adapters train in FP32 master weights. BF16 and FP16 in `ruskin` output refer to matmul compute precision.

Two compute modes are supported:

- **BF16 with FP32 accumulation** (default on Ampere and newer).
- **FP16 with FP16 accumulation** (`--f16`). Consumer GeForce GPUs (RTX 30/40/50) execute FP16-accumulate tensor-core GEMMs at up to 2× their BF16/FP32-accumulate rate. `ruskin` scales each activation row by an exact power of two into `[1, 2)` (`rowscale16`), executes the frozen-weight matmul in FP16, and unscales the output with overflow guards (`check_fp16_range`). Turing (`sm_75`) uses this scaling path with FP32 accumulation.

Because FP16 accumulation has lower numerical precision, a faster step can require more tokens to match BF16 eval loss. The planner enables FP16 only when its measured speedup `s` beats `1.1·k` (`RUSKIN_F16_MARGIN` controls the 1.1 margin), where `k` is the token multiplier measured by `ruskin precision-probe` (which fits `loss = a − b·ln(tokens)` to paired BF16 and FP16 arms on your data). Without a cached probe for the model and preset, the planner defaults to BF16.

---

## 5. Activation Offload Compression (`ruskin/kernels/act_quant.py`)

Forward compute runs on the GPU in the active compute precision (BF16 by default). Layer-boundary activations offloaded to pinned host RAM can be compressed before transfer:
- `bf16` (2.00 B/elem): lossless identity.
- `fp8` (1.001 B/elem): per-row absmax `float8_e4m3fn` + FP32 scale.
- `int4` (0.531 B/elem): 64-point orthonormal Walsh-Hadamard transform (FWHT) + symmetric signed INT4 + BF16 group scale (`3.76×` RAM savings, essential for Qwen4's `stream_dim=8192` and 397B's 60-layer activation stack).

### Empirical Quality & Cost Benchmark (Colab L4)

To quantify whether lossy activation storage harms gradient quality or convergence, we benchmarked all four configurations on **Qwen4-35B-A3B (`UD-IQ4_XS`)** on a Google Colab L4 (`22.0 GiB` VRAM, `53.0 GiB` RAM, `sm_89`) with `--preset standard --no-f16` (pure BF16 matmuls, full routing, full backprop), `HuggingFaceH4/ultrachat_200k` (`1,963` train / `125` exact-routed eval examples, `max_len=1024`, `--truncate`), `50` optimizer steps (`398,081` tokens, `8,192` tok/step), and identical seeds/batches/plans (`10,240/10,240` experts in VRAM, `step-0 eval = 1.0357`). Reproduce with [`notebooks/colab_l4_act_quant_benchmark.ipynb`](../notebooks/colab_l4_act_quant_benchmark.ipynb).

| Arm | 1-Step Grad CosSim / Rel L2 *(vs BF16 no-rec)* | Steady `tok/s` | Eval Loss *(step 50)* | ΔEval *(vs BF16 rec)* | Token Mult. `k` | Final Weight CosSim | Pinned Act *(GiB)* | Host RSS *(GiB)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (no recompute) | `1.0000` / `0.0000` | `716.4` | `0.8519` | `+0.00074` | `1.037` | `0.99904` | `12.56` | `19.2` |
| `bf16` (recompute) | `1.0000` / `0.0075` | `672.7` | `0.8512` | `0.00000` | `1.000` | `1.00000` | `7.03` | `12.7` |
| `fp8` (recompute) | `0.9969` / `0.0799` | `680.0` | `0.8513` | `+0.00010` | `1.002` | `0.99914` | `4.20` | `9.3` |
| `int4` (recompute) | `0.9953` / `0.0970` | `691.9` | `0.8515` | `+0.00026` | `1.011` | `0.99901` | `2.88` | `7.7` |

Key takeaways:
- **Negligible quality impact:** `int4` finishes within `+0.00026` eval loss of `bf16` recompute (`k = 1.011`, final LoRA weight cosine similarity `0.99901`) — inside the same noise floor as recomputing mixer outputs in BF16 (`+0.00074`, weight cosine similarity `0.99904`). Per-step train loss and gradient norms overlap across all 50 steps.
- **Modest per-layer SNR drop washes out over training:** On the 1-step probe (post-step-1 weights, frozen batch), `int4` has `20.3 dB` global SNR (`cos = 0.9953`), with slightly higher error in early/PLE layers (`L1`: `0.9844`, `PLE`: `0.9808`), comparable to `fp8` (`21.9 dB`, `cos = 0.9969`).
- **Faster than `bf16` recompute and `4.4×` smaller host activations:** `int4` shrinks the pinned activation stash from `12.56 GiB` (`bf16` no-recompute) / `7.03 GiB` (`bf16` recompute) to `2.88 GiB` (process RSS `19.2 → 7.7 GiB`), and runs `1.03×` faster than `bf16` recompute (`691.9` vs. `672.7 tok/s`) by moving fewer bytes over PCIe.

![1-step per-layer gradient fidelity](assets/act_quant_grad_fidelity.png)
![50-step training and held-out eval loss curves](assets/act_quant_training_curves.png)
![Gradient norm, step time breakdown, and memory footprint](assets/act_quant_cost_and_memory.png)

---

## 6. Looped Architecture Backprop (Inkling 2 Mini)

Inkling 2 Mini executes 24 physical layers across **48 logical passes** (prelude + 12-layer loop body executed 3× with per-pass learned `MessageGate` projections + coda) plus block-level depth attention residuals (`attn_res_block_size=6`). `ruskin/arch/model.py` (`_inkling2_layer_major_step`) executes backward in exact reverse schedule order (`t = 47 .. 0`), accumulating gradients into shared physical loop parameters across all 3 passes, propagating cross-pass message gradients `grad_msg`, and routing depth-attention skip gradients back to every closed residual block.
