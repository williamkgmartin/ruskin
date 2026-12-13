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
4. **`nvme` (`HostTier`)**: When experts exceed host RAM (such as Qwen3.5-397B on 32 GB RAM), `HostTier` issues offset-sorted `O_DIRECT` reads into a hugepage-backed pinned host pool using raw Linux `io_uring` (`csrc/_io.c`) on `ext4`/`xfs`/`btrfs`, with automatic fallback to a persistent pthread `pread` pool on `ntfs3` or restricted containers.

Dense weights (`DenseOffload`) and AdamW optimizer moments (`OffloadAdamW`) can also reside in pinned host RAM and stream on demand when VRAM is tight.

---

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
- `int4` (0.531 B/elem): 64-point orthonormal Walsh-Hadamard transform (FWHT) + symmetric signed INT4 + FP16 group scale (`3.76×` RAM savings, essential for Qwen4's `stream_dim=8192` and 397B's 60-layer activation stack).

---

## 6. Looped Architecture Backprop (Inkling 2 Mini)

Inkling 2 Mini executes 24 physical layers across **48 logical passes** (prelude + 12-layer loop body executed 3× with per-pass learned `MessageGate` projections + coda) plus block-level depth attention residuals (`attn_res_block_size=6`). `ruskin/arch/model.py` (`_inkling2_layer_major_step`) executes backward in exact reverse schedule order (`t = 47 .. 0`), accumulating gradients into shared physical loop parameters across all 3 passes, propagating cross-pass message gradients `grad_msg`, and routing depth-attention skip gradients back to every closed residual block.
