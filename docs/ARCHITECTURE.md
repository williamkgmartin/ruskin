# Ruskin Architecture

**Ruskin** (`ruskin`) is built around one observation: **a token only activates 2–10% of an MoE model's parameters, so you never need the entire model in GPU VRAM at once.** By scheduling each optimizer step **layer-major** across all microbatches and keeping frozen weights in their native GGUF quantized blocks until the moment of compute, Ruskin turns a **6–8 GB VRAM** GPU into a capable QLoRA fine-tuning engine for 35B–397B MoE models—while scaling naturally up to full GPU residency on 22–80+ GB cards.

---

## 1. Layer-Major Execution

Standard training runs `microbatch 0 (L0..LN) -> microbatch 1 (L0..LN) -> ...`, forcing every routed expert to cross PCIe or NVMe `M` times per step. `ruskin` flips the loop:

1. **Forward**: For `layer = 0 .. N-1`, run all `M` microbatches through `layer` (loading each active expert once into the GPU pool), and offload layer-boundary activations to pinned host RAM (optionally compressed with `fp8` or `int4` FWHT).
2. **Head Loss**: Compute vocab-chunked cross-entropy loss (`HeadLossFn`, supporting logit softcapping and unpadded vocabularies) and obtain top-layer gradients without materializing `[T, V]` logits.
3. **Backward**: For `layer = N-1 .. 0`, recompute the layer's forward pass per microbatch while reusing cached routing plans (`skip_expert_forward=True` when the residual combine is linear or saved via straight-through `_hc_y`), accumulate LoRA gradients, and release the layer's experts.

Result: each expert crosses PCIe/NVMe **at most twice per optimizer step** regardless of microbatch count `M`.

---

## 2. Standalone Triton GGML Dequantization (`ruskin/kernels/dequant.py`)

`ruskin` dequantizes raw GGML byte blocks directly on the GPU in pure Triton with **zero external CUDA wheel dependencies** (`max_abs_err == 0.0` in FP32 against `gguf.quants` across all 19 formats):

- **Legacy / K-quants**: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`
- **Importance quants**: `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`
- **FP4 quants**: `MXFP4` (E8M0 shared exponent), `NVFP4` (UE4M3 sub-block scale + optional per-expert FP32 `.scale` tensor)
- **Float passthrough**: `F32`, `F16`, `BF16`

Hot LUTs (`IQ4`, `FP4` codebooks) are bit-packed into 64-bit integer registers; larger IQ grid tables and NVFP4 UE4M3 scale tables are lazily materialized once per GPU device and hit L1 cache. For `Q4_K`, `Q6_K`, and `IQ4_XS`, `ruskin/kernels/qgemm.py` also provides fused dequant+grouped-GEMM kernels.

---

## 3. Three-Tier Expert Streaming (`ruskin/runtime/`)

`ruskin/planner.py` automatically picks the fastest tier that fits your hardware:

1. **`gpu` (VRAM-resident)**: All active experts fit in the GPU pool (`slots == n_layers * n_experts`). Zero PCIe traffic after step 1.
2. **`pinned_ram` (`--pin-gguf`)**: Page-locks the expert GGUF shard(s) via `cudaHostRegister` (`pinned.py`, skipping Qwen4's 11.5 GB PLE shard automatically) for direct asynchronous DMA onto the GPU copy stream.
3. **`page_cache`**: Streams experts through a pinned double-buffered staging ring from the OS page cache with parallel C memcpy (`csrc/_copy.c`).
4. **`nvme` (`HostTier`)**: When experts exceed RAM (e.g. Qwen3.5-397B on 32 GB RAM), `HostTier` issues offset-sorted `O_DIRECT` reads directly into a pinned host pool using raw Linux `io_uring` (`csrc/_io.c`) on `ext4`/`xfs`/`btrfs`, with automatic fallback to a persistent pthread `pread` pool on `ntfs3` or restricted containers.

Dense weights (`DenseOffload`) and AdamW optimizer moments (`OffloadAdamW`) can also live in pinned host RAM and stream on demand when VRAM is tight.

---

## 4. Precision: QLoRA on GGUF weights, BF16 or FP16 compute (`ruskin/kernels/f16.py`, `ruskin/precision.py`)

`ruskin` is a QLoRA engine. The frozen base weights stay in their GGUF quantization (e.g. 3-bit `IQ3_XXS`, 4-bit `IQ4_XS`) and are dequantized on the GPU only for the matmul; only the LoRA adapters are trained, in FP32 master weights. "BF16" or "FP16" in `ruskin` output names the **compute** precision of those matmuls, never the precision of the base weights.

Two compute modes exist:

- **BF16 with FP32 accumulation** (default).
- **FP16 with FP16 accumulation** (`--f16`). Consumer GeForce GPUs (RTX 30/40/50) run FP16-accumulate tensor-core GEMMs at up to twice the BF16/FP32-accumulate rate. `ruskin` scales each row of the activation operand by an exact power of two into `[1, 2)` (`rowscale16`), runs the frozen-weight matmul in FP16, and unscales the output, with overflow guards (`check_fp16_range`). Turing (`sm_75`) has no BF16 tensor cores and always uses this path with FP32 accumulation.

FP16 accumulation is less accurate, so a faster step does not imply a better run. The planner picks FP16 only when its measured speedup `s` beats the extra tokens `k` it needs to reach BF16's eval loss, with a bias toward BF16: **FP16 iff `s > 1.1·k`** (`RUSKIN_F16_MARGIN` sets the 1.1). `k` comes from `ruskin precision-probe`, which trains two short arms (BF16 and FP16) on the same data, fits `loss = a − b·ln(tokens)` to each eval curve, and reads off the token multiplier at the planned run length. Without a probe for the model and preset, the planner uses BF16. `RUSKIN_F16_ACC=0` keeps FP16 operands but accumulates in FP32 on Ampere and newer too. It is a diagnostic, not a setting: on Qwen4-35B (`fast`, RTX 4060 Laptop) it ran 7% slower than BF16 and reached the same loss, while FP16-acc ran 6% faster than BF16. End-to-end gains are far below the 2× GEMM ratio, so the frozen-weight GEMMs are only a modest share of each step on this setup.

---

## 5. Activation Offload Compression (`ruskin/kernels/act_quant.py`)

Forward computation runs on the GPU in the compute precision above (BF16 by default) on the dequantized weights. Only layer-boundary activations copied to pinned host RAM are optionally compressed:
- `bf16` (2.00 B/elem): lossless identity.
- `fp8` (1.001 B/elem): per-row absmax `float8_e4m3fn` + FP32 scale.
- `int4` (0.531 B/elem): 64-point orthonormal Walsh-Hadamard transform (FWHT) + symmetric signed INT4 + FP16 group scale (`3.76×` RAM savings, critical for Qwen4's `stream_dim=8192` and 397B's 60-layer activation stack).

---

## 6. Looped Architecture Backprop (Inkling 2 Mini)

Inkling 2 Mini executes 24 physical layers across **48 logical accesses** (prelude + 12-layer loop body executed 3× with per-pass learned `MessageGate` projections + coda) plus block-level depth attention residuals (`attn_res_block_size=6`). `ruskin/arch/model.py` (`_inkling2_layer_major_step`) executes backward in exact reverse schedule order (`t = 47 .. 0`), accumulating gradients into shared physical loop parameters across all 3 passes, propagating cross-pass message gradients `grad_msg`, and routing depth-attention skip gradients back to every closed residual block.
