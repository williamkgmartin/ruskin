# Changelog

All notable changes to **Ruskin** (`ruskin`) are documented in this file.

## [Unreleased]

## [0.2.1] - 2026-12-30

### Added
- **Experimental: training on several GPUs** with `ruskin train --devices 0,1` (or `all`). Each GPU takes part of every step's examples; gradients are summed once per step. GPUs may differ in speed and VRAM. Checkpoints and adapters have the same format as on one GPU. Measured with Qwen4-35B-A3B on 2× Tesla T4 with 30 GiB RAM: 1.7–1.9× the tokens per second of one T4 with all VRAM; with 8 GB of VRAM per GPU, 1.3–1.4× (`standard`) and 1.4–1.5× (`fast`), limited by host RAM. If RAM is too small for all GPUs, training uses fewer and says so. Other cards, unequal cards and more than two GPUs have not been measured.
- `ruskin plan --devices` estimates such a run.
- `log.jsonl` records `total_steps` for each step and `eval_examples` for each held-out score.
- `ruskin export --format peft` writes a Hugging Face PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) of the dense LoRA targets for Qwen4, Qwen3.5-MoE, Qwen3-Next and Qwen3-MoE. llama.cpp's converter turns it back into the same deltas. Loading it in vLLM has not been tested, and routed-expert LoRA is not exported.

### Changed
- `ruskin train --resume` keeps the optimizer state where the checkpoint has it (GPU or RAM), unless `--opt-cpu` or `--no-opt-cpu` says otherwise. Before, a plan that had changed, for example with less free VRAM, could ask for the other layout.

### Fixed
- In a container or `systemd-run` scope with a memory limit, cached file pages no longer count as used RAM. Before, a model that had just been downloaded or read made the RAM look full, and `ruskin train` picked a slower plan or refused to start, for example on Kaggle.
- Qwen4 training with `--preset standard` in FP16, the only fast precision on Turing GPUs (RTX 20xx, T4), stopped in the first step with `IndexError: list index out of range` when the machine had RAM to spare: the backward pass looked for saved results that FP16 steps do not record.
- `ruskin train --eval-every N` also scores the held-out examples after the last step. A run shorter than N steps never compared the adapter with the base model.

## [0.2.0] - 2026-12-23

### Added
- "Fine-Tune on Colab" notebooks for the free T4 (`notebooks/colab_t4_train.ipynb`) and L4 (`notebooks/colab_l4_train.ipynb`): set up, pick or upload a dataset, train, compare before vs. after in RuskInfer, and export the adapter. The README Colab badges now open these; the benchmark notebooks stay linked from their sections.
- `ruskin[serve]` extra that installs the companion **RuskInfer** (`ruskinfer>=0.2.0`) package.
- `benchmarks/head_to_head`: scripts, settings, per-step logs and scores of the Colab L4 comparison with Unsloth.

### Changed
- **`--preset exact` is now `--preset standard`.** The preset trains every layer and every routed expert, but it may store activations rounded (`fp8`/`int4`) when memory is short, so the old name promised too much. `exact` still works as an alias, including for saved runs and `--resume`. `ruskin plan` now says when stored activations are lossy.
- Faster Qwen4-35B-A3B training on both the GPU-resident and streamed tiers: no hidden host syncs in the forward pass, packed micro-batches, saved gate/up products where memory allows, and an expert kernel that decodes blocks on demand.
- The first `plan`, `train` or `sample` of an MoE model times about 2 s of reads on its own file, so NVMe plans use the drive's real speed. `ruskin bench --disk-file` repeats the measurement.
- Pinned host buffers no longer request transparent huge pages by default, which stalled start-up when free RAM was fragmented. `RUSKIN_HUGE_PAGES=1` turns them back on.
- `torch` is pinned to `>=2.14,<2.15`, the tested range.
- `ruskin serve` install hints point to `pip install ruskinfer` / `ruskinfer[accel]` from PyPI instead of a source build from git.
- `--prefix-cache-layer` is now marked **experimental**: it prints a notice when used and is no longer documented in the README. In fixed-time tests on Qwen4-35B-A3B it reached higher eval loss than full-depth `--preset fast`.

### Fixed
- Pinned expert buffers under 2 MiB are page-aligned. Before, `O_DIRECT` reads into them could fail with `Invalid argument` on some disks, such as Colab's. Only very small models have buffers of that size.
- Activation offload reuses one CUDA stream per model instead of creating a new `torch.cuda.Stream()` on every training step, and takes the current stream of the model's own device.
- A step that ran out of VRAM and was retried now reports its full time, failed attempts included. The log adds `oom_retry_s` and `tokens_per_micro`.

## [0.1.0] - 2026-12-13

### Added
- Initial public release of **Ruskin** (`ruskin`) — direct-GGUF MoE QLoRA fine-tuning on **6–8 GB+ VRAM**.
- Support for **Qwen4-35B-A3B (`qwen4exp`)**, **Inkling 2 Mini (`inkling2_loop`)**, **Qwen3.8-Flash-Next (`qwen4exp`)**, and **Qwen3.5/3.6 (`qwen35moe`)** up to **397B**, plus `qwen3next` and `qwen3moe`.
- NVIDIA GPU support from **Turing (`sm_75`, e.g., Colab T4 / RTX 20xx)** through **Ampere, Ada, Hopper, and Blackwell (`sm_80`–`sm_120`)**.
- Standalone bit-exact Triton GGML dequantization for all 19 quant formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`–`Q6_K`, `IQ2_*`–`IQ4_*`, `MXFP4`, `NVFP4`).
- Hardware-aware auto-planner (`ruskin plan`) with Linux cgroup v2/v1 hierarchy detection (Docker, Kubernetes, `systemd-run`), cached `ruskin bench` GPU/PCIe/disk calibration (GiB/s), BF16-by-default compute precision (`s > 1.1·k` rule via `ruskin precision-probe`), and `exact` / `fast` training presets.
- Sparse routed-expert LoRA (`--expert-lora-k`) on 6–8 GB VRAM with automatic compact `adapter_sparse.gguf` (`.lora_map`) export for **RuskInfer**.
- Safe `adapter.safetensors` weights, automatic GGUF export, resumable checkpointing (`--ckpt-every 25`), wall-clock `--time-budget-min`, multi-turn `--loss-on all_assistant`, selective `<hf-repo>:<quant>` downloads, live-streaming `ruskin sample --compare`, `ruskin doctor`, `ruskin serve`, and `ruskin push`.
