# Changelog

## 0.1.0

- Initial public release of **Ruskin** (`ruskin`) — MoE QLoRA fine-tuning straight from GGUF on **6–8 GB+ VRAM**.
- First-class support for **Qwen4-35B-A3B (`qwen4exp`)**, **Inkling 2 Mini (`inkling2_loop`)**, **Qwen3.8-Flash-Next (`qwen4exp`)**, and **Qwen3.5/3.6 (`qwen35moe`)** up to **397B**, plus `qwen3next` and `qwen3moe`.
- Explicit NVIDIA GPU support from **Turing (`sm_75`, e.g., Colab T4 / RTX 20xx)** through **Ampere, Ada, Hopper, and Blackwell (`sm_80`–`sm_120`)**.
- Standalone bit-exact Triton GGML dequantization for all 19 quant formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`–`Q6_K`, `IQ2_*`–`IQ4_*`, `MXFP4`, `NVFP4`).
- Hardware-aware auto-planner (`ruskin plan`) with full cgroup v2/v1 hierarchy detection (Docker, Kubernetes, and `systemd-run`), cached `ruskin bench` GPU/PCIe/disk calibration (GiB/s), BF16-by-default compute precision (`s > 1.1·k` rule via `ruskin precision-probe`), and two full-depth presets (`exact` lossless and `fast` near-lossless).
- Sparse routed-expert LoRA (`--expert-lora-k`) on 6–8 GB VRAM with automatic compact `adapter_sparse.gguf` (`.lora_map`) export for **RuskInfer**.
- Safe `adapter.safetensors` weights, automatic GGUF export, strict resumable checkpointing (`--ckpt-every 25`), wall-clock `--time-budget-min`, multi-turn `--loss-on all_assistant`, selective `hf:<repo>:<quant>` downloads, live-streaming `ruskin sample --compare`, `ruskin doctor`, `ruskin serve`, and `ruskin push`.
