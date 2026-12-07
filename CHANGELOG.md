# Changelog

## 0.1.0

- Initial public release of **ruskin** (MoE LoRA fine-tuning straight from GGUF on 8 GB+ VRAM).
- First-class support for **Qwen4-35B-A3B (`qwen4exp`)**, **Inkling 2 Mini (`inkling2_loop`)**, and **Qwen3.5/3.6 (`qwen35moe`)** up to 397B, plus `qwen3next` and `qwen3moe`.
- Explicit NVIDIA GPU support from **Turing (`sm_75`, e.g., Colab T4 / RTX 20xx)** through **Ampere, Ada, Hopper, and Blackwell (`sm_80`–`sm_120`)**.
- Standalone bit-exact Triton GGML dequantization for all 19 quant formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`–`Q6_K`, `IQ2_*`–`IQ4_*`, `MXFP4`, `NVFP4`).
- Hardware-aware auto-planner (`ruskin plan`) with cgroup memory awareness and cached `ruskin bench` GPU/PCIe/disk measurements.
- Safe `adapter.safetensors` weights, automatic `adapter.gguf` export, strict resumable checkpointing (`--ckpt-every 25`), multi-turn `--loss-on all_assistant`, selective `hf:<repo>:<quant>` downloads, `ruskin sample --compare`, `ruskin doctor`, and `ruskin push`.
