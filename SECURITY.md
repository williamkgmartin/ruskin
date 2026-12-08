# Security Policy

## Reporting a Vulnerability

To report a security issue in **ruskin**, please use the GitHub Security Advisory ["Report a Vulnerability"](https://github.com/williamkgmartin/ruskin/security/advisories/new) page rather than opening a public issue or pull request.

Please include as much detail as possible (steps to reproduce, environment / `ruskin doctor` output, and affected versions). We will acknowledge your report promptly and coordinate a fix and disclosure timeline with you.

For vulnerabilities in third-party dependencies (such as PyTorch, Triton, `transformers`, or `gguf`), please report them directly to the respective upstream maintainers.

## Checkpoint & Adapter Trust Model

- **Safe to share (`adapter.safetensors`, `adapter.gguf`)**: Trained LoRA adapters are saved in `safetensors` and GGUF formats and loaded without Python `pickle`.
- **Local-only pickle checkpoints (`ckpt.pt`, `routing.pt`)**: Resumable training checkpoints (`--resume`, `ruskin export --ckpt`) and cached routing traces (`--routing-from`) use PyTorch's `torch.load(..., weights_only=False)` because they store optimizer state, RNG state, and run metadata. **Only load `ckpt.pt` or `routing.pt` files from runs you trust.**
