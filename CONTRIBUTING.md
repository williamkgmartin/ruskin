# Contributing to Ruskin

Thank you for your interest in contributing to **Ruskin**!

## Development Setup

```bash
git clone https://github.com/williamkgmartin/ruskin.git
cd ruskin
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Running Tests & Lint

- **Lint** (run in CI):
  ```bash
  ruff check ruskin tests
  ```
- **CPU-only tests** (fast, run in CI):
  ```bash
  pytest -q -m "not gpu"
  ```
- **GPU tests** (requires NVIDIA Turing / Ampere / Ada / Hopper / Blackwell GPU, compute capability ≥ 7.5):
  ```bash
  pytest -q
  ```
- **Real Qwen4-35B-A3B parity tests** (optional, requires local GGUF):
  ```bash
  RUSKIN_QWEN4_GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf pytest tests/test_qwen4.py
  ```

## The Gate

**The gate** runs everything hosted CI cannot (it has no GPU): GPU tests, the kernel fuzzer and a real model. Run `quick` while working and `merge` before asking for a merge:
```bash
python scripts/gate.py quick
GATE_MODEL=/path/to/model.gguf python scripts/gate.py merge
```

## Bug Reports

Please run `ruskin doctor --model /path/to/your.gguf` and include the output in your issue.
