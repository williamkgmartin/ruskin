"""ruskin: low-VRAM MoE QLoRA fine-tuning straight from GGUF files."""
from __future__ import annotations

import os

# Silence Triton 3.9+ FP-fusion default transition warning unless caller sets it explicitly.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

__version__ = "0.2.0"
