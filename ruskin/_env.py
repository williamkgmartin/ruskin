"""Environment helpers for ``ruskin`` (reads ``RUSKIN_<NAME>``, falling back to legacy ``ECL_<NAME>``)."""
from __future__ import annotations

import os


def env_str(name: str, default: str = "") -> str:
    val = os.environ.get(f"RUSKIN_{name}")
    if val is not None:
        return val
    legacy = os.environ.get(f"ECL_{name}")
    return legacy if legacy is not None else default


def env_int(name: str, default: int) -> int:
    return int(env_str(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    return bool(env_int(name, 1 if default else 0))


def env_float(name: str, default: float) -> float:
    return float(env_str(name, str(default)))
