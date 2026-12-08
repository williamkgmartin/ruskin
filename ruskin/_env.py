"""Environment and cache-directory helpers for ``ruskin`` (reads ``RUSKIN_<NAME>``)."""
from __future__ import annotations

import os
from pathlib import Path


def env_str(name: str, default: str = "") -> str:
    val = os.environ.get(f"RUSKIN_{name}")
    return val if val is not None else default


def env_int(name: str, default: int) -> int:
    raw = env_str(name, "").strip()
    return int(raw) if raw else default


def env_bool(name: str, default: bool) -> bool:
    raw = env_str(name, "").strip()
    return bool(int(raw)) if raw else default


def env_float(name: str, default: float) -> float:
    raw = env_str(name, "").strip()
    return float(raw) if raw else default


def cache_dir() -> Path:
    """Return the writable cache directory for ruskin, respecting ``RUSKIN_CACHE_DIR`` and ``XDG_CACHE_HOME``."""
    override = env_str("CACHE_DIR", "")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "ruskin"


def read_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    """Return ``(limit_bytes, current_bytes)`` from cgroup v2 or v1, or ``(None, None)`` if unlimited/unavailable."""
    for lim_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            with open(lim_p) as f:
                raw = f.read().strip()
            if raw.isdigit():
                limit = int(raw)
                if 0 < limit < (1 << 50):
                    cur = None
                    try:
                        with open(cur_p) as cf:
                            c_raw = cf.read().strip()
                        if c_raw.isdigit():
                            cur = int(c_raw)
                    except OSError:
                        pass
                    return limit, cur
        except OSError:
            pass
    return None, None
