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


def _read_cgroup_pair(lim_p: str | Path, cur_p: str | Path) -> tuple[int, int | None] | None:
    try:
        raw = Path(lim_p).read_text().strip()
    except OSError:
        return None
    if not raw.isdigit():
        return None
    limit = int(raw)
    if not (0 < limit < (1 << 50)):
        return None
    cur = None
    try:
        c_raw = Path(cur_p).read_text().strip()
        if c_raw.isdigit():
            cur = int(c_raw)
    except OSError:
        pass
    if cur is not None:
        # The kernel charges cached file pages too, and frees them when memory is needed: a model file just downloaded or
        # read must not count as used. v1's counters for a whole subtree have the prefix "total_".
        try:
            stat = dict(ln.split(None, 1) for ln in (Path(cur_p).parent / "memory.stat").read_text().splitlines() if " " in ln)
            pre = "total_" if "total_active_file" in stat else ""
            cur = max(0, cur - int(stat.get(f"{pre}active_file", 0)) - int(stat.get(f"{pre}inactive_file", 0)))
        except (OSError, ValueError):
            pass
    return limit, cur


def read_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    """Return ``(limit_bytes, used_bytes)`` from cgroup v2 or v1, or ``(None, None)`` if unlimited/unavailable.
    ``used_bytes`` leaves out the file cache, like ``psutil``'s ``available`` does.

    Walks the process's actual cgroup hierarchy from ``/proc/self/cgroup`` up to the cgroup root so both
    namespaced containers (Docker/Kubernetes) and host-level systemd scopes (``systemd-run --user --scope
    -p MemoryMax=...``) are respected, returning the tightest active limit.
    """
    best_lim: int | None = None
    best_cur: int | None = None

    def _consider(pair: tuple[int, int | None] | None) -> None:
        nonlocal best_lim, best_cur
        if pair is None:
            return
        lim, cur = pair
        if best_lim is None or lim < best_lim:
            best_lim, best_cur = lim, cur

    # 1. Walk this process's own cgroup paths from /proc/self/cgroup (v2 unified & v1 memory controller)
    try:
        cg_text = Path("/proc/self/cgroup").read_text()
    except OSError:
        cg_text = ""

    v2_root = Path("/sys/fs/cgroup")
    v1_root = Path("/sys/fs/cgroup/memory")
    for line in cg_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel_raw = parts
        rel = rel_raw.lstrip("/")
        if controllers == "":
            cur_dir = (v2_root / rel) if rel else v2_root
            while True:
                _consider(_read_cgroup_pair(cur_dir / "memory.max", cur_dir / "memory.current"))
                if cur_dir == v2_root or cur_dir.parent == cur_dir:
                    break
                cur_dir = cur_dir.parent
        elif "memory" in controllers.split(","):
            cur_dir = (v1_root / rel) if rel else v1_root
            while True:
                _consider(_read_cgroup_pair(cur_dir / "memory.limit_in_bytes", cur_dir / "memory.usage_in_bytes"))
                if cur_dir == v1_root or cur_dir.parent == cur_dir:
                    break
                cur_dir = cur_dir.parent

    # 2. Direct root fallback (e.g., cgroup-namespaced Docker containers where /proc/self/cgroup shows host path)
    _consider(_read_cgroup_pair("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"))
    _consider(_read_cgroup_pair("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    return best_lim, best_cur


def resolve_preset(preset: str) -> str:
    """``standard`` was called ``exact`` in 0.1.0; old commands and saved runs keep working."""
    return "standard" if preset == "exact" else preset
