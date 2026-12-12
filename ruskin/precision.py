"""BF16 vs FP16-acc decision from measured optimization quality, not only speed.

FP16-acc (fp16 operands + fp16 accumulation) runs GEMMs ~1.7-1.9x faster on consumer GeForce GPUs, but it can
need more tokens than BF16/FP32-acc to reach the same loss. Two numbers decide which one reaches a given loss
first in wall-clock time:

* ``s``: FP16-acc throughput speedup over BF16 (hardware-dependent; from the planner's simulation / ``ruskin bench``).
* ``k``: how many times more tokens FP16-acc needs than BF16 to reach the same eval loss (model/data/preset-dependent,
  hardware-independent; measured once per model with ``ruskin precision-probe`` and cached).

FP16-acc wins iff ``s > k``. Ties go to BF16 (same loss from fewer examples; fp16 errors tend to grow over long
runs), so the rule is ``s > margin * k`` with ``margin`` = 1.1 by default (env ``RUSKIN_F16_MARGIN``). Without a
measured ``k`` the planner keeps BF16.

``k`` is read off two eval-loss curves fitted as ``loss = a - b * ln(tokens)`` and evaluated at the planned run's
token horizon (the gap between the curves can change with run length), clamped to ``k >= 1``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ._env import cache_dir, env_float

DEFAULT_MARGIN = 1.1


def f16_margin() -> float:
    return max(1.0, env_float("F16_MARGIN", DEFAULT_MARGIN))


def precision_cache_path() -> Path:
    return cache_dir() / "precision.json"


def probe_key(model_path: str | os.PathLike, preset: str) -> str:
    """Cache key: GGUF file name (shard 1) + preset (turbo/fast approximations change optimization dynamics)."""
    return f"{Path(model_path).name}|{preset}"


def save_probe(key: str, data: dict) -> None:
    p = precision_cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if p.exists():
        try:
            existing = json.loads(p.read_text())
        except ValueError:
            existing = {}
    existing[key] = data
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing, indent=2))
    os.replace(tmp, p)


def load_probe(key: str) -> dict | None:
    p = precision_cache_path()
    try:
        data = json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        return None
    entry = data.get(key) if isinstance(data, dict) else None
    return entry if isinstance(entry, dict) and "bf16" in entry and "f16" in entry else None


def eval_curve(log_path: str | os.PathLike) -> list[tuple[int, float]]:
    """(cumulative train tokens, eval_loss) points from a trainer log.jsonl, excluding the step-0 eval."""
    seen = 0
    tokens_at_step: dict[int, int] = {}
    evals: list[tuple[int, float]] = []
    for line in Path(log_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "eval_loss" in r:
            evals.append((int(r["step"]), float(r["eval_loss"])))
        elif "tokens" in r and "step" in r:
            seen += int(r["tokens"])
            tokens_at_step[int(r["step"])] = seen
    return [(tokens_at_step[s], loss) for s, loss in evals if s > 0 and s in tokens_at_step]


def fit_log_curve(points: list[tuple[int, float]]) -> dict:
    """Least-squares fit of ``loss = a - b * ln(tokens)``; returns {"a", "b", "n", "rmse"}."""
    pts = [(math.log(t), l) for t, l in points if t > 0 and math.isfinite(l)]
    if len(pts) < 2:
        raise ValueError(f"need >= 2 eval points after step 0 to fit a loss curve, got {len(pts)}")
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0:
        raise ValueError("eval points share one token count; cannot fit a loss curve")
    slope = sum((x - mx) * (y - my) for x, y in pts) / sxx
    a = my - slope * mx
    rmse = math.sqrt(sum((y - (a + slope * x)) ** 2 for x, y in pts) / n)
    return {"a": a, "b": -slope, "n": n, "rmse": rmse}


def k_at(bf16_fit: dict, f16_fit: dict, horizon_tokens: float) -> float:
    """Token multiplier FP16-acc needs to reach BF16's fitted loss at ``horizon_tokens``; >= 1, inf if never."""
    T = max(1.0, float(horizon_tokens))
    target = bf16_fit["a"] - bf16_fit["b"] * math.log(T)
    b2 = f16_fit["b"]
    if b2 <= 0:
        return 1.0 if f16_fit["a"] <= target else math.inf
    log_t2 = (f16_fit["a"] - target) / b2
    if log_t2 - math.log(T) > 50:
        return math.inf
    return max(1.0, math.exp(log_t2 - math.log(T)))


def choose_f16(speedup: float, probe: dict | None, horizon_tokens: float = 0.0, margin: float | None = None) -> tuple[bool, float | None]:
    """Return (use_f16, k). BF16 unless a measured k exists and ``speedup > margin * k``."""
    if probe is None:
        return False, None
    horizon = horizon_tokens if horizon_tokens > 0 else float(probe.get("horizon_tokens", 0) or 0)
    k = k_at(probe["bf16"], probe["f16"], horizon)
    m = f16_margin() if margin is None else margin
    return bool(math.isfinite(k) and speedup > m * k), k
