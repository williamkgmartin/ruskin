"""Cheap always-on correctness guards for the training step, checked once per step (one host sync).

Kernels record conditions on the GPU (``flag``) without syncing; ``check`` reads them all at once and raises with the
names of the guards that tripped. ``RUSKIN_GUARDS=0`` turns recording off.

``RUSKIN_POISON=1`` (debug): memory that is handed back for reuse (expert pool slots being refilled, the activation
arena at reset) is first filled with 0xFF bytes, which decode as NaN in bf16/fp16/fp32 and as NaN scales in ggml
block formats, so a read after release shows up as NaN instead of plausible stale numbers.
"""
from __future__ import annotations

import torch

from ._env import env_bool

ENABLED = env_bool("GUARDS", True)
POISON = env_bool("POISON", False)

_flags: dict[str, torch.Tensor] = {}


class GuardError(RuntimeError):
    pass


def flag(name: str, bad: torch.Tensor) -> None:
    """Record ``bad`` (a bool tensor, any shape: tripped if any element is True) under ``name``. No host sync."""
    if not ENABLED:
        return
    b = bad.any() if bad.numel() != 1 else bad.reshape(())
    prev = _flags.get(name)
    _flags[name] = b if prev is None else prev | b


def nonfinite(name: str, t: torch.Tensor | None) -> None:
    nonfinite_many(name, (t,))


def nonfinite_many(name: str, ts) -> None:
    """``nonfinite`` over a list of tensors with one kernel per tensor instead of six (the inf-norm propagates NaN)."""
    if not ENABLED:
        return
    groups: dict = {}
    for t in ts:
        if t is not None and t.numel():
            groups.setdefault((t.device, t.dtype), []).append(t)
    for g in groups.values():
        flag(name, ~torch.isfinite(torch.stack(torch._foreach_norm(g, float("inf")))))


def check() -> None:
    """One sync: raise GuardError listing every guard that tripped since the last check; clears them."""
    if not _flags:
        return
    names = list(_flags)
    dev = next((_flags[n].device for n in names if _flags[n].is_cuda), torch.device("cpu"))
    vals = torch.stack([_flags[n].to(dev) for n in names]).cpu().tolist()
    _flags.clear()
    bad = [n for n, v in zip(names, vals) if v]
    if bad:
        raise GuardError("training-step guards tripped: " + ", ".join(bad))


def reset() -> None:
    _flags.clear()


def poison_(t: torch.Tensor) -> None:
    """Fill ``t``'s bytes with 0xFF (NaN in every float format we use)."""
    t.view(torch.uint8).fill_(0xFF) if t.dtype != torch.uint8 else t.fill_(0xFF)
