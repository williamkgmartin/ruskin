"""Routed expert selection for sparse Expert LoRA, from a routing profile of the training data.

Rules, all matched to the same total adapter budget (``k`` experts per layer on average at ``rank``):
- ``top``: the ``k`` experts with the most routed (token, slot) pairs, in every layer.
- ``random``: ``k`` uniformly random experts per layer (control).
- ``esft-token`` / ``esft-gate``: ESFT (Wang et al., EMNLP 2024).
- ``uniform``: every expert, at the rank that spends the same budget (``k * rank / n_experts``, at least 1).
"""
from __future__ import annotations

import random

import torch


def _esft_layer(score: torch.Tensor, p: float) -> list[int]:
    total = score.sum()
    if total <= 0:
        return [0]
    share, order = (score / total).sort(descending=True)
    n = int((share.cumsum(0) < p).sum().item()) + 1
    return order[: min(n, score.numel())].tolist()


def select(counts: dict, gates: dict, rule: str, k: int, rank: int, seed: int = 0):
    """``counts`` / ``gates``: layer -> ``[n_experts]`` routed-pair counts / summed routing weights.
    Returns (layer -> experts, rank per expert)."""
    layers = sorted(counts)
    n_exp = counts[layers[0]].numel()
    k = min(k, n_exp)
    if rule == "top":
        return {l: counts[l].topk(k).indices.tolist() for l in layers}, rank
    if rule == "random":
        rng = random.Random(seed)
        return {l: sorted(rng.sample(range(n_exp), k)) for l in layers}, rank
    if rule == "uniform":
        return {l: list(range(n_exp)) for l in layers}, max(1, round(k * rank / n_exp))
    if rule in ("esft-token", "esft-gate"):
        src = counts if rule == "esft-token" else gates
        score = {l: src[l].double() for l in layers}
        target = k * len(layers)
        lo, hi = 0.0, 1.0
        for _ in range(50):
            p = (lo + hi) / 2
            if sum(len(_esft_layer(score[l], p)) for l in layers) < target:
                lo = p
            else:
                hi = p
        return {l: _esft_layer(score[l], hi) for l in layers}, rank
    raise ValueError(rule)


def share(counts: dict, chosen: dict) -> float:
    """Mean over layers of the routed-pair share the chosen experts carry."""
    return sum(counts[l][chosen[l]].sum().item() / max(1.0, counts[l].sum().item()) for l in counts) / max(1, len(counts))
