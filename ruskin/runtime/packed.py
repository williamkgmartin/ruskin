"""Padding-free training micro-batches: whole examples back to back in one [1, N] row.

The per-token parts of a layer (projections, hyper-connections, MoE) then see real tokens only, and the layer-major loop
needs no gather / scatter around its padding. ``Seqs`` travels on the ids tensor and tells the parts that mix tokens where
each example starts: GDN and its convolution take the boundaries, attention and the PLE convolution re-pad locally, in
the groups of similar length the examples were batched in.
"""
from __future__ import annotations

import torch

from ..data import Micro


class Seqs:
    def __init__(self, groups: list[list[int]]):
        """``groups``: example lengths, in token order, of each padded sub-batch."""
        self.groups = groups
        lens = [n for g in groups for n in g]
        self.n = sum(lens)
        self.cu_cpu = torch.tensor([0, *lens]).cumsum(0)
        self._dev: dict = {}

    @property
    def starts(self) -> torch.Tensor:
        return self.cu_cpu[:-1]

    def _on(self, device: torch.device) -> dict:
        d = self._dev.get(device)
        if d is None:
            fwd, back, o = [], [], 0
            for g in self.groups:
                n, T = torch.tensor(g), max(g)
                s = torch.tensor([0, *g]).cumsum(0)[:-1] + o
                t = torch.arange(T)[None, :]
                mask = t < n[:, None]
                # right padding repeats the example's last token: causal ops never look at it from a real position
                fwd.append((s[:, None] + torch.minimum(t, n[:, None] - 1)).to(device))
                back.append(mask.reshape(-1).nonzero()[:, 0].to(device))
                o += sum(g)
            counts = (self.cu_cpu.diff() + 63) // 64
            seg = torch.repeat_interleave(torch.arange(counts.numel()), counts)
            first = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
            chunks = torch.stack([seg, torch.arange(int(counts.sum())) - first[seg]], 1)
            d = self._dev[device] = {"cu": self.cu_cpu.to(device), "chunks": chunks.to(device), "fwd": fwd, "back": back}
        return d

    def fla(self, device: torch.device) -> dict:
        """Keyword arguments for fla's variable-length kernels (chunk size 64)."""
        d = self._on(device)
        return {"cu_seqlens": d["cu"], "cu_seqlens_cpu": self.cu_cpu, "chunk_indices": d["chunks"]}

    def padded(self, *xs: torch.Tensor):
        """Yield, per group, the [1, N, ...] tensors ``xs`` as right-padded [B, T, ...] batches."""
        for idx in self._on(xs[0].device)["fwd"]:
            yield [x[0].index_select(0, idx.reshape(-1)).view(*idx.shape, *x.shape[2:]) for x in xs]

    def unpad(self, ys: list[torch.Tensor]) -> torch.Tensor:
        """Inverse of ``padded`` for one tensor per group."""
        back = self._on(ys[0].device)["back"]
        return torch.cat([y.reshape(-1, *y.shape[2:]).index_select(0, i) for y, i in zip(ys, back)])[None]


def seqs_of(ids) -> Seqs | None:
    return getattr(ids, "_ruskin_seqs", None)


def pack_micros(micros: list[Micro], tokens_per_micro: int) -> list[Micro]:
    """Merge padded micro-batches into packed ones of at most ``tokens_per_micro`` real tokens (or one input micro)."""
    out, i = [], 0
    while i < len(micros):
        j, n = i, 0
        while j < len(micros) and (j == i or n + micros[j].n_tokens <= tokens_per_micro):
            n += micros[j].n_tokens
            j += 1
        ids, w = [], []
        for mb in micros[i:j]:
            for b, ln in enumerate(mb.lengths.tolist()):
                ids.append(mb.ids[b, :ln])
                wb = mb.weights[b, :ln].clone()
                wb[0] = 0.0  # nothing predicts an example's first token; in a packed row the previous example would
                w.append(wb)
        seqs = Seqs([mb.lengths.tolist() for mb in micros[i:j]])
        flat = torch.cat(ids)[None]
        flat._ruskin_seqs = seqs
        out.append(Micro(flat, torch.cat(w)[None], n, torch.tensor([n])))
        i = j
    return out
