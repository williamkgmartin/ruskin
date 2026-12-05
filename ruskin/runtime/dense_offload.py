"""Per-layer streaming of frozen non-expert weights from pinned host RAM."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..arch.layers import QWeight
from .pinned import pinned_bytes


def _frozen_slots(layer: nn.Module):
    out = []
    for mod in layer.modules():
        for name, buf in mod.named_buffers(recurse=False):
            if buf is not None:
                out.append((mod, name, buf))
        qw = getattr(mod, "qw", None)
        if isinstance(qw, QWeight):
            out.append((qw, "raw", qw.raw))
    return out


class DenseOffload:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.host: dict[int, list] = {}
        self.bufs: dict[int, torch.Tensor] = {}
        self.gpu: dict[int, list] = {}
        self.events: dict[int, torch.cuda.Event] = {}
        self.stream = torch.cuda.Stream(self.device)
        self.bytes_h2d = 0

    def offload(self, i: int, layer: nn.Module) -> None:
        frozen = _frozen_slots(layer)
        sizes = [t.numel() * t.element_size() for _, _, t in frozen]
        offs, n = [], 0
        for sz in sizes:
            offs.append(n)
            n += -(-sz // 256) * 256
        buf = pinned_bytes(n)
        slots = []
        for (owner, attr, t), off, sz in zip(frozen, offs, sizes):
            h = buf[off:off + sz].view(t.dtype).view(t.shape)
            h.copy_(t)
            self._set(owner, attr, h)
            slots.append((owner, attr, h))
        self.host[i] = slots
        self.bufs[i] = buf

    @staticmethod
    def _set(owner, attr, t):
        if isinstance(owner, nn.Module) and attr in owner._buffers:
            owner._buffers[attr] = t
        else:
            setattr(owner, attr, t)

    @property
    def host_bytes(self) -> int:
        return sum(h.numel() * h.element_size() for s in self.host.values() for _, _, h in s)

    def fetch(self, i: int) -> None:
        if i in self.gpu or i not in self.host:
            return
        compute = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(compute)
        with torch.cuda.stream(self.stream):
            ts = [h.to(self.device, non_blocking=True) for _, _, h in self.host[i]]
            ev = torch.cuda.Event()
            ev.record(self.stream)
        for t in ts:
            t.record_stream(compute)
        self.gpu[i], self.events[i] = ts, ev
        self.bytes_h2d += sum(t.numel() * t.element_size() for t in ts)

    def ensure(self, i: int) -> None:
        if i not in self.host:
            return
        self.fetch(i)
        ev = self.events.get(i)
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)
            self.events[i] = None
            for (owner, attr, _), t in zip(self.host[i], self.gpu[i]):
                self._set(owner, attr, t)

    def release(self, i: int) -> None:
        if i not in self.gpu:
            return
        for owner, attr, h in self.host[i]:
            self._set(owner, attr, h)
        del self.gpu[i]
        self.events.pop(i, None)
