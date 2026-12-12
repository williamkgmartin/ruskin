"""PinnedArena: activations that outgrow the arena must not stay pinned twice (arena + PyTorch's host cache)."""
from __future__ import annotations

import pytest
import torch

from ruskin.runtime.pinned import PinnedArena

pytestmark = pytest.mark.gpu


def _rss_shmem() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("RssShmem:"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_overflow_is_released_when_the_arena_grows():
    torch.cuda.init()
    arena = PinnedArena()
    arena.reserve(1 << 20)
    n = 256 << 20
    before = _rss_shmem()
    t = arena.empty((n,), torch.uint8)  # past the arena: PyTorch's pinned allocator (cudaHostAlloc, shmem)
    t.fill_(1)
    assert arena.overflowed == n and _rss_shmem() - before >= n
    del t  # the step ends: the block goes back to PyTorch's host cache, still pinned
    arena.reset()  # next step: the arena grows to cover it, and the cached block is freed
    assert arena.cap >= n and arena.overflows == 1 and arena.overflowed == 0
    assert _rss_shmem() - before < n // 4
    t = arena.empty((n,), torch.uint8)
    assert t.data_ptr() == arena.buf.data_ptr() and arena.overflowed == 0  # the next step fits
