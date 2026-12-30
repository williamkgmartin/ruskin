"""The "split" expert tier: a fixed part of every layer on the GPU, the rest streamed from pinned RAM."""
import numpy as np
import pytest
import torch
from test_core import _write_merged_moe_gguf

from ruskin.parallel import SOLO
from ruskin.runtime.host_tier import HostTier
from ruskin.runtime.shared_pool import SharedExperts
from ruskin.runtime.streaming import StreamingExperts, split_host_slots, split_static


@pytest.mark.parametrize("slots", [100, 767, 768, 5440, 9000, 10239])
def test_split_fits_pool_and_host(slots):
    s = split_static(slots, 40, 256)
    assert 0 <= s <= 256
    if s:
        assert slots - 40 * s >= 3 * (256 - s)
        assert split_host_slots(slots, 40, 256) == 40 * (256 - s) + 128


@pytest.mark.gpu
def test_split_streams_right_bytes_and_stops_reading_disk(tmp_path):
    L, E, n = 8, 16, 88
    g = _write_merged_moe_gguf(tmp_path / "split.gguf", L, E, seed=7)
    s = split_static(n, L, E)
    assert 0 < s < E
    host = HostTier(g, list(range(L)), n_slots=split_host_slots(n, L, E), threads=2)
    se = StreamingExperts(g, list(range(L)), n_slots=n, host=host, split=True)
    try:
        reads, h2d = [], []
        for _ in range(4):
            host.stats.reset()
            se.stats.reset()
            order = [*range(L), *reversed(range(L))]
            for i, (l, nxt) in enumerate(zip(order, [*order[1:], None])):
                se.prepare(l, range(E))
                if nxt is not None:
                    se.prefetch(nxt, range(E), reserve=E)
                    if i + 2 < len(order):
                        se.prefetch_host(order[i + 2], range(E))
                for part in (range(0, E, 2), range(1, E, 2)):
                    slots = se.acquire_many(l, list(part))
                    for e, slot in zip(part, slots):
                        for proj, (off, nb, *_) in zip(("gate", "up", "down"), se.layout[l]):
                            ref = torch.from_numpy(np.array(g.expert_slices(l, proj)[0][e], copy=True)).cuda()
                            assert torch.equal(se.pool[slot, off:off + nb], ref), (l, e, proj)
                    se.release_many(l, list(part), slots)
            torch.cuda.synchronize()
            reads.append(host.stats.reads)
            h2d.append(se.stats.bytes_h2d)
        assert reads[-2:] == [0, 0], reads
        assert all(k in se.lru for k in se.static) and not any(k in se.cold for k in se.static)
        assert h2d[-1] <= 2 * L * (E - s) * se.slot_bytes
    finally:
        se.close()


@pytest.mark.gpu
def test_unused_prefetches_do_not_shrink_the_window(tmp_path):
    """Forward prefetches are predictions. Experts no token routed to must not hold on to the prefetch budget."""
    L, E, n = 12, 32, 150
    g = _write_merged_moe_gguf(tmp_path / "hint.gguf", L, E, seed=9)
    host = HostTier(g, list(range(L)), n_slots=split_host_slots(n, L, E), threads=2)
    se = StreamingExperts(g, list(range(L)), n_slots=n, host=host, split=True)
    s = se.static_per_layer
    assert 0 < s < E - 4
    try:
        for step in range(3):
            se.stats.reset()
            for l in range(L):
                if l + 1 < L:
                    se.prefetch(l + 1, range(E), reserve=E)
                used = [e for e in range(E) if e != s + (l + step) % (E - s)]  # one streamed expert goes unused
                se.prepare(l, used)
                for part in (used[::2], used[1::2]):
                    se.release_many(l, part, se.acquire_many(l, part))
                se.retire(l)
        assert se.stats.per_layer[0][1] <= E - s
        assert sum(se.stats.per_layer[l][1] for l in range(1, L)) == 0, dict(se.stats.per_layer)
    finally:
        se.close()


@pytest.mark.gpu
def test_shared_pool_streams_right_bytes(tmp_path):
    """The split tier of a multi-GPU run: static experts loaded at the start, the rest streamed from the shared pool."""
    L, E, n = 8, 16, 88
    g = _write_merged_moe_gguf(tmp_path / "shared.gguf", L, E, seed=11)
    s = split_static(n, L, E)
    pool = SharedExperts(g, list(range(L)), s - 1, SOLO, threads=2)  # as if another GPU had room for one expert less
    se = StreamingExperts(g, list(range(L)), n_slots=n, shared=pool)
    try:
        for _ in range(2):
            se.stats.reset()
            for l in [*range(L), *reversed(range(L))]:
                se.prepare(l, range(E))
                for part in (range(0, E, 2), range(1, E, 2)):
                    slots = se.acquire_many(l, list(part))
                    for e, slot in zip(part, slots):
                        for proj, (off, nb, *_) in zip(("gate", "up", "down"), se.layout[l]):
                            ref = torch.from_numpy(np.array(g.expert_slices(l, proj)[0][e], copy=True)).cuda()
                            assert torch.equal(se.pool[slot, off:off + nb], ref), (l, e, proj)
                    se.release_many(l, list(part), slots)
        torch.cuda.synchronize()
        assert all(k in se.lru for k in se.static) and len(se.static) == s * L
        assert 0 < se.stats.bytes_h2d <= 2 * L * (E - s) * se.slot_bytes  # static experts never cross PCIe again
    finally:
        se.close()
