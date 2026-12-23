"""PLE table reads: every mode (row cache, no cache, RAM view, prefetch, next-step hint) returns the table's own rows."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ruskin import ggml
from ruskin.arch.qwen4 import PLETable, ple_hash_rows
from ruskin.trainer import _peek_step_batch, _select_step_batch

HEADS, VOCAB, K = 4, 5000, 128


@pytest.fixture()
def table(tmp_path):
    qtype = 2  # Q4_0
    rb = ggml.row_bytes(qtype, K)
    data = np.random.default_rng(0).integers(0, 256, (HEADS * VOCAB, rb), dtype=np.uint8)
    path, off = tmp_path / "t.bin", 4096 + 32
    path.write_bytes(b"\0" * off + data.tobytes())
    name = "per_layer_token_embd.weight"
    cfg = SimpleNamespace(ple_multipliers=(1000003, 7919, 104729), ple_head_vocab_sizes=(VOCAB,) * HEADS,
                          ple_head_offsets=tuple(VOCAB * h for h in range(HEADS)), ple_eos_token_id=1)
    g = SimpleNamespace(ref=lambda n: SimpleNamespace(qtype=qtype, k=K), config=cfg, tensor_path={name: str(path)},
                        tensors={name: SimpleNamespace(data_offset=off, data=data)}, raw_bytes=lambda r: data)
    return g, data


def _want(g, data, ids):
    c = g.config
    rows = ple_hash_rows(ids, c.ple_multipliers, c.ple_head_vocab_sizes, c.ple_head_offsets, c.ple_eos_token_id)
    return data[rows.numpy().reshape(-1)]


@pytest.mark.parametrize("mode", [dict(cache_mb=1), dict(cache_mb=0), dict(ram_resident=True)])
@pytest.mark.parametrize("hint", ["right", "wrong", "none"])
def test_rows_match_table(table, mode, hint):
    g, data = table
    t = PLETable(g, **mode)
    rng = torch.Generator().manual_seed(0)
    steps = [[torch.randint(2, 900, (3, 40), generator=rng) for _ in range(2)] for _ in range(4)]
    for s, micros in enumerate(steps):
        if hint != "none" and s + 1 < len(steps):
            src = steps[s + 1] if hint == "right" else steps[0]
            t.hint_next([row.tolist() for m in src for row in m])
        t.prefetch(micros)
        for ids in micros:
            raw, inv, shape = t._ready[id(ids)][1].result()
            assert np.array_equal(raw.numpy()[inv.numpy()], _want(g, data, ids)) and shape == (3, 40, HEADS)
        sub = micros[0][:2]  # a row subset, as the backward of a selected step looks up
        raw, inv, _ = t._gather(sub)
        assert np.array_equal(raw.numpy()[inv.numpy()], _want(g, data, sub))
    t.close()


@pytest.mark.parametrize("cap", [1 << 30, 200_000, 10])
def test_preloaded_rows_match_table(table, cap):
    """Preloaded rows, and lookups that are partly or wholly outside the preloaded set."""
    g, data = table
    t = PLETable(g, cache_mb=1)
    rng = torch.Generator().manual_seed(1)
    seqs = [torch.randint(2, 900, (int(n),), generator=rng) for n in torch.randint(1, 90, (40,), generator=rng)]
    t.preload([s.tolist() for s in seqs] + [[]], cap)
    t._preloader.join(20)
    assert (t._held is not None) == (cap > 10)
    if cap == 1 << 30:
        rows, held = t._held
        assert np.array_equal(held.numpy(), data[rows])
        t._pread_rows = None  # everything the sequences need is held: no disk read
    for s in seqs:
        raw, inv, _ = t._gather(s[None])
        assert np.array_equal(raw.numpy()[inv.numpy()], _want(g, data, s[None]))
    if cap != 1 << 30:
        other = torch.randint(900, 4000, (2, 30), generator=rng)
        raw, inv, _ = t._gather(other)
        assert np.array_equal(raw.numpy()[inv.numpy()], _want(g, data, other))
    t.close()


@pytest.mark.parametrize("max_tok", [0, 900])
def test_peek_matches_select_and_is_pure(max_tok):
    rng = random.Random(0)
    train = [([0] * rng.randint(20, 300), []) for _ in range(50)]
    order, pos, seen = list(range(50)), 0, 0
    random.seed(3)
    for _ in range(40):
        before = (list(order), random.getstate())
        guess = _peek_step_batch(train, order, pos, 7, max_tok)
        assert (order, random.getstate()) == before
        got, pos = _select_step_batch(train, order, pos, 7, max_tok)
        assert guess in ([], got)
        seen += bool(guess)
    assert seen > 25
