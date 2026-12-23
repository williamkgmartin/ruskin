"""The planner's drive speed comes from the model's own file, read the way HostTier reads it."""
from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import pytest

from ruskin import disk_probe as D
from ruskin.runtime.host_tier import expert_sources

E, L, PER = 32, 4, 70_000


class FakeGGUF:
    """Four layers of three expert tensors in one file, at offsets that are not 4 KiB aligned."""

    def __init__(self, path, merged=False):
        self.config = SimpleNamespace(n_layers=L, n_experts=E)
        self.shards = [str(path)]
        self.tensors, self.tensor_path, off = {}, {}, 1234
        for l in range(L):
            for p in (("gate_up", "down") if merged else ("gate", "up", "down")):
                n = PER * E * (2 if p == "gate_up" else 1)
                name = f"blk.{l}.ffn_{p}_exps.weight"
                self.tensors[name] = SimpleNamespace(name=name, n_bytes=n, shape=(1, 1, E), data_offset=off)
                self.tensor_path[name] = str(path)
                off += n + 96
        path.write_bytes(np.random.default_rng(0).integers(0, 256, off, dtype=np.uint8).tobytes())

    def has(self, base):
        return f"{base}.weight" in self.tensors


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSKIN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(D, "MIN_EXPERT_BYTES", 1 << 20)
    monkeypatch.setattr(D, "READ_S", 0.02)
    monkeypatch.setattr(D, "MIN_BYTES", 1 << 20)
    return tmp_path


@pytest.mark.parametrize("merged", [False, True])
def test_sources_point_at_each_expert(tmp_path, merged):
    g = FakeGGUF(tmp_path / "m.gguf", merged)
    src = expert_sources(g, range(L), {g.shards[0]: 7})
    spans = sorted((base + e * stride, per) for _, base, stride, per in src.values() for e in range(E))
    assert len(src) == 3 * L and all(per == PER for _, per in spans)
    assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))  # no overlap: every slice is its own bytes
    t = g.tensors["blk.2.ffn_down_exps.weight"]
    assert src[2, "down"] == (7, t.data_offset, PER, PER)


def test_reader_returns_the_bytes_of_the_file(tmp_path):
    g = FakeGGUF(tmp_path / "m.gguf")
    raw = (tmp_path / "m.gguf").read_bytes()
    fd = os.open(g.shards[0], os.O_RDONLY)
    rd = D._Reader([fd])
    try:
        rd.alloc(1 << 20)
        ops = [(fd, 4096, 8192, 8192), (fd, 409600, 4096, 100)]
        assert rd.run(ops) >= 8192 + 100
        assert rd.buf[:8192] == raw[4096:12288] and rd.buf[8192:8292] == raw[409600:409700]
    finally:
        rd.close()
        os.close(fd)


def test_measured_once_per_file_and_again_on_request_or_change(env, monkeypatch):
    g = FakeGGUF(env / "m.gguf")
    calls = []
    real = D.measure
    monkeypatch.setattr(D, "measure", lambda *a: calls.append(1) or dataclasses.replace(real(*a), busy=False))
    first = D.disk_rate(g)
    assert first.gbs > 0 and first.backend
    assert D.disk_rate(g) == first and len(calls) == 1
    D.disk_rate(g, refresh=True)
    assert len(calls) == 2
    os.utime(g.shards[0], ns=(1, 1))
    D.disk_rate(g)
    assert len(calls) == 3


def test_busy_drive_is_reported_and_not_remembered(env, monkeypatch, capsys):
    g = FakeGGUF(env / "m.gguf")
    monkeypatch.setattr(D, "measure", lambda *a: D.DiskRate(0.3, 0, "io_uring", True, busy=True))
    assert D.disk_rate(g).gbs == 0.3
    assert "busy" in capsys.readouterr().err
    monkeypatch.setattr(D, "measure", lambda *a: D.DiskRate(6.0, 0, "io_uring", True))
    assert D.disk_rate(g).gbs == 6.0


def test_planning_goes_on_without_a_measurement(env, monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class HW:
        disk_gbs: float = 1.5
        disk_iops: float = 0.0
        disk_odirect_ok: bool = True
        disk_measured: bool = False

    g = FakeGGUF(env / "m.gguf")

    def boom(*a):
        raise OSError("no such device")
    monkeypatch.setattr(D, "measure", boom)
    assert D.with_model_disk(HW(), g) == HW()
    assert D.with_model_disk(HW(), SimpleNamespace(tensors={}, config=g.config)) == HW()  # dense model
    monkeypatch.setattr(D, "measure", lambda *a: D.DiskRate(6.5, 9e5, "io_uring", True))
    assert D.with_model_disk(HW(), g) == HW(6.5, 9e5, True, True)
    monkeypatch.setenv("RUSKIN_DISK_PROBE", "0")
    assert D.with_model_disk(HW(), g) == HW()
