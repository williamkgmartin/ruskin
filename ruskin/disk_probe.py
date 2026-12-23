"""Read speed of the drive a model lives on, measured on the model file itself with the engine's own access pattern.

NVMe plans live or die by this number, and drives differ by more than 5x. A temp file cannot provide it: freshly written
blocks sit in the drive's SLC/DRAM cache, and the working directory may be on another drive than the model. So this reads
expert slices from the GGUF exactly as ``HostTier`` does (same offsets, batch size, queue depth and io_uring/pread
backend, a random part of each layer's experts, O_DIRECT so the page cache is neither used nor disturbed), for a couple of
seconds, once per file. The result is cached in ``disk.json``; ``ruskin bench --disk-file <gguf>`` measures again.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import mmap
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ._env import cache_dir, env_bool

PROBE_VERSION = 1
GiB = 1 << 30
READ_S = 1.5  # keep reading at least this long, so a fast drive's rate is not a few milliseconds of luck...
MIN_BYTES = 1 << 30  # ...and at least this much...
MAX_S = 5.0  # ...but stop here on a slow drive
RAND_S = 0.5
MISS_FRACTION = 0.6  # share of a layer's experts one pass reads (as in a Qwen4 `standard` run with a 4 GiB host cache)
MIN_EXPERT_BYTES = 256 << 20  # smaller models have nothing worth streaming


@dataclass(frozen=True)
class DiskRate:
    gbs: float  # GiB/s of expert reads
    iops: float  # scattered 4 KiB reads/s (0 when the model has no PLE table)
    backend: str
    odirect_ok: bool
    busy: bool = False  # another process used the drive during the probe: a lower bound, not cached


def _cache_path() -> Path:
    return cache_dir() / "disk.json"


def _file_key(path: str) -> str:
    st = os.stat(path)
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"


def _load(key: str) -> DiskRate | None:
    try:
        d = json.loads(_cache_path().read_text())[key]
        if d.pop("version") == PROBE_VERSION:
            return DiskRate(**d)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _save(key: str, rate: DiskRate) -> None:
    p = _cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data[key] = {"version": PROBE_VERSION, **asdict(rate)}
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, p)
    except OSError:
        pass


def _dev_bytes(path: str) -> int | None:
    """Bytes the file's block device has transferred so far (None when it is not a plain block device)."""
    try:
        dev = os.stat(path).st_dev
        f = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat").read_text().split()
        return (int(f[2]) + int(f[6])) * 512
    except (OSError, ValueError, IndexError):
        return None


class _Reader:
    """The two batch backends of ``HostTier``, reading into one reusable page-aligned buffer."""

    def __init__(self, fds: list[int]):
        from .runtime.host_tier import HOST_QD, _io_lib
        self.lib = _io_lib()
        self.qd = max(1, min(HOST_QD, 256))
        err = ctypes.c_int(0)
        self.ring = self.pool = self.buf = None
        if all(self.lib.ruskin_io_fd_prefer_uring(fd) for fd in fds):
            self.ring = self.lib.ruskin_io_create(max(64, self.qd * 2), ctypes.byref(err))
        if not self.ring:
            self.pool = self.lib.ruskin_pread_create(8, ctypes.byref(err))
            if not self.pool:
                raise OSError(err.value, "no native read backend")
        self.backend = "io_uring" if self.ring else "pread8"

    def alloc(self, nbytes: int) -> None:
        self.buf = mmap.mmap(-1, nbytes)
        a = np.frombuffer(self.buf, np.uint8)
        a[::4096] = 1  # fault the pages in before the clock runs
        self.addr = a.ctypes.data

    def run(self, ops: list[tuple[int, int, int, int]]) -> int:
        """``ops``: (fd, aligned offset, aligned length, bytes needed), offset-sorted."""
        fds = np.array([o[0] for o in ops], np.int32)
        offs = np.array([o[1] for o in ops], np.uint64)
        lens = np.array([o[2] for o in ops], np.uint32)
        need = np.array([o[3] for o in ops], np.uint32)
        addrs = np.concatenate([[0], np.cumsum(lens[:-1], dtype=np.uint64)]).astype(np.uint64) + np.uint64(self.addr)
        out = ctypes.c_uint64(0)

        def p(a, t):
            return a.ctypes.data_as(ctypes.POINTER(t))
        args = (p(fds, ctypes.c_int32), p(offs, ctypes.c_uint64), p(addrs, ctypes.c_uint64), p(lens, ctypes.c_uint32),
                p(need, ctypes.c_uint32), len(ops))
        if self.ring:
            rc = self.lib.ruskin_io_run_batch(self.ring, *args, self.qd, ctypes.byref(out))
        else:
            rc = self.lib.ruskin_pread_run_batch(self.pool, *args, ctypes.byref(out))
        if rc:
            raise OSError(abs(rc), f"disk read failed: {os.strerror(abs(rc))}")
        return int(out.value)

    def close(self) -> None:
        if self.ring:
            self.lib.ruskin_io_destroy(self.ring)
        if self.pool:
            self.lib.ruskin_pread_destroy(self.pool)
        self.ring = self.pool = None


def _timed(rd: _Reader, batches, min_s: float, min_bytes: int, max_s: float) -> tuple[float, int, int]:
    """(seconds, bytes, operations) over the batches, not counting the first one (it wakes an idle drive)."""
    t0 = t1 = time.perf_counter()
    tot = n = 0
    for i, ops in enumerate(batches):
        t = time.perf_counter()
        got = rd.run(ops)
        t1 = time.perf_counter()
        if i == 0 and t1 - t0 < max_s:
            t0, first = t1, (t1 - t, got, len(ops))
            continue
        tot, n = tot + got, n + len(ops)
        if (t1 - t0 >= min_s and tot >= min_bytes) or t1 - t0 >= max_s:
            break
    return (t1 - t0, tot, n) if tot else first


def measure(g, layers=None) -> DiskRate | None:
    """Time expert reads (and PLE-style scattered reads) on ``g``'s files. None when it has no experts to stream."""
    from .runtime.host_tier import ALIGN, HOST_WINDOW, _open_direct, expert_sources
    layers = list(range(g.config.n_layers)) if layers is None else list(layers)
    E = int(getattr(g.config, "n_experts", 0) or 0)
    layers = [l for l in layers if E and (g.has(f"blk.{l}.ffn_gate_up_exps") or g.has(f"blk.{l}.ffn_gate_exps"))]
    if not layers:
        return None
    fds: dict[str, int] = {}
    rd = None
    try:
        for path in g.shards:
            fds[path] = _open_direct(path)
        src = expert_sources(g, layers, fds)
        if sum(s[3] for s in src.values()) * E < MIN_EXPERT_BYTES:
            return None
        paths = {fd: path for path, fd in fds.items()}
        used = sorted({s[0] for s in src.values()})
        direct = getattr(os, "O_DIRECT", 0)
        odirect = bool(direct) and all(fcntl.fcntl(fd, fcntl.F_GETFL) & direct for fd in used)
        rng = random.Random(time.time_ns())  # other places every time: a drive's own cache may still hold the last ones

        def op(fd, off, n):
            a0 = off - off % ALIGN
            return fd, a0, -(-(off + n) // ALIGN) * ALIGN - a0, off - a0 + n

        def expert_batches():
            order = list(layers)
            rng.shuffle(order)
            for l in order:
                ex = sorted(rng.sample(range(E), max(1, int(E * MISS_FRACTION))))
                for i in range(0, len(ex), max(1, HOST_WINDOW)):
                    ops = sorted(op(src[l, p][0], src[l, p][1] + e * src[l, p][2], src[l, p][3])
                                 for e in ex[i:i + max(1, HOST_WINDOW)] for p in ("gate", "up", "down"))
                    if not odirect:  # buffered: at least do not time the page cache
                        for fd, a0, n, _ in ops:
                            os.posix_fadvise(fd, a0, n, os.POSIX_FADV_DONTNEED)
                    yield ops

        rd = _Reader(used)
        per = max(s[3] for s in src.values()) + 2 * ALIGN
        rd.alloc(3 * max(1, HOST_WINDOW) * per)
        before = {p: _dev_bytes(p) for p in {paths[fd] for fd in used}}
        dt, tot, _ = _timed(rd, expert_batches(), READ_S, MIN_BYTES, MAX_S)
        after = {p: _dev_bytes(p) for p in before}
        gbs = tot / GiB / max(dt, 1e-9)
        # Foreign traffic: what the devices moved beyond our reads (the untimed first batch is within the tolerance)
        devs = {os.stat(p).st_dev: after[p] - before[p] for p in before if before[p] is not None and after[p] is not None}
        busy = odirect and bool(devs) and sum(devs.values()) > 1.25 * tot + (256 << 20)

        iops = 0.0
        t = g.tensors.get("per_layer_token_embd.weight") if hasattr(g, "tensors") else None
        if t is not None and int(t.n_bytes) >= (1 << 30):
            fd, base, n = fds[g.tensor_path[t.name]], int(t.data_offset), int(t.n_bytes) // ALIGN - 1

            def rand_batches():
                while True:
                    yield sorted(op(fd, base + rng.randrange(n) * ALIGN, 1) for _ in range(4096))
            if rd.buf is None or len(rd.buf) < 4096 * ALIGN:
                rd.alloc(4096 * ALIGN)
            dt, _, k = _timed(rd, rand_batches(), RAND_S, 0, 2.0)
            iops = k / max(dt, 1e-9)
        return DiskRate(round(gbs, 3), round(iops), rd.backend + ("" if odirect else "+buffered"), odirect, busy)
    finally:
        if rd is not None:
            rd.close()
        for fd in fds.values():
            os.close(fd)


def disk_rate(g, layers=None, *, refresh: bool = False) -> DiskRate | None:
    """Cached :func:`measure`. None when there is nothing to stream, it is disabled, or the drive could not be probed."""
    if not env_bool("DISK_PROBE", True):
        return None
    try:
        names = [n for n in g.tensors if "_exps.weight" in n]
        if not names:
            return None
        key = _file_key(g.tensor_path[names[0]])
        if not refresh and (hit := _load(key)) is not None:
            return hit
        from ._ui import clear_status, print_status
        print_status("Measuring the read speed of the model's drive (a few seconds, once per model)...")
        try:
            rate = measure(g, layers)
        finally:
            clear_status()
        if rate is not None and rate.busy:
            print(f"[ruskin] The model's drive was busy while it was measured ({rate.gbs:.2f} GiB/s); measuring again on the next "
                  "run. If the plan looks off, run `ruskin bench --disk-file <gguf>` with the drive idle.", file=sys.stderr)
        elif rate is not None:
            _save(key, rate)
        return rate
    except (OSError, ValueError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
        print(f"[ruskin] Could not measure the model's drive ({exc}); planning with the default read speed.", file=sys.stderr)
        return None


def with_model_disk(hw, g, layers=None):
    """``hw`` with the read speed of the drive that holds ``g``, in place of the per-GPU ``ruskin bench`` figure."""
    r = disk_rate(g, layers)
    if r is None:
        return hw
    return replace(hw, disk_gbs=max(0.01, r.gbs), disk_iops=r.iops, disk_odirect_ok=r.odirect_ok, disk_measured=True)
