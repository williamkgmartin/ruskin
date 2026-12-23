"""RAM tier for routed experts that do not fit in RAM: O_DIRECT reads from the GGUF into a pinned host pool.

disk --(io_uring or pthread pread, offset-sorted, O_DIRECT)--> pinned host slot --(copy stream)--> GPU slot

Supports both separate ``ffn_{gate,up,down}_exps`` tensors (Qwen) and merged ``ffn_gate_up_exps`` + ``ffn_down_exps``
tensors (Inkling 2 Mini). Automatically falls back to the persistent pthread pread pool when ``io_uring`` is
unavailable or blocked by container seccomp policies.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import os
import subprocess
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .._env import cache_dir, env_bool, env_int
from ..gguf_file import GGUFModel
from .pinned import pinned_bytes

ALIGN = 4096
HOST_SEQ = env_bool("HOST_SEQ", True)
HOST_QD = env_int("HOST_QD", 64)
HOST_WINDOW = env_int("HOST_WINDOW", 64)


def _io_lib():
    """ruskin/csrc/_io.c built once into cache_dir() (gcc), loaded with ctypes."""
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "csrc", "_io.c")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    out = str(cache_dir() / f"_io_{tag}.so")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            subprocess.run(["gcc", "-O2", "-pthread", "-shared", "-fPIC", "-o", tmp, src], check=True)
            os.replace(tmp, out)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    lib = ctypes.CDLL(out)
    lib.ruskin_io_fd_prefer_uring.argtypes = [ctypes.c_int]
    lib.ruskin_io_fd_prefer_uring.restype = ctypes.c_int
    lib.ruskin_io_create.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]
    lib.ruskin_io_create.restype = ctypes.c_void_p
    lib.ruskin_io_destroy.argtypes = [ctypes.c_void_p]
    lib.ruskin_io_destroy.restype = None
    lib.ruskin_io_run_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ruskin_io_run_batch.restype = ctypes.c_int
    lib.ruskin_pread_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.ruskin_pread_create.restype = ctypes.c_void_p
    lib.ruskin_pread_destroy.argtypes = [ctypes.c_void_p]
    lib.ruskin_pread_destroy.restype = None
    lib.ruskin_pread_run_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ruskin_pread_run_batch.restype = ctypes.c_int
    return lib


@dataclass
class HostStats:
    hits: int = 0
    misses: int = 0
    disk_bytes: int = 0
    read_s: float = 0.0
    wait_s: float = 0.0
    prefetched: int = 0
    # Eviction/churn diagnostics (per step; reset with the rest).
    reads: int = 0            # experts read from disk
    rereads: int = 0          # ...of which were read from disk earlier in this run (cache churn)
    evict_gpu: int = 0        # host entries evicted because the GPU pool also held them
    evict_cold: int = 0       # host entries evicted from the plain cold LRU
    lost: int = 0             # GPU evicted a key the host had already dropped (now in neither tier)
    evict_stale: int = 0      # host entries evicted because they are outside the current working set
    prefetch_dropped: int = 0  # prefetch keys skipped for lack of an evictable slot

    def reset(self):
        self.__init__()


class _Entry:
    __slots__ = ("slot", "ready", "refs")

    def __init__(self, slot):
        self.slot = slot
        self.ready = threading.Event()
        self.refs = 0


def _open_direct(path: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
    try:
        return os.open(path, flags)
    except OSError:
        return os.open(path, os.O_RDONLY)


def expert_sources(g: GGUFModel, layers, fds: dict) -> dict:
    """(layer, proj) -> (fd, file offset of expert 0, stride between experts, bytes per expert)."""
    src = {}
    for l in layers:
        merged_gu = g.has(f"blk.{l}.ffn_gate_up_exps")
        for proj in ("gate", "up", "down"):
            merged = merged_gu and proj != "down"
            t = g.tensors[f"blk.{l}.ffn_gate_up_exps.weight" if merged else f"blk.{l}.ffn_{proj}_exps.weight"]
            stride = int(t.n_bytes) // int(t.shape[2])
            per = stride // 2 if merged else stride
            src[l, proj] = (fds[g.tensor_path[t.name]], int(t.data_offset) + (per if merged and proj == "up" else 0), stride, per)
    return src


class HostTier:
    working_set: set | None = None  # class default so partially-constructed instances (tests) behave as before
    gpu_static: frozenset = frozenset()  # keys the GPU pool never evicts: their host copy is dead once uploaded

    @staticmethod
    def compute_slot_bytes(g: GGUFModel, layers) -> int:
        """Pure-metadata calculation of the 4K-aligned host slot size (avoids opening fds or allocating pinned RAM)."""
        region = [0, 0, 0]
        for l in layers:
            merged_gu = g.has(f"blk.{l}.ffn_gate_up_exps")
            for j, proj in enumerate(("gate", "up", "down")):
                if merged_gu and proj in ("gate", "up"):
                    t = g.tensors[f"blk.{l}.ffn_gate_up_exps.weight"]
                    per = (int(t.n_bytes) // int(t.shape[2])) // 2
                else:
                    t = g.tensors[f"blk.{l}.ffn_{proj}_exps.weight"]
                    per = int(t.n_bytes) // int(t.shape[2])
                region[j] = max(region[j], (per + 2 * ALIGN - 1) // ALIGN * ALIGN)
        return sum(region)

    def __init__(self, g: GGUFModel, layers, n_slots: int, threads: int = 8):
        self.path = g.path
        self.fds = {p: _open_direct(p) for p in g.shards}
        self.src = expert_sources(g, layers, self.fds)
        region = [0, 0, 0]
        for (_, proj), (_, _, _, per) in self.src.items():
            j = ("gate", "up", "down").index(proj)
            region[j] = max(region[j], (per + 2 * ALIGN - 1) // ALIGN * ALIGN)
        self.region_off = [0, region[0], region[0] + region[1]]
        self.slot_bytes = sum(region)
        self.n_slots = n_slots
        self.pool = pinned_bytes(n_slots * self.slot_bytes)
        self.pool_ptr = self.pool.data_ptr()
        self.mv = memoryview(self.pool.numpy())
        self.entries: dict = {}
        self.cold: collections.OrderedDict = collections.OrderedDict()
        self.cold_gpu: collections.OrderedDict = collections.OrderedDict()
        self._gpu_resident = None
        self.hinted: set = set()
        self.free = list(range(n_slots))
        self.slot_copied: list[torch.cuda.Event | None] = [None] * n_slots
        self.backlog: collections.deque = collections.deque()
        self.lock = threading.Lock()
        self.stats = HostStats()
        self.ever_read: set = set()  # keys read from disk at least once this run (for stats.rereads)
        # Current working set (fwd_topm allowed experts) or None. Cold entries outside it are evicted before
        # anything else, so experts left over from an unmasked step or an eval pass cannot pin host slots.
        self.working_set: set | None = None
        self.stale_q: collections.deque = collections.deque()
        self.error: BaseException | None = None
        self.seq = HOST_SEQ
        self.pool_exec = None
        self._io = None
        self._ring = None
        self._pread_pool = None
        self._fd_uring = {}
        self._io_thread = None
        if self.seq:
            try:
                self._io = _io_lib()
            except (OSError, subprocess.SubprocessError) as exc:
                warnings.warn(
                    f"Could not build/load native io_uring/pread helper ({exc}); "
                    "falling back to Python ThreadPoolExecutor pread (install gcc & linux kernel headers for faster NVMe streaming).",
                    RuntimeWarning,
                )
                self.seq = False
        if self.seq:
            self.qd = max(1, min(HOST_QD, 256))
            self.window = max(1, HOST_WINDOW)
            self._fd_uring = {fd: bool(self._io.ruskin_io_fd_prefer_uring(fd)) for fd in self.fds.values()}
            err = ctypes.c_int(0)
            if any(self._fd_uring.values()):
                self._ring = self._io.ruskin_io_create(max(64, self.qd * 2), ctypes.byref(err))
                if not self._ring:
                    # Graceful fallback when io_uring is disabled by seccomp/Docker or older kernels
                    self._fd_uring = {fd: False for fd in self.fds.values()}
            if not all(self._fd_uring.values()):
                self._pread_pool = self._io.ruskin_pread_create(max(1, threads), ctypes.byref(err))
                if not self._pread_pool:
                    if self._ring is not None:
                        self._io.ruskin_io_destroy(self._ring)
                        self._ring = None
                    e = -err.value if err.value < 0 else err.value
                    raise OSError(e, f"pread pool create failed: {os.strerror(e)}")
            self.req_q: collections.OrderedDict = collections.OrderedDict()
            self.pref_q: collections.OrderedDict = collections.OrderedDict()
            self.io_cv = threading.Condition(self.lock)
            self._closing = False
            self._io_thread = threading.Thread(target=self._io_loop, daemon=True, name="ruskin-disk-io")
            self._io_thread.start()
        else:
            self.pool_exec = ThreadPoolExecutor(threads, thread_name_prefix="ruskin-disk")

    @property
    def nbytes(self) -> int:
        return self.n_slots * self.slot_bytes

    def _span(self, key, j):
        l, e = key
        _, base, stride, per = self.src[l, ("gate", "up", "down")[j]]
        off = base + e * stride
        a0 = off - off % ALIGN
        a1 = -(-(off + per) // ALIGN) * ALIGN
        return a0, a1 - a0, off - a0, per

    def set_gpu_resident(self, gpu_lru) -> None:
        self._gpu_resident = gpu_lru

    def on_gpu_evict(self, key) -> None:
        with self.lock:
            if key in self.cold_gpu:
                del self.cold_gpu[key]
                self.cold[key] = None
            elif key not in self.entries:
                self.stats.lost += 1

    def _pop_stale_locked(self, exclude: set | None = None):
        """Pop a ready, unreferenced cold entry outside the working set; return its key or None."""
        if self.working_set is None:
            return None
        deferred = []
        try:
            while self.stale_q:
                key = self.stale_q.popleft()
                if key in self.working_set or (exclude and key in exclude):
                    continue
                if key not in self.cold and key not in self.cold_gpu:
                    continue  # in use (re-queued on release) or already gone
                if not self.entries[key].ready.is_set():
                    deferred.append(key)
                    continue
                self.cold.pop(key, None)
                self.cold_gpu.pop(key, None)
                self.hinted.discard(key)
                self.stats.evict_stale += 1
                return key
            return None
        finally:
            self.stale_q.extend(deferred)

    def set_working_set(self, allowed: dict | None) -> None:
        """Install the fwd_topm working set ({layer: [experts]}); None disables stale-first eviction."""
        with self.lock:
            if not allowed and not self.gpu_static:
                self.working_set = None
                self.stale_q.clear()
                return
            keys = {(l, e) for l, es in allowed.items() for e in es} if allowed else set(self._all_keys)
            self.working_set = keys - self.gpu_static
            self.stale_q = collections.deque(
                k for od in (self.cold, self.cold_gpu) for k in od if k not in self.working_set)

    def set_gpu_static(self, keys, all_keys) -> None:
        self.gpu_static, self._all_keys = frozenset(keys), all_keys
        self.set_working_set(None)

    def _slot(self) -> int | None:
        if self.free:
            return self.free.pop()
        key = self._pop_stale_locked()
        if key is not None:
            return self.entries.pop(key).slot
        # Prefer evicting cold entries currently resident in GPU VRAM (makes GPU+HostTier
        # effectively exclusive on ping-pong fwd/bwd scans without requiring D2H writeback).
        for key in self.cold_gpu:
            ent = self.entries[key]
            if ent.ready.is_set():
                del self.cold_gpu[key]
                self.hinted.discard(key)
                self.stats.evict_gpu += 1
                return self.entries.pop(key).slot
        for only_consumed in (True, False):
            for key in self.cold:
                if only_consumed and key in self.hinted:
                    continue
                ent = self.entries[key]
                if ent.ready.is_set():
                    del self.cold[key]
                    self.hinted.discard(key)
                    self.stats.evict_cold += 1
                    return self.entries.pop(key).slot
        return None

    def prefetch(self, keys) -> int:
        n = 0
        with self.lock:
            if self.error is not None:
                return 0
            victims = None
            for key in keys:
                if key in self.entries:
                    continue
                if self.free:
                    slot = self.free.pop()
                elif (stale := self._pop_stale_locked(exclude=set(keys))) is not None:
                    slot = self.entries.pop(stale).slot
                else:
                    if victims is None:
                        gpu_cands = [k for k in self.cold_gpu if self.entries[k].ready.is_set()]
                        host_cands = [k for k in self.cold if k not in self.hinted and self.entries[k].ready.is_set()]
                        victims = iter(gpu_cands + host_cands)
                    victim = next(victims, None)
                    if victim is None:
                        self.stats.prefetch_dropped += sum(1 for k in keys if k not in self.entries)
                        break
                    if victim in self.cold_gpu:
                        del self.cold_gpu[victim]
                        self.stats.evict_gpu += 1
                    else:
                        self.stats.evict_cold += 1
                    self.cold.pop(victim, None)
                    slot = self.entries.pop(victim).slot
                self.entries[key] = _Entry(slot)
                self.cold[key] = None
                if self.working_set is not None and key not in self.working_set:
                    self.stale_q.append(key)
                self.hinted.add(key)
                self.stats.prefetched += 1
                self._start(key, slot, demand=False)
                n += 1
        return n

    def _start(self, key, slot: int, demand: bool = True):
        ent = self.entries[key]
        ent.slot = slot
        if self.seq:
            if demand:
                self.req_q[key] = None
            else:
                self.pref_q[key] = None
            self.io_cv.notify()
        else:
            self.pool_exec.submit(self._read, key, ent, self.slot_copied[slot])

    def request(self, key) -> None:
        with self.lock:
            ent = self.entries.get(key)
            if ent is not None:
                ent.refs += 1
                self.cold.pop(key, None)
                self.cold_gpu.pop(key, None)
                self.hinted.discard(key)
                self.stats.hits += 1
                if self.seq and key in self.pref_q:
                    del self.pref_q[key]
                    self.req_q[key] = None
                    self.io_cv.notify()
                return
            self.stats.misses += 1
            ent = self.entries[key] = _Entry(-1)
            ent.refs = 1
            if self.error is not None:
                ent.ready.set()
                return
            slot = None if self.backlog else self._slot()
            if slot is None:
                self.backlog.append(key)
            else:
                self._start(key, slot, demand=True)

    def _io_loop(self):
        cap = 3 * self.window
        fds_arr = np.empty(cap, dtype=np.int32)
        offs_arr = np.empty(cap, dtype=np.uint64)
        addrs_arr = np.empty(cap, dtype=np.uint64)
        lens_arr = np.empty(cap, dtype=np.uint32)
        min_lens_arr = np.empty(cap, dtype=np.uint32)
        bytes_out = ctypes.c_uint64(0)
        bytes_p = ctypes.byref(bytes_out)
        while True:
            batch = []
            with self.lock:
                while not self.req_q and not self.pref_q and not self._closing:
                    self.io_cv.wait()
                if self._closing:
                    return
                if self.req_q:
                    while self.req_q and len(batch) < self.window:
                        key, _ = self.req_q.popitem(last=False)
                        ent = self.entries[key]
                        batch.append((key, ent, self.slot_copied[ent.slot]))
                else:
                    skipped = []
                    while self.pref_q and len(batch) < self.window:
                        key, _ = self.pref_q.popitem(last=False)
                        ent = self.entries[key]
                        ev = self.slot_copied[ent.slot]
                        if ev is None or ev.query():
                            batch.append((key, ent, ev))
                        else:
                            skipped.append((key, ent, ev))
                    if not batch and skipped:
                        batch = skipped[:self.window]
                        skipped = skipped[self.window:]
                    for key, _, _ in reversed(skipped):
                        self.pref_q[key] = None
                        self.pref_q.move_to_end(key, last=False)
            try:
                for _, _, ev in batch:
                    if ev is not None and not ev.query():
                        ev.synchronize()
                t = time.perf_counter()
                ops = []
                for key, ent, _ in batch:
                    l, e = key
                    slot_base = self.pool_ptr + ent.slot * self.slot_bytes
                    for j, proj in enumerate(("gate", "up", "down")):
                        fd, base, stride, per = self.src[l, proj]
                        off = base + e * stride
                        a0 = off - off % ALIGN
                        a1 = -(-(off + per) // ALIGN) * ALIGN
                        ops.append((fd, a0, slot_base + self.region_off[j], a1 - a0, (off - a0) + per))
                ops.sort(key=lambda x: (x[0], x[1]))
                n_ops = len(ops)
                for idx, (fd, a0, addr, ln, mln) in enumerate(ops):
                    fds_arr[idx] = fd
                    offs_arr[idx] = a0
                    addrs_arr[idx] = addr
                    lens_arr[idx] = ln
                    min_lens_arr[idx] = mln
                tot_bytes = 0
                i0 = 0
                while i0 < n_ops:
                    use_uring = self._fd_uring[ops[i0][0]]
                    i1 = i0 + 1
                    while i1 < n_ops and self._fd_uring[ops[i1][0]] == use_uring:
                        i1 += 1
                    cnt = i1 - i0
                    fds_s = fds_arr[i0:i1].ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    offs_s = offs_arr[i0:i1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
                    addrs_s = addrs_arr[i0:i1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
                    lens_s = lens_arr[i0:i1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                    min_lens_s = min_lens_arr[i0:i1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                    if use_uring:
                        rc = self._io.ruskin_io_run_batch(self._ring, fds_s, offs_s, addrs_s, lens_s, min_lens_s, cnt, self.qd, bytes_p)
                    else:
                        rc = self._io.ruskin_pread_run_batch(self._pread_pool, fds_s, offs_s, addrs_s, lens_s, min_lens_s, cnt, bytes_p)
                    if rc != 0:
                        err = -rc if rc < 0 else rc
                        raise OSError(err, f"disk read failed: {os.strerror(err)}")
                    tot_bytes += int(bytes_out.value)
                    i0 = i1
                dt = time.perf_counter() - t
                with self.lock:
                    self.stats.disk_bytes += tot_bytes
                    self.stats.read_s += dt
                    for key, ent, _ in batch:
                        self._count_read_locked(key)
                        ent.ready.set()
                    self._drain_backlog_locked()
            except BaseException as e:
                self.error = e
                with self.lock:
                    for ent in self.entries.values():
                        ent.ready.set()
                return

    def _read(self, key, ent: _Entry, prev: torch.cuda.Event | None):
        try:
            if prev is not None:
                prev.synchronize()
            t = time.perf_counter()
            base = ent.slot * self.slot_bytes
            n = 0
            for j in range(3):
                a0, ln, skip, per = self._span(key, j)
                o = base + self.region_off[j]
                got = os.preadv(self.src[key[0], ("gate", "up", "down")[j]][0], [self.mv[o:o + ln]], a0)
                if got < skip + per:
                    raise OSError(f"short read {got} < {skip + per} (want {ln}) at {a0}")
                n += got
            with self.lock:
                self.stats.disk_bytes += n
                self.stats.read_s += time.perf_counter() - t
                self._count_read_locked(key)
                ent.ready.set()
                self._drain_backlog_locked()
        except BaseException as e:
            self.error = e
            ent.ready.set()

    def _count_read_locked(self, key) -> None:
        self.stats.reads += 1
        if key in self.ever_read:
            self.stats.rereads += 1
        else:
            self.ever_read.add(key)

    def residency(self, allowed: dict | None = None) -> dict:
        """Snapshot of what the host tier holds. ``allowed`` maps layer -> expert ids in the current
        fwd_topm working set; entries outside it (or in layers not listed) count as stale."""
        with self.lock:
            keys = list(self.entries)
            n_gpu = len(self.cold_gpu)
            n_free = len(self.free)
        out = {"resident": len(keys), "free": n_free, "cold_gpu": n_gpu}
        if allowed:
            sets = {l: set(v) for l, v in allowed.items()}
            inside = sum(1 for l, e in keys if e in sets.get(l, ()))
            out["resident_allowed"] = inside
            out["resident_stale"] = len(keys) - inside
            out["working_set"] = sum(len(v) for v in sets.values())
        return out

    def is_ready(self, key) -> bool:
        ent = self.entries.get(key)
        return ent is not None and ent.ready.is_set()

    def _wait(self, key) -> _Entry:
        ent = self.entries[key]
        if not ent.ready.is_set():
            t = time.perf_counter()
            ent.ready.wait()
            self.stats.wait_s += time.perf_counter() - t
        if self.error is not None:
            raise RuntimeError("expert disk read failed") from self.error
        return ent

    def wait_ptrs(self, key) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        ent = self._wait(key)
        slot_base = self.pool_ptr + ent.slot * self.slot_bytes
        out = []
        for j in range(3):
            _, _, skip, per = self._span(key, j)
            out.append((slot_base + self.region_off[j] + skip, per))
        return tuple(out)

    def view(self, key, j: int) -> torch.Tensor:
        ent = self._wait(key)
        _, _, skip, per = self._span(key, j)
        o = ent.slot * self.slot_bytes + self.region_off[j] + skip
        return self.pool[o:o + per]

    def _drain_backlog_locked(self):
        while self.backlog:
            slot = self._slot()
            if slot is None:
                break
            self._start(self.backlog.popleft(), slot, demand=True)

    def retire(self, layer: int) -> None:
        with self.lock:
            for k in [k for k in self.hinted if k[0] == layer]:
                self.hinted.discard(k)
                if self.seq and k in self.pref_q:
                    del self.pref_q[k]
                    self.cold.pop(k, None)
                    ent = self.entries.pop(k)
                    self.free.append(ent.slot)
                elif k in self.cold:
                    self.cold.move_to_end(k, last=False)
            self._drain_backlog_locked()

    def release(self, key, copied: torch.cuda.Event) -> None:
        with self.lock:
            ent = self.entries[key]
            ent.refs -= 1
            self.slot_copied[ent.slot] = copied
            if ent.refs == 0:
                if self._gpu_resident is not None and key in self._gpu_resident:
                    self.cold_gpu[key] = None
                else:
                    self.cold[key] = None
                if self.working_set is not None and key not in self.working_set:
                    self.stale_q.append(key)
            self._drain_backlog_locked()

    def close(self):
        if self.seq:
            with self.lock:
                self._closing = True
                self.io_cv.notify_all()
            if self._io_thread is not None:
                self._io_thread.join()
            if self._ring is not None:
                self._io.ruskin_io_destroy(self._ring)
                self._ring = None
            if self._pread_pool is not None:
                self._io.ruskin_pread_destroy(self._pread_pool)
                self._pread_pool = None
        elif self.pool_exec is not None:
            self.pool_exec.shutdown(wait=True)
        for fd in self.fds.values():
            os.close(fd)
