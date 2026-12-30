"""Routed experts streamed from RAM / page cache / pinned GGUF / NVMe HostTier into a GPU slot pool.

Supports multi-shard ``--pin-gguf`` (pins only the shard(s) containing routed experts, leaving e.g. Qwen4's PLE
shard unpinned on disk) and both separate ``ffn_{gate,up,down}_exps`` and merged ``ffn_gate_up_exps`` layouts.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import heapq
import itertools
import mmap
import os
import queue
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import ggml, guards
from .._env import cache_dir, env_bool, env_int
from ..arch.layers import ExpertProvider
from ..gguf_file import GGUFModel

_DEBUG_SYNC = env_bool("STREAM_SYNC", False)
PREFETCH_CAP = env_bool("PREFETCH_CAP", True)

COLD_COPY_GBS = 4.0  # a page-cache copy slower than this is reading the disk (a warm one runs at memory speed)
PINNED_BATCH = 16
COPY_THREADS = env_int("COPY_THREADS", 4)
STALL_FRACTION = 0.05
PINNED_INFLIGHT = env_int("PINNED_INFLIGHT", 2)


class _PyCopyLib:
    """Pure-Python fallback when gcc or a writable cache dir is unavailable."""

    def ruskin_copy_batch(self, n, dst_ptr, src_ptr, size_ptr, stream):
        cudart = torch.cuda.cudart()
        dst = (ctypes.c_uint64 * n).from_address(dst_ptr)
        src = (ctypes.c_uint64 * n).from_address(src_ptr)
        sz = (ctypes.c_uint64 * n).from_address(size_ptr)
        s = stream.value if isinstance(stream, ctypes.c_void_p) else int(stream)
        for i in range(n):
            r = int(cudart.cudaMemcpyAsync(dst[i], src[i], sz[i], 1, s))
            if r != 0:
                return r
        return 0


def _copy_lib():
    """ruskin/csrc/_copy.c built once into cache_dir() (gcc), loaded with ctypes (with Python fallback)."""
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "csrc", "_copy.c")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    out = str(cache_dir() / f"_copy_{tag}.so")
    try:
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = f"{out}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src, "-ldl"], check=True)
                os.replace(tmp, out)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        lib = ctypes.CDLL(out)
        lib.ruskin_copy_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.ruskin_copy_batch.restype = ctypes.c_int
        return lib
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.warn(
            f"Could not build/load native copy helper ({exc}); falling back to Python cudaMemcpyAsync loop.",
            RuntimeWarning,
        )
        return _PyCopyLib()


_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_MADV_WILLNEED = 3
_MADV_DONTNEED = 4
_PAGE = mmap.PAGESIZE


def _willneed(blob: np.ndarray) -> None:
    a = blob.ctypes.data
    start = a - a % _PAGE
    _libc.madvise(start, a + blob.nbytes - start, _MADV_WILLNEED)


def _read_ahead(blob: np.ndarray, step: int = 128 << 10) -> None:
    """Queue reads for all of ``blob``. One madvise starts no more than the drive's read-ahead window (128 KiB by default),
    a fraction of an expert, and the rest is then faulted in a window at a time per copy thread."""
    a = blob.ctypes.data
    p, end = a - a % _PAGE, a + blob.nbytes
    while p < end:
        _libc.madvise(p, min(step, end - p), _MADV_WILLNEED)
        p += step


def _mem_free_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemFree:"):
                    return int(ln.split()[1]) << 10
    except OSError:
        pass
    return 1 << 62


class _SourceDropper:
    """Gives back the page cache behind experts that already sit in VRAM for good (every routed expert has a slot).

    Those file pages are never read again, but the kernel would rather evict older ones, such as Qwen4's PLE table, which
    is read at random on every step. Only acts once free memory is low, so a rerun on a roomy machine stays warm."""

    LOW = 4 << 30

    def __init__(self, g: GGUFModel):
        self.maps = [(r.data.ctypes.data, r.data.nbytes, str(p)) for p, r in zip(g.shards, g.readers)]
        self.fds: dict[str, int] = {}
        self.todo: list[tuple[int, int]] = []
        self.low = False

    def add(self, blob: np.ndarray) -> None:
        a = blob.ctypes.data
        lo, hi = -(-a // _PAGE) * _PAGE, (a + blob.nbytes) // _PAGE * _PAGE
        if hi > lo:
            self.todo.append((lo, hi))

    def flush(self) -> None:
        self.low = self.low or _mem_free_bytes() < self.LOW
        if not self.low:
            return
        for lo, hi in self.todo:
            for base, n, path in self.maps:
                if base <= lo < base + n:
                    if path not in self.fds:
                        self.fds[path] = os.open(path, os.O_RDONLY)
                    _libc.madvise(lo, hi - lo, _MADV_DONTNEED)  # unmap first: mapped pages are skipped by fadvise
                    os.posix_fadvise(self.fds[path], lo - base, hi - lo, os.POSIX_FADV_DONTNEED)
                    break
        self.todo.clear()

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


@dataclass
class Stats:
    hits: int = 0
    misses: int = 0
    bytes_h2d: int = 0
    steals: int = 0
    gpu_prefetched: int = 0
    stall_s: float = 0.0
    host_copy_s: float = 0.0
    worker_slot_wait_s: float = 0.0
    worker_inflight_wait_s: float = 0.0
    per_layer: dict = field(default_factory=lambda: collections.defaultdict(lambda: [0, 0]))

    def reset(self):
        self.__init__()


class _Load:
    __slots__ = ("key", "slot", "enqueued", "event")

    def __init__(self, key, slot):
        self.key, self.slot = key, slot
        self.enqueued = threading.Event()
        self.event: torch.cuda.Event | None = None


def split_static(n_slots: int, n_layers: int, n_experts: int) -> int:
    """Experts per layer that stay on the GPU for good in the "split" tier; the rest stream from pinned RAM.

    A step scans the layers forward and then backward, so LRU over the same pool uploads just as many bytes, but over a
    step it needs every expert in RAM. A fixed split needs only the streamed ones there, and spreads the uploads evenly
    over the layers. What is left of the pool holds the streamed experts of three layers: the one running and two ahead.
    """
    s = (n_slots - 3 * n_experts) // max(1, n_layers - 3)
    return max(0, min(n_experts, s))


def split_host_slots(n_slots: int, n_layers: int, n_experts: int) -> int:
    """Host slots of the split tier: every streamed expert, plus slots for the static ones to pass through on load."""
    return n_layers * (n_experts - split_static(n_slots, n_layers, n_experts)) + 128


class StreamingExperts(ExpertProvider):
    def __init__(self, g: GGUFModel, layers, n_slots: int, ring_chunks: int = 0, chunk_experts: int = 0, device="cuda",
                 readahead: bool = False, host=None, pin_gguf: bool = False, split: bool = False, shared=None):
        self.g, self.device = g, torch.device(device)
        self.pinned_ptrs: list[int] = []
        self.shared = shared  # shared_pool.SharedExperts: the split tier's host side when several GPUs train together
        assert shared is None or (host is None and not pin_gguf)
        if pin_gguf and host is None:
            # Pin only the GGUF shard(s) that actually hold routed experts for `layers` (skips e.g. Qwen4 PLE shard)
            shard_paths = set()
            for l in layers:
                for name in (f"blk.{l}.ffn_gate_up_exps.weight", f"blk.{l}.ffn_gate_exps.weight",
                             f"blk.{l}.ffn_up_exps.weight", f"blk.{l}.ffn_down_exps.weight"):
                    if name in g.tensor_path:
                        shard_paths.add(g.tensor_path[name])
            to_pin = [(p, reader.data) for p, reader in zip(g.shards, g.readers) if p in shard_paths]
            total_pin_gb = sum(d.nbytes for _, d in to_pin) / (1 << 30)
            if total_pin_gb >= 1.0:
                print(f"pinning {total_pin_gb:.1f} GiB of expert shards in RAM...", flush=True)
            t_pin = time.perf_counter()
            for p, d in to_pin:
                err = torch.cuda.cudart().cudaHostRegister(d.ctypes.data, d.nbytes, 1 | 8)  # portable | read-only
                if int(err) != 0:
                    self._unpin_all()
                    warnings.warn(
                        f"cudaHostRegister of {os.path.basename(p)} ({d.nbytes / (1 << 30):.1f} GiB) failed (err={err}); "
                        "falling back to unpinned page-cache streaming (common on WSL2 or tight memlock limits).",
                        RuntimeWarning,
                    )
                    break
                self.pinned_ptrs.append(d.ctypes.data)
            if total_pin_gb >= 1.0 and self.pinned_ptrs:
                print(f"pinned {total_pin_gb:.1f} GiB in {time.perf_counter() - t_pin:.1f}s", flush=True)
        self.host = host
        if self.device.index is None:
            self.device = torch.device(self.device.type, torch.cuda.current_device())
        self.src = {}  # (layer, proj) -> np view [E, bytes] (may have row stride > shape[1] for merged gate_up)
        self.layout = {}  # layer -> [(offset, nbytes, qtype, k, rows)] for gate, up, down
        slot_bytes = 0
        for l in layers:
            off, lay = 0, []
            for proj in ("gate", "up", "down"):
                sl, ref = g.expert_slices(l, proj)
                self.src[l, proj] = sl
                lay.append((off, sl.shape[1], ref.qtype, ref.k, ref.shape[1]))
                off += sl.shape[1]
            self.layout[l] = lay
            slot_bytes = max(slot_bytes, off)
        self.slot_bytes = (slot_bytes + 255) // 256 * 256
        self.n_slots = n_slots
        n_experts = sum(self.src[l, "down"].shape[0] for l in self.layout)
        self.holds_all = n_slots >= n_experts  # nothing is ever evicted: a whole layer can be acquired at once
        self.pool = torch.empty(n_slots, self.slot_bytes, dtype=torch.uint8, device=self.device)
        self.slot_last_read: list[torch.cuda.Event | None] = [None] * n_slots
        self.lru: dict = {}
        if self.host is not None and hasattr(self.host, "set_gpu_resident"):
            self.host.set_gpu_resident(self.lru)
        self.cold: collections.OrderedDict = collections.OrderedDict()
        self.loads: dict = {}
        self.pending: dict = {}
        self.hinted: set = set()
        self.rank = itertools.count()
        self.free_slots = list(range(n_slots))
        self.static: frozenset = frozenset()  # never enter ``cold``, so never evicted
        self.static_per_layer = 0
        if split and host is not None and not self.holds_all:
            E = n_experts // len(self.layout)
            self.static_per_layer = split_static(n_slots, len(self.layout), E)
            self.static = frozenset((l, e) for l in self.layout for e in range(self.static_per_layer))
            self.host.set_gpu_static(self.static, [(l, e) for l in self.layout for e in range(E)])
        self.want: list = []
        self.stats = Stats()
        if shared is not None:
            E = n_experts // len(self.layout)
            self.static_per_layer = E if self.holds_all else split_static(n_slots, len(self.layout), E)
            assert shared.first <= self.static_per_layer, "the shared pool lacks experts that this GPU must stream"
            self.static = frozenset((l, e) for l in self.layout for e in range(self.static_per_layer))
            self._load_static()
        self.copy_stream = torch.cuda.Stream(self.device)
        ring_chunks = ring_chunks or env_int("RING_CHUNKS", 4)
        chunk_experts = chunk_experts or env_int("CHUNK_EXPERTS", 8)
        self.chunk_bytes = chunk_experts * self.slot_bytes
        # Only allocate the pinned staging ring and CPU copy pool when streaming from unpinned page_cache.
        # gpu-resident, pinned_ram (cudaHostRegister), and nvme (HostTier) tiers never touch self.ring.
        need_page_ring = (host is None) and (not self.pinned_ptrs) and shared is None
        if need_page_ring:
            self.ring = [torch.empty(self.chunk_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(ring_chunks)]
            self.ring_np = [r.numpy() for r in self.ring]
            self.ring_done: list[torch.cuda.Event | None] = [None] * ring_chunks
        else:
            self.ring = []
            self.ring_np = []
            self.ring_done = []
        self.q: queue.Queue = queue.Queue()
        self.copy_pool = None
        self.parallel_copy = True
        if COPY_THREADS > 1 and need_page_ring:
            from concurrent.futures import ThreadPoolExecutor
            self.copy_pool = ThreadPoolExecutor(COPY_THREADS, thread_name_prefix="ruskin-copy")
        self.error: BaseException | None = None
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.ra_q: queue.Queue | None = None
        if readahead:
            self.ra_q = queue.Queue()
            threading.Thread(target=self._readahead, daemon=True).start()

    def _load_static(self):
        """Upload the experts with a fixed place in VRAM, once, straight from the file: the shared pool need not hold them."""
        drop = _SourceDropper(self.g) if hasattr(os, "posix_fadvise") else None
        for l in self.layout:
            for e in range(self.static_per_layer):
                slot = self.free_slots.pop()
                for proj, (off, n, *_) in zip(("gate", "up", "down"), self.layout[l]):
                    blob = self.src[l, proj][e]
                    self.pool[slot, off:off + n].copy_(torch.from_numpy(np.array(blob, copy=True)))
                    self.stats.bytes_h2d += n
                    if drop is not None:
                        drop.add(blob)
                self.lru[l, e] = slot
            if drop is not None:
                drop.flush()
        if drop is not None:
            drop.close()

    def _unpin_all(self):
        for ptr in self.pinned_ptrs:
            try:
                torch.cuda.cudart().cudaHostUnregister(ptr)
            except Exception:
                pass
        self.pinned_ptrs.clear()

    def _readahead(self):
        while (key := self.ra_q.get()) is not None:
            l, e = key
            for proj in ("gate", "up", "down"):
                _willneed(self.src[l, proj][e])

    def _poison(self, slot: int) -> None:
        if not guards.POISON:
            return
        with torch.cuda.stream(self.copy_stream):
            ev = self.slot_last_read[slot]
            if ev is not None:
                self.copy_stream.wait_event(ev)
            self.pool[slot].fill_(0xFF)

    def _queue(self, ld: _Load):
        if self.host is not None:
            self.host.request(ld.key)
        self.q.put(ld)
        if self.ra_q is not None:
            self.ra_q.put(ld.key)

    def _work(self):
        try:
            self._work_loop()
        except BaseException as e:
            self.error = e
            with self.lock:
                for ld in self.loads.values():
                    ld.enqueued.set()
            raise

    def _work_loop(self):
        torch.cuda.set_device(self.device)
        if self.host is not None:
            return self._work_loop_host()
        if self.pinned_ptrs or self.shared is not None:
            return self._work_loop_pinned()
        ci = 0
        cold = True  # the last batch came off the disk, not out of the page cache
        drop = _SourceDropper(self.g) if self.holds_all and hasattr(os, "posix_fadvise") else None
        while True:
            batch = [self.q.get()]
            if batch[0] is None:
                if drop is not None:
                    drop.close()
                return
            while len(batch) * self.slot_bytes < self.chunk_bytes:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self.q.put(None)
                    break
                batch.append(nxt)
            if self.ring_done[ci] is not None:
                self.ring_done[ci].synchronize()
            buf_np, buf = self.ring_np[ci], self.ring[ci]
            t = time.perf_counter()

            def fill(i, buf_np=buf_np, batch=batch):
                l, e = batch[i].key
                off = i * self.slot_bytes
                n = 0
                for proj in ("gate", "up", "down"):
                    blob = self.src[l, proj][e]
                    buf_np[off + n: off + n + blob.shape[0]] = blob
                    n += blob.shape[0]
                return n

            if cold:
                for ld in batch:
                    for proj in ("gate", "up", "down"):
                        _read_ahead(self.src[ld.key[0], proj][ld.key[1]])
            if self.copy_pool is not None and self.parallel_copy:
                sizes = list(self.copy_pool.map(fill, range(len(batch))))
            else:
                sizes = [fill(i) for i in range(len(batch))]
            dt = time.perf_counter() - t
            cold = sum(sizes) < COLD_COPY_GBS * (1 << 30) * dt
            self.stats.host_copy_s += dt
            with torch.cuda.stream(self.copy_stream):
                for i, ld in enumerate(batch):
                    ev = self.slot_last_read[ld.slot]
                    if ev is not None:
                        self.copy_stream.wait_event(ev)
                    off = i * self.slot_bytes
                    self.pool[ld.slot, :sizes[i]].copy_(buf[off: off + sizes[i]], non_blocking=True)
                    ld.event = torch.cuda.Event()
                    ld.event.record(self.copy_stream)
                    self.stats.bytes_h2d += sizes[i]
                done = torch.cuda.Event()
                done.record(self.copy_stream)
            self.ring_done[ci] = done
            for ld in batch:
                ld.enqueued.set()
            ci = (ci + 1) % len(self.ring)
            if drop is not None:
                for ld in batch:
                    for proj in ("gate", "up", "down"):
                        drop.add(self.src[ld.key[0], proj][ld.key[1]])
                drop.flush()

    def _work_loop_pinned(self):
        # Use numpy strides[0] (supports both contiguous [E, B] and strided merged-gate_up views!)
        srcs = {k: (v.ctypes.data, v.strides[0]) if self.shared is None else self.shared.source(*k)
                for k, v in self.src.items()}
        base = self.pool.data_ptr()
        stream = ctypes.c_void_p(self.copy_stream.cuda_stream)
        inflight = collections.deque()
        lib = _copy_lib()
        arr = np.zeros((3, 3 * PINNED_BATCH), dtype=np.uint64)
        while True:
            batch = [self.q.get()]
            if batch[0] is None:
                return
            while len(batch) < PINNED_BATCH:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self.q.put(None)
                    break
                batch.append(nxt)
            nbytes = 0
            k = 0
            for ld in batch:
                ev = self.slot_last_read[ld.slot]
                if ev is not None and not ev.query():
                    t0 = time.perf_counter()
                    ev.synchronize()
                    self.stats.worker_slot_wait_s += time.perf_counter() - t0
                l, e = ld.key
                dst = base + ld.slot * self.slot_bytes
                for proj, (off, n, *_) in zip(("gate", "up", "down"), self.layout[l]):
                    p0, stride = srcs[l, proj]
                    arr[0, k], arr[1, k], arr[2, k] = dst + off, p0 + e * stride, n
                    k += 1
                    nbytes += n
            r = lib.ruskin_copy_batch(k, arr[0].ctypes.data, arr[1].ctypes.data, arr[2].ctypes.data, stream)
            if r != 0:
                raise RuntimeError(f"cuMemcpyHtoDAsync failed: {r}")
            done = torch.cuda.Event()
            done.record(self.copy_stream)
            self.stats.bytes_h2d += nbytes
            for ld in batch:
                ld.event = done
                ld.enqueued.set()
            inflight.append(done)
            t0 = time.perf_counter()
            while len(inflight) > PINNED_INFLIGHT:
                inflight.popleft().synchronize()
            self.stats.worker_inflight_wait_s += time.perf_counter() - t0

    def _work_loop_host(self):
        host = self.host
        base = self.pool.data_ptr()
        stream = ctypes.c_void_p(self.copy_stream.cuda_stream)
        inflight = collections.deque()
        lib = _copy_lib()
        arr = np.zeros((3, 3 * PINNED_BATCH), dtype=np.uint64)
        pending_ld = None
        stop = False
        while not stop:
            if pending_ld is not None:
                ld0 = pending_ld
                pending_ld = None
            else:
                ld0 = self.q.get()
            if ld0 is None:
                return
            ptrs0 = host.wait_ptrs(ld0.key)
            batch = [(ld0, ptrs0)]
            while len(batch) < PINNED_BATCH:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop = True
                    break
                if host.is_ready(nxt.key):
                    batch.append((nxt, host.wait_ptrs(nxt.key)))
                else:
                    pending_ld = nxt
                    break
            nbytes = 0
            k = 0
            for ld, ptrs in batch:
                ev = self.slot_last_read[ld.slot]
                if ev is not None and not ev.query():
                    t0 = time.perf_counter()
                    ev.synchronize()
                    self.stats.worker_slot_wait_s += time.perf_counter() - t0
                dst = base + ld.slot * self.slot_bytes
                for (off, n, *_), (src_ptr, _) in zip(self.layout[ld.key[0]], ptrs):
                    arr[0, k], arr[1, k], arr[2, k] = dst + off, src_ptr, n
                    k += 1
                    nbytes += n
            r = lib.ruskin_copy_batch(k, arr[0].ctypes.data, arr[1].ctypes.data, arr[2].ctypes.data, stream)
            if r != 0:
                raise RuntimeError(f"cuMemcpyHtoDAsync failed: {r}")
            done = torch.cuda.Event()
            done.record(self.copy_stream)
            self.stats.bytes_h2d += nbytes
            for ld, _ in batch:
                host.release(ld.key, done)
                ld.event = done
                ld.enqueued.set()
            inflight.append(done)
            t0 = time.perf_counter()
            while len(inflight) > PINNED_INFLIGHT:
                inflight.popleft().synchronize()
            self.stats.worker_inflight_wait_s += time.perf_counter() - t0

    def tune(self, step_s: float) -> None:
        if self.copy_pool is not None and step_s > 0:
            self.parallel_copy = self.stats.stall_s > STALL_FRACTION * step_s

    def close(self):
        if self.ra_q is not None:
            self.ra_q.put(None)
        self.q.put(None)
        self.worker.join()
        if self.copy_pool is not None:
            self.copy_pool.shutdown(wait=True)
        if self.host is not None:
            self.host.close()
        if self.pinned_ptrs:
            torch.cuda.synchronize()
            self._unpin_all()
        if self.shared is not None:
            torch.cuda.synchronize()
            self.shared.close()

    def _evictable_slot(self, for_rank=None):
        if self.free_slots:
            return self.free_slots.pop()
        if self.cold:
            key, _ = self.cold.popitem(last=False)
            slot = self.lru.pop(key)
            if self.host is not None and hasattr(self.host, "on_gpu_evict"):
                self.host.on_gpu_evict(key)
            self.loads.pop(key, None)
            self.hinted.discard(key)
            self._poison(slot)
            return slot
        if for_rank is not None:
            key = max((k for k in self.lru if k in self.pending and k not in self.static), key=self.pending.get, default=None)
            if key is not None and self.pending[key] > for_rank:
                slot = self.lru.pop(key)
                if self.host is not None and hasattr(self.host, "on_gpu_evict"):
                    self.host.on_gpu_evict(key)
                self.loads.pop(key, None)
                heapq.heappush(self.want, (self.pending[key], key))
                self.stats.steals += 1
                self._poison(slot)
                return slot
        return None

    def _pump(self):
        while self.want:
            rank, key = self.want[0]
            if key in self.lru or key not in self.pending:
                heapq.heappop(self.want)
                continue
            slot = self._evictable_slot(rank)
            if slot is None:
                return
            heapq.heappop(self.want)
            self.lru[key] = slot
            ld = _Load(key, slot)
            self.loads[key] = ld
            self._queue(ld)

    def prepare(self, layer, experts):
        with self.lock:
            for e in experts:
                key = (layer, e)
                rank = next(self.rank)
                self.pending[key] = rank
                self.hinted.discard(key)
                hit = key in self.lru
                self.stats.per_layer[layer][0 if hit else 1] += 1
                if hit:
                    self.stats.hits += 1
                    self.cold.pop(key, None)
                else:
                    self.stats.misses += 1
                    heapq.heappush(self.want, (rank, key))
            self._pump()

    def prefetch(self, layer, experts, reserve: int = 0):
        experts = list(experts)
        with self.lock:
            if PREFETCH_CAP:
                budget = (self.n_slots - len(self.static) - max(0, reserve - self.static_per_layer)
                          - sum(1 for k in self.hinted if k[0] != layer))
                todo = [e for e in experts if (layer, e) not in self.lru]
                gpu, rest = todo[:max(0, budget)], todo[max(0, budget):]
            else:
                gpu, rest = experts, []
            victims = None
            for i, e in enumerate(gpu):
                key = (layer, e)
                if key in self.lru:
                    continue
                if self.free_slots:
                    slot = self.free_slots.pop()
                elif not PREFETCH_CAP:
                    slot = self._evictable_slot()
                else:
                    if victims is None:
                        victims = iter([k for k in self.cold if k not in self.hinted])
                    victim = next(victims, None)
                    if victim is None:
                        rest = gpu[i:] + rest
                        break
                    del self.cold[victim]
                    slot = self.lru.pop(victim)
                    if self.host is not None and hasattr(self.host, "on_gpu_evict"):
                        self.host.on_gpu_evict(victim)
                    self.loads.pop(victim, None)
                    self._poison(slot)
                if slot is None:
                    return
                self.lru[key] = slot
                if key not in self.static:
                    self.cold[key] = None
                self.hinted.add(key)
                self.stats.gpu_prefetched += 1
                ld = _Load(key, slot)
                self.loads[key] = ld
                self._queue(ld)
            if rest and self.host is not None:
                self.host.prefetch([(layer, e) for e in rest])

    def prefetch_host(self, layer, experts) -> None:
        if self.host is not None:
            keys = [(layer, e) for e in experts]
            if self.static:  # a static expert on the GPU never needs its host copy again
                with self.lock:
                    keys = [k for k in keys if k not in self.static or k not in self.lru]
            self.host.prefetch(keys)

    def retire(self, layer: int) -> None:
        # prefetched but not used (forward prefetches are predictions): no longer spoken for, so evictable again
        with self.lock:
            for k in [k for k in self.hinted if k[0] == layer]:
                self.hinted.discard(k)
        if self.host is not None:
            self.host.retire(layer)

    def _acquire(self, layer, e) -> int:
        key = (layer, e)
        with self.lock:
            if key not in self.lru:
                if key not in self.pending:
                    self.stats.misses += 1
                    self.stats.per_layer[layer][1] += 1
                self.pending[key] = -1
                heapq.heappush(self.want, (-1, key))
                self._pump()
                assert key in self.lru, "no slot could be freed (pool smaller than in-flight loads?)"
            else:
                self.pending[key] = -1
                self.cold.pop(key, None)
            self.hinted.discard(key)
            ld = self.loads.get(key)
        if ld is not None:
            if not ld.enqueued.is_set():
                t = time.perf_counter()
                while not ld.enqueued.wait(1.0):
                    if self.error is not None or not self.worker.is_alive():
                        break
                self.stats.stall_s += time.perf_counter() - t
            if self.error is not None or not ld.enqueued.is_set():
                raise RuntimeError("expert streaming worker failed") from self.error
            torch.cuda.current_stream().wait_event(ld.event)
        return self.lru[key]

    def _release(self, layer, experts, slots):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        with self.lock:
            for e, slot in zip(experts, slots):
                key = (layer, e)
                self.slot_last_read[slot] = ev
                self.pending.pop(key, None)
                if key not in self.static:
                    self.cold[key] = None
                    self.cold.move_to_end(key)
            if self.want:
                self._pump()

    def acquire_many(self, layer, experts) -> list[int]:
        assert len(experts) <= self.n_slots
        keys = [(layer, e) for e in experts]
        with self.lock:
            for key in keys:
                if key not in self.lru:
                    if key not in self.pending:
                        self.stats.misses += 1
                        self.stats.per_layer[layer][1] += 1
                    self.pending[key] = -1
                    heapq.heappush(self.want, (-1, key))
                    self._pump()
                    assert key in self.lru, "no slot could be freed (pool smaller than in-flight loads?)"
                else:
                    self.pending[key] = -1
                    self.cold.pop(key, None)
                self.hinted.discard(key)
            lds = [self.loads.get(key) for key in keys]
            slots = [self.lru[key] for key in keys]
        events = {}
        for ld in lds:
            if ld is None:
                continue
            if not ld.enqueued.is_set():
                t = time.perf_counter()
                while not ld.enqueued.wait(1.0):
                    if self.error is not None or not self.worker.is_alive():
                        break
                self.stats.stall_s += time.perf_counter() - t
            if self.error is not None or not ld.enqueued.is_set():
                raise RuntimeError("expert streaming worker failed") from self.error
            events[id(ld.event)] = ld.event
        cur = torch.cuda.current_stream()
        for ev in events.values():
            cur.wait_event(ev)
        return slots

    def release_many(self, layer, experts, slots):
        self._release(layer, experts, slots)

    def release_all_pending(self) -> None:
        """Unpin any slots left in ``self.pending`` after an aborted step (e.g. CUDA OOM).

        Call after ``torch.cuda.synchronize()`` so every in-flight kernel reading the pool
        has finished. Returns resident pending keys to ``self.cold`` and drops stale demands.
        """
        with self.lock:
            for key in list(self.pending):
                if key in self.lru and key not in self.static:
                    self.cold[key] = None
                    self.cold.move_to_end(key)
            self.pending.clear()
            self.want.clear()

    def get(self, layer, e, dtype, part):
        key = (layer, e)
        with self.lock:
            if key not in self.lru:
                if key not in self.pending:
                    self.stats.misses += 1
                    self.stats.per_layer[layer][1] += 1
                self.pending[key] = -1
                heapq.heappush(self.want, (-1, key))
                self._pump()
                assert key in self.lru, "no slot could be freed (pool smaller than in-flight loads?)"
            else:
                self.pending[key] = -1
                self.cold.pop(key, None)
            self.hinted.discard(key)
            ld = self.loads.get(key)
        if ld is not None:
            if not ld.enqueued.is_set():
                t = time.perf_counter()
                while not ld.enqueued.wait(1.0):
                    if self.error is not None or not self.worker.is_alive():
                        break
                self.stats.stall_s += time.perf_counter() - t
            if self.error is not None or not ld.enqueued.is_set():
                raise RuntimeError("expert streaming worker failed") from self.error
            torch.cuda.current_stream().wait_event(ld.event)
        if _DEBUG_SYNC:
            torch.cuda.synchronize()
        slot = self.lru[key]
        row = self.pool[slot]
        (og, ng, qg, kg, _), (ou, nu, qu, ku, _), (od, nd, qd, kd, _) = self.layout[layer]
        if part == "d":
            out = ggml.dequantize(row[od:od + nd], qd, kd, dtype)
        elif qg == qu and kg == ku and og + ng == ou:
            out = ggml.dequantize(row[og:ou + nu], qg, kg, dtype)
        else:
            out = torch.cat([ggml.dequantize(row[og:og + ng], qg, kg, dtype), ggml.dequantize(row[ou:ou + nu], qu, ku, dtype)])
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        with self.lock:
            self.slot_last_read[slot] = ev
            self.pending.pop(key, None)
            if key not in self.static:
                self.cold[key] = None
                self.cold.move_to_end(key)
            if self.want:
                self._pump()
        return out
