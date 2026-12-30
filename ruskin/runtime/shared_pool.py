"""One pinned copy of the streamed experts in host RAM, shared by the training processes of several GPUs.

Each process of ``--devices`` streams the same experts (the "split" tier's: those without a fixed place in VRAM). With a
host tier per process, two GPUs would hold them twice. Here they live once in an anonymous shared-memory file that every
process maps and page-locks for its own GPU. Nothing is ever evicted, so after the initial fill it is read-only.
"""
from __future__ import annotations

import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..gguf_file import GGUFModel

PAGE = mmap.PAGESIZE
READ = 8 << 20


def _rows(g: GGUFModel, l: int, proj: str, first: int) -> np.ndarray:
    return g.expert_slices(l, proj)[0][first:]


class SharedExperts:
    """Experts ``first..`` of every layer. ``comm`` is a parallel.Comm; every process must construct this together."""

    def __init__(self, g: GGUFModel, layers, first: int, comm, threads: int = 8):
        self.first = first
        self.off, n = {}, 0
        for l in layers:
            for proj in ("gate", "up", "down"):
                sl = _rows(g, l, proj, first)
                self.off[l, proj] = (n, sl.shape[1])
                n += -(-sl.shape[0] * sl.shape[1] // PAGE) * PAGE
        self.nbytes = max(n, PAGE)
        self.mm: mmap.mmap | None = None
        self._registered = False
        fd = -1
        try:
            if comm.main:
                fd = os.memfd_create("ruskin-experts")  # not /dev/shm: containers limit that to 64 MiB
                os.ftruncate(fd, self.nbytes)
            path = comm.from_main(f"/proc/{os.getpid()}/fd/{fd}")
            if not comm.main:
                fd = os.open(path, os.O_RDWR)
            self.mm = mmap.mmap(fd, self.nbytes)
            comm.exchange()  # process 0 keeps its descriptor until all have opened it
        finally:
            if fd >= 0:
                os.close(fd)
        self.buf = np.frombuffer(self.mm, dtype=np.uint8)
        self.ptr = self.buf.ctypes.data
        self._fill(g, list(layers)[comm.rank::comm.size], threads)
        comm.exchange()
        err = torch.cuda.cudart().cudaHostRegister(self.ptr, self.nbytes, 1) if torch.cuda.is_available() else 0
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister of the shared expert pool ({self.nbytes / (1 << 30):.1f} GiB) failed: {err}. "
                               "Raise the memlock limit, or lower --max-ram-gb so that experts stream from the page cache.")
        self._registered = torch.cuda.is_available()

    def _fill(self, g: GGUFModel, layers: list, threads: int) -> None:
        def copy(job):
            l, proj, e0, e1 = job
            o, per = self.off[l, proj]
            self.buf[o + e0 * per:o + e1 * per].reshape(e1 - e0, per)[:] = _rows(g, l, proj, self.first)[e0:e1]

        with ThreadPoolExecutor(max(1, threads)) as ex:
            for l in layers:
                jobs = []
                for proj in ("gate", "up", "down"):
                    E, per = _rows(g, l, proj, self.first).shape
                    step = max(1, READ // per)
                    jobs += [(l, proj, e, min(E, e + step)) for e in range(0, E, step)]
                list(ex.map(copy, jobs))
                self._drop_cache(g, l)

    @staticmethod
    def _drop_cache(g: GGUFModel, l: int) -> None:
        """Give back the file pages just copied: they would compete with this pool for the same RAM."""
        for proj in ("gate_up", "gate", "up", "down"):
            t = g.tensors.get(f"blk.{l}.ffn_{proj}_exps.weight")
            if t is None or not hasattr(os, "posix_fadvise"):
                continue
            a, n = t.data.ctypes.data, int(t.n_bytes)
            lo, hi = -(-a // PAGE) * PAGE, (a + n) // PAGE * PAGE
            if hi > lo:
                import ctypes
                ctypes.CDLL(None).madvise(ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo), 4)  # MADV_DONTNEED: unmap first
            fd = os.open(g.tensor_path[t.name], os.O_RDONLY)
            try:
                os.posix_fadvise(fd, int(t.data_offset), n, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    def source(self, l: int, proj: str) -> tuple[int, int]:
        """(address that expert 0 would have, bytes from one expert to the next); valid for experts >= ``first``."""
        o, per = self.off[l, proj]
        return self.ptr + o - self.first * per, per

    def close(self) -> None:
        if self._registered:
            torch.cuda.cudart().cudaHostUnregister(self.ptr)
            self._registered = False
        self.buf = None
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:  # a view is still referenced somewhere; the mapping goes with the process
                pass
            self.mm = None
