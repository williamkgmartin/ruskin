"""Drop every model file from the page cache, then stamp the run's start time. evict.py RUN_DIR MODEL_DIR"""
import os, sys, time, pathlib
def cached(): return next(int(l.split()[1]) >> 10 for l in open('/proc/meminfo') if l.startswith('Cached'))
a = cached(); os.sync()
seen = set()
for p in pathlib.Path(sys.argv[2]).rglob('*'):
    r = p.resolve()
    if r.is_file() and r not in seen:
        seen.add(r); fd = os.open(r, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
(d / 't0').write_text(repr(time.time())); print('evicted', len(seen), 'files; cached MiB', a, '->', cached(), flush=True)
