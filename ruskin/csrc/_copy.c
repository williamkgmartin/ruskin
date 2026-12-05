// Batched host-to-device copies for the pinned expert worker (ruskin/runtime/streaming.py): one call per batch,
// so Python drops the GIL once per batch instead of once per copy. Built on first use with gcc.
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef int (*memcpy_htod_async)(uint64_t dst, const void *src, size_t n, void *stream);
static memcpy_htod_async fn = 0;

int ruskin_copy_batch(int n, const uint64_t *dst, const uint64_t *src, const uint64_t *size, void *stream) {
    if (!fn) {
        void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
        if (!h) return -1;
        fn = (memcpy_htod_async)dlsym(h, "cuMemcpyHtoDAsync_v2");
        if (!fn) return -2;
    }
    for (int i = 0; i < n; i++) {
        int r = fn(dst[i], (const void *)(uintptr_t)src[i], (size_t)size[i], stream);
        if (r) return r;
    }
    return 0;
}
