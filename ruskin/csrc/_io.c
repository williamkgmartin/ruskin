// Batched O_DIRECT read engines (ruskin/runtime/host_tier.py):
//   1. Persistent io_uring ring (raw syscalls, no liburing headers) for native async filesystems (ext4/xfs/btrfs).
//   2. Persistent pthread pread pool (atomic work-stealing over offset-sorted ops) for filesystems where io_uring
//      bounces O_DIRECT to io-wq / buffered locks (e.g., Linux ntfs3) or containers with io_uring restricted.
// Built on first use with gcc into ~/.cache/ruskin.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef EXT4_SUPER_MAGIC
#define EXT4_SUPER_MAGIC 0xef53
#endif
#ifndef XFS_SUPER_MAGIC
#define XFS_SUPER_MAGIC 0x58465342
#endif
#ifndef BTRFS_SUPER_MAGIC
#define BTRFS_SUPER_MAGIC 0x9123683e
#endif

typedef struct {
    int ring_fd;
    void *sq_ptr;
    void *cq_ptr;
    struct io_uring_sqe *sqes;
    size_t sring_sz;
    size_t cring_sz;
    size_t sqes_sz;
    __u32 sq_entries;
    __u32 sq_mask;
    __u32 cq_mask;
    volatile __u32 *sq_head;
    volatile __u32 *sq_tail;
    __u32 *sq_array;
    volatile __u32 *cq_head;
    volatile __u32 *cq_tail;
    struct io_uring_cqe *cqes;
} ruskin_io_ring;

static int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static unsigned next_pow2(unsigned v) {
    unsigned p = 1;
    while (p < v) p <<= 1;
    return p;
}

int ruskin_io_fd_prefer_uring(int fd) {
    struct statfs st;
    if (fstatfs(fd, &st) != 0) return 0;
    return st.f_type == EXT4_SUPER_MAGIC || st.f_type == XFS_SUPER_MAGIC || st.f_type == BTRFS_SUPER_MAGIC;
}

void *ruskin_io_create(unsigned entries, int *err_out) {
    if (entries < 64) entries = 64;
    entries = next_pow2(entries);

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int ring_fd = sys_io_uring_setup(entries, &p);
    if (ring_fd < 0) {
        if (err_out) *err_out = -errno;
        return NULL;
    }

    size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(__u32);
    size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
    }

    void *sq_ptr = mmap(0, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        if (err_out) *err_out = -errno;
        close(ring_fd);
        return NULL;
    }
    void *cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(0, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            if (err_out) *err_out = -errno;
            munmap(sq_ptr, sring_sz);
            close(ring_fd);
            return NULL;
        }
    }
    size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = mmap(0, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (err_out) *err_out = -errno;
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cring_sz);
        munmap(sq_ptr, sring_sz);
        close(ring_fd);
        return NULL;
    }

    ruskin_io_ring *r = (ruskin_io_ring *)malloc(sizeof(ruskin_io_ring));
    if (!r) {
        if (err_out) *err_out = -ENOMEM;
        munmap(sqes, sqes_sz);
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cring_sz);
        munmap(sq_ptr, sring_sz);
        close(ring_fd);
        return NULL;
    }
    r->ring_fd = ring_fd;
    r->sq_ptr = sq_ptr;
    r->cq_ptr = cq_ptr;
    r->sqes = sqes;
    r->sring_sz = sring_sz;
    r->cring_sz = cring_sz;
    r->sqes_sz = sqes_sz;
    r->sq_entries = p.sq_entries;
    r->sq_mask = *(__u32 *)((char *)sq_ptr + p.sq_off.ring_mask);
    r->cq_mask = *(__u32 *)((char *)cq_ptr + p.cq_off.ring_mask);
    r->sq_head = (__u32 *)((char *)sq_ptr + p.sq_off.head);
    r->sq_tail = (__u32 *)((char *)sq_ptr + p.sq_off.tail);
    r->sq_array = (__u32 *)((char *)sq_ptr + p.sq_off.array);
    r->cq_head = (__u32 *)((char *)cq_ptr + p.cq_off.head);
    r->cq_tail = (__u32 *)((char *)cq_ptr + p.cq_off.tail);
    r->cqes = (struct io_uring_cqe *)((char *)cq_ptr + p.cq_off.cqes);
    if (err_out) *err_out = 0;
    return r;
}

void ruskin_io_destroy(void *ptr) {
    if (!ptr) return;
    ruskin_io_ring *r = (ruskin_io_ring *)ptr;
    munmap(r->sqes, r->sqes_sz);
    if (r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cring_sz);
    munmap(r->sq_ptr, r->sring_sz);
    close(r->ring_fd);
    free(r);
}

int ruskin_io_run_batch(
    void *ptr,
    const int32_t *fds,
    const uint64_t *offsets,
    const uint64_t *addrs,
    const uint32_t *lens,
    const uint32_t *min_lens,
    int n_ops,
    int qd,
    uint64_t *bytes_out
) {
    if (!ptr || qd <= 0 || n_ops < 0) return -EINVAL;
    if (n_ops == 0) {
        if (bytes_out) *bytes_out = 0;
        return 0;
    }
    ruskin_io_ring *r = (ruskin_io_ring *)ptr;
    if ((__u32)qd > r->sq_entries) qd = (int)r->sq_entries;

    int next_op = 0;
    int inflight = 0;       // total SQEs pushed to ring (submitted + unsubmitted)
    unsigned unsubmitted = 0;
    int completed = 0;
    uint64_t total_bytes = 0;
    int rc = 0;

    while (completed < n_ops) {
        unsigned added = 0;
        __u32 tail = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
        __u32 head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);

        while (next_op < n_ops && inflight < qd && (tail - head) < r->sq_entries) {
            __u32 idx = tail & r->sq_mask;
            struct io_uring_sqe *sqe = &r->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = fds[next_op];
            sqe->off = offsets[next_op];
            sqe->addr = addrs[next_op];
            sqe->len = lens[next_op];
            sqe->user_data = (uint64_t)next_op;
            r->sq_array[idx] = idx;
            tail++;
            next_op++;
            inflight++;
            added++;
        }
        if (added > 0) {
            __atomic_store_n(r->sq_tail, tail, __ATOMIC_RELEASE);
            unsubmitted += added;
        }

        unsigned min_comp = (inflight >= qd || next_op == n_ops) ? 1 : 0;
        int ret = sys_io_uring_enter(r->ring_fd, unsubmitted, min_comp, min_comp ? IORING_ENTER_GETEVENTS : 0);
        if (ret < 0) {
            if (errno == EINTR) continue;
            rc = -errno;
            break;
        }
        if ((unsigned)ret <= unsubmitted) {
            unsubmitted -= (unsigned)ret;
        } else {
            unsubmitted = 0;
        }

        __u32 ch = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
        __u32 ct = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (ch != ct) {
            struct io_uring_cqe *cqe = &r->cqes[ch & r->cq_mask];
            int op = (int)cqe->user_data;
            if (cqe->res < 0) {
                if (rc == 0) rc = cqe->res;
            } else if ((uint32_t)cqe->res < (min_lens ? min_lens[op] : lens[op])) {
                if (rc == 0) rc = -EIO;
            } else {
                total_bytes += (uint64_t)cqe->res;
            }
            inflight--;
            completed++;
            ch++;
        }
        __atomic_store_n(r->cq_head, ch, __ATOMIC_RELEASE);
        if (rc != 0) break;
    }

    int submitted_inflight = inflight - (int)unsubmitted;
    while (rc != 0 && submitted_inflight > 0) {
        int ret = sys_io_uring_enter(r->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0) {
            if (errno == EINTR) continue;
            break;
        }
        __u32 ch = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
        __u32 ct = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (ch != ct) {
            submitted_inflight--;
            ch++;
        }
        __atomic_store_n(r->cq_head, ch, __ATOMIC_RELEASE);
    }

    if (bytes_out) *bytes_out = total_bytes;
    return rc;
}

typedef struct {
    int n_threads;
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int shutdown;
    int active;
    uint64_t gen;
    const int32_t *fds;
    const uint64_t *offsets;
    const uint64_t *addrs;
    const uint32_t *lens;
    const uint32_t *min_lens;
    int n_ops;
    int next_op;
    uint64_t total_bytes;
    int rc;
} ruskin_pread_pool;

static void *pread_worker(void *arg) {
    ruskin_pread_pool *p = (ruskin_pread_pool *)arg;
    uint64_t seen_gen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->gen == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        seen_gen = p->gen;
        pthread_mutex_unlock(&p->mu);

        uint64_t local_bytes = 0;
        int local_rc = 0;
        for (;;) {
            int i = __atomic_fetch_add(&p->next_op, 1, __ATOMIC_RELAXED);
            if (i >= p->n_ops) break;
            if (__atomic_load_n(&p->rc, __ATOMIC_RELAXED) != 0) break;
            size_t want = (size_t)p->lens[i];
            size_t min_want = p->min_lens ? (size_t)p->min_lens[i] : want;
            size_t done = 0;
            uint8_t *buf = (uint8_t *)(uintptr_t)p->addrs[i];
            off_t off = (off_t)p->offsets[i];
            int fd = p->fds[i];
            while (done < want) {
                ssize_t r = pread(fd, buf + done, want - done, off + (off_t)done);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    local_rc = -errno;
                    break;
                }
                if (r == 0) {
                    if (done < min_want) local_rc = -EIO;
                    break;
                }
                done += (size_t)r;
            }
            if (local_rc != 0) {
                int expected = 0;
                __atomic_compare_exchange_n(&p->rc, &expected, local_rc, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                break;
            }
            local_bytes += (uint64_t)done;
        }

        pthread_mutex_lock(&p->mu);
        __atomic_fetch_add(&p->total_bytes, local_bytes, __ATOMIC_RELAXED);
        p->active--;
        if (p->active == 0) {
            pthread_cond_signal(&p->cv_done);
        }
    }
}

void *ruskin_pread_create(int n_threads, int *err_out) {
    if (n_threads <= 0) n_threads = 1;
    ruskin_pread_pool *p = (ruskin_pread_pool *)calloc(1, sizeof(ruskin_pread_pool));
    if (!p) {
        if (err_out) *err_out = -ENOMEM;
        return NULL;
    }
    p->n_threads = n_threads;
    p->threads = (pthread_t *)calloc((size_t)n_threads, sizeof(pthread_t));
    if (!p->threads) {
        free(p);
        if (err_out) *err_out = -ENOMEM;
        return NULL;
    }
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    int created = 0;
    for (int i = 0; i < n_threads; i++) {
        int r = pthread_create(&p->threads[i], NULL, pread_worker, p);
        if (r != 0) {
            if (err_out) *err_out = -r;
            pthread_mutex_lock(&p->mu);
            p->shutdown = 1;
            pthread_cond_broadcast(&p->cv_work);
            pthread_mutex_unlock(&p->mu);
            for (int j = 0; j < created; j++) pthread_join(p->threads[j], NULL);
            pthread_cond_destroy(&p->cv_done);
            pthread_cond_destroy(&p->cv_work);
            pthread_mutex_destroy(&p->mu);
            free(p->threads);
            free(p);
            return NULL;
        }
        created++;
    }
    if (err_out) *err_out = 0;
    return p;
}

void ruskin_pread_destroy(void *ptr) {
    if (!ptr) return;
    ruskin_pread_pool *p = (ruskin_pread_pool *)ptr;
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_threads; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
    free(p->threads);
    free(p);
}

int ruskin_pread_run_batch(
    void *ptr,
    const int32_t *fds,
    const uint64_t *offsets,
    const uint64_t *addrs,
    const uint32_t *lens,
    const uint32_t *min_lens,
    int n_ops,
    uint64_t *bytes_out
) {
    if (!ptr || n_ops < 0) return -EINVAL;
    if (n_ops == 0) {
        if (bytes_out) *bytes_out = 0;
        return 0;
    }
    ruskin_pread_pool *p = (ruskin_pread_pool *)ptr;
    pthread_mutex_lock(&p->mu);
    p->fds = fds;
    p->offsets = offsets;
    p->addrs = addrs;
    p->lens = lens;
    p->min_lens = min_lens;
    p->n_ops = n_ops;
    p->next_op = 0;
    p->total_bytes = 0;
    p->rc = 0;
    p->active = p->n_threads;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    while (p->active > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    int rc = p->rc;
    uint64_t tb = p->total_bytes;
    pthread_mutex_unlock(&p->mu);
    if (bytes_out) *bytes_out = tb;
    return rc;
}
