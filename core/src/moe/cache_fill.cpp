#include "cache_fill.h"

#include "../io/file_reader.h"
#include "gguf_offsets.h"

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace bmoe {

#ifdef __linux__
namespace {

int sys_io_uring_setup(unsigned entries, struct io_uring_params * p) {
    return (int) syscall(__NR_io_uring_setup, entries, p);
}

int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int) syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}

struct UringShard {
    int fd_direct = -1;
    int fd_buf = -1;
    uint64_t fsize = 0;
    size_t align = 4096;
};

// Lightweight dependency-free Linux io_uring O_DIRECT reader:
// - Sync misses run directly on the caller thread at QD=16 (zero thread wakeups, ~5 GiB/s on M5 NVMe).
// - Async prefetch runs on 1 dedicated worker at up to 2 expert-groups in flight for near-zero cancel latency.
struct UringEngine {
    static constexpr int kRingEntries = 64;
    static constexpr int kSyncQD = 16;
    static constexpr int kAsyncMaxGroups = 2;

    int ring_fd = -1;
    void * sq_ptr = MAP_FAILED;
    void * cq_ptr = MAP_FAILED;
    struct io_uring_sqe * sqes = nullptr;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    size_t sqes_sz = 0;

    uint32_t * sq_tail = nullptr;
    uint32_t * sq_mask = nullptr;
    uint32_t * sq_array = nullptr;
    uint32_t * cq_head = nullptr;
    uint32_t * cq_tail = nullptr;
    uint32_t * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;

    std::vector<UringShard> shards;

    struct Slot {
        void * buf = nullptr;
        size_t cap = 0;
        void * dst = nullptr;
        size_t head_pad = 0;
        size_t nbytes = 0;
        size_t expected_read = 0;
        size_t group_idx = 0;
    };
    std::vector<Slot> slots;
    std::vector<int> free_slots;

    bool init(const std::vector<std::string> & shard_paths, size_t align_in) {
        const size_t align = align_in >= 512 ? align_in : 4096;
        for (const auto & path : shard_paths) {
            UringShard s;
            s.align = align;
            s.fd_direct = open(path.c_str(), O_RDONLY | O_DIRECT);
            s.fd_buf = open(path.c_str(), O_RDONLY);
            if (s.fd_direct < 0 || s.fd_buf < 0) {
                if (s.fd_direct >= 0) close(s.fd_direct);
                if (s.fd_buf >= 0) close(s.fd_buf);
                close_all();
                return false;
            }
            struct stat st {};
            if (fstat(s.fd_direct, &st) != 0) {
                close(s.fd_direct);
                close(s.fd_buf);
                close_all();
                return false;
            }
            s.fsize = (uint64_t) st.st_size;
            shards.push_back(s);
        }

        struct io_uring_params p {};
        ring_fd = sys_io_uring_setup(kRingEntries, &p);
        if (ring_fd < 0) {
            close_all();
            return false;
        }
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);

        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        sqes = (struct io_uring_sqe *) mmap(
            nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) {
            close_all();
            return false;
        }

        sq_tail = (uint32_t *) ((char *) sq_ptr + p.sq_off.tail);
        sq_mask = (uint32_t *) ((char *) sq_ptr + p.sq_off.ring_mask);
        sq_array = (uint32_t *) ((char *) sq_ptr + p.sq_off.array);
        cq_head = (uint32_t *) ((char *) cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t *) ((char *) cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t *) ((char *) cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe *) ((char *) cq_ptr + p.cq_off.cqes);

        const size_t init_cap = (2u << 20) + 2 * align;
        slots.resize(kSyncQD);
        free_slots.reserve(kSyncQD);
        for (int i = 0; i < kSyncQD; ++i) {
            if (posix_memalign(&slots[i].buf, 16384, init_cap) != 0) {
                close_all();
                return false;
            }
            slots[i].cap = init_cap;
            free_slots.push_back(i);
        }
        return true;
    }

    bool ensure_slot_cap(Slot & sl, size_t need) {
        if (sl.cap >= need) return true;
        free(sl.buf);
        sl.buf = nullptr;
        sl.cap = 0;
        if (posix_memalign(&sl.buf, 16384, need) != 0) return false;
        sl.cap = need;
        return true;
    }

    void read_buffered_fallback(const UringShard & sh, void * dst, uint64_t off, size_t nbytes) {
        size_t done = 0;
        while (done < nbytes) {
            ssize_t got = pread(sh.fd_buf, (char *) dst + done, nbytes - done, (off_t) (off + done));
            if (got <= 0) {
                fprintf(stderr, "bmoe: io_uring fallback pread failed at %llu\n", (unsigned long long) (off + done));
                abort();
            }
            done += (size_t) got;
        }
    }

    // Submits a single read into the SQ ring (or finishes via buffered pread if touching unaligned EOF).
    // Returns true if an SQE was queued, false if already completed synchronously via fallback.
    bool queue_one(int slot_id,
                   int shard_id,
                   uint64_t off,
                   size_t nbytes,
                   void * dst,
                   size_t group_idx,
                   uint32_t & tail) {
        const UringShard & sh = shards[shard_id];
        const uint64_t mask = sh.align - 1;
        const uint64_t a0 = off & ~mask;
        const uint64_t a1 = (off + nbytes + mask) & ~mask;
        const size_t len = (size_t) (a1 - a0);
        if (a1 > sh.fsize || len == 0) {
            read_buffered_fallback(sh, dst, off, nbytes);
            return false;
        }
        Slot & sl = slots[slot_id];
        if (!ensure_slot_cap(sl, len)) {
            fprintf(stderr, "bmoe: io_uring slot realloc %zu failed\n", len);
            abort();
        }
        sl.dst = dst;
        sl.head_pad = (size_t) (off - a0);
        sl.nbytes = nbytes;
        sl.expected_read = len;
        sl.group_idx = group_idx;

        const uint32_t idx = tail & *sq_mask;
        struct io_uring_sqe * sqe = &sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = sh.fd_direct;
        sqe->off = a0;
        sqe->addr = (uint64_t) sl.buf;
        sqe->len = (uint32_t) len;
        sqe->user_data = (uint64_t) slot_id;
        sq_array[idx] = idx;
        ++tail;
        return true;
    }

    int drain_cqes(std::vector<size_t> * group_remaining) {
        int reaped = 0;
        uint32_t head = *cq_head;
        const uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        while (head != ctail) {
            const struct io_uring_cqe & cqe = cqes[head & *cq_mask];
            const int slot_id = (int) cqe.user_data;
            const Slot & sl = slots[slot_id];
            if (cqe.res < 0 || (size_t) cqe.res != sl.expected_read) {
                fprintf(stderr, "bmoe: io_uring read failed: res=%d expected=%zu\n", cqe.res, sl.expected_read);
                abort();
            }
            memcpy(sl.dst, (const char *) sl.buf + sl.head_pad, sl.nbytes);
            if (group_remaining != nullptr) {
                (*group_remaining)[sl.group_idx]--;
            }
            free_slots.push_back(slot_id);
            ++head;
            ++reaped;
        }
        if (reaped > 0) {
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }
        return reaped;
    }

    void enter_ring(unsigned to_submit, unsigned min_complete) {
        unsigned flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0;
        for (;;) {
            int ret = sys_io_uring_enter(ring_fd, to_submit, min_complete, flags);
            if (ret >= 0) return;
            if (errno == EINTR) {
                to_submit = 0;
                continue;
            }
            fprintf(stderr, "bmoe: io_uring_enter failed: %s\n", strerror(errno));
            abort();
        }
    }

    // Synchronous miss batch: runs directly on caller thread at full QD=16.
    void run_sync(const std::vector<llama_moe_cache_fill> & jobs, const std::vector<std::pair<int, uint64_t>> & where) {
        const size_t n = jobs.size();
        size_t submitted = 0;
        size_t in_flight = 0;
        uint32_t tail = *sq_tail;
        while (submitted < n || in_flight > 0) {
            unsigned batch = 0;
            while (submitted < n && !free_slots.empty()) {
                const int slot_id = free_slots.back();
                free_slots.pop_back();
                const llama_moe_cache_fill & f = jobs[submitted];
                const uint64_t size = f.w->nb[2];
                const uint64_t off = where[submitted].second + (uint64_t) f.expert * size;
                if (queue_one(slot_id, where[submitted].first, off, (size_t) size, f.dst, 0, tail)) {
                    ++batch;
                    ++in_flight;
                } else {
                    free_slots.push_back(slot_id);
                }
                ++submitted;
            }
            if (batch > 0) {
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            }
            if (in_flight == 0) break;
            const unsigned want = (submitted == n) ? (unsigned) in_flight : 1u;
            enter_ring(batch, want);
            in_flight -= (size_t) drain_cqes(nullptr);
        }
    }

    // Async prefetch batch: submits whole expert groups (up to kAsyncMaxGroups in flight) and
    // stops submitting new groups immediately when cancel_flag becomes true.
    // Returns exact count of leading groups fully completed.
    size_t run_async(const std::vector<llama_moe_cache_fill> & jobs,
                     const std::vector<std::pair<int, uint64_t>> & where,
                     size_t stride,
                     std::atomic<bool> & cancel_flag) {
        const size_t n_groups = jobs.size() / stride;
        if (n_groups == 0) return 0;

        std::vector<size_t> group_rem(n_groups, 0);
        size_t next_group = 0;
        size_t active_groups = 0;
        size_t in_flight = 0;
        uint32_t tail = *sq_tail;

        while (in_flight > 0 || (next_group < n_groups && !cancel_flag.load(std::memory_order_acquire))) {
            unsigned batch = 0;
            while (next_group < n_groups && !cancel_flag.load(std::memory_order_acquire) &&
                   active_groups < (size_t) kAsyncMaxGroups && free_slots.size() >= stride) {
                const size_t g = next_group++;
                size_t queued_g = 0;
                const size_t base = g * stride;
                for (size_t k = 0; k < stride; ++k) {
                    const size_t i = base + k;
                    const int slot_id = free_slots.back();
                    free_slots.pop_back();
                    const llama_moe_cache_fill & f = jobs[i];
                    const uint64_t size = f.w->nb[2];
                    const uint64_t off = where[i].second + (uint64_t) f.expert * size;
                    if (queue_one(slot_id, where[i].first, off, (size_t) size, f.dst, g, tail)) {
                        ++batch;
                        ++in_flight;
                        ++queued_g;
                    } else {
                        free_slots.push_back(slot_id);
                    }
                }
                if (queued_g > 0) {
                    group_rem[g] = queued_g;
                    ++active_groups;
                }
            }
            if (batch > 0) {
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            }
            if (in_flight == 0) break;
            const bool draining = cancel_flag.load(std::memory_order_acquire) || next_group == n_groups;
            const unsigned want = draining ? (unsigned) in_flight : 1u;
            enter_ring(batch, want);
            in_flight -= (size_t) drain_cqes(&group_rem);
            // Recompute active_groups among submitted groups
            active_groups = 0;
            for (size_t g = 0; g < next_group; ++g) {
                if (group_rem[g] > 0) ++active_groups;
            }
        }
        return next_group;
    }

    void close_all() {
        for (auto & sl : slots) {
            if (sl.buf) free(sl.buf);
        }
        slots.clear();
        free_slots.clear();
        if (sqes != nullptr && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
        if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        sqes = nullptr;
        cq_ptr = MAP_FAILED;
        sq_ptr = MAP_FAILED;
        if (ring_fd >= 0) {
            close(ring_fd);
            ring_fd = -1;
        }
        for (auto & s : shards) {
            if (s.fd_direct >= 0) close(s.fd_direct);
            if (s.fd_buf >= 0) close(s.fd_buf);
        }
        shards.clear();
    }

    ~UringEngine() { close_all(); }
};

} // namespace
#endif

// Wire-protocol structs shared with llama-moe-cache.cpp via llama_moe_cache_fill_fn sentinels
// (w == nullptr, async == false, negative expert magic codes). Keeps llama.h ABI untouched.
constexpr uint32_t kMoeCacheDetachMagic = 0x424D4F45u; // "BMOE"

struct MoeCacheWaitLanes {
    static constexpr int32_t kMax = 16;
    int32_t  count = 0;
    int32_t  lanes[kMax] = {};
    uint64_t seqs[kMax]  = {};
};

struct MoeCacheDetachCaps {
    uint32_t magic      = 0;
    int32_t  n_lanes    = 0;
    int32_t  pref_lanes = 0;
    const std::atomic<uint64_t> * const * lane_done_seq_ptrs = nullptr;
};

struct MoeCacheDetachReq {
    size_t     expected_stride   = 0;
    uint8_t  * completed_out     = nullptr;
    int32_t  * inflight_lane_out = nullptr;
    uint8_t  * inflight_proj_out = nullptr;
    uint64_t * inflight_seq_out  = nullptr;
    size_t     max_groups        = 0;
    size_t     n_out             = SIZE_MAX;
};

struct CacheFill::Impl {
    GgufOffsets off;
    std::vector<std::unique_ptr<FileReader>> readers;                       // one per shard
    std::unordered_map<const ggml_tensor *, std::pair<int, uint64_t>> base; // tensor -> shard, data offset
    llama_context * installed_ctx = nullptr;

#ifdef __linux__
    std::unique_ptr<UringEngine> uring;
    std::thread uring_thread;
    std::atomic<bool> uring_cancel{false};
    std::vector<llama_moe_cache_fill> uring_jobs;
    std::vector<std::pair<int, uint64_t>> uring_where;
    size_t uring_stride = 1;
    size_t uring_n_groups = 0;
    uint64_t uring_gen = 0;
    int uring_active = 0;
    bool uring_async_in_flight = false;
    size_t uring_completed_groups = 0;
#endif

    // Per-lane state (cache-line isolated to prevent false sharing on atomic done_seq polling)
    struct alignas(64) LaneState {
        std::atomic<uint64_t> done_seq{0}; // release-incremented immediately after each FileReader::read()
        // Guarded by Impl::m:
        bool     busy         = false;
        bool     is_pref      = false;
        uint64_t pref_epoch   = 0;
        size_t   pref_group   = 0;
        size_t   pref_proj    = 0;
        uint64_t inflight_seq = 0;
    };

    std::vector<std::thread> lanes;
    std::unique_ptr<LaneState[]> lane_states;
    size_t lane_states_n = 0;
    std::vector<const std::atomic<uint64_t> *> lane_seq_ptrs;
    int pref_lanes = 1;     // max concurrent lanes executing speculative prefetch (0 .. pref_lanes-1)
    bool no_detach_pref = false;

    std::mutex m;
    std::condition_variable cv, done_cv;
    bool stop = false;

    // Urgent queue (highest priority: synchronous misses and Two-Wave async misses; ALL lanes steal from here)
    struct SubJob {
        int shard;
        uint64_t off;
        uint64_t size;
        void * dst;
        const ggml_tensor * w;
        int32_t expert;
    };
    std::vector<SubJob> urgent_jobs;
    size_t urgent_n = 0;
    size_t urgent_next = 0;
    size_t urgent_in_flight = 0;
    bool   urgent_is_async = false;

    // Speculative prefetch queue (lower priority: only lanes < pref_lanes pull from here)
    std::vector<llama_moe_cache_fill> pref_jobs;
    std::vector<std::pair<int, uint64_t>> pref_where;
    size_t pref_stride = 1;
    size_t pref_n_groups = 0;
    size_t pref_next_group = 0;
    std::vector<uint8_t> pref_proj_started;
    std::vector<uint8_t> pref_proj_done;
    uint64_t pref_epoch = 0;
    bool pref_active = false;
    bool pref_abort_proj = false;
    size_t pref_in_flight = 0;
    size_t pref_groups_busy = 0;
    std::vector<int32_t> keep_list;
    bool async_in_flight = false; // true while a speculative prefetch batch has not yet been cancelled/detached/waited
    int async_delay_us = 0;       // debug: how long a background batch waits before it reads

    bool is_kept_expert(int32_t expert_id) const {
        for (int32_t e : keep_list) {
            if (e == expert_id) return true;
        }
        return false;
    }

#ifdef __linux__
    void uring_work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || uring_gen != seen; });
                if (stop) return;
                seen = uring_gen;
            }
            if (async_delay_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(async_delay_us));
            }
            const size_t done = uring->run_async(uring_jobs, uring_where, uring_stride, uring_cancel);
            std::lock_guard<std::mutex> lk(m);
            uring_completed_groups = done;
            uring_active = 0;
            done_cv.notify_all();
        }
    }
#endif

    void work(int lane) {
        static const bool no_prefetch_opt = std::getenv("BMOE_NO_PREFETCH_OPT") != nullptr;
        LaneState & ls = lane_states[lane];
        uint64_t my_pref_epoch = 0;
        size_t   my_pref_group = SIZE_MAX;

        auto drop_my_group = [&]() {
            if (my_pref_group != SIZE_MAX) {
                if (my_pref_epoch == pref_epoch && pref_groups_busy > 0) {
                    --pref_groups_busy;
                }
                my_pref_group = SIZE_MAX;
            }
        };

        auto can_continue_group = [&](size_t g) -> bool {
            if (!pref_active || g >= pref_n_groups || pref_proj_started[g] >= pref_stride) {
                return false;
            }
            if (pref_abort_proj) {
                if (!no_prefetch_opt) {
                    return false;
                }
                return is_kept_expert(pref_jobs[g * pref_stride].expert);
            }
            return true;
        };

        for (;;) {
            SubJob sj{};
            bool do_urgent = false;
            bool do_delay = false;
            uint64_t job_pref_epoch = 0;
            size_t   job_pref_group = 0;
            uint64_t next_seq = 0;

            {
                std::unique_lock<std::mutex> lk(m);
                auto has_work = [&]() -> bool {
                    if (stop) return true;
                    if (urgent_next < urgent_n) return true;
                    if (lane < pref_lanes && pref_active) {
                        if (my_pref_group != SIZE_MAX && my_pref_epoch == pref_epoch && can_continue_group(my_pref_group)) {
                            return true;
                        }
                        if (pref_next_group < pref_n_groups) {
                            return true;
                        }
                    }
                    return false;
                };
                if (my_pref_group != SIZE_MAX && (my_pref_epoch != pref_epoch || !can_continue_group(my_pref_group))) {
                    drop_my_group();
                    done_cv.notify_all();
                }
                cv.wait(lk, has_work);
                if (stop) {
                    drop_my_group();
                    return;
                }

                // Priority 1: Urgent miss sub-jobs (Wave-2 async misses & sync misses; ALL lanes steal!)
                if (urgent_next < urgent_n) {
                    drop_my_group();
                    sj = urgent_jobs[urgent_next++];
                    do_urgent = true;
                    do_delay = urgent_is_async && async_delay_us > 0;
                    ++urgent_in_flight;
                    next_seq = ls.done_seq.load(std::memory_order_relaxed) + 1;
                    ls.busy = true;
                    ls.is_pref = false;
                    ls.inflight_seq = next_seq;
                } else {
                    // Priority 2: Speculative prefetch (only lanes 0 .. pref_lanes-1)
                    if (my_pref_group != SIZE_MAX && (my_pref_epoch != pref_epoch || !can_continue_group(my_pref_group))) {
                        drop_my_group();
                    }
                    size_t g = my_pref_group;
                    if (g == SIZE_MAX) {
                        g = pref_next_group++;
                        my_pref_epoch = pref_epoch;
                        my_pref_group = g;
                        ++pref_groups_busy;
                    }
                    const size_t k = pref_proj_started[g]++;
                    const size_t i = g * pref_stride + k;
                    const llama_moe_cache_fill & f = pref_jobs[i];
                    const uint64_t size = f.w->nb[2];
                    sj = { pref_where[i].first, pref_where[i].second + (uint64_t) f.expert * size, size, f.dst, f.w, f.expert };
                    do_urgent = false;
                    do_delay = (k == 0 && async_delay_us > 0);
                    job_pref_epoch = pref_epoch;
                    job_pref_group = g;
                    ++pref_in_flight;
                    next_seq = ls.done_seq.load(std::memory_order_relaxed) + 1;
                    ls.busy = true;
                    ls.is_pref = true;
                    ls.pref_epoch = job_pref_epoch;
                    ls.pref_group = g;
                    ls.pref_proj = k;
                    ls.inflight_seq = next_seq;
                }
            }

            if (do_delay) {
                std::this_thread::sleep_for(std::chrono::microseconds(async_delay_us));
            }
            if (readers[sj.shard]->read(lane, sj.dst, sj.off, sj.size) < 0) {
                // a slot left half-written would compute garbage: there is no answer to give
                fprintf(stderr, "bmoe: cache fill: read failed for %s expert %d\n", ggml_get_name(sj.w), sj.expert);
                abort();
            }
            // Publish read completion BEFORE taking mutex so lock-free atomic pollers see it immediately
            ls.done_seq.store(next_seq, std::memory_order_release);

            {
                std::lock_guard<std::mutex> lk(m);
                ls.busy = false;
                if (do_urgent) {
                    --urgent_in_flight;
                } else {
                    --pref_in_flight;
                    if (job_pref_epoch == pref_epoch) {
                        const uint8_t cur_done = pref_proj_done[job_pref_group];
                        pref_proj_done[job_pref_group] = (uint8_t) std::min<size_t>((size_t) cur_done + 1, 255);
                        if (!can_continue_group(job_pref_group)) {
                            drop_my_group();
                        }
                    } else {
                        // Detached or superseded by a newer batch; do NOT touch new epoch's pref_proj_done!
                        my_pref_group = SIZE_MAX;
                    }
                }
                done_cv.notify_all();
            }
        }
    }

    bool all_idle_locked() const {
#ifdef __linux__
        if (uring) {
            return uring_active == 0;
        }
#endif
        const bool pref_drained = (!pref_active || pref_next_group >= pref_n_groups) &&
                                  pref_in_flight == 0 && pref_groups_busy == 0;
        return urgent_next == urgent_n && urgent_in_flight == 0 && pref_drained;
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(m);
        done_cv.wait(lk, [&] { return all_idle_locked(); });
#ifdef __linux__
        if (uring) {
            uring_async_in_flight = false;
            return;
        }
#endif
        pref_active = false;
        async_in_flight = false;
    }

    void wait_urgent_and_lanes(const MoeCacheWaitLanes * wl) {
#ifdef __linux__
        if (uring) {
            wait_idle();
            return;
        }
#endif
        auto lanes_ready = [&]() -> bool {
            if (wl == nullptr) return true;
            for (int32_t i = 0; i < wl->count; ++i) {
                const int32_t l = wl->lanes[i];
                if (l >= 0 && (size_t) l < lane_states_n) {
                    if (lane_states[l].done_seq.load(std::memory_order_acquire) < wl->seqs[i]) {
                        return false;
                    }
                }
            }
            return true;
        };
        std::unique_lock<std::mutex> lk(m);
        done_cv.wait(lk, [&] {
            return urgent_next == urgent_n && urgent_in_flight == 0 && lanes_ready();
        });
    }

    bool locate(const ggml_tensor * w, std::pair<int, uint64_t> & out) {
        auto it = base.find(w);
        if (it == base.end()) {
            const std::string name = ggml_get_name(w);
            const auto o = off.off_by_name.find(name);
            const auto f = off.file_by_name.find(name);
            if (o == off.off_by_name.end() || f == off.file_by_name.end()) {
                return false;
            }
            it = base.emplace(w, std::make_pair(f->second, o->second)).first;
        }
        out = it->second;
        return true;
    }

    void build_sync_subjobs(const llama_moe_cache_fill * f, size_t n, std::vector<SubJob> & out) {
        static const bool split_sync_reads = []() {
            const char * env = std::getenv("BMOE_SPLIT_SYNC_READS");
            return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
        }();
        out.clear();
        const size_t n_lanes = lanes.size();
        const bool split_small = split_sync_reads && n > 0 && n < n_lanes;
        for (size_t i = 0; i < n; ++i) {
            std::pair<int, uint64_t> loc;
            if (!locate(f[i].w, loc)) {
                fprintf(stderr, "bmoe: cache fill: no file offset for %s\n", ggml_get_name(f[i].w));
                abort();
            }
            const uint64_t size = f[i].w->nb[2];
            const uint64_t base_off = loc.second + (uint64_t) f[i].expert * size;
            if (split_small && size >= 262144ULL) {
                const uint64_t align_mask = std::max<uint64_t>(4096ULL, readers[loc.first]->align()) - 1ULL;
                const uint64_t half = (size / 2ULL) & ~align_mask;
                if (half > 0 && half < size) {
                    out.push_back({ loc.first, base_off, half, f[i].dst, f[i].w, f[i].expert });
                    out.push_back(
                        { loc.first, base_off + half, size - half, (uint8_t *) f[i].dst + half, f[i].w, f[i].expert });
                    continue;
                }
            }
            out.push_back({ loc.first, base_off, size, f[i].dst, f[i].w, f[i].expert });
        }
    }

    void run_combined(const llama_moe_cache_fill * sync_f,
                      size_t n_sync,
                      const llama_moe_cache_fill * pref_f,
                      size_t n_pref,
                      size_t pref_stride_in) {
        if (n_sync == 0) {
            run(pref_f, n_pref, true);
            return;
        }
        if (n_pref == 0) {
            run(sync_f, n_sync, false);
            return;
        }
#ifdef __linux__
        if (uring) {
            run(sync_f, n_sync, false);
            run(pref_f, n_pref, true);
            return;
        }
#endif
        wait_idle(); // previous batch finishes completely before we touch shared job vectors

        std::vector<SubJob> next_urgent;
        build_sync_subjobs(sync_f, n_sync, next_urgent);

        std::vector<llama_moe_cache_fill> next_pref(pref_f, pref_f + n_pref);
        std::vector<std::pair<int, uint64_t>> next_where(n_pref);
        for (size_t i = 0; i < n_pref; ++i) {
            if (!locate(next_pref[i].w, next_where[i])) {
                fprintf(stderr, "bmoe: cache fill: no file offset for %s\n", ggml_get_name(next_pref[i].w));
                abort();
            }
        }
        const size_t stride = (pref_stride_in > 0 && n_pref % pref_stride_in == 0) ? pref_stride_in : 1;
        if (async_delay_us > 0) {
            for (const llama_moe_cache_fill & j : next_pref) {
                memset(j.dst, 0xff, j.w->nb[2]);
            }
        }
        {
            std::lock_guard<std::mutex> lk(m);
            urgent_jobs.swap(next_urgent);
            urgent_n = urgent_jobs.size();
            urgent_next = 0;
            urgent_is_async = false;

            pref_jobs.swap(next_pref);
            pref_where.swap(next_where);
            pref_stride = stride;
            pref_n_groups = n_pref / stride;
            pref_next_group = 0;
            pref_proj_started.assign(pref_n_groups, 0);
            pref_proj_done.assign(pref_n_groups, 0);
            pref_groups_busy = 0;
            pref_abort_proj = false;
            ++pref_epoch;
            pref_active = (pref_n_groups > 0);
            async_in_flight = pref_active;
        }
        cv.notify_all();
        wait_urgent_and_lanes(nullptr);
    }

    void detach_async(MoeCacheDetachReq & req) {
#ifdef __linux__
        if (uring) {
            req.n_out = SIZE_MAX;
            return;
        }
#endif
        std::lock_guard<std::mutex> lk(m);
        if (!async_in_flight || pref_stride != req.expected_stride || pref_n_groups == 0) {
            req.n_out = SIZE_MAX;
            return;
        }
        const uint64_t cur_epoch = pref_epoch;
        // Stop all unstarted groups and all next projections (k+1..) immediately without blocking!
        pref_active = false;
        pref_abort_proj = false;
        pref_groups_busy = 0;
        ++pref_epoch;
        async_in_flight = false;

        const size_t n_out = std::min(pref_n_groups, req.max_groups);
        for (size_t g = 0; g < n_out; ++g) {
            req.completed_out[g]     = pref_proj_done[g];
            req.inflight_lane_out[g] = -1;
            req.inflight_proj_out[g] = 0;
            req.inflight_seq_out[g]  = 0;
        }
        // Snapshot at most pref_lanes lanes currently inside FileReader::read() for cur_epoch
        for (size_t l = 0; l < lane_states_n; ++l) {
            const LaneState & ls = lane_states[l];
            if (ls.busy && ls.is_pref && ls.pref_epoch == cur_epoch) {
                const size_t g = ls.pref_group;
                if (g < n_out) {
                    req.inflight_lane_out[g] = (int32_t) l;
                    req.inflight_proj_out[g] = (uint8_t) ls.pref_proj;
                    req.inflight_seq_out[g]  = ls.inflight_seq;
                }
            }
        }
        req.n_out = n_out;
    }

    void run(const llama_moe_cache_fill * f, size_t n, bool async) {
        // Wait-only call: wait for ALL in-flight work (urgent + prefetch + detached) to finish completely.
        if (!async && n == 0) {
            wait_idle();
            return;
        }

        // Control sentinels (async == false, n == 1, f[0].w == nullptr, negative expert magic code)
        if (!async && n == 1 && f[0].w == nullptr && f[0].expert < 0) {
            if (f[0].expert == -1) {
                wait_urgent_and_lanes(static_cast<const MoeCacheWaitLanes *>(f[0].dst));
                return;
            }
            if (f[0].expert == -2) {
                auto * caps = static_cast<MoeCacheDetachCaps *>(f[0].dst);
                if (caps != nullptr) {
#ifdef __linux__
                    if (uring) {
                        caps->magic = 0;
                        return;
                    }
#endif
                    caps->magic              = kMoeCacheDetachMagic;
                    caps->n_lanes            = (int32_t) lane_states_n;
                    caps->pref_lanes         = pref_lanes;
                    caps->lane_done_seq_ptrs = lane_seq_ptrs.data();
                }
                return;
            }
            if (f[0].expert == -3) {
                if (f[0].dst != nullptr) {
                    detach_async(*static_cast<MoeCacheDetachReq *>(f[0].dst));
                }
                return;
            }
            return;
        }

        // Detect coalesced sync + async prefetch sentinel (w == nullptr, expert >= 0)
        if (!async && n > 0) {
            for (size_t i = 0; i < n; ++i) {
                if (f[i].w == nullptr) {
                    const size_t n_sync = i;
                    const size_t p_stride = f[i].expert > 0 ? (size_t) f[i].expert : 1;
                    run_combined(f, n_sync, f + i + 1, n - i - 1, p_stride);
                    return;
                }
            }
        }

        // Detect force-stride-1 async sentinel ({ nullptr, 1, nullptr }): launches individual Wave-2 miss
        // projections into the URGENT queue across ALL lanes without blocking on detached prefetch lanes!
        bool force_stride_1 = false;
        if (async && n >= 1 && f[0].w == nullptr && f[0].expert == 1) {
            force_stride_1 = true;
            f += 1;
            n -= 1;
            if (n == 0) {
                return;
            }
        }

#ifdef __linux__
        if (uring) {
            wait_idle();
            if (n == 0) {
                return;
            }
            uring_jobs.assign(f, f + n);
            uring_where.resize(n);
            for (size_t i = 0; i < n; ++i) {
                if (!locate(uring_jobs[i].w, uring_where[i])) {
                    fprintf(stderr, "bmoe: cache fill: no file offset for %s\n", ggml_get_name(uring_jobs[i].w));
                    abort();
                }
            }
            size_t stride = 1;
            if (async && !force_stride_1 && n > 1) {
                const int32_t e0 = uring_jobs[0].expert;
                size_t run_len = 1;
                while (run_len < n && uring_jobs[run_len].expert == e0) {
                    ++run_len;
                }
                if (run_len > 1 && n % run_len == 0) {
                    stride = run_len;
                }
            }
            if (async && async_delay_us > 0) {
                for (const llama_moe_cache_fill & j : uring_jobs) {
                    memset(j.dst, 0xff, j.w->nb[2]);
                }
            }
            if (!async) {
                // Zero thread wakeup, zero mutex: execute sync misses directly at full QD=16 on caller thread
                uring->run_sync(uring_jobs, uring_where);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(m);
                uring_stride = stride;
                uring_n_groups = n / stride;
                uring_cancel.store(false, std::memory_order_release);
                uring_completed_groups = 0;
                uring_async_in_flight = true;
                uring_active = 1;
                ++uring_gen;
            }
            cv.notify_one();
            return;
        }
#endif

        // Urgent async Wave-2 misses: NEVER wait for detached prefetch lanes!
        // Reserved lanes (pref_lanes .. n_lanes-1) start at t=0 us; detached lanes steal as soon as their 1 pread ends.
        if (async && force_stride_1) {
            std::vector<SubJob> next_urgent;
            build_sync_subjobs(f, n, next_urgent);
            if (async_delay_us > 0) {
                for (size_t i = 0; i < n; ++i) {
                    memset(f[i].dst, 0xff, f[i].w->nb[2]);
                }
            }
            {
                std::unique_lock<std::mutex> lk(m);
                done_cv.wait(lk, [&] { return urgent_next == urgent_n && urgent_in_flight == 0; });
                urgent_jobs.swap(next_urgent);
                urgent_n = urgent_jobs.size();
                urgent_next = 0;
                urgent_is_async = true;
            }
            cv.notify_all();
            return;
        }

        // Synchronous fills: wait for all prior fills to land first, then execute on ALL lanes
        if (!async) {
            wait_idle();
            if (n == 0) {
                return;
            }
            std::vector<SubJob> next_urgent;
            build_sync_subjobs(f, n, next_urgent);
            {
                std::lock_guard<std::mutex> lk(m);
                urgent_jobs.swap(next_urgent);
                urgent_n = urgent_jobs.size();
                urgent_next = 0;
                urgent_is_async = false;
            }
            cv.notify_all();
            wait_urgent_and_lanes(nullptr);
            return;
        }

        // Speculative async prefetch batch:
        // When detached prefetch is enabled (!no_detach_pref), do NOT block waiting on detached lanes from
        // an earlier layer — any in-flight detached lane already copied its SubJob onto its stack and will
        // see my_epoch != pref_epoch upon finishing its single read, then join the new prefetch batch!
        if (no_detach_pref) {
            wait_idle();
        }
        if (n == 0) {
            return;
        }

        std::vector<llama_moe_cache_fill> next_pref(f, f + n);
        std::vector<std::pair<int, uint64_t>> next_where(n);
        for (size_t i = 0; i < n; ++i) {
            if (!locate(next_pref[i].w, next_where[i])) {
                fprintf(stderr, "bmoe: cache fill: no file offset for %s\n", ggml_get_name(next_pref[i].w));
                abort();
            }
        }
        // Group consecutive fills belonging to the same expert so cancellation/detach tracks per-expert progress.
        size_t stride = 1;
        if (n > 1) {
            const int32_t e0 = next_pref[0].expert;
            size_t run_len = 1;
            while (run_len < n && next_pref[run_len].expert == e0) {
                ++run_len;
            }
            if (run_len > 1 && n % run_len == 0) {
                stride = run_len;
            }
        }
        if (async_delay_us > 0) {
            for (const llama_moe_cache_fill & j : next_pref) {
                memset(j.dst, 0xff, j.w->nb[2]);
            }
        }
        {
            std::lock_guard<std::mutex> lk(m);
            pref_jobs.swap(next_pref);
            pref_where.swap(next_where);
            pref_stride = stride;
            pref_n_groups = n / stride;
            pref_next_group = 0;
            pref_proj_started.assign(pref_n_groups, 0);
            pref_proj_done.assign(pref_n_groups, 0);
            pref_groups_busy = 0;
            pref_abort_proj = false;
            ++pref_epoch;
            pref_active = (pref_n_groups > 0);
            async_in_flight = pref_active;
        }
        cv.notify_all();
    }

    size_t cancel_async(size_t expected_stride,
                        const int32_t * keep_ids,
                        size_t n_keep,
                        uint8_t * completed_out,
                        size_t max_groups) {
#ifdef __linux__
        if (uring) {
            if (!uring_async_in_flight) {
                wait_idle();
                return SIZE_MAX;
            }
            if (uring_stride != expected_stride || uring_n_groups == 0) {
                wait_idle();
                return SIZE_MAX;
            }
            uring_cancel.store(true, std::memory_order_release);
            wait_idle();
            const size_t n_out = std::min(uring_n_groups, max_groups);
            const size_t done = std::min(uring_completed_groups, n_out);
            const uint8_t full = (uint8_t) std::min<size_t>(expected_stride, 255);
            for (size_t g = 0; g < n_out; ++g) {
                completed_out[g] = g < done ? full : 0;
            }
            return n_out;
        }
#endif
        static const bool no_proj_abort = std::getenv("BMOE_NO_PROJ_ABORT") != nullptr;
        static const bool no_prefetch_opt = std::getenv("BMOE_NO_PREFETCH_OPT") != nullptr;
        std::unique_lock<std::mutex> lk(m);
        if (!async_in_flight || pref_stride != expected_stride || pref_n_groups == 0) {
            done_cv.wait(lk, [&] { return all_idle_locked(); });
            pref_active = false;
            async_in_flight = false;
            return SIZE_MAX;
        }
        // Stop any lane from starting a new prefetch group
        pref_next_group = pref_n_groups;
        if (no_prefetch_opt) {
            keep_list.clear();
            if (keep_ids != nullptr && n_keep > 0) {
                keep_list.assign(keep_ids, keep_ids + n_keep);
            }
        }
        if (!no_proj_abort) {
            pref_abort_proj = true;
            if (!no_prefetch_opt) {
                pref_active = false;
            }
        }
        // Keep pref_epoch unchanged while waiting so finishing lanes record their completed projections in pref_proj_done
        done_cv.wait(lk, [&] {
            return pref_in_flight == 0 && (pref_active ? pref_groups_busy == 0 : true);
        });
        pref_active = false;
        pref_abort_proj = false;
        pref_groups_busy = 0;
        async_in_flight = false;

        const size_t n_out = std::min(pref_n_groups, max_groups);
        for (size_t g = 0; g < n_out; ++g) {
            if (!no_prefetch_opt) {
                completed_out[g] = pref_proj_done[g];
            } else {
                completed_out[g] =
                    (pref_proj_done[g] >= pref_stride) ? (uint8_t) std::min<size_t>(pref_stride, 255) : 0;
            }
        }
        ++pref_epoch;
        return n_out;
    }

    static void cb(void * ud, const llama_moe_cache_fill * f, size_t n, bool async) {
        static_cast<Impl *>(ud)->run(f, n, async);
    }

    static size_t cancel_cb(void * ud,
                            size_t expected_stride,
                            const int32_t * keep_ids,
                            size_t n_keep,
                            uint8_t * completed_out,
                            size_t max_groups) {
        return static_cast<Impl *>(ud)->cancel_async(expected_stride, keep_ids, n_keep, completed_out, max_groups);
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
#ifdef __linux__
        if (uring_thread.joinable()) {
            uring_thread.join();
        }
#endif
        for (auto & t : lanes) {
            t.join();
        }
        // Detach callbacks from llama_context after all worker threads have exited so llama_moe_cache
        // never dereferences freed CacheFill::Impl or lane_seq_ptrs during its own destructor.
        if (installed_ctx != nullptr) {
            llama_set_moe_cache_fill(installed_ctx, nullptr, nullptr, 1);
            installed_ctx = nullptr;
        }
    }
};

CacheFill::CacheFill(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CacheFill::~CacheFill() = default;

std::unique_ptr<CacheFill>
CacheFill::install(llama_context * ctx, const std::string & model_path, int lanes, int async_delay_us) {
    if (ctx == nullptr || lanes <= 0) {
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    impl->async_delay_us = async_delay_us;
    impl->no_detach_pref = std::getenv("BMOE_NO_DETACH_PREF") != nullptr;
    const int default_pref_lanes = (lanes >= 4) ? 3 : std::max(1, lanes - 1);
    if (const char * env_pl = std::getenv("BMOE_PREF_LANES"); env_pl != nullptr && *env_pl != '\0') {
        char * end = nullptr;
        const long long v = std::strtoll(env_pl, &end, 10);
        if (end != env_pl) {
            impl->pref_lanes = (int) std::clamp<long long>(v, 1, lanes);
        } else {
            impl->pref_lanes = impl->no_detach_pref ? lanes : default_pref_lanes;
        }
    } else if (impl->no_detach_pref) {
        impl->pref_lanes = lanes;
    } else {
        impl->pref_lanes = default_pref_lanes;
    }
    impl->off = read_gguf_offsets(model_path.c_str());
    if (impl->off.shard_paths.empty()) {
        return nullptr;
    }
    bool all_direct = true;
    size_t dst_align = 1;
    for (const auto & path : impl->off.shard_paths) {
        auto r = std::make_unique<FileReader>();
        if (!r->open(path, lanes, /*direct=*/true, /*max_read=*/8u << 20)) {
            return nullptr;
        }
        all_direct = all_direct && r->direct();
        dst_align = std::max(dst_align, r->buffer_align());
        impl->readers.push_back(std::move(r));
    }

    bool use_uring = false;
#ifdef __linux__
    // io_uring regressed on LUKS dm-crypt vs 4-thread FileReader; keep opt-in only via BMOE_USE_IO_URING=1
    if (all_direct && std::getenv("BMOE_USE_IO_URING") != nullptr) {
        auto u = std::make_unique<UringEngine>();
        if (u->init(impl->off.shard_paths, 4096)) {
            impl->uring = std::move(u);
            // Release FileReader bounce buffers since io_uring owns all reads
            impl->readers.clear();
            impl->uring_thread = std::thread([p = impl.get()] { p->uring_work(); });
            use_uring = true;
            fprintf(stderr, "bmoe: cache fill: io_uring O_DIRECT enabled (sync QD=%d, async groups=%d)\n",
                    UringEngine::kSyncQD, UringEngine::kAsyncMaxGroups);
        }
    }
#endif
    if (!use_uring) {
        impl->lane_states = std::make_unique<Impl::LaneState[]>((size_t) lanes);
        impl->lane_states_n = (size_t) lanes;
        impl->lane_seq_ptrs.resize((size_t) lanes);
        for (int i = 0; i < lanes; ++i) {
            impl->lane_seq_ptrs[(size_t) i] = &impl->lane_states[(size_t) i].done_seq;
        }
        for (int i = 0; i < lanes; ++i) {
            impl->lanes.emplace_back([p = impl.get(), i] { p->work(i); });
        }
    }

    if (!llama_set_moe_cache_fill(ctx, &Impl::cb, impl.get(), dst_align)) {
        return nullptr;
    }
    impl->installed_ctx = ctx;
    llama_set_moe_cache_fill_cancel(ctx, &Impl::cancel_cb);
    return std::unique_ptr<CacheFill>(new CacheFill(std::move(impl)));
}

} // namespace bmoe
