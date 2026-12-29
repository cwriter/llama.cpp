#include "host-kv.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <map>
#include <mutex>

namespace esimd = sycl::ext::intel::esimd;

static constexpr int32_t HOST_KV_NONE = -1;
static constexpr int32_t HOST_KV_BUSY = -2; // a thread is writing the slot

static std::mutex                                       host_kv_mutex;
static std::map<const void *, ggml_sycl_host_kv_window> host_kv_windows; // by the data of the owning tensor

void ggml_sycl_host_kv_init(const ggml_tensor * t, queue_ptr stream) {
    static const int n_want = ggml_sycl_get_env("GGML_SYCL_HOST_KV_WINDOW", 32768);
    if (n_want <= 0 || t->view_src != nullptr || t->type != GGML_TYPE_Q8_0 || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
        t->nb[1] % 16 != 0 || t->ne[1] * t->ne[2] > INT32_MAX) {
        return;
    }
    const int64_t n_rows = t->ne[1] * t->ne[2];
    int64_t n = 1;
    while (n < n_want && n < n_rows) {
        n *= 2;
    }
    ggml_sycl_host_kv_window w;
    w.mask        = (int32_t) (n - 1);
    w.n_cells     = (int32_t) t->ne[1];
    w.stream_step = (int32_t) (n / t->ne[2]);
    w.row         = t->nb[1];
    w.data        = (char *) ggml_sycl_malloc_device(n * w.row, *stream, GGML_SYCL_MEM_BUFFER);
    w.tag         = (int32_t *) ggml_sycl_malloc_device(n * sizeof(int32_t), *stream, GGML_SYCL_MEM_BUFFER);
    if (!w.data || !w.tag) {
        GGML_ABORT("%s: can't allocate the window of %s (GGML_SYCL_HOST_KV_WINDOW)\n", __func__, t->name);
    }
    stream->fill(w.tag, HOST_KV_NONE, n).wait();

    std::lock_guard<std::mutex> lock(host_kv_mutex);
    host_kv_windows[t->data] = w;
}

template <typename F> static void host_kv_for_each(const void * base, size_t size, F f) {
    std::lock_guard<std::mutex> lock(host_kv_mutex);
    const char * end = (const char *) base + size;
    for (auto it = host_kv_windows.lower_bound(base); it != host_kv_windows.end() && (const char *) it->first < end;) {
        it = f(it);
    }
}

void ggml_sycl_host_kv_free(const void * base, size_t size, queue_ptr stream) {
    host_kv_for_each(base, size, [&](auto it) {
        ggml_sycl_free_device(it->second.data, *stream);
        ggml_sycl_free_device(it->second.tag, *stream);
        return host_kv_windows.erase(it);
    });
}

void ggml_sycl_host_kv_invalidate(const void * base, size_t size, queue_ptr stream) {
    host_kv_for_each(base, size, [&](auto it) {
        stream->fill(it->second.tag, HOST_KV_NONE, (size_t) it->second.mask + 1);
        return ++it;
    });
}

bool ggml_sycl_host_kv_get(const ggml_tensor * t, ggml_sycl_host_kv_window & w, int32_t & strm) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    if (!ggml_sycl_is_host_kv(root)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(host_kv_mutex);
        const auto it = host_kv_windows.find(root->data);
        if (it == host_kv_windows.end()) {
            return false;
        }
        w = it->second;
    }
    const size_t offs   = (const char *) t->data - (const char *) root->data;
    const size_t stride = w.row * w.n_cells;
    if (t->nb[1] != w.row || offs % stride != 0) {
        return false;
    }
    strm = (int32_t) (offs / stride);
    return true;
}

bool ggml_sycl_host_kv_can_store_rows(const ggml_tensor * dst) {
    return ggml_sycl_is_host_kv(dst) && dst->type == GGML_TYPE_Q8_0 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
           dst->nb[1] == ggml_row_size(dst->type, dst->ne[0]) && dst->nb[1] % sizeof(uint32_t) == 0 && dst->nb[1] >= 64 &&
           ggml_is_contiguous(dst->src[1]) && dst->ne[1] <= INT32_MAX;
}

template <int N> ESIMD_INLINE void host_kv_copy_blocks(const char * src, char * dst, int & o, int n) {
    using namespace esimd;
    for (; o + N * 4 <= n; o += N * 4) {
        // kernel-lint: load1  # the tail of a cache row, or tags at hashed slots
        block_store<uint32_t, N>((uint32_t *) (dst + o), block_load<uint32_t, N>((const uint32_t *) (src + o), element_aligned_tag{}),
                                 element_aligned_tag{});
    }
}

// n bytes, a multiple of 4
ESIMD_INLINE void host_kv_copy(const char * src, char * dst, int n) {
    int o = 0;
    host_kv_copy_blocks<64>(src, dst, o, n);
    host_kv_copy_blocks<16>(src, dst, o, n);
    host_kv_copy_blocks<8>(src, dst, o, n);
    host_kv_copy_blocks<1>(src, dst, o, n);
}

// the row data is visible to every thread before the tag that announces it
ESIMD_INLINE void host_kv_publish(int32_t * tag, int32_t row) {
    using namespace esimd;
    fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
    atomic_update<atomic_op::xchg, int32_t, 1>(tag, simd<uint32_t, 1>(0), simd<int32_t, 1>(row));
}

template <typename TIdx>
static void host_kv_store_rows(const ggml_tensor * dst, const char * rows, queue_ptr stream) {
    ggml_sycl_host_kv_window w;
    int32_t                  strm0 = 0;
    const bool               win   = ggml_sycl_host_kv_get(dst, w, strm0);
    if (!win) {
        // possibly a view the window cannot follow
        const ggml_tensor * root = dst->view_src ? dst->view_src : dst;
        ggml_sycl_host_kv_invalidate(root->data, ggml_nbytes(root), stream);
    }
    char *       out    = (char *) dst->data;
    const TIdx * idx    = (const TIdx *) dst->src[1]->data;
    const int    row    = (int) dst->nb[1];
    const size_t n_rows = ggml_nelements(dst->src[1]);
    stream->parallel_for(sycl::nd_range<1>(n_rows, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using namespace esimd;
        const size_t  i   = it.get_global_id(0);
        const int32_t c   = (int32_t) simd<TIdx, 1>(block_load<TIdx, 1>(idx + i, element_aligned_tag{}))[0];
        if (win) {
            int32_t cell = c;
            int32_t strm = strm0;
            while (cell >= w.n_cells) {
                cell -= w.n_cells;
                ++strm;
            }
            const int32_t slot = (cell + strm * w.stream_step) & w.mask;
            int32_t *     tag  = w.tag + slot;
            // two rows of one batch can share a slot, the second to come leaves it alone
            const simd<int32_t, 1> old = atomic_update<atomic_op::xchg, int32_t, 1>(tag, simd<uint32_t, 1>(0), simd<int32_t, 1>(HOST_KV_BUSY));
            if (old[0] != HOST_KV_BUSY) {
                host_kv_copy(rows + i * row, w.data + (size_t) slot * w.row, row);
                host_kv_publish(tag, strm * w.n_cells + cell);
            }
        }

        // Over the bus a store that covers a part of a 64-byte line is about 8 times slower than one of whole lines. In
        // a run of consecutive rows, whose data is consecutive in rows too, each row writes the lines that start in it.
        const bool        prev = i > 0 && (int32_t) simd<TIdx, 1>(block_load<TIdx, 1>(idx + i - 1, element_aligned_tag{}))[0] == c - 1;
        const bool        next = i + 1 < n_rows && (int32_t) simd<TIdx, 1>(block_load<TIdx, 1>(idx + i + 1, element_aligned_tag{}))[0] == c + 1;
        char * const      to   = out + (size_t) c * row;
        const int         head = (int) (-(uintptr_t) to & 63);
        const int         tail = (int) (-(uintptr_t) (to + row) & 63);
        const int         end  = next ? row + tail : row;
        if (!prev) {
            host_kv_copy(rows + i * row, to, head);
        }
        if (head < end) {
            host_kv_copy(rows + i * row + head, to + head, end - head);
        }
    });
}

void ggml_sycl_host_kv_store_rows(const ggml_tensor * dst, const char * rows, queue_ptr stream) {
    if (dst->src[1]->type == GGML_TYPE_I64) {
        host_kv_store_rows<int64_t>(dst, rows, stream);
    } else {
        host_kv_store_rows<int32_t>(dst, rows, stream);
    }
}

// kernel-lint-scope: load1  # the tail of a cache row, or tags at hashed slots
void ggml_sycl_host_kv_fetch(const ggml_tensor * K, const ggml_sycl_host_kv_window & wk, const ggml_tensor * V,
                             const ggml_sycl_host_kv_window & wv, int32_t strm, const ggml_tensor * lists, queue_ptr stream) {
    constexpr int CPT = 4; // cells per thread
    const char *  src[2] = { (const char *) K->data, (const char *) V->data };
    const size_t  nb3[2] = { K->nb[3], V->nb[3] };
    const ggml_sycl_host_kv_window win[2] = { wk, wv };

    const char * lst   = (const char *) lists->data;
    const size_t nb1   = lists->nb[1];
    const size_t nb2   = lists->nb[2];
    const int    width = (int) lists->ne[0];
    const int    n_kv  = (int) K->ne[1];
    const size_t n_thr = (width + CPT - 1) / CPT;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(lists->ne[2], lists->ne[1], n_thr), sycl::range<3>(1, 1, 1)),
                         [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        using namespace esimd;
        const int s     = it.get_global_id(0);
        const int t     = it.get_global_id(1);
        const int first = (int) it.get_global_id(2) * CPT;

        const simd<uint32_t, CPT> off(0, sizeof(int32_t));
        const simd<int32_t, CPT>  n(0, 1);
        const simd_mask<CPT>      in   = n + first < width;
        const simd<int32_t, CPT>  cell = gather<int32_t, CPT>((const int32_t *) (lst + t * nb1 + s * nb2) + first, off, in);
        const simd_mask<CPT>      ok   = in & (cell >= 0) & (cell < n_kv);
        for (int m = 0; m < 2; ++m) {
            const ggml_sycl_host_kv_window & w    = win[m];
            const simd<int32_t, CPT>         row  = cell + (strm + s) * w.n_cells;
            const simd<int32_t, CPT>         slot = (cell + (strm + s) * w.stream_step) & w.mask;
            const simd<int32_t, CPT>         tags = gather<int32_t, CPT>(w.tag, simd<uint32_t, CPT>(slot) * 4, ok);
            const simd_mask<CPT>             miss = ok & (tags != row);
            for (int c = 0; c < CPT; ++c) {
                if (!miss[c] || tags[c] == HOST_KV_BUSY) {
                    continue;
                }
                int32_t *              tag = w.tag + slot[c];
                const simd<int32_t, 1> old = atomic_update<atomic_op::cmpxchg, int32_t, 1>(
                    tag, simd<uint32_t, 1>(0), simd<int32_t, 1>(HOST_KV_BUSY), simd<int32_t, 1>((int32_t) tags[c]));
                if (old[0] != tags[c]) {
                    continue; // another listed cell took the slot, this one is read from the host
                }
                host_kv_copy(src[m] + (size_t) cell[c] * w.row + s * nb3[m], w.data + (size_t) slot[c] * w.row, (int) w.row);
                host_kv_publish(tag, row[c]);
            }
        }
    });
}
