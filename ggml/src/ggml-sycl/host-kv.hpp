#ifndef GGML_SYCL_HOST_KV_HPP
#define GGML_SYCL_HOST_KV_HPP

#include "common.hpp"

// K/V caches in pinned host memory (the _HostUSM buffer types). The host copy is always complete. A window in device
// memory holds some of the rows: row g of the tensor can only be in slot(g), and it is there exactly when the tag of
// that slot is g. So a window that misses costs time, never a wrong value.
//
// Every write to such a tensor has to go through ggml_sycl_host_kv_store_rows(), which writes both copies, or be
// followed by ggml_sycl_host_kv_invalidate().

struct ggml_sycl_host_kv_window {
    char *    data = nullptr;  // [mask + 1] rows
    int32_t * tag  = nullptr;  // [mask + 1] the row in each slot, negative: none
    int32_t   mask = 0;        // slots - 1
    int32_t   n_cells = 0;     // rows of one stream
    int32_t   stream_step = 0; // slots between equal cells of two streams, so that short sequences do not collide
    size_t    row  = 0;        // bytes
};

bool ggml_sycl_is_host_kv(const ggml_tensor * t);

// at the allocation of a buffer's tensor: makes its window (GGML_SYCL_HOST_KV_WINDOW slots, 0 = none)
void ggml_sycl_host_kv_init(const ggml_tensor * t, queue_ptr stream);
// drops the windows of the tensors in [base, base + size)
void ggml_sycl_host_kv_free(const void * base, size_t size, queue_ptr stream);
// empties them, in the order of the queue
void ggml_sycl_host_kv_invalidate(const void * base, size_t size, queue_ptr stream);

// the window of the tensor that t views and the stream that t starts at. false: no window, or t is no view of whole rows
bool ggml_sycl_host_kv_get(const ggml_tensor * t, ggml_sycl_host_kv_window & w, int32_t & strm);

// dst rows idx[i] = row i of rows, for the SET_ROWS node dst
bool ggml_sycl_host_kv_can_store_rows(const ggml_tensor * dst);
void ggml_sycl_host_kv_store_rows(const ggml_tensor * dst, const char * rows, queue_ptr stream);

// brings the listed cells of K and V into their windows. lists: [width, tokens, streams], the first stream is strm
void ggml_sycl_host_kv_fetch(const ggml_tensor * K, const ggml_sycl_host_kv_window & wk, const ggml_tensor * V,
                             const ggml_sycl_host_kv_window & wv, int32_t strm, const ggml_tensor * lists, queue_ptr stream);

#endif  // GGML_SYCL_HOST_KV_HPP
