#ifndef GGML_SYCL_FATTN_SPARSE_HPP
#define GGML_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// op_params[4] of a node whose K/V were gathered: the visible cells come first and every slot after
// them is masked, so a kernel may scan the mask for where the visible cells end
#define GGML_SYCL_FATTN_GATHERED (-1)

// Gather the K/V rows selected by a sparse mask and re-dispatch the dense
// kernels onto them. Returns false if the caller should use the dense path.
bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// True when ggml_sycl_flash_attn_ext_sparse() takes this node.
bool ggml_sycl_fattn_sparse_applies(const ggml_tensor * dst);
bool ggml_sycl_fattn_sparse_graph_compatible(int device, const ggml_tensor * dst);

// Bytes after dst->data the gathered node uses (its output and kernel scratch), 0 if the path does not apply.
size_t ggml_sycl_fattn_sparse_alloc_size(const ggml_tensor * dst);

// The most the gathered node of dst uses for any batch the path takes over at most n_kv cells, 0 if none.
size_t ggml_sycl_fattn_sparse_max_alloc_size(const ggml_tensor * dst, int64_t n_kv);
// K and V can be gathered by ggml_sycl_fattn_gather_rows
bool ggml_sycl_fattn_can_gather_kv(const ggml_tensor * K, const ggml_tensor * V);

// Copy rows of src into dst as [ne0, n_rows, ne2, n_slices]. Slice s reads rows[s*n_rows ... s*n_rows + n_rows - 1].
// Padding is zeroed: a row < 0, or a slot at or past *count if count is not null.
void ggml_sycl_fattn_gather_rows(dpct::queue_ptr stream, const ggml_tensor * src, uint8_t * dst,
                                 const int32_t * rows, const int32_t * count, int64_t n_rows, int64_t n_slices);

// Shallow copy of t that points to a buffer filled by ggml_sycl_fattn_gather_rows
ggml_tensor ggml_sycl_fattn_gathered_view(const ggml_tensor * t, void * data, int64_t n_rows, int64_t n_slices);

#endif // GGML_SYCL_FATTN_SPARSE_HPP
