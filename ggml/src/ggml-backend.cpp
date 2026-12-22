// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <climits>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        // a buffer type may report less than ggml_nbytes for a tensor it stores in a compact
        // layout; its set_tensor/get_tensor/cpy_tensor then own the conversion, and every
        // allocation decision goes through this size, so ggml-alloc stays consistent

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_max_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    const size_t size = ggml_backend_buft_get_alloc_size(buft, tensor);
    // get_max_alloc_size is optional, defaults to get_alloc_size
    if (buft->iface.get_max_alloc_size) {
        const size_t size_max = buft->iface.get_max_alloc_size(buft, tensor);
        GGML_ASSERT(size_max >= size);
        return size_max;
    }
    return size;
}

static bool ggml_backend_buft_set_tensor_is_copy(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // set_tensor_is_copy is optional, defaults to true
    if (buft->iface.set_tensor_is_copy) {
        return buft->iface.set_tensor_is_copy(buft, tensor);
    }
    return true;
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

size_t ggml_compacted_nbytes(const struct ggml_tensor * tensor) {
    const size_t nbytes = ggml_nbytes(tensor);
    if (tensor->view_src != NULL || tensor->buffer == NULL) {
        return nbytes;
    }
    const size_t size = ggml_backend_buffer_get_alloc_size(tensor->buffer, tensor);
    return size < nbytes ? size : nbytes;
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    dup->flags |= tensor->flags & GGML_TENSOR_FLAG_BINARY_MASK; // describes the values, so it holds for a copy
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split_input {
    struct ggml_tensor * tensor;
    struct ggml_tensor * copy; // copy of tensor when n_copies == 1, a host weight can have a copy in each split
    bool is_split_copy;        // true if this split owns its own copy (not shared across splits)
    bool requires_copy;        // for split-local copies, true if a computed node in this split reads it
};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_backend_sched_split_input * inputs;
    int n_inputs;
    int inputs_capacity;
    // inputs[0, n_packed) live next to each other in the backend's packed input buffer, from pack_offs in each copy
    int n_packed;
    size_t pack_offs;
    // graph view of this split
    struct ggml_cgraph graph;
};

// A split input that crosses the boundary as a SEND/RECV pair instead of a plain copy (on unless GGML_SCHED_SEND_RECV=0).
// SEND computes a package on the producer, the package is what is copied, and RECV on each consumer expands it
// into the tensor the graph reads. A pair is only formed where both backends support their half; every other
// input keeps the plain copy.
struct ggml_backend_sched_channel {
    struct ggml_tensor * src;  // the split input, as the graph reads it
    struct ggml_tensor * root; // the GET_ROWS that computes it
    enum ggml_send_codec codec;
    struct ggml_tensor * send; // the package, computed on the producer; a view of src for GGML_SEND_CODEC_COPY
    struct ggml_tensor * recv[GGML_SCHED_MAX_BACKENDS]; // the expansion on each consumer, NULL for a plain copy
    int  recv_split[GGML_SCHED_MAX_BACKENDS];           // the split that copies and expands it
    // another view of a root that already crosses: recv is a view of that pair's RECV, and nothing is copied
    bool alias[GGML_SCHED_MAX_BACKENDS];
    bool drop_root;            // nothing on the producer reads root: it computes the package only
    int  send_split;           // a SEND of a graph input runs at the start of this split; -1: right after root
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    uint8_t             * hv_tensor_user;          // [hash_set.size], 1 when the caller assigned the backend
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    size_t              * hv_copies_used;          // the [id][backend] entries of hv_tensor_copies that are set
    size_t                n_hv_copies_used;
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    bool * fusion_absorbed; // [nodes_size], nodes the backends fuse away

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    // the copies of the small host inputs of each split, packed so that a split uploads them in one transfer
    bool                  pack_inputs;
    ggml_backend_buffer_t pack_buf[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor *  pack_blk[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES]; // one copy's region of pack_buf
    struct ggml_context * pack_ctx[GGML_SCHED_MAX_BACKENDS];
    uint8_t *             pack_staging;
    size_t                pack_staging_size;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    enum ggml_backend_sched_seam_mode seam_mode;

    // SEND/RECV pairs on the split boundaries [GGML_SCHED_SEND_RECV]
    bool send_recv;
    bool send_bf16; // GGML_SCHED_SEND_BF16: f32 crossings may round to bf16 (lossy)
    bool narrow;    // GGML_SCHED_NARROW: store activations in the type their readers narrow them to
    struct ggml_backend_sched_channel * channels;
    int n_channels;
    int channels_capacity;
    // with any pair, the split graphs are views of this node list instead of the user graph
    struct ggml_tensor ** exec_nodes;
    int exec_capacity;
    struct ggml_cgraph exec_graph;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_backend_sched_split_input *) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_backend_sched_split_input));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_backend_sched_split_input));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static struct ggml_tensor * ggml_backend_sched_split_input_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int i) {
    if (sched->n_copies == 1) {
        return split->inputs[i].copy;
    }
    return tensor_copy(split->inputs[i].tensor, split->backend_id, sched->cur_copy);
}

static bool ggml_backend_sched_split_input_requires_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split_input * split_input) {
    if (split_input->is_split_copy) {
        return split_input->requires_copy;
    }
    return sched->hv_tensor_requires_copy[hash_id(split_input->tensor)];
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != NULL &&
        ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(buf);
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

// GGML_SCHED_DUMP=<prefix>: write the assigned graph to <prefix>.<n>.tsv, one line per node and leaf
// (index, op, name, bytes, backend, view source, flags, then every src as name|bytes|view source),
// for offline analysis of where splits cut and what crosses them. Inputs already point at the
// split copies ("<backend>#<name>#<copy>").
static void ggml_backend_sched_dump_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    static const char * prefix = getenv("GGML_SCHED_DUMP");
    static int          n_dump = 0;
    if (!prefix) {
        return;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s.%d.tsv", prefix, n_dump++);
    FILE * f = fopen(path, "w");
    if (!f) {
        return;
    }
    auto bname = [&](const ggml_tensor * t) {
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched, const_cast<ggml_tensor *>(t));
        return b ? ggml_backend_name(b) : "-";
    };
    auto put = [&](const char * kind, int i, const ggml_tensor * t) {
        fprintf(f, "%s\t%d\t%s\t%s\t%zu\t%s\t%s\t%d\t%s\t%lldx%lldx%lldx%lld", kind, i, ggml_op_desc(t), t->name, ggml_nbytes(t), bname(t),
                t->view_src ? t->view_src->name : "-", (int) t->flags, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (t->src[j]) {
                fprintf(f, "\t%s|%zu|%s|%s|%p", t->src[j]->name, ggml_nbytes(t->src[j]),
                        t->src[j]->view_src ? t->src[j]->view_src->name : "-", ggml_type_name(t->src[j]->type), (void *) t->src[j]);
            }
        }
        fprintf(f, "\t@%p", (void *) t);
        fprintf(f, "\n");
    };
    for (int i = 0; i < graph->n_leafs; i++) {
        put("leaf", i, graph->leafs[i]);
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        put("node", i, graph->nodes[i]);
    }
    fclose(f);
}

static struct ggml_tensor * ggml_backend_sched_input_source(ggml_backend_sched_t sched, struct ggml_tensor * src, int backend_id);
static struct ggml_backend_sched_channel * ggml_backend_sched_channel_of(ggml_backend_sched_t sched, const struct ggml_tensor * src);

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                struct ggml_tensor * input = sched->splits[cur_split].inputs[j].tensor;
                struct ggml_tensor * copied = ggml_backend_sched_input_source(sched, input, sched->splits[cur_split].backend_id);
                const struct ggml_backend_sched_channel * ch = ggml_backend_sched_channel_of(sched, input);
                static const char * codec_names[] = { "copy", "rows", "bf16", "bits" };
                GGML_LOG_DEBUG("[%s (%5.5s)%s%s] ", input->name, fmt_size(ggml_nbytes(copied)), ch ? " " : "",
                        ch ? codec_names[ch->codec] : "");
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                size_t src_id = ggml_hash_find(&sched->hash_set, src);
                int src_backend_id = (src_id != GGML_HASHSET_FULL && ggml_bitset_get(sched->hash_set.used, src_id))
                    ? sched->hv_tensor_backend_ids[src_id] : -1;
                ggml_backend_t src_backend = src_backend_id != -1 ? sched->backends[src_backend_id] : NULL;
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// ask each backend which nodes it fuses away, and hand the answer to ggml-alloc so that those
// dst buffers are never reserved. the splits are views of the user graph, which is where the use
// counts live, while ggml-alloc works on sched->graph - so map the answer over by tensor
static void ggml_backend_sched_build_fusion_plan(ggml_backend_sched_t sched) {
    // an eval callback cuts each split into single nodes, which breaks every multi-node fusion.
    // the absorbed nodes would then run for real and write to a dst that was never reserved
    if (sched->callback_eval) {
        ggml_gallocr_set_fusion_plan(sched->galloc, NULL, 0);
        return;
    }

    struct ggml_cgraph * graph_copy = &sched->graph;

    std::vector<ggml_tensor *> absorbed;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        ggml_backend_t backend = sched->backends[split->backend_id];
        if (backend->iface.fusion_absorbs == NULL) {
            continue;
        }
        for (int j = 0; j < split->graph.n_nodes; j++) {
            const int n = backend->iface.fusion_absorbs(backend, &split->graph, j);
            GGML_ASSERT(n >= 0 && j + n <= split->graph.n_nodes);
            for (int k = 0; k < n; k++) {
                absorbed.push_back(split->graph.nodes[j + k]);
            }
        }
    }

    if (absorbed.empty()) {
        ggml_gallocr_set_fusion_plan(sched->galloc, NULL, 0);
        return;
    }

    // a linear search per node is quadratic, ~3 ms on a decode graph, paid by every graph that is not reused
    std::sort(absorbed.begin(), absorbed.end());
    for (int i = 0; i < graph_copy->n_nodes; i++) {
        sched->fusion_absorbed[i] = std::binary_search(absorbed.begin(), absorbed.end(), graph_copy->nodes[i]);
    }
    ggml_gallocr_set_fusion_plan(sched->galloc, sched->fusion_absorbed, graph_copy->n_nodes);

    if (sched->debug > 1) {
        size_t total = 0;
        for (ggml_tensor * t : absorbed) {
            total += ggml_nbytes(t);
            GGML_LOG_DEBUG("%s: absorbed %s [%ld,%ld,%ld,%ld] %.2f MiB\n", __func__, t->name,
                    (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], ggml_nbytes(t) / 1024.0 / 1024.0);
        }
        GGML_LOG_DEBUG("%s: %zu nodes absorbed by backend fusion, %.2f MiB\n", __func__, absorbed.size(), total / 1024.0 / 1024.0);
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
// Seam minimization (ggml_backend_sched_set_seam_mode), between pass 4 and pass 5: at every boundary
// between two non-CPU backends, try moving the boundary over the weight-free nodes around it and keep the
// cut where the fewest bytes leave the sending backend: tensors produced before the cut and read after it,
// plus the graph inputs each side then has to receive. Layer and weight placement never change, a node the
// caller assigned is never moved, and the default seam stays unless a strictly cheaper cut exists.

static const ggml_tensor * ggml_sched_seam_owner(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static bool ggml_sched_seam_reads_weight(const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = node->src[j];
        if (!s) {
            continue;
        }
        const ggml_tensor * o = ggml_sched_seam_owner(s);
        if (o->buffer && ggml_backend_buffer_get_usage(o->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return true;
        }
    }
    return false;
}

static void ggml_backend_sched_minimize_seams(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    if (sched->seam_mode == GGML_BACKEND_SCHED_SEAM_OFF || sched->n_backends < 3) {
        return;
    }
    const int cpu = sched->n_backends - 1;  // the lowest priority backend never takes part
    const int W   = 192;                    // nodes searched on each side of a boundary
    const int R   = 1024;                   // how far after the cut a read still counts
    static int n_logged = 0;
    std::unordered_set<const ggml_tensor *> moved;

    // the non-view nodes in order, with their backends
    std::vector<int> idx;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (!ggml_is_view_op(graph->nodes[i]->op)) {
            idx.push_back(i);
        }
    }
    auto be = [&](int k) { return tensor_backend_id(graph->nodes[idx[k]]); };

    // the producing node (position in idx) of every non-view tensor
    std::unordered_map<const ggml_tensor *, int> pos;
    for (int k = 0; k < (int) idx.size(); k++) {
        pos[graph->nodes[idx[k]]] = k;
    }

    for (int kb = 1; kb < (int) idx.size(); kb++) {
        const int A = be(kb - 1), B = be(kb);
        if (A == B || A == cpu || B == cpu || A < 0 || B < 0) {
            continue;
        }
        // the two segments around the boundary
        int a0 = kb - 1;
        while (a0 > 0 && be(a0 - 1) == A) {
            a0--;
        }
        int b1 = kb;
        while (b1 + 1 < (int) idx.size() && be(b1 + 1) == B) {
            b1++;
        }
        // how far the cut may move: over weight-free nodes the caller did not place, which the other side supports
        auto movable = [&](int k, int to) {
            ggml_tensor * n = graph->nodes[idx[k]];
            return !sched->hv_tensor_user[hash_id(n)] && !ggml_sched_seam_reads_weight(n) &&
                   ggml_backend_supports_op(sched->backends[to], n);
        };
        int lo = kb;
        while (lo > a0 && kb - lo < W && movable(lo - 1, B)) {
            lo--;
        }
        int hi = kb;
        while (hi <= b1 && hi - kb < W && movable(hi, A)) {
            hi++;
        }
        if (lo == kb && hi == kb) {
            continue;
        }
        const int c_end = std::min(b1 + 1, hi + R);

        // cost of a cut before position p in [lo, hi]: an activation crosses it when it is produced before p
        // and last read at or after p (reads up to c_end); a graph input is received by the sending side when
        // it reads it before p (or before the window), by the receiving side when it reads it at or after p
        const int nc = hi - lo + 1;
        std::vector<int64_t> diff(nc + 1, 0);
        std::unordered_map<const ggml_tensor *, int> last;
        struct input_reads { int first = INT_MAX, last = -1; bool before = false; };
        std::unordered_map<const ggml_tensor *, input_reads> inputs;
        for (int k = a0; k < c_end; k++) {
            const ggml_tensor * n = graph->nodes[idx[k]];
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                if (!n->src[j]) {
                    continue;
                }
                const ggml_tensor * o = ggml_sched_seam_owner(n->src[j]);
                if (o->flags & GGML_TENSOR_FLAG_INPUT) {
                    auto & r = inputs[o];
                    if (k < lo) {
                        r.before = true;
                    } else {
                        r.first = std::min(r.first, k);
                        r.last  = std::max(r.last, k);
                    }
                } else if (k >= lo) {
                    auto it = pos.find(o);
                    if (it != pos.end() && it->second < hi) {
                        int & l = last[o];
                        l = std::max(l, k);
                    }
                }
            }
        }
        for (const auto & [o, l] : last) {
            // crosses p for p in (produced, l], clipped to [lo, hi]
            const int p0 = std::max(lo, pos[o] + 1), p1 = std::min(hi, l);
            if (p0 <= p1) {
                diff[p0 - lo] += (int64_t) ggml_nbytes(o);
                diff[p1 - lo + 1] -= (int64_t) ggml_nbytes(o);
            }
        }
        std::vector<int64_t> x_cost(nc);
        for (int q = 0; q < nc; q++) {
            x_cost[q] = (q ? x_cost[q - 1] : 0) + diff[q];
        }
        auto cost = [&](int p) {
            size_t bytes = (size_t) x_cost[p - lo];
            for (const auto & [o, r] : inputs) {
                const bool on_a = r.before || r.first < p;
                const bool on_b = r.last >= p;
                bytes += ggml_nbytes(o) * ((on_a ? 1 : 0) + (on_b ? 1 : 0));
            }
            return bytes;
        };
        // respecting fusions: no cut where either backend would fuse across it
        auto cut_ok = [&](int p) {
            if (sched->seam_mode != GGML_BACKEND_SCHED_SEAM_RESPECT_FUSIONS || p == kb) {
                return true;
            }
            for (int b : { A, B }) {
                ggml_backend_t bk = sched->backends[b];
                if (bk->iface.graph_cut_ok && !bk->iface.graph_cut_ok(bk, graph, idx[p])) {
                    return false;
                }
            }
            return true;
        };

        const size_t base = cost(kb);
        size_t best = base;
        int    best_p = kb;
        for (int p = lo; p <= hi; p++) {
            if (p == kb || !cut_ok(p)) {
                continue;
            }
            const size_t c = cost(p);
            if (c < best || (c == best && std::abs(p - kb) < std::abs(best_p - kb))) {
                best = c;
                best_p = p;
            }
        }
        if (best_p == kb || best >= base) {
            continue;
        }
        for (int k = std::min(best_p, kb); k < std::max(best_p, kb); k++) {
            ggml_tensor * n = graph->nodes[idx[k]];
            tensor_backend_id(n) = best_p < kb ? B : A;
            moved.insert(n);
            SET_CAUSE(n, "seam");
        }
        if (sched->debug || n_logged < 8) {
            n_logged++;
            GGML_LOG_INFO("%s: %s -> %s: cut moved %+d nodes, before %s: %.2f -> %.2f MiB received (inputs included)\n", __func__,
                ggml_backend_name(sched->backends[A]), ggml_backend_name(sched->backends[B]), best_p - kb,
                graph->nodes[idx[best_p]]->name, base / 1048576.0, best / 1048576.0);
        }
        kb = std::max(kb, best_p);
    }
    // views of a moved tensor follow it
    if (moved.empty()) {
        return;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * n = graph->nodes[i];
        if (n->view_src && ggml_is_view_op(n->op)) {
            ggml_tensor * o = const_cast<ggml_tensor *>(ggml_sched_seam_owner(n));
            if (moved.count(o)) {
                tensor_backend_id(n) = tensor_backend_id(o);
            }
        }
    }
}

static struct ggml_backend_sched_channel * ggml_backend_sched_channel_of(ggml_backend_sched_t sched, const struct ggml_tensor * src) {
    for (int i = 0; i < sched->n_channels; i++) {
        if (sched->channels[i].src == src) {
            return &sched->channels[i];
        }
    }
    return NULL;
}

// the RECV that replaces the copy of src on backend_id, or NULL for a plain copy
static struct ggml_tensor * ggml_backend_sched_recv_of(ggml_backend_sched_t sched, const struct ggml_tensor * src, int backend_id) {
    struct ggml_backend_sched_channel * ch = ggml_backend_sched_channel_of(sched, src);
    return ch ? ch->recv[backend_id] : NULL;
}

// what is copied for split input src into backend_id: the package of its pair, or src itself
static struct ggml_tensor * ggml_backend_sched_input_source(ggml_backend_sched_t sched, struct ggml_tensor * src, int backend_id) {
    struct ggml_backend_sched_channel * ch = ggml_backend_sched_channel_of(sched, src);
    return ch && ch->recv[backend_id] && ch->send && ch->codec != GGML_SEND_CODEC_COPY ? ch->send : src;
}

// src carries all of root, decided by structure alone: root itself or a reshape of it. A size test (same element
// count, offset 0) would hold for some batch shapes and not others, and a pair that comes and goes changes the node
// count, so ggml-alloc re-plans for the small graph and then for every larger one after it
static bool ggml_backend_sched_whole(const struct ggml_tensor * src, const struct ggml_tensor * root) {
    return (src == root || src->op == GGML_OP_RESHAPE) && ggml_is_contiguous(root) &&
           !((root->flags | src->flags) & GGML_TENSOR_FLAG_OUTPUT);
}

// a view of the RECV that already brings src's GET_ROWS to backend_id, for a second view of the same rows, or NULL.
// The rows then cross once: src gets no copy of its own and is not an input of the split
static struct ggml_tensor * ggml_backend_sched_alias_channel(ggml_backend_sched_t sched, struct ggml_tensor * src,
        int backend_id, int i_split) {
    if (sched->n_channels == 0) {
        return NULL;
    }
    struct ggml_tensor * root = src->view_src ? src->view_src : src;
    struct ggml_backend_sched_channel * base = NULL;
    for (int c = 0; c < sched->n_channels && base == NULL; c++) {
        struct ggml_backend_sched_channel * ch = &sched->channels[c];
        if (ch->root == root && ch->src != src && ch->recv[backend_id] != NULL && !ch->alias[backend_id]) {
            base = ch;
        }
    }
    if (base == NULL || !ggml_backend_sched_whole(src, root) || !ggml_backend_sched_whole(base->src, root)) {
        return NULL;
    }

    struct ggml_tensor * view = ggml_view_4d(sched->ctx, base->recv[backend_id], src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            src->nb[1], src->nb[2], src->nb[3], 0);
    ggml_format_name(view, "%s#%s#recv", ggml_backend_name(sched->backends[backend_id]), src->name);

    if (sched->n_channels == sched->channels_capacity) {
        sched->channels_capacity *= 2;
        sched->channels = (struct ggml_backend_sched_channel *) realloc(sched->channels,
                sched->channels_capacity * sizeof(struct ggml_backend_sched_channel));
        GGML_ASSERT(sched->channels != NULL);
    }
    struct ggml_backend_sched_channel * ch = &sched->channels[sched->n_channels++];
    memset(ch, 0, sizeof(*ch));
    ch->src   = src;
    ch->root  = root;
    ch->send  = NULL;
    ch->codec = base->codec;
    ch->send_split = -1;
    ch->recv[backend_id]       = view;
    ch->recv_split[backend_id] = i_split;
    ch->alias[backend_id]      = true;
    return view;
}

// the SEND/RECV pair for split input src, copied from src_backend_id into backend_id in split i_split. With
// GGML_SCHED_SEND_RECV every crossing gets one; NULL without it. The codec:
//  - ROWS: the rows of a GET_ROWS of a narrower table cross in the table's type
//  - BF16: a computed f32 tensor crosses rounded to bf16 (GGML_SCHED_SEND_BF16, lossy)
//  - MASK_BITS: a tensor flagged GGML_TENSOR_FLAG_BINARY_MASK crosses as one bit per value
//  - COPY: anything else crosses as it is. SEND is a view of src and RECV a view of the copy, plain GGML_OP_VIEW
//    nodes: no buffers, nothing to run, and every backend path that looks through views keeps working (an op of
//    its own here halved SYCL prefill: the mask packing gave every unknown reader of the pool mask a dense copy)
// Only structure decides, never sizes: a graph of the same shape always gets the same pairs, so ggml-alloc can
// keep its plan from one ubatch to the next
static struct ggml_tensor * ggml_backend_sched_open_channel(ggml_backend_sched_t sched, struct ggml_tensor * src,
        int src_backend_id, int backend_id, int i_split) {
    if (!sched->send_recv || sched->callback_eval) {
        return NULL;
    }
    struct ggml_tensor * root = src->view_src ? src->view_src : src;
    // a host weight crosses as a plain copy: the copy callback (the MoE cache slot maps) finds the readers of the
    // copy itself, and there is nothing to encode
    if (root->buffer != NULL && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(root->buffer)) {
        return NULL;
    }
    // ROWS and BF16 encode the whole of root, so src has to be all of it
    const bool whole = ggml_backend_sched_whole(src, root);

    struct ggml_backend_sched_channel * ch = ggml_backend_sched_channel_of(sched, src);
    struct ggml_tensor * send = ch ? ch->send : NULL;
    enum ggml_send_codec codec = ch ? ch->codec : GGML_SEND_CODEC_COPY;
    int send_split = ch ? ch->send_split : -1;
    // another view of the same rows, crossing to another backend, sends the same package (the codecs that encode
    // all of root; a mask package holds src only)
    for (int c = 0; c < sched->n_channels && send == NULL; c++) {
        if (sched->channels[c].root == root && sched->channels[c].send != NULL &&
            (sched->channels[c].codec == GGML_SEND_CODEC_ROWS || sched->channels[c].codec == GGML_SEND_CODEC_BF16)) {
            send  = sched->channels[c].send;
            codec = sched->channels[c].codec;
        }
    }

    // a graph input is never marked for compute, but its pair has to run
    const int32_t compute = root->op == GGML_OP_NONE ? GGML_TENSOR_FLAG_COMPUTE : root->flags & GGML_TENSOR_FLAG_COMPUTE;

    // the RECV of a package, if consumer supports it: contiguous, whatever the layout of src
    auto make_recv = [&](struct ggml_tensor * pkg, enum ggml_send_codec c) -> struct ggml_tensor * {
        struct ggml_tensor * recv = ggml_new_tensor(sched->ctx, src->type, GGML_MAX_DIMS, src->ne);
        ggml_format_name(recv, "%s#%s#recv", ggml_backend_name(sched->backends[backend_id]), src->name);
        recv->op = GGML_OP_RECV;
        recv->op_params[0] = c;
        recv->flags |= compute;
        recv->src[0] = pkg; // the layout of the copy, for supports_op
        const bool ok = ggml_backend_supports_op(sched->backends[backend_id], recv);
        recv->src[0] = NULL;
        return ok ? recv : NULL;
    };

    struct ggml_tensor * recv = NULL;
    if (send != NULL) {
        recv = make_recv(send, codec);
    }
    if (recv == NULL && (root->flags & GGML_TENSOR_FLAG_BINARY_MASK) && (src->type == GGML_TYPE_F16 ||
        src->type == GGML_TYPE_F32) && src->nb[0] == ggml_type_size(src->type) &&
        !((root->flags | src->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        // a graph input has no node to follow: its SEND runs at the start of the first split of its backend
        // before this one, and without one the mask crosses as it is
        int at = -1;
        for (int i = 0; i < i_split && root->op == GGML_OP_NONE && at < 0; i++) {
            if (sched->splits[i].backend_id == src_backend_id) {
                at = i;
            }
        }
        if (root->op != GGML_OP_NONE || at >= 0) {
            struct ggml_tensor * s = ggml_send_mask_bits(sched->ctx, src);
            ggml_format_name(s, "%s#send", src->name);
            s->flags |= compute;
            if (ggml_backend_supports_op(sched->backends[src_backend_id], s) && (recv = make_recv(s, GGML_SEND_CODEC_MASK_BITS))) {
                send       = s;
                codec      = GGML_SEND_CODEC_MASK_BITS;
                send_split = at;
            }
        }
    }
    if (recv == NULL && whole && root->op == GGML_OP_GET_ROWS && root->type == GGML_TYPE_F32 &&
        root->src[0]->type != GGML_TYPE_F32 && root->src[0]->type != GGML_TYPE_I32) {
        struct ggml_tensor * s = ggml_send_rows(sched->ctx, root->src[0], root->src[1]);
        ggml_format_name(s, "%s#send", root->name);
        // a GET_ROWS that does not run (the unselected input of ggml_build_forward_select) sends nothing
        s->flags |= compute;
        if (ggml_backend_supports_op(sched->backends[src_backend_id], s) && (recv = make_recv(s, GGML_SEND_CODEC_ROWS))) {
            send  = s;
            codec = GGML_SEND_CODEC_ROWS;
        }
    }
    if (recv == NULL && whole && sched->send_bf16 && root->op != GGML_OP_NONE && root->type == GGML_TYPE_F32) {
        struct ggml_tensor * s = ggml_send_bf16(sched->ctx, root);
        ggml_format_name(s, "%s#send", root->name);
        s->flags |= compute;
        if (ggml_backend_supports_op(sched->backends[src_backend_id], s) && (recv = make_recv(s, GGML_SEND_CODEC_BF16))) {
            send  = s;
            codec = GGML_SEND_CODEC_BF16;
        }
    }
    if (recv == NULL) {
        // identity: views. The RECV's view_src is pointed at the copy by the caller
        if (ch == NULL || ch->codec != GGML_SEND_CODEC_COPY) {
            send = ggml_dup_tensor_layout(sched->ctx, src);
            ggml_format_name(send, "%s#send", src->name);
            send->op       = GGML_OP_VIEW;
            send->src[0]   = src;
            send->view_src = root;
            send->view_offs = src == root ? 0 : src->view_offs;
            ggml_set_op_params(send, &send->view_offs, sizeof(send->view_offs));
        }
        codec = GGML_SEND_CODEC_COPY;
        recv = ggml_dup_tensor_layout(sched->ctx, src);
        ggml_format_name(recv, "%s#%s#recv", ggml_backend_name(sched->backends[backend_id]), src->name);
        recv->op = GGML_OP_VIEW;
    } else {
        ggml_set_op_params_i32(send, 0, codec);
        ggml_set_op_params_i32(recv, 0, codec);
    }

    if (ch == NULL) {
        if (sched->n_channels == sched->channels_capacity) {
            sched->channels_capacity = sched->channels_capacity ? 2*sched->channels_capacity : 16;
            sched->channels = (struct ggml_backend_sched_channel *) realloc(sched->channels,
                    sched->channels_capacity * sizeof(struct ggml_backend_sched_channel));
            GGML_ASSERT(sched->channels != NULL);
        }
        ch = &sched->channels[sched->n_channels++];
        memset(ch, 0, sizeof(*ch));
        ch->src  = src;
        ch->root = root;
    }
    ch->send  = send;
    ch->codec = codec;
    ch->send_split = codec == GGML_SEND_CODEC_COPY ? -1 : send_split;
    ch->recv[backend_id]       = recv;
    ch->recv_split[backend_id] = i_split;
    return recv;
}

static const struct ggml_tensor * ggml_backend_sched_base(const struct ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// a pair lets the producer skip the GET_ROWS itself when nothing on it reads the result: no local node, no plain
// copy to another backend, and not a graph output
static void ggml_backend_sched_decide_drops(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // only ROWS recomputes its package from the table; the other codecs read root
    for (int c = 0; c < sched->n_channels; c++) {
        sched->channels[c].drop_root = sched->channels[c].codec == GGML_SEND_CODEC_ROWS;
    }
    for (int c = 0; c < sched->n_channels; c++) {
        if (sched->channels[c].codec != GGML_SEND_CODEC_ROWS) {
            for (int k = 0; k < sched->n_channels; k++) {
                if (sched->channels[k].root == sched->channels[c].root) {
                    sched->channels[k].drop_root = false;
                }
            }
        }
    }
    auto keep = [sched](const struct ggml_tensor * t) {
        const struct ggml_tensor * base = ggml_backend_sched_base(t);
        for (int c = 0; c < sched->n_channels; c++) {
            if (sched->channels[c].root == base) {
                sched->channels[c].drop_root = false;
            }
        }
    };
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            keep(node);
        }
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != NULL) {
                keep(node->src[j]);
            }
        }
    }
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        for (int j = 0; j < split->n_inputs; j++) {
            if (ggml_backend_sched_recv_of(sched, split->inputs[j].tensor, split->backend_id) == NULL) {
                keep(split->inputs[j].tensor);
            }
        }
    }
}

static bool ggml_backend_sched_dropped(ggml_backend_sched_t sched, const struct ggml_tensor * node) {
    const struct ggml_tensor * base = ggml_backend_sched_base(node);
    for (int c = 0; c < sched->n_channels; c++) {
        if (sched->channels[c].root == base) {
            return sched->channels[c].drop_root;
        }
    }
    return false;
}

// the split graphs with the pairs in them: each split starts with the RECVs of its inputs, and a SEND follows its
// GET_ROWS, or takes its place when the GET_ROWS is dropped
static void ggml_backend_sched_build_exec_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int n_extra = sched->n_channels;
    for (int c = 0; c < sched->n_channels; c++) {
        for (int b = 0; b < sched->n_backends; b++) {
            n_extra += sched->channels[c].recv[b] != NULL;
        }
    }
    if (sched->exec_capacity < graph->n_nodes + n_extra) {
        sched->exec_capacity = graph->n_nodes + n_extra;
        sched->exec_nodes = (struct ggml_tensor **) realloc(sched->exec_nodes, sched->exec_capacity * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->exec_nodes != NULL);
    }

    // each RECV runs right before the first node that reads it, directly or through a view, so a backend can fuse
    // the expansion into that node. op_params[1] says that node is its only reader in the whole graph
    std::unordered_map<const struct ggml_tensor *, int> first_reader;
    std::unordered_map<const struct ggml_tensor *, int> n_readers;
    for (int c = 0; c < sched->n_channels; c++) {
        for (int b = 0; b < sched->n_backends; b++) {
            struct ggml_tensor * recv = sched->channels[c].recv[b];
            if (recv != NULL && !sched->channels[c].alias[b]) {
                first_reader[recv] = -1;
                n_readers[recv]    = 0;
            }
        }
    }
    for (int j = 0; j < graph->n_nodes; j++) {
        struct ggml_tensor * node = graph->nodes[j];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        const struct ggml_tensor * seen[GGML_MAX_SRC];
        int n_seen = 0;
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (node->src[k] == NULL) {
                continue;
            }
            const struct ggml_tensor * base = node->src[k];
            auto it = n_readers.find(base);
            if (it == n_readers.end() && base->view_src) {
                base = base->view_src;
                it = n_readers.find(base);
            }
            if (it == n_readers.end() || std::find(seen, seen + n_seen, base) != seen + n_seen) {
                continue;
            }
            seen[n_seen++] = base;
            it->second++;
            int & first = first_reader[base];
            if (first < 0) {
                first = j;
            }
        }
    }
    for (const auto & [recv, count] : n_readers) {
        if (recv->op == GGML_OP_RECV) {
            ggml_set_op_params_i32(const_cast<struct ggml_tensor *>(recv), 1, count == 1 ? 1 : 0);
        }
    }

    int n = 0;
    std::vector<int> bounds(sched->n_splits + 1);
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        bounds[i] = n;
        // a RECV whose split does not read it (no reader, or only later splits) runs first
        auto recv_here = [&](struct ggml_backend_sched_channel * ch, int j) {
            struct ggml_tensor * recv = ch->recv[split->backend_id];
            if (recv == NULL || ch->alias[split->backend_id] || ch->recv_split[split->backend_id] != i) {
                return false;
            }
            const int first = first_reader[recv];
            const bool in_split = first >= split->i_start && first < split->i_end;
            return in_split ? first == j : j < 0;
        };
        // the SENDs of graph inputs that run here, once per package
        for (int c = 0; c < sched->n_channels; c++) {
            struct ggml_tensor * send = sched->channels[c].send;
            bool first = send != NULL && sched->channels[c].send_split == i && sched->channels[c].codec != GGML_SEND_CODEC_COPY;
            for (int k = 0; k < c && first; k++) {
                first = sched->channels[k].send != send;
            }
            if (first) {
                sched->exec_nodes[n++] = send;
            }
        }
        for (int c = 0; c < sched->n_channels; c++) {
            if (recv_here(&sched->channels[c], -1)) {
                sched->exec_nodes[n++] = sched->channels[c].recv[split->backend_id];
            }
        }
        for (int j = split->i_start; j < split->i_end; j++) {
            struct ggml_tensor * node = graph->nodes[j];
            for (int c = 0; c < sched->n_channels; c++) {
                if (recv_here(&sched->channels[c], j)) {
                    sched->exec_nodes[n++] = sched->channels[c].recv[split->backend_id];
                }
            }
            // drop_root is the same for every channel of a root
            if (!ggml_backend_sched_dropped(sched, node)) {
                sched->exec_nodes[n++] = node;
            }
            // one SEND per package: views of the same rows share it. An identity SEND is src itself: it is kept in
            // the channel only, since a node reading a user input here would make ggml-alloc re-plan every graph
            for (int c = 0; c < sched->n_channels; c++) {
                struct ggml_tensor * send = sched->channels[c].send;
                bool first = send != NULL && sched->channels[c].root == node && sched->channels[c].codec != GGML_SEND_CODEC_COPY &&
                    sched->channels[c].send_split < 0;
                for (int k = 0; k < c && first; k++) {
                    first = sched->channels[k].send != send;
                }
                if (first) {
                    sched->exec_nodes[n++] = send;
                }
            }
        }
    }
    bounds[sched->n_splits] = n;
    GGML_ASSERT(n <= sched->exec_capacity);

    sched->exec_graph         = *graph;
    sched->exec_graph.size    = sched->exec_capacity;
    sched->exec_graph.n_nodes = n;
    sched->exec_graph.nodes   = sched->exec_nodes;
    for (int i = 0; i < sched->n_splits; i++) {
        sched->splits[i].graph = ggml_graph_view(&sched->exec_graph, bounds[i], bounds[i + 1]);
    }
}

// the inputs that one upload per split can carry: host tensors of this graph (inputs set by the user, or computed by
// an earlier split on the CPU), never a weight, and only where the split backend stores the bytes as they are
static bool ggml_backend_sched_input_packable(ggml_backend_sched_t sched, int backend_id, struct ggml_tensor * t) {
    // with a SEND/RECV pair the package is uploaded; its copies are found under t
    const struct ggml_tensor * src = ggml_backend_sched_input_source(sched, t, backend_id);
    const struct ggml_tensor * root = src->view_src ? src->view_src : src;
    return root->buffer == NULL && tensor_backend_id(t) == sched->n_backends - 1 && ggml_is_contiguous(src) &&
        ggml_backend_buft_set_tensor_is_copy(sched->bufts[backend_id], tensor_copy(t, backend_id, 0));
}

// inputs up to this size are staged on the host and uploaded together; larger ones are uploaded on their own
static const size_t GGML_SCHED_PACK_SMALL_MAX = 64*1024;

// place the copies of the packable inputs of each split next to each other in a per-backend buffer, so that
// ggml_backend_sched_compute_splits can upload them with one transfer instead of one per input
static void ggml_backend_sched_pack_split_inputs(ggml_backend_sched_t sched) {
    const int cpu_id = sched->n_backends - 1;
    size_t per_copy[GGML_SCHED_MAX_BACKENDS] = { 0 };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->n_packed  = 0;
        split->pack_offs = 0;

        const int b = split->backend_id;
        if (!sched->pack_inputs || b == cpu_id || !ggml_backend_buft_is_host(sched->bufts[cpu_id])) {
            continue;
        }

        // packable inputs first; the order must not depend on the tensor sizes, which change from one graph to the
        // next, because ggml-alloc matches the graph against its plan node by node
        auto * first = split->inputs;
        auto * end = std::stable_partition(first, first + split->n_inputs, [sched, b](const ggml_backend_sched_split_input & input) {
            return !input.is_split_copy && ggml_backend_sched_input_packable(sched, b, input.tensor);
        });
        split->n_packed = (int) (end - first);

        // the packed upload waits on the host for the split's previous use of the copy; a user input is copied after
        // that wait anyway, while the others are copied after a device-side wait - pack only where it adds no wait
        bool has_user_input = false;
        for (int j = 0; j < split->n_packed; j++) {
            has_user_input = has_user_input || (split->inputs[j].tensor->flags & GGML_TENSOR_FLAG_INPUT);
        }
        if (!has_user_input) {
            split->n_packed = 0;
        }

        const size_t align = ggml_backend_buft_get_alignment(sched->bufts[b]);
        size_t offs = per_copy[b];
        split->pack_offs = offs;
        for (int j = 0; j < split->n_packed; j++) {
            offs += GGML_PAD(ggml_backend_buft_get_alloc_size(sched->bufts[b], tensor_copy(split->inputs[j].tensor, b, 0)), align);
        }
        per_copy[b] = offs;
    }

    for (int b = 0; b < sched->n_backends; b++) {
        if (per_copy[b] == 0) {
            continue;
        }
        size_t stride = sched->pack_blk[b][0] ? ggml_nbytes(sched->pack_blk[b][0]) : 0;
        if (stride < per_copy[b]) {
            // the buffer may still be read by work in flight
            for (int i = 0; i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
            ggml_backend_buffer_free(sched->pack_buf[b]);
            ggml_free(sched->pack_ctx[b]);

            stride = GGML_PAD(per_copy[b], 4096);
            sched->pack_buf[b] = ggml_backend_buft_alloc_buffer(sched->bufts[b], stride * sched->n_copies);
            GGML_ASSERT(sched->pack_buf[b] != NULL);
            ggml_backend_buffer_set_usage(sched->pack_buf[b], GGML_BACKEND_BUFFER_USAGE_COMPUTE);

            struct ggml_init_params params = {
                /* .mem_size   = */ sched->n_copies * ggml_tensor_overhead(),
                /* .mem_buffer = */ NULL,
                /* .no_alloc   = */ true,
            };
            sched->pack_ctx[b] = ggml_init(params);
            char * base = (char *) ggml_backend_buffer_get_base(sched->pack_buf[b]);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * blk = ggml_new_tensor_1d(sched->pack_ctx[b], GGML_TYPE_I8, (int64_t) stride);
                ggml_format_name(blk, "%s#packed_inputs#%d", ggml_backend_name(sched->backends[b]), c);
                ggml_backend_tensor_alloc(sched->pack_buf[b], blk, base + c * stride);
                sched->pack_blk[b][c] = blk;
            }
        }
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        const int b = split->backend_id;
        const size_t align = split->n_packed > 0 ? ggml_backend_buft_get_alignment(sched->bufts[b]) : 0;
        size_t offs = split->pack_offs;
        for (int j = 0; j < split->n_packed; j++) {
            struct ggml_tensor * input = split->inputs[j].tensor;
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(sched->bufts[b], tensor_copy(input, b, 0)), align);
            for (int c = 0; c < sched->n_copies; c++) {
                ggml_backend_tensor_alloc(sched->pack_buf[b], tensor_copy(input, b, c), (char *) sched->pack_blk[b][c]->data + offs);
            }
            offs += size;
        }
    }
}

// strides of a contiguous tensor of type
static void ggml_backend_sched_set_type(struct ggml_tensor * t, enum ggml_type type) {
    t->type  = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = t->nb[0] * (t->ne[0] / ggml_blck_size(type));
    for (int k = 2; k < GGML_MAX_DIMS; k++) {
        t->nb[k] = t->nb[k - 1] * t->ne[k - 1];
    }
}

// Store an activation in the type its readers narrow it to anyway [GGML_SCHED_NARROW]: an f32 node whose readers all
// run on its own backend, and all read it as the same narrower type (src_read_type), takes that type when the backend
// can write it (can_store_type), and so do the reshapes of it in between. Saves the f32 write, the reader's
// conversion and half of the tensor's memory. Runs after the backends are assigned and before the splits: a node
// read on another backend crosses as it is. The answers depend on structure and shapes only, so a graph of the same
// shape is always typed the same way
static void ggml_backend_sched_narrow(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    if (!sched->narrow || sched->callback_eval) {
        return;
    }
    std::unordered_map<const struct ggml_tensor *, std::vector<std::pair<struct ggml_tensor *, int>>> readers;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != NULL) {
                readers[node->src[j]].push_back({ node, j });
            }
        }
    }
    const int32_t keep = GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_LOSS;
    std::vector<struct ggml_tensor *> views;
    std::vector<std::pair<struct ggml_tensor *, int>> reads;
    std::vector<const struct ggml_tensor *> stack;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (node->type != GGML_TYPE_F32 || ggml_is_view_op(node->op) || node->view_src != NULL || (node->flags & keep) ||
            !ggml_is_contiguous(node)) {
            continue;
        }
        const int b = tensor_backend_id(node);
        if (b < 0) {
            continue;
        }
        ggml_backend_t backend = sched->backends[b];
        if (backend->iface.src_read_type == NULL || backend->iface.can_store_type == NULL) {
            continue;
        }
        // the readers, through reshapes, all on this backend
        views.clear();
        reads.clear();
        stack.assign(1, node);
        bool ok = true;
        while (ok && !stack.empty()) {
            const struct ggml_tensor * t = stack.back();
            stack.pop_back();
            auto it = readers.find(t);
            if (it == readers.end()) {
                continue;
            }
            for (const auto & [r, j] : it->second) {
                if (tensor_backend_id(r) != b || (r->flags & keep)) {
                    ok = false;
                    break;
                }
                if (r->op == GGML_OP_RESHAPE) {
                    views.push_back(r);
                    stack.push_back(r);
                } else if (ggml_is_view_op(r->op)) {
                    ok = false;
                    break;
                } else {
                    reads.push_back({ r, j });
                }
            }
        }
        if (!ok || reads.empty()) {
            continue;
        }
        enum ggml_type type = GGML_TYPE_COUNT;
        for (const auto & [r, j] : reads) {
            const enum ggml_type rt = backend->iface.src_read_type(backend, r, j);
            if (rt == GGML_TYPE_F32 || (type != GGML_TYPE_COUNT && rt != type)) {
                ok = false;
                break;
            }
            type = rt;
        }
        if (!ok || !backend->iface.can_store_type(backend, graph, i, type)) {
            continue;
        }
        ggml_backend_sched_set_type(node, type);
        for (struct ggml_tensor * v : views) {
            ggml_backend_sched_set_type(v, type);
        }
    }
}

void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->n_channels = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL) {
            const int view_backend_id = tensor_backend_id(node->view_src);
            if (view_backend_id != -1 && (*cur_backend_id == -1 || !ggml_backend_sched_buffer_supported(sched, node->view_src, *cur_backend_id))) {
                // An in-place result must be written to the original buffer even if the scheduler copies its inputs.
                *cur_backend_id = -1;
                ggml_backend_sched_set_if_supported(sched, node, view_backend_id, cur_backend_id);
                for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
                    if (ggml_backend_sched_buffer_supported(sched, node->view_src, b)) {
                        ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
                    }
                }
                GGML_ASSERT(*cur_backend_id != -1);
                SET_CAUSE(node, "4.vsrc");
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    ggml_backend_sched_minimize_seams(sched, graph);

    ggml_backend_sched_narrow(sched, graph);

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                    if (src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    const bool is_split_host_copy = sched->n_copies == 1 && ggml_backend_sched_is_host_weight(src);
                    const bool first_copy = tensor_id_copy(src_id, cur_backend_id, 0) == NULL;
                    bool new_copy = first_copy;
                    int split_input_id = -1;
                    // a host weight read by several splits (e.g. a looped layer) gets a new copy in each split
                    // so the copy is freed after the split and the copy callback runs for each split
                    if (!new_copy && is_split_host_copy) {
                        new_copy = true;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k].tensor == src) {
                                split_input_id = k;
                                new_copy = false;
                                break;
                            }
                        }
                    }
                    // create a copy of the input in the split's backend
                    if (new_copy && !is_split_host_copy && sched->send_recv && !sched->callback_eval) {
                        struct ggml_tensor * alias = ggml_backend_sched_alias_channel(sched, src, cur_backend_id, i_split);
                        if (alias) {
                            for (int c = 0; c < sched->n_copies; c++) {
                                tensor_id_copy(src_id, cur_backend_id, c) = alias;
                            }
                            sched->hv_copies_used[sched->n_hv_copies_used++] = src_id * sched->n_backends + cur_backend_id;
                            new_copy = false;
                        }
                    }
                    if (new_copy) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        // with a SEND/RECV pair, the copies hold the package and the RECV reads the current one
                        struct ggml_tensor * recv = ggml_backend_sched_open_channel(sched, src, src_backend_id, cur_backend_id, i_split);
                        struct ggml_tensor * copied = ggml_backend_sched_input_source(sched, src, cur_backend_id);
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, copied);
                            if (is_split_host_copy) {
                                ggml_format_name(tensor_copy, "%s#%s#s%d", ggml_backend_name(backend), src->name, i_split);
                            } else {
                                ggml_format_name(tensor_copy, copied != src ? "%s#%s#pkg#%d" : "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        if (recv) {
                            recv->src[0] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                            if (recv->op == GGML_OP_VIEW) {
                                // the identity RECV is the copy itself
                                recv->view_src = recv->src[0];
                            }
                        }
                        if (first_copy) {
                            sched->hv_copies_used[sched->n_hv_copies_used++] = src_id * sched->n_backends + cur_backend_id;
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = { src, tensor_id_copy(src_id, cur_backend_id, 0), is_split_host_copy, false };
                        split_input_id = n_inputs;
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        if (is_split_host_copy) {
                            GGML_ASSERT(split_input_id >= 0);
                            split->inputs[split_input_id].requires_copy = true;
                        } else {
                            sched->hv_tensor_requires_copy[src_id] = true;
                        }
                    }
                    struct ggml_tensor * recv = sched->n_channels > 0 ? ggml_backend_sched_recv_of(sched, src, cur_backend_id) : NULL;
                    node->src[j] = recv ? recv : tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->n_channels > 0) {
        ggml_backend_sched_decide_drops(sched, graph);
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }
    {
        ggml_backend_sched_dump_graph(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
                sched->hv_copies_used[sched->n_hv_copies_used++] = leaf_id * sched->n_backends + leaf_backend_id;
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    ggml_backend_sched_pack_split_inputs(sched);

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);
    }
    if (sched->n_channels > 0) {
        ggml_backend_sched_build_exec_graph(sched, graph);
    }
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    // the pairs add a SEND per channel and a RECV per consumer to the nodes
    int n_pair_nodes = 0;
    for (int c = 0; c < sched->n_channels; c++) {
        n_pair_nodes++;
        for (int b = 0; b < sched->n_backends; b++) {
            n_pair_nodes += sched->channels[c].recv[b] != NULL;
        }
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_pair_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;
    // the identity pairs are plain views, not in the user graph either
    std::unordered_set<const struct ggml_tensor *> pair_views;
    for (int c = 0; c < sched->n_channels; c++) {
        if (sched->channels[c].codec == GGML_SEND_CODEC_COPY) {
            for (int b = 0; b < sched->n_backends; b++) {
                if (sched->channels[c].recv[b] != NULL) {
                    pair_views.insert(sched->channels[c].recv[b]);
                }
            }
        }
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j].tensor;
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * copied = ggml_backend_sched_input_source(sched, input, split->backend_id);
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, copied);
            input_dep->src[0] = copied;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = 0; j < split->graph.n_nodes; j++) {
            struct ggml_tensor * node = split->graph.nodes[j];
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(node);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            // the pairs are not in the user graph, so they have no entry in the hash set
            const bool pair = node->op == GGML_OP_SEND || node->op == GGML_OP_RECV ||
                (node->view_src != NULL && node->view_src->op == GGML_OP_RECV) || pair_views.count(node);
            sched->node_backend_ids[graph_copy->n_nodes] = pair ? split->backend_id : tensor_backend_id(node);
            graph_copy->nodes[graph_copy->n_nodes++] = node;

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(node);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j].tensor;
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }

    ggml_backend_sched_build_fusion_plan(sched);
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        // with events, wait only for the work of this scheduler, not for other users of the same device
        for (int i = 0; i < sched->n_backends; i++) {
            if (sched->events[i][0] == NULL) {
                ggml_backend_synchronize(sched->backends[i]);
                continue;
            }
            for (int c = 0; c < sched->n_copies; c++) {
                ggml_backend_event_synchronize(sched->events[i][c]);
            }
        }

        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

// returns true if the copy is reading asynchronously from host memory, to safely write to the memory a synchronization on the split backend is then needed
static bool ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int input_id) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    struct ggml_tensor * input = split->inputs[input_id].tensor;
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);
    // With a SEND/RECV pair the package is computed on the input's backend.
    input = ggml_backend_sched_input_source(sched, input, split_backend_id);

    // read before the previous split, wait for the copy only
    if (split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    // without pipeline parallelism the input copy has a single slot, so it can be written in order on the split backend
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return false;
    }

    // wait for the split backend to finish using the input before overwriting it
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else {
        ggml_backend_synchronize(split_backend);
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return false;
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
    return false;
}

// upload the packed inputs of a split: each run of small ones through one staging block and one transfer
static void ggml_backend_sched_upload_packed_inputs(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split) {
    const int b = split->backend_id;

    // as for any host input: the copy may still be read by the graph that used it n_copies runs ago
    if (sched->events[b][sched->cur_copy] != NULL) {
        ggml_backend_event_synchronize(sched->events[b][sched->cur_copy]);
    } else {
        ggml_backend_synchronize(sched->backends[b]);
    }

    struct ggml_tensor * blk = sched->pack_blk[b][sched->cur_copy];
    int j = 0;
    // with a SEND/RECV pair, the package is uploaded in place of the input
    auto source = [sched, b](struct ggml_tensor * t) { return ggml_backend_sched_input_source(sched, t, b); };
    while (j < split->n_packed) {
        struct ggml_tensor * input = split->inputs[j].tensor;
        if (ggml_nbytes(source(input)) > GGML_SCHED_PACK_SMALL_MAX) {
            ggml_backend_tensor_copy(source(input), tensor_copy(input, b, sched->cur_copy));
            j++;
            continue;
        }
        // [j, k) is a run of small inputs, contiguous in the packed buffer
        int k = j;
        while (k < split->n_packed && ggml_nbytes(source(split->inputs[k].tensor)) <= GGML_SCHED_PACK_SMALL_MAX) {
            k++;
        }
        const char * run_begin = (const char *) tensor_copy(input, b, sched->cur_copy)->data;
        const struct ggml_tensor * last_cpy = tensor_copy(split->inputs[k - 1].tensor, b, sched->cur_copy);
        const size_t run_size = (const char *) last_cpy->data + ggml_nbytes(last_cpy) - run_begin;
        if (sched->pack_staging_size < run_size) {
            free(sched->pack_staging);
            sched->pack_staging      = (uint8_t *) malloc(run_size);
            sched->pack_staging_size = run_size;
            GGML_ASSERT(sched->pack_staging != NULL);
        }
        for (int i = j; i < k; i++) {
            const struct ggml_tensor * input_cpy = tensor_copy(split->inputs[i].tensor, b, sched->cur_copy);
            const struct ggml_tensor * src = source(split->inputs[i].tensor);
            memcpy(sched->pack_staging + ((const char *) input_cpy->data - run_begin), src->data, ggml_nbytes(src));
        }
        ggml_backend_tensor_set(blk, sched->pack_staging, run_begin - (const char *) blk->data, run_size);
        j = k;
    }
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = next->n_packed; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i].tensor;
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        if (!ggml_backend_sched_split_input_requires_copy(sched, &next->inputs[i]) ||
                ggml_backend_sched_input_source(sched, input, next->backend_id) != input) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, next, i);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        if (split->n_packed > 0) {
            ggml_backend_sched_upload_packed_inputs(sched, split);
        }

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        bool host_read_pending = false;
        for (int input_id = split->n_packed; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (!ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            ggml_backend_synchronize(split_backend);
        }
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = split->n_packed; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }

        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}

// the tensors already in the hash table keep their backend assignment (e.g. ggml_backend_sched_set_tensor_backend) and the backend ids of the previous graph are kept
// the tensor copies are not kept, the ones created by the split live in the context buffer freed below
static void ggml_backend_sched_set_graph_size(ggml_backend_sched_t sched, size_t graph_size) {
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph_size);

    const size_t n_copies = sched->n_backends * sched->n_copies;

    int                 * backend_ids   = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies        = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    bool                * requires_copy = (bool *) malloc(hash_set.size * sizeof(bool));
    uint8_t             * tensor_user   = (uint8_t *) calloc(hash_set.size, sizeof(uint8_t));
    size_t              * copies_used   = (size_t *) malloc(hash_set.size * sched->n_backends * sizeof(size_t));
    GGML_ASSERT(backend_ids != NULL && copies != NULL && requires_copy != NULL && tensor_user != NULL && copies_used != NULL);

    memset(backend_ids,   -1, hash_set.size * sizeof(int));
    memset(copies,         0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    memset(requires_copy,  0, hash_set.size * sizeof(bool));

    for (size_t i = 0; i < sched->hash_set.size; i++) {
        if (!ggml_bitset_get(sched->hash_set.used, i)) {
            continue;
        }
        const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
        backend_ids[j]   = sched->hv_tensor_backend_ids[i];
        requires_copy[j] = sched->hv_tensor_requires_copy[i];
        tensor_user[j]   = sched->hv_tensor_user[i];
    }

    ggml_hash_set_free(&sched->hash_set);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->hv_tensor_user);
    free(sched->hv_copies_used);

    sched->hash_set                = hash_set;
    sched->hv_tensor_backend_ids   = backend_ids;
    sched->hv_tensor_copies        = copies;
    sched->hv_tensor_requires_copy = requires_copy;
    sched->hv_tensor_user          = tensor_user;
    // the copies start empty again
    sched->hv_copies_used          = copies_used;
    sched->n_hv_copies_used        = 0;

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    int ** ids[] = { &sched->node_backend_ids, &sched->leaf_backend_ids, &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
    for (int ** p : ids) {
        *p = (int *) realloc(*p, nodes_size * sizeof(int));
        GGML_ASSERT(*p != NULL);
        memset(*p + sched->nodes_capacity, 0, (nodes_size - sched->nodes_capacity) * sizeof(int));
    }
    sched->fusion_absorbed = (bool *) realloc(sched->fusion_absorbed, nodes_size * sizeof(bool));
    GGML_ASSERT(sched->fusion_absorbed != NULL);
    memset(sched->fusion_absorbed + sched->nodes_capacity, 0, (nodes_size - sched->nodes_capacity) * sizeof(bool));
    sched->nodes_capacity = nodes_size;

    free(sched->context_buffer);
    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);
    GGML_ASSERT(sched->context_buffer != NULL);
}

static void ggml_backend_sched_fit_graph(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const size_t n = graph->n_nodes + graph->n_leafs;
    if (sched->hash_set.size >= n) {
        return;
    }
    // the previous graph may still use the split inputs in the context buffer
    // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // twice the size keeps the hash table at most half full, as the hash table of a graph
    ggml_backend_sched_set_graph_size(sched, 2*n);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;
    // GGML_SCHED_COPIES: fewer pipeline copies than the compiled maximum. Every copy pins its own split inputs
    // (a boundary activation at -ub 1024 is 40 MiB), so this trades pipeline depth for memory.
    if (parallel) {
        const char * copies = getenv("GGML_SCHED_COPIES");
        if (copies && atoi(copies) >= 1) {
            sched->n_copies = std::min(atoi(copies), GGML_SCHED_MAX_COPIES);
        }
    }

    {
        const char * e = getenv("GGML_SCHED_SEAM");
        sched->seam_mode = (enum ggml_backend_sched_seam_mode) (e ? atoi(e) : 0);
    }
    {
        const char * e = getenv("GGML_SCHED_PACK_INPUTS");
        sched->pack_inputs = e ? atoi(e) != 0 : true;
    }
    {
        // GGML_SCHED_SEND_RECV=0: plain copies on the split boundaries instead of SEND/RECV pairs
        const char * e = getenv("GGML_SCHED_SEND_RECV");
        sched->send_recv = e ? atoi(e) != 0 : true;
        e = getenv("GGML_SCHED_SEND_BF16");
        sched->send_bf16 = e ? atoi(e) != 0 : false;
        // GGML_SCHED_NARROW=0: keep every activation in the type the graph built it with
        e = getenv("GGML_SCHED_NARROW");
        sched->narrow = e ? atoi(e) != 0 : true;
    }

    ggml_backend_sched_set_graph_size(sched, graph_size);

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_buffer_free(sched->pack_buf[b]);
        ggml_free(sched->pack_ctx[b]);
    }
    free(sched->pack_staging);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_user);
    free(sched->hv_tensor_copies);
    free(sched->hv_copies_used);
    free(sched->fusion_absorbed);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched->channels);
    free(sched->exec_nodes);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_user, 0, sched->hash_set.size * sizeof(sched->hv_tensor_user[0]));
        // clear only the copies that were set, the table is large with many copies
        for (size_t i = 0; i < sched->n_hv_copies_used; i++) {
            memset(&sched->hv_tensor_copies[sched->hv_copies_used[i] * sched->n_copies], 0, sched->n_copies * sizeof(struct ggml_tensor *));
        }
        sched->n_hv_copies_used = 0;
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

struct ggml_tensor * ggml_backend_sched_get_input_package(ggml_backend_sched_t sched, struct ggml_tensor * t,
                                                          enum ggml_send_codec codec) {
    GGML_ASSERT(sched);
    if (sched->n_channels == 0 || codec == GGML_SEND_CODEC_COPY || !(t->flags & GGML_TENSOR_FLAG_INPUT)) {
        return NULL;
    }
    // one package for all of t: every channel of t carries t itself, through the same encoding SEND of a graph input
    struct ggml_backend_sched_channel * ch = NULL;
    for (int c = 0; c < sched->n_channels; c++) {
        struct ggml_backend_sched_channel * cc = &sched->channels[c];
        if (cc->root != t) {
            continue;
        }
        if (cc->src != t || cc->codec != codec || cc->send == NULL || cc->send_split < 0 ||
            (ch != NULL && ch->send != cc->send)) {
            return NULL;
        }
        ch = cc;
    }
    if (ch == NULL || ch->send->data == NULL || !ggml_backend_buffer_is_host(ch->send->buffer)) {
        return NULL;
    }
    // a node that still reads t (or a view of it) runs on t's own backend: the readers elsewhere read their RECV
    const struct ggml_cgraph * g = &sched->exec_graph;
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * node = g->nodes[i];
        if (node == ch->send) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const struct ggml_tensor * src = node->src[k];
            if (src != NULL && (src == t || src->view_src == t)) {
                return NULL;
            }
        }
    }
    // the backends skip nodes that are not marked for compute
    ch->send->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    return ch->send;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_seam_mode(ggml_backend_sched_t sched, enum ggml_backend_sched_seam_mode mode) {
    GGML_ASSERT(sched);
    sched->seam_mode = mode;
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    sched->hv_tensor_user[hash_id(node)] = 1;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .get_max_alloc_size  = */ NULL, // defaults to get_alloc_size
            /* .set_tensor_is_copy  = */ NULL, // defaults to true
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .get_max_alloc_size  = */ NULL, // defaults to get_alloc_size
            /* .set_tensor_is_copy  = */ NULL, // defaults to true
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
