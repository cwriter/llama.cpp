#ifndef GGML_SYCL_DENSE_MV_HPP
#define GGML_SYCL_DENSE_MV_HPP

#include "common.hpp"

#if defined(__INTEL_LLVM_COMPILER) && __has_include(<sycl/ext/intel/esimd.hpp>)
#    define GGML_SYCL_DENSE_MV_HAS_ESIMD
#endif

// types whose dense weights are reordered only for ggml_sycl_dense_mv_esimd()
static inline bool ggml_sycl_dense_mv_supports_type(ggml_type type) {
#ifdef GGML_SYCL_DENSE_MV_HAS_ESIMD
    switch (type) {
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

// dst = w * y for a reordered 2D weight of m rows of k values, k % 256 == 0. Strides are in floats.
// Returns false if the kernel does not take it; nothing is launched then.
bool ggml_sycl_dense_mv_esimd(ggml_type type, const void * w, const float * y, float * dst, int64_t k, int64_t m, int64_t ncols,
                              int64_t stride_y, int64_t stride_dst, dpct::queue_ptr stream);

#endif // GGML_SYCL_DENSE_MV_HPP
