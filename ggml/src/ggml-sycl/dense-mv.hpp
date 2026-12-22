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

// most columns for which the mat-vec kernel is faster than the GEMM path (B70, 16384 rows of 4096)
static inline int ggml_sycl_dense_mv_max_cols(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return 10;
        case GGML_TYPE_Q5_0:
            return 12;
        default:
            return 16;
    }
}

// dst = w * y for a reordered 2D weight of m rows of k values, k % 256 == 0. Strides are in floats.
// Returns false if the kernel does not take it; nothing is launched then.
bool ggml_sycl_dense_mv_esimd(ggml_type type, const void * w, const float * y, float * dst, int64_t k, int64_t m, int64_t ncols,
                              int64_t stride_y, int64_t stride_dst, dpct::queue_ptr stream);

// rows [r0, r0 + nr) of a reordered 2D weight of m rows of k values, to f16. Returns false for a weight it does not take,
// nr == 0 only asks.
bool ggml_sycl_dense_dequant_rows_esimd(ggml_type type, const void * w, int64_t k, int64_t m, int64_t r0, int64_t nr, sycl::half * out,
                                        dpct::queue_ptr stream);

#endif // GGML_SYCL_DENSE_MV_HPP
