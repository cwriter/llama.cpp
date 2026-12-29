#ifndef GGML_SYCL_SMALL_GEMM_HPP
#define GGML_SYCL_SMALL_GEMM_HPP

#include "common.hpp"

// dst[n*ldd + m] = sum_k a[m*lda + k] * b[n*K + k], split-K for small M*N with long K
// Returns false when the case is not handled (shape too large or device too small).
bool ggml_sycl_small_gemm_f32(const float * a, const float * b, float * dst, int64_t M, int64_t N, int64_t K,
                              int64_t lda, int64_t ldd, dpct::queue_ptr stream);

#endif // GGML_SYCL_SMALL_GEMM_HPP
