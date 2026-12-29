#include "small-gemm.hpp"
#include "dmmv.hpp"

// split-K f32 GEMM for small M*N and long K: a work-item owns one output and one K slice,
// the KSPLIT partials of an output are summed through the sub-group and SLM
static constexpr int SK_WG_SIZE      = 256;
static constexpr int SK_VEC          = 4;
static constexpr int SK_WIDE_TILE_MN = 16;
static constexpr int SK_MID_TILE_MN  = 4;
static constexpr int SK_TINY_TILE_MN = 1;
static constexpr int SK_MIN_GROUPS   = 32;
static constexpr int64_t SK_MAX_MNK  = 256 * 256 * 256;

template <int TILE_MN, int VEC>
static void small_gemm_f32(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst,
                           const int M, const int N, const int K, const int lda, const int ldd, const sycl::uint3 M_fd,
                           sycl::local_accessor<float, 1> part, const sycl::nd_item<1> & item) {
    constexpr int KSPLIT = SK_WG_SIZE / TILE_MN;
    static_assert(KSPLIT % WARP_SIZE == 0, "an output must own whole sub-groups");
    constexpr int NSG = KSPLIT / WARP_SIZE;

    const int  lid = item.get_local_id(0);
    const int  t   = lid / KSPLIT;
    const int  ks  = lid - t * KSPLIT;
    const int  o   = item.get_group(0) * TILE_MN + t;
    const bool ok  = o < M * N;
    const int  n   = ok ? fastdiv((uint32_t) o, M_fd) : 0;
    const int  m   = ok ? o - n * M : 0;

    float acc = 0.0f;
    if (ok) {
        const float * arow = a + (size_t) m * lda;
        const float * brow = b + (size_t) n * K;
        // the k slice index runs fastest, so a sub-group reads a contiguous run of both rows
        for (int k = ks * VEC; k < K; k += KSPLIT * VEC) {
            if constexpr (VEC == 4) {
                const sycl::float4 av = *(const sycl::float4 *) (arow + k);
                const sycl::float4 bv = *(const sycl::float4 *) (brow + k);
                acc += av.x() * bv.x() + av.y() * bv.y() + av.z() * bv.z() + av.w() * bv.w();
            } else {
                acc += arow[k] * brow[k];
            }
        }
    }

    acc = sycl::reduce_over_group(item.get_sub_group(), acc, std::plus<>());
    if (ks % WARP_SIZE == 0) {
        part[t * NSG + ks / WARP_SIZE] = acc;
    }
    sycl::group_barrier(item.get_group());

    if (ok && ks == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NSG; ++s) {
            sum += part[t * NSG + s];
        }
        dst[(size_t) n * ldd + m] = sum;
    }
}

template <int TILE_MN, int VEC>
static void small_gemm_f32_launch(const float * a, const float * b, float * dst, int M, int N, int K, int lda, int ldd,
                                  dpct::queue_ptr stream) {
    const int64_t groups = ((int64_t) M * N + TILE_MN - 1) / TILE_MN;
    const sycl::uint3 M_fd = init_fastdiv_values(M);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part(SK_WG_SIZE / WARP_SIZE, cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * SK_WG_SIZE), sycl::range<1>(SK_WG_SIZE)),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             small_gemm_f32<TILE_MN, VEC>(a, b, dst, M, N, K, lda, ldd, M_fd, part, item);
                         });
    });
}

template <int TILE_MN>
static void small_gemm_f32_launch(const float * a, const float * b, float * dst, int M, int N, int K, int lda, int ldd,
                                  bool vec, dpct::queue_ptr stream) {
    if (vec) {
        small_gemm_f32_launch<TILE_MN, SK_VEC>(a, b, dst, M, N, K, lda, ldd, stream);
    } else {
        small_gemm_f32_launch<TILE_MN, 1>(a, b, dst, M, N, K, lda, ldd, stream);
    }
}

static bool small_gemm_f32_ok(int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldd, dpct::queue_ptr stream) {
    return M > 0 && N > 0 && K > 0 && M * N * K <= SK_MAX_MNK && lda <= INT32_MAX && ldd <= INT32_MAX &&
           stream->get_device().get_info<sycl::info::device::max_work_group_size>() >= (size_t) SK_WG_SIZE;
}

bool ggml_sycl_small_gemm_f32(const float * a, const float * b, float * dst, int64_t M, int64_t N, int64_t K,
                              int64_t lda, int64_t ldd, dpct::queue_ptr stream) {
    if (!small_gemm_f32_ok(M, N, K, lda, ldd, stream)) {
        return false;
    }

    // one token: the ESIMD mat-vec, when enabled and the shape suits it
    if (N == 1 && ldd >= M && ggml_sycl_f32_mat_vec_esimd(a, b, dst, M, K, lda, stream)) {
        return true;
    }

    const int64_t mn  = M * N;
    const bool    vec = K % SK_VEC == 0 && lda % SK_VEC == 0 &&
                        ((uintptr_t) a | (uintptr_t) b) % (SK_VEC * sizeof(float)) == 0;

    // spread the outputs over enough work-groups; when M*N is too small for that, split K deeper instead
    if (mn >= SK_MIN_GROUPS * SK_WIDE_TILE_MN) {
        small_gemm_f32_launch<SK_WIDE_TILE_MN>(a, b, dst, (int) M, (int) N, (int) K, (int) lda, (int) ldd, vec, stream);
    } else if (mn >= SK_MIN_GROUPS * SK_MID_TILE_MN) {
        small_gemm_f32_launch<SK_MID_TILE_MN>(a, b, dst, (int) M, (int) N, (int) K, (int) lda, (int) ldd, vec, stream);
    } else {
        small_gemm_f32_launch<SK_TINY_TILE_MN>(a, b, dst, (int) M, (int) N, (int) K, (int) lda, (int) ldd, vec, stream);
    }
    return true;
}
