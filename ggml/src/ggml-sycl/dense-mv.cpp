// Mat-vec over a dense reordered weight, 1 to 8 columns, f32 activation, for the types without a kernel in dmmv.cpp.
// One thread computes R rows over the whole row length, in steps of 256 values, with no SLM and no barrier.

#include "dense-mv.hpp"

#ifdef GGML_SYCL_DENSE_MV_HAS_ESIMD

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "esimd.hpp"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;

namespace ggml_sycl_dense_mv {



// A decoder gives the 256 values of a step as 16 groups of 16.
// SPLIT: groups 0..7 are values 0..15 of each block of 32, groups 8..15 are values 16..31 (nibble order).
using step = simd<float, 256>;

template <bool SPLIT> constexpr int group_offset(int g) {
    return SPLIT ? 32 * (g % 8) + 16 * (g / 8) : 16 * g;
}

// one scale per group
ESIMD_INLINE void scale_groups(step & v, simd<float, 16> s) {
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const float f = s[g];
        v.template select<16, 1>(16 * g) *= f;
    }
}

// one scale and one offset per block of 32, SPLIT order
ESIMD_INLINE void scale_blocks(step & v, simd<float, 8> s, simd<float, 8> m) {
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const float f = s[g % 8];
        const float o = m[g % 8];
        v.template select<16, 1>(16 * g) = v.template select<16, 1>(16 * g) * f + o;
    }
}

template <int N> ESIMD_INLINE simd<float, N> load_half(const uint8_t * p) {
    // kernel-lint: load16  # f16 factors, 2-byte aligned for an odd block index
    // NOLINTNEXTLINE(custom-esimd-narrow-alignment): 2-byte aligned for an odd block index
    simd<sycl::half, N> h = esimd::block_load<sycl::half, N>((const sycl::half *) p, esimd::element_aligned_tag{});
    return esimd::convert<float>(h);
}

// low nibbles of the 128 bytes, then the high ones
ESIMD_INLINE simd<uint32_t, 64> nibbles(const uint8_t * qs) {
    simd<uint32_t, 32> q = esimd::block_load<uint32_t, 32>((const uint32_t *) qs);
    simd<uint32_t, 64> w;
    w.template select<32, 1>(0)  = q & 0x0f0f0f0fu;
    w.template select<32, 1>(32) = (q >> 4) & 0x0f0f0f0fu;
    return w;
}

// bit 4 of the values from the 8 dwords of high bits
ESIMD_INLINE simd<uint32_t, 64> high_bits(const uint8_t * qh) {
    simd<uint32_t, 8>  h = esimd::block_load<uint32_t, 8>((const uint32_t *) qh);
    simd<uint32_t, 64> w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w.template select<8, 4>(i)      = (((h >> (4 * i)) & 0xfu) * 0x00204081u) & 0x01010101u;
        w.template select<8, 4>(32 + i) = (((h >> (16 + 4 * i)) & 0xfu) * 0x00204081u) & 0x01010101u;
    }
    return w << 4;
}

ESIMD_INLINE simd<float, 16> twice(simd<float, 8> d) {
    simd<float, 16> s;
    s.template select<8, 1>(0) = d;
    s.template select<8, 1>(8) = d;
    return s;
}

ESIMD_INLINE simd<float, 256> iq4_nl_values(simd<uint32_t, 64> w) {
    simd<uint8_t, 256> n = w.template bit_cast_view<uint8_t>();
    return ggml_sycl_esimd::iq4_nl_values<256>(n);
}

// 32 grid entries of 8 bytes (8, 25 or 43) with a sign bit each, one scale per 16 values
ESIMD_INLINE void iq2_step(const uint64_t * grid, simd<uint32_t, 32> index, simd<uint32_t, 8> signs, simd<uint8_t, 8> sc, float d, step & o) {
    simd<uint64_t, 32> g = esimd::gather<uint64_t, 32>(grid, index * 8u);
    o = esimd::convert<float>(simd<uint8_t, 256>(g.template bit_cast_view<uint8_t>()));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t bits = signs[i];
        simd<float, 32> t = o.template select<32, 1>(32 * i);
        t.merge(-t, esimd::unpack_mask<32>(bits));
        o.template select<32, 1>(32 * i) = t;
    }
    simd<uint16_t, 8> s = sc;
    simd<float, 16> f;
    f.template select<8, 2>(0) = esimd::convert<float>(simd<uint16_t, 8>(s & 0xf));
    f.template select<8, 2>(1) = esimd::convert<float>(simd<uint16_t, 8>(s >> 4));
    scale_groups(o, (f + 0.5f) * (d * 0.25f));
}

// nb: blocks of the weight, ib: first block of the step
struct q4_1 {
    static constexpr bool SPLIT = true;
    static constexpr int  QK = 32;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        simd<uint32_t, 64> q  = nibbles(w + ib * 16);
        simd<float, 16>    dm = load_half<16>(w + nb * 16 + ib * 4);
        o = esimd::convert<float>(simd<uint8_t, 256>(q.template bit_cast_view<uint8_t>()));
        scale_blocks(o, dm.template select<8, 2>(0), dm.template select<8, 2>(1));
    }
};

struct q5_1 {
    static constexpr bool SPLIT = true;
    static constexpr int  QK = 32;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        simd<uint32_t, 64> q  = nibbles(w + ib * 16) | high_bits(w + nb * 16 + ib * 4);
        simd<float, 16>    dm = load_half<16>(w + nb * 20 + ib * 4);
        o = esimd::convert<float>(simd<uint8_t, 256>(q.template bit_cast_view<uint8_t>()));
        scale_blocks(o, dm.template select<8, 2>(0), dm.template select<8, 2>(1));
    }
};

struct q5_0 {
    static constexpr bool SPLIT = true;
    static constexpr int  QK = 32;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        simd<uint32_t, 64> q = nibbles(w + ib * 16) | high_bits(w + nb * 16 + ib * 4);
        o = esimd::convert<float>(simd<uint8_t, 256>(q.template bit_cast_view<uint8_t>())) - 16.0f;
        scale_groups(o, twice(load_half<8>(w + nb * 20 + ib * 2)));
    }
};

struct iq4_nl {
    static constexpr bool SPLIT = true;
    static constexpr int  QK = 32;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        o = iq4_nl_values(nibbles(w + ib * 16));
        scale_groups(o, twice(load_half<8>(w + nb * 16 + ib * 2)));
    }
};

// kernel-lint-scope: load16  # the f16 factor and packed scales of one super-block, 2-byte aligned for an odd block index
struct iq4_xs {
    static constexpr bool SPLIT = true;
    static constexpr int  QK = 256;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        o = iq4_nl_values(nibbles(w + ib * 128));
        const float    d  = ((const sycl::half *) (w + nb * 128))[ib];
        const uint32_t sh = ((const uint16_t *) (w + nb * 130))[ib];
        const uint32_t sl = ((const uint32_t *) (w + nb * 132))[ib];
        const simd<uint32_t, 8> lane(0, 1);
        simd<int32_t, 8> ls = ((simd<uint32_t, 8>(sl) >> (lane * 4)) & 0xfu) | (((simd<uint32_t, 8>(sh) >> (lane * 2)) & 3u) << 4);
        scale_groups(o, twice(esimd::convert<float>(simd<int32_t, 8>(ls - 32)) * d));
    }
};

struct iq2_s {
    static constexpr bool SPLIT = false;
    static constexpr int  QK = 256;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        simd<uint32_t, 16> qs = esimd::block_load<uint32_t, 16>((const uint32_t *) (w + ib * 64));
        simd<uint32_t, 2>  qh = esimd::block_load<uint32_t, 2>((const uint32_t *) (w + nb * 64 + ib * 8));
        simd<uint8_t, 8>   sc = esimd::block_load<uint8_t, 8>(w + nb * 72 + ib * 8);
        // kernel-lint: load16  # the f16 factor and packed scales of one super-block, 2-byte aligned for an odd block index
        const float        d  = ((const sycl::half *) (w + nb * 80))[ib];
        simd<uint32_t, 32> index = simd<uint8_t, 32>(qs.template bit_cast_view<uint8_t>().template select<32, 1>(0));
        simd<uint32_t, 8>  h     = simd<uint8_t, 8>(qh.template bit_cast_view<uint8_t>());
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            index.template select<8, 4>(l) |= (h << (8 - 2 * l)) & 0x300u;
        }
        iq2_step(iq2s_grid, index, qs.template select<8, 1>(8), sc, d, o);
    }
};

struct iq2_xs {
    static constexpr bool SPLIT = false;
    static constexpr int  QK = 256;
    ESIMD_INLINE static void load(const uint8_t * w, size_t nb, size_t ib, step & o) {
        simd<uint32_t, 16> qs = esimd::block_load<uint32_t, 16>((const uint32_t *) (w + ib * 64));
        simd<uint8_t, 8>   sc = esimd::block_load<uint8_t, 8>(w + nb * 64 + ib * 8);
        // kernel-lint: load16  # the f16 factor and packed scales of one super-block, 2-byte aligned for an odd block index
        const float        d  = ((const sycl::half *) (w + nb * 72))[ib];
        simd<uint16_t, 32> q  = qs.template bit_cast_view<uint16_t>();
        simd<uint32_t, 32> s  = simd<uint32_t, 32>(q) >> 9;
        // the 8th sign makes the number of negative values even
        simd<uint32_t, 32> p  = s ^ (s >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        s |= (p & 1u) << 7;
        simd<uint32_t, 8> signs = s.template select<8, 4>(0);
#pragma unroll
        for (int l = 1; l < 4; ++l) {
            signs |= simd<uint32_t, 8>(s.template select<8, 4>(l)) << (8 * l);
        }
        iq2_step(iq2xs_grid, simd<uint32_t, 32>(q) & 511u, signs, sc, d, o);
    }
};

template <typename F, int C, int R, bool GRF256> struct kernel {
    const uint8_t *  w;
    const float *    y;
    float *          dst;
    int              k, m, ncols;
    int64_t          stride_y, stride_dst;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<GRF256 ? 256 : 128> };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int    row0  = (int) it.get_global_id(0) * R;
        const int    steps = k / 256;
        const int    bs    = 256 / F::QK;
        const size_t bpr   = k / F::QK;
        const size_t nb    = (size_t) m * bpr;

        simd<float, 32 * R * C> acc = 0.0f;
        for (int i = 0; i < steps; ++i) {
            simd<float, 256 * C> yv;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                // a column past ncols repeats the last one and is not stored
                const int col = c < ncols ? c : ncols - 1;
                yv.template select<256, 1>(256 * c) = esimd::block_load<float, 256>(y + col * stride_y + (int64_t) i * 256);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r < m ? row0 + r : m - 1; // a row past m repeats the last one and is not stored
                step      v;
                F::load(w, nb, (size_t) row * bpr + (size_t) i * bs, v);
#pragma unroll
                for (int c = 0; c < C; ++c) {
#pragma unroll
                    for (int g = 0; g < 16; ++g) {
                        acc.template select<16, 1>(32 * (r * C + c) + 16 * (g % 2)) +=
                            v.template select<16, 1>(16 * g) * yv.template select<16, 1>(256 * c + group_offset<F::SPLIT>(g));
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                if (row0 + r < m && c < ncols) {
                    simd<float, 32> a = acc.template select<32, 1>(32 * (r * C + c));
                    dst[c * stride_dst + row0 + r] = esimd::reduce<float>(a, std::plus<>{});
                }
            }
        }
    }
};

template <typename F, int C, int R, bool GRF256>
static void launch(const void * w, const float * y, float * dst, int k, int m, int ncols, int64_t stride_y, int64_t stride_dst,
            dpct::queue_ptr stream) {
    stream->parallel_for(sycl::nd_range<1>((m + R - 1) / R, 1),
                         kernel<F, C, R, GRF256>{ (const uint8_t *) w, y, dst, k, m, ncols, stride_y, stride_dst });
}

template <typename F>
static void run(const void * w, const float * y, float * dst, int k, int m, int ncols, int64_t stride_y, int64_t stride_dst,
         dpct::queue_ptr stream) {
    // 4 columns cost about as much as one, and 8 at once less than 4 + 4
    for (int c = 0; c < ncols; c += 8) {
        const int     n  = std::min(8, ncols - c);
        const float * yc = y + c * stride_y;
        float *       dc = dst + c * stride_dst;
        if (n == 1) {
            launch<F, 1, 2, false>(w, yc, dc, k, m, n, stride_y, stride_dst, stream);
        } else if (n == 2) {
            launch<F, 2, 1, false>(w, yc, dc, k, m, n, stride_y, stride_dst, stream);
        } else if (n <= 4) {
            launch<F, 4, 2, true>(w, yc, dc, k, m, n, stride_y, stride_dst, stream);
        } else if (n <= 6) {
            launch<F, 6, 2, true>(w, yc, dc, k, m, n, stride_y, stride_dst, stream);
        } else {
            launch<F, 8, 2, true>(w, yc, dc, k, m, n, stride_y, stride_dst, stream);
        }
    }
}

// 256 values of the weight to f16, in their own order
template <typename F> struct dequant_kernel {
    const uint8_t * w;
    sycl::half *    out;
    size_t          nb, ib0;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t i = it.get_global_id(0);
        step v;
        F::load(w, nb, ib0 + i * (256 / F::QK), v);
        simd<sycl::half, 256> t = esimd::convert<sycl::half>(v);
        simd<sycl::half, 256> h;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            h.template select<16, 1>(group_offset<F::SPLIT>(g)) = t.template select<16, 1>(16 * g);
        }
        // kernel-lint: store16  # a row of f16 output can start at any multiple of 2 bytes
        // NOLINTNEXTLINE(custom-esimd-narrow-alignment): the caller sets the alignment of out
        esimd::block_store<sycl::half, 256>(out + i * 256, h, esimd::element_aligned_tag{});
    }
};

template <typename F>
static void dequant_rows(const void * w, int64_t k, int64_t m, int64_t r0, int64_t nr, sycl::half * out, dpct::queue_ptr stream) {
    // nd_range, not range: the runtime may round a plain range up, and an ESIMD kernel cannot drop the extra items
    stream->parallel_for(sycl::nd_range<1>(nr * k / 256, 1), dequant_kernel<F>{ (const uint8_t *) w, out, (size_t) (m * k / F::QK), (size_t) (r0 * k / F::QK) });
}

} // namespace ggml_sycl_dense_mv

#define DENSE_MV_TYPES(X) \
    X(Q4_1,   q4_1)       \
    X(Q5_0,   q5_0)       \
    X(Q5_1,   q5_1)       \
    X(IQ4_NL, iq4_nl)     \
    X(IQ4_XS, iq4_xs)     \
    X(IQ2_S,  iq2_s)      \
    X(IQ2_XS, iq2_xs)

bool ggml_sycl_dense_dequant_rows_esimd(ggml_type type, const void * w, int64_t k, int64_t m, int64_t r0, int64_t nr, sycl::half * out,
                                        dpct::queue_ptr stream) {
    if (k <= 0 || k % 256 != 0 || !ggml_sycl_dense_mv_supports_type(type)) {
        return false;
    }
    if (nr == 0) {
        return true;
    }
    switch (type) {
#define DENSE_DEQUANT_CASE(T, F) \
        case GGML_TYPE_##T: ggml_sycl_dense_mv::dequant_rows<ggml_sycl_dense_mv::F>(w, k, m, r0, nr, out, stream); return true;
        DENSE_MV_TYPES(DENSE_DEQUANT_CASE)
#undef DENSE_DEQUANT_CASE
        default: return false;
    }
}

bool ggml_sycl_dense_mv_esimd(ggml_type type, const void * w, const float * y, float * dst, int64_t k, int64_t m, int64_t ncols,
                              int64_t stride_y, int64_t stride_dst, dpct::queue_ptr stream) {
    if (k <= 0 || k % 256 != 0 || k > INT32_MAX || m <= 0 || m > INT32_MAX - 1 || ncols <= 0 || ncols > INT32_MAX) {
        return false;
    }
    switch (type) {
#define DENSE_MV_CASE(T, F) \
        case GGML_TYPE_##T: ggml_sycl_dense_mv::run<ggml_sycl_dense_mv::F>(w, y, dst, (int) k, (int) m, (int) ncols, stride_y, stride_dst, stream); return true;
        DENSE_MV_TYPES(DENSE_MV_CASE)
#undef DENSE_MV_CASE
        default: return false;
    }
}

#else

bool ggml_sycl_dense_mv_esimd(ggml_type, const void *, const float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t,
                              dpct::queue_ptr) {
    return false;
}

bool ggml_sycl_dense_dequant_rows_esimd(ggml_type, const void *, int64_t, int64_t, int64_t, int64_t, sycl::half *, dpct::queue_ptr) {
    return false;
}

#endif // GGML_SYCL_DENSE_MV_HAS_ESIMD
