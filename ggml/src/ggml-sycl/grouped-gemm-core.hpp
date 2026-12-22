#ifndef GGML_SYCL_GROUPED_GEMM_CORE_HPP
#define GGML_SYCL_GROUPED_GEMM_CORE_HPP

// The k loop shared by the ESIMD dequant GEMMs (grouped MoE, dense): a thread owns MR weight rows x NT * NW
// columns of packed B, dequantizes the rows' weights of each k step in registers and multiplies them with dpas.
// The kernels differ only in how they map threads to tiles and how they store the result.

#include "gemm-decode-esimd.hpp"

// Accumulators and k step of one thread. F: the weight format (gg_esimd_a), T: the dpas operand type, A: the
// gg_arch, NT: dpas column tiles of NW columns. A_FIRST: decode all row groups first, then stream the B tiles
// one at a time (one B tile live, for wide NT); else load all B tiles first and decode one row group at a time.
template <typename F, typename T, typename A, int NT, bool A_FIRST> struct grouped_gemm_core {
    static constexpr int MR  = A::MR;
    static constexpr int NW  = A::NW;
    static constexpr int RC  = GG_RC;
    static constexpr int RG  = MR / RC;

    static_assert(!A_FIRST || A::L2D, "A_FIRST reads B with 2D block loads");

    sycl::ext::intel::esimd::simd<float, RC * NW> acc[RG][NT];

    ESIMD_INLINE void zero() {
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[g][nt] = 0.0f;
            }
        }
    }

    // B tile nt of k step kb: [16 k pairs][NW columns]. bw: bytes of one packed B row
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<uint32_t, 16 * NW> load_b(const uint32_t * bp, unsigned bw, int K,
                                                                                 int b0, int kb, int nt) {
        return ggml_sycl_xmx::esimd::load_2d<typename A::HW, uint32_t, NW, 16>(bp, bw - 1, K / 2 - 1, bw - 1,
                                                                             b0 + nt * NW, kb * 16);
    }

    // k step kb against the B columns from b0; sb holds the metadata of the current stored block
    template <typename Sl>
    ESIMD_INLINE void step(typename F::sb_t & sb, const Sl & sl, const uint32_t * bp, int Npad, int K, int b0,
                           int kb) {
        using namespace sycl::ext::intel::esimd;
        namespace xmx    = ggml_sycl_xmx::esimd;
        const unsigned bw = (unsigned) Npad * 4;
        typename F::raw r;
        gg_esimd_load<F>(r, sb, sl, kb);

        if constexpr (A_FIRST) {
            // first B tile loads while the weights decode
            simd<uint32_t, 16 * NW> b = load_b(bp, bw, K, b0, kb, 0);
            gg_esimd::a_vals<T>     av[RG];
            auto                    keep = [&](auto gc, gg_esimd::a_vals<T> & v) SYCL_ESIMD_FUNCTION { av[decltype(gc)::value] = v; };
            gg_esimd_row_groups<F, T, MR>(r, keep);
            auto col_tile = [&](auto ntc) SYCL_ESIMD_FUNCTION {
                constexpr int           nt = decltype(ntc)::value;
                simd<uint32_t, 16 * NW> bn;
                if constexpr (nt + 1 < NT) {
                    bn = load_b(bp, bw, K, b0, kb, nt + 1);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    simd<uint32_t, 8 * NW> bh32 = b.template select<8 * NW, 1>(h * 8 * NW);
                    simd<T, 16 * NW>       bh   = bh32.template bit_cast_view<T>();
#pragma unroll
                    for (int g = 0; g < RG; ++g) {
                        simd<T, RC * 16> at = av[g].template select<RC * 16, 1>(h * RC * 16);
                        acc[g][nt]          = xmx::dpas<8, RC, float, float>(acc[g][nt], bh, at);
                    }
                }
                if constexpr (nt + 1 < NT) {
                    b = bn;
                }
            };
            gg_esimd::static_for<0, NT>::run(col_tile);
        } else {
            simd<uint32_t, 16 * NW> b[NT]; // [16 k pairs][NW columns] each
            if constexpr (A::L2D) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = load_b(bp, bw, K, b0, kb, nt);
                }
            } else {
                // no 2D block loads: one block load per packed row, cut into the tiles in registers
                constexpr int           BN = NT * NW;
                simd<uint32_t, 16 * BN> bm;
#pragma unroll
                for (int r16 = 0; r16 < 16; ++r16) {
                    bm.template select<BN, 1>(r16 * BN) =
                        block_load<uint32_t, BN>(bp + (size_t) (kb * 16 + r16) * Npad + b0, overaligned_tag<16>{});
                }
                auto bv = bm.template bit_cast_view<uint32_t, 16, BN>();
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = bv.template select<16, 1, NW, 1>(0, nt * NW);
                }
            }
            // g a compile-time constant: with a runtime g the larger decodes were left rolled
            auto row_group = [&](auto gc, gg_esimd::a_vals<T> & av) SYCL_ESIMD_FUNCTION {
                constexpr int g = decltype(gc)::value;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    simd<T, RC * 16> at = av.template select<RC * 16, 1>(h * RC * 16);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<uint32_t, 8 * NW> bh32 = b[nt].template select<8 * NW, 1>(h * 8 * NW);
                        simd<T, 16 * NW>       bh   = bh32.template bit_cast_view<T>();
                        acc[g][nt]                  = xmx::dpas<8, RC, float, float>(acc[g][nt], bh, at);
                    }
                }
            };
            gg_esimd_row_groups<F, T, MR>(r, row_group);
        }
    }

    // column c of the tile, the MR rows in order. Call with c a compile-time constant (an unrolled loop): a
    // runtime index sends the accumulators to private memory
    ESIMD_INLINE sycl::ext::intel::esimd::simd<float, MR> column(const int c) {
        sycl::ext::intel::esimd::simd<float, MR> col;
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            col.template select<RC, 1>(g * RC) = acc[g][c / NW].template select<RC, NW>(c % NW);
        }
        return col;
    }
};

#endif // GGML_SYCL_GROUPED_GEMM_CORE_HPP
