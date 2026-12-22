#include "fused-gemm-esimd.hpp"
#include "grouped-gemm-core.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// One thread owns MR rows of one expert's weight and one BN-wide tile of the schedule, over the
// whole K. Per k step (32 values) it loads the rows' stored bits, dequantizes them in registers to
// the f16 A operand of dpas (RC = 8 rows x 16 k, row major) and multiplies it with the packed B,
// which is already the dpas VNNI operand: [K/2][Npad][2] halves, NW columns a dpas.
//
// The joint_matrix kernel dequantizes into SLM and reads it back in the same sub-group, which is
// staging, not sharing; dpas takes registers, so that round trip and its barriers are gone here.
// Its K split over GGML_SYCL_GG_KSPLIT sub-groups is reproduced as sequential K ranges summed in
// the same ascending order as its tile_c reduction, and every format (gemm-decode-esimd.hpp) rounds A exactly as its
// fg_reorder_a stage does, so the output is the same bits.

// T is the dpas operand type, sycl::half or bfloat16: the type B is packed in. A is decoded straight
// into T, so a bf16 A is the f32 decode rounded once, at the cost of an f16 one. AOS: the weight
// is in the canonical block layout rather than the reorder (SoA) one. A: the gg_arch built for.
template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct grouped_gemm_esimd_kernel {
    using F = gg_esimd_a<block_q_t, A::MR>;

    const char *              src0_dd;
    size_t                    expert_stride;
    const ggml_sycl_gg_tile * tiles;
    const T *                 packed;
    float *                   dst;
    int                       M;
    int                       Npad;
    int                       K;
    bool                      tight;
    ggml_sycl_gg_rows         dst_rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (fg_built<A::NW>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = ggml_sycl_xmx::esimd;
        constexpr int MR = A::MR;
        constexpr int NW = A::NW;
        constexpr int RC = GG_RC;
        constexpr int RG = MR / RC; // dpas row groups of this thread
        constexpr int BN = GGML_SYCL_GG_BN;
        constexpr int NT = BN / NW;

        if constexpr (F::slm_bytes > 0) {
            // the format's lookup table; a work-group is one thread, so nothing else writes it
            slm_init<F::slm_bytes>();
            F::init_slm();
        }

        const int mblocks = M / MR;
        const int gid     = it.get_global_id(0);
        const int t       = gid / mblocks;
        const int m0      = (gid % mblocks) * MR;

        const ggml_sycl_gg_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return;
        }
        const int b0 = tight ? tile.n0 : t * BN;

        // the slice of this expert
        const int             bpr = K / F::qk;
        const gg_esimd::slice<MR, typename A::HW> sl = { (const uint8_t *) src0_dd + (size_t) tile.expert * expert_stride,
                                                 M, bpr, M * bpr, m0, AOS, (int) sizeof(block_q_t) };
        const uint32_t *      bp  = (const uint32_t *) packed;
        const int             nstep = K / GG_QK;

        grouped_gemm_core<F, T, A, NT, false> core;
        core.zero();
        simd<float, RC * NW> total[KS > 1 ? RG : 1][KS > 1 ? NT : 1];
        if constexpr (KS > 1) {
#pragma unroll
            for (int g = 0; g < RG; ++g) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    total[g][nt] = 0.0f;
                }
            }
        }

        // The tile's route map and routing weights, gathered once up front; the K loop hides their
        // latency, and the epilogue below reads them at compile-time indices.
        const int          ncols = tile.n1 - tile.n0;
        simd_mask<BN>      cm    = simd<int32_t, BN>(0, 1) < ncols;
        simd<int32_t, BN>  i1 = 0, i2 = 0, r1 = 0; // r1: the dst row slot, i1 % ne1
        simd<float, BN>    wt = 0.0f;
        if (dst_rows.map) {
            const int32_t *    mp = (const int32_t *) (dst_rows.map + tile.n0);
            simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
            i1 = gather<int32_t, BN>(mp, mo, cm);
            i2 = gather<int32_t, BN>(mp + 1, mo, cm);
            // once per thread in 32 bits: a 64-bit modulo per column is emulated, and at 20 columns a
            // tile it cost more than the whole GEMM (7.2 vs 3.1 ms)
            r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);
            if (dst_rows.w) {
                simd<uint32_t, BN> wo = simd<uint32_t, BN>(i1) * (uint32_t) dst_rows.w_nb1 +
                                        simd<uint32_t, BN>(i2) * (uint32_t) dst_rows.w_nb2;
                wt = gather<float, BN>((const float *) dst_rows.w, wo, cm);
            }
        }

        // One k step at a time: the format's stored bits for the MR rows, and the 16 k pairs x NW
        // columns of packed B per dpas column tile, one 2D block message each (without 2D loads, one
        // block load per packed row, cut into the tiles in registers). A second stage in
        // flight spilled 7 KB of the 256 registers and ran 1.6x slower; the other threads of the
        // XVE hide the load latency instead.
        // A stored block's metadata (its sub-block scales) is loaded once per block. With KS > 1 the
        // K split of the joint_matrix kernel is reproduced for bit-identical output (a second set of
        // accumulators); KS == 1 sums the whole K in one, which is a different f32 rounding order and
        // frees the 4 KB of registers the second set holds.
        int              split     = 0;
        int              split_end = KS > 1 ? nstep / KS : nstep;
        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            core.step(sb, sl, bp, Npad, K, b0, kb);
            if constexpr (KS > 1) {
                // the K split's range ends, in k steps; a range's partial joins the total when it closes
                if (kb + 1 == split_end) {
#pragma unroll
                    for (int g = 0; g < RG; ++g) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            total[g][nt] += core.acc[g][nt];
                            core.acc[g][nt] = 0.0f;
                        }
                    }
                    ++split;
                    split_end = ((split + 1) * nstep) / KS;
                }
            }
        }
        (void) split;
        (void) split_end;

        // column c of the tile: MR consecutive floats of one dst row. Unrolled, so c indexes the
        // accumulators at compile time; a runtime index sends them all to private memory.
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col;
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if constexpr (KS > 1) {
                    col.template select<RC, 1>(g * RC) = total[g][c / NW].template select<RC, NW>(c % NW);
                } else {
                    col.template select<RC, 1>(g * RC) = core.acc[g][c / NW].template select<RC, NW>(c % NW);
                }
            }
            const int n = tile.n0 + c;
            if (dst_rows.map) {
                if (dst_rows.w) {
                    float * out = (float *) (dst_rows.base + i2[c] * dst_rows.nb2) + m0;
                    simd<uint32_t, 16> off(0, sizeof(float));
#pragma unroll
                    for (int u = 0; u < MR / 16; ++u) {
                        atomic_update<atomic_op::fadd, float, 16>(out + u * 16, off,
                                                                  col.template select<16, 1>(u * 16) * (float) wt[c]);
                    }
                } else {
                    float * out = (float *) (dst_rows.base + (size_t) r1[c] * dst_rows.nb1 + i2[c] * dst_rows.nb2) + m0;
                    block_store<float, MR>(out, col, element_aligned_tag{});
                }
            } else {
                block_store<float, MR>(dst + (size_t) n * M + m0, col, element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// Dense (single matrix) dequant GEMM: a thread owns MR weight rows x NT * NW columns over the whole K, so one
// decode feeds NT dpas column tiles. Threads go in groups of GM row blocks with all column tiles of the group
// together, so concurrent threads share weight rows in L2 instead of streaming the whole weight per column tile.
template <typename block_q_t, typename T, bool AOS, typename A, int NT> struct dense_gemm_esimd_kernel {
    using F = gg_esimd_a<block_q_t, A::MR>;

    const char * weights;
    const T *    packed;
    float *      dst;
    int          M;
    int          N;
    int          Npad;
    int          K;
    int          GM;
    int          KS; // K ranges; > 1 adds them atomically into a zeroed dst

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (fg_built<A::NW>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        constexpr int MR  = A::MR;
        constexpr int BNT = NT * A::NW;
        constexpr int KPB = F::qk / GG_QK;

        if constexpr (F::slm_bytes > 0) {
            slm_init<F::slm_bytes>();
            F::init_slm();
        }

        const int mblocks = M / MR;
        const int ntiles  = (N + BNT - 1) / BNT;
        const int gall    = it.get_global_id(0);
        const int ks      = gall / (mblocks * ntiles);
        const int gid     = gall - ks * mblocks * ntiles;
        const int grp     = gid / (GM * ntiles);
        const int in      = gid - grp * GM * ntiles;
        const int gm      = GM < mblocks - grp * GM ? GM : mblocks - grp * GM;
        const int mb      = grp * GM + in % gm;
        const int t       = in / gm;
        const int m0      = mb * MR;
        const int n0      = t * BNT;
        const int ncols   = BNT < N - n0 ? BNT : N - n0;

        const int                                 bpr = K / F::qk;
        const gg_esimd::slice<MR, typename A::HW> sl  = { (const uint8_t *) weights, M, bpr, M * bpr, m0, AOS,
                                                          (int) sizeof(block_q_t) };
        const uint32_t *                          bp  = (const uint32_t *) packed;
        // K range of this thread, in whole stored blocks
        const int                                 kb_begin = (ks * bpr / KS) * KPB;
        const int                                 kb_end   = ((ks + 1) * bpr / KS) * KPB;

        grouped_gemm_core<F, T, A, NT, true> core;
        core.zero();
        typename F::sb_t sb;
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            core.step(sb, sl, bp, Npad, K, n0, kb);
        }

#pragma unroll
        for (int c = 0; c < BNT; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col = core.column(c);
            float * out = dst + (size_t) (n0 + c) * M + m0;
            if (KS > 1) {
                simd<uint32_t, 16> off(0, sizeof(float));
#pragma unroll
                for (int u = 0; u < MR / 16; ++u) {
                    atomic_update<atomic_op::fadd, float, 16>(out + u * 16, off, col.template select<16, 1>(u * 16));
                }
            } else {
                block_store<float, MR>(out, col, element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The paired gate/up GEMM of the fused MoE chain, as fg_gate_up_pack_kernel computes it: per tile t
// of the schedule, gate and up rows [m0, m0 + MR) of the expert times the packed B at column t * BN,
// and silu(gate) * up stored as T (f16 or bf16, the dpas operand type) straight into the down GEMM's packed B
// ([F/2][Npad][2], output rows paired), columns past the tile's routes as 0. Merged (one tensor of 2F rows, gate first) and
// separate weights take the same path: a slice per product.
//
// A work-group is two threads, one per product, each with the grouped kernel's register budget; the
// up thread hands its accumulators to the gate thread through SLM for the epilogue, which is sharing
// between the two. One thread holding both products' accumulators kept too few registers for loads
// in flight and ran 1.5x slower than two separate launches, and interleaving the products' k steps
// in one thread evicted the weight lines from L1 between steps (6.8x slower with distinct weights).
template <typename block_q_t, typename T, bool AOS> struct gate_up_esimd_kernel {
    using F = gg_esimd_a<block_q_t>;
    static constexpr int SLM_X  = (F::slm_bytes + 63) / 64 * 64; // the exchange, past the format's table
    static constexpr int X_SIZE = GG_MR * GGML_SYCL_GG_BN * sizeof(float);

    const char *              gate;
    const char *              up;
    size_t                    expert_stride;
    const ggml_sycl_gg_tile * tiles;
    const T *                 input;
    T *                       output;
    int                       FR; // rows of each product
    int                       K;
    int                       Npad;
    bool                      merged;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (fg_built<gg_xe2::NW>()) { // 2D block loads and a 16-wide dpas
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        constexpr int MR = GG_MR;
        constexpr int RC = GG_RC;
        constexpr int RG = MR / RC;
        constexpr int BN = GGML_SYCL_GG_BN;
        constexpr int NT = BN / 16;

        slm_init<SLM_X + X_SIZE>();
        if constexpr (F::slm_bytes > 0) {
            // both threads write the same table; the barrier below orders it before any read
            F::init_slm();
        }

        const int q       = it.get_local_id(0); // 0 gate, 1 up
        const int mblocks = FR / MR;
        const int w       = it.get_group(0);
        const int t       = w / mblocks;
        const int m0      = (w % mblocks) * MR;

        const ggml_sycl_gg_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return; // both threads: the tile is the work-group's
        }
        const int b0 = t * BN;
        barrier();

        const int             bpr  = K / F::qk;
        const int             rows = merged ? 2 * FR : FR; // rows of one reorder slice
        const char *          base = q == 0 ? gate : up;
        const gg_esimd::slice<GG_MR, typename gg_xe2::HW> sl = { (const uint8_t *) base + (size_t) tile.expert * expert_stride, rows, bpr, rows * bpr,
                                       m0 + (merged && q == 1 ? FR : 0), AOS, (int) sizeof(block_q_t) };
        const uint32_t *      bp    = (const uint32_t *) input;
        const unsigned        bw    = (unsigned) Npad * 4;
        const int             nstep = K / GG_QK;
        constexpr int         KPB   = F::qk / GG_QK;

        simd<float, RC * 16> acc[RG][NT];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[g][nt] = 0.0f;
            }
        }

        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            const int j = kb % KPB;
            if (j == 0) {
                F::load_sb(sb, sl, kb / KPB);
            }
            typename F::raw r;
            F::load(r, sb, sl, kb, j);
            simd<uint32_t, 16 * 16> b[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                b[nt] = load_2d<uint32_t, 16, 16>(bp, bw - 1, K / 2 - 1, bw - 1, b0 + nt * 16, kb * 16);
            }
            simd<T, MR * GG_QK> all;
            if constexpr (F::whole) {
                all = F::template decode_all<T>(r);
            }
            auto row_group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                constexpr int g = decltype(gc)::value;
                gg_esimd::a_vals<T> av;
                if constexpr (F::whole) {
                    auto am = all.template bit_cast_view<T, MR, GG_QK>();
                    av.template select<RC * 16, 1>(0)       = am.template select<RC, 1, 16, 1>(g * RC, 0);
                    av.template select<RC * 16, 1>(RC * 16) = am.template select<RC, 1, 16, 1>(g * RC, 16);
                } else {
                    av = F::template decode<g, T>(r);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    simd<T, RC * 16> ah = av.template select<RC * 16, 1>(h * RC * 16);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<uint32_t, 8 * 16> bh32 = b[nt].template select<8 * 16, 1>(h * 8 * 16);
                        simd<T, 16 * 16>       bh   = bh32.template bit_cast_view<T>();
                        acc[g][nt] = xmx::dpas<8, RC, float, float>(acc[g][nt], bh, ah);
                    }
                }
            };
            gg_esimd::static_for<0, RG>::run(row_group);
        }

        // up's accumulators to the gate thread
        if (q == 1) {
#pragma unroll
            for (int g = 0; g < RG; ++g) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    slm_block_store<float, RC * 16>(SLM_X + (g * NT + nt) * RC * 16 * 4, acc[g][nt]);
                }
            }
        }
        barrier();
        if (q == 1) {
            return;
        }

        // silu(g) * u, then one 128-byte store per output row pair: the 32 columns of rows 2p, 2p + 1
        const int     ncols = tile.n1 - tile.n0;
        simd_mask<BN> cm    = simd<int32_t, BN>(0, 1) < ncols;
        uint32_t *    out   = (uint32_t *) output;
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            simd<float, RC * BN> v; // [row][column] of this row group
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                simd<float, RC * 16> gt = acc[g][nt];
                simd<float, RC * 16> u  = slm_block_load<float, RC * 16>(SLM_X + (g * NT + nt) * RC * 16 * 4);
                simd<float, RC * 16> sv = gt / (1.0f + exp(-gt)) * u;
                auto vm = v.template bit_cast_view<float, RC, BN>();
                vm.template select<RC, 1, 16, 1>(0, nt * 16) = sv.template bit_cast_view<float, RC, 16>();
            }
#pragma unroll
            for (int pr = 0; pr < RC / 2; ++pr) {
                simd<float, BN> lo = v.template select<BN, 1>((2 * pr) * BN);
                simd<float, BN> hi = v.template select<BN, 1>((2 * pr + 1) * BN);
                lo.merge(simd<float, BN>(0.0f), !cm);
                hi.merge(simd<float, BN>(0.0f), !cm);
                simd<T, 2 * BN> hv;
                hv.template select<BN, 2>(0) = lo;
                hv.template select<BN, 2>(1) = hi;
                const int pair = (m0 + g * RC) / 2 + pr;
                block_store<uint32_t, BN>(out + (size_t) pair * Npad + b0, hv.template bit_cast_view<uint32_t>(), element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// the weights' surfaces: 2D block loads (SoA with L2D) want 64-byte aligned bases, the dword gathers 4
static bool gg_esimd_weights_ok(const char * w, const size_t expert_stride, const bool l2d) {
    const size_t a = l2d ? 64 : 4;
    return (uintptr_t) w % a == 0 && expert_stride % a == 0;
}

template <typename block_q_t>
bool ggml_sycl_gate_up_esimd_ok(const char * gate, const char * up, size_t expert_stride, const void * input,
                                const void * output, int F, int K, int Npad, bool reordered) {
    using FT = gg_esimd_a<block_q_t>;
    return (!reordered || fg_block_traits<block_q_t>::reorder) && F % GG_MR == 0 && FT::ok(K, !reordered) &&
           gg_esimd_weights_ok(gate, expert_stride, reordered) && gg_esimd_weights_ok(up, expert_stride, reordered) &&
           ((uintptr_t) input % 64) == 0 && ((uintptr_t) output % 64) == 0 && Npad % 16 == 0;
}

template <typename block_q_t, typename T>
bool ggml_sycl_gate_up_esimd(const char * gate, const char * up, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                             const T * input, T * output, int F, int K, int Npad, bool merged,
                             bool reordered, int64_t n_tiles, dpct::queue_ptr stream) {
    if (!ggml_sycl_gate_up_esimd_ok<block_q_t>(gate, up, expert_stride, input, output, F, K, Npad, reordered)) {
        return false;
    }
    const size_t groups = (size_t) n_tiles * (F / GG_MR);
    const sycl::nd_range<1> range(groups * 2, 2);
    return fg_visit_layout<block_q_t>(reordered, [&](auto tag) {
        constexpr bool aos = !decltype(tag)::reordered;
        stream->parallel_for(range, gate_up_esimd_kernel<block_q_t, T, aos>{ gate, up, expert_stride, tiles, input, output,
                                                                            F, K, Npad, merged });
    });
}

// 0 off, 1 on (default), 2 on with the joint_matrix kernel's K-split order reproduced (bit-identical output)
static int ggml_sycl_grouped_gemm_esimd_mode() {
    static const int mode = ggml_sycl_get_env("GGML_SYCL_MMID_ESIMD", 1);
    return mode;
}

bool ggml_sycl_grouped_gemm_esimd_enabled() {
    return ggml_sycl_grouped_gemm_esimd_mode() != 0;
}

template <typename block_q_t, typename T, bool AOS, typename A>
static void grouped_gemm_esimd_launch(const char * src0_dd, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                                      const T * packed, float * dst, int M, int Npad, int K, bool tight,
                                      const ggml_sycl_gg_rows & dst_rows, int64_t n_tiles, dpct::queue_ptr stream) {
    const sycl::nd_range<1> range((size_t) n_tiles * (M / A::MR), 1);
    if (ggml_sycl_grouped_gemm_esimd_mode() == 2) {
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, GGML_SYCL_GG_KSPLIT, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, tight, dst_rows });
    } else {
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, tight, dst_rows });
    }
}

template <int NW> using gg_arch_of = std::conditional_t<NW == 16, gg_xe2, gg_xehpg>;

// the shapes the kernel takes: whole row groups and stored blocks, every K-split range non-empty
// (also in mode 1, so both modes take the same shapes)
template <typename block_q_t, typename A> static bool grouped_gemm_esimd_shape_ok(int M, int K, bool reordered) {
    using F = gg_esimd_a<block_q_t, A::MR>;
    return M % A::MR == 0 && F::ok(K, !reordered) && K >= GG_QK * GGML_SYCL_GG_KSPLIT;
}

template <typename block_q_t, typename T, typename A>
static bool grouped_gemm_esimd_run(const char * src0_dd, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                                   const T * packed, float * dst, int M, int Npad, int K, bool tight,
                                   const ggml_sycl_gg_rows & dst_rows, bool reordered, int64_t n_tiles,
                                   dpct::queue_ptr stream) {
    // B is read with 2D block loads, which want 64-byte aligned surfaces and pitches, or with 16-byte
    // aligned block loads of whole tiles
    if (!grouped_gemm_esimd_shape_ok<block_q_t, A>(M, K, reordered) ||
        !gg_esimd_weights_ok(src0_dd, expert_stride, reordered && A::L2D) || ((uintptr_t) packed % 64) != 0 ||
        Npad % 16 != 0) {
        return false;
    }
    return fg_visit_layout<block_q_t>(reordered, [&](auto tag) {
        constexpr bool aos = !decltype(tag)::reordered;
        grouped_gemm_esimd_launch<block_q_t, T, aos, A>(src0_dd, expert_stride, tiles, packed, dst,
                                                         M, Npad, K, tight, dst_rows, n_tiles, stream);
    });
}

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char * src0_dd, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                                  const T * packed, float * dst, int M, int Npad, int K, bool tight,
                                  const ggml_sycl_gg_rows & dst_rows, bool reordered, int64_t n_tiles,
                                  dpct::queue_ptr stream) {
    static_assert(gg_esimd_a<block_q_t>::qk == fg_block_traits<block_q_t>::qk, "ESIMD block size must match the A stage");
    static_assert(NW == 8 || NW == 16, "the dpas widths of Xe-HPG and of Xe2 / Xe-HPC");
    return grouped_gemm_esimd_run<block_q_t, T, gg_arch_of<NW>>(src0_dd, expert_stride, tiles, packed, dst, M, Npad, K,
                                                                tight, dst_rows, reordered, n_tiles, stream);
}

#define GG_ESIMD_INSTANCE_T(block_q_t, T, NW)                                                                      \
    template bool ggml_sycl_grouped_gemm_esimd<block_q_t, T, NW>(const char *, size_t, const ggml_sycl_gg_tile *,   \
                                                                 const T *, float *, int, int, int, bool,           \
                                                                 const ggml_sycl_gg_rows &, bool, int64_t,          \
                                                                 dpct::queue_ptr);

#if GGML_SYCL_FG_BUILD_SG(8)
#    define GG_ESIMD_INSTANCE_8(name, block_q_t, ...) \
        GG_ESIMD_INSTANCE_T(block_q_t, sycl::half, 8) \
        GG_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16, 8)
GGML_SYCL_FG_ESIMD_TYPES(GG_ESIMD_INSTANCE_8)
#    undef GG_ESIMD_INSTANCE_8
#endif

#if GGML_SYCL_FG_BUILD_SG(16)
#    define GG_ESIMD_INSTANCE_16(name, block_q_t, ...) \
        GG_ESIMD_INSTANCE_T(block_q_t, sycl::half, 16) \
        GG_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16, 16)
GGML_SYCL_FG_ESIMD_TYPES(GG_ESIMD_INSTANCE_16)
#    undef GG_ESIMD_INSTANCE_16

#define GG_ESIMD_GATE_UP_INSTANCE_T(block_q_t, T)                                                                \
    template bool ggml_sycl_gate_up_esimd<block_q_t, T>(const char *, const char *, size_t, const ggml_sycl_gg_tile *, \
                                                        const T *, T *, int, int, int, bool, bool, int64_t,           \
                                                        dpct::queue_ptr);
#define GG_ESIMD_GATE_UP_INSTANCE(name, block_q_t, ...)                                                          \
    GG_ESIMD_GATE_UP_INSTANCE_T(block_q_t, sycl::half)                                                           \
    GG_ESIMD_GATE_UP_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16)                                          \
    template bool ggml_sycl_gate_up_esimd_ok<block_q_t>(const char *, const char *, size_t, const void *, const void *, \
                                                        int, int, int, bool);
GGML_SYCL_FG_GATE_UP_TYPES(GG_ESIMD_GATE_UP_INSTANCE)
#undef GG_ESIMD_GATE_UP_INSTANCE
#undef GG_ESIMD_GATE_UP_INSTANCE_T

template <typename block_q_t, typename T, bool AOS, int MR, int NT>
static void dense_gemm_esimd_launch(const char * weights, const T * packed, float * dst, int M, int N, int Npad, int K,
                                    int gm, int ks, dpct::queue_ptr stream) {
    using A                    = gg_arch<ggml_sycl_xmx::xe2, MR>;
    const int               nt = (N + NT * A::NW - 1) / (NT * A::NW);
    const sycl::nd_range<1> range((size_t) ks * nt * (M / MR), 1);
    if (ks > 1) {
        stream->memset(dst, 0, (size_t) M * N * sizeof(float));
    }
    stream->parallel_for(range, dense_gemm_esimd_kernel<block_q_t, T, AOS, A, NT>{ weights, packed, dst, M, N, Npad, K, gm, ks });
}

// 32 x 64 tiles (16 x 64 where M is not a multiple of 32). A 256-GRF thread takes 4 of the 8 slots of
// an XVE: 160 XVEs x 4 = 640 threads in flight on a B60; fewer tiles than that split K instead.
template <typename block_q_t, typename T>
bool ggml_sycl_dense_gemm_esimd(const char * weights, const T * packed, float * dst, int M, int N, int Npad, int K,
                                bool reordered, dpct::queue_ptr stream) {
    static const int gm_env = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_GM", 8);
    constexpr int    NT     = 4;
    const int        ntiles = (N + NT * 16 - 1) / (NT * 16);
    const int        mr     = M % 32 == 0 ? 32 : 16;
    const bool ok32 = gg_esimd_a<block_q_t, 32>::ok(K, !reordered), ok16 = gg_esimd_a<block_q_t, 16>::ok(K, !reordered);
    if (M <= 0 || N <= 0 || M % mr != 0 || !(mr == 32 ? ok32 : ok16) || K < GG_QK ||
        !gg_esimd_weights_ok(weights, 0, reordered) || ((uintptr_t) packed % 64) != 0 || Npad % 16 != 0 || N > Npad) {
        return false;
    }
    const int gm = std::max(1, gm_env);
    // fewer tiles than thread slots: split K (>= 8 stored blocks a range), summed with atomics
    static const int ks_env = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_KSPLIT", -1);
    const int64_t    tiles  = (int64_t) (M / mr) * ntiles;
    int              ks     = ks_env >= 1 ? ks_env : (int) std::min<int64_t>(4, std::max<int64_t>(1, 640 / tiles));
    ks                      = std::max(1, std::min(ks, (K / gg_esimd_a<block_q_t, 32>::qk) / 8));
    return fg_visit_layout<block_q_t>(reordered, [&](auto tag) {
        constexpr bool aos = !decltype(tag)::reordered;
        if (mr == 32) {
            dense_gemm_esimd_launch<block_q_t, T, aos, 32, NT>(weights, packed, dst, M, N, Npad, K, gm, ks, stream);
        } else {
            dense_gemm_esimd_launch<block_q_t, T, aos, 16, NT>(weights, packed, dst, M, N, Npad, K, gm, ks, stream);
        }
    });
}

#define GG_DENSE_INSTANCE(block_q_t, T) \
    template bool ggml_sycl_dense_gemm_esimd<block_q_t, T>(const char *, const T *, float *, int, int, int, int, bool, dpct::queue_ptr);
#define GG_DENSE_TYPES(name, block_q_t, ...) \
    GG_DENSE_INSTANCE(block_q_t, sycl::half) \
    GG_DENSE_INSTANCE(block_q_t, sycl::ext::oneapi::bfloat16)
GGML_SYCL_FG_ESIMD_TYPES(GG_DENSE_TYPES)
#undef GG_DENSE_TYPES
#undef GG_DENSE_INSTANCE
#endif // GGML_SYCL_FG_BUILD_SG(16)

#undef GG_ESIMD_INSTANCE_T
