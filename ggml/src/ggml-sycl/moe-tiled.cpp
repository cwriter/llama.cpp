#include "moe-tiled.hpp"

#include <atomic>

#define GGML_SYCL_GROUPED_GEMM_DECODERS_ONLY
#include "fused-gemm-esimd.cpp"

// The weight formats of the chain: those a MoE quantization uses for its experts
#define MOE_TILED_TYPES(X)     \
    X(IQ3_S,   block_iq3_s)    \
    X(IQ3_XXS, block_iq3_xxs)  \
    X(IQ2_S,   block_iq2_s)    \
    X(IQ4_NL,  block_iq4_nl)   \
    X(IQ4_XS,  block_iq4_xs)   \
    X(Q8_0,    block_q8_0)     \
    X(Q6_K,    block_q6_K)     \
    X(Q5_K,    block_q5_K)     \
    X(Q4_K,    block_q4_K)     \
    X(Q3_K,    block_q3_K)     \
    X(Q2_K,    block_q2_K)     \
    X(Q5_0,    block_q5_0)     \
    X(Q2_0,    block_q2_0)

template <typename T> struct moe_block {
    using type = T;
};

template <typename Fn> static bool moe_visit_type(ggml_type type, Fn && f) {
    switch (type) {
#define MOE_TILED_CASE(name, block) \
        case GGML_TYPE_##name: return f(moe_block<block>{});
        MOE_TILED_TYPES(MOE_TILED_CASE)
#undef MOE_TILED_CASE
        default: return false;
    }
}

using moe_arch = grouped_gemm_xe2;

// Gate and up GEMMs of one tile, silu(gate) * up stored as T straight into the down GEMM's packed B
// ([F/2][Npad][2], output rows paired), columns past the tile's routes as 0. Merged (one tensor of 2F rows, gate
// first) and separate weights take the same path: a slice per product.
//
// A work-group is two threads, one per product, each with the grouped kernel's register budget; the up thread hands
// its accumulators to the gate thread through SLM. One thread holding both products' accumulators kept too few
// registers for loads in flight and ran 1.5x slower than two separate launches, and interleaving the products'
// k steps in one thread evicted the weight lines from L1 between steps (6.8x slower).
template <typename block_q_t, typename T, bool AOS> struct moe_gate_up_kernel {
    using F = grouped_gemm_esimd_a<block_q_t, moe_arch::MR>;
    static constexpr int SLM_X  = (F::slm_bytes + 63) / 64 * 64; // the exchange, past the format's table
    static constexpr int X_SIZE = moe_arch::MR * GGML_SYCL_FG_BN * sizeof(float);

    const char *                        gate;
    const char *                        up;
    size_t                              expert_stride;
    const ggml_sycl_grouped_gemm_tile * tiles;
    const T *                           input;
    T *                                 output;
    int                                 n_ff;
    int                                 K;
    int                                 Npad;
    bool                                merged;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<moe_arch>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        constexpr int MR = moe_arch::MR;
        constexpr int NW = moe_arch::NW;
        constexpr int RC = GROUPED_GEMM_RC;
        constexpr int RG = MR / RC;
        constexpr int BN = GGML_SYCL_FG_BN;
        constexpr int NT = BN / NW;

        slm_init<SLM_X + X_SIZE>();
        if constexpr (F::slm_bytes > 0) {
            // both threads write the same table; the barrier below orders it before any read
            F::init_slm();
        }

        const int q       = it.get_local_id(0); // 0 gate, 1 up
        const int mblocks = n_ff / MR;
        const int w       = it.get_group(0);
        const int t       = w / mblocks;
        const int m0      = (w % mblocks) * MR;

        const ggml_sycl_grouped_gemm_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return; // both threads: the tile is the work-group's
        }
        const int b0 = t * BN;
        barrier();

        const int    bpr  = K / F::qk;
        const int    rows = merged ? 2 * n_ff : n_ff; // rows of one expert slice
        const char * base = q == 0 ? gate : up;
        const grouped_gemm_esimd::slice<MR, typename moe_arch::HW> sl = {
            (const uint8_t *) base + (size_t) tile.expert * expert_stride, rows, bpr, rows * bpr,
            m0 + (merged && q == 1 ? n_ff : 0), AOS, F::bytes
        };
        const int nstep = K / GROUPED_GEMM_QK;

        grouped_gemm_core<F, T, moe_arch, NT, 1, false> core;
        core.init(nstep);
        for (int kb = 0; kb < nstep; ++kb) {
            core.step(sl, (const uint32_t *) input, Npad, K, b0, kb);
        }

        if (q == 1) {
#pragma unroll
            for (int g = 0; g < RG; ++g) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    slm_block_store<float, RC * NW>(SLM_X + (g * NT + nt) * RC * NW * 4, core.acc[g][nt]);
                }
            }
        }
        barrier();
        if (q == 1) {
            return;
        }

        // one 128-byte store per output row pair: the 32 columns of rows 2p, 2p + 1
        simd_mask<BN> cm  = simd<int32_t, BN>(0, 1) < tile.n1 - tile.n0;
        uint32_t *    out = (uint32_t *) output;
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            simd<float, RC * BN> v; // [row][column] of this row group
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                simd<float, RC * NW> gt = core.acc[g][nt];
                simd<float, RC * NW> u  = slm_block_load<float, RC * NW>(SLM_X + (g * NT + nt) * RC * NW * 4);
                simd<float, RC * NW> sv = gt / (1.0f + exp(-gt)) * u;
                auto vm = v.template bit_cast_view<float, RC, BN>();
                vm.template select<RC, 1, NW, 1>(0, nt * NW) = sv.template bit_cast_view<float, RC, NW>();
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
                block_store<uint32_t, BN>(out + (size_t) pair * Npad + b0, hv.template bit_cast_view<uint32_t>(),
                                          element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// the activations of the routes of each tile -> packed [K/2][Npad][2]. A work-item moves one 64-byte line of one
// row, so the tile and route lookups run once per line. Columns of an empty tile are not written.
template <typename T>
static void moe_pack_routes(const ggml_tensor * x, const mmid_row_mapping * map, const ggml_sycl_grouped_gemm_tile * tiles,
                            T * packed, int Npad, int K, dpct::queue_ptr stream) {
    constexpr int LINE = 16;
    using vec8         = sycl::vec<float, 8>;
    const char * base  = (const char *) x->data;
    const size_t nb2   = x->nb[2];
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(K / LINE, Npad), sycl::range<2>(K / LINE % 4 == 0 ? 4 : 1, GGML_SYCL_FG_BN)),
        [=](sycl::nd_item<2> it) {
            const int                         kg   = it.get_global_id(0);
            const int                         n    = it.get_global_id(1);
            const ggml_sycl_grouped_gemm_tile tile = tiles[n / GGML_SYCL_FG_BN];
            if (tile.n1 <= tile.n0) {
                return;
            }
            const int row = tile.n0 + n % GGML_SYCL_FG_BN;
            vec8      v[2] = { vec8(0.0f), vec8(0.0f) };
            if (row < tile.n1) {
                const vec8 * src = (const vec8 *) (base + map[row].i2 * nb2) + 2 * kg;
                v[0] = src[0];
                v[1] = src[1];
            }
            T * out = packed + ((size_t) kg * (LINE / 2) * Npad + n) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float f = v[h][j];
                    out[(size_t) (h * 4 + j / 2) * Npad * 2 + j % 2] = xmx_elem<T>::cvt(f);
                }
            }
        });
}

// the operand type of the 8x16x16 dpas the ESIMD kernels use for this weight, GGML_TYPE_COUNT if there is none
static ggml_type moe_operand(const ggml_tensor * op, dpct::queue_ptr stream) {
    const int combo = xmx_pick_combo(stream, op->src[0]->type, GGML_TYPE_F32, ggml_sycl_src1_prec(op),
                                     g_ggml_sycl_xmx_gather_shapes);
    ggml_type type = GGML_TYPE_COUNT;
    if (combo < 0) {
        return type;
    }
    int mode = -1;
    xmx_visit_combo(combo, [&](auto s) { mode = decltype(s)::EB::mode; });
    for (int idx = 0; idx < XMX_N_COMBOS; ++idx) {
        xmx_visit_combo(idx, [&](auto s) {
            using S = decltype(s);
            if (S::SG == 16 && S::TM == 8 && S::TN == 16 && S::TK == 16 && S::EB::mode == mode &&
                (xmx_device_combos(stream->get_device()) & (1 << idx))) {
                type = S::EB::src;
            }
        });
    }
    return type;
}

static bool moe_weight_reordered(const ggml_tensor * w) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    return extra && extra->optimized_feature.is_reordered();
}

// the shapes the kernels take, for an expert tensor whose product has M rows
static bool moe_weight_ok(const ggml_tensor * w, int64_t M) {
    const bool   reordered = moe_weight_reordered(w);
    const size_t align     = reordered ? 64 : 4; // 2D block loads, or dword gathers
    return moe_visit_type(w->type, [&](auto tag) {
        using F = grouped_gemm_esimd_a<typename decltype(tag)::type, moe_arch::MR>;
        return ggml_is_contiguous(w) && w->ne[3] == 1 && M % moe_arch::MR == 0 && F::ok((int) w->ne[0], !reordered) &&
               w->ne[0] >= GROUPED_GEMM_QK * GGML_SYCL_GROUPED_GEMM_KSPLIT && (uintptr_t) w->data % align == 0 &&
               w->nb[2] % align == 0;
    });
}

template <typename T>
static void moe_tiled_run(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          ggml_tensor * down, int tile_batch, ggml_tensor * red_dst, const ggml_tensor * red_w) {
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * wg  = gate ? gate->src[0] : wu;
    const ggml_tensor * wd  = down->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];

    const int     K       = wu->ne[0];
    const int     n_ff    = wd->ne[0];
    const int     M       = wd->ne[1];
    const int64_t n_as    = wu->ne[2];
    const int64_t routes  = ids->ne[0] * ids->ne[1];
    // the worst case of the routing: one row for each expert, whole tiles with the rest
    const int64_t n_tiles = routes <= n_as ? routes : n_as + (routes - n_as) / GGML_SYCL_FG_BN;
    const int     batch   = std::min<int64_t>(tile_batch, n_tiles);
    const int     Npad    = batch * GGML_SYCL_FG_BN;

    const queue_ptr  stream = ctx.stream();
    ggml_sycl_pool & pool   = ctx.pool();

    ggml_sycl_pool_alloc<mmid_row_mapping>            route_map(pool, routes);
    ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> schedule(pool, n_tiles);
    ggml_sycl_pool_alloc<uint32_t>                    offsets(pool, n_as + 1);
    ggml_sycl_pool_alloc<T>                           x_packed(pool, (size_t) Npad * K);
    ggml_sycl_pool_alloc<T>                           act_packed(pool, (size_t) Npad * n_ff);
    GGML_ASSERT(ggml_sycl_build_mmid_schedule((const int32_t *) ids->data, ids->nb[1], n_as, ids->ne[0], ids->ne[1],
                                              n_tiles, route_map.get(), schedule.get(), offsets.get(), stream));

    ggml_sycl_grouped_gemm_rows out = { (char *) down->data, route_map.get(), down->ne[1], down->nb[1], down->nb[2] };
    if (red_dst) {
        out = { (char *) red_dst->data, route_map.get(), 1, 0, red_dst->nb[1], (const char *) red_w->data, red_w->nb[1],
                red_w->nb[2] };
        // after the schedule kernel: it is the last reader of anything this may alias
        stream->memset(red_dst->data, 0, ggml_nbytes(red_dst));
    }

    for (int64_t first = 0; first < n_tiles; first += batch) {
        const int                           count = std::min<int64_t>(batch, n_tiles - first);
        const ggml_sycl_grouped_gemm_tile * tiles = schedule.get() + first;
        const T *                           xp    = x_packed.get();
        T *                                 ap    = act_packed.get();
        const int                           npad  = count * GGML_SYCL_FG_BN;

        moe_pack_routes<T>(x, route_map.get(), tiles, x_packed.get(), npad, K, stream);

        moe_visit_type(wu->type, [&](auto tag) {
            using block_q_t = typename decltype(tag)::type;
            const sycl::nd_range<1> range((size_t) count * (n_ff / moe_arch::MR) * 2, 2);
            const auto launch = [&](auto aos) {
                stream->parallel_for(range, moe_gate_up_kernel<block_q_t, T, decltype(aos)::value>{
                                                (const char *) wg->data, (const char *) wu->data, wu->nb[2], tiles, xp, ap,
                                                n_ff, K, npad, gate == nullptr });
            };
            if (moe_weight_reordered(wu)) {
                launch(std::false_type{});
            } else {
                launch(std::true_type{});
            }
            return true;
        });

        const bool launched = moe_visit_type(wd->type, [&](auto tag) {
            return ggml_sycl_grouped_gemm_esimd<typename decltype(tag)::type, T, moe_arch::NW>(
                (const char *) wd->data, wd->nb[2], tiles, ap, nullptr, M, npad, n_ff, out, moe_weight_reordered(wd), count,
                stream);
        });
        GGML_ASSERT(launched && "the down GEMM declined after its gate passed");
    }
}

bool ggml_sycl_moe_tiled(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                         const ggml_tensor * glu, ggml_tensor * down, int tile_batch, ggml_tensor * red_dst,
                         const ggml_tensor * red_w) {
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16 && !defined(GGML_SYCL_XMX_EMULATION)
    return false; // the build has no kernels for Xe2
#endif
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * wd  = down->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    if (!ggml_sycl_grouped_gemm_esimd_enabled() || tile_batch <= 0 || tile_batch > 4096 || x->type != GGML_TYPE_F32 ||
        up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
        ids->nb[0] != sizeof(int32_t) || x->ne[1] != 1 || x->ne[2] < 32 || x->ne[3] != 1 || !ggml_is_contiguous(x) ||
        (uintptr_t) x->data % 32 != 0 || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) || !ggml_is_contiguous(down) ||
        wu->ne[1] != (gate ? 1 : 2) * wd->ne[0] || wu->ne[2] != wd->ne[2] || ids != down->src[2] || down->src[1] != glu ||
        wu->ne[0] != x->ne[0] || up->ne[1] != ids->ne[0] || up->ne[2] != ids->ne[1] || down->ne[0] != wd->ne[1] ||
        down->ne[1] != ids->ne[0] || down->ne[2] != ids->ne[1]) {
        return false;
    }
    if (gate && (gate->src[1] != x || gate->src[2] != ids || !ggml_are_same_shape(gate, up) ||
                 !ggml_are_same_shape(gate->src[0], wu) || gate->src[0]->type != wu->type ||
                 moe_weight_reordered(gate->src[0]) != moe_weight_reordered(wu) || !moe_weight_ok(gate->src[0], wd->ne[0]))) {
        return false;
    }
    if (!moe_weight_ok(wu, wd->ne[0]) || !moe_weight_ok(wd, wd->ne[1])) {
        return false;
    }
    const ggml_type operand = moe_operand(up, ctx.stream());
    for (const ggml_tensor * op : { up, gate, (const ggml_tensor *) down }) {
        if (op && (moe_operand(op, ctx.stream()) != operand ||
                   !ggml_sycl_grouped_dequant_gemm_device_supported(
                       op->src[0]->type, moe_weight_reordered(op->src[0]), ggml_sycl_src1_prec(op), wu->ne[2], ids->ne[0],
                       ids->ne[1], op->src[0]->ne[1], op->src[0]->ne[0], ctx.stream()))) {
            return false;
        }
    }
    if (operand != GGML_TYPE_F16 && operand != GGML_TYPE_BF16) {
        return false;
    }
    static std::atomic<int> trace_left{ getenv("GGML_SYCL_MMID_MOE_TRACE") ? 6 : 0 };
    if (trace_left.fetch_sub(1) > 0) {
        fprintf(stderr, "[MMID-MOE] fired gate/up=%s down=%s operand=%s tokens=%ld tiles_per_batch=%d\n",
                ggml_type_name(wu->type), ggml_type_name(wd->type), ggml_type_name(operand), (long) x->ne[2], tile_batch);
    }
    if (operand == GGML_TYPE_F16) {
        moe_tiled_run<sycl::half>(ctx, up, gate, down, tile_batch, red_dst, red_w);
    } else {
        moe_tiled_run<xmx_bf16>(ctx, up, gate, down, tile_batch, red_dst, red_w);
    }
    return true;
}
