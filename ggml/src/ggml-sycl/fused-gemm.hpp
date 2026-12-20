#ifndef GGML_SYCL_FUSED_GEMM_HPP
#define GGML_SYCL_FUSED_GEMM_HPP

#include "common.hpp"

// A grouped GEMM operand addressed in place: routed row n is at
// base + (map[n].i1 % ne1)*nb1 + map[n].i2*nb2, so no expert-major copy of it is staged
struct ggml_sycl_gg_rows {
    char *                   base;
    const mmid_row_mapping * map;
    int64_t                  ne1;
    size_t                   nb1;
    size_t                   nb2;
    // with w, a mapped row (slot i1, token i2) is not stored but scaled by w[i1*w_nb1 + i2*w_nb2] and
    // added atomically to base + i2*nb2: the MoE weighted sum, without the per-slot expert output
    const char *             w    = nullptr;
    size_t                   w_nb1 = 0;
    size_t                   w_nb2 = 0;
};

// Keep the host dispatch and explicit kernel instantiations in sync for spir64_gen.
#if defined(GGML_SYCL_XMX_AOT_SG) && !defined(GGML_SYCL_XMX_EMULATION)
#    define GGML_SYCL_FG_BUILD_SG(sg) ((sg) == GGML_SYCL_XMX_AOT_SG)
#else
#    define GGML_SYCL_FG_BUILD_SG(sg) 1
#endif

// With -fsycl-targets=intel_gpu_* only the device pass knows the target of each kernel body.
#if defined(__SYCL_DEVICE_ONLY__)
#    if __SYCL_TARGET_INTEL_GPU_ACM_G10__ || __SYCL_TARGET_INTEL_GPU_ACM_G11__ || __SYCL_TARGET_INTEL_GPU_ACM_G12__ || \
        __SYCL_TARGET_INTEL_GPU_ARL_H__
#        define FG_AOT_SG 8
#    elif __SYCL_TARGET_INTEL_GPU_PVC__ || __SYCL_TARGET_INTEL_GPU_PVC_VG__ || __SYCL_TARGET_INTEL_GPU_BMG_G21__ || \
        __SYCL_TARGET_INTEL_GPU_BMG_G31__ || __SYCL_TARGET_INTEL_GPU_LNL_M__ || __SYCL_TARGET_INTEL_GPU_PTL_H__ ||   \
        __SYCL_TARGET_INTEL_GPU_PTL_U__ || __SYCL_TARGET_INTEL_GPU_WCL__ || __SYCL_TARGET_INTEL_GPU_NVL_S__ ||       \
        __SYCL_TARGET_INTEL_GPU_NVL_U__ || __SYCL_TARGET_INTEL_GPU_NVL_P__
#        define FG_AOT_SG 16
#    elif __SYCL_TARGET_INTEL_GPU_TGLLP__ || __SYCL_TARGET_INTEL_GPU_RKL__ || __SYCL_TARGET_INTEL_GPU_ADL_S__ || \
        __SYCL_TARGET_INTEL_GPU_ADL_P__ || __SYCL_TARGET_INTEL_GPU_ADL_N__ || __SYCL_TARGET_INTEL_GPU_DG1__ ||   \
        __SYCL_TARGET_INTEL_GPU_MTL_U__ || __SYCL_TARGET_INTEL_GPU_MTL_H__
#        define FG_AOT_SG 0 // no XMX
#    endif
#endif

// an XMX-emulation build (xmx-compat.hpp) launches every combination on hardware sub-groups of 16
template <int SG> static constexpr bool fg_built() {
#if defined(FG_AOT_SG) && !defined(GGML_SYCL_XMX_EMULATION)
    return SG == FG_AOT_SG;
#else
    return true;
#endif
}

// Shape and type gates, shared by the kernels below and by the graph compatibility check, so
// the two cannot drift. Device capability is separate: it needs a queue to ask.
// GGML_SYCL_FG_BN is the tile width of the device-built MUL_MAT_ID schedule; only XMX combinations
// whose tile is that wide take the device-scheduled path.
static constexpr int      GGML_SYCL_FG_BN      = 32;              // B columns of one output tile
static constexpr int      GGML_SYCL_FG_MAX_N   = 64;              // widest N taken; each shape covers it in BN-wide tiles
static constexpr int64_t  GGML_SYCL_SK_MAX_MNK = 256 * 256 * 256;

using fg_bf16 = sycl::ext::oneapi::bfloat16;

// Each list includes the formats above it. All formats support grouped GEMM.
// The last column enables the plain dense joint_matrix kernel.
// Every format with an ESIMD A decoder (gg_esimd_a) also has the paired gate/up GEMM of the MoE chain.
#define GGML_SYCL_FG_GATE_UP_TYPES(X)            \
    X(IQ3_S,   block_iq3_s,    QK_K,     true)   \
    X(Q8_0,    block_q8_0,     QK8_0,    true)   \
    X(Q4_K,    block_q4_K,     QK_K,     true)   \
    X(IQ2_S,   block_iq2_s,    QK_K,     true)   \
    X(IQ4_NL,  block_iq4_nl,   QK4_NL,   true)   \
    X(IQ4_XS,  block_iq4_xs,   QK_K,     true)   \
    X(IQ3_XXS, block_iq3_xxs,  QK_K,     true)   \
    X(Q6_K,    block_q6_K,     QK_K,     true)   \
    X(Q5_K,    block_q5_K,     QK_K,     true)   \
    X(Q5_0,    block_q5_0,     QK5_0,    true)   \
    X(Q3_K,    block_q3_K,     QK_K,     false)  \
    X(Q2_K,    block_q2_K,     QK_K,     false)  \
    X(Q2_0,    block_q2_0,     QK2_0,    true)

#define GGML_SYCL_FG_ESIMD_TYPES(X)              \
    GGML_SYCL_FG_GATE_UP_TYPES(X)

#define GGML_SYCL_FG_TYPES(X)                    \
    GGML_SYCL_FG_ESIMD_TYPES(X)                  \
    X(IQ2_XXS, block_iq2_xxs,  QK_K,     true)   \
    X(IQ2_XS,  block_iq2_xs,   QK_K,     true)   \
    X(IQ1_S,   block_iq1_s,    QK_K,     true)   \
    X(IQ1_M,   block_iq1_m,    QK_K,     true)   \
    X(Q4_0,    block_q4_0,     QK4_0,    false)  \
    X(Q4_1,    block_q4_1,     QK4_1,    false)  \
    X(Q5_1,    block_q5_1,     QK5_1,    false)  \
    X(Q1_0,    block_q1_0,     QK1_0,    false)  \
    X(MXFP4,   block_mxfp4,    QK_MXFP4, false)  \
    X(NVFP4,   block_nvfp4,    QK_NVFP4, false)  \
    X(F16,     sycl::half,     1,        false)  \
    X(BF16,    fg_bf16,        1,        false)

// Each plane holds one field per block, or two consecutive fields in the IQ3_S metadata plane.
struct ggml_sycl_moe_plane {
    int    n_seg;
    size_t aos[2];
    size_t size[2];
};

template <size_t Offset, size_t Bytes, size_t Offset2 = 0, size_t Bytes2 = 0> struct fg_field {
    static constexpr int bytes = Bytes + Bytes2;
    static constexpr ggml_sycl_moe_plane plane = { Bytes2 ? 2 : 1, { Offset, Offset2 }, { Bytes, Bytes2 } };
};

// Expert layouts may also support cache copies, or both cache and host transfers.
enum class fg_soa_use { dense_only, expert, cache, host };

template <fg_soa_use Use, typename... Fields> struct fg_streams {
    static constexpr fg_soa_use use = Use;
    static constexpr int nstreams = sizeof...(Fields);
    static constexpr int stream[] = { Fields::bytes... };
    static constexpr int total    = (Fields::bytes + ...);
    static constexpr ggml_sycl_moe_plane planes[] = { Fields::plane... };
    static_assert(nstreams <= 4);
};

template <typename T> struct fg_soa_layout : fg_streams<fg_soa_use::dense_only, fg_field<0, sizeof(T)>> {};

#define FG_FIELD(T, member) offsetof(T, member), sizeof(T::member)
#define FG_PLANE(T, member) fg_field<FG_FIELD(T, member)>
template <> struct fg_soa_layout<block_iq4_nl> : fg_streams<fg_soa_use::cache,
    FG_PLANE(block_iq4_nl, qs), FG_PLANE(block_iq4_nl, d)> {};
template <> struct fg_soa_layout<block_iq3_s> : fg_streams<fg_soa_use::cache,
    FG_PLANE(block_iq3_s, qs), FG_PLANE(block_iq3_s, qh), FG_PLANE(block_iq3_s, signs), fg_field<FG_FIELD(block_iq3_s, d), FG_FIELD(block_iq3_s, scales)>> {};
template <> struct fg_soa_layout<block_iq3_xxs> : fg_streams<fg_soa_use::host,
    FG_PLANE(block_iq3_xxs, qs), FG_PLANE(block_iq3_xxs, d)> {};
template <> struct fg_soa_layout<block_iq4_xs> : fg_streams<fg_soa_use::host,
    FG_PLANE(block_iq4_xs, qs), FG_PLANE(block_iq4_xs, d), FG_PLANE(block_iq4_xs, scales_h), FG_PLANE(block_iq4_xs, scales_l)> {};
template <> struct fg_soa_layout<block_q8_0> : fg_streams<fg_soa_use::cache,
    FG_PLANE(block_q8_0, qs), FG_PLANE(block_q8_0, d)> {};
template <> struct fg_soa_layout<block_q5_0> : fg_streams<fg_soa_use::host,
    FG_PLANE(block_q5_0, qs), FG_PLANE(block_q5_0, qh), FG_PLANE(block_q5_0, d)> {};
template <> struct fg_soa_layout<block_mxfp4> : fg_streams<fg_soa_use::expert,
    FG_PLANE(block_mxfp4, qs), FG_PLANE(block_mxfp4, e)> {};
template <> struct fg_soa_layout<block_iq2_s> : fg_streams<fg_soa_use::host,
    FG_PLANE(block_iq2_s, qs), FG_PLANE(block_iq2_s, qh), FG_PLANE(block_iq2_s, scales), FG_PLANE(block_iq2_s, d)> {};
template <> struct fg_soa_layout<block_q2_K> : fg_streams<fg_soa_use::dense_only,
    FG_PLANE(block_q2_K, qs), FG_PLANE(block_q2_K, scales), FG_PLANE(block_q2_K, dm)> {};
template <> struct fg_soa_layout<block_q3_K> : fg_streams<fg_soa_use::host,
    FG_PLANE(block_q3_K, qs), FG_PLANE(block_q3_K, hmask), FG_PLANE(block_q3_K, scales), FG_PLANE(block_q3_K, d)> {};
template <> struct fg_soa_layout<block_q4_K> : fg_streams<fg_soa_use::expert,
    FG_PLANE(block_q4_K, qs), FG_PLANE(block_q4_K, scales), FG_PLANE(block_q4_K, dm)> {};
template <> struct fg_soa_layout<block_q5_K> : fg_streams<fg_soa_use::expert,
    FG_PLANE(block_q5_K, qs), FG_PLANE(block_q5_K, qh), FG_PLANE(block_q5_K, scales), FG_PLANE(block_q5_K, dm)> {};
template <> struct fg_soa_layout<block_q6_K> : fg_streams<fg_soa_use::expert,
    FG_PLANE(block_q6_K, ql), FG_PLANE(block_q6_K, qh), FG_PLANE(block_q6_K, scales), FG_PLANE(block_q6_K, d)> {};
#undef FG_PLANE
#undef FG_FIELD

template <typename T, ggml_type Src, int QK, bool Plain> struct fg_traits {
    static constexpr ggml_type src     = Src;
    static constexpr int       qk      = QK;
    static constexpr bool      plain   = Plain;
    static constexpr bool      reorder = fg_soa_layout<T>::nstreams > 1;
    static_assert(fg_soa_layout<T>::total == sizeof(T), "SoA streams must cover the block");
};

template <typename T> struct fg_block_traits;
#define FG_TRAITS(name, block, size, dense) \
    template <> struct fg_block_traits<block> : fg_traits<block, GGML_TYPE_##name, size, dense> {};
GGML_SYCL_FG_TYPES(FG_TRAITS)
#undef FG_TRAITS

template <typename T, bool R> struct fg_tag : fg_block_traits<T> {
    using type                      = T;
    static constexpr bool reordered = R;
};

template <typename T, typename F> static bool fg_visit_layout(bool reordered, F && f) {
    if (!reordered) {
        f(fg_tag<T, false>{});
        return true;
    }
    if constexpr (fg_block_traits<T>::reorder) {
        f(fg_tag<T, true>{});
        return true;
    }
    return false;
}

#define FG_VISIT(name, block, ...) case GGML_TYPE_##name: return fg_visit_layout<block>(reordered, f);

template <typename F> static bool fg_visit_type(ggml_type type, bool reordered, F && f) {
    switch (type) {
        GGML_SYCL_FG_TYPES(FG_VISIT)
        default: return false;
    }
}

template <typename F> static bool fg_visit_gate_up_type(ggml_type type, bool reordered, F && f) {
    switch (type) {
        GGML_SYCL_FG_GATE_UP_TYPES(FG_VISIT)
        default: return false;
    }
}

#undef FG_VISIT

struct fg_format {
    int  qk;
    int  gather;
    bool plain;
    bool reorder;
};

constexpr fg_format fg_get_format(ggml_type type) {
    switch (type) {
#define FG_FORMAT(name, block, size, dense) \
        case GGML_TYPE_##name: return { size, GGML_SYCL_XMX_GATHER_##name, dense, fg_block_traits<block>::reorder };
        GGML_SYCL_FG_TYPES(FG_FORMAT)
#undef FG_FORMAT
        default: return {};
    }
}

constexpr int ggml_sycl_fused_dequant_gemm_qk(ggml_type src0_type) {
    const int qk = fg_get_format(src0_type).qk;
    return qk == QK_K && QK_K != 256 ? 0 : qk; // The K-quant stages walk 8 blocks of 32.
}

// weight formats the fused A stage decodes; K must cover whole stored blocks and whole 32-value k steps
constexpr bool ggml_sycl_fused_dequant_gemm_type_ok(ggml_type src0_type, int64_t K) {
    const int qk = ggml_sycl_fused_dequant_gemm_qk(src0_type);
    return qk > 0 && K % (qk > 32 ? qk : 32) == 0;
}

// Runtime type gate, kept out of the constexpr predicate above so it stays pure.
inline bool ggml_sycl_xmx_gather_type_enabled(ggml_type src0_type) {
    return (g_ggml_sycl_xmx_gather_types & fg_get_format(src0_type).gather) != 0;
}

constexpr bool ggml_sycl_fused_dequant_gemm_reorder_ok(ggml_type src0_type) {
    return fg_get_format(src0_type).reorder;
}

constexpr bool ggml_sycl_fused_dequant_gemm_shape_ok(ggml_type src0_type, int64_t M, int64_t N, int64_t K,
                                                     int64_t ldd) {
    return ggml_sycl_fused_dequant_gemm_type_ok(src0_type, K) && M > 0 && N > 0 && K > 0 &&
           N <= GGML_SYCL_FG_MAX_N &&
           M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX && ldd <= INT32_MAX;
}

constexpr bool ggml_sycl_small_gemm_f32_shape_ok(int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldd) {
    return M > 0 && N > 0 && K > 0 && M * N * K <= GGML_SYCL_SK_MAX_MNK &&
           M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX && lda <= INT32_MAX && ldd <= INT32_MAX;
}

// grouped variant, routing-independent half: type, weight geometry and row count
constexpr bool ggml_sycl_grouped_dequant_gemm_shape_ok(ggml_type src0_type, int64_t M, int64_t K,
                                                       int64_t total_rows) {
    return ggml_sycl_fused_dequant_gemm_shape_ok(src0_type, M, 1, K, M) && total_rows > 0 &&
           total_rows <= INT32_MAX;
}

// The per-expert fused kernel is only worth it while each expert slice is narrow, so wider
// average slices are left to the per-expert library GEMM loop. This is the one clause that reads
// the routing, so it is a pure performance heuristic: a caller that cannot count the active
// experts (the schedule lives on the device) passes the bound min(n_as, total_rows) instead.
constexpr bool ggml_sycl_grouped_dequant_gemm_width_ok(int64_t total_rows, int64_t n_active) {
    return total_rows <= n_active * GGML_SYCL_FG_MAX_N;
}

// Upper bound on the schedule size, for a caller that must size the tile table before the
// device has built it. An expert slice of r rows costs ceil(r / FG_BN) tiles, and
// sum ceil(r_e / FG_BN) <= total_rows / FG_BN + n_active; every tile holds at least one row,
// so total_rows caps it as well.
// Packed-B column stride when the tile table is decoupled from the packed-B layout: tiles cover
// disjoint row ranges, so a tile can read its FG_BN columns starting at its own first row instead
// of at t * FG_BN. The buffer then holds one column per routed row rather than one per tile slot,
// plus FG_BN of slack so the last tile's read stays in bounds.
constexpr int64_t ggml_sycl_grouped_gemm_tight_npad(int64_t total_rows) {
    return ((total_rows + GGML_SYCL_FG_BN - 1) / GGML_SYCL_FG_BN + 1) * GGML_SYCL_FG_BN;
}

constexpr int64_t ggml_sycl_grouped_gemm_max_tiles(int64_t total_rows, int64_t n_as) {
    const int64_t n_active_max = n_as < total_rows ? n_as : total_rows;
    const int64_t bound        = total_rows / GGML_SYCL_FG_BN + n_active_max;
    return bound < total_rows ? bound : total_rows;
}

bool ggml_sycl_small_gemm_f32_device_ok(dpct::queue_ptr stream);

// dst[n*ldd + m] = sum_k dequant(src0)[m*K + k] * src1[n*K + k], src1 is F32, F16 or BF16.
// The XMX combination is picked per call from the src1 type and its precision request src1_prec
// (op_params[3], [TAG_GGML_PREC]); the accumulator is f32, which meets any request.
// `reordered` says src0 is in the reorder (SoA) layout; src0 must then be the base of the whole
// reordered region, because the SoA offsets are relative to it.
// Returns false when the case is not handled (type, layout, device, precision, or shape).
bool ggml_sycl_fused_dequant_gemm(ggml_type src0_type, const void * src0, const void * src1, ggml_type src1_type,
                                  int32_t src1_prec, float * dst, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                  bool reordered, ggml_sycl_pool & pool, dpct::queue_ptr stream);

// Dense product on the ESIMD dequant GEMM (ggml_sycl_dense_gemm_esimd); false when not covered.
bool ggml_sycl_dense_dequant_gemm_esimd(ggml_type src0_type, const void * src0, const float * src1,
                                       int32_t src1_prec, float * dst, int64_t M, int64_t N, int64_t K,
                                       bool reordered, ggml_sycl_pool & pool, dpct::queue_ptr stream);

// One launch for every expert of a MUL_MAT_ID: rows of src1/dst are grouped by expert, expert e
// owns rows [expert_row_offsets[e], expert_row_offsets[e+1]) and reads its weights at
// src0_base + e*expert_stride. tiles is host scratch that must stay alive until the queue drains.
// dst[n*M + m] = sum_k dequant(src0_e)[m*K + k] * src1[n*K + k]
// `reordered` says every expert slice is in the reorder (SoA) layout, reordered per slice.
// Returns false when the case is not handled (type, layout, device, precision, or shape).
bool ggml_sycl_grouped_dequant_gemm(ggml_type src0_type, const void * src0_base, size_t expert_stride,
                                    const float * src1, int32_t src1_prec, float * dst,
                                    const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                    int64_t total_rows, bool reordered, std::vector<ggml_sycl_gg_tile> & tiles,
                                    ggml_sycl_pool & pool, dpct::queue_ptr stream);

// Largest expert count the device schedule kernel can hold in shared local memory.
static constexpr int64_t GGML_SYCL_MMID_SCHED_MAX_EXPERTS = 4096;

// Build the grouped-GEMM schedule on the device, in one dispatch, so the host never reads the
// routing back: a counting sort of the routed rows by expert id, the row mapping the gather and
// scatter kernels read, and the tile table. `tiles` must hold
// ggml_sycl_grouped_gemm_max_tiles(total_rows, n_as) entries; the tail past the tiles actually
// used is filled with empty tiles that the GEMM skips.
// `row_mapping` is zeroed first: a route whose expert id is out of range is dropped, and a zero
// entry names row (0, 0), which is a wrong value but never an out-of-range write.
// Returns false when the shape is out of range for the kernel.
bool ggml_sycl_build_mmid_schedule(const int32_t * ids_dev, size_t ids_token_stride, int64_t n_as, int64_t n_ids,
                                   int64_t n_tokens, int64_t n_tiles_max, mmid_row_mapping * row_mapping,
                                   ggml_sycl_gg_tile * tiles, uint32_t * expert_offsets, dpct::queue_ptr stream);

// Host-side half of the gate for the device-scheduled arm: everything the caller can decide
// without reading the routing. n_active is not knowable here, so the width heuristic is asked
// with its host bound min(n_as, total_rows).
bool ggml_sycl_grouped_dequant_gemm_dev_ok(ggml_type src0_type, int64_t M, int64_t K, int64_t total_rows,
                                           int64_t n_as, bool reordered, int32_t src1_prec, dpct::queue_ptr stream);

// Grouped GEMM fed by a device-built tile table. The schedule is not on the host, so the launch is
// bounded by n_tiles_max and the empty tiles exit early.
// Npad is derived from n_tiles_max ONCE here and is the packed-B column stride for both the pack
// and the GEMM; the two must never be given different values.
// src1 is read and dst written through their row maps, so the caller stages no expert-major copies.
bool ggml_sycl_grouped_dequant_gemm_dev(ggml_type src0_type, const void * src0_base, size_t expert_stride,
                                        const ggml_sycl_gg_rows & src1, int32_t src1_prec, const ggml_sycl_gg_rows & dst,
                                        const ggml_sycl_gg_tile * tiles_dev,
                                        int64_t n_tiles_max, int64_t M, int64_t K, int64_t total_rows,
                                        bool reordered, ggml_sycl_pool & pool, dpct::queue_ptr stream);

// Merged gate/up -> SwiGLU -> down, using one routing schedule and bounded tile scratch.
// With red_dst/red_w the down GEMM adds red_w * row into red_dst ([n_embd, n_tokens], zeroed first)
// instead of writing down: the MoE weighted sum, and down's expert output is never written.
bool ggml_sycl_mmid_tiled_moe(ggml_backend_sycl_context & ctx, const ggml_tensor * gate_up, const ggml_tensor * gate,
                               const ggml_tensor * glu, ggml_tensor * down, int tile_batch,
                               ggml_tensor * red_dst = nullptr, const ggml_tensor * red_w = nullptr);

// dst[n*ldd + m] = sum_k a[m*lda + k] * b[n*K + k], split-K for small M*N with long K
// Returns false when the case is not handled (shape too large or device too small).
bool ggml_sycl_small_gemm_f32(const float * a, const float * b, float * dst, int64_t M, int64_t N, int64_t K,
                              int64_t lda, int64_t ldd, dpct::queue_ptr stream);

#endif // GGML_SYCL_FUSED_GEMM_HPP
