// Slow GPU operations that stay in this file (lint/kernel-lint.py):
// K and V are read from cache rows that are only known at run time. Blocks of 18 and 34 bytes start at any multiple of 2
// bytes, so a lane loads single dwords and shifts them; block loads of a row fetch 32 or 64 values of one key, and the
// dpas operand needs one value pair of 16 keys. The mask is f16 per cell. Reading less per lane needs the SoA cache layout
// (kv-soa.hpp).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-dpas.hpp"

// GGML_SYCL_SUPPORT_XMX=OFF builds skip the DPAS below, as do spir64_gen builds for sub-group 8
// targets (Xe-HPG) or mixed target lists, which cannot compile it
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_DPAS_BUILD 0
#else
#define GGML_SYCL_FA_DPAS_BUILD 1
#endif

#if GGML_SYCL_FA_DPAS_BUILD
static constexpr int   FA_DPAS_WG    = 256;      // work-group size
static constexpr int   FA_DPAS_NSG   = 16;       // sub-groups of 16 lanes
static constexpr int   FA_DPAS_MAX_Q = 31;       // larger batches go to the f16 prefill kernel
static constexpr int   FA_DPAS_MAX_G = 32;       // query heads per KV head
static constexpr float FA_DPAS_MINF  = -1.0e30f; // finite start value of the running max

static bool fattn_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

// head sizes with a compiled kernel (multiples of the 32-dim q4_0 / q4_1 / q8_0 block)
static bool fattn_dpas_head_ok(int64_t d) {
    return d == 64 || d == 96 || d == 128 || d == 256 || d == 512;
}

// F16 K/V: single-token decode at head size 128, read in 16-key blocks of adjacent rows (no kv_rows).
// Shorter caches are faster on the tile kernel. On Arc B60 the crossover is at 8192 keys for multiples of 16 query heads per KV head and at 16384 for other multiples of 4.
// It is at 1024 keys for other counts, which the tile kernel handles at most two at a time.
// With one sequence, one KV head and at most 16 query heads, the keys split into too many slices and the tile kernel is faster.
static bool fattn_dpas_f16_decode_ok(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * kv_rows) {
    if (K->ne[0] != 128 || Q->ne[1] != 1 || K->ne[1] % 16 != 0 || V->ne[1] != K->ne[1] || kv_rows) {
        return false;
    }
    const int64_t G      = Q->ne[2] / K->ne[2];
    const int64_t min_kv = G % 4 != 0 ? 1024 : G % 16 == 0 ? 8192 : 16384;
    return G >= 4 && K->ne[1] >= min_kv && K->ne[2] * K->ne[3] * ((G + 15) / 16) >= 2;
}
#endif // GGML_SYCL_FA_DPAS_BUILD

bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_BUILD
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    if (!g_ggml_sycl_fa_dpas || ggml_flash_attn_ext_has_bias(dst) || !fattn_dpas_support_arch(ggml_sycl_info().devices[device].hw_info.arch)) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t n_kv    = kv_rows ? kv_rows->ne[0] : K->ne[1];
    const bool    prefill = Q->ne[1] > FA_DPAS_MAX_Q;
    const bool    f16kv   = K->type == GGML_TYPE_F16;

    if (Q->type != GGML_TYPE_F32 || V->type != K->type ||
        (K->type != GGML_TYPE_Q4_0 && K->type != GGML_TYPE_Q4_1 && K->type != GGML_TYPE_Q8_0 && !f16kv) ||
        (sinks && sinks->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!fattn_dpas_head_ok(K->ne[0]) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return false;
    }
    if (ggml_sycl_kv_is_soa(K) || ggml_sycl_kv_is_soa(V)) {
        return false;
    }
    if (Q->ne[1] < 1 || K->ne[1] < 1 || n_kv < 1) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > FA_DPAS_MAX_G) {
        return false;
    }
    if (prefill) {
        if (g_ggml_sycl_fa_dpas != 2 || K->ne[0] > 256 || K->ne[1] != V->ne[1]) {
            return false;
        }
        if (K->type != GGML_TYPE_F16 && K->data && K->data == V->data && !ggml_are_same_stride(K, V)) {
            return false;
        }
        // Gathered nodes need a kernel that skips stale rows. Capped nodes have no full-cache scratch.
        if (ggml_get_op_params_i32(dst, 4) == GGML_SYCL_FATTN_GATHERED ||
            (K->type != GGML_TYPE_F16 && ggml_sycl_fattn_stage_capped(dst))) {
            return false;
        }
    }
    if (kv_rows) {
        if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[1] != Q->ne[3] || K->ne[3] != 1 || V->ne[3] != 1) {
            return false;
        }
    } else if (Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3]) {
        return false;
    }
    if (f16kv && Q->ne[1] == 1) {
        // single-token F16 decode: D=128 where it beats the tile kernel, D=256 with G >= 6 behind the experimental knob;
        // multi-query F16 slices (2..31, e.g. QSA) always use DPAS
        const int64_t G = Q->ne[2] / K->ne[2];
        if (!(g_ggml_sycl_fa_dpas_f16_kv && K->ne[0] == 256 && G >= 6) && !fattn_dpas_f16_decode_ok(Q, K, V, kv_rows)) {
            return false;
        }
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(sycl::half) ||
                 mask->ne[0] < n_kv || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    if (sinks && (sinks->nb[0] != sizeof(float) || sinks->ne[0] < Q->ne[2])) {
        return false;
    }
    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    // Decode reads q4_0 / q8_0 blocks as dwords from 2-byte bounds, q4_1 blocks are whole dwords, and f16 rows are read as
    // 16-byte vectors. The prefill converters take strides in whole blocks.
    const size_t ts          = ggml_type_size(K->type);
    const size_t ptr_align   = K->type == GGML_TYPE_Q4_1 ? 4 : f16kv && !prefill ? 16 : 2;
    const size_t stride_unit = prefill ? ts : ptr_align;
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ts || t->nb[1] % stride_unit || t->nb[2] % stride_unit || t->nb[3] % stride_unit ||
            (uintptr_t) t->data % ptr_align != 0) {
            return false;
        }
    }
    return true;
#endif
}

#if GGML_SYCL_FA_DPAS_BUILD

typedef short fa_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   fa_dpas_int4   __attribute__((ext_vector_type(4)));
typedef int   fa_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float fa_dpas_float8 __attribute__((ext_vector_type(8)));

// Xe2 DPAS (SIMD16, systolic depth 8, repeat count 8) as inline vISA: joint_matrix has no s4 type.
// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s4, 16 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s4(const fa_dpas_short8 & a, const fa_dpas_int4 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=64 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s4.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s8, 32 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s8(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s8.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// acc += a x b. a: 8 rows x 16 f16, one per lane per row. b: 16 x 16 f16 as pairs, 8 dwords per lane, one column per lane.
static inline void fa_dpas_f16(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_float8 & acc) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 DB.0 DA(0,0)\n"
            "}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(acc);
#endif
}

// Block b of a row = f16 scale + NQ dwords of quants (q4_0: 18 bytes, NQ 4; q8_0: 34 bytes, NQ 8), at byte (2 + 4 NQ) b.
// w = the NQ + 1 dwords from that byte / 4. An odd block starts 2 bytes into w[0].
// kernel-lint-scope: load1  # the dwords of a block, inlined from a load that is one dword per lane because the cache row is data dependent
template <int NQ> static inline void fa_dpas_split_block(const uint32_t * w, bool odd, uint32_t & sc, uint32_t * q) {
    if (!odd) {
        sc = w[0] & 0xFFFFu;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = (w[i] >> 16) | (w[i + 1] << 16);
        }
    } else {
        sc = w[0] >> 16;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = w[i + 1];
        }
    }
}

// q4_1: 20 bytes, f16 scale and f16 min in the first dword, then 4 dwords of quants
static inline void fa_dpas_split_block_q4_1(const uint32_t * w, uint32_t & sc, uint32_t & mn, uint32_t * q) {
    sc = w[0] & 0xFFFFu;
    mn = w[0] >> 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // kernel-lint: load1  # the dwords of a block, inlined from a load that is one dword per lane because the cache row is data dependent
        q[i] = w[i + 1];
    }
}

static inline float fa_dpas_half(uint32_t bits) {
    // kernel-lint: load1  # the dwords of a block, inlined from a load that is one dword per lane because the cache row is data dependent
    return static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) bits));
}

struct fa_dpas_params {
    const char *   Q;
    const char *   K;
    const char *   V;
    const char *   mask;
    float *        dst;
    float *        parts;  // per-split partial results, nsplit > 1 only
    sycl::float2 * meta;   // per-split (max, sum), nsplit > 1 only
    float          scale;
    const float *  sinks;   // per query head softmax sink logit, or null
    const int32_t * kv_rows; // per-slice K/V row list, or null
    int            G;      // query heads per KV head
    int            nq;     // query tokens per work-group
    int            nqc;    // token chunks
    int            ne01;
    int            ne02;
    int            ne11;
    int64_t        n_cells;
    int            ne33;
    int            nsplit;
    int            chunk;  // keys per split
    int64_t        nb01, nb02, nb03;
    int64_t        nb11, nb12, nb13;
    int64_t        nb21, nb22, nb23;
    int64_t        nb31, nb33;
};

// One work-group = one KV head x nq query tokens x one slice of the keys: S = Q K^T by s8 x s4 / s8 x s8 DPAS on the
// raw K blocks, online softmax, O^T += V^T P^T by f16 DPAS. ST: stage K/V tiles in SLM (1: 16-byte, 2: dword loads).
// KG: key groups per tile (16 keys each, TK = 16*KG).
// LG: 256-register file (no spills at 32 rows, same occupancy). KT: type of K and V.
// KT F16: hf-hf DPAS in both stages, no block unpacking.
// KR: K/V rows are read through p.kv_rows; a separate variant so that the kernels without it are unchanged.
// PIPE (ST 2, 16 rows): load each tile into registers one phase early, so the V loads overlap Q.K and the K loads overlap P.V.
// PIPE P.V takes whole V blocks: the sub-groups of one block split its key groups and add their O at the end.
// kernel-lint-scope: load1  # one dword of a block, row index or query code per lane: the cache row is data dependent and blocks of 18 and 34 bytes are 2-byte aligned
// kernel-lint-scope: load16  # f16 mask cells per lane, their rows start at any multiple of 2 bytes
template <int D, int NR16, int KG, int TC, int ST, bool LG, ggml_type KT, bool KR, bool PIPE>
static void fattn_dpas_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX  = 16 * NR16;
    constexpr int RTMAX = RMAX / 8;                         // 8-row tiles in Q.K
    constexpr int TK    = 16 * KG;                          // keys per tile
    static_assert(QK4_0 == QK8_0 && QK4_0 == QK4_1, "the block types hold the same number of dims");
    constexpr bool Q8   = KT == GGML_TYPE_Q8_0;
    constexpr bool Q41  = KT == GGML_TYPE_Q4_1;
    constexpr bool F16  = KT == GGML_TYPE_F16;
    constexpr int BB    = Q8 ? (int) sizeof(block_q8_0) : Q41 ? (int) sizeof(block_q4_1) : (int) sizeof(block_q4_0); // bytes per block
    constexpr int NQ    = (BB - 2) / 4;                     // quant dwords per block
    constexpr int NB    = D / QK4_0;                        // blocks per row
    constexpr int DPS   = D <= 128 ? 8 : D <= 256 ? 16 : 32; // head dims per sub-group in P.V, inside one 32-dim block
    constexpr int NPV   = D / DPS;                          // sub-groups doing P.V, the rest only reach its barrier
    constexpr bool ALLPV = NPV == FA_DPAS_NSG;              // every sub-group does P.V: no runtime check in the loops
    constexpr int XT    = DPS / 8;                          // 8-dim tiles per sub-group in P.V
    constexpr int PS    = TK + 16;                          // f16 row stride of P
    constexpr int RW    = F16 ? D / 2 : NB * BB / 4;        // dwords per row
    constexpr bool ODD  = !F16 && (NB * BB) % 4 != 0;       // odd block count: rows may start 2 bytes into a dword
    constexpr int SW    = RW + 1;                           // odd SLM row stride: no bank conflicts for lane = key
    constexpr int NC    = D / 16;                           // f16 dpas chunks: 16 dims per hf-hf call
    static_assert(D % QK4_0 == 0 && D % DPS == 0 && NPV <= FA_DPAS_NSG && QK4_0 % DPS == 0, "unsupported head size");
    static_assert(ST != 1 || RW % 4 == 0, "16-byte staging needs rows of 16-byte multiples");
    constexpr int KSUB = PIPE ? FA_DPAS_NSG / NB : 1;      // PIPE: sub-groups sharing a V block in P.V
    constexpr int XV   = PIPE ? QK4_0 / 8 : XT;            // 8-dim tiles per sub-group in P.V
    constexpr int PNV  = TK * RW;                          // dwords per staged tile
    constexpr int PPER = PIPE ? (PNV + FA_DPAS_WG - 1) / FA_DPAS_WG : 1;
    static_assert(!PIPE || (!F16 && ST == 2 && NR16 == 1 && FA_DPAS_NSG % NB == 0 && KG % KSUB == 0 &&
                            NB * 16 * (QK4_0 + 1) <= TK * SW), "unsupported pipelined layout");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ8(sycl::range<1>(F16 ? RTMAX * NC * 16 : RTMAX * NB * 16), cgh); // Q s8 / Q f16 [tile][chunk][lane]
        sycl::local_accessor<fa_dpas_float8, 1> sDQ(sycl::range<1>(F16 ? 1 : RTMAX * NB), cgh);            // Q scales [tile][block]
        sycl::local_accessor<fa_dpas_float8, 1> sXQ(sycl::range<1>(Q41 ? RTMAX * NB : 1), cgh); // sums of Q [tile][block]
        sycl::local_accessor<float, 1>          sS(sycl::range<1>(RMAX * TK), cgh);        // S [row][key]
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);   // P f16 [row][key]
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(ST ? TK * SW : 1), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        const int G_inv = 65536 / p.G + 1;
        const sycl::uint3 G_fd    = init_fastdiv_values(p.G);
        const sycl::uint3 nqc_fd  = init_fastdiv_values(p.nqc);
        const sycl::uint3 ne33_fd = init_fastdiv_values(p.ne33);
        auto kern_raw = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid   = it.get_local_id(2);
                const int split = it.get_group(2);
                const int kvh   = it.get_group(1);
                const int seq   = fastdiv((uint32_t) it.get_group(0), nqc_fd);
                const int c0    = ((int) it.get_group(0) - seq * p.nqc) * p.nq;
                const int G     = p.G;
                const int mask_stride = p.nb31 / sizeof(sycl::half);
                const int R     = p.nq * G;
                const int RT    = (R + 7) / 8;
                auto      sg    = it.get_sub_group();
                const int w     = tid / 16;
                const int lane  = tid % 16;
                short *   sQs   = (short *) &sQ8[0];
                short *   sPs   = (short *) &sP[0];
                if constexpr (F16) {
                    // Q -> f16 (scale folded in), staged [row tile][16-dim chunk][lane = dim in chunk][row in tile]:
                    // lane l of the hf-hf dpas A operand holds Q dim (ct*16 + l) of rows t*8 .. t*8+7
                    for (int e = tid; e < RT * 8 * NC; e += FA_DPAS_WG) {
                        const int  r    = e / NC;
                        const int  ct   = e % NC;
                        const int  c    = c0 + (int) fastdiv((uint32_t) r, G_fd);
                        const bool real = r < R && c < p.ne01;
                        const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                            (int64_t) (kvh * G + (real ? (int) fastmodulo((uint32_t) r, G_fd) : 0)) * p.nb02) + ct * 16;
                        const int t = r / 8;
                        const int m = r % 8;
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            const float x = real ? qr[l] * p.scale : 0.0f;
                            sQs[(((t * NC + ct) * 16 + l)) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(x));
                        }
                    }
                } else {
                    // Q -> s8, one scale per row and block. Lane l holds the 2 dims of K column elements 2 l, 2 l + 1:
                    // q4_0 and q4_1 pack dims l and l + 16 into byte l, q8_0 stores dims in order
                    for (int e = tid; e < RT * 8 * NB; e += FA_DPAS_WG) {
                    const int  r    = e / NB;
                    const int  b    = e % NB;
                    const int  c    = c0 + (int) fastdiv((uint32_t) r, G_fd);
                    const bool real = r < R && c < p.ne01;
                    const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                        (int64_t) (kvh * G + (real ? (int) fastmodulo((uint32_t) r, G_fd) : 0)) * p.nb02) + b * QK4_0;
                    float x[QK4_0];
                    float amax = 0.0f;
                    [[maybe_unused]] float xsum = 0.0f;
#pragma unroll
                    for (int i = 0; i < QK4_0; ++i) {
                        x[i] = real ? qr[i] * p.scale : 0.0f;
                        amax = sycl::fmax(amax, sycl::fabs(x[i]));
                        if constexpr (Q41) {
                            xsum += x[i];
                        }
                    }
                    const float dq = amax / 127.0f;
                    const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
                    const int   t  = r / 8;
                    const int   m  = r % 8;
                    ((float *) &sDQ[0])[(t * NB + b) * 8 + m] = dq;
                    if constexpr (Q41) {
                        ((float *) &sXQ[0])[(t * NB + b) * 8 + m] = xsum;
                    }
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const int lo = (int) sycl::rint(x[Q8 ? 2 * l : l] * iq);
                        const int hi = (int) sycl::rint(x[Q8 ? 2 * l + 1 : l + 16] * iq);
                        sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) ((lo & 0xFF) | ((hi & 0xFF) << 8));
                    }
                }
                } // else (Q8/Q4_0 Q staging)
                // rows without a query keep P = 0
                for (int e = tid; e < RMAX * PS; e += FA_DPAS_WG) {
                    sPs[e] = 0;
                }
                if (tid < RMAX) {
                    // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
                    const bool sink = p.sinks && split == 0 && tid < R;
                    sM[tid] = sink ? p.sinks[kvh * G + (int) fastmodulo((uint32_t) tid, G_fd)] : FA_DPAS_MINF;
                    sL[tid] = sink ? 1.0f : 0.0f;
                    sA[tid] = 1.0f;
                }
                sycl::group_barrier(it.get_group());

                const int    k_begin = split * p.chunk;
                const int    k_end   = sycl::min(k_begin + p.chunk, p.ne11);
                const char * Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
                const char * Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
                const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + fastmodulo((uint32_t) seq, ne33_fd) * p.nb33) : nullptr;
                [[maybe_unused]] const int32_t * rows = KR ? p.kv_rows + (int64_t) seq * p.ne11 : nullptr;

                // O^T: lane = query row, element m = head dim
                fa_dpas_float8 o[NR16][XV];
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
#pragma unroll
                    for (int x = 0; x < XV; ++x) {
                        o[t][x] = 0.0f;
                    }
                }
                // the dims of this sub-group lie in one V block
                [[maybe_unused]] const int vb  = PIPE ? w % NB : (DPS * w) / QK4_0;
                [[maybe_unused]] const int vd0 = PIPE ? 0 : (DPS * w) % QK4_0;

                // the K/V row of key j and whether it is a real key. Keys past k_end repeat key k_begin
                // (kv_rows: keys past k_end and padding read row 0); their scores are -inf.
                auto kv_row = [&](int j, bool & jv) -> int {
                    if constexpr (KR) {
                        const int r = j < k_end ? rows[j] : -1;
                        jv          = r >= 0 && r < p.n_cells;
                        return jv ? r : 0;
                    } else {
                        jv = j < k_end;
                        return jv ? j : k_begin;
                    }
                };

                auto stage = [&](const char * base, int64_t nb, int t0) {
                    if constexpr (ST == 2) {
                        for (int e = tid; e < TK * RW; e += FA_DPAS_WG) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            sKV[key * SW + q] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                        return;
                    }
                    constexpr int RV  = ST == 1 ? RW / 4 : 1;
                    constexpr int NV  = TK * RV;
                    constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v[PER];
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            if constexpr (KR) {
                                v[i] = jv ? ((const sycl::uint4 *) (base + (int64_t) j * nb))[q] : sycl::uint4(0u, 0u, 0u, 0u);
                            } else {
                                v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int o   = key * SW + 4 * q;
                            sKV[o + 0] = v[i][0];
                            sKV[o + 1] = v[i][1];
                            sKV[o + 2] = v[i][2];
                            sKV[o + 3] = v[i][3];
                        }
                    }
                };

                // the NQ + 1 dwords of block b: of tile key kk in SLM, or of a row that starts 2 ph bytes into dword row[0]
                [[maybe_unused]] auto load_block = [&](const uint32_t * row, int ph, int kk, int b, uint32_t * wv) {
                    const int wd = (2 * ph + BB * b) / 4;
                    if constexpr (ST) {
                        GGML_UNUSED(row);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = sKV[kk * SW + wd + i];
                        }
                    } else {
                        GGML_UNUSED(kk);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = row[wd + i];
                        }
                    }
                };

                // start loading the rows of keys t0 .. t0 + TK - 1 into L1 while the current phase computes
                auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                    constexpr int NL = F16 ? RW * 4 / 64 : RW * 4 / 64 + 1; // cache lines per row
                    for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                        const int j = t0 + e / NL;
                        if (j < k_end) {
                            if constexpr (KR) {
                                const int jr = rows[j];
                                if (jr >= 0 && jr < p.n_cells) {
                                    char * pa = const_cast<char *>(base) + (int64_t) jr * nb + (e % NL) * 64;
                                    sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                                }
                            } else {
                                char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                                sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                            }
                        }
                    }
                };

                // PIPE: the dwords of one tile in flight, element e = tid + i WG as in stage()
                uint32_t pr[PPER];
                auto issue = [&](const char * base, int64_t nb, int t0) {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PNV) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            pr[i] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                    }
                };
                auto commit = [&]() {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PNV) {
                            const int key = e / RW;
                            sKV[key * SW + (e - key * RW)] = pr[i];
                        }
                    }
                };
                if constexpr (PIPE) {
                    issue(Kh, p.nb11, k_begin);
                    commit();
                    sycl::group_barrier(it.get_group());
                }

                const int nch = (RT + TC - 1) / TC;
                for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                    if constexpr (PIPE) {
                        issue(Vh, p.nb21, t0);
                    } else {
                        if constexpr (ST) {
                            stage(Kh, p.nb11, t0);
                            sycl::group_barrier(it.get_group());
                        }
                        prefetch_rows(Vh, p.nb21, t0);
                    }

                    // S = Q K^T, job = (key group, TC row tiles)
                    for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                        const int  kg = job % KG;
                        const int  ch = job / KG;
                        const int  j  = t0 + kg * 16 + lane;
                        bool       jv;
                        const int  jr = kv_row(j, jv);
                        const char *     kb = Kh + (int64_t) jr * p.nb11;
                        const int        kp = (ST || !ODD) ? 0 : (int) (((uintptr_t) kb >> 1) & 1); // row starts 2 bytes into a dword
                        const uint32_t * kr = (const uint32_t *) (kb - 2 * kp);
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
                        if constexpr (F16) {
                            // S = Q K^T in 16-dim hf-hf dpas chunks: load K once per chunk and reuse across all TC row tiles.
                            GGML_UNUSED(kr);
                            GGML_UNUSED(kp);
#pragma unroll
                            for (int ct = 0; ct < NC; ++ct) {
                                fa_dpas_int8 kv8;
                                if constexpr (ST) {
                                    const int w0 = (kg * 16 + lane) * SW + ct * 8;
                                    kv8 = fa_dpas_int8{ (int) sKV[w0 + 0], (int) sKV[w0 + 1], (int) sKV[w0 + 2],
                                                        (int) sKV[w0 + 3], (int) sKV[w0 + 4], (int) sKV[w0 + 5],
                                                        (int) sKV[w0 + 6], (int) sKV[w0 + 7] };
                                } else {
                                    // direct reads: supported() guarantees 16-byte-aligned rows
                                    const char * kq = kb + (int64_t) ct * 32;
                                    const fa_dpas_int4 kv0 = *reinterpret_cast<const fa_dpas_int4 *>(kq);
                                    const fa_dpas_int4 kv1 = *reinterpret_cast<const fa_dpas_int4 *>(kq + 16);
                                    kv8 = fa_dpas_int8{ kv0[0], kv0[1], kv0[2], kv0[3],
                                                        kv1[0], kv1[1], kv1[2], kv1[3] };
                                }
#pragma unroll
                                for (int tt = 0; tt < TC; ++tt) {
                                    const int t = ch * TC + tt;
                                    if (t < RT) {
                                        fa_dpas_f16(sQ8[(t * NC + ct) * 16 + lane], kv8, s[tt]);
                                    }
                                }
                            }
                        } else {
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            uint32_t wv[NQ + 1];
                            uint32_t sc;
                            uint32_t q[NQ];
                            load_block(kr, kp, kg * 16 + lane, b, wv);
                            [[maybe_unused]] float mk = 0.0f;
                            if constexpr (Q41) {
                                uint32_t mn;
                                fa_dpas_split_block_q4_1(wv, sc, mn, q);
                                mk = fa_dpas_half(mn) + 8.0f * fa_dpas_half(sc); // d u + m = d (u - 8) + (m + 8 d)
                            } else {
                                fa_dpas_split_block<NQ>(wv, (b + kp) % 2 != 0, sc, q);
                            }
                            const float dk = fa_dpas_half(sc);
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_int8 ia;
                                    if constexpr (Q8) {
                                        const fa_dpas_int8 bv = { (int) q[0], (int) q[1], (int) q[2], (int) q[3],
                                                                  (int) q[4], (int) q[5], (int) q[6], (int) q[7] };
                                        fa_dpas_s8_s8(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    } else {
                                        // u4 (n + 8) -> s4 n
                                        const fa_dpas_int4 bv = { (int) (q[0] ^ 0x88888888u), (int) (q[1] ^ 0x88888888u),
                                                                  (int) (q[2] ^ 0x88888888u), (int) (q[3] ^ 0x88888888u) };
                                        fa_dpas_s8_s4(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    }
                                    const fa_dpas_float8 ds = sDQ[t * NB + b] * dk;
                                    s[tt] += __builtin_convertvector(ia, fa_dpas_float8) * ds;
                                    if constexpr (Q41) {
                                        s[tt] += sXQ[t * NB + b] * mk;
                                    }
                                }
                            }
                        }
                        } // else (Q8/Q4_0 QK^T)
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + (r * G_inv >> 16);  // r / G, exact for r * G < 65536
                                    if (r < R) {
                                        const bool  ok = jv && c < p.ne01;
                                        const float mv = (ok && mrow) ? static_cast<float>(mrow[(int64_t) c * mask_stride + j]) : 0.0f;
                                        sS[r * TK + kg * 16 + lane] = ok ? s[tt][m] + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if constexpr (PIPE) {
                        commit(); // V(t0); the softmax does not use sKV
                        if (t0 + TK < k_end) {
                            issue(Kh, p.nb11, t0 + TK);
                        }
                    } else if constexpr (ST) {
                        stage(Vh, p.nb21, t0); // the softmax does not use sKV
                    }

                    // online softmax per row -> P
                    for (int r = w; r < R; r += FA_DPAS_NSG) {
                        float sv[KG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            sv[i] = sS[r * TK + i * 16 + lane];
                            mt    = sycl::fmax(mt, sv[i]);
                        }
                        mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = sM[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        float       lt    = 0.0f;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            const float pv = sycl::native::exp(sv[i] - m_new);
                            sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                            lt += pv;
                        }
                        lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                        if (lane == 0) {
                            const float a = sycl::native::exp(m_old - m_new);
                            sA[r] = a;
                            sL[r] = sL[r] * a + lt;
                            sM[r] = m_new;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    if constexpr (!PIPE) {
                        prefetch_rows(Kh, p.nb11, t0 + TK);
                    }

                    // O^T = diag(alpha) O^T + V^T P^T. A = V^T (8 dims x 16 keys, lane = key), B = P^T (16 keys x 16 rows)
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const float a = sA[t * 16 + lane];
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
                            o[t][x] *= a;
                        }
                    }
#pragma unroll 1
                    for (int kg = PIPE ? w / NB : 0; kg < ((PIPE || ALLPV || w < NPV) ? KG : 0); kg += KSUB) {
                        const int  j  = t0 + kg * 16 + lane;
                        bool       jv;
                        const int  jr = kv_row(j, jv);
                        const char *     vbp = Vh + (int64_t) jr * p.nb21;
                        const int        vp  = (ST || !ODD) ? 0 : (int) (((uintptr_t) vbp >> 1) & 1);
                        const uint32_t * vr  = (const uint32_t *) (vbp - 2 * vp);
                        fa_dpas_short8 va[XV];
                        if constexpr (F16) {
                            // plain f16 V: this sub-group owns dims w*DPS .. w*DPS+DPS (exclusive), 8 per x chunk;
                            // dword i of a chunk holds dims (base + 2i, base + 2i + 1)
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                if (!jv) {
                                    va[x] = 0;
                                    continue;
                                }
                                const int d0 = w * DPS + x * 8;
                                if constexpr (ST) {
                                    const int w0 = (kg * 16 + lane) * SW + d0 / 2;
                                    const uint32_t c0w = sKV[w0 + 0], c1w = sKV[w0 + 1], c2w = sKV[w0 + 2], c3w = sKV[w0 + 3];
                                    va[x] = fa_dpas_short8{ (short) (c0w & 0xFFFFu), (short) (c0w >> 16),
                                                            (short) (c1w & 0xFFFFu), (short) (c1w >> 16),
                                                            (short) (c2w & 0xFFFFu), (short) (c2w >> 16),
                                                            (short) (c3w & 0xFFFFu), (short) (c3w >> 16) };
                                } else {
                                    const fa_dpas_int4 vv = *reinterpret_cast<const fa_dpas_int4 *>(vbp + d0 * 2);
                                    va[x] = fa_dpas_short8{ (short) (vv[0] & 0xFFFFu), (short) (vv[0] >> 16),
                                                            (short) (vv[1] & 0xFFFFu), (short) (vv[1] >> 16),
                                                            (short) (vv[2] & 0xFFFFu), (short) (vv[2] >> 16),
                                                            (short) (vv[3] & 0xFFFFu), (short) (vv[3] >> 16) };
                                }
                            }
                        } else {
                        uint32_t wv[NQ + 1];
                        uint32_t sc;
                        uint32_t q[NQ];
                        load_block(vr, vp, kg * 16 + lane, vb, wv);
                        float mv = 0.0f; // value of quant 0
                        if constexpr (Q41) {
                            uint32_t mn;
                            fa_dpas_split_block_q4_1(wv, sc, mn, q);
                            mv = jv ? fa_dpas_half(mn) : 0.0f;
                        } else {
                            fa_dpas_split_block<NQ>(wv, (vb + vp) % 2 != 0, sc, q);
                        }
                        const float dv = jv ? fa_dpas_half(sc) : 0.0f;
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = vd0 + x * 8 + m;
                                int       v;
                                if constexpr (Q8) {
                                    v = (int8_t) ((q[d / 4] >> (8 * (d % 4))) & 0xFF);
                                } else {
                                    const int byte = d % 16;
                                    v = (int) ((q[byte / 4] >> (8 * (byte % 4) + 4 * (d / 16))) & 0xF) - (Q41 ? 0 : 8);
                                }
                                va[x][m] = (short) sycl::bit_cast<uint16_t>(sycl::half(Q41 ? (float) v * dv + mv : (float) v * dv));
                            }
                        }
                        } // else (Q8/Q4_0 V decode)
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
                                fa_dpas_f16(va[x], pb, o[t][x]);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if constexpr (PIPE) {
                        if (t0 + TK < k_end) {
                            commit(); // K(t0 + TK)
                            sycl::group_barrier(it.get_group());
                        }
                    }
                }
                if constexpr (PIPE) {
                    // sKV is free after the last P.V barrier: add the O of key-group subsets 1 .. KSUB - 1 to subset 0
                    float *   red = (float *) &sKV[0];
                    const int ks  = w / NB;
                    for (int s2 = 1; s2 < KSUB; ++s2) {
                        if (ks == s2) {
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    red[(vb * 16 + lane) * (QK4_0 + 1) + x * 8 + m] = o[0][x][m];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (ks == 0) {
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    o[0][x][m] += red[(vb * 16 + lane) * (QK4_0 + 1) + x * 8 + m];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                }

#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const int r = t * 16 + lane;
                    const int c = c0 + (int) fastdiv((uint32_t) r, G_fd);
                    if ((PIPE ? w < NB : (ALLPV || w < NPV)) && r < R && c < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + (int) fastmodulo((uint32_t) r, G_fd);
                        const float   l   = sL[r];
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = PIPE ? vb * QK4_0 + x * 8 + m : w * DPS + x * 8 + m;
                                if (p.nsplit == 1) {
                                    p.dst[jdu * D + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                } else {
                                    p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                                }
                            }
                        }
                    }
                }
                if (p.nsplit > 1 && tid < R && c0 + (int) fastdiv((uint32_t) tid, G_fd) < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + (int) fastdiv((uint32_t) tid, G_fd)) * p.ne02 + kvh * G + (int) fastmodulo((uint32_t) tid, G_fd);
                    p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
                }
            };

        // kernel-lint: private  # the code dwords of a block are picked by a runtime index
        // kernel-lint: spill  # refilled once per key tile, the dpas operands take the registers
        struct kern_props {
            decltype(kern_raw) k;
            void               operator()(sycl::nd_item<3> it) const { k(it); }
            auto               get(sycl::ext::oneapi::experimental::properties_tag) const {
                if constexpr (LG) {
                    return sycl::ext::oneapi::experimental::properties{
                        sycl::ext::intel::experimental::grf_size<256>,
                        sycl::ext::oneapi::experimental::sub_group_size<16>
                    };
                } else {
                    return sycl::ext::oneapi::experimental::properties{
                        sycl::ext::oneapi::experimental::sub_group_size<16>
                    };
                }
            }
        };

        kern_props kern{ kern_raw };
        cgh.parallel_for(ndr, kern);
    });
}

// F16 K/V decode at head size 128. One sub-group per KV split and per group of up to 16 query heads of one KV head.
// Each lane keeps one query head and its online softmax, so all heads of the group share each K and V load.
// S = K Q^T and O^T += V^T P^T by f16 DPAS, f32 softmax and accumulation.
// kernel-lint-scope: load1  # f16 rows with an arbitrary stride, one key pair per row of the dpas operand
static void fattn_dpas_f16_decode(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int D    = 128;
    const int     ngrp = (p.G + 15) / 16;

    stream->submit([&](sycl::handler & cgh) {
        const sycl::nd_range<3> ndr({ (size_t) ne03, (size_t) nkvh * ngrp, (size_t) p.nsplit * 16 }, { 1, 1, 16 });

        const sycl::uint3 ngrp_fd = init_fastdiv_values(ngrp);
        const sycl::uint3 ne33_fd = init_fastdiv_values(p.ne33);
        auto kern_raw = [=](sycl::nd_item<3> it) {
            const int  lane  = it.get_local_id(2);
            const int  seq   = it.get_group(0);
            const int  kvh   = fastdiv((uint32_t) it.get_group(1), ngrp_fd);
            const int  hq    = ((int) it.get_group(1) - kvh * ngrp) * 16 + lane;
            const bool live  = hq < p.G;
            const int  head  = kvh * p.G + (live ? hq : 0);
            const int  split = it.get_group(2);
            const int  begin = split * p.chunk;
            const int  end   = sycl::min(begin + p.chunk, p.ne11);
            const int  kr    = p.nb11 / 2;
            const int  vr    = p.nb21 / 2;

            const float *      q    = (const float *) (p.Q + seq * p.nb03 + head * p.nb02);
            const short *      kb   = (const short *) (p.K + seq * p.nb13 + kvh * p.nb12) + (int64_t) begin * kr;
            const short *      vb   = (const short *) (p.V + seq * p.nb23 + kvh * p.nb22) + (int64_t) begin * vr;
            const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + fastmodulo((uint32_t) seq, ne33_fd) * p.nb33) : nullptr;

            // K is read as pairs of adjacent elements, so Q is packed in the same even / odd order
            fa_dpas_int8 query[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sycl::half16 f;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    f[d] = live ? sycl::half(q[(j / 2) * 32 + 2 * d + j % 2]) : sycl::half(0.0f);
                }
                __builtin_memcpy(&query[j], &f, sizeof(f));
            }

            // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
            const bool     sink = p.sinks && split == 0;
            float          mx   = sink ? p.sinks[head] : FA_DPAS_MINF;
            float          sum  = sink ? 1.0f : 0.0f;
            fa_dpas_float8 acc[D / 8] = {};

            for (int i = begin; i < end; i += 16, kb += 16 * kr, vb += 16 * vr) {
                fa_dpas_float8 s[2] = {};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        fa_dpas_short8 even, odd;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            uint32_t pair;
                            __builtin_memcpy(&pair, kb + (t * 8 + r) * kr + j * 16 + 2 * lane, sizeof(pair));
                            even[r] = (short) pair;
                            odd[r]  = (short) (pair >> 16);
                        }
                        fa_dpas_f16(even, query[j], s[t]);
                        fa_dpas_f16(odd, query[j + 1], s[t]);
                    }
                }

                float next = mx;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float x = s[r / 8][r % 8] * p.scale + (mrow ? (float) mrow[i + r] : 0.0f);
                    s[r / 8][r % 8] = x;
                    next = sycl::fmax(next, x);
                }
                const float alpha = sycl::native::exp(mx - next);
                mx = next;
                sum *= alpha;
                sycl::half16 probs;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float w = sycl::native::exp(s[r / 8][r % 8] - mx);
                    sum += w;
                    probs[r] = sycl::half(w);
                }

                // lane r loads the values of key r
                fa_dpas_int8 b;
                __builtin_memcpy(&b, &probs, sizeof(b));
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    fa_dpas_short8 a;
                    __builtin_memcpy(&a, vb + lane * vr + d * 8, sizeof(a));
                    acc[d] *= alpha;
                    fa_dpas_f16(a, b, acc[d]);
                }
            }

            if (!live) {
                return;
            }
            const int64_t jdu = (int64_t) seq * p.ne02 + head;
            if (p.nsplit == 1) {
                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        p.dst[jdu * D + d * 8 + m] = acc[d][m] * inv;
                    }
                }
            } else {
                p.meta[jdu * p.nsplit + split] = sycl::float2(mx, sum);
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    __builtin_memcpy(p.parts + (jdu * p.nsplit + split) * D + d * 8, &acc[d], sizeof(acc[d]));
                }
            }
        };

        // kernel-lint: spill  # outside the key loop
        struct kern_props {
            decltype(kern_raw) k;
            void               operator()(sycl::nd_item<3> it) const { k(it); }
            auto               get(sycl::ext::oneapi::experimental::properties_tag) const {
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::intel::experimental::grf_size<256>,
                    sycl::ext::oneapi::experimental::sub_group_size<16>
                };
            }
        };

        kern_props kern{ kern_raw };
        cgh.parallel_for(ndr, kern);
    });
}

// DEC: launch fattn_dpas_f16_decode, NR16, TC and ST do not apply
template <int D, int NR16, int KG, int TC, int ST, ggml_type KT, bool PIPE = false, bool DEC = false>
static void fattn_dpas_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const int ne01 = Q->ne[1];
    const int ne11 = kv_rows ? kv_rows->ne[0] : K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q       = (const char *) Q->data;
    p.K       = (const char *) K->data;
    p.V       = (const char *) V->data;
    p.mask    = mask ? (const char *) mask->data : nullptr;
    p.sinks   = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    p.dst     = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G    = Q->ne[2] / K->ne[2];
    p.nq   = std::max(1, std::min(ne01, 16 * NR16 / p.G));
    p.nqc  = (ne01 + p.nq - 1) / p.nq;
    p.ne01 = ne01;
    p.ne02 = Q->ne[2];
    p.ne11 = ne11;
    p.n_cells = K->ne[1];
    p.ne33 = mask ? mask->ne[3] : 1;
    p.nb01 = Q->nb[1];
    p.nb02 = Q->nb[2];
    p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1];
    p.nb12 = K->nb[2];
    p.nb13 = kv_rows ? 0 : K->nb[3];
    p.nb21 = V->nb[1];
    p.nb22 = V->nb[2];
    p.nb23 = kv_rows ? 0 : V->nb[3];
    p.nb31 = mask ? mask->nb[1] : 0;
    p.nb33 = mask ? mask->nb[3] : 0;

    // split the keys so that all work-groups run in one wave
    // SLM fits about 4 work-groups per Xe2 core with 16 rows, 2 with 32; the 256-register file of PIPE fits 2.
    // Xe2 core = 8 EUs, nsm = EUs / 16.
    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    // DEC: one sub-group per work-group, four 256-register threads per EU
    const int wave     = xe_cores * (DEC ? 32 : NR16 == 1 && !PIPE ? 4 : 2);
    const int nwg      = nkvh * ne03 * (DEC ? (p.G + 15) / 16 : p.nqc);
    const int ntiles   = (ne11 + TK - 1) / TK;
    int nsplit = std::max(1, std::min(wave / nwg, ntiles));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nelements(dst));
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    auto launch = [&](auto lg) {
        constexpr bool LG = decltype(lg)::value;
        if (kv_rows) {
            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, KT, true, PIPE>(p, nkvh, ne03, stream);
        } else {
            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, KT, false, PIPE>(p, nkvh, ne03, stream);
        }
    };
    if constexpr (DEC) {
        static_assert(D == 128 && KT == GGML_TYPE_F16 && KG == 1 && !PIPE, "unsupported decode layout");
        fattn_dpas_f16_decode(p, nkvh, ne03, stream);
    } else if constexpr (PIPE) {
        // the large register file holds PIPE's tile in flight
        launch(std::true_type{});
    } else if constexpr (NR16 == 2) {
        // the large register file pays off for 32-row launches from about 4K keys
        if (ne11 >= 4096) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    } else {
        launch(std::false_type{});
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

// Prefill: one sub-group owns eight (token, query head) rows for one split of the keys.
// Each DPAS uses K or V from SLM as the B operand. The scores feed P directly into the next A operand.
//   S (8 rows x 16 keys): A = Q (lane = head dim, element = row), B = K^T (lane = key, dword i = dims 2i, 2i + 1)
//   O (8 rows x 16 dims): A = P (lane = key, element = row; the S layout), B = V (lane = dim, dword i = keys 2i, 2i + 1)
template <int D> static constexpr int fa_pf_tk() {
    return D <= 128 ? 96 : 32;                        // keys per tile
}

template <int D> static constexpr int fa_pf_nsg() {
    return D <= 128 ? 32 : 16;                        // sub-groups per work-group
}

static constexpr float FA_PF_LOG2E = 1.4426950408889634f;
static constexpr float FA_PF_LN2   = 0.6931471805599453f;

// How the prefill kernel finds the K/V row of key j
enum fa_pf_rows {
    FA_PF_DENSE    = 0, // row j of the sequence's K/V
    FA_PF_LISTED   = 1, // row kv_rows[j] of the shared cache
    FA_PF_GATHERED = 2, // row j of the sequence's gathered copy, if kv_rows[j] is a valid row
};

// kernel-lint-scope: load16  # f16 mask cells: the last tile clamps the key index, so its lanes do not read consecutive cells
// kernel-lint-scope: load1  # one cache row index or key pair per lane; block loads of the query made the kernel longer at head sizes 96 and 256
template <int D, int KR>
static void fattn_dpas_prefill_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int NC  = D / 16;           // 16-dim chunks
    constexpr int NSG = fa_pf_nsg<D>();
    constexpr int WG  = NSG * 16;
    constexpr int TK  = fa_pf_tk<D>();
    constexpr int KG  = TK / 16;          // 16-key groups per tile
    constexpr int RWG = NSG * 8;          // rows per work-group
    static_assert(D % 32 == 0 && D <= 256, "unsupported head size");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_int8, 1> sK(sycl::range<1>(KG * NC * 16), cgh); // [chunk][key group][key]
        sycl::local_accessor<fa_dpas_int8, 1> sV(sycl::range<1>(KG * NC * 16), cgh); // [key group][chunk][dim]
        sycl::local_accessor<int, 1>          sFlag(sycl::range<1>(2), cgh);          // tile liveness
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * WG),
                                    sycl::range<3>(1, 1, WG));
        const sycl::uint3 G_fd    = init_fastdiv_values(p.G);
        const sycl::uint3 nqc_fd  = init_fastdiv_values(p.nqc);
        const sycl::uint3 ne33_fd = init_fastdiv_values(p.ne33);
        // kernel-lint: private  # the row maxima and sums are indexed by row
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid   = it.get_local_id(2);
            const int split = it.get_group(2);
            const int kvh   = it.get_group(1);
            const int seq   = fastdiv((uint32_t) it.get_group(0), nqc_fd);
            const int r0    = ((int) it.get_group(0) - seq * p.nqc) * RWG; // first row of the work-group
            const int G     = p.G;
            const int R     = p.ne01 * G;                       // rows of this (sequence, KV head)
            auto      sg    = it.get_sub_group();
            const int w     = sg.get_group_linear_id(); // uniform: row bookkeeping stays scalar
            const int lane  = sg.get_local_linear_id();

            const int    k_begin = split * p.chunk;
            const int    k_end   = sycl::min(k_begin + p.chunk, p.ne11);
            const char * Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
            const char * Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
            const char * mbase   = p.mask ? p.mask + fastmodulo((uint32_t) seq, ne33_fd) * p.nb33 : nullptr;
            [[maybe_unused]] const int32_t * rows = KR ? p.kv_rows + (int64_t) seq * p.ne11 : nullptr;

            // the K/V row of key j, or -1 for padding and listed rows outside the cache
            auto kv_row = [&](int j) -> int {
                if (j >= k_end) {
                    return -1;
                }
                if constexpr (KR != FA_PF_DENSE) {
                    const int r = rows[j];
                    return r >= 0 && r < p.n_cells ? (KR == FA_PF_LISTED ? r : j) : -1;
                } else {
                    return j;
                }
            };

            if (tid == 0) {
                sFlag[0] = 0;
                sFlag[1] = 0;
            }

            // Reuse the scaled f16 query across all key tiles.
            const int rs = r0 + w * 8;
            fa_dpas_short8 q[NC];
#pragma unroll
            for (int x = 0; x < NC; ++x) {
                fa_dpas_short8 qa;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = sycl::min(rs + m, R - 1);
                    const int h = kvh * G + (int) fastmodulo((uint32_t) r, G_fd);
                    const float * row = (const float *) (p.Q + seq * p.nb03 + (int) fastdiv((uint32_t) r, G_fd) * p.nb01 + h * p.nb02);
                    qa[m] = sycl::bit_cast<short>(sycl::half(row[x * 16 + lane] * p.scale));
                }
                q[x] = qa;
            }

            fa_dpas_float8 m_run;
            fa_dpas_float8 l_run;
            fa_dpas_float8 o[NC];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int rg = rs + m;
                // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
                const bool sink = p.sinks && split == 0 && rg < R;
                m_run[m] = sink ? p.sinks[kvh * G + (int) fastmodulo((uint32_t) rg, G_fd)] * FA_PF_LOG2E : FA_DPAS_MINF;
                l_run[m] = (sink && lane == 0) ? 1.0f : 0.0f;
            }
#pragma unroll
            for (int x = 0; x < NC; ++x) {
                o[x] = 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);

            // Each lane packs one key. Zero padding before DPAS, including invalid row-list entries.
            auto stage = [&](int t0) {
                for (int item = w; item < KG * NC; item += NSG) {
                    const int jr = kv_row(t0 + item / NC * 16 + lane);
                    const int x  = item % NC * 16;
                    const int r  = sycl::max(jr, 0);
                    fa_dpas_int8 k, v;
                    memcpy(&k, (const sycl::half *) (Kh + r * p.nb11) + x, sizeof(k));
                    memcpy(&v, (const sycl::half *) (Vh + r * p.nb21) + x, sizeof(v));
                    if (jr < 0) {
                        k = 0;
                        v = 0;
                    }
                    sK[((item % NC) * KG + item / NC) * 16 + lane] = k;
                    auto * sv = (short *) &sV[item * 16];
                    const auto vh = sycl::bit_cast<sycl::short16>(v);
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        sv[d * 16 + lane] = vh[d];
                    }
                }
            };

            // A full group of eight heads of the same token needs only one mask load per key.
            const bool same_token = rs + 7 < R && fastdiv((uint32_t) rs, G_fd) == fastdiv((uint32_t) (rs + 7), G_fd);
            const sycl::half * masks[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                masks[m] = mbase ? (const sycl::half *) (mbase + fastdiv((uint32_t) sycl::min(rs + m, R - 1), G_fd) * p.nb31) : nullptr;
            }
            fa_dpas_float8 s[KG];
            auto load_mask = [&](int t0) -> bool {
                bool live = false;
#pragma unroll
                for (int kg = 0; kg < KG; ++kg) {
                    const int  j  = t0 + kg * 16 + lane;
                    const bool jv = kv_row(j) >= 0;
                    const int  jc = sycl::min(j, p.ne11 - 1);
                    if (same_token) {
                        const float v = mbase ? (float) masks[0][jc] * FA_PF_LOG2E : 0.0f;
                        s[kg] = jv ? v : -INFINITY;
                        live |= jv && v != -INFINITY;
                    } else {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const float v = mbase ? (float) masks[m][jc] * FA_PF_LOG2E : 0.0f;
                            const float sv = jv && rs + m < R ? v : -INFINITY;
                            s[kg][m] = sv;
                            live |= sv != -INFINITY;
                        }
                    }
                }
                return live;
            };

            // Sub-groups share a flag per tile parity to skip staging fully masked tiles.
            bool live_next = k_begin < k_end && sycl::any_of_group(sg, load_mask(k_begin));
            auto mark_live = [&](int slot) {
                if (live_next && lane == 0) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sFlag[slot]).store(1);
                }
            };
            mark_live(0);
            it.barrier(sycl::access::fence_space::local_space);

            int par = 0;
            for (int t0 = k_begin; t0 < k_end; t0 += TK, par ^= 1) {
                const bool live    = live_next;
                const bool more    = t0 + TK < k_end;
                const bool wg_live = sFlag[par] != 0;

                if (wg_live) {
                    stage(t0);
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
                    sFlag[par] = 0; // read by every thread before the barrier above; set again for the tile after next
                }

                if (live) {
                    fa_dpas_short8 pa[KG];
                    // Reuse each Q fragment across independent score accumulators. Limit live registers at D=256.
#pragma unroll (D == 256 ? 1 : NC)
                    for (int c = 0; c < NC; ++c) {
#pragma unroll
                        for (int kg = 0; kg < KG; ++kg) {
                            const fa_dpas_int8 kb = sK[(c * KG + kg) * 16 + lane];
                            fa_dpas_f16(q[c], kb, s[kg]);
                        }
                    }

                    // online softmax: row max over the lanes, P, per-lane row sums, rescale O
                    fa_dpas_float8 mx = s[0];
#pragma unroll
                    for (int kg = 1; kg < KG; ++kg) {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            mx[m] = sycl::fmax(mx[m], s[kg][m]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        mx[m] = sycl::reduce_over_group(sg, mx[m], sycl::maximum<float>());
                        if (mx[m] > m_run[m]) {
                            const float alpha = sycl::native::exp2(m_run[m] - mx[m]);
                            m_run[m] = mx[m];
                            l_run[m] *= alpha;
#pragma unroll
                            for (int x = 0; x < NC; ++x) {
                                o[x][m] *= alpha;
                            }
                        }
                    }
                    fa_dpas_float8 ls = 0.0f;
#pragma unroll
                    for (int kg = 0; kg < KG; ++kg) {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const float pv = sycl::native::exp2(s[kg][m] - m_run[m]);
                            ls[m] += pv;
                            pa[kg][m] = sycl::bit_cast<short>(sycl::half(pv));
                        }
                    }
                    l_run += ls;

                    // Interleave the independent output accumulators for each P fragment.
#pragma unroll 1
                    for (int kg = 0; kg < KG; ++kg) {
#pragma unroll
                        for (int x = 0; x < NC; ++x) {
                            const fa_dpas_int8 vb = sV[(kg * NC + x) * 16 + lane];
                            fa_dpas_f16(pa[kg], vb, o[x]);
                        }
                    }
                }
                live_next = more && sycl::any_of_group(sg, load_mask(t0 + TK));
                mark_live(par ^ 1);
                it.barrier(sycl::access::fence_space::local_space);
            }

            // row sums over the lanes, then write O (lane = dim)
#pragma unroll
            for (int sh = 8; sh > 0; sh /= 2) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    l_run[m] += sycl::permute_group_by_xor(sg, l_run[m], sh);
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int rg = rs + m;
                if (rg >= R) {
                    continue;
                }
                const int64_t jdu = ((int64_t) seq * p.ne01 + (int) fastdiv((uint32_t) rg, G_fd)) * p.ne02 + kvh * G + (int) fastmodulo((uint32_t) rg, G_fd);
                const float   l   = l_run[m];
#pragma unroll
                for (int x = 0; x < NC; ++x) {
                    const int d = x * 16 + lane;
                    if (p.nsplit == 1) {
                        p.dst[jdu * D + d] = l > 0.0f ? o[x][m] / l : 0.0f;
                    } else {
                        p.parts[(jdu * p.nsplit + split) * D + d] = o[x][m];
                    }
                }
                if (p.nsplit > 1 && lane == 0) {
                    // The shared split combiner expects natural log units.
                    p.meta[jdu * p.nsplit + split] = sycl::float2(m_run[m] * FA_PF_LN2, l);
                }
            }
        };
        cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern);
    });
}

// Dequantize the listed rows of a q4_0 / q4_1 / q8_0 cache to f16 as [D, n_kv, n_head, n_slices].
// Rows outside the cache and padding become zeros.
// kernel-lint-scope: load1  # one row index, code word or factor pair per lane, the cache row is data dependent
// kernel-lint-scope: load16  # codes and factors of a block of 18, 20 or 34 bytes, 2-byte aligned
template <ggml_type KT>
static void fattn_dpas_gather_f16(const ggml_tensor * src, sycl::half * dst, const int32_t * rows, const int64_t n_kv,
                                  const int64_t n_slices, dpct::queue_ptr stream) {
    const int64_t n_head  = src->ne[2];
    const int64_t n_cells = src->ne[1];
    const int     nblk    = src->ne[0] / 32;
    const size_t  nb1     = src->nb[1];
    const size_t  nb2     = src->nb[2];
    const char *  data    = (const char *) src->data;

    const sycl::uint3 n_head_fd = init_fastdiv_values(n_head);
    stream->parallel_for(sycl::range<3>((size_t) (n_slices * n_head), (size_t) n_kv, (size_t) nblk), [=](sycl::id<3> id) {
        const uint32_t sh   = id[0];
        const uint32_t s    = fastdiv(sh, n_head_fd);
        const int64_t  slot = id[1];
        const int      b    = id[2];
        const int32_t  r    = rows[s * n_kv + slot];

        sycl::vec<sycl::half, 16> lo(0.0f), hi(0.0f);
        if (r >= 0 && r < n_cells) {
            const char * blk = data + (size_t) r * nb1 + (size_t) (sh - s * (uint32_t) n_head) * nb2;
            if constexpr (KT == GGML_TYPE_Q8_0) {
                const block_q8_0 * x = (const block_q8_0 *) blk + b;
                const float        d = x->d;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    lo[i] = d * x->qs[i];
                    // kernel-lint: load8  # codes of a block that is 2-byte aligned
                    hi[i] = d * x->qs[i + 16];
                }
            } else if constexpr (KT == GGML_TYPE_Q4_1) {
                const block_q4_1 * x = (const block_q4_1 *) blk + b;
                const float        d = x->dm[0];
                const float        m = x->dm[1];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    lo[i] = d * (x->qs[i] & 0xF) + m;
                    hi[i] = d * (x->qs[i] >> 4) + m;
                }
            } else {
                const block_q4_0 * x = (const block_q4_0 *) blk + b;
                const float        d = x->d;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    lo[i] = d * ((x->qs[i] & 0xF) - 8);
                    hi[i] = d * ((x->qs[i] >> 4) - 8);
                }
            }
        }
        auto * out = (sycl::vec<sycl::half, 16> *) (dst + ((sh * n_kv + slot) * nblk + b) * 32);
        out[0] = lo;
        out[1] = hi;
    });
}

template <int D>
static void fattn_dpas_prefill_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    constexpr int RWG = fa_pf_nsg<D>() * 8;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const int ne01 = Q->ne[1];
    const int ne11 = kv_rows ? kv_rows->ne[0] : K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q       = (const char *) Q->data;
    p.mask    = mask ? (const char *) mask->data : nullptr;
    p.sinks   = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    p.dst     = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.scale  *= FA_PF_LOG2E;
    p.G       = Q->ne[2] / K->ne[2];
    p.nq      = 0;
    p.nqc     = (ne01 * p.G + RWG - 1) / RWG;
    p.ne01    = ne01;
    p.ne02    = Q->ne[2];
    p.ne11    = ne11;
    p.n_cells = K->ne[1];
    p.ne33    = mask ? mask->ne[3] : 1;
    p.nb01    = Q->nb[1];
    p.nb02    = Q->nb[2];
    p.nb03    = Q->nb[3];
    p.nb31    = mask ? mask->nb[1] : 0;
    p.nb33    = mask ? mask->nb[3] : 0;

    // Split the keys when the row chunks cannot fill one wave.
    const int wave     = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    constexpr int TK   = fa_pf_tk<D>();
    const int ntiles   = (ne11 + TK - 1) / TK;
    const int blocks   = nkvh * ne03 * p.nqc;
    int nsplit = std::max(1, std::min(wave / blocks, ntiles));
    if (blocks >= wave) {
        // An Xe2 core holds 32 sub-groups at 256 GRF, so a partial last wave leaves cores idle.
        // Split the keys to fill it while every split keeps enough tiles to pay for the combine.
        constexpr int min_tiles = 32;
        const int     resident  = wave * (32 / fa_pf_nsg<D>());
        double        best      = 0.0;
        for (int s = 1; s <= 8 && (s == 1 || ntiles / s >= min_tiles); ++s) {
            const int    n   = blocks * s;
            const double eff = (double) n / (double) (((n + resident - 1) / resident) * resident);
            if (eff > best + 0.02) {
                best   = eff;
                nsplit = s;
            }
        }
    }
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nelements(dst));
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();

    // Use the TILE scratch once per call. A contiguous allocation can still have interleaved heads.
    const auto extra = K->type == GGML_TYPE_F16 ? ggml_sycl_fattn_extra{} : ggml_sycl_fattn_get_extra(dst);
    auto prepare = [&](const ggml_tensor * src, uintptr_t buffer, int64_t & nb1, int64_t & nb2, int64_t & nb3) -> const char * {
        if (src->type == GGML_TYPE_F16) {
            nb1 = src->nb[1];
            nb2 = src->nb[2];
            nb3 = src->nb[3];
            return (const char *) src->data;
        }

        GGML_ASSERT(buffer);
        auto * out = (sycl::half *) buffer;
        const size_t ts = ggml_type_size(src->type);
        if (ggml_is_contiguously_allocated(src)) {
            ggml_get_to_fp16_sycl(src->type, dst)(src->data, out, ggml_nelements(src), stream);
            const size_t block = ggml_blck_size(src->type) * sizeof(sycl::half);
            nb1 = src->nb[1] / ts * block;
            nb2 = src->nb[2] / ts * block;
            nb3 = src->nb[3] / ts * block;
        } else {
            ggml_get_to_fp16_nc_sycl(src->type)(src->data, out, D, src->ne[1], src->ne[2], src->ne[3],
                                                 src->nb[1] / ts, src->nb[2] / ts, src->nb[3] / ts, stream);
            nb1 = D * sizeof(sycl::half);
            nb2 = src->ne[1] * nb1;
            nb3 = src->ne[2] * nb2;
        }
        return (const char *) out;
    };
    // With row lists, convert only the listed rows when they are fewer than the cache rows.
    // The gathered copy then fits in the scratch reserved for the whole cache.
    const int64_t n_slices = kv_rows ? kv_rows->ne[1] : 0;
    const bool    gather   = kv_rows && K->type != GGML_TYPE_F16 && (int64_t) ne11 * n_slices < K->ne[1];
    auto gather_rows = [&](const ggml_tensor * src, uintptr_t buffer, int64_t & nb1, int64_t & nb2, int64_t & nb3) -> const char * {
        GGML_ASSERT(buffer);
        auto * out = (sycl::half *) buffer;
        if (src->type == GGML_TYPE_Q8_0) {
            fattn_dpas_gather_f16<GGML_TYPE_Q8_0>(src, out, p.kv_rows, ne11, n_slices, stream);
        } else if (src->type == GGML_TYPE_Q4_1) {
            fattn_dpas_gather_f16<GGML_TYPE_Q4_1>(src, out, p.kv_rows, ne11, n_slices, stream);
        } else {
            GGML_ASSERT(src->type == GGML_TYPE_Q4_0);
            fattn_dpas_gather_f16<GGML_TYPE_Q4_0>(src, out, p.kv_rows, ne11, n_slices, stream);
        }
        nb1 = D * sizeof(sycl::half);
        nb2 = ne11 * nb1;
        nb3 = src->ne[2] * nb2;
        return (const char *) out;
    };

    p.K = gather ? gather_rows(K, extra.K_buffer_ptr, p.nb11, p.nb12, p.nb13)
                 : prepare(K, extra.K_buffer_ptr, p.nb11, p.nb12, p.nb13);
    if (V->data == K->data && ggml_are_same_stride(K, V)) {
        p.V    = p.K;
        p.nb21 = p.nb11;
        p.nb22 = p.nb12;
        p.nb23 = p.nb13;
    } else {
        p.V = gather ? gather_rows(V, extra.V_buffer_ptr, p.nb21, p.nb22, p.nb23)
                     : prepare(V, extra.V_buffer_ptr, p.nb21, p.nb22, p.nb23);
    }

    if (gather) {
        fattn_dpas_prefill_kernel<D, FA_PF_GATHERED>(p, nkvh, ne03, stream);
    } else if (kv_rows) {
        p.nb13 = p.nb23 = 0;
        fattn_dpas_prefill_kernel<D, FA_PF_LISTED>(p, nkvh, ne03, stream);
    } else {
        fattn_dpas_prefill_kernel<D, FA_PF_DENSE>(p, nkvh, ne03, stream);
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

template <ggml_type KT> static void fattn_dpas_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int D    = K->ne[0];
    const int G    = Q->ne[2] / K->ne[2];
    const int ne01 = Q->ne[1];

    bool aligned16 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned16 = aligned16 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0 &&
                    (uintptr_t) t->data % 16 == 0;
    }

    // single token decode: staged K/V tiles are faster at long context.
    // GGML_SYCL_FA_DPAS_Q8_0_RETILE=1 re-tiles the Q8_0 arm: the staged tile halves to ~17.7 KB SLM
    // (64 keys per tile), doubling work-group co-residency -- measured +9.8-10.5% tg128 at 128k
    // context on 27B models. 0 (default) keeps 128-key tiles.
    const bool retile = g_ggml_sycl_fa_dpas_q8_0_retile;
    if (KT == GGML_TYPE_Q8_0 && D == 256 && ne01 == 1 && G <= 16 && retile && aligned16) {
        fattn_dpas_case<256, 1, 4, 1, 1, KT>(ctx, dst);
        return;
    }
    if (D == 256 && ne01 == 1 && G <= 16 && aligned16) {
        fattn_dpas_case<256, 1, 8, 1, 1, KT>(ctx, dst);
        return;
    }
    const bool rows16 = ne01 * G <= 16;
    // 256-key tiles for one row tile; 128 at head size 512 so S and the Q copy stay in SLM for the planned waves
#define FATTN_DPAS_D(D_, KG16_)                                                                        \
    case D_:                                                                                           \
        if (rows16) {                                                                                  \
            fattn_dpas_case<D_, 1, KG16_, 1, 0, KT>(ctx, dst);                                     \
        } else {                                                                                       \
            fattn_dpas_case<D_, 2, 8, 2, 0, KT>(ctx, dst);                                         \
        }                                                                                              \
        break;
    // q8_0 at head size 128: its 136-byte rows gather poorly per lane, stage them in SLM by coalesced dword loads
    bool aligned4 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned4 = aligned4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0 && (uintptr_t) t->data % 4 == 0;
    }
    if (KT == GGML_TYPE_Q8_0 && D == 128 && aligned4) {
        if (rows16) {
            fattn_dpas_case<128, 1, 16, 1, 2, KT, true>(ctx, dst);
        } else {
            fattn_dpas_case<128, 2, 8, 2, 2, KT>(ctx, dst);
        }
        return;
    }
    switch (D) {
        FATTN_DPAS_D( 64, 16)
        FATTN_DPAS_D( 96, 16)
        FATTN_DPAS_D(128, 16)
        FATTN_DPAS_D(256, 16)
        FATTN_DPAS_D(512, 8)
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
#undef FATTN_DPAS_D
}

// F16-KV arm: multi-query batches (2..31) at all DPAS head sizes, single-token D=128 decode, plus experimental
// single-token D=256 decode (GGML_SYCL_FA_DPAS_F16_KV=1). supported() guarantees 16-byte alignment of K/V rows.
static void fattn_dpas_dispatch_f16(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];

    const int  D      = K->ne[0];
    const int  G      = Q->ne[2] / K->ne[2];
    const int  ne01   = Q->ne[1];
    const bool rows16 = ne01 * G <= 16;

    switch (D) {
        case 64:
            if (rows16) {
                fattn_dpas_case<64, 1, 8, 1, 1, GGML_TYPE_F16>(ctx, dst);
            } else {
                fattn_dpas_case<64, 2, 8, 2, 1, GGML_TYPE_F16>(ctx, dst);
            }
            break;
        case 96:
            if (rows16) {
                fattn_dpas_case<96, 1, 8, 1, 1, GGML_TYPE_F16>(ctx, dst);
            } else {
                fattn_dpas_case<96, 2, 8, 2, 1, GGML_TYPE_F16>(ctx, dst);
            }
            break;
        case 128:
            if (ne01 == 1) {
                fattn_dpas_case<128, 1, 1, 1, 0, GGML_TYPE_F16, false, true>(ctx, dst);
            } else if (rows16) {
                fattn_dpas_case<128, 1, 8, 1, 1, GGML_TYPE_F16>(ctx, dst);
            } else {
                fattn_dpas_case<128, 2, 4, 1, 1, GGML_TYPE_F16>(ctx, dst);
            }
            break;
        case 256:
            // 16-row shapes: staged 64-key tiles; 32-row shapes: unstaged 128-key tiles
            if (rows16) {
                fattn_dpas_case<256, 1, 4, 1, 1, GGML_TYPE_F16>(ctx, dst);
            } else {
                fattn_dpas_case<256, 2, 8, 2, 0, GGML_TYPE_F16>(ctx, dst);
            }
            break;
        case 512:
            if (rows16) {
                fattn_dpas_case<512, 1, 8, 1, 0, GGML_TYPE_F16>(ctx, dst);
            } else {
                fattn_dpas_case<512, 2, 8, 2, 0, GGML_TYPE_F16>(ctx, dst);
            }
            break;
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
}

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[1] > FA_DPAS_MAX_Q) {
        const int D = dst->src[1]->ne[0];
        switch (D) {
            case  64: fattn_dpas_prefill_case< 64>(ctx, dst); return;
            case  96: fattn_dpas_prefill_case< 96>(ctx, dst); return;
            case 128: fattn_dpas_prefill_case<128>(ctx, dst); return;
            case 256: fattn_dpas_prefill_case<256>(ctx, dst); return;
            default: GGML_ABORT("fattn-dpas: unsupported prefill head size %d", D);
        }
    }

    switch (dst->src[1]->type) {
        case GGML_TYPE_Q8_0: fattn_dpas_dispatch<GGML_TYPE_Q8_0>(ctx, dst); return;
        case GGML_TYPE_Q4_0: fattn_dpas_dispatch<GGML_TYPE_Q4_0>(ctx, dst); return;
        case GGML_TYPE_Q4_1: fattn_dpas_dispatch<GGML_TYPE_Q4_1>(ctx, dst); return;
        case GGML_TYPE_F16: fattn_dpas_dispatch_f16(ctx, dst); return;
        default: GGML_ABORT("fattn-dpas: unsupported K/V type %s", ggml_type_name(dst->src[1]->type));
    }
}

#else

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-dpas: not built for this target");
}

#endif // GGML_SYCL_FA_DPAS_BUILD
