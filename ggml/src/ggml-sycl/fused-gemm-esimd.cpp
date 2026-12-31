// Slow GPU operations that stay in this file (lint/kernel-lint.py):
// Rows of a tile are a stride apart, so every field is one gather over the rows, and grids are looked up at data dependent
// indices; see grouped-gemm-core.hpp.

#include "fused-gemm-esimd.hpp"

// This file is compiled twice: as itself, it instantiates the Xe-HPG kernels (dpas 8 wide), and
// fused-gemm-esimd-xe2.cpp includes it with GGML_SYCL_GROUPED_GEMM_ESIMD_NW 16 for the Xe2 / Xe-HPC
// ones. Two translation units are two JIT device images, so a device only builds the image of its own
// dpas width. DG2 has no 2D block loads, and IGC (2.40.13) crashes instead of rejecting the 2 KB ones
// of the 16-wide f16/bf16 kernels when it builds them for acm-g10; and each device's first MoE prefill
// compiles half the kernels.
#ifndef GGML_SYCL_GROUPED_GEMM_ESIMD_NW
#    define GGML_SYCL_GROUPED_GEMM_ESIMD_NW 8
#endif
static_assert(GGML_SYCL_GROUPED_GEMM_ESIMD_NW == 8 || GGML_SYCL_GROUPED_GEMM_ESIMD_NW == 16,
              "the dpas widths of Xe-HPG and of Xe2 / Xe-HPC");

#include <sycl/ext/intel/esimd.hpp>

#include "esimd.hpp"
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "xmx-compat.hpp"
#include "grouped-gemm-core.hpp"
#include "vecdotq.hpp"

// One thread owns MR rows of one expert's weight and one BN-wide tile of the schedule, over the
// whole K. Per k step (32 values) it loads the rows' stored bits, dequantizes them in registers to
// the f16 A operand of dpas (RC = 8 rows x 16 k, row major) and multiplies it with the packed B,
// which is already the dpas VNNI operand: [K/2][Npad][2] halves, NW columns a dpas.
//
// The joint_matrix kernel dequantizes into SLM and reads it back in the same sub-group, which is
// staging, not sharing; dpas takes registers, so that round trip and its barriers are gone here.
// Its K split over GGML_SYCL_GROUPED_GEMM_KSPLIT sub-groups is reproduced as sequential K ranges summed in
// the same ascending order as its tile_c reduction, and every format below rounds A exactly as its
// joint_matrix A stage does, so the output is the same bits.
//
// A weight format is a grouped_gemm_esimd_a<block, MR> with: raw, the stored bits of the MR rows for one k
// step; load(), which fetches them from the expert's slice in either layout (grouped_gemm_esimd::slice); and
// decode(), the f16 A of one row group.
// It reads the same fields as the joint_matrix A stage of its format.

namespace grouped_gemm_esimd {
using namespace sycl::ext::intel::esimd;
namespace xmx = ggml_sycl_xmx::esimd;

// f16 of the f32 product code * scale, each row's scale over its 16 values of a k half: the
// expression the joint_matrix stages evaluate before E::make rounds it
ESIMD_INLINE simd<sycl::half, GROUPED_GEMM_RC * 16> scale_half(simd<float, GROUPED_GEMM_RC * 16> v,
                                                               simd<float, GROUPED_GEMM_RC>      d) {
    v *= d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    return v;
}

// The int8 values of the codes in packed dwords, low nibbles to lo and high nibbles to hi, byte i from byte i, by bit
// logic: a gather per byte from a table in SLM cost the iq4_xs gate/up kernel 25%
struct codebook_iq4nl {
    template <int N> static ESIMD_INLINE void codes(simd<uint32_t, N> q, simd<uint32_t, N> & lo, simd<uint32_t, N> & hi) {
        iq4nl_codes_to_int8(q, lo, hi);
    }
};

struct codebook_mxfp4 {
    template <int N> static ESIMD_INLINE void codes(simd<uint32_t, N> q, simd<uint32_t, N> & lo, simd<uint32_t, N> & hi) {
        lo = mxfp4_codes_to_int8<simd<uint32_t, N>>(q & 0x0f0f0f0fu);
        hi = mxfp4_codes_to_int8<simd<uint32_t, N>>((q >> 4) & 0x0f0f0f0fu);
    }
};

// 16 packed bytes a row; byte j holds k = j in its low and k = 16 + j in its high nibble (the order
// of fg_decode_iq4_xs and of the iq4_nl stage). The low halves are k half 0, the high halves k half 1,
// each [row][16].
template <typename T, typename CB>
ESIMD_INLINE simd<T, GROUPED_GEMM_RC * GROUPED_GEMM_QK> pair_codes(simd<uint32_t, GROUPED_GEMM_RC * 4> q) {
    simd<uint32_t, GROUPED_GEMM_RC * 4> lo, hi;
    CB::codes(q, lo, hi);
    simd<T, GROUPED_GEMM_RC * GROUPED_GEMM_QK> v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0)                    = lo.template bit_cast_view<int8_t>();
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) = hi.template bit_cast_view<int8_t>();
    return v;
}
// A 2D surface: rows `pitch` bytes apart, 16-byte aligned and at least 64 bytes
constexpr bool surface_ok(const int pitch) {
    return pitch % 16 == 0 && pitch >= 64;
}

// byte i of each lane's dword, i a runtime index: a shift by a scalar, not a register pick
template <int MR> ESIMD_INLINE simd<uint32_t, MR> byte_of(simd<uint32_t, MR> w, const int i) {
    return (w >> (8 * i)) & 0xffu;
}

// one of four per-lane dwords by a runtime index, as uniform branches rather than a register pick
template <int MR> ESIMD_INLINE simd<uint32_t, MR> dword_of(simd<uint32_t, MR> * w, const int i) {
    simd<uint32_t, MR> r = w[0];
    if (i == 1) {
        r = w[1];
    } else if (i == 2) {
        r = w[2];
    } else if (i == 3) {
        r = w[3];
    }
    return r;
}

// a row group's 32 k-ordered code bytes a row as f32, in [k half][row][16 k]
ESIMD_INLINE simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> byte_codes(simd<uint32_t, GROUPED_GEMM_RC * 8> q) {
    auto bm = q.template bit_cast_view<uint8_t, GROUPED_GEMM_RC, GROUPED_GEMM_QK>();
    simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0) = bm.template select<GROUPED_GEMM_RC, 1, 16, 1>(0, 0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
        bm.template select<GROUPED_GEMM_RC, 1, 16, 1>(0, 16);
    return v;
}

// f16 of d * code - m in f32, each row's d and m over its 16 values of a k half: the expression of
// the K-quant stages with a min
ESIMD_INLINE simd<sycl::half, GROUPED_GEMM_RC * 16> scale_min_half(simd<float, GROUPED_GEMM_RC * 16> v,
                                                                   simd<float, GROUPED_GEMM_RC>      d,
                                                                   simd<float, GROUPED_GEMM_RC>      m) {
    v = v * d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0) -
        m.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    return v;
}

// the two k halves of a row group from codes in [k half][row][16 k], times one (d, m) per row and half
ESIMD_INLINE a_halves codes_dm(simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c,
                               simd<float, GROUPED_GEMM_RC>                   d0,
                               simd<float, GROUPED_GEMM_RC>                   m0,
                               simd<float, GROUPED_GEMM_RC>                   d1,
                               simd<float, GROUPED_GEMM_RC>                   m1) {
    a_halves v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0) =
        scale_min_half(c.template select<GROUPED_GEMM_RC * 16, 1>(0), d0, m0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
        scale_min_half(c.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16), d1, m1);
    return v;
}

// the two k halves of a row group, the code bytes times one (d, m) per row and half
ESIMD_INLINE a_halves halves_dm(simd<uint32_t, GROUPED_GEMM_RC * 8> q,
                                simd<float, GROUPED_GEMM_RC>        d0,
                                simd<float, GROUPED_GEMM_RC>        m0,
                                simd<float, GROUPED_GEMM_RC>        d1,
                                simd<float, GROUPED_GEMM_RC>        m1,
                                const float                         bias = 0.0f) {
    simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c = byte_codes(q);
    if (bias != 0.0f) {
        c -= bias;
    }
    return codes_dm(c, d0, m0, d1, m1);
}

// integer codes in [k half][row][16 k] times one d per row. Codes of at most 13 significant bits times the 11 of d are
// exact in f32, so the one correctly rounded half multiply is the stage's f32 product rounded
ESIMD_INLINE a_halves codes_d(a_halves v, simd<sycl::half, GROUPED_GEMM_RC> d) {
    simd<sycl::half, GROUPED_GEMM_RC * 16> dr = d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(0) *= dr;
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) *= dr;
    return v;
}

// 16 bytes a row, byte j holding k = j in its low and k = 16 + j in its high nibble: the codes in
// [k half][row][16 k]
ESIMD_INLINE simd<uint16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> nibble_codes(simd<uint32_t, GROUPED_GEMM_RC * 4> q) {
    simd<uint16_t, GROUPED_GEMM_RC * 16>              b = q.template bit_cast_view<uint8_t>();
    simd<uint16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c;
    c.template select<GROUPED_GEMM_RC * 16, 1>(0)                    = b & uint16_t(0xf);
    c.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) = b >> uint16_t(4);
    return c;
}

// bit k of each row's dword as one code bit per value, shifted to bit `pos`, in [k half][row][16 k]
ESIMD_INLINE simd<uint16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> bit_codes(simd<uint32_t, GROUPED_GEMM_RC> w, const int pos) {
    const simd<uint16_t, GROUPED_GEMM_RC * 16> k = simd<uint16_t, 16>(0, 1).template replicate<GROUPED_GEMM_RC>();
    simd<uint16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        // word h of a row's dword holds the bits of k half h
        simd<uint16_t, GROUPED_GEMM_RC>      wh = w.template bit_cast_view<uint16_t>().template select<GROUPED_GEMM_RC, 2>(h);
        simd<uint16_t, GROUPED_GEMM_RC * 16> wr = wh.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
        c.template select<GROUPED_GEMM_RC * 16, 1>(h * GROUPED_GEMM_RC * 16) = ((wr >> k) & uint16_t(1)) << uint16_t(pos);
    }
    return c;
}

// GGML_E8M0_TO_FP32_HALF of each byte
template <int N> ESIMD_INLINE simd<float, N> e8m0_half(simd<uint32_t, N> e) {
    simd<uint32_t, N> bits = e << 23;
    bits.merge(0x00400000u, e == 0);
    simd<float, N> f = bits.template bit_cast_view<float>();
    return f * 0.5f;
}

// ggml_sycl_ue4m3_to_fp32 of each byte (4 exponent bits with bias 7, 3 mantissa bits, 0x7f is 0; halved)
template <int N> ESIMD_INLINE simd<float, N> ue4m3(simd<uint32_t, N> x) {
    const simd<uint32_t, N> e  = (x >> 3) & 15u;
    const simd<uint32_t, N> m  = x & 7u;
    simd<uint32_t, N>       nb = ((e + 119u) << 23) | (m << 20);
    simd<float, N>          r  = nb.template bit_cast_view<float>();
    r.merge(simd<float, N>(m) * (1.0f / 1024.0f), e == 0);
    r.merge(0.0f, x == 0x7fu);
    return r;
}

// iq1_s / iq1_m: a row group's 4 grid dwords a row (iq1s_grid_gpu: 8 nibbles, entry il holding k = 8 il + b in
// the low and k = 8 il + 4 + b in the high nibble of byte b) plus each entry's delta, in [k half][row][16 k]
ESIMD_INLINE simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> iq1_codes(simd<uint32_t, GROUPED_GEMM_RC * 4> g32,
                                                                       simd<float, GROUPED_GEMM_RC * 4>    delta) {
    constexpr int                        RC = GROUPED_GEMM_RC;
    simd<uint32_t, RC * 16>              b  = g32.template bit_cast_view<uint8_t>();
    simd<float, RC * 16>                 lo = b & 0xfu;
    simd<float, RC * 16>                 hi = b >> 4;
    simd<float, RC * 16>                 dl = delta.template replicate_vs_w_hs<RC * 4, 1, 4, 0>(0);
    lo += dl;
    hi += dl;
    auto                                 lm = lo.template bit_cast_view<float, RC, 16>();
    auto                                 hm = hi.template bit_cast_view<float, RC, 16>();
    simd<float, RC * GROUPED_GEMM_QK>    c;
    auto                                 cm = c.template bit_cast_view<float, 2 * RC, 16>();
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        cm.template select<RC, 1, 4, 1>((il / 2) * RC, 8 * (il % 2))     = lm.template select<RC, 1, 4, 1>(0, 4 * il);
        cm.template select<RC, 1, 4, 1>((il / 2) * RC, 8 * (il % 2) + 4) = hm.template select<RC, 1, 4, 1>(0, 4 * il);
    }
    return c;
}

// one dword a sub-block and row of the sign bytes ksigns_iq2xs[7-bit field il] for il in [0, 4) of each row's
// fields: ksigns_iq2xs[i] is i with the parity of its 7 bits as bit 7
ESIMD_INLINE simd<uint32_t, GROUPED_GEMM_RC> ksigns(simd<uint32_t, GROUPED_GEMM_RC * 4> f7) {
    simd<uint32_t, GROUPED_GEMM_RC> sg = 0;
    auto                            fm = f7.template bit_cast_view<uint32_t, GROUPED_GEMM_RC, 4>();
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        simd<uint32_t, GROUPED_GEMM_RC> si = fm.template select<GROUPED_GEMM_RC, 1, 1, 1>(0, il);
        sg |= (si | ((cbit(si) & 1) << 7)) << (8 * il);
    }
    return sg;
}

// the grid dword offsets in SLM of 8-byte entries idx, two a row and entry: [row][2 x entry]
template <int E> ESIMD_INLINE simd<uint32_t, GROUPED_GEMM_RC * 2 * E> grid64_offsets(simd<uint32_t, GROUPED_GEMM_RC * E> idx) {
    return idx.template replicate_vs_w_hs<GROUPED_GEMM_RC * E, 1, 2, 0>(0) * 8u +
           simd<uint32_t, 2>(0, 4).template replicate<GROUPED_GEMM_RC * E>();
}

// a uint64 grid table into SLM, `n` entries
ESIMD_INLINE void grid64_to_slm(const uint64_t * grid, const int n) {
    for (int i = 0; i < 2 * n; i += 64) {
        slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>((const uint32_t *) grid + i));
    }
}

// f16 of codes * n * d for a row group's 32 codes a row, n0 for k < 16 and n1 above. codes * n stays within
// 2^11, exact in half, so only the product with d rounds: the bits of the f32 product rounded to half, at 32
// values an instruction instead of 16. The product is one of integers as fast math would reorder a half one.
ESIMD_INLINE a_halves codes_nd(simd<uint32_t, GROUPED_GEMM_RC * 8> codes,
                               simd<int16_t, GROUPED_GEMM_RC>      n0,
                               simd<int16_t, GROUPED_GEMM_RC>      n1,
                               simd<sycl::half, GROUPED_GEMM_RC>   d) {
    auto     cm = codes.template bit_cast_view<int8_t, GROUPED_GEMM_RC, GROUPED_GEMM_QK>();
    a_halves v;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        simd<int16_t, GROUPED_GEMM_RC>      n = h == 0 ? n0 : n1;
        simd<int16_t, GROUPED_GEMM_RC * 16> c = cm.template select<GROUPED_GEMM_RC, 1, 16, 1>(0, 16 * h);
        c *= n.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
        simd<sycl::half, GROUPED_GEMM_RC * 16> vh = c;
        vh *= d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
        v.template select<GROUPED_GEMM_RC * 16, 1>(h * GROUPED_GEMM_RC * 16) = vh;
    }
    return v;
}

// a row group's 32 values from grid dwords (byte b of entry e is k = 4e + b, never 0) and a sign dword per row
// (bit k negates k), times n * d (codes_nd)
ESIMD_INLINE a_halves grid_signed(simd<uint32_t, GROUPED_GEMM_RC * 8> ge,
                                  simd<uint32_t, GROUPED_GEMM_RC>     signs,
                                  simd<int16_t, GROUPED_GEMM_RC>      n0,
                                  simd<int16_t, GROUPED_GEMM_RC>      n1,
                                  simd<sycl::half, GROUPED_GEMM_RC>   d) {
    simd<uint32_t, GROUPED_GEMM_RC * 8> sh(0, 1);
    sh = (sh & 7) * 4;
    // the 4 sign bits of each entry, spread to bit 0 of its 4 bytes; ~x + 1 of a byte that is not 0 carries nowhere
    simd<uint32_t, GROUPED_GEMM_RC * 8> sg = signs.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 8, 0>(0);
    sg                                     = (((sg >> sh) & 15u) * 0x00204081u) & 0x01010101u;
    ge                                     = (ge ^ ((sg << 8) - sg)) + sg;
    return codes_nd(ge, n0, n1, d);
}

// f(kb, j) for the k steps of bpr stored blocks of KPB steps. SPELLED: the steps of a block are separate code
// with a constant j, which a format needs that picks registers by j; otherwise a loop.
template <int KPB, bool SPELLED, typename Fn> static ESIMD_INLINE void for_k_steps(const int bpr, const Fn & f) {
    if constexpr (SPELLED && KPB > 1) {
        for (int ib = 0; ib < bpr; ++ib) {
            auto step = [&](auto jc) SYCL_ESIMD_FUNCTION { f(ib * KPB + decltype(jc)::value, (int) decltype(jc)::value); };
            static_for<0, KPB>::run(step);
        }
    } else {
        for (int kb = 0; kb < bpr * KPB; ++kb) {
            f(kb, kb % KPB);
        }
    }
}

// What a weight format leaves out: no SLM table, no per-block metadata (sb_t, load_sb), A decoded a row
// group at a time, and a canonical and a reorder layout that differ (plain: the same bytes, one field
// over the whole block, so either is a 2D surface). bytes: the size of the format's block.
template <typename block_q_t> struct format {
    using L                                           = ggml_sycl_layout<block_q_t>;
    template <int F> static constexpr field fld       = field_of<block_q_t, F>();  // field F of the layout table
    static constexpr bool supported = true;
    static constexpr bool whole     = false;
    static constexpr bool plain     = false;
    static constexpr int  bytes     = sizeof(block_q_t);
    static constexpr int  slm_bytes = 0;
    static constexpr float scale    = 1.0f;  // a constant factor of every value, applied to the finished sums
    static constexpr bool rows16    = false;  // the grouped kernel is faster with 16 rows a thread on Xe2
    static constexpr int  glu_rows  = 16;     // rows a thread of the gate/up kernel on Xe2, 0: two GEMMs are faster
    static constexpr bool glu_aos   = false;  // the gate/up kernel gains on the canonical layout too
    static constexpr bool spelled   = true;   // the grouped kernels spell out a block's k steps (for_k_steps)
    static constexpr bool dense_keep = true;  // the dense kernel has the registers for kept_rows
    static ESIMD_INLINE void init_slm() {}
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
};
}  // namespace grouped_gemm_esimd

template <typename block_q_t, int MR = GROUPED_GEMM_MR> struct grouped_gemm_esimd_a {
    static constexpr bool supported = false;
};

// [qs 32][d], one block a k step
template <int MR> struct grouped_gemm_esimd_a<block_q8_0, MR> : grouped_gemm_esimd::format<block_q8_0> {
    static constexpr int  qk        = QK8_0;
    static constexpr bool whole     = true;  // decode_all() for the whole tile
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<uint16_t, MR>     d;
    };

    static constexpr grouped_gemm_esimd::field      QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K >= 64); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        r.q = s.template rows<8>(QS, kb, 0);
        r.d = s.u16(D, kb, 0);
    }
    // all MR x 32 quants at once: int8 -> half, times the row's scale. q * d needs at most 19
    // significant bits, so the f32 product the joint_matrix stage rounds to half is exact and one
    // correctly rounded half multiply gives the same bits.
    static ESIMD_INLINE grouped_gemm_esimd::simd<sycl::half, MR * GROUPED_GEMM_QK> decode_all(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<sycl::half, MR * GROUPED_GEMM_QK> av = r.q.template bit_cast_view<int8_t>();
        simd<sycl::half, MR>         dh = r.d.template bit_cast_view<sycl::half>();
        av *= dh.template replicate_vs_w_hs<MR, 1, GROUPED_GEMM_QK, 0>(0);
        return av;
    }
};

// [qs 16][d], one block a k step
template <int MR> struct grouped_gemm_esimd_a<block_iq4_nl, MR> : grouped_gemm_esimd::format<block_iq4_nl> {
    static constexpr int  qk        = QK4_NL;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };

    static constexpr grouped_gemm_esimd::field      QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K / 2 >= 64); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace grouped_gemm_esimd;
        r.q                     = s.template rows<4>(QS, kb, 0);
        simd<uint16_t, MR> d = s.u16(D, kb, 0);
        r.d                     = d.template bit_cast_view<sycl::half>();
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        return codes_d(pair_codes<sycl::half, codebook_iq4nl>(r.q.template select<GROUPED_GEMM_RC * 4, 1>(g * GROUPED_GEMM_RC * 4)),
                       r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// [qs 128][d 2][scales_h 2][scales_l 4] per 256 values; k step ib8 of a superblock is sub-block ib8
template <int MR> struct grouped_gemm_esimd_a<block_iq4_xs, MR> : grouped_gemm_esimd::format<block_iq4_xs> {
    static constexpr int  qk        = QK_K;
    // int16 codes and f32 products: d * (scale - 32) * value can need 24 significant bits, more
    // than a half multiply keeps
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<float, MR>        d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sh;  // scales_h
        grouped_gemm_esimd::simd<uint32_t, MR> sl;  // scales_l, 4 bytes
        grouped_gemm_esimd::simd<uint32_t, MR * 16> q;  // of 4 k steps (slice::blocks)
    };

    static constexpr grouped_gemm_esimd::field      QS = fld<L::QS>, D = fld<L::D>, SH = fld<L::SH>, SL = fld<L::SL>;
    static bool ok(const int K, const bool) { return K % qk == 0; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d  = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sh = s.u16(SH, ib, 0);
        sb.sl = s.u32(SL, ib, 0);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        s.template block_rows<4>(r.q, sb.q, QS, kb / 8, 0, j);
        // d * (6-bit scale - 32), in f32 as the stage computes it
        simd<int32_t, MR> sc = simd<int32_t, MR>(((sb.sl >> (4 * j)) & 0xf) | (((sb.sh >> (2 * j)) & 3) << 4)) - 32;
        r.d = sb.d * simd<float, MR>(sc);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<int16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c =
            pair_codes<int16_t, codebook_iq4nl>(r.q.template select<GROUPED_GEMM_RC * 4, 1>(g * GROUPED_GEMM_RC * 4));
        simd<float, GROUPED_GEMM_RC> dg = r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        a_halves                     v;
        v.template select<GROUPED_GEMM_RC * 16, 1>(0) = scale_half(c.template select<GROUPED_GEMM_RC * 16, 1>(0), dg);
        v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
            scale_half(c.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16), dg);
        return v;
    }
};

// [qs 64][qh 8][signs 32][d 2][scales 4] per 256 values. Value k of sub-block ib8 is byte k % 4 of
// grid entry k / 4, the entry index being qs[k / 4] with bit 8 from qh bit k / 4, negated where bit
// k of the sub-block's sign dword is set; times d * (1 + 2 * 4-bit scale)
template <int MR> struct grouped_gemm_esimd_a<block_iq3_s, MR> : grouped_gemm_esimd::format<block_iq3_s> {
    static constexpr int  qk        = QK_K;
    static constexpr int  glu_rows  = 8;
    static constexpr bool rows16    = true;
    // the 512-entry grid in SLM, read by every lane: the global gather of it cost 2.4x the kernel
    static constexpr int  slm_bytes = 512 * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int i = 0; i < 512; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq3s_grid + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;      // [row][8 qs bytes]
        grouped_gemm_esimd::simd<uint32_t, MR>     qh;     // the sub-block's qh byte
        grouped_gemm_esimd::simd<uint32_t, MR>     signs;  // the sub-block's 32 sign bits
        grouped_gemm_esimd::simd<int16_t, MR>      n;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };
    // d and the scale bytes are a block's, kept over its k steps; the sign dword and the qh byte of
    // a k step are a 2D load each at that step's column, so no register is picked by a runtime index
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR> d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc;  // the 4 scale bytes
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;   // of 4 k steps (slice::blocks)
        grouped_gemm_esimd::simd<uint32_t, MR * 4> sg;
        grouped_gemm_esimd::simd<uint32_t, MR>     qh;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, QH = fld<L::QH>, SG = fld<L::SG>, D = fld<L::D>,
                                               SC = fld<L::SC>;
    // the SoA qh and signs streams are 2D surfaces: their row pitches must be 16-byte aligned
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || ((K / QK_K * 8) % 16 == 0 && K / QK_K * 8 >= 64));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        simd<uint32_t, MR> s0 = s.u16(SC, ib, 0);
        simd<uint32_t, MR> s1 = s.u16(SC, ib, 2);
        sb.d  = dh.template bit_cast_view<sycl::half>();
        sb.sc = s0 | (s1 << 16);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        s.template block_rows<2>(r.q, sb.q, QS, ib, 0, j);
        s.template block_rows<1>(r.signs, sb.sg, SG, ib, 0, j);
        s.template kept_rows<1>(sb.qh, j % 4 == 0, QH, ib, 4 * (j / 4));
        r.qh    = (sb.qh >> (8 * (j % 4))) & 0xffu;
        r.n     = simd<uint16_t, MR>(1 + 2 * ((sb.sc >> (4 * j)) & 0xf));
        r.d     = sb.d;
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        // the 8 grid entries of each of the row group's rows
        simd<uint16_t, GROUPED_GEMM_RC * 8> qb =
            r.q.template select<GROUPED_GEMM_RC * 2, 1>(g * GROUPED_GEMM_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GROUPED_GEMM_RC>     qr = r.qh.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        simd<uint32_t, GROUPED_GEMM_RC * 8> qh = qr.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 8, 0>(0);
        simd<uint32_t, GROUPED_GEMM_RC * 8> j(0, 1);
        j &= 7;
        simd<uint32_t, GROUPED_GEMM_RC * 8> idx = simd<uint32_t, GROUPED_GEMM_RC * 8>(qb) | (((qh >> j) & 1) << 8);
        simd<uint32_t, GROUPED_GEMM_RC * 8> ge  = slm_gather<uint32_t, GROUPED_GEMM_RC * 8>(idx * 4);
        simd<int16_t, GROUPED_GEMM_RC> n = r.n.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        return grid_signed(ge, r.signs.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), n, n,
                           r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// The K-quants and iq3_xxs: a 256-value superblock, k step j its sub-block j. Their value bytes for
// a k step are one rectangle of a stream, in k order after a shift and a mask per dword; scales,
// mins and d are the block's and are loaded once per block.

// [qs 128][scales 12][dm]: value l of sub-block j is nibble j & 1 of byte 32 (j / 2) + l, times
// dall * scale_j, minus dmin * min_j (6-bit scale and min, get_scale_min_k4)
template <int MR> struct grouped_gemm_esimd_a<block_q4_K, MR> : grouped_gemm_esimd::format<block_q4_K> {
    static constexpr int  qk        = QK_K;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d, m;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR>     sc[3];  // the 12 scale bytes
        grouped_gemm_esimd::simd<float, MR>        dall, dmin;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> qs;     // of sub-blocks j and j + 1
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, SC = fld<L::SC>, DM = fld<L::DM>;

    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 2));
    }

    template <typename Sl>
    static ESIMD_INLINE void load_sb(sb_t &                            sb,
                                     const Sl &                        s,
                                     const int                         ib,
                                     const grouped_gemm_esimd::field & sc  = SC,
                                     const grouped_gemm_esimd::field & dmf = DM) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            sb.sc[w] = s.u32(sc, ib, 4 * w);
        }
        simd<uint32_t, MR> dm = s.u32(dmf, ib, 0);
        auto                  dh = dm.template bit_cast_view<sycl::half>();
        sb.dall                  = simd<sycl::half, MR>(dh.template select<MR, 2>(0));
        sb.dmin                  = simd<sycl::half, MR>(dh.template select<MR, 2>(1));
    }
    // get_scale_min_k4 for sub-block j over the lanes
    static ESIMD_INLINE void scale_min(sb_t &                                sb,
                                       const int                             j,
                                       grouped_gemm_esimd::simd<float, MR> & d,
                                       grouped_gemm_esimd::simd<float, MR> & m) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, MR> sc, mb;
        if (j < 4) {
            sc = byte_of(sb.sc[0], j) & 63;
            mb = byte_of(sb.sc[1], j) & 63;
        } else {
            sc = (byte_of(sb.sc[2], j - 4) & 0xf) | ((byte_of(sb.sc[0], j - 4) >> 6) << 4);
            mb = (byte_of(sb.sc[2], j - 4) >> 4) | ((byte_of(sb.sc[1], j - 4) >> 6) << 4);
        }
        d = sb.dall * simd<float, MR>(sc);
        m = sb.dmin * simd<float, MR>(mb);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        s.template kept_rows<8>(sb.qs, j % 2 == 0, QS, kb / 8, 32 * (j / 2));
        r.q = (sb.qs >> (4 * (j & 1))) & 0x0F0F0F0Fu;
        scale_min(sb, j, r.d, r.m);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<float, GROUPED_GEMM_RC> d = r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                                     m = r.m.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8), d, m, d, m);
    }
};

// [qs 128][qh 32][scales 12][dm]: q4_K plus bit j of qh byte l as 16
template <int MR> struct grouped_gemm_esimd_a<block_q5_K, MR> : grouped_gemm_esimd::format<block_q5_K> {
    using q4                           = grouped_gemm_esimd_a<block_q4_K, MR>;
    static constexpr int  qk        = QK_K;
    using raw  = typename q4::raw;
    struct sb_t : q4::sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> qh;
    };
    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, QH = fld<L::QH>, SC = fld<L::SC>, DM = fld<L::DM>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 2) && grouped_gemm_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) { q4::load_sb(sb, s, ib, SC, DM); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int                 ib = kb / 8;
        s.template kept_rows<8>(sb.qh, j == 0, QH, ib, 0);
        s.template kept_rows<8>(sb.qs, j % 2 == 0, QS, ib, 32 * (j / 2));
        r.q = ((sb.qs >> (4 * (j & 1))) & 0x0F0F0F0Fu) | (((sb.qh >> j) & 0x01010101u) << 4);
        q4::scale_min(sb, j, r.d, r.m);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        return q4::template decode<g>(r);
    }
};

// [ql 128][qh 64][scales 16][d]: sub-block j is quarter r = j % 4 of half h = j / 4; value l is
// nibble r >> 1 of ql byte 64h + 32 (r & 1) + l with bits 2r, 2r+1 of qh byte 32h + l above it,
// minus 32, times d * the int8 scale 2j + l / 16
template <int MR> struct grouped_gemm_esimd_a<block_q6_K, MR> : grouped_gemm_esimd::format<block_q6_K> {
    static constexpr int  qk        = QK_K;
    static constexpr bool dense_keep = false;  // spills
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d0, d1;  // per k half
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR>     sc[4];  // the 16 int8 scales
        grouped_gemm_esimd::simd<float, MR>        d;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> ql0, ql1, qh;  // of half h
    };

    static constexpr grouped_gemm_esimd::field QL = fld<L::QL>, QH = fld<L::QH>, SC = fld<L::SC>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 2) && grouped_gemm_esimd::surface_ok(K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8, h = j / 4, q = j % 4;
        simd<uint32_t, MR * 8> ql;
        if constexpr (Sl::keep) {
            s.template kept_rows<8>(sb.ql0, q == 0, QL, ib, 64 * h);
            s.template kept_rows<8>(sb.ql1, q == 0, QL, ib, 64 * h + 32);
            ql = sb.ql0;
            if (q & 1) {
                ql = sb.ql1;
            }
        } else {
            ql = s.template rows<8>(QL, ib, 64 * h + 32 * (q & 1));
        }
        s.template kept_rows<8>(sb.qh, q == 0, QH, ib, 32 * h);
        r.q = ((ql >> (4 * (q >> 1))) & 0x0F0F0F0Fu) | (((sb.qh >> (2 * q)) & 0x03030303u) << 4);
        // scales 2j and 2j + 1: bytes 2 (j % 2) and 2 (j % 2) + 1 of dword j / 2, sign extended
        // kernel-lint: call  # the scale dword of a sub-block, picked by a runtime index once per step
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<int32_t, MR>  s0 = simd<int32_t, MR>(w << (24 - 16 * (j % 2))) >> 24;
        simd<int32_t, MR>  s1 = simd<int32_t, MR>(w << (16 - 16 * (j % 2))) >> 24;
        r.d0 = sb.d * simd<float, MR>(s0);
        r.d1 = sb.d * simd<float, MR>(s1);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<float, GROUPED_GEMM_RC> z = 0.0f;
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8),
                         r.d0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z,
                         r.d1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z, 32.0f);
    }
};

// [qs 64][scales 16][dm]: value l of sub-block j is bits 2 (j % 4) of byte 32 (j / 4) + l, times
// d * (scale & 15), minus dmin * (scale >> 4), scale byte 2j + l / 16
template <int MR> struct grouped_gemm_esimd_a<block_q2_K, MR> : grouped_gemm_esimd::format<block_q2_K> {
    static constexpr int  qk        = QK_K;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d0, m0, d1, m1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR>     sc[4];
        grouped_gemm_esimd::simd<float, MR>        d, dmin;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> qs;  // of the 4 sub-blocks sharing its bytes
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, SC = fld<L::SC>, DM = fld<L::DM>;

    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 4));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        simd<uint32_t, MR> dm = s.u32(DM, ib, 0);
        auto                  dh = dm.template bit_cast_view<sycl::half>();
        sb.d                     = simd<sycl::half, MR>(dh.template select<MR, 2>(0));
        sb.dmin                  = simd<sycl::half, MR>(dh.template select<MR, 2>(1));
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        s.template kept_rows<8>(sb.qs, j % 4 == 0, QS, kb / 8, 32 * (j / 4));
        r.q = (sb.qs >> (2 * (j % 4))) & 0x03030303u;
        // kernel-lint: call  # the scale dword of a sub-block, picked by a runtime index once per step
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<uint32_t, MR> s0 = byte_of(w, 2 * (j % 2)), s1 = byte_of(w, 2 * (j % 2) + 1);
        r.d0 = sb.d * simd<float, MR>(s0 & 0xf);
        r.m0 = sb.dmin * simd<float, MR>(s0 >> 4);
        r.d1 = sb.d * simd<float, MR>(s1 & 0xf);
        r.m1 = sb.dmin * simd<float, MR>(s1 >> 4);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8),
                         r.d0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.m0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.d1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.m1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// [qs 64][hmask 32][scales 12][d]: q2_K's 2 bits, minus 4 where bit j of hmask byte l is clear,
// times d * (6-bit scale - 32), scale s = 2j + l / 16 split over bytes s % 8 and 8 + s % 4
template <int MR> struct grouped_gemm_esimd_a<block_q3_K, MR> : grouped_gemm_esimd::format<block_q3_K> {
    static constexpr int  qk        = QK_K;
    static constexpr int  glu_rows  = 8;
    static constexpr bool rows16    = true;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<int16_t, MR>      n0, n1;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR>     sc[4];  // 12 scale bytes, sc[3] unused
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> qs;  // of the 4 sub-blocks sharing its bytes
        grouped_gemm_esimd::simd<uint32_t, MR * 8> hm;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, HM = fld<L::HM>, SC = fld<L::SC>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 4) && grouped_gemm_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        sb.sc[3] = 0;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = dh.template bit_cast_view<sycl::half>();
    }

    static ESIMD_INLINE grouped_gemm_esimd::simd<int16_t, MR> sub_scale(sb_t & sb, const int sidx) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, MR> lo = (byte_of(dword_of(sb.sc, (sidx % 8) / 4), sidx % 4) >> (4 * (sidx / 8))) & 0xf;
        simd<uint32_t, MR> hi = (byte_of(sb.sc[2], sidx % 4) >> (2 * (sidx / 4))) & 3;
        return simd<int32_t, MR>(lo | (hi << 4)) - 32;
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        s.template kept_rows<8>(sb.hm, j == 0, HM, ib, 0);
        s.template kept_rows<8>(sb.qs, j % 4 == 0, QS, ib, 32 * (j / 4));
        r.q = ((sb.qs >> (2 * (j % 4))) & 0x03030303u) | (((sb.hm >> j) & 0x01010101u) << 2);
        r.n0 = sub_scale(sb, 2 * j);
        r.n1 = sub_scale(sb, 2 * j + 1);
        r.d  = sb.d;
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int RC = GROUPED_GEMM_RC;
        // code - 4 in each byte: bit 7 keeps the borrow inside the byte
        simd<uint32_t, RC * 8> q = r.q.template select<RC * 8, 1>(g * RC * 8);
        q                        = ((q | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        return codes_nd(q, r.n0.template select<RC, 1>(g * RC), r.n1.template select<RC, 1>(g * RC),
                        r.d.template select<RC, 1>(g * RC));
    }
};

// [qs 96][d]: per sub-block j, 8 grid indices at 8j and an aux dword at 64 + 4j whose 4 x 7 bits
// are sign bytes of ksigns_iq2xs and whose top 4 bits scale d * (0.5 + s) * 0.5. ksigns_iq2xs[i] is
// i with the parity of its 7 bits as bit 7, so the sign bytes are computed, not looked up.
template <int MR> struct grouped_gemm_esimd_a<block_iq3_xxs, MR> : grouped_gemm_esimd::format<block_iq3_xxs> {
    static constexpr int  qk        = QK_K;
    static constexpr int  glu_rows  = 8;
    static constexpr bool rows16    = true;
    static constexpr float scale    = 0.25f;
    // the 256-entry grid, a read-only table in SLM
    static constexpr int  slm_bytes = 256 * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int i = 0; i < 256; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq3xxs_grid + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;  // [row][8 grid indices]
        grouped_gemm_esimd::simd<uint32_t, MR>     aux;
        grouped_gemm_esimd::simd<int16_t, MR>      n;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;  // of 4 k steps (slice::blocks)
        grouped_gemm_esimd::simd<uint32_t, MR * 4> ax;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, D = fld<L::D>;

    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * 96));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = dh.template bit_cast_view<sycl::half>();
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        s.template block_rows<2>(r.q, sb.q, QS, ib, 0, j);
        s.template block_rows<1>(r.aux, sb.ax, QS, ib, 64, j);
        r.n   = (r.aux >> 28) * 2 + 1;
        r.d   = sb.d;
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, GROUPED_GEMM_RC * 8> qb =
            r.q.template select<GROUPED_GEMM_RC * 2, 1>(g * GROUPED_GEMM_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GROUPED_GEMM_RC * 8> ge = slm_gather<uint32_t, GROUPED_GEMM_RC * 8>(qb * 4);
        simd<uint32_t, GROUPED_GEMM_RC>     ax = r.aux.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        simd<uint32_t, GROUPED_GEMM_RC>     sg = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, GROUPED_GEMM_RC> si = (ax >> (7 * il)) & 127;
            sg |= (si | ((cbit(si) & 1) << 7)) << (8 * il);
        }
        simd<int16_t, GROUPED_GEMM_RC> n = r.n.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        return grid_signed(ge, sg, n, n, r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// q4_0, q4_1, q5_0, q5_1: [qs 16][qh 4 (q5)][d or dm], one block a k step. Byte j of qs holds k = j (low nibble)
// and k = 16 + j (high nibble), bit k of qh the fifth bit of k; the value is (code - 2^(bits - 1)) * d, or with a
// min code * d + m. The q5 formats are the ones with a qh field in their layout table.
template <typename block_q_t, int MR, bool MIN>
struct grouped_gemm_esimd_nibbles : grouped_gemm_esimd::format<block_q_t> {
    using L                    = ggml_sycl_layout<block_q_t>;
    static constexpr int  qk   = 32;
    static constexpr bool QH   = L::N == 3;
    static constexpr int  BIAS = QH ? 16 : 8;
    static constexpr bool glu_aos = QH && MIN;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<uint32_t, MR>     qh;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
        grouped_gemm_esimd::simd<float, MR>        m;
    };

    static constexpr grouped_gemm_esimd::field QS  = grouped_gemm_esimd::field_of<block_q_t, 0>(),
                                               QHF = grouped_gemm_esimd::field_of<block_q_t, QH ? 1 : 0>(),
                                               D   = grouped_gemm_esimd::field_of<block_q_t, L::N - 1>();
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 2)); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, typename grouped_gemm_esimd_nibbles::sb_t &, const Sl & s,
                                                         const int kb, const int) {
        using namespace grouped_gemm_esimd;
        r.q = s.template rows<4>(QS, kb, 0);
        if constexpr (QH) {
            r.qh = s.u32(QHF, kb, 0);
        }
        if constexpr (MIN) {
            simd<uint32_t, MR> dm = s.u32(D, kb, 0);
            simd<uint16_t, MR> dl = dm, mh = dm >> 16;
            r.d = dl.template bit_cast_view<sycl::half>();
            r.m = simd<sycl::half, MR>(mh.template bit_cast_view<sycl::half>());
        } else {
            simd<uint16_t, MR> dh = s.u16(D, kb, 0);
            r.d = dh.template bit_cast_view<sycl::half>();
        }
    }
    // code * d + m in f32 as the stages compute it, or (code - bias) * d
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int                        RC = GROUPED_GEMM_RC;
        simd<uint16_t, RC * GROUPED_GEMM_QK> c  = nibble_codes(r.q.template select<RC * 4, 1>(g * RC * 4));
        if constexpr (QH) {
            c |= bit_codes(r.qh.template select<RC, 1>(g * RC), 4);
        }
        simd<sycl::half, RC> d = r.d.template select<RC, 1>(g * RC);
        if constexpr (MIN) {
            simd<float, RC> m = -r.m.template select<RC, 1>(g * RC);
            return codes_dm(c, d, m, d, m);
        } else {
            simd<int16_t, RC * GROUPED_GEMM_QK> ci = c;
            ci -= int16_t(BIAS);
            return codes_d(ci, d);
        }
    }
};

template <int MR> struct grouped_gemm_esimd_a<block_q4_0, MR> : grouped_gemm_esimd_nibbles<block_q4_0, MR, false> {};

template <int MR> struct grouped_gemm_esimd_a<block_q4_1, MR> : grouped_gemm_esimd_nibbles<block_q4_1, MR, true> {};

template <int MR> struct grouped_gemm_esimd_a<block_q5_0, MR> : grouped_gemm_esimd_nibbles<block_q5_0, MR, false> {};

template <int MR> struct grouped_gemm_esimd_a<block_q5_1, MR> : grouped_gemm_esimd_nibbles<block_q5_1, MR, true> {};

// [qs 16][d] per 128 values, four k steps: bit k of the step's dword picks +d or -d
template <int MR> struct grouped_gemm_esimd_a<block_q1_0, MR> : grouped_gemm_esimd::format<block_q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr bool glu_aos   = true;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;
        grouped_gemm_esimd::simd<float, MR>    d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR> d;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 8)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        r.q = s.u32(QS, kb / (QK1_0 / GROUPED_GEMM_QK), 4 * j);
        r.d = sb.d;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int                     RC = GROUPED_GEMM_RC;
        simd<float, RC * GROUPED_GEMM_QK> f  = bit_codes(r.q.template select<RC, 1>(g * RC), 1);
        f -= 1.0f;
        simd<float, RC> d = r.d.template select<RC, 1>(g * RC);
        return codes_dm(f, d, 0.0f, d, 0.0f);
    }
};

// [qs 16][d] per 64 values, two k steps of two dwords of 16 2-bit codes; value (code - 1) * d
template <int MR> struct grouped_gemm_esimd_a<block_q2_0, MR> : grouped_gemm_esimd::format<block_q2_0> {
    static constexpr int qk = QK2_0;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR> d;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 4)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = dh.template bit_cast_view<sycl::half>();
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        r.q = s.template rows<2>(QS, kb / 2, 8 * j);
        r.d = sb.d;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int                      RC = GROUPED_GEMM_RC;
        const simd<uint32_t, RC * 16>      sh = simd<uint32_t, 16>(0, 2).template replicate<RC>();
        simd<int16_t, RC * GROUPED_GEMM_QK> c;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            simd<uint32_t, RC>      w  = r.q.template select<RC, 2>(g * RC * 2 + h);
            simd<uint32_t, RC * 16> wr = w.template replicate_vs_w_hs<RC, 1, 16, 0>(0);
            c.template select<RC * 16, 1>(h * RC * 16) = (wr >> sh) & 3u;
        }
        c -= int16_t(1);
        return codes_d(c, r.d.template select<RC, 1>(g * RC));
    }
};

// [qs 16][e], one block a k step, in the MoE reorder layout only (the 17-byte canonical block puts its
// fields on odd bytes): byte j holds k = j and k = 16 + j as kvalues_mxfp4 indices, times the E8M0 scale
// halved, in f32 as the stage computes it
template <int MR> struct grouped_gemm_esimd_a<block_mxfp4, MR> : grouped_gemm_esimd::format<block_mxfp4> {
    static constexpr int qk        = QK_MXFP4;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<float, MR>        d;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, E = fld<L::E>;
    static bool ok(const int K, const bool aos) { return !aos && K % qk == 0 && grouped_gemm_esimd::surface_ok(K / 2); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        r.q = s.template rows<4>(QS, kb, 0);
        r.d = grouped_gemm_esimd::e8m0_half(s.u8(E, kb, 0));
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int                     RC = GROUPED_GEMM_RC;
        simd<float, RC * GROUPED_GEMM_QK> f  = pair_codes<int16_t, codebook_mxfp4>(r.q.template select<RC * 4, 1>(g * RC * 4));
        simd<float, RC>                   d  = r.d.template select<RC, 1>(g * RC);
        return codes_dm(f, d, 0.0f, d, 0.0f);
    }
};

// [qs 32][d 4] per 64 values, two k steps of two 16-value sub-blocks with a UE4M3 scale byte each; byte j of a
// sub-block holds its value j (low nibble) and j + 8 (high nibble) as kvalues_mxfp4 indices
template <int MR> struct grouped_gemm_esimd_a<block_nvfp4, MR> : grouped_gemm_esimd::format<block_nvfp4> {
    static constexpr int qk        = QK_NVFP4;
    static constexpr int glu_rows  = 8;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<float, MR>        d0;
        grouped_gemm_esimd::simd<float, MR>        d1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR> d;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 2)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) { sb.d = s.u32(D, ib, 0); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        r.q  = s.template rows<4>(QS, kb / 2, 16 * j);
        r.d0 = grouped_gemm_esimd::ue4m3((sb.d >> (16 * j)) & 0xffu);
        r.d1 = grouped_gemm_esimd::ue4m3((sb.d >> (16 * j + 8)) & 0xffu);
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int           RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC * 4>  q   = r.q.template select<RC * 4, 1>(g * RC * 4);
        simd<uint32_t, RC * 4>  lo, hi;
        codebook_mxfp4::codes(q, lo, hi);
        auto                    lm  = lo.template bit_cast_view<int8_t, RC, 16>();
        auto                    hm  = hi.template bit_cast_view<int8_t, RC, 16>();
        simd<float, RC * GROUPED_GEMM_QK> f;
        auto                              fm = f.template bit_cast_view<float, 2 * RC, 16>();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            fm.template select<RC, 1, 8, 1>(h * RC, 0) = lm.template select<RC, 1, 8, 1>(0, 8 * h);
            fm.template select<RC, 1, 8, 1>(h * RC, 8) = hm.template select<RC, 1, 8, 1>(0, 8 * h);
        }
        return codes_dm(f, r.d0.template select<RC, 1>(g * RC), 0.0f, r.d1.template select<RC, 1>(g * RC), 0.0f);
    }
};

// f16 / bf16 weights: 32 values a block of the format, the same bytes in both layouts, nothing to decode; the
// kernel takes them as the dpas operand (see F::plain there)
template <typename E, int MR> struct grouped_gemm_esimd_plain : grouped_gemm_esimd::format<E> {
    using elem                       = E;
    static constexpr int  qk         = GROUPED_GEMM_QK;
    static constexpr int  bytes      = GROUPED_GEMM_QK * sizeof(E);
    static constexpr bool whole      = true;
    static constexpr bool plain      = true;
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 16> q;
    };
    static constexpr grouped_gemm_esimd::field QS = { 0, bytes, 0 };
    static bool ok(const int K, const bool) { return K % qk == 0 && grouped_gemm_esimd::surface_ok(K * (int) sizeof(E)); }
    template <typename Sl>
    static ESIMD_INLINE void load(raw & r, typename grouped_gemm_esimd_plain::sb_t &, const Sl & s, const int kb, const int) {
        r.q = s.template rows<16>(QS, kb, 0);
    }
};
template <int MR> struct grouped_gemm_esimd_a<sycl::half, MR> : grouped_gemm_esimd_plain<sycl::half, MR> {};
template <int MR>
struct grouped_gemm_esimd_a<sycl::ext::oneapi::bfloat16, MR> : grouped_gemm_esimd_plain<sycl::ext::oneapi::bfloat16, MR> {};

// [d][qs 64] per 256 values: per sub-block j, 4 grid indices at 8 j and an aux dword at 8 j + 4 whose 4 x 7 bits
// are ksigns_iq2xs sign bytes and whose top 4 bits scale d * (0.5 + s) * 0.25; iq2xxs_grid entries are 8 bytes
template <int MR> struct grouped_gemm_esimd_a<block_iq2_xxs, MR> : grouped_gemm_esimd::format<block_iq2_xxs> {
    static constexpr int qk        = QK_K;
    static constexpr int  glu_rows  = 8;
    static constexpr bool rows16    = true;
    static constexpr float scale   = 0.125f;
    static constexpr int slm_bytes = 256 * 8;
    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd::grid64_to_slm(iq2xxs_grid, 256); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;
        grouped_gemm_esimd::simd<uint32_t, MR> aux;
        grouped_gemm_esimd::simd<int16_t, MR>    n;
        grouped_gemm_esimd::simd<sycl::half, MR> d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;  // of 4 k steps (slice::blocks)
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * (QK_K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = dh.template bit_cast_view<sycl::half>();
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, MR * 2> qa;
        s.template block_rows<2>(qa, sb.q, QS, kb / 8, 0, j);
        r.q   = qa.template select<MR, 2>(0);
        r.aux = qa.template select<MR, 2>(1);
        r.n   = (r.aux >> 28) * 2 + 1;
        r.d   = sb.d;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC>     q   = r.q.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> idx = q.template bit_cast_view<uint8_t>();
        simd<uint32_t, RC * 8> ge  = slm_gather<uint32_t, RC * 8>(grid64_offsets<4>(idx));
        simd<uint32_t, RC>     ax  = r.aux.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> f7  = (ax.template replicate_vs_w_hs<RC, 1, 4, 0>(0) >>
                                      simd<uint32_t, 4>(simd<int32_t, 4>(0, 7)).template replicate<RC>()) & 127u;
        simd<int16_t, RC>      n   = r.n.template select<RC, 1>(g * RC);
        return grid_signed(ge, ksigns(f7), n, n, r.d.template select<RC, 1>(g * RC));
    }
};

// [d][qs 64][scales 8] per 256 values: per sub-block j, 4 uint16 at 8 j, each a 9-bit iq2xs_grid index and 7 bits
// of a ksigns_iq2xs sign byte; values 0..15 times d * (0.5 + low scale nibble) * 0.25, 16..31 the high nibble
template <int MR> struct grouped_gemm_esimd_a<block_iq2_xs, MR> : grouped_gemm_esimd::format<block_iq2_xs> {
    static constexpr int qk        = QK_K;
    static constexpr float scale   = 0.125f;
    static constexpr int slm_bytes = 512 * 8;
    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd::grid64_to_slm(iq2xs_grid, 512); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;
        grouped_gemm_esimd::simd<int16_t, MR>        n0;
        grouped_gemm_esimd::simd<int16_t, MR>        n1;
        grouped_gemm_esimd::simd<sycl::half, MR>        d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc0;
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;  // of 4 k steps (slice::blocks)
        grouped_gemm_esimd::simd<uint32_t, MR> sc1;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, SC = fld<L::SC>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * (QK_K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d   = dh.template bit_cast_view<sycl::half>();
        sb.sc0 = s.u32(SC, ib, 0);
        sb.sc1 = s.u32(SC, ib, 4);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        s.template block_rows<2>(r.q, sb.q, QS, kb / 8, 0, j);
        const simd<uint32_t, MR> sc = ((j < 4 ? sb.sc0 : sb.sc1) >> (8 * (j % 4))) & 0xffu;
        r.n0                        = (sc & 0xfu) * 2 + 1;
        r.n1                        = (sc >> 4) * 2 + 1;
        r.d                         = sb.d;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC * 2> q   = r.q.template select<RC * 2, 1>(g * RC * 2);
        simd<uint32_t, RC * 4> q16 = q.template bit_cast_view<uint16_t>();
        simd<uint32_t, RC * 8> ge  = slm_gather<uint32_t, RC * 8>(grid64_offsets<4>(q16 & 511u));
        return grid_signed(ge, ksigns(q16 >> 9), r.n0.template select<RC, 1>(g * RC),
                           r.n1.template select<RC, 1>(g * RC), r.d.template select<RC, 1>(g * RC));
    }
};

// [d][qs 64][qh 8][scales 8] per 256 values: per sub-block j, grid entry l (8 values) is iq2s_grid[qs[4 j + l] | 2
// bits of qh[j]], value k negated where bit k of the sign dword at qs[32 + 4 j] is set; values 0..15 times
// d * (0.5 + low scale nibble) * 0.25 and 16..31 the high nibble
template <int MR> struct grouped_gemm_esimd_a<block_iq2_s, MR> : grouped_gemm_esimd::format<block_iq2_s> {
    static constexpr int qk        = QK_K;
    static constexpr int  glu_rows  = 0;
    static constexpr float scale   = 0.125f;
    static constexpr int slm_bytes = 1024 * 8;
    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd::grid64_to_slm(iq2s_grid, 1024); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;
        grouped_gemm_esimd::simd<uint32_t, MR> qh;
        grouped_gemm_esimd::simd<uint32_t, MR> signs;
        grouped_gemm_esimd::simd<int16_t, MR>    n0;
        grouped_gemm_esimd::simd<int16_t, MR>    n1;
        grouped_gemm_esimd::simd<sycl::half, MR>    d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc0;
        grouped_gemm_esimd::simd<uint32_t, MR> sc1;
        grouped_gemm_esimd::simd<uint32_t, MR> qh0;
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;  // of 4 k steps (slice::blocks)
        grouped_gemm_esimd::simd<uint32_t, MR * 4> sg;
        grouped_gemm_esimd::simd<uint32_t, MR> qh1;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, QH = fld<L::QH>, SC = fld<L::SC>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * (QK_K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d   = dh.template bit_cast_view<sycl::half>();
        sb.sc0 = s.u32(SC, ib, 0);
        sb.sc1 = s.u32(SC, ib, 4);
        sb.qh0 = s.u32(QH, ib, 0);
        sb.qh1 = s.u32(QH, ib, 4);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        s.template block_rows<1>(r.q, sb.q, QS, kb / 8, 0, j);
        s.template block_rows<1>(r.signs, sb.sg, QS, kb / 8, QK_K / 8, j);
        r.qh                        = ((j < 4 ? sb.qh0 : sb.qh1) >> (8 * (j % 4))) & 0xffu;
        const simd<uint32_t, MR> sc = ((j < 4 ? sb.sc0 : sb.sc1) >> (8 * (j % 4))) & 0xffu;
        r.n0                        = (sc & 0xfu) * 2 + 1;
        r.n1                        = (sc >> 4) * 2 + 1;
        r.d                         = sb.d;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC>     qr  = r.q.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> qb  = qr.template bit_cast_view<uint8_t>();
        simd<uint32_t, RC>     hr  = r.qh.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> h4  = hr.template replicate_vs_w_hs<RC, 1, 4, 0>(0);
        simd<uint32_t, RC * 4> sh  = simd<uint32_t, 4>(simd<int32_t, 4>(8, -2)).template replicate<RC>();
        simd<uint32_t, RC * 4> idx = qb | ((h4 << sh) & 0x300u);
        simd<uint32_t, RC * 8> ge  = slm_gather<uint32_t, RC * 8>(grid64_offsets<4>(idx));
        return grid_signed(ge, r.signs.template select<RC, 1>(g * RC), r.n0.template select<RC, 1>(g * RC),
                           r.n1.template select<RC, 1>(g * RC), r.d.template select<RC, 1>(g * RC));
    }
};

// [d][qs 32][qh 16] per 256 values: per sub-block j, 4 grid bytes at 4 j and qh[j] holding 4 x 3 index bits, a
// 3-bit scale d * (2 s + 1) and the delta's sign; value d * (q + delta), q a nibble of iq1s_grid_gpu
template <int MR> struct grouped_gemm_esimd_a<block_iq1_s, MR> : grouped_gemm_esimd::format<block_iq1_s> {
    static constexpr int qk        = QK_K;
    static constexpr bool spelled   = false;
    static constexpr int slm_bytes = NGRID_IQ1S * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
        for (int i = 0; i < NGRID_IQ1S; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq1s_grid_gpu + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;
        grouped_gemm_esimd::simd<uint32_t, MR> qh;
        grouped_gemm_esimd::simd<float, MR>    d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR> d;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, QH = fld<L::QH>, D = fld<L::D>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * (QK_K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q  = s.template rows<1>(QS, kb / 8, 4 * j);
        r.qh = s.u16(QH, kb / 8, 2 * j);
        r.d  = sb.d * simd<float, MR>(2 * ((r.qh >> 12) & 7u) + 1);
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC>     q   = r.q.template select<RC, 1>(g * RC);
        simd<uint32_t, RC>     qh  = r.qh.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> sh  = simd<uint32_t, 4>(0, 3).template replicate<RC>();
        simd<uint32_t, RC * 4> idx = simd<uint32_t, RC * 4>(q.template bit_cast_view<uint8_t>()) |
                                     (((qh.template replicate_vs_w_hs<RC, 1, 4, 0>(0) >> sh) & 7u) << 8);
        simd<uint32_t, RC * 4> g32 = slm_gather<uint32_t, RC * 4>(idx * 4);
        simd<float, RC>        dl  = -1.0f + IQ1S_DELTA;
        dl.merge(-1.0f - IQ1S_DELTA, (qh & 0x8000u) != 0);
        simd<float, RC> d = r.d.template select<RC, 1>(g * RC);
        return codes_dm(iq1_codes(g32, dl.template replicate_vs_w_hs<RC, 1, 4, 0>(0)), d, 0.0f, d, 0.0f);
    }
};

// [qs 32][qh 16][scales 8] per 256 values, no d field: the superblock's f16 scale is the top nibbles of the 4
// scale words; 16 values share a 3-bit scale (2 s + 1), 8 values a grid entry (qs byte, 3 bits of their qh
// nibble) and a delta (the nibble's bit 3); value d * (q + delta), q a nibble of iq1s_grid_gpu
template <int MR> struct grouped_gemm_esimd_a<block_iq1_m, MR> : grouped_gemm_esimd::format<block_iq1_m> {
    static constexpr int qk        = QK_K;
    static constexpr bool glu_aos   = true;
    static constexpr bool spelled   = false;
    static constexpr int slm_bytes = NGRID_IQ1S * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd_a<block_iq1_s, MR>::init_slm(); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;
        grouped_gemm_esimd::simd<uint32_t, MR> qh;
        grouped_gemm_esimd::simd<float, MR>    d0;
        grouped_gemm_esimd::simd<float, MR>    d1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc0;
        grouped_gemm_esimd::simd<uint32_t, MR> sc1;
    };

    static constexpr grouped_gemm_esimd::field QS = fld<L::QS>, QH = fld<L::QH>, SC = fld<L::SC>;
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / QK_K * (QK_K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        sb.sc0 = s.u32(SC, ib, 0);
        sb.sc1 = s.u32(SC, ib, 4);
        simd<uint32_t, MR> u = ((sb.sc0 & 0xffffu) >> 12) | ((sb.sc0 >> 24) & 0xf0u) | (((sb.sc1 & 0xffffu) >> 4) & 0xf00u) |
                               ((sb.sc1 >> 16) & 0xf000u);
        simd<uint16_t, MR> uh = u;
        sb.d                  = simd<sycl::half, MR>(uh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q  = s.template rows<1>(QS, kb / 8, 4 * j);
        r.qh = s.u16(QH, kb / 8, 2 * j);
        // the scale word of 16-value groups 2 j and 2 j + 1, 3 bits each at 3 * (group % 4)
        const simd<uint32_t, MR> w = ((j < 4 ? sb.sc0 : sb.sc1) >> (16 * ((j / 2) % 2))) & 0xffffu;
        r.d0 = sb.d * simd<float, MR>(2 * ((w >> (3 * ((2 * j) % 4))) & 7u) + 1);
        r.d1 = sb.d * simd<float, MR>(2 * ((w >> (3 * ((2 * j + 1) % 4))) & 7u) + 1);
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC>     q   = r.q.template select<RC, 1>(g * RC);
        simd<uint32_t, RC>     qh  = r.qh.template select<RC, 1>(g * RC);
        // entry il takes nibble il of the two qh bytes
        simd<uint32_t, RC * 4> nib = (qh.template replicate_vs_w_hs<RC, 1, 4, 0>(0) >>
                                      simd<uint32_t, 4>(0, 4).template replicate<RC>()) & 0xfu;
        simd<uint32_t, RC * 4> idx = simd<uint32_t, RC * 4>(q.template bit_cast_view<uint8_t>()) | ((nib & 7u) << 8);
        simd<uint32_t, RC * 4> g32 = slm_gather<uint32_t, RC * 4>(idx * 4);
        simd<float, RC * 4>    dl  = -1.0f + IQ1M_DELTA;
        dl.merge(-1.0f - IQ1M_DELTA, (nib & 8u) != 0);
        return codes_dm(iq1_codes(g32, dl), r.d0.template select<RC, 1>(g * RC), 0.0f, r.d1.template select<RC, 1>(g * RC),
                        0.0f);
    }
};

// moe-tiled.cpp and fattn-xmx.cpp include this file for the decoders above alone
#ifndef GGML_SYCL_GROUPED_GEMM_DECODERS_ONLY

// T is the dpas operand type, sycl::half or bfloat16: the type B is packed in. A is decoded in half
// either way and converted for bf16 (see the double rounding note at the conversion). AOS: the weight
// is in the canonical block layout rather than the reorder (SoA) one. A: the grouped_gemm_arch built for.
template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct grouped_gemm_esimd_kernel {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;

    const char *              src0_dd;
    size_t                    expert_stride;
    const ggml_sycl_grouped_gemm_tile * tiles;
    const T *                 packed;
    float *                   dst;
    int                       M;
    int                       Npad;
    int                       K;
    ggml_sycl_grouped_gemm_rows         dst_rows;
    ggml_sycl_esimd::esimd_fastdiv      ne1_fd;  // dst_rows.ne1

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<A>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<2> it) const {
        using namespace sycl::ext::intel::esimd;
        constexpr int MR = A::MR;
        constexpr int NW = A::NW;
        constexpr int BN = GGML_SYCL_GROUPED_GEMM_BN;
        constexpr int NT = BN / NW;

        if constexpr (F::slm_bytes > 0) {
            slm_init<F::slm_bytes>();
        }

        const int t       = it.get_global_id(0);
        const int m0      = (int) it.get_global_id(1) * MR;

        const ggml_sycl_grouped_gemm_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return;
        }
        if constexpr (F::slm_bytes > 0) {
            // the format's lookup table; a work-group is one thread, so nothing else writes it
            F::init_slm();
        }
        const int b0 = t * BN; // the tile's packed-B columns

        // the slice of this expert
        const int             bpr = K / F::qk;
        const grouped_gemm_esimd::slice<MR, typename A::HW, true> sl = {
            (const uint8_t *) src0_dd + (size_t) tile.expert * expert_stride,
            M,
            bpr,
            M * bpr,
            m0,
            AOS,
            F::bytes
        };
        const uint32_t *      bp  = (const uint32_t *) packed;
        const int             nstep = K / GROUPED_GEMM_QK;

        grouped_gemm_core<F, T, A, NT, KS, false> core;
        core.init(nstep);

        // The tile's route map, gathered once up front; the K loop hides its latency, and the epilogue
        // below reads it at compile-time indices.
        const int          ncols = tile.n1 - tile.n0;
        simd_mask<BN>      cm    = simd<int32_t, BN>(0, 1) < ncols;
        simd<int32_t, BN>  i2 = 0, r1 = 0; // r1: the dst row slot, i1 % ne1
        simd<float, BN>    wt = 0.0f;
        if (dst_rows.map) {
            const int32_t *    mp = (const int32_t *) (dst_rows.map + tile.n0);
            simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
            simd<int32_t, BN>  i1 = gather<int32_t, BN>(mp, mo, cm);
            i2                    = gather<int32_t, BN>(mp + 1, mo, cm);
            // i1 % ne1 of all columns at once: a 64-bit modulo per column is emulated, and at 20 columns a
            // tile it cost more than the whole GEMM (7.2 vs 3.1 ms)
            const simd<uint32_t, BN> u1 = i1;
            r1 = u1 - ne1_fd.template div<BN>(u1) * (uint32_t) dst_rows.ne1;
            if (dst_rows.w) {
                simd<uint32_t, BN> wo = simd<uint32_t, BN>(i1) * (uint32_t) dst_rows.w_nb1 +
                                        simd<uint32_t, BN>(i2) * (uint32_t) dst_rows.w_nb2;
                wt = gather<float, BN>((const float *) dst_rows.w, wo, cm);
            }
        }

        // One k step at a time (grouped_gemm_core): the format's stored bits for the MR rows, and the 16 k
        // pairs x NW columns of packed B per dpas column tile, one 2D block message each (without 2D loads,
        // one block load per packed row, cut into the tiles in registers). A second stage in flight
        // spilled 7 KB of the 256 registers and ran 1.6x slower; the other threads of the XVE hide the
        // load latency instead. With KS > 1 the K split of the joint_matrix kernel is reproduced for
        // bit-identical output (a second set of accumulators); KS == 1 sums the whole K in one, which is
        // a different f32 rounding order and frees the 4 KB of registers the second set holds.
        constexpr int KPB = F::qk / GROUPED_GEMM_QK;
        auto step = [&](const int kb, const int j) SYCL_ESIMD_FUNCTION { core.step(sl, bp, Npad, K, b0, kb, j); };
        grouped_gemm_esimd::for_k_steps<KPB, F::spelled>(bpr, step);

        // column c of the tile: MR consecutive floats of one dst row. Unrolled, so c indexes the
        // accumulators at compile time; a runtime index sends them all to private memory.
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col = core.column(c);
            const int n = tile.n0 + c;
            if (dst_rows.w) {
                float * out = (float *) (dst_rows.base + i2[c] * dst_rows.nb2) + m0;
                simd<uint32_t, 16> off(0, sizeof(float));
#pragma unroll
                for (int u = 0; u < MR / 16; ++u) {
                    atomic_update<atomic_op::fadd, float, 16>(out + u * 16, off,
                                                              col.template select<16, 1>(u * 16) * (float) wt[c]);
                }
            } else if (dst_rows.map) {
                float * out = (float *) (dst_rows.base + (size_t) r1[c] * dst_rows.nb1 + i2[c] * dst_rows.nb2) + m0;
                block_store<float, MR>(out, col, element_aligned_tag{});
            } else {
                block_store<float, MR>(dst + (size_t) n * M + m0, col, element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{ sycl::ext::intel::experimental::grf_size<std::is_same_v<A, grouped_gemm_xe2_16> ? 128 : 256> };
    }
};

// silu(gate) * up of two weights of one type over the same routes (ggml_swiglu_split, with the limit of
// ggml_swiglu_clamp): each thread streams the packed B once through both weights and writes only the product.
template <typename block_q_t, typename T, bool AOS, typename A> struct grouped_gemm_glu_esimd_kernel {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;

    const char *                        gate;
    const char *                        up;
    size_t                              expert_stride;
    const ggml_sycl_grouped_gemm_tile * tiles;
    const T *                           packed;
    int                                 M;
    int                                 Npad;
    int                                 K;
    float                               limit;
    ggml_sycl_grouped_gemm_rows         dst_rows;
    ggml_sycl_esimd::esimd_fastdiv      ne1_fd;  // dst_rows.ne1

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<A>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<2> it) const {
        using namespace sycl::ext::intel::esimd;
        constexpr int MR  = A::MR;
        constexpr int NW  = A::NW;
        constexpr int BN  = GGML_SYCL_GROUPED_GEMM_BN;
        constexpr int NT  = BN / NW;
        constexpr int KPB = F::qk / GROUPED_GEMM_QK;

        if constexpr (F::slm_bytes > 0) {
            slm_init<F::slm_bytes>();
            F::init_slm();
        }
        const int t  = it.get_global_id(0);
        const int m0 = (int) it.get_global_id(1) * MR;
        const ggml_sycl_grouped_gemm_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return;
        }
        const int    b0     = t * BN;
        const int    bpr    = K / F::qk;
        const size_t expert = (size_t) tile.expert * expert_stride;
        using slice         = grouped_gemm_esimd::slice<MR, typename A::HW, true>;
        const slice sg = { (const uint8_t *) gate + expert, M, bpr, M * bpr, m0, AOS, F::bytes };
        const slice su = { (const uint8_t *) up + expert, M, bpr, M * bpr, m0, AOS, F::bytes };
        const uint32_t * bp = (const uint32_t *) packed;

        grouped_gemm_core<F, T, A, NT, 1, false> cg;
        grouped_gemm_core<F, T, A, NT, 1, false> cu;
        cg.init(K / GROUPED_GEMM_QK);
        cu.init(K / GROUPED_GEMM_QK);

        const int          ncols = tile.n1 - tile.n0;
        simd_mask<BN>      cm    = simd<int32_t, BN>(0, 1) < ncols;
        const int32_t *    mp    = (const int32_t *) (dst_rows.map + tile.n0);
        simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
        simd<int32_t, BN>  r1 = gather<int32_t, BN>(mp, mo, cm);
        simd<int32_t, BN>  i2 = gather<int32_t, BN>(mp + 1, mo, cm);
        simd<uint32_t, BN> u1 = r1;
        r1                    = u1 - ne1_fd.template div<BN>(u1) * (uint32_t) dst_rows.ne1;

        auto step = [&](const int kb, const int j) SYCL_ESIMD_FUNCTION {
            simd<uint32_t, 16 * NW> b[NT];
            cg.load_tiles(b, bp, Npad, K, b0, kb);
            {
                typename F::raw r;
                cg.load_a(r, sg, kb, j);
                cg.mul_tiles(r, b);
            }
            {
                typename F::raw r;
                cu.load_a(r, su, kb, j);
                cu.mul_tiles(r, b);
            }
        };
        grouped_gemm_esimd::for_k_steps<KPB, F::spelled>(bpr, step);

#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> g = cg.column(c);
            simd<float, MR> u = cu.column(c);
            // without a limit it is infinite, and these change nothing
            g                 = min(g, simd<float, MR>(limit));
            u                 = max(min(u, simd<float, MR>(limit)), simd<float, MR>(-limit));
            simd<float, MR> e = sycl::ext::intel::esimd::exp(simd<float, MR>(-g));
            g                 = g / (e + 1.0f);
            float * out = (float *) (dst_rows.base + (size_t) r1[c] * dst_rows.nb1 + i2[c] * dst_rows.nb2) + m0;
            block_store<float, MR>(out, simd<float, MR>(g * u), element_aligned_tag{});
        }
    }

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{ sycl::ext::intel::experimental::grf_size<A::MR == 8 && A::L2D ? 128 : 256> };
    }
};

// Dense (single matrix) dequant GEMM: a thread owns MR weight rows x NT * NW columns over the whole K (or one K
// range), so one decode feeds NT dpas column tiles. Threads go in groups of GM row blocks with all column tiles
// of the group together, so concurrent threads share weight rows in L2 instead of streaming the whole weight
// per column tile.
template <typename block_q_t, typename T, bool AOS, typename A, int NT> struct dense_gemm_esimd_kernel {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;

    const char * weights;
    const T *    packed;
    float *      dst;
    int          M;
    int          N;
    int          Npad;
    int          K;
    int          ntiles;  // column tiles of N
    int          GM;
    int          KR;  // K ranges over separate threads; > 1 adds them atomically into a zeroed dst
    ggml_sycl_esimd::esimd_fastdiv grp_fd, gm_fd, last_fd, kr_fd;  // GM * column tiles, GM, row blocks of the last group, KR

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<A>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<2> it) const {
        using namespace sycl::ext::intel::esimd;
        constexpr int MR  = A::MR;
        constexpr int BNT = NT * A::NW;
        constexpr int KPB = F::qk / GROUPED_GEMM_QK;

        if constexpr (F::slm_bytes > 0) {
            // the format's lookup table; a work-group is one thread, so nothing else writes it
            slm_init<F::slm_bytes>();
            F::init_slm();
        }

        const int mblocks = M / MR;
        const int kr      = it.get_global_id(0);
        const int gid     = it.get_global_id(1);
        const int grp     = grp_fd.div(gid);
        const int in      = gid - grp * GM * ntiles;
        const int left    = mblocks - grp * GM;
        const int gm      = GM < left ? GM : left;
        const int t       = (GM <= left ? gm_fd : last_fd).div(in);
        const int mb      = grp * GM + in - t * gm;
        const int m0      = mb * MR;
        const int n0      = t * BNT;
        const int ncols   = BNT < N - n0 ? BNT : N - n0;

        // Keeping rows is slower here on reordered weights: up to 1.2x without a spill (q3_K, B60)
        constexpr bool KEEP = AOS && F::dense_keep;
        const int      bpr  = K / F::qk;
        const grouped_gemm_esimd::slice<MR, typename A::HW, KEEP> sl = { (const uint8_t *) weights, M, bpr, M * bpr, m0,
                                                                         AOS, F::bytes };
        // K range of this thread, in whole stored blocks
        const int kb_begin = kr_fd.div(kr * bpr) * KPB;
        const int kb_end   = kr_fd.div((kr + 1) * bpr) * KPB;

        grouped_gemm_core<F, T, A, NT, 1, true> core;
        core.init(kb_end - kb_begin);
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            core.step(sl, (const uint32_t *) packed, Npad, K, n0, kb, kb % KPB);
        }

        // unrolled, so c indexes the accumulators at compile time
#pragma unroll
        for (int c = 0; c < BNT; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col = core.column(c);
            float *         out = dst + (size_t) (n0 + c) * M + m0;
            if (KR > 1) {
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

// the weights' surfaces: 2D block loads (SoA with L2D) want 64-byte aligned bases, the dword gathers 4
static bool grouped_gemm_esimd_weights_ok(const char * w, const size_t expert_stride, const bool l2d) {
    const size_t a = l2d ? 64 : 4;
    return (uintptr_t) w % a == 0 && expert_stride % a == 0;
}

// 0 off, 1 on (default), 2 on with the joint_matrix kernel's K-split order reproduced (bit-identical output)
static int ggml_sycl_grouped_gemm_esimd_mode() {
    return g_ggml_sycl_mmid_esimd;
}

#if GGML_SYCL_GROUPED_GEMM_ESIMD_NW == 8
bool ggml_sycl_grouped_gemm_esimd_enabled() {
#    if defined(GGML_SYCL_SUPPORT_XMX)
    return g_ggml_sycl_enable_esimd && ggml_sycl_grouped_gemm_esimd_mode() != 0;
#    else
    return false;
#    endif
}
#endif

template <typename block_q_t, typename T, bool AOS, typename A>
static void grouped_gemm_esimd_launch(const char *                        src0_dd,
                                      size_t                              expert_stride,
                                      const ggml_sycl_grouped_gemm_tile * tiles,
                                      const T *                           packed,
                                      float *                             dst,
                                      int                                 M,
                                      int                                 Npad,
                                      int                                 K,
                                      const ggml_sycl_grouped_gemm_rows & dst_rows,
                                      int64_t                             n_tiles,
                                      dpct::queue_ptr                     stream) {
    const ggml_sycl_esimd::esimd_fastdiv ne1_fd(std::max<int64_t>(dst_rows.ne1, 1));
    if (ggml_sycl_grouped_gemm_esimd_mode() == 2) {
        const sycl::nd_range<2> range({ (size_t) n_tiles, (size_t) (M / A::MR) }, { 1, 1 });
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, GGML_SYCL_GROUPED_GEMM_KSPLIT, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, dst_rows, ne1_fd });
    } else {
        using F  = grouped_gemm_esimd_a<block_q_t, A::MR>;
        using A1 = std::conditional_t<!AOS && F::rows16 && A::L2D, grouped_gemm_xe2_16, A>;
        const sycl::nd_range<2> range({ (size_t) n_tiles, (size_t) (M / A1::MR) }, { 1, 1 });
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A1>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, dst_rows, ne1_fd });
    }
}

template <int NW> using grouped_gemm_arch_of = std::conditional_t<NW == 16, grouped_gemm_xe2, grouped_gemm_xehpg>;

// the shapes the kernel takes: whole row groups and stored blocks, every K-split range non-empty
// (also in mode 1, so both modes take the same shapes)
template <typename block_q_t, typename A> static bool grouped_gemm_esimd_shape_ok(int M, int K, bool reordered) {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;
    return M % A::MR == 0 && F::ok(K, !reordered && !F::plain) && K >= GROUPED_GEMM_QK * GGML_SYCL_GROUPED_GEMM_KSPLIT;
}

template <typename block_q_t, typename T, typename A>
static bool grouped_gemm_esimd_run(const char *                        src0_dd,
                                   size_t                              expert_stride,
                                   const ggml_sycl_grouped_gemm_tile * tiles,
                                   const T *                           packed,
                                   float *                             dst,
                                   int                                 M,
                                   int                                 Npad,
                                   int                                 K,
                                   const ggml_sycl_grouped_gemm_rows & dst_rows,
                                   bool                                reordered,
                                   int64_t                             n_tiles,
                                   dpct::queue_ptr                     stream) {
    // B is read with 2D block loads, which want 64-byte aligned surfaces and pitches, or with 16-byte
    // aligned block loads of whole tiles
    // a plain format's bytes are the same in both layouts: it is read as the reorder one, a 2D surface
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;
    reordered = reordered || F::plain;
    if (!grouped_gemm_esimd_shape_ok<block_q_t, A>(M, K, reordered) ||
        !grouped_gemm_esimd_weights_ok(src0_dd, expert_stride, reordered && A::L2D) || ((uintptr_t) packed % 64) != 0 ||
        Npad % 16 != 0) {
        return false;
    }
    if (F::plain || reordered) {
        grouped_gemm_esimd_launch<block_q_t, T, false, A>(src0_dd, expert_stride, tiles, packed, dst, M, Npad, K,
                                                          dst_rows, n_tiles, stream);
    } else if constexpr (!F::plain) {
        grouped_gemm_esimd_launch<block_q_t, T, true, A>(src0_dd, expert_stride, tiles, packed, dst, M, Npad, K,
                                                         dst_rows, n_tiles, stream);
    }
    return true;
}

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char *                        src0_dd,
                                  size_t                              expert_stride,
                                  const ggml_sycl_grouped_gemm_tile * tiles,
                                  const T *                           packed,
                                  float *                             dst,
                                  int                                 M,
                                  int                                 Npad,
                                  int                                 K,
                                  const ggml_sycl_grouped_gemm_rows & dst_rows,
                                  bool                                reordered,
                                  int64_t                             n_tiles,
                                  dpct::queue_ptr                     stream) {
    static_assert(grouped_gemm_esimd_a<block_q_t>::supported == ggml_sycl_grouped_gemm_esimd_has<block_q_t>,
                  "the header's format list and the formats implemented here must agree");
    static_assert(NW == 8 || NW == 16, "the dpas widths of Xe-HPG and of Xe2 / Xe-HPC");
    return grouped_gemm_esimd_run<block_q_t, T, grouped_gemm_arch_of<NW>>(
        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, dst_rows, reordered, n_tiles, stream);
}

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_glu_esimd(const char *                        gate,
                                      const char *                        up,
                                      size_t                              expert_stride,
                                      const ggml_sycl_grouped_gemm_tile * tiles,
                                      const T *                           packed,
                                      int                                 M,
                                      int                                 Npad,
                                      int                                 K,
                                      float                               limit,
                                      const ggml_sycl_grouped_gemm_rows & dst_rows,
                                      bool                                reordered,
                                      int64_t                             n_tiles,
                                      dpct::queue_ptr                     stream) {
    using A = grouped_gemm_arch_of<NW>;
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;
    if constexpr (A::L2D && F::glu_rows > 0) {
        using A1  = std::conditional_t<F::glu_rows == 8, grouped_gemm_xe2_8, grouped_gemm_xe2_16>;
        reordered = reordered || F::plain;
        if ((!reordered && !F::glu_aos) || ggml_sycl_grouped_gemm_esimd_mode() != 1 || !dst_rows.map ||
            !grouped_gemm_esimd_shape_ok<block_q_t, A>(M, K, reordered) ||
            !grouped_gemm_esimd_weights_ok(gate, expert_stride, reordered) ||
            !grouped_gemm_esimd_weights_ok(up, expert_stride, reordered) || ((uintptr_t) packed % 64) != 0 ||
            Npad % 16 != 0) {
            return false;
        }
        const sycl::nd_range<2> range({ (size_t) n_tiles, (size_t) (M / A1::MR) }, { 1, 1 });
        const ggml_sycl_esimd::esimd_fastdiv ne1_fd(std::max<int64_t>(dst_rows.ne1, 1));
        if (reordered) {
            stream->parallel_for(range, grouped_gemm_glu_esimd_kernel<block_q_t, T, false, A1>{
                                            gate, up, expert_stride, tiles, packed, M, Npad, K, limit, dst_rows, ne1_fd });
        } else if constexpr (F::glu_aos) {
            stream->parallel_for(range, grouped_gemm_glu_esimd_kernel<block_q_t, T, true, A1>{
                                            gate, up, expert_stride, tiles, packed, M, Npad, K, limit, dst_rows, ne1_fd });
        }
        return true;
    } else {
        return false;
    }
}

#define GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, T, NW)                                               \
    template bool ggml_sycl_grouped_gemm_esimd<block_q_t, T, NW>(                                     \
        const char *, size_t, const ggml_sycl_grouped_gemm_tile *, const T *, float *, int, int, int, \
        const ggml_sycl_grouped_gemm_rows &, bool, int64_t, dpct::queue_ptr);                         \
    template bool ggml_sycl_grouped_gemm_glu_esimd<block_q_t, T, NW>(                                 \
        const char *, const char *, size_t, const ggml_sycl_grouped_gemm_tile *, const T *, int, int, int, float, \
        const ggml_sycl_grouped_gemm_rows &, bool, int64_t, dpct::queue_ptr);
#define GROUPED_GEMM_ESIMD_INSTANCE(block_q_t)                                                  \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::half, GGML_SYCL_GROUPED_GEMM_ESIMD_NW) \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16, GGML_SYCL_GROUPED_GEMM_ESIMD_NW)
GROUPED_GEMM_ESIMD_INSTANCE(block_q8_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq4_nl)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq4_xs)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq3_s)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq3_xxs)
GROUPED_GEMM_ESIMD_INSTANCE(block_q3_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q2_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q6_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q5_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q4_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q4_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_q4_1)
GROUPED_GEMM_ESIMD_INSTANCE(block_q5_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_q5_1)
GROUPED_GEMM_ESIMD_INSTANCE(block_q1_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_q2_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_mxfp4)
GROUPED_GEMM_ESIMD_INSTANCE(block_nvfp4)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_xxs)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_xs)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_s)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq1_s)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq1_m)
GROUPED_GEMM_ESIMD_INSTANCE(sycl::half)
GROUPED_GEMM_ESIMD_INSTANCE(sycl::ext::oneapi::bfloat16)

// the dense kernel is Xe2 / Xe-HPC only (2D block loads): built in the 16-wide translation unit alone, so
// its kernels stay out of the device image Xe-HPG builds (see the top of this file)
#if GGML_SYCL_GROUPED_GEMM_ESIMD_NW == 16
template <typename block_q_t, typename T, bool AOS, int MR, int NT>
static void dense_gemm_esimd_launch(const char * weights, const T * packed, float * dst, int M, int N, int Npad, int K,
                                    int gm, int kr, dpct::queue_ptr stream) {
    using A                    = grouped_gemm_arch<ggml_sycl_xmx::xe2, MR>;
    const int               nt = (N + NT * A::NW - 1) / (NT * A::NW);
    const int               mb = M / MR;
    const sycl::nd_range<2> range({ (size_t) kr, (size_t) nt * mb }, { 1, 1 });
    if (kr > 1) {
        stream->memset(dst, 0, (size_t) M * N * sizeof(float));
    }
    stream->parallel_for(
        range, dense_gemm_esimd_kernel<block_q_t, T, AOS, A, NT>{ weights, packed, dst, M, N, Npad, K, nt, gm, kr,
                                                                    ggml_sycl_esimd::esimd_fastdiv((uint64_t) gm * nt), ggml_sycl_esimd::esimd_fastdiv(gm),
                                                                    ggml_sycl_esimd::esimd_fastdiv(mb % gm ? mb % gm : gm), ggml_sycl_esimd::esimd_fastdiv(kr) });
}

// 32 x 64 tiles (16 x 64 where M is a multiple of 16 but not of 32). A 256-GRF thread takes 4 of the 8 slots of
// an XVE: 160 XVEs x 4 = 640 threads in flight on a B60; at 320 tiles or fewer, auto splits K instead when
// each range keeps at least 8 stored blocks.
template <typename block_q_t>
bool ggml_sycl_dense_gemm_esimd_supported(const char * weights, int M, int K, bool reordered) {
    using F32 = grouped_gemm_esimd_a<block_q_t, 32>;
    using F16 = grouped_gemm_esimd_a<block_q_t, 16>;
    static_assert(!F32::plain, "the dense kernel takes quantized weights");
    const int  mr = M % 32 == 0 ? 32 : 16;
    const bool ok = mr == 32 ? F32::ok(K, !reordered) : F16::ok(K, !reordered);
    return M > 0 && M % mr == 0 && ok && K >= GROUPED_GEMM_QK && grouped_gemm_esimd_weights_ok(weights, 0, reordered);
}

template <typename block_q_t, typename T>
bool ggml_sycl_dense_gemm_esimd(const char * weights, const T * packed, float * dst, int M, int N, int Npad, int K,
                                bool reordered, dpct::queue_ptr stream) {
    using F32 = grouped_gemm_esimd_a<block_q_t, 32>;
    constexpr int NT     = 4;
    const int     ntiles = (N + NT * 16 - 1) / (NT * 16);
    const int     mr     = M % 32 == 0 ? 32 : 16;
    if (!ggml_sycl_dense_gemm_esimd_supported<block_q_t>(weights, M, K, reordered) || N <= 0 ||
        ((uintptr_t) packed % 64) != 0 || Npad % 16 != 0 || N > Npad) {
        return false;
    }
    const int gm = std::clamp(g_ggml_sycl_dense_esimd_gm, 1, M / mr);
    // auto splits K at 320 tiles or fewer, into ranges of >= 8 stored blocks (rows of < 16 blocks stay whole) on
    // separate threads, summed with atomics
    const int64_t tiles = (int64_t) (M / mr) * ntiles;
    int           kr    = g_ggml_sycl_dense_esimd_kranges >= 1 ?
                              g_ggml_sycl_dense_esimd_kranges :
                              (int) std::min<int64_t>(4, std::max<int64_t>(1, 640 / tiles));
    kr                  = std::clamp(kr, 1, std::max(1, std::min(4, (K / F32::qk) / 8)));
    if (mr == 32) {
        if (reordered) {
            dense_gemm_esimd_launch<block_q_t, T, false, 32, NT>(weights, packed, dst, M, N, Npad, K, gm, kr, stream);
        } else {
            dense_gemm_esimd_launch<block_q_t, T, true, 32, NT>(weights, packed, dst, M, N, Npad, K, gm, kr, stream);
        }
    } else {
        if (reordered) {
            dense_gemm_esimd_launch<block_q_t, T, false, 16, NT>(weights, packed, dst, M, N, Npad, K, gm, kr, stream);
        } else {
            dense_gemm_esimd_launch<block_q_t, T, true, 16, NT>(weights, packed, dst, M, N, Npad, K, gm, kr, stream);
        }
    }
    return true;
}

#define DENSE_GEMM_ESIMD_INSTANCE_T(block_q_t, T)                                                                  \
    template bool ggml_sycl_dense_gemm_esimd<block_q_t, T>(const char *, const T *, float *, int, int, int, int, bool, \
                                                           dpct::queue_ptr);
#define DENSE_GEMM_ESIMD_INSTANCE(block_q_t)                                                              \
    template bool ggml_sycl_dense_gemm_esimd_supported<block_q_t>(const char *, int, int, bool); \
    DENSE_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::half)                                            \
    DENSE_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16)
DENSE_GEMM_ESIMD_INSTANCE(block_q8_0)
DENSE_GEMM_ESIMD_INSTANCE(block_iq4_nl)
DENSE_GEMM_ESIMD_INSTANCE(block_iq4_xs)
DENSE_GEMM_ESIMD_INSTANCE(block_iq3_s)
DENSE_GEMM_ESIMD_INSTANCE(block_iq3_xxs)
DENSE_GEMM_ESIMD_INSTANCE(block_q3_K)
DENSE_GEMM_ESIMD_INSTANCE(block_q2_K)
DENSE_GEMM_ESIMD_INSTANCE(block_q6_K)
DENSE_GEMM_ESIMD_INSTANCE(block_q5_K)
DENSE_GEMM_ESIMD_INSTANCE(block_q4_K)
DENSE_GEMM_ESIMD_INSTANCE(block_q4_0)
DENSE_GEMM_ESIMD_INSTANCE(block_q4_1)
DENSE_GEMM_ESIMD_INSTANCE(block_q5_0)
DENSE_GEMM_ESIMD_INSTANCE(block_q5_1)
DENSE_GEMM_ESIMD_INSTANCE(block_q1_0)
DENSE_GEMM_ESIMD_INSTANCE(block_q2_0)
DENSE_GEMM_ESIMD_INSTANCE(block_mxfp4)
DENSE_GEMM_ESIMD_INSTANCE(block_nvfp4)
DENSE_GEMM_ESIMD_INSTANCE(block_iq2_xxs)
DENSE_GEMM_ESIMD_INSTANCE(block_iq2_xs)
DENSE_GEMM_ESIMD_INSTANCE(block_iq2_s)
DENSE_GEMM_ESIMD_INSTANCE(block_iq1_s)
DENSE_GEMM_ESIMD_INSTANCE(block_iq1_m)
#undef DENSE_GEMM_ESIMD_INSTANCE
#undef DENSE_GEMM_ESIMD_INSTANCE_T
#endif // GGML_SYCL_GROUPED_GEMM_ESIMD_NW == 16

#endif // GGML_SYCL_GROUPED_GEMM_DECODERS_ONLY
