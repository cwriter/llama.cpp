#include "fused-gemm-esimd.hpp"
#include "grouped-gemm-core.hpp"
#include "iq4nl-bits.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// One thread owns MR rows of one expert's weight and one BN-wide tile of the schedule, over the
// whole K. Per k step (32 values) it loads the rows' stored bits, dequantizes them in registers to
// the f16 A operand of dpas (RC = 8 rows x 16 k, row major) and multiplies it with the packed B,
// which is already the dpas VNNI operand: [K/2][Npad][2] halves, NW columns a dpas.
//
// The joint_matrix kernel dequantizes into SLM and reads it back in the same sub-group, which is
// staging, not sharing; dpas takes registers, so that round trip and its barriers are gone here.
// Its K split over GGML_SYCL_GG_KSPLIT sub-groups is reproduced as sequential K ranges summed in
// the same ascending order as its tile_c reduction, and every format below rounds A exactly as its
// fg_reorder_a stage does, so the output is the same bits.
//
// A weight format is a gg_esimd_a<block, MR> with: raw, the stored bits of the MR rows for one k
// step; load(), which fetches them from the expert's slice in either layout (gg_esimd::slice); and
// decode(), the f16 A of one row group.
// It reads the same streams at the same offsets as the fg_reorder_a stage of its format.
//
namespace gg_esimd {

// T (f16 or bf16) of the f32 product code * scale, each row's scale over its 16 values of a k half: the
// expression the joint_matrix stages evaluate before E::make rounds it
template <typename T = sycl::half>
ESIMD_INLINE simd<T, GG_RC * 16> scale_half(simd<float, GG_RC * 16> v, simd<float, GG_RC> d) {
    v *= d.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
    return v;
}

// 16 packed bytes a row; byte j holds k = j in its low and k = 16 + j in its high nibble (the order
// of fg_decode_iq4_xs and of the iq4_nl stage). The codebook values come from bit logic on the
// dwords (iq4nl_codes_to_int8), the low nibbles' as k half 0 and the high nibbles' as k half 1, each
// [row][16]. It replaced a 256-entry SLM table of value pairs and its one gather a byte.
template <typename T> ESIMD_INLINE simd<T, GG_RC * GG_QK> iq4_codes(simd<uint32_t, GG_RC * 4> q) {
    simd<uint32_t, GG_RC * 4> lo, hi;
    iq4nl_codes_to_int8(q, lo, hi);
    simd<T, GG_RC * GG_QK> v;
    v.template select<GG_RC * 16, 1>(0)          = lo.template bit_cast_view<int8_t>();
    v.template select<GG_RC * 16, 1>(GG_RC * 16) = hi.template bit_cast_view<int8_t>();
    return v;
}
// the int8 A operand of a row group, [row][32 k]: the low nibbles' 16 values, then the high nibbles'
ESIMD_INLINE simd<int8_t, GG_RC * GG_QK> iq4_i8(simd<uint32_t, GG_RC * 4> q) {
    simd<uint32_t, GG_RC * 4> lo, hi;
    iq4nl_codes_to_int8(q, lo, hi);
    simd<uint32_t, GG_RC * 8> a;
    auto                      am = a.template bit_cast_view<uint32_t, GG_RC, 8>();
    am.template select<GG_RC, 1, 4, 1>(0, 0) = lo.template bit_cast_view<uint32_t, GG_RC, 4>();
    am.template select<GG_RC, 1, 4, 1>(0, 4) = hi.template bit_cast_view<uint32_t, GG_RC, 4>();
    return a.template bit_cast_view<int8_t>();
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
ESIMD_INLINE simd<float, GG_RC * GG_QK> byte_codes(simd<uint32_t, GG_RC * 8> q) {
    auto                       bm = q.template bit_cast_view<uint8_t, GG_RC, GG_QK>();
    simd<float, GG_RC * GG_QK> v;
    v.template select<GG_RC * 16, 1>(0)          = bm.template select<GG_RC, 1, 16, 1>(0, 0);
    v.template select<GG_RC * 16, 1>(GG_RC * 16) = bm.template select<GG_RC, 1, 16, 1>(0, 16);
    return v;
}

// T (f16 or bf16) of d * code - m in f32, each row's d and m over its 16 values of a k half: the expression of
// the K-quant stages with a min
template <typename T = sycl::half>
ESIMD_INLINE simd<T, GG_RC * 16> scale_min_half(simd<float, GG_RC * 16> v, simd<float, GG_RC> d,
                                                         simd<float, GG_RC> m) {
    v = v * d.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0) - m.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
    return v;
}

// the two k halves of a row group, the code bytes times one (d, m) per row and half
template <typename T = sycl::half>
ESIMD_INLINE a_vals<T> halves_dm(simd<uint32_t, GG_RC * 8> q, simd<float, GG_RC> d0, simd<float, GG_RC> m0,
                                simd<float, GG_RC> d1, simd<float, GG_RC> m1, const float bias = 0.0f) {
    simd<float, GG_RC * GG_QK> c = byte_codes(q);
    if (bias != 0.0f) {
        c -= bias;
    }
    a_vals<T> v;
    v.template select<GG_RC * 16, 1>(0)          = scale_min_half<T>(c.template select<GG_RC * 16, 1>(0), d0, m0);
    v.template select<GG_RC * 16, 1>(GG_RC * 16) = scale_min_half<T>(c.template select<GG_RC * 16, 1>(GG_RC * 16), d1, m1);
    return v;
}

// a row group's 32 values from grid dwords (byte b of entry e is k = 4e + b) and a sign dword per
// row (bit k negates k), times d: the expression of the iq3 stages
template <typename T = sycl::half>
ESIMD_INLINE a_vals<T> grid_signed(simd<uint32_t, GG_RC * 8> ge, simd<uint32_t, GG_RC> signs, simd<float, GG_RC> d) {
    auto                       gm = ge.template bit_cast_view<uint32_t, GG_RC, 8>();
    simd<uint32_t, GG_RC * 16> sg = signs.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
    simd<uint32_t, GG_RC * 16> k(0, 1);
    k &= 15;
    a_vals<T> v;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        simd<uint32_t, GG_RC * 4> eh = gm.template select<GG_RC, 1, 4, 1>(0, 4 * h);
        simd<float, GG_RC * 16>   f  = eh.template bit_cast_view<uint8_t>();
        f.merge(-f, ((sg >> (k + 16 * h)) & 1) != 0);
        v.template select<GG_RC * 16, 1>(h * GG_RC * 16) = scale_half<T>(f, d);
    }
    return v;
}

// grid_signed with a scale per k half: d0 for values 0..15, d1 for 16..31 (iq2_s)
template <typename T = sycl::half>
ESIMD_INLINE a_vals<T> grid_signed2(simd<uint32_t, GG_RC * 8> ge, simd<uint32_t, GG_RC> signs, simd<float, GG_RC> d0,
                                   simd<float, GG_RC> d1) {
    auto                       gm = ge.template bit_cast_view<uint32_t, GG_RC, 8>();
    simd<uint32_t, GG_RC * 16> sg = signs.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
    simd<uint32_t, GG_RC * 16> k(0, 1);
    k &= 15;
    a_vals<T> v;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        simd<uint32_t, GG_RC * 4> eh = gm.template select<GG_RC, 1, 4, 1>(0, 4 * h);
        simd<float, GG_RC * 16>   f  = eh.template bit_cast_view<uint8_t>();
        f.merge(-f, ((sg >> (k + 16 * h)) & 1) != 0);
        v.template select<GG_RC * 16, 1>(h * GG_RC * 16) = scale_half<T>(f, h == 0 ? d0 : d1);
    }
    return v;
}

// int8 A operand of a row group from grid dwords ([row][8 entries], byte b of entry e is k = 4e + b) and a sign
// dword per row (bit k negates k): the same values as grid_signed before its scale, as [row][32 k] int8. Four bytes
// at a time: (b ^ 0xff) + 1 negates a byte without a carry out of it, as no grid value is 0.
ESIMD_INLINE simd<int8_t, GG_RC * GG_QK> grid_signed_i8(simd<uint32_t, GG_RC * 8> ge, simd<uint32_t, GG_RC> signs) {
    simd<uint32_t, GG_RC * 8> sg = signs.template replicate_vs_w_hs<GG_RC, 1, 8, 0>(0);
    simd<uint32_t, GG_RC * 8> e(0, 1);
    e &= 7;
    simd<uint32_t, GG_RC * 8> m = (sg >> (e * 4)) & 0xfu;
    simd<uint32_t, GG_RC * 8> x = (m | (m << 7) | (m << 14) | (m << 21)) & 0x01010101u; // bit i to byte i
    simd<uint32_t, GG_RC * 8> v = (ge ^ (x * 0xffu)) + x;
    return v.template bit_cast_view<int8_t>();
}
} // namespace gg_esimd

template <typename block_q_t, int MR = GG_MR> struct gg_esimd_a;

// the format has the int8 A decode (decode_i8, scale_i8) of the int8 XMX GEMMs
template <typename F, typename = void> inline constexpr bool gg_has_i8 = false;
template <typename F> inline constexpr bool gg_has_i8<F, std::void_t<decltype(F::int8)>> = F::int8;

// [qs 32][d], one block a k step
template <int MR> struct gg_esimd_a<block_q8_0, MR> {
    static constexpr int  qk        = QK8_0;
    static constexpr bool whole     = true;  // decode_all() for the whole tile
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q;
        gg_esimd::simd<uint16_t, MR>     d;
    };
    static constexpr gg_esimd::field QS = { 0, QK8_0, 2 }, D = { QK8_0, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        r.q = s.template rows<8>(QS, kb, 0);
        r.d = s.u16(D, kb, 0);
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        gg_esimd::simd<uint32_t, GG_RC * 8> q = r.q.template select<GG_RC * 8, 1>(g * GG_RC * 8);
        return q.template bit_cast_view<int8_t>();
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) {
        gg_esimd::simd<uint16_t, MR> d = r.d;
        return gg_esimd::simd<sycl::half, MR>(d.template bit_cast_view<sycl::half>());
    }
    // all MR x 32 quants at once: int8 -> half, times the row's scale. q * d needs at most 19
    // significant bits, so the f32 product the joint_matrix stage rounds to half is exact and one
    // correctly rounded half multiply gives the same bits. bf16 rounds the f32 product once.
    template <typename T = sycl::half> static ESIMD_INLINE gg_esimd::simd<T, MR * GG_QK> decode_all(raw & r) {
        using namespace gg_esimd;
        simd<sycl::half, MR> dh = r.d.template bit_cast_view<sycl::half>();
        if constexpr (std::is_same_v<T, sycl::half>) {
            simd<sycl::half, MR * GG_QK> av = r.q.template bit_cast_view<int8_t>();
            av *= dh.template replicate_vs_w_hs<MR, 1, GG_QK, 0>(0);
            return av;
        } else {
            simd<float, MR * GG_QK> av = r.q.template bit_cast_view<int8_t>();
            simd<float, MR>         df = dh;
            av *= df.template replicate_vs_w_hs<MR, 1, GG_QK, 0>(0);
            return av;
        }
    }
};

// [qs 16][d], one block a k step
template <int MR> struct gg_esimd_a<block_iq4_nl, MR> {
    static constexpr int  qk        = QK4_NL;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 4>  q;
        gg_esimd::simd<sycl::half, MR>    d;
    };
    static constexpr gg_esimd::field QS = { 0, QK4_NL / 2, 2 }, D = { QK4_NL / 2, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K / 2 >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace gg_esimd;
        r.q                     = s.template rows<4>(QS, kb, 0);
        simd<uint16_t, MR> d = s.u16(D, kb, 0);
        r.d                     = d.template bit_cast_view<sycl::half>();
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        return gg_esimd::iq4_i8(r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4));
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    // the codebook values are integers below 128, exact in half, and d * value has at most 18
    // significant bits: one correctly rounded half multiply is the stage's f32 product rounded
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        a_halves                v  = iq4_codes<sycl::half>(r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4));
        simd<sycl::half, GG_RC> dg = r.d.template select<GG_RC, 1>(g * GG_RC);
        if constexpr (std::is_same_v<T, sycl::half>) {
            simd<sycl::half, GG_RC * 16> dr = dg.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            v.template select<GG_RC * 16, 1>(0) *= dr;
            v.template select<GG_RC * 16, 1>(GG_RC * 16) *= dr;
            return v;
        } else {
            // the codes are exact in f32 too: the f32 product rounded once to bf16
            simd<float, GG_RC * GG_QK> f  = v;
            simd<float, GG_RC>         df = dg;
            simd<float, GG_RC * 16>    dr = df.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            f.template select<GG_RC * 16, 1>(0) *= dr;
            f.template select<GG_RC * 16, 1>(GG_RC * 16) *= dr;
            return f;
        }
    }
};

// [qs 16][qh 4][d 2], one block a k step. Byte j holds k = j (low nibble) and k = 16 + j (high nibble), bit k
// of qh the fifth bit of k; the value is the 5-bit code minus 16, times d
template <int MR> struct gg_esimd_a<block_q5_0, MR> {
    static constexpr int  qk        = QK5_0;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 4> q;
        gg_esimd::simd<uint32_t, MR>     qh;
        gg_esimd::simd<sycl::half, MR>   d;
    };
    static constexpr gg_esimd::field QS = { 0, QK5_0 / 2, 6 }, QH = { QK5_0 / 2, 4, 2 }, D = { QK5_0 / 2 + 4, 2, 0 };
    // the SoA qs stream is a 2D surface: its row pitch K / 2 must be at least 64 bytes
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K / 2 >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace gg_esimd;
        r.q                  = s.template rows<4>(QS, kb, 0);
        r.qh                 = s.u32(QH, kb, 0);
        simd<uint16_t, MR> d = s.u16(D, kb, 0);
        r.d                  = d.template bit_cast_view<sycl::half>();
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        using namespace gg_esimd;
        simd<uint32_t, GG_RC * 16> b   = r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC>      qhr = r.qh.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 16> qh  = qhr.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
        simd<uint32_t, GG_RC * 16> k(0, 1);
        k &= 15;
        simd<int32_t, GG_RC * 16> lo = simd<int32_t, GG_RC * 16>((b & 0xfu) | (((qh >> k) & 1u) << 4)) - 16;
        simd<int32_t, GG_RC * 16> hi = simd<int32_t, GG_RC * 16>((b >> 4) | (((qh >> (k + 16)) & 1u) << 4)) - 16;
        simd<int8_t, GG_RC * GG_QK> a;
        auto                        am = a.template bit_cast_view<int8_t, GG_RC, GG_QK>();
        am.template select<GG_RC, 1, 16, 1>(0, 0)  = lo.template bit_cast_view<int32_t, GG_RC, 16>();
        am.template select<GG_RC, 1, 16, 1>(0, 16) = hi.template bit_cast_view<int32_t, GG_RC, 16>();
        return a;
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    // codes -16..15 are exact in half and d * code has at most 16 significant bits: one correctly rounded half
    // multiply is the stage's f32 product rounded
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<uint32_t, GG_RC * 16> b   = r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC>      qhr = r.qh.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 16> qh  = qhr.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
        simd<uint32_t, GG_RC * 16> k(0, 1);
        k &= 15;
        simd<int32_t, GG_RC * 16> lo = simd<int32_t, GG_RC * 16>((b & 0xfu) | (((qh >> k) & 1u) << 4)) - 16;
        simd<int32_t, GG_RC * 16> hi = simd<int32_t, GG_RC * 16>((b >> 4) | (((qh >> (k + 16)) & 1u) << 4)) - 16;
        simd<sycl::half, GG_RC>      dg = r.d.template select<GG_RC, 1>(g * GG_RC);
        a_vals<T>                    v;
        if constexpr (std::is_same_v<T, sycl::half>) {
            simd<sycl::half, GG_RC * 16> dr = dg.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            v.template select<GG_RC * 16, 1>(0)          = simd<sycl::half, GG_RC * 16>(lo) * dr;
            v.template select<GG_RC * 16, 1>(GG_RC * 16) = simd<sycl::half, GG_RC * 16>(hi) * dr;
        } else {
            simd<float, GG_RC>      df = dg;
            simd<float, GG_RC * 16> dr = df.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            v.template select<GG_RC * 16, 1>(0)          = simd<float, GG_RC * 16>(lo) * dr;
            v.template select<GG_RC * 16, 1>(GG_RC * 16) = simd<float, GG_RC * 16>(hi) * dr;
        }
        return v;
    }
};

// [d 2][qs 16] per 64 values, AoS only: k step kb is half kb % 2 of block kb / 2, two dwords of 16 2-bit codes, k
// value (code - 1) * d. Codes -1..2 times a half d are exact in half, as the stage's f32 product rounded
template <int MR> struct gg_esimd_a<block_q2_0, MR> {
    static constexpr int  qk        = QK2_0;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 2> q;
        gg_esimd::simd<sycl::half, MR>   d;
    };
    static constexpr gg_esimd::field QS = { 0, QK2_0 / 4, 2 }, D = { QK2_0 / 4, 2, 0 };
    static bool ok(const int K, const bool) { return K % qk == 0; }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace gg_esimd;
        const int ib         = kb / 2;
        r.q                  = s.template rows<2>(QS, ib, 8 * (kb % 2));
        simd<uint16_t, MR> d = s.u16(D, ib, 0);
        r.d                  = d.template bit_cast_view<sycl::half>();
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        using namespace gg_esimd;
        const simd<uint32_t, GG_RC * 16> sh = simd<uint32_t, 16>(0, 2).template replicate<GG_RC>();
        simd<int8_t, GG_RC * GG_QK>      a;
        auto                             am = a.template bit_cast_view<int8_t, GG_RC, GG_QK>();
        auto half = [&](auto hc) SYCL_ESIMD_FUNCTION {
            constexpr int              h  = decltype(hc)::value;
            simd<uint32_t, GG_RC>      w  = r.q.template select<GG_RC, 2>(g * GG_RC * 2 + h);
            simd<uint32_t, GG_RC * 16> wr = w.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            simd<int32_t, GG_RC * 16>  c  = simd<int32_t, GG_RC * 16>((wr >> sh) & 3u) - 1;
            am.template select<GG_RC, 1, 16, 1>(0, 16 * h) = c.template bit_cast_view<int32_t, GG_RC, 16>();
        };
        static_for<0, 2>::run(half);
        return a;
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        const simd<uint32_t, GG_RC * 16> sh = simd<uint32_t, 16>(0, 2).template replicate<GG_RC>();
        // codes -1..2 times a half d are exact in half, and in f32, which bf16 then rounds once
        using M = std::conditional_t<std::is_same_v<T, sycl::half>, sycl::half, float>;
        simd<M, GG_RC>                   dg = r.d.template select<GG_RC, 1>(g * GG_RC);
        simd<M, GG_RC * 16>              dr = dg.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
        a_vals<T>                        v;
        auto half = [&](auto hc) SYCL_ESIMD_FUNCTION {
            constexpr int              h  = decltype(hc)::value;
            simd<uint32_t, GG_RC>      w  = r.q.template select<GG_RC, 2>(g * GG_RC * 2 + h);
            simd<uint32_t, GG_RC * 16> wr = w.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            simd<int32_t, GG_RC * 16>  c  = simd<int32_t, GG_RC * 16>((wr >> sh) & 3u) - 1;
            v.template select<GG_RC * 16, 1>(h * GG_RC * 16) = simd<M, GG_RC * 16>(c) * dr;
        };
        static_for<0, 2>::run(half);
        return v;
    }
};

// [qs 64][qh 8][scales 8][d 2] per 256 values; k step j of a superblock is sub-block j. Its grid entry l (8 values)
// is iq2s_grid[qs[4 j + l] | 2 bits of qh[j]], value k negated where bit k of the sign dword qs[32 + 4 j ..] is set,
// values 0..15 times d * (0.5 + low scale nibble) / 4 and 16..31 with the high nibble, in f32 as the stage computes it
template <int MR> struct gg_esimd_a<block_iq2_s, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // the 1024-entry, 8-byte grid in SLM, read by every lane (as iq3_s keeps its grid)
    static constexpr int  slm_bytes = 1024 * 8;
    static ESIMD_INLINE void init_slm() {
        using namespace gg_esimd;
#pragma unroll
        for (int i = 0; i < 2048; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>((const uint32_t *) iq2s_grid + i));
        }
    }
    struct raw {
        gg_esimd::simd<uint32_t, MR> q;     // the sub-block's 4 grid bytes
        gg_esimd::simd<uint32_t, MR> qh;    // its qh byte
        gg_esimd::simd<uint32_t, MR> signs; // its 32 sign bits
        gg_esimd::simd<float, MR>    d0;
        gg_esimd::simd<float, MR>    d1;
    };
    struct sb_t {
        gg_esimd::simd<float, MR>    d;
        gg_esimd::simd<uint32_t, MR> sc0; // scale bytes 0..3
        gg_esimd::simd<uint32_t, MR> sc1; // scale bytes 4..7
    };
    static constexpr gg_esimd::field QS = { 0, QK_K / 4, 2 }, QH = { QK_K / 4, QK_K / 32, 2 + QK_K / 4 },
                                     SC = { QK_K / 4 + QK_K / 32, QK_K / 32, 2 + QK_K / 4 + QK_K / 32 },
                                     D  = { QK_K / 4 + QK_K / 16, 2, 0 };
    static bool ok(const int K, const bool) { return K % qk == 0; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d   = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sc0 = s.u32(SC, ib, 0);
        sb.sc1 = s.u32(SC, ib, 4);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int ib = kb / 8;
        r.q     = s.template rows<1>(QS, ib, 4 * j);
        r.signs = s.template rows<1>(QS, ib, QK_K / 8 + 4 * j);
        r.qh    = (s.u32(QH, ib, 4 * (j / 4)) >> (8 * (j % 4))) & 0xffu;
        const simd<uint32_t, MR> sc = ((j < 4 ? sb.sc0 : sb.sc1) >> (8 * (j % 4))) & 0xffu;
        r.d0 = sb.d * (0.5f + simd<float, MR>(sc & 0xfu)) * 0.25f;
        r.d1 = sb.d * (0.5f + simd<float, MR>(sc >> 4)) * 0.25f;
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<uint32_t, GG_RC>     qr  = r.q.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 4> qb  = qr.template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC>     hr  = r.qh.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 4> h4  = hr.template replicate_vs_w_hs<GG_RC, 1, 4, 0>(0);
        simd<uint32_t, GG_RC * 4> sh  = simd<uint32_t, 4>(simd<int32_t, 4>(8, -2)).template replicate<GG_RC>();
        simd<uint32_t, GG_RC * 4> idx = qb | ((h4 << sh) & 0x300u);
        // the two dwords of each 8-byte entry
        simd<uint32_t, GG_RC * 8> off = idx.template replicate_vs_w_hs<GG_RC * 4, 1, 2, 0>(0) * 8u +
                                        simd<uint32_t, 2>(0, 4).template replicate<GG_RC * 4>();
        simd<uint32_t, GG_RC * 8> ge  = slm_gather<uint32_t, GG_RC * 8>(off);
        return grid_signed2<T>(ge, r.signs.template select<GG_RC, 1>(g * GG_RC), r.d0.template select<GG_RC, 1>(g * GG_RC),
                            r.d1.template select<GG_RC, 1>(g * GG_RC));
    }
};

// [qs 128][d 2][scales_h 2][scales_l 4] per 256 values; k step ib8 of a superblock is sub-block ib8
template <int MR> struct gg_esimd_a<block_iq4_xs, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // int16 codes and f32 products: d * (scale - 32) * value can need 24 significant bits, more
    // than a half multiply keeps
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 4> q;
        gg_esimd::simd<float, MR>        d;
    };
    struct sb_t {
        gg_esimd::simd<float, MR>    d;
        gg_esimd::simd<uint32_t, MR> sh; // scales_h
        gg_esimd::simd<uint32_t, MR> sl; // scales_l, 4 bytes
    };
    static constexpr gg_esimd::field QS = { 0, QK_K / 2, 8 }, D = { QK_K / 2, 2, 0 }, SH = { QK_K / 2 + 2, 2, 2 },
                                     SL = { QK_K / 2 + 4, 4, 4 };
    static bool ok(const int K, const bool) { return K % qk == 0; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d  = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sh = s.u16(SH, ib, 0);
        sb.sl = s.u32(SL, ib, 0);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        r.q = s.template rows<4>(QS, kb / 8, 16 * j);
        // d * (6-bit scale - 32), in f32 as the stage computes it
        simd<int32_t, MR> sc = simd<int32_t, MR>(((sb.sl >> (4 * j)) & 0xf) | (((sb.sh >> (2 * j)) & 3) << 4)) - 32;
        r.d = sb.d * simd<float, MR>(sc);
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        return gg_esimd::iq4_i8(r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4));
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<int16_t, GG_RC * GG_QK> c  = iq4_codes<int16_t>(r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4));
        simd<float, GG_RC>           dg = r.d.template select<GG_RC, 1>(g * GG_RC);
        a_vals<T>                    v;
        v.template select<GG_RC * 16, 1>(0)          = scale_half<T>(c.template select<GG_RC * 16, 1>(0), dg);
        v.template select<GG_RC * 16, 1>(GG_RC * 16) = scale_half<T>(c.template select<GG_RC * 16, 1>(GG_RC * 16), dg);
        return v;
    }
};

// [qs 64][qh 8][signs 32][d 2, scales 4] per 256 values. Value k of sub-block ib8 is byte k % 4 of
// grid entry k / 4, the entry index being qs[k / 4] with bit 8 from qh bit k / 4, negated where bit
// k of the sub-block's sign dword is set; times d * (1 + 2 * 4-bit scale)
template <int MR> struct gg_esimd_a<block_iq3_s, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // the 512-entry grid in SLM, read by every lane: the global gather of it cost 2.4x the kernel
    static constexpr int  slm_bytes = 512 * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace gg_esimd;
#pragma unroll
        for (int i = 0; i < 512; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq3s_grid + i));
        }
    }
    struct raw {
        gg_esimd::simd<uint32_t, MR * 2> q;     // [row][8 qs bytes]
        gg_esimd::simd<uint32_t, MR>     qh;    // the sub-block's qh byte
        gg_esimd::simd<uint32_t, MR>     signs; // the sub-block's 32 sign bits
        gg_esimd::simd<float, MR>        d;
    };
    // d and the scale bytes are a block's, kept over its k steps; the sign dword and the qh byte of
    // a k step are a 2D load each at that step's column, so no register is picked by a runtime index
    struct sb_t {
        gg_esimd::simd<float, MR>    d;
        gg_esimd::simd<uint32_t, MR> sc; // the 4 scale bytes
    };
    // the SoA stream {d, scales} is d and scales of the block in AoS, which are not adjacent there: MS
    // reads the scales at their SoA offset 2 in the stream, which is AoS offset 2 past 104
    static constexpr int             META = QK_K / 4 + QK_K / 32 + QK_K / 8;
    static constexpr gg_esimd::field QS = { 0, QK_K / 4, 2 }, QH = { QK_K / 4, QK_K / 32, 2 + QK_K / 4 },
                                     SG = { QK_K / 4 + QK_K / 32, QK_K / 8, 2 + QK_K / 4 + QK_K / 32 },
                                     MD = { META, 2 + IQ3S_N_SCALE, 0 }, MS = { META, 2 + IQ3S_N_SCALE, META };
    // the SoA qh and signs streams are 2D surfaces: their row pitches must be 16-byte aligned
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || ((K / QK_K * 8) % 16 == 0 && K / QK_K * 8 >= 64));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
        simd<uint16_t, MR> dh = s.u16(MD, ib, 0);
        simd<uint32_t, MR> s0 = s.u16(MS, ib, 2);
        simd<uint32_t, MR> s1 = s.u16(MS, ib, 4);
        sb.d  = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sc = s0 | (s1 << 16);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int ib = kb / 8;
        r.q     = s.template rows<2>(QS, ib, 8 * j);
        r.qh    = (s.template rows<1>(QH, ib, 4 * (j / 4)) >> (8 * (j % 4))) & 0xffu;
        r.signs = s.template rows<1>(SG, ib, 4 * j);
        r.d     = sb.d * simd<float, MR>(simd<int32_t, MR>(1 + 2 * ((sb.sc >> (4 * j)) & 0xf)));
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        using namespace gg_esimd;
        simd<uint16_t, GG_RC * 8> qb = r.q.template select<GG_RC * 2, 1>(g * GG_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC>     qr = r.qh.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 8> qh = qr.template replicate_vs_w_hs<GG_RC, 1, 8, 0>(0);
        simd<uint32_t, GG_RC * 8> j(0, 1);
        j &= 7;
        simd<uint32_t, GG_RC * 8> idx = simd<uint32_t, GG_RC * 8>(qb) | (((qh >> j) & 1) << 8);
        return grid_signed_i8(slm_gather<uint32_t, GG_RC * 8>(idx * 4), r.signs.template select<GG_RC, 1>(g * GG_RC));
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        // the 8 grid entries of each of the row group's rows
        simd<uint16_t, GG_RC * 8> qb = r.q.template select<GG_RC * 2, 1>(g * GG_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC>     qr = r.qh.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC * 8> qh = qr.template replicate_vs_w_hs<GG_RC, 1, 8, 0>(0);
        simd<uint32_t, GG_RC * 8> j(0, 1);
        j &= 7;
        simd<uint32_t, GG_RC * 8> idx = simd<uint32_t, GG_RC * 8>(qb) | (((qh >> j) & 1) << 8);
        simd<uint32_t, GG_RC * 8> ge  = slm_gather<uint32_t, GG_RC * 8>(idx * 4);
        return grid_signed<T>(ge, r.signs.template select<GG_RC, 1>(g * GG_RC), r.d.template select<GG_RC, 1>(g * GG_RC));
    }
};

// The K-quants and iq3_xxs: a 256-value superblock, k step j its sub-block j. Their value bytes for
// a k step are one rectangle of a stream, in k order after a shift and a mask per dword; scales,
// mins and d are the block's and are loaded once per block.

// [qs 128][scales 12][dm]: value l of sub-block j is nibble j & 1 of byte 32 (j / 2) + l, times
// dall * scale_j, minus dmin * min_j (6-bit scale and min, get_scale_min_k4)
template <int MR> struct gg_esimd_a<block_q4_K, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q;
        gg_esimd::simd<float, MR>        d, m;
    };
    struct sb_t {
        gg_esimd::simd<uint32_t, MR> sc[3]; // the 12 scale bytes
        gg_esimd::simd<float, MR>    dall, dmin;
    };
    static constexpr gg_esimd::field QS = { 0, QK_K / 2, 16 }, SC = { QK_K / 2, K_SCALE_SIZE, 4 },
                                     DM = { QK_K / 2 + K_SCALE_SIZE, 4, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || gg_esimd::surface_ok(K / 2)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib, const gg_esimd::field & sc = SC,
                                     const gg_esimd::field & dmf = DM) {
        using namespace gg_esimd;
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
    static ESIMD_INLINE void scale_min(sb_t & sb, const int j, gg_esimd::simd<float, MR> & d,
                                       gg_esimd::simd<float, MR> & m) {
        using namespace gg_esimd;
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
        using namespace gg_esimd;
        r.q = (s.template rows<8>(QS, kb / 8, 32 * (j / 2)) >> (4 * (j & 1))) & 0x0F0F0F0Fu;
        scale_min(sb, j, r.d, r.m);
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<float, GG_RC> d = r.d.template select<GG_RC, 1>(g * GG_RC), m = r.m.template select<GG_RC, 1>(g * GG_RC);
        return halves_dm<T>(r.q.template select<GG_RC * 8, 1>(g * GG_RC * 8), d, m, d, m);
    }
};

// [qs 128][qh 32][scales 12][dm]: q4_K plus bit j of qh byte l as 16
template <int MR> struct gg_esimd_a<block_q5_K, MR> {
    using q4                        = gg_esimd_a<block_q4_K, MR>;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    using raw  = typename q4::raw;
    using sb_t = typename q4::sb_t;
    static constexpr gg_esimd::field QS = { 0, QK_K / 2, 48 }, QH = { QK_K / 2, QK_K / 8, 16 },
                                     SC = { QK_K / 2 + QK_K / 8, K_SCALE_SIZE, 4 },
                                     DM = { QK_K / 2 + QK_K / 8 + K_SCALE_SIZE, 4, 0 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (gg_esimd::surface_ok(K / 2) && gg_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) { q4::load_sb(sb, s, ib, SC, DM); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int                 ib = kb / 8;
        simd<uint32_t, MR * 8> qh = s.template rows<8>(QH, ib, 0);
        r.q = ((s.template rows<8>(QS, ib, 32 * (j / 2)) >> (4 * (j & 1))) & 0x0F0F0F0Fu) |
              (((qh >> j) & 0x01010101u) << 4);
        q4::scale_min(sb, j, r.d, r.m);
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) { return q4::template decode<g, T>(r); }
};

// [ql 128][qh 64][scales 16][d]: sub-block j is quarter r = j % 4 of half h = j / 4; value l is
// nibble r >> 1 of ql byte 64h + 32 (r & 1) + l with bits 2r, 2r+1 of qh byte 32h + l above it,
// minus 32, times d * the int8 scale 2j + l / 16
template <int MR> struct gg_esimd_a<block_q6_K, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q;
        gg_esimd::simd<float, MR>        d0, d1; // per k half
    };
    struct sb_t {
        gg_esimd::simd<uint32_t, MR> sc[4]; // the 16 int8 scales
        gg_esimd::simd<float, MR>    d;
    };
    static constexpr gg_esimd::field QL = { 0, QK_K / 2, 0 }, QH = { QK_K / 2, QK_K / 4, QK_K / 2 },
                                     SC = { QK_K / 2 + QK_K / 4, QK_K / 16, QK_K / 2 + QK_K / 4 },
                                     D = { QK_K / 2 + QK_K / 4 + QK_K / 16, 2, QK_K / 2 + QK_K / 4 + QK_K / 16 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (gg_esimd::surface_ok(K / 2) && gg_esimd::surface_ok(K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int ib = kb / 8, h = j / 4, q = j % 4;
        simd<uint32_t, MR * 8> ql = s.template rows<8>(QL, ib, 64 * h + 32 * (q & 1));
        simd<uint32_t, MR * 8> qh = s.template rows<8>(QH, ib, 32 * h);
        r.q = ((ql >> (4 * (q >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * q)) & 0x03030303u) << 4);
        // scales 2j and 2j + 1: bytes 2 (j % 2) and 2 (j % 2) + 1 of dword j / 2, sign extended
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<int32_t, MR>  s0 = simd<int32_t, MR>(w << (24 - 16 * (j % 2))) >> 24;
        simd<int32_t, MR>  s1 = simd<int32_t, MR>(w << (16 - 16 * (j % 2))) >> 24;
        r.d0 = sb.d * simd<float, MR>(s0);
        r.d1 = sb.d * simd<float, MR>(s1);
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<float, GG_RC> z = 0.0f;
        return halves_dm<T>(r.q.template select<GG_RC * 8, 1>(g * GG_RC * 8), r.d0.template select<GG_RC, 1>(g * GG_RC), z,
                         r.d1.template select<GG_RC, 1>(g * GG_RC), z, 32.0f);
    }
};

// [qs 64][scales 16][dm]: value l of sub-block j is bits 2 (j % 4) of byte 32 (j / 4) + l, times
// d * (scale & 15), minus dmin * (scale >> 4), scale byte 2j + l / 16
template <int MR> struct gg_esimd_a<block_q2_K, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q;
        gg_esimd::simd<float, MR>        d0, m0, d1, m1;
    };
    struct sb_t {
        gg_esimd::simd<uint32_t, MR> sc[4];
        gg_esimd::simd<float, MR>    d, dmin;
    };
    static constexpr gg_esimd::field QS = { 0, QK_K / 4, QK_K / 16 }, SC = { QK_K / 4, QK_K / 16, 0 },
                                     DM = { QK_K / 4 + QK_K / 16, 4, QK_K / 4 + QK_K / 16 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || gg_esimd::surface_ok(K / 4)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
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
        using namespace gg_esimd;
        r.q = (s.template rows<8>(QS, kb / 8, 32 * (j / 4)) >> (2 * (j % 4))) & 0x03030303u;
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<uint32_t, MR> s0 = byte_of(w, 2 * (j % 2)), s1 = byte_of(w, 2 * (j % 2) + 1);
        r.d0 = sb.d * simd<float, MR>(s0 & 0xf);
        r.m0 = sb.dmin * simd<float, MR>(s0 >> 4);
        r.d1 = sb.d * simd<float, MR>(s1 & 0xf);
        r.m1 = sb.dmin * simd<float, MR>(s1 >> 4);
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        return halves_dm<T>(r.q.template select<GG_RC * 8, 1>(g * GG_RC * 8), r.d0.template select<GG_RC, 1>(g * GG_RC),
                         r.m0.template select<GG_RC, 1>(g * GG_RC), r.d1.template select<GG_RC, 1>(g * GG_RC),
                         r.m1.template select<GG_RC, 1>(g * GG_RC));
    }
};

// [qs 64][hmask 32][scales 12][d]: q2_K's 2 bits, minus 4 where bit j of hmask byte l is clear,
// times d * (6-bit scale - 32), scale s = 2j + l / 16 split over bytes s % 8 and 8 + s % 4
template <int MR> struct gg_esimd_a<block_q3_K, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q;
        gg_esimd::simd<float, MR>        d0, d1;
    };
    struct sb_t {
        gg_esimd::simd<uint32_t, MR> sc[4]; // 12 scale bytes, sc[3] unused
        gg_esimd::simd<float, MR>    d;
    };
    static constexpr gg_esimd::field QS = { 0, QK_K / 4, QK_K / 8 }, HM = { QK_K / 4, QK_K / 8, 0 },
                                     SC = { QK_K / 4 + QK_K / 8, 12, QK_K / 4 + QK_K / 8 },
                                     D = { QK_K / 4 + QK_K / 8 + 12, 2, QK_K / 4 + QK_K / 8 + 12 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (gg_esimd::surface_ok(K / 4) && gg_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        sb.sc[3] = 0;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale(sb_t & sb, const int sidx) {
        using namespace gg_esimd;
        simd<uint32_t, MR> lo = (byte_of(dword_of(sb.sc, (sidx % 8) / 4), sidx % 4) >> (4 * (sidx / 8))) & 0xf;
        simd<uint32_t, MR> hi = (byte_of(sb.sc[2], sidx % 4) >> (2 * (sidx / 4))) & 3;
        return sb.d * simd<float, MR>(simd<int32_t, MR>(lo | (hi << 4)) - 32);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int                 ib = kb / 8;
        simd<uint32_t, MR * 8> hm = s.template rows<8>(HM, ib, 0);
        r.q = ((s.template rows<8>(QS, ib, 32 * (j / 4)) >> (2 * (j % 4))) & 0x03030303u) |
              (((hm >> j) & 0x01010101u) << 2);
        r.d0 = scale(sb, 2 * j);
        r.d1 = scale(sb, 2 * j + 1);
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<float, GG_RC> z = 0.0f;
        return halves_dm<T>(r.q.template select<GG_RC * 8, 1>(g * GG_RC * 8), r.d0.template select<GG_RC, 1>(g * GG_RC), z,
                         r.d1.template select<GG_RC, 1>(g * GG_RC), z, 4.0f);
    }
};

// [qs 96][d]: per sub-block j, 8 grid indices at 8j and an aux dword at 64 + 4j whose 4 x 7 bits
// are sign bytes of ksigns_iq2xs and whose top 4 bits scale d * (0.5 + s) * 0.5. ksigns_iq2xs[i] is
// i with the parity of its 7 bits as bit 7, so the sign bytes are computed, not looked up.
template <int MR> struct gg_esimd_a<block_iq3_xxs, MR> {
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // the 256-entry grid, a read-only table in SLM
    static constexpr int  slm_bytes = 256 * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace gg_esimd;
#pragma unroll
        for (int i = 0; i < 256; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq3xxs_grid + i));
        }
    }
    struct raw {
        gg_esimd::simd<uint32_t, MR * 2> q;   // [row][8 grid indices]
        gg_esimd::simd<uint32_t, MR>     aux;
        gg_esimd::simd<float, MR>        d;
    };
    struct sb_t {
        gg_esimd::simd<float, MR> d;
    };
    static constexpr gg_esimd::field QS = { 0, 3 * QK_K / 8, 2 }, D = { 3 * QK_K / 8, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || gg_esimd::surface_ok(K / QK_K * 96)); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace gg_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace gg_esimd;
        const int ib = kb / 8;
        r.q   = s.template rows<2>(QS, ib, 8 * j);
        r.aux = s.template rows<1>(QS, ib, 64 + 4 * j);
        r.d   = sb.d * (0.5f + simd<float, MR>(r.aux >> 28)) * 0.5f;
    }
    // int8 A (GGML_SYCL_MMID_INT8): a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = true;
    template <int g> static ESIMD_INLINE gg_esimd::simd<int8_t, GG_RC * GG_QK> decode_i8(raw & r) {
        using namespace gg_esimd;
        simd<uint32_t, GG_RC * 8> qb = r.q.template select<GG_RC * 2, 1>(g * GG_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC * 8> ge = slm_gather<uint32_t, GG_RC * 8>(qb * 4);
        simd<uint32_t, GG_RC>     ax = r.aux.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC>     sg = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, GG_RC> si = (ax >> (7 * il)) & 127;
            sg |= (si | ((cbit(si) & 1) << 7)) << (8 * il);
        }
        return grid_signed_i8(ge, sg);
    }
    static ESIMD_INLINE gg_esimd::simd<float, MR> scale_i8(raw & r) { return r.d; }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        simd<uint32_t, GG_RC * 8> qb = r.q.template select<GG_RC * 2, 1>(g * GG_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GG_RC * 8> ge = slm_gather<uint32_t, GG_RC * 8>(qb * 4);
        simd<uint32_t, GG_RC>     ax = r.aux.template select<GG_RC, 1>(g * GG_RC);
        simd<uint32_t, GG_RC>     sg = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, GG_RC> si = (ax >> (7 * il)) & 127;
            sg |= (si | ((cbit(si) & 1) << 7)) << (8 * il);
        }
        return grid_signed<T>(ge, sg, r.d.template select<GG_RC, 1>(g * GG_RC));
    }
};

// T is the dpas operand type, sycl::half or bfloat16: the type B is packed in. A is decoded straight
// into T, so a bf16 A is the f32 decode rounded once, at the cost of an f16 one. AOS: the weight
// is in the canonical block layout rather than the reorder (SoA) one. A: the gg_arch built for.
template <typename block_q_t, int KS, typename T, bool AOS, typename A, bool share = false> struct grouped_gemm_esimd_kernel {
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
            slm_init<F::slm_bytes>();
            if constexpr (share) {
                if (it.get_local_id(0) == 0) {
                    F::init_slm();
                }
                barrier();
            } else {
                F::init_slm();
            }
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
    const size_t count = (size_t) n_tiles * (M / A::MR);
    const sycl::nd_range<1> range(count, 1);
    if (ggml_sycl_grouped_gemm_esimd_mode() == 2) {
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, GGML_SYCL_GG_KSPLIT, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, tight, dst_rows });
        return;
    }
    // Share a 1 KiB IQ lookup table across eight independent output tiles.
    if constexpr (A::NW == 16 && std::is_same_v<T, sycl::half> && gg_esimd_a<block_q_t, A::MR>::slm_bytes == 1024) {
        if (count % 8 == 0) {
            stream->parallel_for(sycl::nd_range<1>(count, 8), grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A, true>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, tight, dst_rows });
            return;
        }
    }
    stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A>{
                                    src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, tight, dst_rows });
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

// ---------------------------------------------------------------------------------------------------------------
// int8 XMX variant of the grouped GEMM for the iq4 formats (GGML_SYCL_MMID_INT8, prototype).
//
// The iq4 codes decode straight to the int8 dpas A operand (iq4nl_codes_to_int8), with no conversion and no
// per-value scale. B is src1 quantized per 32 values of a column, as q8_0: [K/4][Npad] dwords of 4 int8 along k,
// and one f32 scale per (k step, column). One k step is one int8 dpas per row group and column tile (8 x 16 x 32),
// whose int32 result is scaled by the row's weight scale times the column's activation scale into the f32
// accumulator. Xe2 / Xe-HPC only (2D block loads, dpas width 16).
// SPAN: k values per B scale. 32 rescales every k step (GGML_SYCL_MMID_INT8=1). 256 (=2) defers it: B has one scale
// per column and 256 k, so within a span only the weight scale changes. iq4_xs: its 6-bit sub-scale (ls - 32) is an
// integer and folds into an int32 sum, S += p * (ls - 32), and its d is per superblock, so the f32 rescale runs once
// a superblock: acc += S * d[row] * db[col]. iq4_nl: d is per k step, so T += p * d[row] in f32 each step and the
// column scale once a span: acc += T * db[col]. |S| <= 127 * 127 * 32 * 8 < 2^31.
// Where an int8 GEMM reads its B (GGML_SYCL_MMID_INT8, 32-value scales), for the NT column tiles of a thread:
//  packed (GATHER false): [K/4][Npad] dwords of 4 int8 along k and [K/32][Npad] scales, as the q8 packs write them;
//      with the two-part split each k step's 8 rows of the first plane are followed by its 8 rows of the second, so
//      one 16-row 2D load brings both
//  gathered (GATHER true): no packed copy; column n reads row (i1 % ne1) + i2 * ne1 of its route (map[n]) from rows
//      quantized once per token ([xrows][K/4] dwords, the second plane right after the first, [xrows][K/32] scales).
//      One gather a tile, its 16 columns x 8 consecutive dwords, comes back as [8 dwords][16 columns], the dpas
//      operand layout.
template <typename HW, int NW, int NT, bool SPLIT, bool GATHER> struct gg_i8_b {
    using u32v = sycl::ext::intel::esimd::simd<uint32_t, NW>;
    const uint32_t * q;
    const float *    d;
    int              Npad;
    int              K;
    int              b0;
    int64_t          xrows;
    u32v             qoff[GATHER ? NT : 1]; // byte offsets of the columns' rows
    u32v             doff[GATHER ? NT : 1];

    ESIMD_INLINE gg_i8_b(const uint32_t * q_, const float * d_, int Npad_, int K_, int b0_, const mmid_row_mapping * map,
                         int64_t ne1, int64_t xrows_, int ncols)
        : q(q_), d(d_), Npad(Npad_), K(K_), b0(b0_), xrows(xrows_) {
        using namespace sycl::ext::intel::esimd;
        if constexpr (GATHER) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                simd<uint32_t, NW>     c(nt * NW, 1);
                simd_mask<NW>          in = simd<int32_t, NW>(c) < ncols;
                simd<uint32_t, NW>     mo = (simd<uint32_t, NW>(b0) + c) * (uint32_t) sizeof(mmid_row_mapping);
                simd<int32_t, NW>      i1 = gather<int32_t, NW>((const int32_t *) map, mo, in);
                simd<int32_t, NW>      i2 = gather<int32_t, NW>((const int32_t *) map + 1, mo, in);
                simd<uint32_t, NW>     row = simd<uint32_t, NW>(i1 % simd<int32_t, NW>((int32_t) ne1)) +
                                         simd<uint32_t, NW>(i2) * (uint32_t) ne1;
                row.merge(simd<uint32_t, NW>(0u), !in);
                qoff[nt] = row * (uint32_t) K;          // K int8 a row
                doff[nt] = row * (uint32_t) (K / 32 * 4);
            }
        }
    }

    // k step kb: tile nt's first plane, second plane (SPLIT) and the columns' scales
    ESIMD_INLINE void load(int kb, int nt, sycl::ext::intel::esimd::simd<uint32_t, 8 * NW> & b,
                           sycl::ext::intel::esimd::simd<uint32_t, 8 * NW> & bl,
                           sycl::ext::intel::esimd::simd<float, NW> & db) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = ggml_sycl_xmx::esimd;
        if constexpr (GATHER) {
            b = gather<uint32_t, 8 * NW, 8>(q, qoff[nt] + (uint32_t) (kb * 32));
            if constexpr (SPLIT) {
                bl = gather<uint32_t, 8 * NW, 8>(q + (size_t) xrows * (K / 4), qoff[nt] + (uint32_t) (kb * 32));
            }
            db = gather<float, NW>(d, doff[nt] + (uint32_t) (kb * 4));
        } else {
            const unsigned bw = (unsigned) Npad * 4;
            if constexpr (SPLIT) {
                simd<uint32_t, 16 * NW> t = xmx::load_2d<HW, uint32_t, NW, 16>(q, bw - 1, K / 2 - 1, bw - 1, b0 + nt * NW,
                                                                               kb * 16);
                b  = t.template select<8 * NW, 1>(0);
                bl = t.template select<8 * NW, 1>(8 * NW);
            } else {
                b = xmx::load_2d<HW, uint32_t, NW, 8>(q, bw - 1, K / 4 - 1, bw - 1, b0 + nt * NW, kb * 8);
            }
            db = block_load<float, NW>(d + (size_t) kb * Npad + b0 + nt * NW, overaligned_tag<64>{});
        }
    }
};

// SPLIT (GGML_SYCL_MMID_INT8=3, SPAN 32): B carries a second int8 plane, the remainder of each value after its first
// int8 code at 1/254 of its step (fg_q8_bytes), right after the first plane; p = 254 p_hi + p_lo, and the stored
// scale is d / 254. |p| <= 127 * 127 * 32 * 255 < 2^31.
template <typename block_q_t, bool AOS, int SPAN = 32, bool SPLIT = false, bool GATHER = false> struct grouped_gemm_int8_esimd_kernel {
    using A = gg_xe2;
    using F = gg_esimd_a<block_q_t, A::MR>;

    const char *              src0_dd;
    size_t                    expert_stride;
    const ggml_sycl_gg_tile * tiles;
    const uint32_t *          bq;
    const float *             bd;
    float *                   dst;
    int                       M;
    int                       Npad;
    int                       K;
    bool                      tight;
    ggml_sycl_gg_rows         dst_rows;
    const mmid_row_mapping *  bmap  = nullptr; // GATHER: the batch columns' routes
    int64_t                   bne1  = 1;
    int64_t                   xrows = 0;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (fg_built<A::NW>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = ggml_sycl_xmx::esimd;
        constexpr int MR  = A::MR;
        constexpr int NW  = A::NW;
        constexpr int RC  = GG_RC;
        constexpr int RG  = MR / RC;
        constexpr int BN  = GGML_SYCL_GG_BN;
        constexpr int NT  = BN / NW;
        constexpr int KPB = F::qk / GG_QK;

        static_assert(gg_has_i8<F>, "the format has no int8 A decode");
        static_assert(SPAN == GG_QK || std::is_same_v<block_q_t, block_iq4_xs> || std::is_same_v<block_q_t, block_iq4_nl>,
                      "the deferred rescale is iq4 only");
        static_assert(!SPLIT || SPAN == GG_QK, "the two-part split has 32-value scales");
        if constexpr (F::slm_bytes > 0) {
            // the format's lookup table; a work-group is one thread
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

        const int                                 bpr = K / F::qk;
        const gg_esimd::slice<MR, typename A::HW> sl  = { (const uint8_t *) src0_dd + (size_t) tile.expert * expert_stride,
                                                          M, bpr, M * bpr, m0, AOS, (int) sizeof(block_q_t) };
        const int      nstep = K / GG_QK;
        const unsigned bw    = (unsigned) Npad * 4; // bytes of one packed B row (4 k a dword)

        simd<float, RC * NW> acc[RG][NT];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[g][nt] = 0.0f;
            }
        }

        const int          ncols = tile.n1 - tile.n0;
        simd_mask<BN>      cm    = simd<int32_t, BN>(0, 1) < ncols;
        simd<int32_t, BN>  i1 = 0, i2 = 0, r1 = 0;
        simd<float, BN>    wt = 0.0f;
        if (dst_rows.map) {
            const int32_t *    mp = (const int32_t *) (dst_rows.map + tile.n0);
            simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
            i1 = gather<int32_t, BN>(mp, mo, cm);
            i2 = gather<int32_t, BN>(mp + 1, mo, cm);
            r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);
            if (dst_rows.w) {
                simd<uint32_t, BN> wo = simd<uint32_t, BN>(i1) * (uint32_t) dst_rows.w_nb1 +
                                        simd<uint32_t, BN>(i2) * (uint32_t) dst_rows.w_nb2;
                wt = gather<float, BN>((const float *) dst_rows.w, wo, cm);
            }
        }

        constexpr int  KPS = SPAN / GG_QK; // k steps a B scale
        constexpr bool XS  = std::is_same_v<block_q_t, block_iq4_xs>;
        static_assert(SPAN == GG_QK || !XS || SPAN == QK_K, "iq4_xs folds its sub-scales over exactly one superblock");
        // the sums before the deferred rescale (SPAN > 32): int32 for iq4_xs, f32 for iq4_nl
        using part_t = std::conditional_t<XS, int32_t, float>;
        simd<part_t, RC * NW> part[SPAN > GG_QK ? RG : 1][SPAN > GG_QK ? NT : 1];

        static_assert(!GATHER || SPAN == GG_QK, "the deferred rescale reads packed B");
        const gg_i8_b<typename A::HW, NW, NT, SPLIT, GATHER> bsrc(bq, bd, Npad, K, b0, bmap, bne1, xrows, ncols);
        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            const int j = kb % KPB;
            if (j == 0) {
                F::load_sb(sb, sl, kb / KPB);
            }
            typename F::raw r;
            F::load(r, sb, sl, kb, j);

            // B: 8 dword rows (32 k) x NW columns per tile
            simd<uint32_t, 8 * NW> b[NT];
            simd<uint32_t, 8 * NW> bl[NT];
            const int js = kb % KPS;

            if constexpr (SPAN == GG_QK) {
                simd<float, NW> db[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    bsrc.load(kb, nt, b[nt], bl[nt], db[nt]);
                }
                simd<float, MR> da = F::scale_i8(r);
                auto row_group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                    constexpr int            g   = decltype(gc)::value;
                    simd<int8_t, RC * GG_QK> a8  = F::template decode_i8<g>(r);
                    simd<float, RC>          dg  = da.template select<RC, 1>(g * RC);
                    simd<float, RC * NW>     dar = dg.template replicate_vs_w_hs<RC, 1, NW, 0>(0);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<int8_t, 32 * NW>  b8 = b[nt].template bit_cast_view<int8_t>();
                        simd<int32_t, RC * NW> p  = xmx::dpas<8, RC, int32_t>(b8, a8);
                        if constexpr (SPLIT) {
                            simd<int8_t, 32 * NW> l8 = bl[nt].template bit_cast_view<int8_t>();
                            p = p * 254 + xmx::dpas<8, RC, int32_t>(l8, a8);
                        }
                        acc[g][nt] += simd<float, RC * NW>(p) * (dar * db[nt].template replicate<RC>());
                    }
                };
                gg_esimd::static_for<0, RG>::run(row_group);
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = xmx::load_2d<typename A::HW, uint32_t, NW, 8>(bq, bw - 1, K / 4 - 1, bw - 1, b0 + nt * NW, kb * 8);
                }
                if (js == 0) {
#pragma unroll
                    for (int g = 0; g < RG; ++g) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            part[g][nt] = 0;
                        }
                    }
                }
                // the weight scale of this k step: iq4_xs the integer sub-scale, iq4_nl d
                simd<part_t, MR> ws;
                if constexpr (XS) {
                    ws = simd<int32_t, MR>(((sb.sl >> (4 * j)) & 0xf) | (((sb.sh >> (2 * j)) & 3) << 4)) - 32;
                } else {
                    ws = r.d;
                }
                auto row_group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                    constexpr int            g   = decltype(gc)::value;
                    simd<int8_t, RC * GG_QK> a8  = F::template decode_i8<g>(r);
                    simd<part_t, RC>         wg  = ws.template select<RC, 1>(g * RC);
                    simd<part_t, RC * NW>    wr  = wg.template replicate_vs_w_hs<RC, 1, NW, 0>(0);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<int8_t, 32 * NW>  b8 = b[nt].template bit_cast_view<int8_t>();
                        simd<int32_t, RC * NW> p  = xmx::dpas<8, RC, int32_t>(b8, a8);
                        part[g][nt] += simd<part_t, RC * NW>(p) * wr;
                    }
                };
                gg_esimd::static_for<0, RG>::run(row_group);
                if (js == KPS - 1) {
                    simd<float, MR> dsb;
                    if constexpr (XS) {
                        dsb = sb.d;
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<float, NW> db = block_load<float, NW>(bd + (size_t) (kb / KPS) * Npad + b0 + nt * NW,
                                                                   overaligned_tag<64>{});
                        simd<float, RC * NW> dbr = db.template replicate<RC>();
#pragma unroll
                        for (int g = 0; g < RG; ++g) {
                            if constexpr (XS) {
                                simd<float, RC> dg = dsb.template select<RC, 1>(g * RC);
                                acc[g][nt] += simd<float, RC * NW>(part[g][nt]) *
                                              (dbr * dg.template replicate_vs_w_hs<RC, 1, NW, 0>(0));
                            } else {
                                acc[g][nt] += part[g][nt] * dbr;
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col;
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                col.template select<RC, 1>(g * RC) = acc[g][c / NW].template select<RC, NW>(c % NW);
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

// The paired gate/up GEMM of the fused MoE chain on the int8 XMX path (gate_up_esimd_kernel's work split: two threads
// a work-group, one per product, the up thread's accumulators to the gate thread through SLM). B is the int8 B of the
// grouped int8 GEMM (span 32). The gate thread's epilogue computes silu(gate) * up for its MR = 32 output rows, which
// are exactly one 32-value k step of the down GEMM's input, and stores it as the down GEMM's B:
//   Q8:  quantized per column in registers (amax / 127 over the 32 rows), [F/4][Npad] dwords and [F/32][Npad] scales,
//        the layout grouped_gemm_pack_b_q8 writes, for an int8 down GEMM
//   !Q8: f16 [F/2][Npad][2], gate_up_esimd_kernel's output, for an f16 down GEMM
// Columns past the tile's routes are 0.
// SPLIT: the input B and an int8 output carry the second plane of the two-part split (grouped_gemm_int8_esimd_kernel)
template <typename block_q_t, bool AOS, bool Q8, bool SPLIT = false, bool GATHER = false> struct gate_up_int8_esimd_kernel {
    using A = gg_xe2;
    using F = gg_esimd_a<block_q_t, A::MR>;
    static constexpr int SLM_X  = (F::slm_bytes + 63) / 64 * 64; // the exchange, past the format's table
    static constexpr int X_SIZE = GG_MR * GGML_SYCL_GG_BN * sizeof(float);

    const char *              gate;
    const char *              up;
    size_t                    expert_stride;
    const ggml_sycl_gg_tile * tiles;
    const uint32_t *          bq;
    const float *             bd;
    void *                    out_q;  // Q8: dwords; else f16 pairs
    float *                   out_d;  // Q8: scales
    int                       FR;     // rows of each product
    int                       K;
    int                       Npad;
    bool                      merged;
    const mmid_row_mapping *  bmap  = nullptr; // GATHER: the batch columns' routes
    int64_t                   bne1  = 1;
    int64_t                   xrows = 0;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (fg_built<A::NW>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = ggml_sycl_xmx::esimd;
        constexpr int MR  = A::MR;
        constexpr int NW  = A::NW;
        constexpr int RC  = GG_RC;
        constexpr int RG  = MR / RC;
        constexpr int BN  = GGML_SYCL_GG_BN;
        constexpr int NT  = BN / NW;
        constexpr int KPB = F::qk / GG_QK;
        static_assert(MR == 32, "the epilogue quantizes one 32-row down k step a thread");

        static_assert(gg_has_i8<F>, "the format has no int8 A decode");
        slm_init<SLM_X + X_SIZE>();
        if constexpr (F::slm_bytes > 0) {
            F::init_slm(); // both threads write the same table; each reads only after its own writes
        }
        const int q       = it.get_local_id(0); // 0 gate, 1 up
        const int mblocks = FR / MR;
        const int w       = it.get_group(0);
        const int t       = w / mblocks;
        const int m0      = (w % mblocks) * MR;

        const ggml_sycl_gg_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return;
        }
        const int b0 = t * BN;

        const int    bpr  = K / F::qk;
        const int    rows = merged ? 2 * FR : FR;
        const char * base = q == 0 ? gate : up;
        const gg_esimd::slice<MR, typename A::HW> sl = { (const uint8_t *) base + (size_t) tile.expert * expert_stride,
                                                         rows, bpr, rows * bpr, m0 + (merged && q == 1 ? FR : 0), AOS,
                                                         (int) sizeof(block_q_t) };
        const unsigned bw    = (unsigned) Npad * 4;
        const int      nstep = K / GG_QK;

        simd<float, RC * NW> acc[RG][NT];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[g][nt] = 0.0f;
            }
        }
        const gg_i8_b<typename A::HW, NW, NT, SPLIT, GATHER> bsrc(bq, bd, Npad, K, b0, bmap, bne1, xrows,
                                                                  tile.n1 - tile.n0);
        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            const int j = kb % KPB;
            if (j == 0) {
                F::load_sb(sb, sl, kb / KPB);
            }
            typename F::raw r;
            F::load(r, sb, sl, kb, j);
            simd<uint32_t, 8 * NW> b[NT];
            simd<uint32_t, 8 * NW> bl[NT];
            simd<float, NW>        db[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                bsrc.load(kb, nt, b[nt], bl[nt], db[nt]);
            }
            simd<float, MR> da = F::scale_i8(r);
            auto row_group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                constexpr int            g   = decltype(gc)::value;
                simd<int8_t, RC * GG_QK> a8  = F::template decode_i8<g>(r);
                simd<float, RC>          dg  = da.template select<RC, 1>(g * RC);
                simd<float, RC * NW>     dar = dg.template replicate_vs_w_hs<RC, 1, NW, 0>(0);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    simd<int8_t, 32 * NW>  b8 = b[nt].template bit_cast_view<int8_t>();
                    simd<int32_t, RC * NW> p  = xmx::dpas<8, RC, int32_t>(b8, a8);
                    if constexpr (SPLIT) {
                        simd<int8_t, 32 * NW> l8 = bl[nt].template bit_cast_view<int8_t>();
                        p = p * 254 + xmx::dpas<8, RC, int32_t>(l8, a8);
                    }
                    acc[g][nt] += simd<float, RC * NW>(p) * (dar * db[nt].template replicate<RC>());
                }
            };
            gg_esimd::static_for<0, RG>::run(row_group);
        }

        if (q == 1) {
#pragma unroll
            for (int g = 0; g < RG; ++g) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    slm_block_store<float, RC * NW>(SLM_X + (g * NT + nt) * RC * NW * 4, acc[g][nt]);
                }
            }
        }
        barrier();
        if (q == 1) {
            return;
        }

        // silu(g) * u as [row][column], columns past the routes 0
        const int     ncols = tile.n1 - tile.n0;
        simd_mask<BN> cm    = simd<int32_t, BN>(0, 1) < ncols;
        simd<float, MR * BN> v;
        auto                 vm = v.template bit_cast_view<float, MR, BN>();
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                simd<float, RC * NW> gt = acc[g][nt];
                simd<float, RC * NW> u  = slm_block_load<float, RC * NW>(SLM_X + (g * NT + nt) * RC * NW * 4);
                simd<float, RC * NW> sv = gt / (1.0f + exp(-gt)) * u;
                vm.template select<RC, 1, NW, 1>(g * RC, nt * NW) = sv.template bit_cast_view<float, RC, NW>();
            }
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            simd<float, BN> row = v.template select<BN, 1>(r * BN);
            row.merge(simd<float, BN>(0.0f), !cm);
            v.template select<BN, 1>(r * BN) = row;
        }
        if constexpr (Q8) {
            simd<float, BN> amax = 0.0f;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                simd<float, BN> x = v.template select<BN, 1>(r * BN);
                amax = max(amax, sycl::ext::intel::esimd::abs<float, BN>(x));
            }
            simd<float, BN> d  = amax * (1.0f / 127.0f);
            simd<float, BN> id = 0.0f;
            id.merge(1.0f / d, d != 0.0f);
            uint32_t * oq = (uint32_t *) out_q;
            const int  kq = m0 / 32; // the down GEMM's k step
            // round half away from zero, as sycl::round in the packs
            auto rnd = [](simd<float, BN> xs) SYCL_ESIMD_FUNCTION {
                simd<float, BN> ra = xs + 0.5f;
                ra.merge(xs - 0.5f, xs < 0.0f);
                return simd<int32_t, BN>(ra);
            };
#pragma unroll
            for (int wd = 0; wd < 8; ++wd) {
                simd<uint32_t, BN> dw = 0, dl = 0;
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    simd<float, BN>   x  = v.template select<BN, 1>((4 * wd + bb) * BN);
                    simd<int32_t, BN> qi = rnd(x * id);
                    dw |= (simd<uint32_t, BN>(qi) & 0xffu) << (8 * bb);
                    if constexpr (SPLIT) {
                        // the remainder at 1/254 of the step (fg_q8_bytes)
                        simd<float, BN>   rem = (x - d * simd<float, BN>(qi)) * id * 254.0f;
                        simd<int32_t, BN> ql  = rnd(rem);
                        ql.merge(simd<int32_t, BN>(127), ql > 127);
                        ql.merge(simd<int32_t, BN>(-127), ql < -127);
                        dl |= (simd<uint32_t, BN>(ql) & 0xffu) << (8 * bb);
                    }
                }
                // with the split, the k step's 8 rows of each plane in turn (gg_i8_b, packed)
                const size_t row = SPLIT ? (size_t) kq * 16 + wd : (size_t) kq * 8 + wd;
                block_store<uint32_t, BN>(oq + row * Npad + b0, dw, overaligned_tag<16>{});
                if constexpr (SPLIT) {
                    block_store<uint32_t, BN>(oq + (row + 8) * Npad + b0, dl, overaligned_tag<16>{});
                }
            }
            simd<float, BN> ds = d;
            if constexpr (SPLIT) {
                ds *= 1.0f / 254.0f;
            }
            block_store<float, BN>(out_d + (size_t) kq * Npad + b0, ds, overaligned_tag<16>{});
        } else {
            uint32_t * out = (uint32_t *) out_q;
#pragma unroll
            for (int pr = 0; pr < MR / 2; ++pr) {
                simd<float, BN>        lo = v.template select<BN, 1>((2 * pr) * BN);
                simd<float, BN>        hi = v.template select<BN, 1>((2 * pr + 1) * BN);
                simd<sycl::half, 2 * BN> hv;
                hv.template select<BN, 2>(0) = lo;
                hv.template select<BN, 2>(1) = hi;
                block_store<uint32_t, BN>(out + (size_t) (m0 / 2 + pr) * Npad + b0, hv.template bit_cast_view<uint32_t>(),
                                          element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

static int ggml_sycl_grouped_gemm_int8_mode() {
    static const int mode = ggml_sycl_get_env("GGML_SYCL_MMID_INT8", 0);
    return mode;
}

// the formats with the int8 A decode (gg_has_i8)
template <typename F> static bool gg_int8_visit(ggml_type type, F && f) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:  f((block_iq4_nl *) nullptr);  return true;
        case GGML_TYPE_IQ4_XS:  f((block_iq4_xs *) nullptr);  return true;
        case GGML_TYPE_IQ3_XXS: f((block_iq3_xxs *) nullptr); return true;
        case GGML_TYPE_IQ3_S:   f((block_iq3_s *) nullptr);   return true;
        case GGML_TYPE_Q8_0:    f((block_q8_0 *) nullptr);    return true;
        case GGML_TYPE_Q5_0:    f((block_q5_0 *) nullptr);    return true;
        case GGML_TYPE_Q2_0:    f((block_q2_0 *) nullptr);    return true;
        default:                return false;
    }
}

int ggml_sycl_grouped_gemm_int8_span() {
    return ggml_sycl_grouped_gemm_int8_mode() == 2 ? 256 : 32;
}

bool ggml_sycl_grouped_gemm_int8_split() {
    return ggml_sycl_grouped_gemm_int8_mode() == 3;
}

int ggml_sycl_grouped_gemm_int8_planes() {
    return ggml_sycl_grouped_gemm_int8_split() ? 2 : 1;
}

bool ggml_sycl_grouped_gemm_int8_ok(ggml_type type, const char * src0_dd, size_t expert_stride, int M, int K,
                                    int Npad, bool reordered) {
#if GGML_SYCL_FG_BUILD_SG(16)
    if (ggml_sycl_grouped_gemm_int8_mode() == 0 || Npad % 16 != 0) {
        return false;
    }
    bool ok = false;
    gg_int8_visit(type, [&](auto * blk) {
        using block_q_t = std::remove_pointer_t<decltype(blk)>;
        constexpr bool iq4 = std::is_same_v<block_q_t, block_iq4_nl> || std::is_same_v<block_q_t, block_iq4_xs>;
        ok = (ggml_sycl_grouped_gemm_int8_mode() != 2 || (iq4 && K % 256 == 0)) &&
             (!reordered || fg_block_traits<block_q_t>::reorder) &&
             grouped_gemm_esimd_shape_ok<block_q_t, gg_xe2>(M, K, reordered) &&
             gg_esimd_weights_ok(src0_dd, expert_stride, reordered);
    });
    return ok;
#else
    (void) type; (void) src0_dd; (void) expert_stride; (void) M; (void) K; (void) Npad; (void) reordered;
    return false;
#endif
}

bool ggml_sycl_gate_up_int8(ggml_type type, const char * gate, const char * up, size_t expert_stride,
                            const ggml_sycl_gg_tile * tiles, const uint32_t * bq, const float * bd, void * out_q,
                            float * out_d, int F, int K, int Npad, bool merged, bool reordered, int64_t n_tiles,
                            dpct::queue_ptr stream, const mmid_row_mapping * bmap, int64_t bne1, int64_t xrows) {
#if GGML_SYCL_FG_BUILD_SG(16)
    if (F % GG_MR != 0 || (uintptr_t) bq % 64 != 0 || (uintptr_t) bd % 64 != 0 || (uintptr_t) out_q % 64 != 0 ||
        (out_d && (uintptr_t) out_d % 64 != 0)) {
        return false;
    }
    bool launched = false;
    gg_int8_visit(type, [&](auto * blk) {
        using block_q_t = std::remove_pointer_t<decltype(blk)>;
        if (!gg_esimd_weights_ok(gate, expert_stride, reordered) || !gg_esimd_weights_ok(up, expert_stride, reordered)) {
            return;
        }
        const sycl::nd_range<1> range((size_t) n_tiles * (F / GG_MR) * 2, 2);
        launched = fg_visit_layout<block_q_t>(reordered, [&](auto tag) {
            constexpr bool aos = !decltype(tag)::reordered;
            auto go = [&](auto q8c, auto splitc, auto gatherc) {
                stream->parallel_for(range, gate_up_int8_esimd_kernel<block_q_t, aos, decltype(q8c)::value,
                                                                      decltype(splitc)::value, decltype(gatherc)::value>{
                                                gate, up, expert_stride, tiles, bq, bd, out_q, out_d, F, K, Npad, merged,
                                                bmap, bne1, xrows });
            };
            const bool split = ggml_sycl_grouped_gemm_int8_split();
            // the paired kernel reads x per token in the MoE chain: only the gathered variants are built
            GGML_ASSERT(bmap);
            if (out_d) {
                split ? go(std::true_type{}, std::true_type{}, std::true_type{}) : go(std::true_type{}, std::false_type{}, std::true_type{});
            } else {
                split ? go(std::false_type{}, std::true_type{}, std::true_type{}) : go(std::false_type{}, std::false_type{}, std::true_type{});
            }
        });
    });
    return launched;
#else
    (void) type; (void) gate; (void) up; (void) expert_stride; (void) tiles; (void) bq; (void) bd; (void) out_q;
    (void) out_d; (void) F; (void) K; (void) Npad; (void) merged; (void) reordered; (void) n_tiles; (void) stream;
    (void) bmap; (void) bne1; (void) xrows;
    return false;
#endif
}

bool ggml_sycl_grouped_gemm_int8(ggml_type type, const char * src0_dd, size_t expert_stride,
                                 const ggml_sycl_gg_tile * tiles, const uint32_t * bq, const float * bd, float * dst,
                                 int M, int Npad, int K, bool tight, const ggml_sycl_gg_rows & dst_rows, bool reordered,
                                 int64_t n_tiles, dpct::queue_ptr stream, const mmid_row_mapping * bmap, int64_t bne1,
                                 int64_t xrows) {
#if GGML_SYCL_FG_BUILD_SG(16)
    if ((uintptr_t) bq % 64 != 0 || (uintptr_t) bd % 64 != 0) {
        return false;
    }
    bool launched = false;
    gg_int8_visit(type, [&](auto * blk) {
        using block_q_t = std::remove_pointer_t<decltype(blk)>;
        const size_t            count = (size_t) n_tiles * (M / gg_xe2::MR);
        const sycl::nd_range<1> range(count, 1);
        launched = fg_visit_layout<block_q_t>(reordered, [&](auto tag) {
            constexpr bool aos = !decltype(tag)::reordered;
            constexpr bool iq4 = std::is_same_v<block_q_t, block_iq4_nl> || std::is_same_v<block_q_t, block_iq4_xs>;
            if constexpr (iq4) {
                if (ggml_sycl_grouped_gemm_int8_mode() == 2) {
                    stream->parallel_for(range, grouped_gemm_int8_esimd_kernel<block_q_t, aos, 256>{
                                                    src0_dd, expert_stride, tiles, bq, bd, dst, M, Npad, K, tight, dst_rows });
                    return;
                }
            }
            auto go = [&](auto splitc, auto gatherc) {
                stream->parallel_for(range, grouped_gemm_int8_esimd_kernel<block_q_t, aos, 32, decltype(splitc)::value,
                                                                           decltype(gatherc)::value>{
                                                src0_dd, expert_stride, tiles, bq, bd, dst, M, Npad, K, tight, dst_rows,
                                                bmap, bne1, xrows });
            };
            const bool split = ggml_sycl_grouped_gemm_int8_split();
            if (bmap) {
                split ? go(std::true_type{}, std::true_type{}) : go(std::false_type{}, std::true_type{});
            } else {
                split ? go(std::true_type{}, std::false_type{}) : go(std::false_type{}, std::false_type{});
            }
        });
    });
    return launched;
#else
    (void) type; (void) src0_dd; (void) expert_stride; (void) tiles; (void) bq; (void) bd; (void) dst; (void) M;
    (void) Npad; (void) K; (void) tight; (void) dst_rows; (void) reordered; (void) n_tiles; (void) stream;
    (void) bmap; (void) bne1; (void) xrows;
    return false;
#endif
}
