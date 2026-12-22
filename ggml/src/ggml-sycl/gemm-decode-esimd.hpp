#ifndef GGML_SYCL_GEMM_DECODE_ESIMD_HPP
#define GGML_SYCL_GEMM_DECODE_ESIMD_HPP

// Reads and dequantizes tiles of MR rows in registers, for every stored type and layout: the rows of a weight
// (gg_esimd::slice) or of a KV cache (gg_esimd::kv_slice). Shared by the dequant GEMMs and the XMX flash attention.

#include "fused-gemm.hpp"
#include "iq4nl-bits.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include "xmx-compat.hpp"

// The kernel is built for one gg_arch: the dpas width NW (the columns of B one dpas takes, the
// sub-group size of the joint_matrix combination it stands in for), the rows of one thread, and
// whether 2D block loads exist. Xe2 and Xe-HPC: 16 wide, 32 rows, 2D loads. Xe-HPG (Arc A, ARL-H):
// 8 wide, no 2D block messages, and 256 registers of 32 bytes, half of Xe2's file, so 16 rows: its
// 32-row accumulators alone would take half the registers.
static constexpr int GGML_SYCL_GG_KSPLIT = 4; // FG_KSPLIT of the joint_matrix kernel
static constexpr int GGML_SYCL_GG_BN     = GGML_SYCL_FG_BN;
static constexpr int GG_MR               = 32; // rows of one thread on Xe2: one 2D load covers them
static constexpr int GG_RC               = 8;  // rows of one dpas
static constexpr int GG_QK               = 32; // values of one k step

// HW: the architecture (ggml_sycl_xmx::xe2, xehpg), MR: the rows of one thread
template <typename HW_, int MR_> struct gg_arch {
    using HW                  = HW_;
    static constexpr int  NW  = HW::dpas_width;
    static constexpr int  MR  = MR_;
    static constexpr bool L2D = HW::block_2d;
};
using gg_xe2   = gg_arch<ggml_sycl_xmx::xe2, GG_MR>;
using gg_xehpg = gg_arch<ggml_sycl_xmx::xehpg, 16>;

namespace gg_esimd {
using namespace sycl::ext::intel::esimd;
namespace xmx = ggml_sycl_xmx::esimd;

// f(std::integral_constant<int, I>) for I in [0, N): register selects at a runtime offset become
// indirect accesses, so loops whose index picks registers are spelled out at compile time
template <int I, int N> struct static_for {
    template <typename Fn> static ESIMD_INLINE void run(Fn & f) {
        if constexpr (I < N) {
            f(std::integral_constant<int, I>{});
            static_for<I + 1, N>::run(f);
        }
    }
};

// One field of a format's block. In the reorder (SoA) layout it is a stream of its own, `size` bytes
// a block, after `pre` bytes a block of the streams before it; in the canonical (AoS) layout it is
// `aos` bytes into the block.
struct field {
    int pre;
    int size;
    int aos;
};

// W dwords of each of MR rows, row r from byte o[r] of x, as [row][W]. They are gathered as [W][row], at offsets
// rounded down to a dword (every field starts on an even byte), shifted by 16 bits where a row starts on 2 mod 4
// (never if `aligned`), and transposed with strided reads.
template <int W, int MR> ESIMD_INLINE simd<uint32_t, MR * W> gather_rows(const uint8_t * x, const simd<uint32_t, MR> o, const bool aligned) {
    simd<uint32_t, MR * W>   g;
    if (aligned) {
        g = gather<uint32_t, MR * W, W>((const uint32_t *) x, o);
    } else {
        // per row: sh is 16 where the run starts on 2 mod 4, else 0; hm keeps the next dword's low
        // half only where it is needed
        const simd<uint32_t, MR> oa = o & ~3u;
        const simd<uint32_t, MR> sh = (o & 2u) << 3;
        const simd<uint32_t, MR> hm = 0u - (sh >> 4);
        simd<uint32_t, MR * W>   lo = gather<uint32_t, MR * W, W>((const uint32_t *) x, oa);
        // the dword after the run holds its last 2 bytes where a row needs it; a row that does not
        // reads its first dword again rather than past the field
        const simd<uint32_t, MR> tail = gather<uint32_t, MR>((const uint32_t *) x, oa + ((4u * W) & hm));
        auto shift = [&](auto vc) SYCL_ESIMD_FUNCTION {
            constexpr int         v = decltype(vc)::value;
            simd<uint32_t, MR> a = lo.template select<MR, 1>(v * MR);
            simd<uint32_t, MR> b;
            if constexpr (v + 1 < W) {
                b = lo.template select<MR, 1>((v + 1) * MR);
            } else {
                b = tail;
            }
            g.template select<MR, 1>(v * MR) = (a >> sh) | ((b << 16) & hm);
        };
        static_for<0, W>::run(shift);
    }
    if constexpr (W == 1) {
        return g;
    } else {
        simd<uint32_t, MR * W> t;
        auto row = [&](auto rc) SYCL_ESIMD_FUNCTION {
            constexpr int r = decltype(rc)::value;
            t.template select<W, 1>(r * W) = g.template select<W, MR>(r);
        };
        static_for<0, MR>::run(row);
        return t;
    }
}

// Where one thread's rows sit in an expert's slice, in either layout. nblocks counts the stored blocks
// of the slice, bpr those of one row, bs is the size of one block.
template <int MR, typename HW> struct slice {
    const uint8_t * x;
    int             M;
    int             bpr;
    int             nblocks;
    int             m0;
    bool            aos;
    int             bs;

    // per row, the byte offset from x of byte `inner` of field f of block ib
    ESIMD_INLINE simd<uint32_t, MR> at(const field & f, const int ib, const int inner) const {
        const int             stride = aos ? bs : f.size;
        simd<uint32_t, MR> o(0, (uint32_t) (bpr * stride));
        return o + (uint32_t) ((aos ? f.aos : nblocks * f.pre) + (m0 * bpr + ib) * stride + inner);
    }

    // a field's bytes at offset `inner` start on a dword in every block (the AoS block and offset
    // are multiples of 4); the SoA streams always do
    ESIMD_INLINE bool dword_aligned(const field & f, const int inner) const {
        return !aos || (bs % 4 == 0 && (f.aos + inner) % 4 == 0);
    }

    ESIMD_INLINE simd<uint16_t, MR> u16(const field & f, const int ib, const int inner) const {
        return gather<uint16_t, MR>((const uint16_t *) x, at(f, ib, inner));
    }

    ESIMD_INLINE simd<uint32_t, MR> u32(const field & f, const int ib, const int inner) const {
        if (dword_aligned(f, inner)) {
            return gather<uint32_t, MR>((const uint32_t *) x, at(f, ib, inner));
        }
        return rows<1>(f, ib, inner);
    }

    // W dwords of each of the MR rows from byte `inner` (a multiple of 4) of field f of block ib, as
    // [row][W]. SoA with 2D block loads (HW::block_2d): one message over the stream.
    template <int W> ESIMD_INLINE simd<uint32_t, MR * W> rows(const field & f, const int ib, const int inner) const {
        if constexpr (HW::block_2d) {
            if (!aos) {
                const unsigned pitch = (unsigned) (bpr * f.size);
                return xmx::load_2d<HW, uint32_t, W, MR>((const uint32_t *) (x + (size_t) nblocks * f.pre), pitch - 1,
                                                         M - 1, pitch - 1, (ib * f.size + inner) / 4, m0);
            }
        }
        return gather_rows<W, MR>(x, at(f, ib, inner), dword_aligned(f, inner));
    }
};

// Rows of one head of a KV cache: `stride` bytes apart, blocks of `bs` bytes. Rows from M on repeat the last one, so
// a tile never reads past the cache. SPAN > 0: the fields of each SPAN blocks are stored as streams (kv-soa.hpp).
template <int MR, int SPAN = 0> struct kv_slice {
    const uint8_t * x;
    size_t          stride;
    int             M;
    int             m0;
    int             bs;
    int             x0; // of the first row from x, which is dword aligned

    ESIMD_INLINE simd<uint32_t, MR> at(const field & f, const int ib, const int inner) const {
        simd<uint32_t, MR> r(0, 1);
        r = min<uint32_t>(r + m0, M - 1);
        int b;
        if constexpr (SPAN > 0) {
            b = ib / SPAN * SPAN * bs + SPAN * f.pre + ib % SPAN * f.size;
        } else {
            b = ib * bs + f.aos;
        }
        return r * (uint32_t) stride + (uint32_t) (x0 + b + inner);
    }
    ESIMD_INLINE bool dword_aligned(const field & f, const int inner) const {
        const int b = SPAN > 0 ? SPAN * f.pre + inner : f.aos + inner;
        return stride % 4 == 0 && (x0 + b) % 4 == 0 && (SPAN > 0 ? f.size : bs) % 4 == 0;
    }
    ESIMD_INLINE simd<uint16_t, MR> u16(const field & f, const int ib, const int inner) const {
        return gather<uint16_t, MR>((const uint16_t *) x, at(f, ib, inner));
    }
    ESIMD_INLINE simd<uint32_t, MR> u32(const field & f, const int ib, const int inner) const { return rows<1>(f, ib, inner); }
    template <int W> ESIMD_INLINE simd<uint32_t, MR * W> rows(const field & f, const int ib, const int inner) const {
        return gather_rows<W, MR>(x, at(f, ib, inner), dword_aligned(f, inner));
    }
};

// A decode returns its row group's A in the order the two dpas of a k step read it, [k half][row][16
// k]: both iq formats store k and k + 16 in the same byte or grid dword half, so that order needs
// only reads with a stride, while [row][32 k] needed strided writes, which split into SIMD4.
using a_halves = simd<sycl::half, GG_RC * GG_QK>;
// A in the dpas operand type T: half, or bf16 straight from the f32 decode, so bf16 rounds once and costs no more
template <typename T> using a_vals = simd<T, GG_RC * GG_QK>;


} // namespace gg_esimd

// A weight format is a gg_esimd_a<block, MR> with: raw, the stored bits of the MR rows for one k
// step; load(), which fetches them from the expert's slice in either layout (gg_esimd::slice); and
// decode(), the f16 A of one row group.
// It reads the same streams at the same offsets as the fg_reorder_a stage of its format.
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

// Blocks of 32 values with 4-bit codes, one block a k step: HI adds a dword of 5th bits, MIN a row minimum
// (value = d * code + m), else the codes are centered on zero (value = d * (code - bias))
template <int MR, bool HI, bool MIN> struct gg_esimd_nibble {
    static constexpr int  qk        = 32;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 4>             q;
        gg_esimd::simd<uint32_t, HI ? MR : 1>        qh;
        gg_esimd::simd<sycl::half, MR>               d;
        gg_esimd::simd<sycl::half, MIN ? MR : 1>     m;
    };
    static constexpr int             HB = MIN ? 4 : 2; // bytes of d and m
    static constexpr gg_esimd::field QS = { 0, 16, HB + (HI ? 4 : 0) }, QH = { 16, 4, HB }, D = { HI ? 20 : 16, 2, 0 },
                                     MN = { HI ? 22 : 18, 2, 2 };
    // the SoA qs stream is a 2D surface: its row pitch K / 2 must be at least 64 bytes
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K / 2 >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace gg_esimd;
        r.q = s.template rows<4>(QS, kb, 0);
        if constexpr (HI) {
            r.qh = s.u32(QH, kb, 0);
        }
        simd<uint16_t, MR> d = s.u16(D, kb, 0);
        r.d                  = d.template bit_cast_view<sycl::half>();
        if constexpr (MIN) {
            simd<uint16_t, MR> m = s.u16(MN, kb, 0);
            r.m                  = m.template bit_cast_view<sycl::half>();
        }
    }
    // without a min, codes -16..15 are exact in half and d * code has at most 16 significant bits: one correctly
    // rounded half multiply is the stage's f32 product rounded
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        constexpr int              N = GG_RC * 16;
        simd<uint32_t, N>          b = r.q.template select<GG_RC * 4, 1>(g * GG_RC * 4).template bit_cast_view<uint8_t>();
        simd<uint32_t, N>          c[2] = { b & 0xfu, b >> 4 };
        if constexpr (HI) {
            simd<uint32_t, GG_RC> qhr = r.qh.template select<GG_RC, 1>(g * GG_RC);
            simd<uint32_t, N>     qh  = qhr.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            simd<uint32_t, N>     k(0, 1);
            k &= 15;
            c[0] |= ((qh >> k) & 1u) << 4;
            c[1] |= ((qh >> (k + 16)) & 1u) << 4;
        }
        using E = std::conditional_t<!MIN && std::is_same_v<T, sycl::half>, sycl::half, float>;
        simd<sycl::half, GG_RC> dg = r.d.template select<GG_RC, 1>(g * GG_RC);
        simd<E, GG_RC>          de = dg;
        simd<E, N>              dr = de.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
        a_vals<T>               v;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            simd<int32_t, N> ci = c[h];
            if constexpr (!MIN) {
                ci -= HI ? 16 : 8;
            }
            simd<E, N> f = simd<E, N>(ci) * dr;
            if constexpr (MIN) {
                simd<sycl::half, GG_RC> mg = r.m.template select<GG_RC, 1>(g * GG_RC);
                simd<float, GG_RC>      mf = mg;
                f += mf.template replicate_vs_w_hs<GG_RC, 1, 16, 0>(0);
            }
            v.template select<N, 1>(h * N) = f;
        }
        return v;
    }
    // int8 A (GGML_SYCL_MMID_INT8), q5_0 only: a row group's [row][32 k] codes and the rows' scale, exact
    static constexpr bool int8 = HI && !MIN;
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
};
template <int MR> struct gg_esimd_a<block_q4_0, MR> : gg_esimd_nibble<MR, false, false> {};
template <int MR> struct gg_esimd_a<block_q4_1, MR> : gg_esimd_nibble<MR, false, true> {};
template <int MR> struct gg_esimd_a<block_q5_0, MR> : gg_esimd_nibble<MR, true, false> {};
template <int MR> struct gg_esimd_a<block_q5_1, MR> : gg_esimd_nibble<MR, true, true> {};

// Plain values, 32 of them as one block: S is sycl::half, fg_bf16 or float
template <typename S, int MR> struct gg_esimd_plain {
    static constexpr int  qk        = GG_QK;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static constexpr int  NW8       = GG_QK * sizeof(S) / 32; // runs of 8 dwords
    static constexpr int  PER       = 32 / sizeof(S);         // values of a run
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        gg_esimd::simd<uint32_t, MR * 8> q[NW8];
    };
    static constexpr gg_esimd::field QS = { 0, GG_QK * (int) sizeof(S), 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && aos; }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
#pragma unroll
        for (int i = 0; i < NW8; ++i) {
            r.q[i] = s.template rows<8>(QS, kb, i * 32);
        }
    }
    template <int g, typename T = sycl::half> static ESIMD_INLINE gg_esimd::a_vals<T> decode(raw & r) {
        using namespace gg_esimd;
        a_vals<T> v;
#pragma unroll
        for (int i = 0; i < NW8; ++i) {
            simd<uint32_t, GG_RC * 8> q = r.q[i].template select<GG_RC * 8, 1>(g * GG_RC * 8);
            simd<T, GG_RC * PER>      t;
            if constexpr (sizeof(S) == 4) {
                t = simd<float, GG_RC * PER>(q.template bit_cast_view<float>());
            } else if constexpr (std::is_same_v<S, T>) {
                t = q.template bit_cast_view<T>();
            } else if constexpr (std::is_same_v<S, sycl::half>) {
                t = simd<float, GG_RC * PER>(q.template bit_cast_view<sycl::half>());
            } else {
                simd<uint32_t, GG_RC * PER> w = q.template bit_cast_view<uint16_t>();
                w <<= 16;
                t = simd<float, GG_RC * PER>(w.template bit_cast_view<float>());
            }
            if constexpr (PER == 16) {
                v.template select<GG_RC * 16, 1>(i * GG_RC * 16) = t;
            } else {
                auto vm = v.template bit_cast_view<T, GG_RC * 2, 16>();
                vm.template select<GG_RC, 1, 8, 1>(i / 2 * GG_RC, i % 2 * 8) = t;
            }
        }
        return v;
    }
};
template <int MR> struct gg_esimd_a<float, MR> : gg_esimd_plain<float, MR> {};
template <int MR> struct gg_esimd_a<sycl::half, MR> : gg_esimd_plain<sycl::half, MR> {};
template <int MR> struct gg_esimd_a<fg_bf16, MR> : gg_esimd_plain<fg_bf16, MR> {};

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

// Loads k step kb of the MR rows of sl. sb holds the metadata of the current stored block
template <typename F, typename Sl>
ESIMD_INLINE void gg_esimd_load(typename F::raw & r, typename F::sb_t & sb, const Sl & sl, const int kb) {
    constexpr int KPB = F::qk / GG_QK; // k steps a stored block
    const int     j   = kb % KPB;
    if (j == 0) {
        F::load_sb(sb, sl, kb / KPB);
    }
    F::load(r, sb, sl, kb, j);
}

// f(std::integral_constant<int, g>, A) for each row group g, A as [k half][row][16 k]
template <typename F, typename T, int MR, typename Fn> ESIMD_INLINE void gg_esimd_row_groups(typename F::raw & r, Fn & f) {
    using namespace gg_esimd;
    simd<T, F::whole ? MR * GG_QK : 1> all;
    if constexpr (F::whole) {
        all = F::template decode_all<T>(r);
    }
    auto group = [&](auto gc) SYCL_ESIMD_FUNCTION {
        constexpr int g = decltype(gc)::value;
        a_vals<T>     av;
        if constexpr (F::whole) {
            auto am = all.template bit_cast_view<T, MR, GG_QK>();
            av.template select<GG_RC * 16, 1>(0)          = am.template select<GG_RC, 1, 16, 1>(g * GG_RC, 0);
            av.template select<GG_RC * 16, 1>(GG_RC * 16) = am.template select<GG_RC, 1, 16, 1>(g * GG_RC, 16);
        } else {
            av = F::template decode<g, T>(r);
        }
        f(gc, av);
    };
    static_for<0, MR / GG_RC>::run(group);
}

#endif // GGML_SYCL_GEMM_DECODE_ESIMD_HPP
