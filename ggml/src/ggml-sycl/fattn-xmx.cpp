#include "fattn-xmx.hpp"
#include "fattn-sparse.hpp"
#include "kq-mask-bits.hpp"
#include "kv-soa.hpp"

#define GGML_SYCL_GROUPED_GEMM_DECODERS_ONLY
#include "fused-gemm-esimd.cpp"

// spir64_gen builds for other targets cannot compile the 16-wide dpas
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_XMX_BUILD 0
#else
#define GGML_SYCL_FA_XMX_BUILD 1
#endif

#if GGML_SYCL_FA_XMX_BUILD

namespace {

using namespace sycl::ext::intel::esimd;
namespace xmx = ggml_sycl_xmx::esimd;
using sycl::half;

constexpr int    FA_XMX_R        = 64;              // query rows of a work-group: one head, consecutive tokens
constexpr int    FA_XMX_KT       = 16;              // keys of a thread per step
constexpr int    FA_XMX_MIN_Q    = 64;              // smaller batches leave rows of the work-group idle
constexpr int    FA_XMX_MIN_KV   = 1024;
constexpr size_t FA_XMX_KV_BYTES = 8 * 1024 * 1024; // f16 K + V unpacked at once, must stay in L2

// K/V types: the ggml type and the block its decoder takes
#define FA_XMX_KV_TYPES(X)    \
    X(F32,  float)            \
    X(F16,  sycl::half)       \
    X(BF16, xmx_bf16)         \
    X(Q8_0, block_q8_0)       \
    X(Q4_0, block_q4_0)       \
    X(Q4_1, block_q4_1)       \
    X(Q5_0, block_q5_0)       \
    X(Q5_1, block_q5_1)

using grouped_gemm_esimd::field;
using grouped_gemm_esimd::static_for;

// W dwords of each of MR rows at the byte offsets o from x, as [row][W]; o need not be dword aligned if `aligned` is false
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

// Rows of one head of a KV cache, blocks of `bs` bytes. SPAN > 0: the fields of each SPAN blocks are stored as streams (kv-soa.hpp).
template <int MR, int SPAN = 0> struct kv_slice {
    const uint8_t *    x;
    simd<uint32_t, MR> r;      // byte offset of each row
    size_t             stride; // the offsets are multiples of it
    int                bs;
    int                x0;     // of row 0 from x, which is dword aligned

    ESIMD_INLINE simd<uint32_t, MR> at(const field & f, const int ib, const int inner) const {
        int b;
        if constexpr (SPAN > 0) {
            b = ib / SPAN * SPAN * bs + SPAN * f.pre + ib % SPAN * f.size;
        } else {
            b = ib * bs + f.aos;
        }
        return r + (uint32_t) (x0 + b + inner);
    }
    ESIMD_INLINE bool dword_aligned(const field & f, const int inner) const {
        const int b = SPAN > 0 ? SPAN * f.pre + inner : f.aos + inner;
        return stride % 4 == 0 && (x0 + b) % 4 == 0 && (SPAN > 0 ? f.size : bs) % 4 == 0;
    }
    ESIMD_INLINE simd<uint16_t, MR> u16(const field & f, const int ib, const int inner) const {
        // kernel-lint: load16  # the f16 factor of a block, 2-byte aligned for an odd block index
        return gather<uint16_t, MR>((const uint16_t *) x, at(f, ib, inner));
    }
    ESIMD_INLINE simd<uint32_t, MR> u32(const field & f, const int ib, const int inner) const { return rows<1>(f, ib, inner); }
    template <int W> ESIMD_INLINE simd<uint32_t, MR * W> rows(const field & f, const int ib, const int inner) const {
        return gather_rows<W, MR>(x, at(f, ib, inner), dword_aligned(f, inner));
    }
};

// dims [32 kb, 32 kb + 32) of the 16 keys of sl, as [16 dims][key][dim]
template <typename block_t, typename Sl> ESIMD_INLINE void fa_xmx_values(simd<half, 256> * m, const Sl & sl, const int kb) {
    if constexpr (std::is_same_v<block_t, float> || std::is_same_v<block_t, half> || std::is_same_v<block_t, xmx_bf16>) {
        constexpr int   PER = 32 / sizeof(block_t); // values of a run of 8 dwords
        constexpr field QS  = { 0, 32 * (int) sizeof(block_t), 0 };
#pragma unroll
        for (int i = 0; i < 32 / PER; ++i) {
            simd<uint32_t, 128>   q = sl.template rows<8>(QS, kb, i * 32);
            simd<half, 16 * PER>  t;
            if constexpr (std::is_same_v<block_t, float>) {
                t = q.template bit_cast_view<float>();
            } else if constexpr (std::is_same_v<block_t, half>) {
                t = q.template bit_cast_view<half>();
            } else {
                simd<uint32_t, 16 * PER> w = q.template bit_cast_view<uint16_t>();
                w <<= 16;
                t = w.template bit_cast_view<float>();
            }
            if constexpr (PER == 16) {
                m[i] = t;
            } else {
                auto vm = m[i / 2].template bit_cast_view<half, 16, 16>();
                vm.template select<16, 1, 8, 1>(0, i % 2 * 8) = t;
            }
        }
    } else {
        using F = grouped_gemm_esimd_a<block_t, FA_XMX_KT>;
        static_assert(F::slm_bytes == 0 && F::qk == 32, "one block a step, no lookup table");
        typename F::raw  raw;
        typename F::sb_t sb;
        F::load(raw, sb, sl, kb, 0);
        if constexpr (F::whole) {
            simd<half, 512> all = F::decode_all(raw);
            auto            am  = all.template bit_cast_view<half, 16, 32>();
            m[0] = am.template select<16, 1, 16, 1>(0, 0);
            m[1] = am.template select<16, 1, 16, 1>(0, 16);
        } else {
            auto group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                constexpr int                g = decltype(gc)::value;
                grouped_gemm_esimd::a_halves v = F::template decode<g>(raw);
                m[0].template select<128, 1>(g * 128) = v.template select<128, 1>(0);
                m[1].template select<128, 1>(g * 128) = v.template select<128, 1>(128);
            };
            static_for<0, 2>::run(group);
        }
    }
}

// N f16 from a 64-byte aligned address: the element aligned load takes a much slower message
template <int N> ESIMD_INLINE simd<half, N> fa_xmx_load(const half * p) {
    simd<float, N / 2> x = block_load<float, N / 2>(
        (const float *) p, properties{ alignment<64>, cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> });
    return x.template bit_cast_view<half>().read();
}

template <int N> ESIMD_INLINE void fa_xmx_store(half * p, simd<half, N> x) {
    block_store<float, N / 2>((float *) p, x.template bit_cast_view<float>().read(), properties{ alignment<64> });
}

// pairwise reduction of [16 rows][16 keys] over the keys
template <bool MAX> ESIMD_INLINE simd<float, 16> fa_xmx_reduce(simd<float, 256> x) {
    auto half_of = [](auto v) SYCL_ESIMD_FUNCTION {
        constexpr int   N = decltype(v)::length / 2;
        simd<float, N>  a = v.template select<N, 2>(0);
        simd<float, N>  b = v.template select<N, 2>(1);
        simd<float, N>  r;
        if constexpr (MAX) {
            r = max<float>(a, b);
        } else {
            r = a + b;
        }
        return r;
    };
    return half_of(half_of(half_of(half_of(x))));
}

struct fa_xmx_params {
    const char * Q;
    const char * K;
    const char * V;
    const char * mask;
    const int *  rows; // cache row of each key, < 0 for padding; null: key i is row i
    float *      dst;
    size_t       nbq1, nbq2, nbk1, nbk2, nbv1, nbv2, nbm1;
    float        scale;
    int          nq, nkv, nkvh, G;
    int          nwq, nwg;  // work-groups per head, per KV head
    int          chunk;     // keys per launch
    int          kg_stride; // 16-key groups between KV heads in k and v
    half *       q;         // [kvh][wg][dim slice][row][16]
    half *       k;         // [kvh][group][dim pair][key][2]
    half *       v;         // [kvh][group][dim slice][key pair][16][2]
    float *      o;         // [kvh][wg][dim slice][row][16]
    float *      ml;        // [kvh][wg][max, sum][row]
};

template <int D> void fa_xmx_pack_q(sycl::queue & q, const fa_xmx_params p) {
    constexpr int R = FA_XMX_R;
    // ESIMD kernels go out as nd_range: a plain range may be rounded up by the runtime, and the extra
    // work-items, which an ESIMD kernel cannot see, would read and write past the buffers
    q.parallel_for(sycl::nd_range<2>({ (size_t) p.nkvh * p.nwg, R }, { 1, 1 }), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int      g = it.get_global_id(0), r = it.get_global_id(1);
        const int      w = g % p.nwg;  // NOLINT(custom-sycl-int-div): once per thread
        // kernel-lint: call x2  # emulated divisions, once per thread
        const int      h = g / p.nwg * p.G + w / p.nwq;  // NOLINT(custom-sycl-int-div): once per thread
        const int      t = w % p.nwq * R + r;  // NOLINT(custom-sycl-int-div): once per thread
        simd<float, D> x = 0.0f;
        if (t < p.nq) {
            x.copy_from((const float *) (p.Q + h * p.nbq2 + t * p.nbq1), element_aligned);
            x *= p.scale;
        }
        simd<half, D> y = x;
#pragma unroll
        for (int d = 0; d < D / 16; ++d) {
            simd<half, 16> s = y.template select<16, 1>(d * 16);
            s.copy_to(p.q + (((size_t) g * (D / 16) + d) * R + r) * 16, overaligned_tag<32>{});
        }
    });
}

// keys c0 .. c1 - 1 to f16, in the dpas B layout of Q K^T (IS_V false) or P V (IS_V true)
template <typename block_t, int SPAN, int D, bool IS_V> void fa_xmx_unpack_kv(sycl::queue & q, const fa_xmx_params p, const int bs, const int c0, const int c1) {
    static_assert(D % 32 == 0, "whole blocks a head");
    q.parallel_for(sycl::nd_range<2>({ (size_t) p.nkvh, (size_t) (c1 - c0 + 15) / 16 }, { 1, 1 }), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int       h    = it.get_global_id(0), g = it.get_global_id(1);
        const uintptr_t base = (uintptr_t) (IS_V ? p.V + h * p.nbv2 : p.K + h * p.nbk2);
        half *          out  = (IS_V ? p.v : p.k) + ((size_t) h * p.kg_stride + g) * 16 * D;
        const size_t    nb1  = IS_V ? p.nbv1 : p.nbk1;
        // keys from c1 on repeat the last one, so nothing past the cache is read
        simd<uint32_t, 16> r(0, 1);
        r = min<uint32_t>(r + (c0 + g * 16), c1 - 1);
        if (p.rows) {
            // the mask hides the padding keys, any row will do for them
            simd<int, 16> row = gather<int, 16>(p.rows, simd<uint32_t, 16>(r * (uint32_t) sizeof(int)));
            r = max<int>(row, 0);
        }
        r *= (uint32_t) nb1;
        const kv_slice<16, SPAN> sl = { (const uint8_t *) (base & ~(uintptr_t) 3), r, nb1, bs, (int) (base & 3) };
#pragma unroll
        for (int kb = 0; kb < D / 32; ++kb) {
            simd<half, 256> m[2]; // [16 dims][key][dim]
            fa_xmx_values<block_t>(m, sl, kb);
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                simd<half, 256> o;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (IS_V) {
                        o.template select<16, 2>(i * 32)     = m[d].template select<16, 1>(2 * i * 16);
                        o.template select<16, 2>(i * 32 + 1) = m[d].template select<16, 1>((2 * i + 1) * 16);
                    } else {
                        o.template bit_cast_view<uint32_t>().template select<16, 1>(i * 16) = m[d].template bit_cast_view<uint32_t>().template select<16, 8>(i);
                    }
                }
                fa_xmx_store<256>(out + (kb * 2 + d) * 256, o);
            }
        }
    });
}

// One work-group = R rows of one head. Per step each thread scores 16 keys, the group agrees on the row maxima, and
// each thread then accumulates its own 16 dims of P V over the keys of all threads. O stays in registers.
// kernel-lint-scope: call  # emulated divisions, once per thread
template <int D, bool MASK> void fa_xmx_attend(sycl::queue & q, const fa_xmx_params p, const int c0, const int c1) {
    constexpr int R   = FA_XMX_R;
    constexpr int T   = D / 16;
    constexpr int S_P = 0;                          // P f16 [thread][row][key]
    constexpr int S_M = R * FA_XMX_KT * T * 2;      // row maxima [thread][row]
    constexpr int S_S = S_M + T * R * 4;            // row sums [thread][row]
    const int     ng  = (c1 - c0 + 15) / 16;

    const sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<256> };
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<2>({ (size_t) p.nkvh * p.nwg, T }, { 1, T }), props, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            slm_init<S_S + T * R * 4>();
            const int    gi = it.get_group(0);
            const int    w  = it.get_local_id(1);
            const int    h  = gi / p.nwg;  // NOLINT(custom-sycl-int-div): once per thread
            const int    t0 = gi % p.nwg % p.nwq * R;  // NOLINT(custom-sycl-int-div): once per thread
            const half * qp = p.q + (size_t) gi * D * R;
            const half * kp = p.k + (size_t) h * p.kg_stride * 16 * D;
            const half * vp = p.v + (size_t) h * p.kg_stride * 16 * D;
            float *      op = p.o + ((size_t) gi * T + w) * R * 16;
            float *      mp = p.ml + (size_t) gi * 2 * R;

            simd<float, R * 16> o  = 0.0f;
            simd<float, R>      mx = -1.0e30f; // finite, so exp(-inf - mx) is 0
            simd<float, R>      ls = 0.0f;
            if (c0 > 0) {
#pragma unroll
                for (int i = 0; i < R / 4; ++i) {
                    simd<float, 64> x;
                    x.copy_from(op + i * 64);
                    o.template select<64, 1>(i * 64) = x;
                }
                mx.copy_from(mp);
                ls.copy_from(mp + R);
            }
            simd<uint32_t, R> tok(0, 1);
            tok = min<uint32_t>(tok + t0, p.nq - 1);

            for (int g0 = 0; g0 < ng; g0 += T) {
                const int             g    = g0 + w;
                const int             k0   = c0 + g * 16;
                simd<float, R * 16>   S    = -INFINITY;
                simd<float, R>        lm   = -INFINITY;
                simd<uint32_t, R>     bits = 0;
                if (g < ng) {
                    bits = 0xFFFF;
                    if constexpr (MASK) {
                        simd<uint32_t, R> off = tok * (uint32_t) p.nbm1 + (k0 >> 5) * 4;
#pragma unroll
                        for (int i = 0; i < R; i += 32) {
                            simd<uint32_t, 32> oi = off.template select<32, 1>(i);
                            bits.template select<32, 1>(i) = gather<uint32_t, 32>((const uint32_t *) p.mask, oi);
                        }
                        bits = (bits >> (k0 & 31)) & 0xFFFF;
                    }
                    if (c1 - k0 < 16) {
                        bits &= (1u << (c1 - k0)) - 1;
                    }
                }
                const bool any = (bits != 0).any();
                if (any) {
                    S = 0.0f;
#pragma unroll
                    for (int d = 0; d < D / 16; ++d) {
                        simd<half, 256> b = fa_xmx_load<256>(kp + ((size_t) g * D + d * 16) * 16);
#pragma unroll
                        for (int t = 0; t < R / 8; t += 2) {
                            simd<half, 256> a = fa_xmx_load<256>(qp + (d * R + t * 8) * 16);
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                simd<float, 128> acc = S.template select<128, 1>((t + u) * 128);
                                simd<half, 128>  au  = a.template select<128, 1>(u * 128);
                                S.template select<128, 1>((t + u) * 128) = xmx::dpas<8, 8, float, float>(acc, b, au);
                            }
                        }
                    }
                    if ((bits != 0xFFFF).any()) {
#pragma unroll
                        for (int r = 0; r < R; r += 2) {
                            simd_mask<32> on = unpack_mask<32>((uint32_t) bits[r] | ((uint32_t) bits[r + 1] << 16));
                            S.template select<32, 1>(r * 16).merge(simd<float, 32>(-INFINITY), !on);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; r += 16) {
                        lm.template select<16, 1>(r) = fa_xmx_reduce<true>(S.template select<256, 1>(r * 16));
                    }
                }
                slm_block_store<float, R>(S_M + w * R * 4, lm);
                barrier();

                simd<float, R> mn = mx;
#pragma unroll
                for (int i = 0; i < T; ++i) {
                    mn = max<float>(mn, slm_block_load<float, R>(S_M + i * R * 4));
                }
                simd<float, R> su = 0.0f;
#pragma unroll
                for (int r = 0; r < R; r += 16) {
                    simd<half, 256> pr = 0;
                    if (any) {
                        simd<float, 256> x = S.template select<256, 1>(r * 16);
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            x.template select<16, 1>(i * 16) -= (float) mn[r + i];
                        }
                        x  = exp(x);
                        pr = x;
                        su.template select<16, 1>(r) = fa_xmx_reduce<false>(x);
                    }
                    slm_block_store<float, 128>(S_P + (w * R + r) * 16 * 2, pr.template bit_cast_view<float>().read());
                }
                slm_block_store<float, R>(S_S + w * R * 4, su);
                barrier();

                if ((mn != mx).any()) {
                    simd<float, R> alpha = exp(simd<float, R>(mx - mn));
                    ls *= alpha;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        o.template select<16, 1>(r * 16) *= (float) alpha[r];
                    }
                    mx = mn;
                }
#pragma unroll
                for (int i = 0; i < T; ++i) {
                    ls += slm_block_load<float, R>(S_S + i * R * 4);
                }
#pragma unroll
                for (int i = 0; i < T; ++i) {
                    if (g0 + i < ng) {
                        simd<half, 256> b = fa_xmx_load<256>(vp + ((size_t) (g0 + i) * T + w) * 256);
#pragma unroll
                        for (int t = 0; t < R / 8; t += 2) {
                            simd<float, 128> pf = slm_block_load<float, 128>(S_P + (i * R + t * 8) * 16 * 2);
                            auto             ph = pf.template bit_cast_view<half>();
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                simd<float, 128> acc = o.template select<128, 1>((t + u) * 128);
                                simd<half, 128>  au  = ph.template select<128, 1>(u * 128);
                                o.template select<128, 1>((t + u) * 128) = xmx::dpas<8, 8, float, float>(acc, b, au);
                            }
                        }
                    }
                }
                barrier();
            }
#pragma unroll
            for (int i = 0; i < R / 4; ++i) {
                simd<float, 64> x = o.template select<64, 1>(i * 64);
                x.copy_to(op + i * 64);
            }
            if (w == 0) {
                mx.copy_to(mp);
                ls.copy_to(mp + R);
            }
        });
    });
}

template <int D> void fa_xmx_finish(sycl::queue & q, const fa_xmx_params p) {
    constexpr int R = FA_XMX_R;
    q.parallel_for(sycl::nd_range<2>({ (size_t) p.nkvh * p.nwg * R, D / 16 }, { 1, 1 }), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int g = it.get_global_id(0) / R, r = it.get_global_id(0) % R, d = it.get_global_id(1);
        const int w = g % p.nwg;  // NOLINT(custom-sycl-int-div): once per thread
        // kernel-lint: call x2  # emulated divisions, once per thread
        const int h = g / p.nwg * p.G + w / p.nwq;  // NOLINT(custom-sycl-int-div): once per thread
        const int t = w % p.nwq * R + r;  // NOLINT(custom-sycl-int-div): once per thread
        if (t < p.nq) {
            simd<float, 16> x;
            x.copy_from(p.o + (((size_t) g * (D / 16) + d) * R + r) * 16);
            const float l = p.ml[((size_t) g * 2 + 1) * R + r];
            x *= l > 0.0f ? 1.0f / l : 0.0f;
            x.copy_to(p.dst + ((size_t) t * p.nkvh * p.G + h) * D + d * 16);
        }
    });
}

template <int D, bool IS_V> void fa_xmx_unpack_dispatch(const ggml_tensor * t, sycl::queue & q, const fa_xmx_params & p, int c0, int c1) {
    if constexpr (D % GGML_SYCL_KV_SOA_SPAN == 0) {
        if (ggml_sycl_kv_is_soa(t)) {
            fa_xmx_unpack_kv<block_q8_0, GGML_SYCL_KV_SOA_SPAN / QK8_0, D, IS_V>(q, p, sizeof(block_q8_0), c0, c1);
            return;
        }
    }
    switch (t->type) {
#define FA_XMX_CASE(name, block)                                                                                         \
        case GGML_TYPE_##name:                                                                                           \
            fa_xmx_unpack_kv<block, 0, D, IS_V>(q, p, ggml_row_size(t->type, 32), c0, c1);                         \
            break;
        FA_XMX_KV_TYPES(FA_XMX_CASE)
#undef FA_XMX_CASE
        default: GGML_ABORT("fattn-xmx: unsupported K/V type %s", ggml_type_name(t->type));
    }
}

bool fa_xmx_type_ok(ggml_type type) {
    switch (type) {
#define FA_XMX_CASE(name, block) case GGML_TYPE_##name:
        FA_XMX_KV_TYPES(FA_XMX_CASE)
#undef FA_XMX_CASE
            return true;
        default:
            return false;
    }
}

template <int D> void fa_xmx_run(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    constexpr int       STEP = FA_XMX_KT * (D / 16);

    fa_xmx_params p;
    p.nq   = Q->ne[1];
    p.nkv  = rows ? rows->ne[0] : K->ne[1];
    p.nkvh = K->ne[2];
    p.G    = Q->ne[2] / K->ne[2];
    p.nwq  = (p.nq + FA_XMX_R - 1) / FA_XMX_R;
    p.nwg  = p.nwq * p.G;
    p.nbq1 = Q->nb[1];
    p.nbq2 = Q->nb[2];
    p.nbk1 = K->nb[1];
    p.nbk2 = K->nb[2];
    p.nbv1 = V->nb[1];
    p.nbv2 = V->nb[2];
    p.nbm1 = mask ? mask->nb[1] : 0;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));

    const int64_t fit = FA_XMX_KV_BYTES / ((size_t) p.nkvh * D * 2 * sizeof(half)) / STEP * STEP;
    p.chunk           = std::min<int64_t>(GGML_PAD(p.nkv, STEP), std::max<int64_t>(fit, 4 * STEP));
    p.kg_stride       = p.chunk / 16;

    const size_t nr   = (size_t) p.nkvh * p.nwg * FA_XMX_R;
    const size_t nk   = (size_t) p.nkvh * p.chunk * D;
    // whole cache lines: fa_xmx_load() needs 64-byte alignment
    ggml_sycl_pool_alloc<half>  qkv(ctx.pool(), nr * D + 2 * nk + 32);
    ggml_sycl_pool_alloc<float> acc(ctx.pool(), nr * D + nr * 2 + 16);
    p.q  = (half *) GGML_PAD((uintptr_t) qkv.get(), 64);
    p.k  = p.q + nr * D;
    p.v  = p.k + nk;
    p.o  = (float *) GGML_PAD((uintptr_t) acc.get(), 64);
    p.ml = p.o + nr * D;

    sycl::queue & q = *ctx.stream();
    for (int64_t s = 0; s < Q->ne[3]; ++s) {
        p.Q    = (const char *) Q->data + s * Q->nb[3];
        // with row lists, all slices share one K/V stream
        p.K    = (const char *) K->data + (rows ? 0 : s * K->nb[3]);
        p.V    = (const char *) V->data + (rows ? 0 : s * V->nb[3]);
        p.rows = rows ? (const int *) rows->data + s * rows->ne[0] : nullptr;
        p.mask = mask ? (const char *) mask->data + (s % mask->ne[3]) * mask->nb[3] : nullptr;
        p.dst  = (float *) ((char *) dst->data + s * dst->nb[3]);

        fa_xmx_pack_q<D>(q, p);
        for (int c0 = 0; c0 < p.nkv; c0 += p.chunk) {
            const int c1 = std::min(p.nkv, c0 + p.chunk);
            fa_xmx_unpack_dispatch<D, false>(K, q, p, c0, c1);
            fa_xmx_unpack_dispatch<D, true>(V, q, p, c0, c1);
            if (mask) {
                fa_xmx_attend<D, true>(q, p, c0, c1);
            } else {
                fa_xmx_attend<D, false>(q, p, c0, c1);
            }
        }
        fa_xmx_finish<D>(q, p);
    }
}

} // namespace

bool ggml_sycl_flash_attn_ext_xmx_supported(int device, const ggml_tensor * dst) {
    const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
    if (!g_ggml_sycl_fa_xmx || (arch != gpu_arch::intel_gpu_bmg_g21 && arch != gpu_arch::intel_gpu_bmg_g31)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (dst->src[4] || Q->type != GGML_TYPE_F32 || !fa_xmx_type_ok(K->type) || !fa_xmx_type_ok(V->type)) {
        return false;
    }
    // the attention bias (#34061) is not read here
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    const ggml_tensor * rows = dst->src[5];
    if (rows && (!mask || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || rows->ne[1] != Q->ne[3])) {
        return false;
    }
    const int64_t nkv  = rows ? rows->ne[0] : K->ne[1];
    const int64_t n_st = rows ? 1 : Q->ne[3];
    const int64_t D = Q->ne[0];
    if ((D != 64 && D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (Q->ne[1] < FA_XMX_MIN_Q || nkv < FA_XMX_MIN_KV || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || K->ne[3] != n_st || V->ne[3] != n_st) {
        return false;
    }
    // the slots past the live cells of a gathered node hold stale data
    if (ggml_get_op_params_i32(dst, 4) == GGML_SYCL_FATTN_GATHERED) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    for (const ggml_tensor * t : { K, V }) {
        // a chunk's rows are gathered at 32-bit offsets of even bytes
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 2 != 0 || t->nb[1] * t->ne[1] > UINT32_MAX ||
            (D % GGML_SYCL_KV_SOA_SPAN != 0 && ggml_sycl_kv_is_soa(t))) {
            return false;
        }
    }
    // the other kernels are faster with a dense mask
    if (mask && (!ggml_sycl_kq_mask_is_bits(mask) || mask->ne[2] != 1 || mask->ne[0] < nkv || mask->ne[1] < Q->ne[1] ||
                 Q->ne[3] % mask->ne[3] != 0)) {
        return false;
    }
    return Q->nb[0] == sizeof(float);
}

void ggml_sycl_flash_attn_ext_xmx(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->ne[0]) {
        case  64: fa_xmx_run< 64>(ctx, dst); break;
        case 128: fa_xmx_run<128>(ctx, dst); break;
        case 256: fa_xmx_run<256>(ctx, dst); break;
        default:  GGML_ABORT("fattn-xmx: unsupported head size %d", (int) dst->src[0]->ne[0]);
    }
}

#else

bool ggml_sycl_flash_attn_ext_xmx_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
}

void ggml_sycl_flash_attn_ext_xmx(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-xmx: not built for this target");
}

#endif // GGML_SYCL_FA_XMX_BUILD
