#include "ggml-impl.h"
#include "dsv4-hc.hpp"
#include "element_wise.hpp"  // op_exp, for sigmoid parity with the unfused chain

#include <cmath>
#include <type_traits>

#if defined(__INTEL_LLVM_COMPILER)
    #include <sycl/ext/intel/esimd.hpp>
    #define GGML_SYCL_DSV4_HC_HAS_ESIMD
#endif

static constexpr int DSV4_HC = 4;

// tunable: one work-item per (embedding element, token)
static constexpr int dsv4_hc_pre_block_size = 256;

// gated: the weight is a per-element gate [n_embd, hc, n_tokens] passed through a sigmoid.
// otherwise it is one weight per (stream, token).
template <bool gated>
static void dsv4_hc_pre_f32_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd0, int64_t sd1,
        float scale,
        queue_ptr stream) {
    const int64_t nr = n_embd * n_tokens;
    const int64_t num_blocks = (nr + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * dsv4_hc_pre_block_size),
                          sycl::range<1>(dsv4_hc_pre_block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = item.get_global_id(0);
            if (ir >= nr) {
                return;
            }

            const int64_t i0 = ir % n_embd;
            const int64_t it = ir / n_embd;

            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
                float wv;
                if constexpr (gated) {
                    const float gv = weights[i0*sw0 + ih*sw1 + it*sw2];
                    wv = 1.0f / (1.0f + sycl::exp(-gv));
                } else {
                    wv = weights[ih*sw0 + it*sw1];
                }
                sum += xv * wv;
            }

            dst[i0*sd0 + it*sd1] = scale * sum;
        });
}

static void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

// kernel-lint: allow single dsv4_hc_comb_f32_sycl  # the 16 mixing weights of a token are read once each, through strides the graph chooses
static void dsv4_hc_comb_f32_sycl(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter,
        queue_ptr stream) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t block_size = 256;
    const int64_t num_blocks = (n_tokens + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t it = item_ct1.get_global_id(0);

            if (it >= n_tokens) {
                return;
            }

            const float scale_comb = scale[2*ss0];
            float comb[DSV4_HC*DSV4_HC];

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                float max = -INFINITY;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
                    comb[idx] = v;
                    max = fmaxf(max, v);
                }

                float sum = 0.0f;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = expf(comb[idx] - max);
                    comb[idx] = v;
                    sum += v;
                }

                const float inv_sum = 1.0f / sum;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    comb[idx] = comb[idx] * inv_sum + eps;
                }
            }

            dsv4_hc_comb_norm_cols(comb, eps);
            for (int32_t i = 1; i < n_iter; ++i) {
                dsv4_hc_comb_norm_rows(comb, eps);
                dsv4_hc_comb_norm_cols(comb, eps);
            }

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
                }
            }
        });
}

// tunable: one work-item per (embedding element, stream, token)
static constexpr int dsv4_hc_post_block_size = 256;

// comb == nullptr is identity mixing: each destination stream keeps its own residual
// instead of summing across the streams.
// fused_gate: post points at the input of a scale -> sigmoid -> scale chain rather than its
// result, and the three ops are applied here. g0/g1 carry (scale, bias) for the two scales.
template <bool has_comb, bool fused_gate>
static void dsv4_hc_post_f32_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        sycl::float2 g0, sycl::float2 g1,
        queue_ptr stream) {
    const int64_t nr = n_embd * hc * n_tokens;
    const int64_t block_size = dsv4_hc_post_block_size;
    const int64_t num_blocks = (nr + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = item.get_global_id(0);
            if (ir >= nr) {
                return;
            }

            const int64_t i0   = ir % n_embd;
            const int64_t idst = (ir / n_embd) % hc;
            const int64_t it   = ir / (n_embd * hc);

            float gate = post[idst*sp0 + it*sp1];
            if constexpr (fused_gate) {
                gate = g0[0] * gate + g0[1];
                gate = 1.0f / (1.0f + op_exp(-gate));  // exactly op_sigmoid()
                gate = g1[0] * gate + g1[1];
            }

            float sum = x[i0*sx0 + it*sx1] * gate;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += residual[i0*sr0 + idst*sr1 + it*sr2];
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        });
}

// dsv4_hc_post_f32_sycl() for rows that are contiguous and 16 B aligned: a work-item takes 4
// consecutive i0, so x and residual are read and dst written as one float4 each, and the 3D range
// replaces the three 64-bit divisions per element. Every element gets the same operations in the
// same order, so the result is bit for bit the same.
template <bool has_comb, bool fused_gate>
static void dsv4_hc_post_f32_vec4_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens, int wg,
        int64_t sx1,
        int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd1, int64_t sd2,
        sycl::float2 g0, sycl::float2 g1,
        queue_ptr stream) {
    const int64_t nv = n_embd / 4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(n_tokens, hc, nv), sycl::range<3>(1, 1, wg)),
        [=](sycl::nd_item<3> item) {
            const int64_t it   = item.get_global_id(0);
            const int64_t idst = item.get_global_id(1);
            const int64_t i0   = item.get_global_id(2) * 4;

            float gate = post[idst*sp0 + it*sp1];
            if constexpr (fused_gate) {
                gate = g0[0] * gate + g0[1];
                gate = 1.0f / (1.0f + op_exp(-gate));  // exactly op_sigmoid()
                gate = g1[0] * gate + g1[1];
            }

            const sycl::float4 xv = *(const sycl::float4 *) (x + i0 + it*sx1);
            sycl::float4 sum;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum[j] = xv[j] * gate;
            }
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    const sycl::float4 rv = *(const sycl::float4 *) (residual + i0 + isrc*sr1 + it*sr2);
                    const float        c  = comb[idst*sc0 + isrc*sc1 + it*sc2];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sum[j] += rv[j] * c;
                    }
                }
            } else {
                const sycl::float4 rv = *(const sycl::float4 *) (residual + i0 + idst*sr1 + it*sr2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[j] += rv[j];
                }
            }

            *(sycl::float4 *) (dst + i0 + idst*sd1 + it*sd2) = sum;
        });
}

// dsv4_hc_pre_f32_sycl() for contiguous, 16 B aligned rows: 4 consecutive i0 per work-item and a
// 2D range, so x (and a gated weight) are read as float4 and no 64-bit division is left. Same
// operations per element in the same order, so the result is bit for bit the same.
template <bool gated>
static void dsv4_hc_pre_f32_vec4_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens, int wg,
        int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd1,
        float scale,
        queue_ptr stream) {
    const int64_t nv = n_embd / 4;
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_tokens, nv), sycl::range<2>(1, wg)),
        [=](sycl::nd_item<2> item) {
            const int64_t it = item.get_global_id(0);
            const int64_t i0 = item.get_global_id(1) * 4;

            sycl::float4 sum(0.0f);
            for (int64_t ih = 0; ih < hc; ++ih) {
                const sycl::float4 xv = *(const sycl::float4 *) (x + i0 + ih*sx1 + it*sx2);
                if constexpr (gated) {
                    const sycl::float4 gv = *(const sycl::float4 *) (weights + i0 + ih*sw1 + it*sw2);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float wv = 1.0f / (1.0f + sycl::exp(-gv[j]));
                        sum[j] += xv[j] * wv;
                    }
                } else {
                    const float wv = weights[ih*sw0 + it*sw1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sum[j] += xv[j] * wv;
                    }
                }
            }

            sycl::float4 out;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = scale * sum[j];
            }
            *(sycl::float4 *) (dst + i0 + it*sd1) = out;
        });
}

// work-group size for the float4 path, or 0 when a row is not contiguous and 16 B aligned
static int dsv4_hc_vec4_wg(const ggml_tensor * const * ts, int n, int64_t n_embd) {
    if (!(g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_HC) || n_embd % 4 != 0) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * t = ts[k];
        if (t->nb[0] != sizeof(float) || (uintptr_t) t->data % 16 != 0) {
            return 0;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return 0;
            }
        }
    }
    for (int wg : { 256, 128, 64, 32, 16 }) {
        if ((n_embd / 4) % wg == 0) {
            return wg;
        }
    }
    return 0;
}

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    queue_ptr stream = ctx.stream();

    const ggml_tensor * vec_ts[3] = { x, dst, weights };
    const int           wg        = dsv4_hc_vec4_wg(vec_ts, gated ? 3 : 2, n_embd);

    if (gated && wg > 0) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_vec4_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens, wg,
                nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd1 / sizeof(float),
                scale, stream);
    } else if (!gated && wg > 0) {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_vec4_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens, wg,
                nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd1 / sizeof(float),
                scale, stream);
    } else if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    }
}

void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    queue_ptr stream = ctx.stream();

    dsv4_hc_comb_f32_sycl(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter, stream);
}

// gate == nullptr keeps dst->src[2] as the gate; otherwise the scale -> sigmoid -> scale chain
// that produced it is folded into this launch and its three nodes are skipped by the caller.
static void dsv4_hc_post_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                              const ggml_sycl_dsv4_hc_post_gate * gate) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = gate ? gate->src : dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    // the folded chain is elementwise, so its input indexes exactly like the gate it replaces.
    // Only assert on the fused path: the plain path never carried this check and must keep
    // accepting whatever shapes it already did.
    if (gate) {
        GGML_ASSERT(post->ne[0] == hc && post->ne[1] == n_tokens);
    }

    const sycl::float2 g0(gate ? gate->s0 : 1.0f, gate ? gate->b0 : 0.0f);
    const sycl::float2 g1(gate ? gate->s1 : 1.0f, gate ? gate->b1 : 0.0f);

    queue_ptr stream = ctx.stream();

    const ggml_tensor * vec_ts[3] = { x, residual, dst };
    const int           wg        = dsv4_hc_vec4_wg(vec_ts, 3, n_embd);

    const auto launch = [&](auto has_comb, auto fused_gate) {
        if (wg > 0) {
            dsv4_hc_post_f32_vec4_sycl<decltype(has_comb)::value, decltype(fused_gate)::value>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                n_embd, hc, n_tokens, wg,
                nbx1 / sizeof(float),
                nbr1 / sizeof(float), nbr2 / sizeof(float),
                nbp0 / sizeof(float), nbp1 / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd1 / sizeof(float), nbd2 / sizeof(float),
                g0, g1, stream);
            return;
        }
        dsv4_hc_post_f32_sycl<decltype(has_comb)::value, decltype(fused_gate)::value>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            g0, g1, stream);
    };

    if (comb && gate)   { launch(std::true_type{},  std::true_type{});  }
    else if (comb)      { launch(std::true_type{},  std::false_type{}); }
    else if (gate)      { launch(std::false_type{}, std::true_type{});  }
    else                { launch(std::false_type{}, std::false_type{}); }
}

bool ggml_sycl_dsv4_hc_post_norm_ok(const ggml_tensor * hc_post, const ggml_tensor * rms, const ggml_tensor * mul) {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_POST_NORM", 1) != 0;
    if (!on) {
        return false;
    }
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * w        = mul->src[1] == rms ? mul->src[0] : mul->src[1];
    const int64_t       n_embd   = hc_post->ne[0];
    const int64_t       hc       = hc_post->ne[1];
    if (hc_post->src[3] != nullptr || rms->src[0] != hc_post || (mul->src[0] != rms && mul->src[1] != rms) ||
        hc_post->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(hc_post) || !ggml_is_contiguous(residual) || !ggml_is_contiguous_rows(x) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(w) || !ggml_are_same_shape(hc_post, mul) ||
        w->ne[0] != n_embd || hc != DSV4_HC || w->ne[1] != hc || ggml_nelements(w) != n_embd * hc ||
        n_embd % 4 != 0 || n_embd / 4 > 1024 || (n_embd / 4) % WARP_SIZE != 0 ||
        ((uintptr_t) x->data | (uintptr_t) residual->data | (uintptr_t) hc_post->data | (uintptr_t) mul->data |
         (uintptr_t) w->data) % 16 != 0 || x->nb[1] % 16 != 0) {
        return false;
    }
    return true;
}

bool ggml_sycl_op_dsv4_hc_post_fused_gate_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                               const ggml_sycl_dsv4_hc_post_gate & gate, ggml_tensor * rms,
                                               ggml_tensor * mul, const ggml_sycl_dsv4_hc_post_x * xs) {
    if (!ggml_sycl_dsv4_hc_post_norm_ok(dst, rms, mul) || gate.src == nullptr || gate.src->type != GGML_TYPE_F32) {
        return false;
    }
    scope_op_debug_print scope_dbg_print(__func__, mul, /*num_src=*/2);
    const float * x        = (const float *) dst->src[0]->data;
    const float * residual = (const float *) dst->src[1]->data;
    const float * post     = (const float *) gate.src->data;
    const ggml_tensor * wt = mul->src[1] == rms ? mul->src[0] : mul->src[1];
    const float * w        = (const float *) wt->data;
    float *       out      = (float *) dst->data;
    float *       xn       = (float *) mul->data;
    float         eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    const int64_t n_embd   = dst->ne[0];
    const int64_t hc       = dst->ne[1];
    const int64_t n_tokens = dst->ne[2];
    const int64_t sx1      = dst->src[0]->nb[1] / sizeof(float);
    const int64_t sp0      = gate.src->nb[0] / sizeof(float);
    const int64_t sp1      = gate.src->nb[1] / sizeof(float);
    const sycl::float2 g0(gate.s0, gate.b0);
    const sycl::float2 g1(gate.s1, gate.b1);
    const int nv = (int) (n_embd / 4);

    // the FFN tail computed in place of x: as moe_weighted_reduction_f32_sycl, then + shexp * sgate
    const bool    tail   = xs != nullptr;
    const float * rd     = tail && xs->reduced ? (const float *) xs->reduced->data : nullptr;
    const int64_t sr1    = rd ? xs->reduced->nb[1] / sizeof(float) : 0;
    const float * ex     = tail && !rd ? (const float *) xs->experts->data : nullptr;
    const float * ew     = tail && !rd ? (const float *) xs->weights->data : nullptr;
    const float * sh     = tail && xs->shexp ? (const float *) xs->shexp->data : nullptr;
    const float * sg     = tail && xs->shexp ? (const float *) xs->sgate->data : nullptr;
    const int     n_used = ex ? (int) xs->experts->ne[1] : 0;
    const int64_t se1    = ex ? xs->experts->nb[1] / sizeof(float) : 0;
    const int64_t se2    = ex ? xs->experts->nb[2] / sizeof(float) : 0;
    const int64_t sw1    = ex ? xs->weights->nb[1] / sizeof(float) : 0;
    const int64_t sw2    = ex ? xs->weights->nb[2] / sizeof(float) : 0;
    const int64_t ss1    = sh ? xs->shexp->nb[1] / sizeof(float) : 0;
    const int64_t sg1    = sh ? xs->sgate->nb[1] / sizeof(float) : 0;

    // one work-group per token: x is the same for every stream, so it is read (or the tail computed) once
    ctx.stream()->submit([&](sycl::handler & cgh) {
        const int n_sg = nv / WARP_SIZE;
        sycl::local_accessor<sycl::float4, 1> parts(sycl::range<1>(n_sg), cgh);
        cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_tokens, nv), sycl::range<2>(1, nv)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            constexpr int HC   = DSV4_HC;
            static_assert(HC == 4, "one float4 holds the sums of the streams");
            const int64_t it   = item.get_global_id(0);
            const int64_t i0   = item.get_local_id(1) * 4;

            // as dsv4_hc_post_f32_vec4_sycl<false, true>
            float g[HC];
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float v = post[k*sp0 + it*sp1];
                v = g0[0] * v + g0[1];
                v = 1.0f / (1.0f + op_exp(-v));
                g[k] = g1[0] * v + g1[1];
            }

            sycl::float4 xv;
            if (tail) {
                sycl::float4 m(0.0f);
                if (rd) {
                    m = *(const sycl::float4 *) (rd + i0 + it*sr1);
                }
                for (int e = 0; e < n_used; ++e) {
                    const sycl::float4 ev = *(const sycl::float4 *) (ex + i0 + e*se1 + it*se2);
                    const float        we = ew[e*sw1 + it*sw2];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        m[j] += ev[j] * we;
                    }
                }
                if (sh) {
                    const sycl::float4 sv = *(const sycl::float4 *) (sh + i0 + it*ss1);
                    const float        gv = sg[it*sg1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        m[j] += sv[j] * gv;
                    }
                }
                xv = m;
            } else {
                xv = *(const sycl::float4 *) (x + i0 + it*sx1);
            }
            const int64_t row = i0 + it*hc*n_embd;
            sycl::float4  sum[HC];
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                sum[k] = *(const sycl::float4 *) (residual + row + k*n_embd);
            }
            // the grouped RMS norm of norm.cpp: scale = rsqrt(sum(x^2) / n + eps), x * scale * gamma
            sycl::float4 ss(0.0f);
#pragma unroll
            for (int k = 0; k < HC; ++k) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gx = xv[j] * g[k];
                    sum[k][j] = gx + sum[k][j];
                    ss[k] += sum[k][j] * sum[k][j];
                }
                *(sycl::float4 *) (out + row + k*n_embd) = sum[k];
            }
            // the four sums over the group with one barrier; reduce_over_group would take two for each
            const auto sgr  = item.get_sub_group();
            const int  lane = sgr.get_local_linear_id();
            const auto sg_sum = [&](sycl::float4 v) {
#pragma unroll
                for (int k = 0; k < HC; ++k) {
                    v[k] = sycl::reduce_over_group(sgr, (float) v[k], sycl::plus<float>());
                }
                return v;
            };
            ss = sg_sum(ss);
            if (lane == 0) {
                parts[sgr.get_group_linear_id()] = ss;
            }
            sycl::group_barrier(item.get_group());
            ss = sycl::float4(0.0f);
            for (int q = lane; q < n_sg; q += WARP_SIZE) {
                ss += parts[q];
            }
            ss = sg_sum(ss);
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float scale = sycl::rsqrt(ss[k] / n_embd + eps);
                const sycl::float4 wv = *(const sycl::float4 *) (w + i0 + k*n_embd);
                sycl::float4 r;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r[j] = scale * sum[k][j] * wv[j];
                }
                *(sycl::float4 *) (xn + row + k*n_embd) = r;
            }
        });
    });
    return true;
}

void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    dsv4_hc_post_impl(ctx, dst, /*gate=*/nullptr);
}

void ggml_sycl_op_dsv4_hc_post_fused_gate(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                          const ggml_sycl_dsv4_hc_post_gate & gate) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    GGML_ASSERT(gate.src != nullptr);
    dsv4_hc_post_impl(ctx, dst, &gate);
}

// tunable: sub-groups (embedding elements) per work-group of the fused up-projection + hc_pre
static constexpr int dsv4_hc_pre_up_sg_per_wg = 16;
// tokens per launch: each one adds an activation row to local memory and accumulators to every lane
static constexpr int64_t dsv4_hc_pre_up_max_tokens = 4;
// the activation of all tokens sits in local memory: 32 KiB at most
static constexpr int64_t dsv4_hc_pre_up_max_cols = 2048;

// dst[i0, t] = out_scale * sum_h x[i0, h, t] * sigmoid(gate[i0 + h*n_embd, t]), with
// gate = W_up * silu(act_scale*lo + act_bias). W_up is Q8_0 in the reordered SoA layout:
// [qs: nrows*ncols int8] [d: nrows*ncols/QK8_0 half]. The work-group first writes the activation
// for all NT tokens to local memory. Then one sub-group per i0 takes the HC weight rows of element
// i0, so the combine needs no other sub-group, and reads them once for all tokens. Lane l takes
// the 4-byte words l, l + WARP_SIZE, ... of a row.
// kernel-lint: allow narrow,single dsv4_hc_pre_up_q8_0_sycl  # fallback of the ESIMD kernel: a block scale is an f16 of its own shared by 8 lanes
template <int HC, int NT>
static void dsv4_hc_pre_up_q8_0_sycl(
        const float * lo, const void * vw, const float * x, float * dst,
        int ncols, int64_t n_embd,
        int64_t slo1, int64_t sx1, int64_t sx2, int64_t sd1,
        float act_scale, float act_bias, float out_scale,
        queue_ptr stream) {
    const int64_t      nrows = HC * n_embd;
    const int          nblk  = ncols / QK8_0;
    const int          nw    = ncols / 4;
    const int8_t *     qs    = (const int8_t *) vw;
    const sycl::half * d     = (const sycl::half *) (qs + nrows * ncols);

    constexpr int wg   = dsv4_hc_pre_up_sg_per_wg * WARP_SIZE;
    const int64_t n_wg = ceil_div(n_embd, dsv4_hc_pre_up_sg_per_wg);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::float4, 1> act(sycl::range<1>(NT * nw), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                for (int iw = item.get_local_id(0); iw < NT * nw; iw += wg) {
                    const float * lo_w = lo + (iw / nw) * slo1 + 4 * (iw % nw);
                    sycl::float4 a;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[j] = op_silu(act_scale * lo_w[j] + act_bias);
                    }
                    act[iw] = a;
                }
                sycl::group_barrier(item.get_group());

                const auto    sg   = item.get_sub_group();
                const int64_t i0   = item.get_group(0) * dsv4_hc_pre_up_sg_per_wg + sg.get_group_linear_id();
                const int     lane = sg.get_local_linear_id();
                if (i0 >= n_embd) {
                    return;
                }

                float acc[NT][HC] = {};
                for (int w = lane; w < nw; w += WARP_SIZE) {
                    const int ib = 4 * w / QK8_0;

                    sycl::float4 a[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        a[t] = act[t * nw + w];
                    }

#pragma unroll
                    for (int h = 0; h < HC; ++h) {
                        const int64_t row = i0 + h*n_embd;
                        const sycl::vec<int8_t, 4> q = *(const sycl::vec<int8_t, 4> *) (qs + row*ncols + 4*w);
                        const float dq = d[row*nblk + ib];
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            acc[t][h] += dq * (q[0]*a[t][0] + q[1]*a[t][1] + q[2]*a[t][2] + q[3]*a[t][3]);
                        }
                    }
                }

#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    float sum = 0.0f;
#pragma unroll
                    for (int h = 0; h < HC; ++h) {
                        const float g = sycl::reduce_over_group(sg, acc[t][h], sycl::plus<float>());
                        sum += x[i0 + h*sx1 + t*sx2] * (1.0f / (1.0f + sycl::exp(-g)));
                    }
                    if (lane == 0) {
                        dst[i0 + t*sd1] = out_scale * sum;
                    }
                }
            });
    });
}

#ifdef GGML_SYCL_DSV4_HC_HAS_ESIMD
// GGML_SYCL_FUSE_HC_PRE=2, one token: an ESIMD thread takes NI consecutive embedding elements. For each of the HC
// streams their NI weight rows are adjacent, so a thread issues one block load of NI * NB * 32 int8 and one of the
// NI * NB scales per stream, all before any arithmetic, and computes the activation itself: no local memory, no
// barrier and no cross-lane reductions. The sub-group kernel above loads 4 bytes per lane, ~3 times per row, and
// spends 4 reductions and a barrier on each element; at 10240 x 320 it streams at ~58% of the VRAM bandwidth.
// kernel-lint: allow single dsv4_hc_pre_up_q8_0_esimd<4, 1, 10>  # one-stream case: a mixing weight and a stream element per step, streams have their own strides
template <int HC, int NI, int NB>
static void dsv4_hc_pre_up_q8_0_esimd(
        const float * lo, const void * vw, const float * x, float * dst,
        int64_t n_embd, int64_t sx1,
        float act_scale, float act_bias, float out_scale,
        queue_ptr stream) {
    constexpr int ncols = NB * QK8_0;
    constexpr int wg    = 16;
    const int64_t nrows = HC * n_embd;
    const int8_t *     qs = (const int8_t *) vw;
    const sycl::half * d  = (const sycl::half *) (qs + nrows * ncols);
    const int64_t n_thr = n_embd / NI;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(ceil_div(n_thr, wg) * wg), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int64_t i0 = it.get_global_id(0) * NI;
            if (i0 >= n_embd) {
                return;
            }

            simd<int8_t, NI * ncols> q[HC];
            simd<sycl::half, NI * NB> dh[HC];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                const int64_t row = i0 + h * n_embd;
                q[h]  = block_load<int8_t, NI * ncols>(qs + row * ncols);
                // the weight data is 4-byte aligned and NB is even, so the scales of a row are too
                static_assert(NB % 2 == 0, "whole dwords of scales");
                dh[h] = block_load<sycl::half, NI * NB>(d + row * NB, overaligned_tag<4>{});
            }

            simd<float, ncols> a = block_load<float, ncols>(lo);
            a = act_scale * a + act_bias;
            a = a / (1.0f + exp(-a));

            simd<float, NI> sum = 0.0f;
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                simd<float, NI * NB> df = convert<float>(dh[h]);
                simd<float, NI>      g;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    simd<float, 32> acc = 0.0f;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        simd<int8_t, 32> qb = q[h].template select<32, 1>((i * NB + b) * 32);
                        acc += convert<float>(qb) * (a.template select<32, 1>(b * 32) * df[i * NB + b]);
                    }
                    g[i] = reduce<float>(acc, std::plus<>{});
                }
                simd<float, NI> xv = block_load<float, NI>(x + i0 + h * sx1, element_aligned_tag{});
                sum += xv * (1.0f / (1.0f + exp(-g)));
            }
            sum *= out_scale;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                dst[i0 + i] = sum[i];
            }
        });
}
#endif

bool ggml_sycl_match_dsv4_hc_pre_up(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_dsv4_hc_pre_up_match & match,
                                    bool any_tokens) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_fuse_hc_pre || node_idx + 3 >= cgraph->n_nodes) {
        return false;
    }

    ggml_tensor * scale = cgraph->nodes[node_idx];
    ggml_tensor * unary = cgraph->nodes[node_idx + 1];
    ggml_tensor * up    = cgraph->nodes[node_idx + 2];
    if (scale->op != GGML_OP_SCALE || unary->op != GGML_OP_UNARY || up->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_unary_op(unary) != GGML_UNARY_OP_SILU || unary->src[0] != scale || up->src[1] != unary) {
        return false;
    }

    // the span ends at the hc_pre; only views of the gate (or other no-op views) sit before it
    int idxs[8] = { node_idx, node_idx + 1, node_idx + 2 };
    enum ggml_op ops[8] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT };
    int n = 3;
    int last = -1;
    for (int j = node_idx + 3; j < cgraph->n_nodes && j <= node_idx + 6; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_DSV4_HC_PRE) {
            last = j;
            break;
        }
        if (t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW) {
            return false;
        }
        if (t->view_src == up) {
            idxs[n] = j;
            ops[n]  = t->op;
            n++;
        }
    }
    if (last < 0) {
        return false;
    }
    idxs[n] = last;
    ops[n]  = GGML_OP_DSV4_HC_PRE;
    n++;

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &last, 1)) {
        return false;
    }

    ggml_tensor *       dst  = cgraph->nodes[last];
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * gate = dst->src[1];
    const ggml_tensor * lo   = scale->src[0];
    const ggml_tensor * w    = up->src[0];

    // the gated form of hc_pre, reading the up output as [n_embd, hc, n_tokens] from offset 0
    if (ggml_get_op_params_i32(dst, 1) == 0 || gate->view_src != up || gate->view_offs != 0 || !ggml_is_contiguous(gate)) {
        return false;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];
    if (x->ne[1] != DSV4_HC || x->ne[3] != 1 || (!any_tokens && n_tokens > dsv4_hc_pre_up_max_tokens) || !ggml_are_same_shape(x, gate)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }

    // lo [ncols, n_tokens] -> scale -> silu -> up [hc*n_embd, n_tokens]
    const int64_t ncols = lo->ne[0];
    if (w->type != GGML_TYPE_Q8_0 || ncols % QK8_0 != 0 || ncols > dsv4_hc_pre_up_max_cols || w->ne[0] != ncols || w->ne[1] != DSV4_HC * n_embd ||
        !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1 || (uintptr_t) w->data % 4 != 0) {
        return false;
    }
    // a wide ubatch stores the silu in f16 for the up projection [GGML_SCHED_NARROW]; the fused kernel never runs
    // there, but the allocation dependency asked for with any_tokens must not depend on it
    if (lo->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        (unary->type != GGML_TYPE_F32 && !(any_tokens && unary->type == GGML_TYPE_F16))) {
        return false;
    }
    if (!ggml_is_contiguous_rows(lo) || lo->ne[1] != n_tokens || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        !ggml_are_same_shape(lo, unary) || up->ne[1] != n_tokens) {
        return false;
    }

    match.scale = scale;
    match.unary = unary;
    match.up    = up;
    match.dst   = dst;
    match.last  = last;
    return true;
}

void ggml_sycl_op_dsv4_hc_pre_up_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_dsv4_hc_pre_up_match & match) {
    scope_op_debug_print scope_dbg_print(__func__, match.dst, /*num_src=*/2);

    const ggml_tensor * lo  = match.scale->src[0];
    const ggml_tensor * w   = match.up->src[0];
    const ggml_tensor * x   = match.dst->src[0];
    ggml_tensor *       dst = match.dst;

    float act_scale;
    float act_bias;
    memcpy(&act_scale, (const float *) match.scale->op_params + 0, sizeof(float));
    memcpy(&act_bias,  (const float *) match.scale->op_params + 1, sizeof(float));
    const float out_scale = ggml_get_op_params_f32(dst, 0);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];

    const auto launch = [&](auto nt) {
        dsv4_hc_pre_up_q8_0_sycl<DSV4_HC, decltype(nt)::value>(
                (const float *) lo->data, w->data, (const float *) x->data, (float *) dst->data,
                (int) lo->ne[0], n_embd,
                lo->nb[1] / sizeof(float), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), dst->nb[1] / sizeof(float),
                act_scale, act_bias, out_scale, ctx.stream());
    };

#ifdef GGML_SYCL_DSV4_HC_HAS_ESIMD
    // the ESIMD kernel holds one 10-block row set per stream in registers: decode, and the qwen4exp shape
    static const int esimd_ni = ggml_sycl_get_env("GGML_SYCL_HC_PRE_UP_NI", 2);
    if (g_ggml_sycl_fuse_hc_pre >= 2 && g_ggml_sycl_enable_esimd && n_tokens == 1 && lo->ne[0] == 10 * QK8_0 &&
        n_embd % 4 == 0 && x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float)) {
        const auto launch_esimd = [&](auto ni) {
            dsv4_hc_pre_up_q8_0_esimd<DSV4_HC, decltype(ni)::value, 10>(
                (const float *) lo->data, w->data, (const float *) x->data, (float *) dst->data, n_embd,
                x->nb[1] / sizeof(float), act_scale, act_bias, out_scale, ctx.stream());
        };
        if (esimd_ni == 1) {
            launch_esimd(std::integral_constant<int, 1>{});
        } else if (esimd_ni == 4) {
            launch_esimd(std::integral_constant<int, 4>{});
        } else {
            launch_esimd(std::integral_constant<int, 2>{});
        }
        return;
    }
#endif
    switch (n_tokens) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("fused hc_pre: unsupported n_tokens %d", (int) n_tokens);
    }
}
