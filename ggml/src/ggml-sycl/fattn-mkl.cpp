// Flash attention via oneMKL GEMM (XMX-accelerated).
// Uses column_major::gemm for Q*K^T and S*V matmuls
// with an online softmax SYCL kernel.
//
// All GQA query heads sharing a KV head are batched into single
// GEMM calls, amortizing MKL launch overhead across K and V reuse.
//

#include "common.hpp"
#include "fattn-common.hpp"
#include "convert.hpp"
#include "fattn.hpp"
#include <oneapi/mkl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <chrono>

#define MKL_FA_CHUNK_SIZE_KV 8192

// Number of query rows processed per tile. The score buffers (KQ_f32, S_f16)
// are sized q_tile_rows * chunk_size, so this bounds their footprint
// regardless of batch size (n_query_rows = n_queries * gqa_ratio). A typical
// single-ubatch prefill (e.g. ubatch 1024 * gqa 8 = 8192 rows) is exactly one
// tile, so it runs with no extra iterations. Larger batches tile and stay
// bounded. Override with GGML_SYCL_MKL_FA_Q_TILE.
#define MKL_FA_Q_TILE 8192

// Without GGML_SYCL_MKL_FA_Q_TILE, a tile's f32 scores are capped to this size (768 rows at 8192 cells).
// Each tile and chunk costs three host launches. With 8 MiB tiles the scores stayed in L2, but at long
// context the launches, not the GPU, set the pace of a pipelined prefill.
#define MKL_FA_Q_TILE_L2_BYTES (24 << 20)

#define MKL_FA_WG_SIZE 256

using oneapi::mkl::transpose;
using oneapi::mkl::blas::column_major::gemm;
namespace mx = sycl::ext::oneapi::experimental::matrix;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Pack all GQA Q heads for one KV head into fp16, applying q_scale.
// Launches one kernel per GQA group — each kernel copies exactly
// n_queries * DKQ elements using the per-group dst offset and
// per-head source stride.
static void mkl_fa_pack_q_fp16(
    dpct::queue_ptr stream,
    sycl::half * __restrict dst,
    const float * __restrict q_src,
    int n_queries, int DKQ,
    int gqa_ratio, int kvh_base_head,
    float q_scale, int64_t q_row_stride, int64_t q_head_stride,
    int64_t wg_size) {

    for (int iqg = 0; iqg < gqa_ratio; iqg++) {
        int     iqh       = kvh_base_head + iqg;
        sycl::half * dst_g = dst + (int64_t)iqg * n_queries * DKQ;

        const int64_t n_elem = (int64_t)n_queries * DKQ;
        const int64_t wg = ((n_elem + wg_size - 1) / wg_size) * wg_size;
        // work-item ids are below 2^31, so fastdiv is exact
        const sycl::uint3 div_d = init_fastdiv_values(DKQ);

        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>(wg, wg_size),
                [=](sycl::nd_item<1> item) {
                    int64_t e = item.get_global_id(0);
                    if (e >= n_elem) return;

                    const sycl::uint2 qd = fast_div_modulo((uint32_t) e, div_d);
                    int64_t q = qd.x();
                    int64_t d = qd.y();

                    // Stride-aware source offset: handles permuted,
                    // sliced, or contiguous Q tensor layouts.
                    int64_t src_off = d
                        + q * q_row_stride
                        + (int64_t)iqh * q_head_stride;

                    // kernel-lint: store16  # an f16 value per lane, the rows of a query group are not contiguous
                    dst_g[e] = sycl::half(
                        q_src[src_off] * q_scale);
                });
        });
    }
}

// Pack Q as VNNI f16 for the online Q8_0 KQ kernel.
static void mkl_fa_pack_q_xmx(
    dpct::queue_ptr stream,
    sycl::half * __restrict dst,
    const float * __restrict q_src,
    int n_queries, int DKQ, int n_query_rows, int n_query_rows_padded,
    int kvh_base_head,
    float q_scale, int64_t q_row_stride, int64_t q_head_stride) {

    const int kpairs = DKQ / 2;
    const sycl::uint3 nq_fd = init_fastdiv_values(n_queries);
    stream->parallel_for(sycl::range<2>(kpairs, n_query_rows_padded), [=](sycl::id<2> id) {
        const int kp  = id[0];
        const int row = id[1];
        sycl::half v0 = 0.0f;
        sycl::half v1 = 0.0f;
        if (row < n_query_rows) {
            const int iqg = fastdiv((uint32_t) row, nq_fd);
            const int q   = row - iqg * n_queries;
            const int iqh = kvh_base_head + iqg;
            const float * src = q_src + (int64_t)q * q_row_stride + (int64_t)iqh * q_head_stride + 2 * kp;
            v0 = sycl::half(src[0] * q_scale);
            v1 = sycl::half(src[1] * q_scale);
        }
        sycl::half * out = dst + ((size_t)kp * n_query_rows_padded + row) * 2;
        out[0] = v0;
        out[1] = v1;
    });
}

// Zero-initialize the online softmax state arrays.
// KQ_max → -inf, KQ_sum → 0, VKQ_accum → 0.
// Merged into one kernel to avoid per-array launch overhead.
static void mkl_fa_init_softmax_state(
    dpct::queue_ptr stream,
    float * kmax, float * ksum, float * vacc,
    int n_query_rows, int DV, int64_t wg_size) {

    const float    neg_inf   = -1e30f;
    const int64_t  n_maxsum  = n_query_rows;
    const int64_t  n_vacc    = vacc ? (int64_t)n_query_rows * DV : 0;
    const int64_t  total     = (n_vacc > n_maxsum) ? n_vacc : n_maxsum;
    const int64_t  wg = ((total + wg_size - 1) / wg_size) * wg_size;

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(wg, wg_size),
            [=](sycl::nd_item<1> item) {
                int64_t i = item.get_global_id(0);
                if (i < n_maxsum) {
                    kmax[i] = neg_inf;
                    ksum[i] = 0.0f;
                }
                if (i < n_vacc) {
                    vacc[i] = 0.0f;
                }
            });
    });
}

// Online softmax over one KV chunk for a tile of GQA query rows.
// The tile spans absolute rows [q0, q0 + q_rows). Score buffers
// (KQ_f32/S_f16) are indexed RELATIVE to the tile; the persistent state
// (VKQ_accum/KQ_max/KQ_sum) and mask are indexed by ABSOLUTE row.
// One WORK-GROUP per query row (local size = wg_size): work-items stride
// over the chunk so adjacent items touch adjacent elements (coalesced),
// the row max/sum come from group reductions, and the DV-long VKQ
// rescale is spread across the items. Item 0 is the sole writer of
// KQ_max/KQ_sum; its writes are ordered after every other item's reads
// by the second group reduction (a collective). Per-element math is
// identical to the original one-item-per-row kernel: softcap before
// mask, native::exp, -1e30 sentinel, half-precision S. Only the float
// summation order differs (tree vs serial), i.e. last-ulp level.
template <int SEL>
static void mkl_fa_online_softmax_chunk(
    dpct::queue_ptr stream,
    float * __restrict KQ_f32,
    sycl::half * __restrict S_f16,
    float * __restrict KQ_max,
    float * __restrict KQ_sum,
    float * __restrict VKQ_accum,
    int q0, int q_rows, int n_queries, int DV,
    int chunk_size, int chunk_start,
    int kvh_head,
    const sycl::half * mask_data, int64_t mask_head_stride,
    int64_t mask_row_stride, int mask_n_heads,
    const uint32_t * sel_bits, int64_t sel_words,
    float logit_softcap, int64_t wg_size) {

    // One work-group per query row: exactly q_rows groups of wg_size
    // items. q_rows * wg_size is already a multiple of wg_size, so unlike
    // the one-item-per-row kernels there is no round-up / tail guard.
    const int64_t wg         = q_rows * wg_size;
    const int     local_size = (int) wg_size;  // stride in the loops below
    const sycl::uint3 nq_fd         = init_fastdiv_values(n_queries);
    const sycl::uint3 mask_heads_fd = init_fastdiv_values(std::max(mask_n_heads, 1));
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(wg, wg_size),
            [=](sycl::nd_item<1> item) {
                const int local_id = (int)item.get_local_id(0);
                const int row = (int)item.get_group(0); // tile-relative
                const int jc_abs    = q0 + row;
                const int gqa_group = fastdiv((uint32_t) jc_abs, nq_fd);
                const int q_row     = jc_abs - gqa_group * n_queries;
                // Score buffers are tile-local (relative index).
                const float * __restrict KQ_row = KQ_f32
                    + row * (int64_t)chunk_size;
                sycl::half * __restrict S_row = S_f16
                    + row * (int64_t)chunk_size;
                // Persistent accumulator is full-sized (absolute index).
                float * __restrict vkq = VKQ_accum
                    + jc_abs * (int64_t)DV;
                const sycl::half * mask_h = nullptr;
                int64_t m_stride = 0;
                if (SEL != 2 && mask_data) {
                    int m_head = (mask_n_heads > 1)
                        ? fastmodulo((uint32_t) (kvh_head + gqa_group), mask_heads_fd) : 0;
                    mask_h   = mask_data + (int64_t)m_head * mask_head_stride;
                    m_stride = mask_row_stride;
                }
                const uint32_t * __restrict sel_row = SEL ? sel_bits + q_row * sel_words : nullptr;
                // Score at chunk offset i - original per-element math.
                auto score = [&](int i) {
                    const int c = chunk_start + i;
                    if (SEL) {
                        const uint32_t w = sel_row[c >> 5];
                        if (((w >> (c & 31)) & 1u) == 0) {
                            return -INFINITY;
                        }
                    }
                    float s = KQ_row[i];
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * sycl::tanh(s);
                    }
                    // SEL 2 folds the causal mask into the bit, so the dense mask is not read
                    if (SEL != 2 && mask_h) {
                        // kernel-lint: load16  # an f16 mask cell per lane
                        s += (float)mask_h[q_row * m_stride + c];
                    }
                    return s;
                };
                // Pass 1: strided (coalesced) row-wise local maximum.
                float local_max = -1e30f;
                for (int i = local_id; i < chunk_size; i += local_size) {
                    float s = score(i);
                    if (s > local_max) local_max = s;
                }
                const float final_local_max = sycl::reduce_over_group(
                    item.get_group(), local_max, sycl::maximum<float>());
                // Rescale previous accumulator by exp(old_max - new_max)
                float old_max = KQ_max[jc_abs];
                float new_max = (old_max > final_local_max) ? old_max : final_local_max;
                float rescale = (old_max < -1e29f) ? 1.0f
                    : sycl::native::exp(old_max - new_max);
                for (int v = local_id; v < DV; v += local_size) {
                    vkq[v] *= rescale;
                }
                // Pass 2: softmax numerators, strided; S row written once.
                float local_sum = 0.0f;
                for (int i = local_id; i < chunk_size; i += local_size) {
                    float s = score(i);
                    float val = sycl::native::exp(s - new_max);
                    // kernel-lint: store16  # an f16 score per lane
                    S_row[i] = sycl::half(val);
                    local_sum += val;
                }
                const float total_sum = sycl::reduce_over_group(
                    item.get_group(), local_sum, sycl::plus<float>());
                if (local_id == 0) {
                    KQ_sum[jc_abs] = KQ_sum[jc_abs] * rescale + total_sum;
                    KQ_max[jc_abs] = new_max;
                }
            });
    });
}

// One-pass variant of the kernel above: each item keeps its scores in registers, so KQ (and the
// mask) are read once. Items take float4 steps; the row stride ld is a multiple of 4 and cells at
// or past n are padding. first: the accumulator holds no data yet, so it is not rescaled.
static constexpr int MKL_FA_SM_NV = 8;  // float4 per item: rows up to MKL_FA_WG_SIZE * 32 cells

template <int SEL>
static void mkl_fa_softmax_chunk_1p(
    dpct::queue_ptr stream,
    const float * __restrict KQ_f32, sycl::half * __restrict S_f16,
    float * __restrict KQ_max, float * __restrict KQ_sum, float * __restrict VKQ_accum,
    int q0, int q_rows, int n_queries, int DV, int n, int ld, int chunk_start, bool first, int kvh_head,
    const sycl::half * mask_data, int64_t mask_head_stride, int64_t mask_row_stride, int mask_n_heads,
    const uint32_t * sel_bits, int64_t sel_words) {

    const sycl::uint3 nq_fd         = init_fastdiv_values(n_queries);
    const sycl::uint3 mask_heads_fd = init_fastdiv_values(std::max(mask_n_heads, 1));
    stream->parallel_for(sycl::nd_range<1>((size_t) q_rows * MKL_FA_WG_SIZE, MKL_FA_WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int lid       = (int) item.get_local_id(0);
            const int row       = (int) item.get_group(0);
            const int jc_abs    = q0 + row;
            const int gqa_group = fastdiv((uint32_t) jc_abs, nq_fd);
            const int q_row     = jc_abs - gqa_group * n_queries;
            const int n4        = ld / 4;

            const sycl::float4 * kq4 = (const sycl::float4 *) (KQ_f32 + (int64_t) row * ld);
            sycl::half4 *        s4  = (sycl::half4 *) (S_f16 + (int64_t) row * ld);
            const sycl::half4 *  m4  = nullptr;
            if (SEL != 2 && mask_data) {
                const int m_head = mask_n_heads > 1 ? fastmodulo((uint32_t) (kvh_head + gqa_group), mask_heads_fd) : 0;
                m4 = (const sycl::half4 *) (mask_data + m_head * mask_head_stride + q_row * mask_row_stride + chunk_start);
            }
            const uint32_t * sel_row = SEL ? sel_bits + q_row * sel_words : nullptr;

            sycl::float4 v[MKL_FA_SM_NV];
            float lmax = -1e30f;
#pragma unroll
            for (int j = 0; j < MKL_FA_SM_NV; ++j) {
                const int i = j * MKL_FA_WG_SIZE + lid;
                v[j] = sycl::float4(-INFINITY);
                if (i < n4) {
                    sycl::float4 s = kq4[i];
                    if (m4) {
                        s += m4[i].convert<float>();
                    }
                    const int c = 4 * i;
                    uint32_t keep = c + 4 <= n ? 0xFu : (1u << (n - c)) - 1;
                    if (SEL) {
                        keep &= sel_row[(chunk_start + c) >> 5] >> ((chunk_start + c) & 31);
                    }
                    v[j] = sycl::float4(keep & 1 ? s.x() : -INFINITY, keep & 2 ? s.y() : -INFINITY,
                                        keep & 4 ? s.z() : -INFINITY, keep & 8 ? s.w() : -INFINITY);
                    lmax = sycl::fmax(lmax, sycl::fmax(sycl::fmax(v[j].x(), v[j].y()), sycl::fmax(v[j].z(), v[j].w())));
                }
            }
            const float cmax    = sycl::reduce_over_group(item.get_group(), lmax, sycl::maximum<float>());
            const float old_max = KQ_max[jc_abs];
            const float new_max = old_max > cmax ? old_max : cmax;
            const float rescale = old_max < -1e29f ? 1.0f : sycl::native::exp(old_max - new_max);
            if (!first) {
                float * __restrict vkq = VKQ_accum + (int64_t) jc_abs * DV;
                for (int d = lid; d < DV; d += MKL_FA_WG_SIZE) {
                    vkq[d] *= rescale;
                }
            }
            float lsum = 0.0f;
#pragma unroll
            for (int j = 0; j < MKL_FA_SM_NV; ++j) {
                const int i = j * MKL_FA_WG_SIZE + lid;
                if (i < n4) {
                    const sycl::float4 e(sycl::native::exp(v[j].x() - new_max), sycl::native::exp(v[j].y() - new_max),
                                         sycl::native::exp(v[j].z() - new_max), sycl::native::exp(v[j].w() - new_max));
                    s4[i] = e.convert<sycl::half>();
                    lsum += (e.x() + e.y()) + (e.z() + e.w());
                }
            }
            const float total = sycl::reduce_over_group(item.get_group(), lsum, sycl::plus<float>());
            if (lid == 0) {
                KQ_sum[jc_abs] = (first ? 0.0f : KQ_sum[jc_abs] * rescale) + total;
                KQ_max[jc_abs] = new_max;
            }
        });
}

// Write one GQA group's normalized output to its destination head.
static void mkl_fa_normalize_head(
    dpct::queue_ptr stream,
    float * __restrict dst_batch,
    const float * __restrict VKQ_accum,
    const float * __restrict KQ_sum,
    int iqh, int n_queries, int DV, int n_q_heads,
    int64_t src_offset, int64_t wg_size) {

    const int64_t wg   = ((n_queries + wg_size - 1) / wg_size) * wg_size;
    const int     row0 = (int) (src_offset / DV);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(wg, wg_size),
            [=](sycl::nd_item<1> item) {
                int jc = item.get_global_id(0);
                if (jc >= n_queries) return;

                int     ksum_idx = row0 + jc;
                // a row that saw no cell gives 0, as the CPU reference does
                float   inv_sum  = KQ_sum[ksum_idx] > 0.0f ? 1.0f / KQ_sum[ksum_idx] : 0.0f;
                const float * __restrict src = VKQ_accum
                    + src_offset + jc * (int64_t)DV;
                // Interleaved dst layout (matching TILE):
                // rows alternate between heads, then increment query.
                // offset = (query * n_q_heads + head) * DV
                float * __restrict dst_row = dst_batch
                    + ((int64_t)jc * n_q_heads + iqh) * (int64_t)DV;

                for (int v = 0; v < DV; v++) {
                    dst_row[v] = src[v] * inv_sum;
                }
            });
    });
}

// Normalize all GQA heads of one KV head and scatter them to dst in one launch. Work-items walk
// DV in float4 steps, so loads and stores are contiguous across a sub-group.
static void mkl_fa_normalize_group(
    dpct::queue_ptr stream, float * __restrict dst_batch, const float * __restrict VKQ_accum,
    const float * __restrict KQ_sum, int kvh_base_head, int n_query_rows, int n_queries, int DV, int n_q_heads) {

    const int dv4 = DV / 4;
    const int rpg = MKL_FA_WG_SIZE / dv4;
    const sycl::uint3 nq_fd = init_fastdiv_values(n_queries);
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((n_query_rows + rpg - 1) / rpg * rpg, dv4), sycl::range<2>(rpg, dv4)),
        [=](sycl::nd_item<2> it) {
            const int row = (int) it.get_global_id(0);
            if (row >= n_query_rows) {
                return;
            }
            const int   v       = (int) it.get_local_id(1) * 4;
            const int   iqg     = fastdiv((uint32_t) row, nq_fd);
            const int   jc      = row - iqg * n_queries;
            const float inv_sum = KQ_sum[row] > 0.0f ? 1.0f / KQ_sum[row] : 0.0f;  // a fully masked row gives 0, not NaN
            const sycl::float4 x = *(const sycl::float4 *) (VKQ_accum + (int64_t) row * DV + v);
            *(sycl::float4 *) (dst_batch + ((int64_t) jc * n_q_heads + kvh_base_head + iqg) * DV + v) = x * inv_sum;
        });
}

// ---------------------------------------------------------------------------
// Per-chunk dequant
//
// Rather than dequantizing all of K/V up front (footprint scales with
// context), we dequant one KV-head chunk at a time into a dense
// [this_chunk x D] fp16 buffer (row-major, lda = D). The source address of
// element (head=ikvh, row=chunk_start+r, col=c) decomposes into independent
// linear terms head_off(ikvh) + row_off(chunk_start) + (r,c), so slicing a
// chunk is a clean pointer offset in every layout case. The true-Gemma-
// interleave vs padded-seq-view distinction is resolved once when the
// descriptor is built; slicing does not reintroduce it.
// ---------------------------------------------------------------------------
enum mkl_fa_kv_desc_mode {
    MKL_FA_KV_MODE_F16_DENSE       = 0,
    MKL_FA_KV_MODE_F16_INTERLEAVED = 1,
    MKL_FA_KV_MODE_QUANT_CONTIG    = 2,
    MKL_FA_KV_MODE_QUANT_NC        = 3,
};

struct mkl_fa_kv_desc {
    const char *         data = nullptr;
    ggml_type            type = GGML_TYPE_F16;
    int64_t              D    = 0;      // ne[0]
    int64_t              nb1  = 0;      // byte stride, seq dim
    int64_t              nb2  = 0;      // byte stride, head dim
    mkl_fa_kv_desc_mode  mode = MKL_FA_KV_MODE_F16_DENSE;
    int64_t              ts   = 0;      // type size (mode 3 base offset)
    int64_t              s01  = 0;      // nc row stride in blocks (mode 3)
    int64_t              s02  = 0;      // nc head stride in blocks (mode 3)
    bool                 soa  = false;  // quants/scales permuted per span; see kv-soa.hpp
};

static mkl_fa_kv_desc mkl_fa_make_desc(const ggml_tensor * T, bool interleaved) {
    mkl_fa_kv_desc d;
    d.data = (const char *)T->data;
    d.type = T->type;
    d.D    = T->ne[0];
    d.nb1  = (int64_t)T->nb[1];
    d.nb2  = (int64_t)T->nb[2];
    d.ts   = (int64_t)ggml_type_size(T->type);

    if (T->type == GGML_TYPE_F16) {
        // MLA's V cache is a 512-wide view of 576-wide K rows. Treat any
        // padded row stride as strided even when there is only one KV head.
        d.mode = interleaved || d.nb1 != d.D * (int64_t)sizeof(sycl::half)
            ? MKL_FA_KV_MODE_F16_INTERLEAVED : MKL_FA_KV_MODE_F16_DENSE;
    } else if (ggml_is_contiguously_allocated(T) && !interleaved) {
        d.mode = MKL_FA_KV_MODE_QUANT_CONTIG;
    } else {
        d.mode = MKL_FA_KV_MODE_QUANT_NC;
        d.s01 = d.nb1 / d.ts;
        d.s02 = d.nb2 / d.ts;
    }
    d.soa = ggml_sycl_kv_is_soa(T);
    return d;
}

static __dpct_inline__ const char * mkl_fa_q8_row(const mkl_fa_kv_desc & d, int head, int row) {
    if (d.mode == MKL_FA_KV_MODE_QUANT_CONTIG) {
        return d.data + (int64_t)head * d.nb2 + (int64_t)row * d.nb1;
    }
    const int64_t block = (int64_t)head * d.s02 + (int64_t)row * d.s01;
    return d.data + block * d.ts;
}

// Read block kb of a row under either packing. d.soa is uniform across the work-group, so the
// branch is free; both arms are the templated accessors, so each compiles to its own indexing.
static __dpct_inline__ void mkl_fa_q8_block(const mkl_fa_kv_desc & d, const char * row_base, int kb,
                                            const int8_t * & qs, float & scale) {
    if (d.soa) {
        using A = ggml_sycl_q8_0_access<GGML_SYCL_LAYOUT_SOA_SPAN>;
        size_t off;
        int    ib;
        ggml_sycl_q8_0_locate<GGML_SYCL_LAYOUT_SOA_SPAN>((int64_t) kb * QK8_0, off, ib);
        qs    = A::qs(row_base + off, ib);
        scale = A::d(row_base + off, ib);
    } else {
        using A = ggml_sycl_q8_0_access<GGML_SYCL_LAYOUT_CANONICAL>;
        qs    = A::qs(row_base, kb);
        scale = A::d(row_base, kb);
    }
}

static constexpr int MKL_FA_XMX_TM      = 8;
static constexpr int MKL_FA_XMX_TN      = 16;
static constexpr int MKL_FA_XMX_TK      = 16;
static constexpr int MKL_FA_XMX_ROWS    = 2 * MKL_FA_XMX_TM;
static constexpr int MKL_FA_XMX_COLS    = 2 * MKL_FA_XMX_TN;
static constexpr int MKL_FA_XMX_KSTEP   = QK8_0;
static constexpr int MKL_FA_XMX_KSPLIT  = 4;
static constexpr int MKL_FA_XMX_WG_SIZE = MKL_FA_XMX_KSPLIT * WARP_SIZE;
static_assert(MKL_FA_XMX_ROWS == WARP_SIZE, "the K stage maps one lane to one row");

[[sycl::reqd_sub_group_size(WARP_SIZE)]]
static void mkl_fa_q8_kq_tile(
    const mkl_fa_kv_desc K_desc,
    const sycl::half * __restrict__ packed_q,
    float * __restrict__ dst,
    int ikvh, int chunk_start, int M, int N, int K, int q0, int q_padded, int ldd,
    sycl::local_accessor<sycl::half, 1> tile_a,
    sycl::local_accessor<float, 1> tile_c,
    const sycl::nd_item<2> & item) {

    const auto sg      = item.get_sub_group();
    const int  sg_id   = sg.get_group_id()[0];
    const int  lane    = sg.get_local_id()[0];
    const int  m0      = item.get_group(1) * MKL_FA_XMX_ROWS;
    const int  n0      = item.get_group(0) * MKL_FA_XMX_COLS;
    const int  nstep   = K / MKL_FA_XMX_KSTEP;
    const int  a_base  = sg_id * MKL_FA_XMX_ROWS * MKL_FA_XMX_KSTEP;
    const int  c_base  = sg_id * MKL_FA_XMX_ROWS * MKL_FA_XMX_COLS;

    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, MKL_FA_XMX_TM, MKL_FA_XMX_TN> acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);
        }
    }

    const int row = m0 + lane;
    sycl::half2 * a = (sycl::half2 *)&tile_a[a_base + lane * MKL_FA_XMX_KSTEP];
    const auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(packed_q);
    const int q_stride = q_padded * 2;
    const int kb_begin = (sg_id * nstep) / MKL_FA_XMX_KSPLIT;
    const int kb_end   = ((sg_id + 1) * nstep) / MKL_FA_XMX_KSPLIT;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        if (row < M) {
            const char *   xrow = mkl_fa_q8_row(K_desc, ikvh, chunk_start + row);
            const int8_t * bq;
            float          bd;
            // kernel-lint: load16  # the f16 factor or codes of a block of 34 bytes, or an f16 score
            mkl_fa_q8_block(K_desc, xrow, kb, bq, bd);
            const sycl::half2  d    = sycl::half2((sycl::half)bd);
#pragma unroll
            for (int j = 0; j < MKL_FA_XMX_KSTEP / 2; ++j) {
                // kernel-lint: load1  # two code bytes per lane from SLM
                a[j] = d * sycl::half2((sycl::half)bq[2 * j], (sycl::half)bq[2 * j + 1]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < MKL_FA_XMX_KSTEP / 2; ++j) {
                a[j] = sycl::half2(0.0f, 0.0f);
            }
        }
        sycl::group_barrier(sg);

#pragma unroll
        for (int kt = 0; kt < MKL_FA_XMX_KSTEP / MKL_FA_XMX_TK; ++kt) {
            const int kp0 = (kb * MKL_FA_XMX_KSTEP + kt * MKL_FA_XMX_TK) / 2;
            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b,
                             MKL_FA_XMX_TK, MKL_FA_XMX_TN, mx::layout::ext_intel_packed> sub_b[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mx::joint_matrix_load(sg, sub_b[nt],
                    q_ptr + (size_t)kp0 * q_stride + (q0 + n0 + nt * MKL_FA_XMX_TN) * 2, q_stride);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a,
                                 MKL_FA_XMX_TM, MKL_FA_XMX_TK, mx::layout::row_major> sub_a;
                mx::joint_matrix_load(sg, sub_a,
                    tile_a.get_multi_ptr<sycl::access::decorated::no>() + a_base +
                        mt * MKL_FA_XMX_TM * MKL_FA_XMX_KSTEP + kt * MKL_FA_XMX_TK,
                    MKL_FA_XMX_KSTEP);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mx::joint_matrix_mad(sg, acc[mt][nt], sub_a, sub_b[nt], acc[mt][nt]);
                }
            }
        }
        sycl::group_barrier(sg);
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            mx::joint_matrix_store(sg, acc[mt][nt],
                tile_c.get_multi_ptr<sycl::access::decorated::no>() + c_base +
                    mt * MKL_FA_XMX_TM * MKL_FA_XMX_COLS + nt * MKL_FA_XMX_TN,
                MKL_FA_XMX_COLS, mx::layout::row_major);
        }
    }
    sycl::group_barrier(item.get_group());

    for (int idx = item.get_local_linear_id(); idx < MKL_FA_XMX_ROWS * MKL_FA_XMX_COLS;
         idx += MKL_FA_XMX_WG_SIZE) {
        const int r = idx / MKL_FA_XMX_COLS;
        const int c = idx - r * MKL_FA_XMX_COLS;
        if (m0 + r < M && n0 + c < N) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < MKL_FA_XMX_KSPLIT; ++s) {
                sum += tile_c[s * MKL_FA_XMX_ROWS * MKL_FA_XMX_COLS + r * MKL_FA_XMX_COLS + c];
            }
            dst[(size_t)(n0 + c) * ldd + m0 + r] = sum;
        }
    }
}

static void mkl_fa_q8_kq(
    dpct::queue_ptr stream, const mkl_fa_kv_desc & K_desc, const sycl::half * packed_q, float * dst,
    int ikvh, int chunk_start, int M, int N, int K, int q0, int q_padded, int ldd) {

    const int64_t groups_n = (N + MKL_FA_XMX_COLS - 1) / MKL_FA_XMX_COLS;
    const int64_t groups_m = (M + MKL_FA_XMX_ROWS - 1) / MKL_FA_XMX_ROWS;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> tile_a(
            MKL_FA_XMX_KSPLIT * MKL_FA_XMX_ROWS * MKL_FA_XMX_KSTEP, cgh);
        sycl::local_accessor<float, 1> tile_c(
            MKL_FA_XMX_KSPLIT * MKL_FA_XMX_ROWS * MKL_FA_XMX_COLS, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(groups_n, groups_m * MKL_FA_XMX_WG_SIZE),
                              sycl::range<2>(1, MKL_FA_XMX_WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mkl_fa_q8_kq_tile(K_desc, packed_q, dst, ikvh, chunk_start, M, N, K, q0, q_padded, ldd,
                                  tile_a, tile_c, item);
            });
    });
}

static constexpr int MKL_FA_VKQ_QM      = 8;
static constexpr int MKL_FA_VKQ_QGROUP  = 16;
static constexpr int MKL_FA_VKQ_QROWS   = MKL_FA_VKQ_QM * MKL_FA_VKQ_QGROUP;
static constexpr int MKL_FA_VKQ_DN      = 16;
static constexpr int MKL_FA_VKQ_TK      = 16;
static constexpr int MKL_FA_VKQ_WG_SIZE = MKL_FA_VKQ_QGROUP * WARP_SIZE;

// kernel-lint-scope: load16  # the f16 factor or codes of a block of 34 bytes, or an f16 score
[[sycl::reqd_sub_group_size(WARP_SIZE)]]
static void mkl_fa_q8_vkq_tile(
    const mkl_fa_kv_desc V_desc,
    const sycl::half * __restrict__ S,
    float * __restrict__ dst,
    int ikvh, int chunk_start, int chunk_size, int q_rows, int DV, int s_stride,
    sycl::local_accessor<sycl::half, 1> tile_s,
    sycl::local_accessor<sycl::half, 1> tile_v,
    sycl::local_accessor<float, 1> tile_c,
    const sycl::nd_item<2> & item) {

    const auto sg    = item.get_sub_group();
    const int  sg_id = sg.get_group_id()[0];
    const int  lid   = item.get_local_linear_id();
    const int  q0    = item.get_group(1) * MKL_FA_VKQ_QROWS;
    const int  d0    = item.get_group(0) * MKL_FA_VKQ_DN;

    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, MKL_FA_VKQ_QM, MKL_FA_VKQ_DN> acc;
    mx::joint_matrix_fill(sg, acc, 0.0f);

    for (int t0 = 0; t0 < chunk_size; t0 += MKL_FA_VKQ_TK) {
        if (lid < MKL_FA_VKQ_TK) {
            const int t = lid;
            if (t0 + t < chunk_size && d0 < DV) {
                const char *   row = mkl_fa_q8_row(V_desc, ikvh, chunk_start + t0 + t);
                const int8_t * bq;
                float          bd;
                mkl_fa_q8_block(V_desc, row, d0 / QK8_0, bq, bd);
                const sycl::half scale = (sycl::half)bd;
                // whole blocks, so the 16 bytes exist also past DV; quants are 2-byte aligned at worst
                const uint16_t * bw = (const uint16_t *)(bq + d0 % QK8_0);
#pragma unroll
                for (int d = 0; d < MKL_FA_VKQ_DN; d += 2) {
                    // kernel-lint: load1  # two code bytes per lane from SLM
                    const uint32_t w = bw[d / 2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const sycl::half value = d0 + d + j < DV
                            ? scale * (sycl::half)(int8_t)(w >> (8 * j)) : (sycl::half)0.0f;
                        tile_v[((t / 2) * MKL_FA_VKQ_DN + d + j) * 2 + t % 2] = value;
                    }
                }
            } else {
#pragma unroll
                for (int d = 0; d < MKL_FA_VKQ_DN; ++d) {
                    tile_v[((t / 2) * MKL_FA_VKQ_DN + d) * 2 + t % 2] = (sycl::half)0.0f;
                }
            }
        }

        for (int idx = lid; idx < MKL_FA_VKQ_QROWS * MKL_FA_VKQ_TK; idx += MKL_FA_VKQ_WG_SIZE) {
            const int q  = idx / MKL_FA_VKQ_TK;
            const int t  = idx - q * MKL_FA_VKQ_TK;
            const int qr = q0 + q;
            tile_s[idx] = qr < q_rows && t0 + t < chunk_size ? S[(size_t)qr * s_stride + t0 + t] : (sycl::half)0.0f;
        }
        sycl::group_barrier(item.get_group());

        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a,
                         MKL_FA_VKQ_QM, MKL_FA_VKQ_TK, mx::layout::row_major> sub_s;
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b,
                         MKL_FA_VKQ_TK, MKL_FA_VKQ_DN, mx::layout::ext_intel_packed> sub_v;
        mx::joint_matrix_load(sg, sub_s,
            tile_s.get_multi_ptr<sycl::access::decorated::no>() +
                sg_id * MKL_FA_VKQ_QM * MKL_FA_VKQ_TK,
            MKL_FA_VKQ_TK);
        mx::joint_matrix_load(sg, sub_v, tile_v.get_multi_ptr<sycl::access::decorated::no>(), MKL_FA_VKQ_DN * 2);
        mx::joint_matrix_mad(sg, acc, sub_s, sub_v, acc);
        sycl::group_barrier(item.get_group());
    }

    mx::joint_matrix_store(sg, acc,
        tile_c.get_multi_ptr<sycl::access::decorated::no>() + sg_id * MKL_FA_VKQ_QM * MKL_FA_VKQ_DN,
        MKL_FA_VKQ_DN, mx::layout::row_major);
    sycl::group_barrier(item.get_group());

    for (int idx = lid; idx < MKL_FA_VKQ_QROWS * MKL_FA_VKQ_DN; idx += MKL_FA_VKQ_WG_SIZE) {
        const int q = idx / MKL_FA_VKQ_DN;
        const int d = idx - q * MKL_FA_VKQ_DN;
        if (q0 + q < q_rows && d0 + d < DV) {
            dst[(size_t)(q0 + q) * DV + d0 + d] = tile_c[idx];
        }
    }
}

static void mkl_fa_q8_vkq(
    dpct::queue_ptr stream, const mkl_fa_kv_desc & V_desc, const sycl::half * S, float * dst,
    int ikvh, int chunk_start, int chunk_size, int q_rows, int DV, int s_stride) {

    const int64_t groups_d = (DV + MKL_FA_VKQ_DN - 1) / MKL_FA_VKQ_DN;
    const int64_t groups_q = (q_rows + MKL_FA_VKQ_QROWS - 1) / MKL_FA_VKQ_QROWS;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> tile_s(
            MKL_FA_VKQ_QROWS * MKL_FA_VKQ_TK, cgh);
        sycl::local_accessor<sycl::half, 1> tile_v(MKL_FA_VKQ_TK * MKL_FA_VKQ_DN, cgh);
        sycl::local_accessor<float, 1> tile_c(MKL_FA_VKQ_QROWS * MKL_FA_VKQ_DN, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(groups_d, groups_q * MKL_FA_VKQ_WG_SIZE),
                              sycl::range<2>(1, MKL_FA_VKQ_WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mkl_fa_q8_vkq_tile(V_desc, S, dst, ikvh, chunk_start, chunk_size, q_rows, DV, s_stride,
                                   tile_s, tile_v, tile_c, item);
            });
    });
}

// n values of back to back q8_0 blocks to f16, 8 per work-item: the arithmetic of dequantize_q8_0() with a quarter
// of its threads and messages
static void mkl_fa_dequant_q8_0(dpct::queue_ptr stream, const char * base, sycl::half * out, int64_t n) {
    const int64_t n8 = n / 8;
    const int64_t wg = (n8 + MKL_FA_WG_SIZE - 1) / MKL_FA_WG_SIZE * MKL_FA_WG_SIZE;
    stream->parallel_for(sycl::nd_range<1>(wg, MKL_FA_WG_SIZE), [=](sycl::nd_item<1> item) {
        const int64_t i = item.get_global_id(0);
        if (i >= n8) {
            return;
        }
        const block_q8_0 * b = (const block_q8_0 *) base + i / (QK8_0 / 8);
        // kernel-lint: load16  # the f16 factor of a block
        const dfloat       d = b->d;
        sycl::vec<int8_t, 8> q;
        memcpy(&q, b->qs + i % (QK8_0 / 8) * 8, sizeof(q));
        sycl::vec<sycl::half, 8> v;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dfloat x = q[j];
            x *= d;
            v[j] = x;
        }
        *(sycl::vec<sycl::half, 8> *) (out + i * 8) = v;
    });
}

// Dequant one KV-head chunk into a dense [this_chunk x D] fp16 buffer.
static void mkl_fa_dequant_chunk(
    dpct::queue_ptr stream, const mkl_fa_kv_desc & d, ggml_tensor * dst_ctx,
    sycl::half * out, int ikvh, int chunk_start, int this_chunk) {

    const int64_t D = d.D;
    if (d.soa) {
        // the canonical converters below would read the permuted span bytes as garbage
        const char * base = d.data + (int64_t)ikvh * d.nb2 + (int64_t)chunk_start * d.nb1;
        ggml_sycl_kv_soa_to_fp16(base, out, D, this_chunk, 1, d.nb1, d.nb2, stream);
        return;
    }
    switch (d.mode) {
        case MKL_FA_KV_MODE_F16_DENSE: {
            // d.data already points at this batch's KV stream (set per batch by the caller)
            const char * base = d.data + (int64_t)ikvh * d.nb2
                + (int64_t)chunk_start * d.nb1;
            stream->memcpy(out, base, (size_t)this_chunk * D * sizeof(sycl::half));
            break;
        }
        case MKL_FA_KV_MODE_F16_INTERLEAVED: {
            const char * base = d.data + (int64_t)ikvh * d.nb2
                + (int64_t)chunk_start * d.nb1;
            const int64_t row_halfs = d.nb1 / (int64_t)sizeof(sycl::half);
            const sycl::half * src = (const sycl::half *)base;
            using half8 = sycl::vec<sycl::half, 8>;
            if (D % 8 == 0 && ((uintptr_t)base | (uintptr_t)out | (uintptr_t)d.nb1) % sizeof(half8) == 0) {
                stream->parallel_for(
                    sycl::range<2>((size_t)this_chunk, (size_t)D / 8),
                    [=](sycl::item<2> it) {
                        const int64_t r = it.get_id(0);
                        const int64_t c = (int64_t)it.get_id(1) * 8;
                        *(half8 *)(out + r * D + c) = *(const half8 *)(src + r * row_halfs + c);
                    });
                break;
            }
            stream->parallel_for(
                sycl::range<2>((size_t)this_chunk, (size_t)D),
                [=](sycl::item<2> it) {
                    int64_t r = it.get_id(0);
                    int64_t c = it.get_id(1);
                    // kernel-lint: load16  # fallback for f16 cache rows that are not whole 16-byte aligned vectors
                    // kernel-lint: store16  # fallback for f16 cache rows that are not whole 16-byte aligned vectors
                    out[r * D + c] = src[r * row_halfs + c];
                });
            break;
        }
        case MKL_FA_KV_MODE_QUANT_CONTIG: {
            const char * base = d.data + (int64_t)ikvh * d.nb2
                + (int64_t)chunk_start * d.nb1;
            if (d.type == GGML_TYPE_Q8_0) {
                mkl_fa_dequant_q8_0(stream, base, out, (int64_t)this_chunk * D);
                break;
            }
            to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(d.type, dst_ctx);
            to_fp16(base, out, (int64_t)this_chunk * D, stream);
            break;
        }
        default: {  // MKL_FA_KV_MODE_QUANT_NC
            to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(d.type);
            const int64_t base_blocks = (int64_t)ikvh * d.s02
                + (int64_t)chunk_start * d.s01;
            const char * base = d.data + base_blocks * d.ts;
            // ne02 = ne03 = 1 → s02/s03 inert; head+chunk offset carried by base.
            to_fp16(base, out, D, this_chunk, 1, 1, d.s01, d.s02, d.s02, stream);
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// MKL Flash Attention orchestrator
//
// Pipeline: dequantize K/V → for each KV head:
//   pack GQA Q heads → MKL GEMM KQ → online softmax →
//   MKL GEMM VKQ → accumulate → normalize → scatter to dst
// ---------------------------------------------------------------------------
void ggml_sycl_flash_attn_ext_mkl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                  const uint32_t * sel_bits, int64_t sel_words, int sel_mode) {

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    // --- Op params ---
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *)KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *)KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *)KQV->op_params + 2, sizeof(float));

    const float q_scale = scale;

    // --- Dimensions ---
    const int DKQ        = (int)K->ne[0];
    const int DV         = (int)V->ne[0];
    const int n_queries  = (int)Q->ne[1];
    const int n_q_heads  = (int)Q->ne[2];
    const int n_kv_heads = (int)K->ne[2];
    const int n_batch    = (int)Q->ne[3];
    const int n_kv       = (int)K->ne[1];
    const int gqa_ratio  = n_q_heads / n_kv_heads;
    const int n_query_rows = n_queries * gqa_ratio;

    GGML_ASSERT(n_q_heads % n_kv_heads == 0);
    GGML_ASSERT(max_bias == 0.0f);  // ALiBi not supported
    GGML_ASSERT(Q->ne[3] == K->ne[3] || K->ne[3] == 1);

    // MLA V is a narrower view of K and needs its own strided dequantization.
    const bool V_is_K_view = V->ne[0] == K->ne[0] && V->view_src
        && (V->view_src == K || (V->view_src == K->view_src
            && V->view_offs == K->view_offs));
    // Standalone online VKQ is slower than staged oneMKL for the tested prefill shapes.
    const bool online_q8 = false;
    const int n_query_rows_padded = ((n_query_rows + MKL_FA_XMX_COLS - 1) / MKL_FA_XMX_COLS) * MKL_FA_XMX_COLS;

    static int chunk_env = ggml_sycl_get_env("GGML_SYCL_MKL_FA_CHUNK_KV", MKL_FA_CHUNK_SIZE_KV);
    int chunk_size = std::min(std::max(1, chunk_env), n_kv);

    // Query rows are processed in tiles of q_tile_rows so the score buffers
    // (KQ_f32/S_f16 = q_tile_rows * chunk_size) stay bounded regardless of
    // batch size. n_query_rows <= Q_TILE is a single tile (no extra work).
    static int q_tile_env = ggml_sycl_get_env("GGML_SYCL_MKL_FA_Q_TILE", 0);
    int q_tile_rows = std::max(1, std::min(q_tile_env > 0 ? q_tile_env : MKL_FA_Q_TILE, n_query_rows));

    // GGML_SYCL_ENABLE_MKL_FA bits: 2 keeps the per-head normalize, 4 keeps the two-pass softmax, the
    // separate accumulate and the full-size query tile
    const bool legacy = (g_ggml_sycl_enable_mkl_fa & 4) != 0;

    // GGML_SYCL_FA_MAX_MEM_MIB is a ceiling on the scratch this kernel holds at once, and it is
    // the only knob: the KV chunk and the query tile are both derived from it. The per-row
    // accumulators do not chunk, so they come off the top.
    //
    // Spend a quarter of the ceiling. The whole reason to come here is that the whole-cache copy
    // did not fit the ceiling, so replacing it with something the same size wins nothing, and a
    // quarter already buys GEMM shapes that saturate the XMX units.
    if (g_ggml_sycl_fa_max_mem_mib > 0) {
        const int64_t budget   = ((int64_t) g_ggml_sycl_fa_max_mem_mib << 20) / 4;
        const int64_t fixed    = (int64_t) n_query_rows * (DV * 4 + DKQ * 2 + 8);
        const int64_t kv_bytes = online_q8 ? 0 : (int64_t) (DKQ + (V_is_K_view ? 0 : DV)) * 2;
        // The softmax gets its parallelism from the work group, not from the tile width, so prefer
        // the widest chunk the ceiling allows: fewer dequant calls and a longer GEMM K. Narrow the
        // chunk only when the tile would otherwise be too thin for a sane GEMM.
        const int64_t want = std::min<int64_t>(64, q_tile_rows);
        while (true) {
            const int64_t avail    = budget - fixed - (int64_t) chunk_size * kv_bytes;
            const int64_t per_row  = (int64_t) chunk_size * 6 + DV * 4;
            const int64_t fits     = avail > 0 ? avail / per_row : 0;
            if (fits >= want || chunk_size <= 256) {
                q_tile_rows = (int) std::max<int64_t>(1, std::min<int64_t>(q_tile_rows, fits));
                break;
            }
            chunk_size = std::max(256, chunk_size / 2);
        }
    }
    if (q_tile_env <= 0 && !legacy) {
        const int l2_rows = MKL_FA_Q_TILE_L2_BYTES / (4 * ((chunk_size + 3) & ~3));
        q_tile_rows = std::min(q_tile_rows, std::max(32, l2_rows / 32 * 32));
    }
    if (online_q8) {
        q_tile_rows = std::max(MKL_FA_XMX_COLS, (q_tile_rows / MKL_FA_XMX_COLS) * MKL_FA_XMX_COLS);
        q_tile_rows = std::min(q_tile_rows, n_query_rows);
    }

    const int64_t wg_size = MKL_FA_WG_SIZE;

    // --- Debug output (gated by GGML_SYCL_MKL_FA_DEBUG=1) ---
    static int mkl_call_count = 0;
    mkl_call_count++;
    static int mkl_debug = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DEBUG", 0);
    const bool do_print = (mkl_debug == 1);
    static int mkl_fa_drain = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DRAIN", 0);

    const int64_t q_row_stride  = Q->nb[1] / sizeof(float);
    const int64_t q_head_stride = Q->nb[2] / sizeof(float);

    // Early interleaved detection for debug output.
    // True interleaved detection happens after dequant (nb12_fp16 == nb11_fp16),
    // but we can pre-detect on the original tensor strides.
    const bool k_early_interleaved =
        ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]);
    const bool v_early_interleaved =
        !V_is_K_view && ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]);

    if (do_print) {
        GGML_LOG_INFO("[MKL-FA] #%d D=%d DV=%d n_q=%d n_kv=%d "
                "n_qh=%d n_kvh=%d gqa=%d batch=%d K=%s V=%s "
                "chunk=%d buf=%.1fMB%s%s\n",
                mkl_call_count, DKQ, DV, n_queries, n_kv,
                n_q_heads, n_kv_heads, gqa_ratio, n_batch,
                ggml_type_name(K->type), ggml_type_name(V->type),
                chunk_size,
                (double)((int64_t)n_query_rows * chunk_size * sizeof(float))
                    / (1024.0 * 1024.0),
                k_early_interleaved ? " K_ILV" : "",
                v_early_interleaved ? " V_ILV" : "");
        if (online_q8) {
            GGML_LOG_INFO("[MKL-FA] #%d online Q8_0 XMX KQ/VKQ\n", mkl_call_count);
        }
        GGML_LOG_INFO("[MKL-FA] #%d Q-nb1=%lld Q-nb2=%lld "
                "q_rs=%lld q_hs=%lld dst_rs=%lld dst_hs=%lld\n",
                mkl_call_count,
                (long long)Q->nb[1], (long long)Q->nb[2],
                (long long)q_row_stride, (long long)q_head_stride,
                (long long)(KQV->nb[1] / sizeof(float)),
                (long long)(KQV->nb[2] / sizeof(float)));
    }

    // --- Stream and allocators ---
    dpct::queue_ptr stream = ctx.stream();

#define MKL_TAKE_TIME(t0)  auto t0 = std::chrono::steady_clock::now()
// The queue is in order, so no stage needs a drain. Drain only in debug mode, to keep the
// breakdown below attributing device time to the stage that caused it.
#define MKL_ACCUM(acc, t0) do { if (mkl_fa_drain) { stream->wait(); } if (do_print) { \
    acc += (int64_t)std::chrono::duration_cast \
    <std::chrono::microseconds>(std::chrono::steady_clock::now() - (t0)).count(); \
} } while(0)

    // Drain the work queued before this node, or the first stage below absorbs it.
    if (mkl_fa_drain) {
        stream->wait();
    }

    MKL_TAKE_TIME(t_all);

    int64_t gemm_kq_time_us  = 0;
    int64_t gemm_vkq_time_us = 0;
    int64_t softmax_time_us  = 0;
    int64_t dequant_time_us  = 0;

    MKL_TAKE_TIME(t_deq);

    // --- K/V dequant descriptors ---
    // Dequant is done per-chunk inside the KV loop (footprint independent of
    // context). Output is always dense row-major fp16 [this_chunk x D], lda=D.
    // Interleaved detection: ne[1]*nb[1] != nb[2] means heads are interleaved.
    const bool k_interleaved =
        ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]) && K->ne[2] > 1;
    const bool v_interleaved =
        ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]) && V->ne[2] > 1;

    const mkl_fa_kv_desc K_desc_all = mkl_fa_make_desc(K, k_interleaved);
    const mkl_fa_kv_desc V_desc_all = V_is_K_view
        ? K_desc_all : mkl_fa_make_desc(V, v_interleaved);

    MKL_ACCUM(dequant_time_us, t_deq);

    const bool fast_norm = (g_ggml_sycl_enable_mkl_fa & 2) == 0 && DV % 4 == 0 && MKL_FA_WG_SIZE % (DV / 4) == 0 &&
                           (uintptr_t) KQV->data % 16 == 0;
    // the VKQ GEMM adds into the accumulator (beta 1, beta 0 on the first chunk), so it needs no zero fill
    const bool gemm_acc  = !legacy && !online_q8;

    // --- Resolve mask pointers ---
    int64_t mask_head_stride = 0;
    int64_t mask_row_stride  = 0;
    int     mask_n_heads     = 0;

    if (mask) {
        // Use actual fp16 device size (2 bytes), NOT sizeof(sycl::half)
        // which may be 4 on the host in oneAPI.
        mask_head_stride = mask->nb[2] / 2;
        mask_row_stride  = mask->nb[1] / 2;
        mask_n_heads     = (int)mask->ne[2];
    }

    // --- Allocate intermediates from pool ---
    ggml_sycl_pool & pool = ctx.pool();

    ggml_sycl_pool_alloc<float>      KQ_f32(pool);      // [q_tile_rows x chunk_ld]
    ggml_sycl_pool_alloc<sycl::half> S_f16(pool);       // [q_tile_rows x chunk_ld]
    ggml_sycl_pool_alloc<float>      VKQ_chunk(pool);   // [q_tile_rows x DV]
    ggml_sycl_pool_alloc<float>      VKQ_accum(pool);   // [n_query_rows x DV] (full)
    ggml_sycl_pool_alloc<float>      KQ_max(pool);      // [n_query_rows] (full)
    ggml_sycl_pool_alloc<float>      KQ_sum(pool);      // [n_query_rows] (full)
    ggml_sycl_pool_alloc<sycl::half> Q_head_f16(pool);  // row-major fallback or VNNI-packed online Q8_0
    ggml_sycl_pool_alloc<sycl::half> K_chunk_f16(pool); // [chunk x DKQ] (per-chunk dequant)
    ggml_sycl_pool_alloc<sycl::half> V_chunk_f16(pool); // [chunk x DV] (per-chunk dequant)

    // score rows padded to 4 cells, so the one-pass softmax moves them in float4 / half4 steps
    const int chunk_ld = (chunk_size + 3) & ~3;
    // one-pass softmax: scores fit in registers, no softcap, and the f16 mask rows allow half4 loads
    // chunks must start on a 4-cell boundary, so a float4 never straddles a mask word
    const bool sm_1p = !legacy && !online_q8 && logit_softcap == 0.0f && chunk_ld <= MKL_FA_WG_SIZE * 4 * MKL_FA_SM_NV &&
                       (chunk_size % 4 == 0 || chunk_size >= n_kv) &&
                       (!mask || sel_mode == 2 ||
                        (mask_row_stride % 4 == 0 && mask_head_stride % 4 == 0 && (mask->nb[3] / 2) % 4 == 0 &&
                         (uintptr_t) mask->data % 8 == 0));

    KQ_f32.alloc((size_t)q_tile_rows * chunk_ld);
    S_f16.alloc((size_t)q_tile_rows * chunk_ld);
    if (!gemm_acc) {
        VKQ_chunk.alloc((size_t)q_tile_rows * DV);
    }
    VKQ_accum.alloc((size_t)n_query_rows * DV);
    KQ_max.alloc(n_query_rows);
    KQ_sum.alloc(n_query_rows);
    Q_head_f16.alloc((size_t)(online_q8 ? n_query_rows_padded : n_query_rows) * DKQ);

    sycl::half * V_chunk_f16_ptr = nullptr;
    if (!online_q8) {
        K_chunk_f16.alloc((size_t)chunk_size * DKQ);
        if (V_is_K_view) {
            V_chunk_f16_ptr = K_chunk_f16.ptr;   // V aliases K (DV == DKQ)
        } else {
            V_chunk_f16.alloc((size_t)chunk_size * DV);
            V_chunk_f16_ptr = V_chunk_f16.ptr;
        }
    }

    sycl::half * Q_head_f16_ptr  = Q_head_f16.ptr;
    float      * KQ_f32_ptr      = KQ_f32.ptr;
    sycl::half * S_f16_ptr       = S_f16.ptr;
    float      * VKQ_chunk_ptr   = VKQ_chunk.ptr;
    float      * VKQ_accum_ptr   = VKQ_accum.ptr;
    float      * KQ_max_ptr      = KQ_max.ptr;
    float      * KQ_sum_ptr      = KQ_sum.ptr;
    sycl::half * K_chunk_f16_ptr = K_chunk_f16.ptr;

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int ib = 0; ib < n_batch; ib++) {
        const float * Q_batch = (const float *)Q->data
            + ib * (Q->nb[3] / sizeof(float));
        float * dst_batch = (float *)KQV->data
            + ib * (KQV->nb[3] / sizeof(float));

        const sycl::half * mask_batch = nullptr;
        if (mask) {
            int m_batch = ib % (int)mask->ne[3];
            mask_batch = (const sycl::half *)mask->data
                + m_batch * (mask->nb[3] / 2);  // 2 = actual fp16 device size
        }

        // the bitmap is packed the same way as the mask: one plane of n_queries rows per batch
        const uint32_t * sel_batch = sel_bits;
        if (sel_bits && mask && mask->ne[3] > 1) {
            sel_batch += (int64_t)ib * n_queries * sel_words;
        }

        // one KV stream per sequence: batch ib reads stream ib
        mkl_fa_kv_desc K_desc = K_desc_all;
        mkl_fa_kv_desc V_desc = V_desc_all;
        if (K->ne[3] > 1) {
            K_desc.data += ib * K->nb[3];
            V_desc.data += ib * V->nb[3];
        }

        for (int ikvh = 0; ikvh < n_kv_heads; ikvh++) {
            int kvh_base_head = ikvh * gqa_ratio;

            // 1. Pack all GQA Q heads into fp16 (full n_query_rows)
            if (online_q8) {
                mkl_fa_pack_q_xmx(stream,
                    Q_head_f16_ptr, Q_batch,
                    n_queries, DKQ, n_query_rows, n_query_rows_padded,
                    kvh_base_head,
                    q_scale, q_row_stride, q_head_stride);
            } else {
                mkl_fa_pack_q_fp16(stream,
                    Q_head_f16_ptr, Q_batch,
                    n_queries, DKQ,
                    gqa_ratio, kvh_base_head,
                    q_scale, q_row_stride, q_head_stride, wg_size);
            }

            // 2. Initialize softmax state (full n_query_rows)
            mkl_fa_init_softmax_state(stream,
                KQ_max_ptr, KQ_sum_ptr, gemm_acc ? nullptr : VKQ_accum_ptr,
                n_query_rows, DV, wg_size);

            if (mkl_fa_drain) { stream->wait(); }

            // 3. KV chunk loop (OUTER): dequant each chunk once, then tile queries.
            for (int chunk_start = 0; chunk_start < n_kv; chunk_start += chunk_size) {
                int this_chunk = std::min(chunk_size, n_kv - chunk_start);
                // the mask is read in half4 steps, so a row must not end inside one
                const bool use_1p = sm_1p && (sel_mode == 2 || !mask || this_chunk % 4 == 0);
                const int  ld     = use_1p ? (this_chunk + 3) & ~3 : this_chunk;

                // 3a. Dequant this KV chunk to dense fp16 (once per chunk)
                if (!online_q8) {
                    MKL_TAKE_TIME(t0);
                    mkl_fa_dequant_chunk(stream, K_desc, KQV,
                        K_chunk_f16_ptr, ikvh, chunk_start, this_chunk);
                    if (!V_is_K_view) {
                        mkl_fa_dequant_chunk(stream, V_desc, KQV,
                            V_chunk_f16_ptr, ikvh, chunk_start, this_chunk);
                    }
                    MKL_ACCUM(dequant_time_us, t0);
                }

                // 3b. Query tile loop (INNER) — bounds KQ_f32/S_f16 footprint.
                for (int q0 = 0; q0 < n_query_rows; q0 += q_tile_rows) {
                    int q_rows = std::min(q_tile_rows, n_query_rows - q0);

                    // GEMM: KQ = Q_tile × K_chunk^T
                    {
                        MKL_TAKE_TIME(t0);
                        if (online_q8) {
                            mkl_fa_q8_kq(stream, K_desc, Q_head_f16_ptr, KQ_f32_ptr,
                                         ikvh, chunk_start, this_chunk, q_rows, DKQ,
                                         q0, n_query_rows_padded, chunk_size);
                        } else {
                            try {
                                gemm(*stream,
                                    transpose::trans, transpose::nontrans,
                                    this_chunk, q_rows, DKQ,
                                    alpha,
                                    K_chunk_f16_ptr, DKQ,
                                    Q_head_f16_ptr + (int64_t)q0 * DKQ, DKQ,
                                    beta,
                                    KQ_f32_ptr, ld);
                            } catch (sycl::exception & e) {
                                GGML_LOG_INFO("[MKL-FA] GEMM KQ: %s\n", e.what());
                                GGML_ABORT("MKL GEMM KQ failed");
                            }
                        }
                        MKL_ACCUM(gemm_kq_time_us, t0);
                    }
                    // Online softmax over this chunk for this query tile
                    {
                        MKL_TAKE_TIME(t0);
                        if (use_1p) {
                            auto softmax = sel_mode == 2 ? mkl_fa_softmax_chunk_1p<2>
                                         : sel_mode == 1 ? mkl_fa_softmax_chunk_1p<1>
                                                         : mkl_fa_softmax_chunk_1p<0>;
                            softmax(stream, KQ_f32_ptr, S_f16_ptr, KQ_max_ptr, KQ_sum_ptr, VKQ_accum_ptr,
                                    q0, q_rows, n_queries, DV, this_chunk, ld, chunk_start,
                                    gemm_acc && chunk_start == 0, kvh_base_head,
                                    mask_batch, mask_head_stride, mask_row_stride, mask_n_heads,
                                    sel_batch, sel_words);
                        } else {
                            auto softmax = sel_mode == 2 ? mkl_fa_online_softmax_chunk<2>
                                         : sel_mode == 1 ? mkl_fa_online_softmax_chunk<1>
                                                         : mkl_fa_online_softmax_chunk<0>;
                            softmax(stream,
                                KQ_f32_ptr, S_f16_ptr,
                                KQ_max_ptr, KQ_sum_ptr, VKQ_accum_ptr,
                                q0, q_rows, n_queries, DV,
                                this_chunk, chunk_start,
                                kvh_base_head,
                                mask_batch, mask_head_stride,
                                mask_row_stride, mask_n_heads,
                                sel_batch, sel_words,
                                logit_softcap, wg_size);
                        }
                        MKL_ACCUM(softmax_time_us, t0);
                    }

                    // GEMM: VKQ_chunk = S × V_chunk
                    {
                        MKL_TAKE_TIME(t0);
                        if (online_q8) {
                            mkl_fa_q8_vkq(stream, V_desc, S_f16_ptr, VKQ_chunk_ptr,
                                          ikvh, chunk_start, this_chunk, q_rows, DV, chunk_size);
                        } else {
                            try {
                                // gemm_acc: the softmax already rescaled the accumulator rows
                                const float acc_beta = gemm_acc && chunk_start > 0 ? 1.0f : 0.0f;
                                gemm(*stream,
                                    transpose::nontrans, transpose::nontrans,
                                    DV, q_rows, this_chunk,
                                    alpha,
                                    V_chunk_f16_ptr, DV,
                                    S_f16_ptr, ld,
                                    acc_beta,
                                    gemm_acc ? VKQ_accum_ptr + (int64_t)q0 * DV : VKQ_chunk_ptr, DV);
                            } catch (sycl::exception & e) {
                                GGML_LOG_INFO("[MKL-FA] GEMM VKQ: %s\n", e.what());
                                GGML_ABORT("MKL GEMM VKQ failed");
                            }
                        }
                        MKL_ACCUM(gemm_vkq_time_us, t0);
                    }
                    // VKQ_accum[q0..] += VKQ_chunk
                    if (!gemm_acc) {
                        const int64_t n_total = (int64_t)q_rows * DV;
                        const int64_t wg = ((n_total + wg_size - 1) / wg_size)
                            * wg_size;
                        float * accum = VKQ_accum_ptr + (int64_t)q0 * DV;
                        stream->submit([&](sycl::handler & cgh) {
                            cgh.parallel_for(sycl::nd_range<1>(wg, wg_size),
                                [=](sycl::nd_item<1> item) {
                                    int64_t i = item.get_global_id(0);
                                    if (i < n_total) {
                                        accum[i] += VKQ_chunk_ptr[i];
                                    }
                                });
                        });
                    }
                }
            }

            // 4. Normalize and scatter each GQA head to dst
            if (fast_norm) {
                mkl_fa_normalize_group(stream, dst_batch, VKQ_accum_ptr, KQ_sum_ptr,
                    kvh_base_head, n_query_rows, n_queries, DV, n_q_heads);
            } else {
                for (int iqg = 0; iqg < gqa_ratio; iqg++) {
                    int     iqh        = kvh_base_head + iqg;
                    int64_t src_offset = (int64_t)iqg * n_queries * DV;
                    mkl_fa_normalize_head(stream,
                        dst_batch, VKQ_accum_ptr, KQ_sum_ptr,
                        iqh, n_queries, DV, n_q_heads,
                        src_offset, wg_size);
                }
            }
        }
    }

    int64_t total_time_us = 0;
    if (do_print) {
        stream->wait();
        total_time_us = (int64_t)std::chrono::duration_cast
            <std::chrono::microseconds>(std::chrono::steady_clock::now() - t_all).count();
    }

#undef MKL_TAKE_TIME
#undef MKL_ACCUM

    if (do_print) {
        const int64_t k_chunk_elems = online_q8 ? 0 : (int64_t)chunk_size * DKQ;
        const int64_t v_chunk_elems = online_q8 || V_is_K_view ? 0 : (int64_t)chunk_size * DV;
        double total_mb = (double)(
            (int64_t)q_tile_rows * chunk_size * sizeof(float)      // KQ_f32
          + (int64_t)q_tile_rows * chunk_size * sizeof(sycl::half) // S_f16
          + (int64_t)q_tile_rows * DV * sizeof(float)              // VKQ_chunk
          + (int64_t)n_query_rows * DV * sizeof(float)             // VKQ_accum
          + (int64_t)n_query_rows * sizeof(float)                  // KQ_max
          + (int64_t)n_query_rows * sizeof(float)                  // KQ_sum
          + (int64_t)(online_q8 ? n_query_rows_padded : n_query_rows) * DKQ * sizeof(sycl::half)
          + k_chunk_elems * (int64_t)sizeof(sycl::half)            // K_chunk_f16
          + v_chunk_elems * (int64_t)sizeof(sycl::half)            // V_chunk_f16
        ) / (1024.0 * 1024.0);
        GGML_LOG_INFO("[MKL-FA] #%d n_kv=%d n_q=%d q_tile=%d time_us: "
                "dequant=%lld GEMM_KQ=%lld softmax=%lld GEMM_VKQ=%lld total=%lld "
                "buf_mb=%.1f\n",
                mkl_call_count, n_kv, n_queries, q_tile_rows,
                (long long)dequant_time_us,
                (long long)gemm_kq_time_us,
                (long long)softmax_time_us,
                (long long)gemm_vkq_time_us,
                (long long)total_time_us,
                total_mb);
    }
}
