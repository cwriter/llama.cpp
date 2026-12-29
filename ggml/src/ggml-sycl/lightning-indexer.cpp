#include "lightning-indexer.hpp"
#include "dequantize.hpp"
#include "fill.hpp"
#include "kq-mask-bits.hpp"
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <type_traits>

namespace mx     = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

// mask value of pool i in a row: dense f16, or the packed form of kq-mask-bits.hpp (bit set = keep)
const ggml_tensor * ggml_sycl_li_k_gather(const ggml_tensor * k) {
    if (!k || k->type != GGML_TYPE_F32 || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1) {
        return nullptr;
    }
    // through views and reshapes that start at the gathered tensor's first row and keep its row stride
    const ggml_tensor * t = k;
    while (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) {
        if (t->view_offs != 0) {
            return nullptr;
        }
        t = t->src[0];
    }
    const ggml_tensor * gr = t;
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr) || gr->ne[0] != 128 ||
        gr->ne[2] != 1 || gr->ne[3] != 1 || k->nb[2] != gr->nb[1] || k->ne[2] > gr->ne[1]) {
        return nullptr;
    }
    const ggml_tensor * rows = gr->src[0];
    const ggml_tensor * idx  = gr->src[1];
    if (rows->type != GGML_TYPE_Q8_0 || rows->ne[0] != 128 || rows->nb[0] != sizeof(block_q8_0) || rows->ne[2] != 1 ||
        rows->ne[3] != 1 || rows->nb[1] % 2 != 0 || idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(idx) ||
        idx->ne[0] != gr->ne[1] || idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1) {
        return nullptr;
    }
    return gr;
}

static inline float li_mask_val(const char * row, int64_t i, bool bits) {
    if (bits) {
        // kernel-lint: load1  # a mask word per key
        const uint32_t w = ((const uint32_t *) row)[i >> 5];
        return (w >> (i & 31)) & 1u ? 0.0f : -INFINITY;
    }
    // kernel-lint: load16  # an f16 mask cell per key
    return static_cast<float>(((const sycl::half *) row)[i]);
}

// one sub-group of 4 x WARP_SIZE work-items per row: the most rows one launch can take
static constexpr int64_t LI_F32_MAX_ROWS = INT32_MAX / (4 * WARP_SIZE) * 4;

template <typename Weight>
static void lightning_indexer_f32_sycl(
        const char * q, const char * k, Weight w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3, bool mbits,
        int64_t nb1, int64_t nb3,
        ggml_type k_type,
        int64_t row0,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;
    static_assert(LI_F32_MAX_ROWS % ROWS_PER_BLOCK == 0 && LI_F32_MAX_ROWS / ROWS_PER_BLOCK * BLOCK_SIZE <= INT32_MAX);

    const int64_t n_rows = n_batch * n_stream * n_kv;
    // rows [row0, row0 + LI_F32_MAX_ROWS): a launch of more than INT32_MAX work-items throws
    const int64_t n_launch = std::min(n_rows - row0, LI_F32_MAX_ROWS);
    const int64_t n_blocks = (n_launch + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = row0 + ir / LANES;
            if (row >= n_rows) {
                return;
            }

            // NOLINTNEXTLINE(custom-sycl-int-div): generic fallback, once per row; the row count can exceed 32 bits
            const int64_t i_bs     = row / n_kv;
            // NOLINTNEXTLINE(custom-sycl-int-div): generic fallback, once per row; the row count can exceed 32 bits
            const int64_t i_kv     = row % n_kv;
            // NOLINTNEXTLINE(custom-sycl-int-div): generic fallback, once per row; the row count can exceed 32 bits
            const int64_t i_batch  = i_bs / n_stream;
            // NOLINTNEXTLINE(custom-sycl-int-div): generic fallback, once per row; the row count can exceed 32 bits
            const int64_t i_stream = i_bs % n_stream;

            // load K row slice into registers (row is contiguous, nbk0 == type size)
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
            const size_t w_offset = i_batch*nbw1 + i_stream*nbw3;

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h*nbq1);
                float dot = 0.0f;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    const int64_t i = lane*ELEMS_PER_LANE + j;
                    if (i < n_embd) {
                        // kernel-lint: load1  # one query value per lane and step
                        dot += q_row[i] * k_local[j];
                    }
                }
                dot = sycl::reduce_over_group(item.get_sub_group(), dot, sycl::plus<float>());
                if (lane == 0) {
                    score += sycl::max(dot, 0.0f) * w(w_offset + h*sizeof(float));
                }
            }

            if (lane == 0) {
                // NOLINTNEXTLINE(custom-sycl-int-div): once per key
                const char * m_base = m + i_batch*nbm1 + (i_stream % nem3)*nbm3;
                // flat-index store: storing through a strided base pointer
                // hangs/misroutes writes on this stack when n_batch*n_stream > 1
                const int64_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + i_stream*(nb3/sizeof(float));
                dst[dst_idx] = score + li_mask_val(m_base, i_kv, mbits);
            }
        });
}

static constexpr int LI_EMBD = 128;

// level 1: each sub-group scores LI_VEC_KEYS keys of one token, K stays in registers over all heads
static constexpr int LI_VEC_KEYS   = 8;
static constexpr int LI_VEC_SG     = 4;
static constexpr int LI_VEC_LANE_E = LI_EMBD / WARP_SIZE;
static_assert(LI_VEC_LANE_E == 8 && LI_VEC_KEYS == 8, "the transposed reduction maps lane pair 2j, 2j+1 to key j");

template <typename k_t>
static inline void li_load8(const k_t * src, float * out) {
    if constexpr (std::is_same_v<k_t, float>) {
        const sycl::float4 a = *(const sycl::float4 *) src;
        const sycl::float4 b = *(const sycl::float4 *) (src + 4);
        out[0] = a.x(); out[1] = a.y(); out[2] = a.z(); out[3] = a.w();
        out[4] = b.x(); out[5] = b.y(); out[6] = b.z(); out[7] = b.w();
    } else {
        const sycl::vec<k_t, 8> v = *(const sycl::vec<k_t, 8> *) src;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = static_cast<float>(k_t(v[j]));
        }
    }
}

// How a kernel reaches key i_kv of stream s: rows of a plain K tensor, or the rows of a q8_0 cache picked by
// an index (ggml_sycl_li_k_gather), dequantized as GET_ROWS would, so the gathered f32 copy is never written.
template <typename k_t> struct li_k_plain {
    const char * k;
    size_t       nbk2;
    size_t       nbk3;

    const char * row(int i_kv, int s) const { return k + (size_t) i_kv*nbk2 + (size_t) s*nbk3; }
    void load8(const char * row, int e, float * out) const { li_load8((const k_t *) row + e, out); }
};

struct li_k_gather_q8_0 {
    const char *    base;  // the q8_0 rows
    const int32_t * idx;   // key i_kv is row idx[i_kv]
    size_t          nb1;   // bytes between rows

    const char * row(int i_kv, int s) const {
        (void) s;
        return base + (size_t) idx[i_kv]*nb1;
    }
    void load8(const char * row, int e, float * out) const {
        const block_q8_0 * b = (const block_q8_0 *) row + e / QK8_0;
        // kernel-lint: load16  # the f16 factor of a key block of 34 bytes, the key row is data dependent
        const float        d = (float) b->d;
        const int8_t *     q = b->qs + e % QK8_0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = q[j]*d;
        }
    }
};

template <typename KA, typename Weight>
static void lightning_indexer_vec_sycl(
        const char * q, KA ka, Weight w, const char * m, char * dst,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, bool mbits,
        size_t nb1, size_t nb3,
        queue_ptr stream) {

    constexpr int KEYS_PER_WG = LI_VEC_KEYS * LI_VEC_SG;
    const int n_kv_groups = (n_kv + KEYS_PER_WG - 1) / KEYS_PER_WG;

    stream->parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(n_stream, n_batch, (size_t) n_kv_groups * LI_VEC_SG * WARP_SIZE),
            sycl::range<3>(1, 1, LI_VEC_SG * WARP_SIZE)),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const auto sg       = item.get_sub_group();
            const int  lane     = sg.get_local_linear_id();
            const int  i_stream = item.get_group(0);
            const int  i_batch  = item.get_group(1);
            const int  kv0      = item.get_group(2) * KEYS_PER_WG + sg.get_group_linear_id() * LI_VEC_KEYS;

            float k_reg[LI_VEC_KEYS][LI_VEC_LANE_E];
#pragma unroll
            for (int j = 0; j < LI_VEC_KEYS; ++j) {
                if (kv0 + j < n_kv) {
                    ka.load8(ka.row(kv0 + j, i_stream), lane*LI_VEC_LANE_E, k_reg[j]);
                } else {
#pragma unroll
                    for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                        k_reg[j][e] = 0.0f;
                    }
                }
            }

            const char  * q_base = q + (size_t) i_batch*nbq2 + (size_t) i_stream*nbq3;
            const size_t w_offset = (size_t) i_batch*nbw1 + (size_t) i_stream*nbw3;

            // after the reduction lanes 2j and 2j+1 hold the dot product of key j
            float score = 0.0f;
            for (int h = 0; h < n_head; ++h) {
                float q_reg[LI_VEC_LANE_E];
                li_load8((const float *) (q_base + (size_t) h*nbq1) + lane*LI_VEC_LANE_E, q_reg);

                float dot[LI_VEC_KEYS];
#pragma unroll
                for (int j = 0; j < LI_VEC_KEYS; ++j) {
                    dot[j] = 0.0f;
#pragma unroll
                    for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                        dot[j] += q_reg[e] * k_reg[j][e];
                    }
                }

                // each step halves the values per lane: the lower lane keeps the lower keys
#pragma unroll
                for (int n = LI_VEC_KEYS, o = WARP_SIZE / 2; n > 1; n /= 2, o /= 2) {
                    const bool hi = lane & o;
#pragma unroll
                    for (int j = 0; j < n / 2; ++j) {
                        const float keep = hi ? dot[j + n/2] : dot[j];
                        const float send = hi ? dot[j] : dot[j + n/2];
                        dot[j] = keep + sycl::permute_group_by_xor(sg, send, o);
                    }
                }
                const float sum = dot[0] + sycl::permute_group_by_xor(sg, dot[0], 1);

                score += sycl::max(sum, 0.0f) * w(w_offset + h*sizeof(float));
            }

            const int i_kv = kv0 + lane/2;
            if (lane % 2 == 0 && i_kv < n_kv) {
                // NOLINTNEXTLINE(custom-sycl-int-div): once per key
                const char * m_row = m + (size_t) i_batch*nbm1 + (size_t) (i_stream % nem3)*nbm3;
                float * dst_row = (float *) (dst + (size_t) i_batch*nb1 + (size_t) i_stream*nb3);
                dst_row[i_kv] = score + li_mask_val(m_row, i_kv, mbits);
            }
        });
}

// level 2: XMX tiles. A work-group stages LI_XMX_KEYS keys in SLM once, each sub-group owns 16 of
// them and walks the tokens in tiles of LI_XMX_TOK; scores sum over heads in registers.
static constexpr int LI_XMX_TM     = 8;
static constexpr int LI_XMX_TN     = 16;
static constexpr int LI_XMX_TK     = 16;
static_assert(LI_XMX_TN == WARP_SIZE, "the epilogue maps one lane to one key");

static bool li_xmx_supported(queue_ptr stream) {
    try {
        const auto combinations = stream->get_device().get_info<
            sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (const auto & combination : combinations) {
            if (combination.atype == mx::matrix_type::fp16 &&
                combination.btype == mx::matrix_type::fp16 &&
                combination.ctype == mx::matrix_type::fp32 &&
                combination.dtype == mx::matrix_type::fp32 &&
                (combination.max_msize >= LI_XMX_TM || combination.msize == LI_XMX_TM) &&
                (combination.max_nsize >= LI_XMX_TN || combination.nsize == LI_XMX_TN) &&
                (combination.max_ksize >= LI_XMX_TK || combination.ksize == LI_XMX_TK)) {
                return true;
            }
        }
    } catch (const sycl::exception &) {
    }
    return false;
}

template <typename KA, typename Weight>
static void lightning_indexer_xmx_sycl(
        ggml_backend_sycl_context & ctx,
        const char * q, KA ka, Weight w, const char * m, char * dst,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, bool mbits,
        size_t nb1, size_t nb3,
        queue_ptr stream) {

    // Smaller tiles give the gathered Q8_0 indexer more independent work-groups per query batch.
    constexpr bool compact = std::is_same_v<KA, li_k_gather_q8_0> && std::is_same_v<Weight, ggml_sycl_value_reader<float, true>>;
    constexpr int LI_XMX_SG     = compact ? 2 : 4;
    constexpr int LI_XMX_KEYS   = LI_XMX_SG * LI_XMX_TN;
    constexpr int LI_XMX_TOK    = (compact ? 2 : 4) * LI_XMX_TM;
    constexpr int LI_XMX_WG_TOK = (compact ? 2 : 4) * LI_XMX_TOK;

    // q as f16 [stream][head][token][embd], tokens padded with zeros to whole tiles
    const int n_batch_pad = (n_batch + LI_XMX_TOK - 1) / LI_XMX_TOK * LI_XMX_TOK;
    ggml_sycl_pool_alloc<sycl::half> q_f16(ctx.pool(), (size_t) n_stream * n_head * n_batch_pad * LI_EMBD);
    sycl::half * q16 = q_f16.get();

    stream->parallel_for(
        sycl::range<3>(n_stream, n_head, (size_t) n_batch_pad * (LI_EMBD / 8)),
        [=](sycl::id<3> id) {
            const int s = id[0];
            const int h = id[1];
            const int t = id[2] / (LI_EMBD / 8);
            const int e = id[2] % (LI_EMBD / 8) * 8;
            float v[8] = {};
            if (t < n_batch) {
                li_load8((const float *) (q + (size_t) h*nbq1 + (size_t) t*nbq2 + (size_t) s*nbq3) + e, v);
            }
            sycl::vec<sycl::half, 8> v16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v16[j] = v[j];
            }
            *(sycl::vec<sycl::half, 8> *) (q16 + (((size_t) s*n_head + h)*n_batch_pad + t)*LI_EMBD + e) = v16;
        });

    const int n_kv_groups  = (n_kv + LI_XMX_KEYS - 1) / LI_XMX_KEYS;
    const int n_tok_groups = (n_batch + LI_XMX_WG_TOK - 1) / LI_XMX_WG_TOK;

    stream->submit([&](sycl::handler & cgh) {
        // K as the packed B operand: element (e, key) at ((e/2)*LI_XMX_KEYS + key)*2 + e%2
        sycl::local_accessor<sycl::half, 1> k_tile(LI_EMBD * LI_XMX_KEYS, cgh);
        sycl::local_accessor<float, 1> c_tile(LI_XMX_SG * LI_XMX_TOK * LI_XMX_TN, cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(n_stream, n_tok_groups, (size_t) n_kv_groups * LI_XMX_KEYS),
                sycl::range<3>(1, 1, LI_XMX_KEYS)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const auto sg       = item.get_sub_group();
                const int  sg_id    = sg.get_group_linear_id();
                const int  lane     = sg.get_local_linear_id();
                const int  i_stream = item.get_group(0);
                const int  t_wg     = item.get_group(1) * LI_XMX_WG_TOK;
                const int  kv0      = item.get_group(2) * LI_XMX_KEYS;

                {
                    const int key  = item.get_local_linear_id();
                    const int i_kv = kv0 + key;
                    sycl::half2 * kt = (sycl::half2 *) &k_tile[0];
                    if (i_kv < n_kv) {
                        const char * k_row = ka.row(i_kv, i_stream);
#pragma unroll
                        for (int e = 0; e < LI_EMBD; e += 8) {
                            float kf[8];
                            // kernel-lint: load16  # the f16 factor of a key block of 34 bytes, the key row is data dependent
                            ka.load8(k_row, e, kf);
#pragma unroll
                            for (int j = 0; j < 8; j += 2) {
                                kt[((e + j)/2)*LI_XMX_KEYS + key] = sycl::half2((sycl::half) kf[j], (sycl::half) kf[j + 1]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < LI_EMBD; e += 2) {
                            kt[(e/2)*LI_XMX_KEYS + key] = sycl::half2(0.0f, 0.0f);
                        }
                    }
                }
                sycl::group_barrier(item.get_group());

                const auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                             sycl::access::decorated::no>(q16);
                const auto b_ptr = k_tile.get_multi_ptr<sycl::access::decorated::no>() + sg_id * LI_XMX_TN * 2;
                const auto c_ptr = c_tile.get_multi_ptr<sycl::access::decorated::no>() + sg_id * LI_XMX_TOK * LI_XMX_TN;

                const int    i_kv  = kv0 + sg_id * LI_XMX_TN + lane;
                const size_t w_offset = (size_t) i_stream*nbw3;
                const int    t_end = sycl::min(t_wg + LI_XMX_WG_TOK, n_batch);

                for (int t0 = t_wg; t0 < t_end; t0 += LI_XMX_TOK) {
                    float score[LI_XMX_TOK];
#pragma unroll
                    for (int t = 0; t < LI_XMX_TOK; ++t) {
                        score[t] = 0.0f;
                    }

                    for (int h = 0; h < n_head; ++h) {
                        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, LI_XMX_TM, LI_XMX_TN> acc[LI_XMX_TOK / LI_XMX_TM];
#pragma unroll
                        for (int mt = 0; mt < LI_XMX_TOK / LI_XMX_TM; ++mt) {
                            mx::joint_matrix_fill(sg, acc[mt], 0.0f);
                        }

                        const size_t a_off = (((size_t) i_stream*n_head + h)*n_batch_pad + t0)*LI_EMBD;
#pragma unroll
                        for (int kk = 0; kk < LI_EMBD / LI_XMX_TK; ++kk) {
                            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b,
                                             LI_XMX_TK, LI_XMX_TN, mx::layout::ext_intel_packed> sub_b;
                            mx::joint_matrix_load(sg, sub_b, b_ptr + kk * LI_XMX_TK * LI_XMX_KEYS, LI_XMX_KEYS * 2);
#pragma unroll
                            for (int mt = 0; mt < LI_XMX_TOK / LI_XMX_TM; ++mt) {
                                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a,
                                                 LI_XMX_TM, LI_XMX_TK, mx::layout::row_major> sub_a;
                                mx::joint_matrix_load(sg, sub_a,
                                    q_ptr + a_off + mt * LI_XMX_TM * LI_EMBD + kk * LI_XMX_TK, LI_EMBD);
                                mx::joint_matrix_mad(sg, acc[mt], sub_a, sub_b, acc[mt]);
                            }
                        }

#pragma unroll
                        for (int mt = 0; mt < LI_XMX_TOK / LI_XMX_TM; ++mt) {
                            mx::joint_matrix_store(sg, acc[mt], c_ptr + mt * LI_XMX_TM * LI_XMX_TN,
                                                   LI_XMX_TN, mx::layout::row_major);
                        }
                        sycl::group_barrier(sg);

#pragma unroll
                        for (int tr = 0; tr < LI_XMX_TOK; tr += 4) {
                            // 4 rows, one lane per key
                            float c[4];
                            syclex::group_load(sg, (c_ptr + tr * LI_XMX_TN).get_decorated(), sycl::span<float, 4>(c, 4),
                                               syclex::properties(syclex::data_placement_striped, syclex::full_group,
                                                                  syclex::alignment<16>, syclex::detail::native_local_block_io));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int   t       = tr + j;
                                const int   i_batch = sycl::min(t0 + t, n_batch - 1);
                                const float w_val   = w(w_offset + (size_t) i_batch*nbw1 + h*sizeof(float));
                                score[t] += sycl::max(c[j], 0.0f) * w_val;
                            }
                        }
                        sycl::group_barrier(sg);
                    }

                    if (i_kv < n_kv) {
                        const int n_t = sycl::min(LI_XMX_TOK, n_batch - t0);
#pragma unroll
                        for (int t = 0; t < LI_XMX_TOK; ++t) {
                            if (t < n_t) {
                                const size_t i_batch = t0 + t;
                                // NOLINTNEXTLINE(custom-sycl-int-div): once per key
                                const char * m_row = m + i_batch*nbm1 + (size_t) (i_stream % nem3)*nbm3;
                                float * dst_row = (float *) (dst + i_batch*nb1 + (size_t) i_stream*nb3);
                                dst_row[i_kv] = score[t] + li_mask_val(m_row, i_kv, mbits);
                            }
                        }
                    }
                }
            });
    });
}

template <typename KA, typename Weight>
static void lightning_indexer_fast_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst, KA ka, bool use_xmx,
                                        size_t nbm1, size_t nbm3, bool mbits, Weight weight) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];
    const int nem3     = m->ne[3];

    if (use_xmx) {
        lightning_indexer_xmx_sycl(ctx,
            (const char *) q->data, ka, weight, (const char *) m->data, (char *) dst->data,
            n_head, n_batch, n_stream, n_kv, nem3,
            q->nb[1], q->nb[2], q->nb[3], w->nb[1], w->nb[3], nbm1, nbm3, mbits, dst->nb[1], dst->nb[3],
            ctx.stream());
    } else {
        lightning_indexer_vec_sycl(
            (const char *) q->data, ka, weight, (const char *) m->data, (char *) dst->data,
            n_head, n_batch, n_stream, n_kv, nem3,
            q->nb[1], q->nb[2], q->nb[3], w->nb[1], w->nb[3], nbm1, nbm3, mbits, dst->nb[1], dst->nb[3],
            ctx.stream());
    }
}

template <typename Weight>
static void lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst, Weight weight) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb);
    GGML_TENSOR_LOCALS(size_t,  nbw, w, nb);
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    // input rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = nek2;

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

    // a packed mask keeps its f16 shape but stores ggml_sycl_kq_mask_row_bytes() per row
    const bool mbits = ggml_sycl_kq_mask_is_bits(m);
    size_t     sm1   = nbm1;
    size_t     sm3   = nbm3;
    if (mbits) {
        sm1 = ggml_sycl_kq_mask_row_bytes(nem0);
        sm3 = sm1 * nem1 * nem2;
        ggml_sycl_kq_mask_taught(ctx, dst);
    }

    if (g_ggml_sycl_lightning_indexer > 0) {
        const bool use_xmx = g_ggml_sycl_lightning_indexer >= 2 && n_batch >= 8 && li_xmx_supported(ctx.stream());
        // a gathered K may be absorbed (no data of its own): read the q8_0 rows it was gathered from
        if (const ggml_tensor * gr = ggml_sycl_li_k_gather(k)) {
            const li_k_gather_q8_0 ka = { (const char *) gr->src[0]->data, (const int32_t *) gr->src[1]->data, gr->src[0]->nb[1] };
            lightning_indexer_fast_sycl(ctx, dst, ka, use_xmx, sm1, sm3, mbits, weight);
            return;
        }
        switch (k->type) {
            case GGML_TYPE_F32:
                lightning_indexer_fast_sycl(ctx, dst, li_k_plain<float>{ (const char *) k->data, nbk2, nbk3 }, use_xmx, sm1, sm3, mbits, weight);
                return;
            case GGML_TYPE_F16:
                lightning_indexer_fast_sycl(ctx, dst, li_k_plain<sycl::half>{ (const char *) k->data, nbk2, nbk3 }, use_xmx, sm1, sm3, mbits, weight);
                return;
            case GGML_TYPE_BF16:
                lightning_indexer_fast_sycl(ctx, dst, li_k_plain<sycl::ext::oneapi::bfloat16>{ (const char *) k->data, nbk2, nbk3 }, use_xmx, sm1, sm3, mbits, weight);
                return;
            default: break;
        }
    }

    for (int64_t row0 = 0; row0 < n_batch * n_stream * n_kv; row0 += LI_F32_MAX_ROWS) {
        lightning_indexer_f32_sycl(
                (const char *) q->data, (const char *) k->data,
                weight, (const char *) m->data, (float *) dst->data,
                n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                sm1, sm3, mbits,
                nb1, nb3,
                k->type,
                row0,
                ctx.stream());
    }
}

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const float * value) {
    if (value) {
        lightning_indexer(ctx, dst, ggml_sycl_value_reader<float, true>{nullptr, *value});
    } else {
        lightning_indexer(ctx, dst, ggml_sycl_value_reader<float, false>{static_cast<const char *>(dst->src[2]->data), 0.0f});
    }
}
