#include "top-k-mask.hpp"
#include "kq-mask-bits.hpp"

static constexpr int SYCL_TOP_K_MASK_WG = 256;
// work-group size of the top_k_rows kernels (upstream #34569)
static constexpr int SYCL_TOP_K_MASK_BLOCK_SIZE = 512;
#include "ggml-impl.h"

#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstdint>

bool ggml_sycl_top_k_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];
    if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || op->type != mask->type ||
        mask->nb[0] != ggml_type_size(mask->type) || op->nb[0] != ggml_type_size(op->type) ||
        top_k->type != GGML_TYPE_I32 || (score && score->type != GGML_TYPE_F32) ||
        (blocks && blocks->type != GGML_TYPE_I32) || (extra && extra->type != GGML_TYPE_I32)) {
        return false;
    }
    // The k-pool form (qwen4exp, glm5-next). With it off those models build the scattered selection
    // list instead, which qsa-mask.cpp also runs as sparse flash attention; this form needs no
    // scatter, dump rows or contiguous copy, so it is the default.
    static const bool blocks_on = ggml_sycl_get_env("GGML_SYCL_TOP_K_MASK_BLOCKS", 1) != 0;
    return !blocks || blocks_on;
}

// One work-group per row: fill the row with -inf, then copy the mask cells of the live picks and
// the extra cells. A cell kept twice gets the same value twice.
// kernel-lint-scope: store16  # f16 mask cells, the bit words set the span of a lane
template <typename T, bool BITS>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t m1      = mask->ne[1];
    const int64_t m2      = mask->ne[2];
    const int64_t m3      = mask->ne[3];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    // a packed mask keeps its f16 shape but stores ggml_sycl_kq_mask_row_bytes() per row, rows back to back
    const size_t rbyte = ggml_sycl_kq_mask_row_bytes(n_kv);
    const size_t sm1   = BITS ? rbyte : mask->nb[1];
    const size_t sm2   = BITS ? rbyte * m1 : mask->nb[2];
    const size_t sm3   = BITS ? rbyte * m1 * m2 : mask->nb[3];

    const size_t sd1 = dst->nb[1], sd2 = dst->nb[2], sd3 = dst->nb[3];
    const size_t sk0 = top_k->nb[0], sk1 = top_k->nb[1], sk2 = top_k->nb[2], sk3 = top_k->nb[3];
    const size_t ss0 = score ? score->nb[0] : 0, ss1 = score ? score->nb[1] : 0;
    const size_t ss2 = score ? score->nb[2] : 0, ss3 = score ? score->nb[3] : 0;
    const size_t sb0 = blocks ? blocks->nb[0] : 0, sb1 = blocks ? blocks->nb[1] : 0;
    const size_t se0 = extra ? extra->nb[0] : 0, se1 = extra ? extra->nb[1] : 0;
    const size_t se2 = extra ? extra->nb[2] : 0, se3 = extra ? extra->nb[3] : 0;

    const char * mask_d   = (const char *) mask->data;
    const char * top_k_d  = (const char *) top_k->data;
    // after the tiled indexer the score tensor holds its staging, and the picks' scores are kept apart
    const float * picked_d = score ? ggml_sycl_indexer_picked(ctx, top_k) : nullptr;
    const char *  score_d  = score && !picked_d ? (const char *) score->data : nullptr;
    const char * blocks_d = blocks ? (const char *) blocks->data : nullptr;
    const char * extra_d  = extra ? (const char *) extra->data : nullptr;
    char *       dst_d    = (char *) dst->data;

    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_rows * SYCL_TOP_K_MASK_WG), sycl::range<1>(SYCL_TOP_K_MASK_WG)),
        [=](sycl::nd_item<1> it) {
            const int64_t ir  = (int64_t) it.get_group(0);
            const int64_t lid = (int64_t) it.get_local_id(0);
            const uint32_t ir1 = (uint32_t) ir / (uint32_t) ne1;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
            const uint32_t i3  = ir1 / (uint32_t) ne2;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
            const uint32_t i2  = ir1 - i3 * (uint32_t) ne2;
            const uint32_t i1  = (uint32_t) ir - ir1 * (uint32_t) ne1;

            // NOLINTNEXTLINE(custom-sycl-int-div): 32-bit, once per work-group
            const char * mask_row  = mask_d + (i1 % (uint32_t) m1) * sm1 + (i2 % (uint32_t) m2) * sm2 + (i3 % (uint32_t) m3) * sm3;
            T *          dst_row   = (T *) (dst_d + i1 * sd1 + i2 * sd2 + i3 * sd3);
            const char * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

            const T ninf = T(-INFINITY);
            for (int64_t c = lid; c < n_kv; c += SYCL_TOP_K_MASK_WG) {
                dst_row[c] = ninf;
            }

            // the scatter below writes cells other items filled
            sycl::group_barrier(it.get_group());

            auto keep = [&](int32_t c) {
                if (c < 0 || c >= n_kv) {
                    return;
                }
                if constexpr (BITS) {
                    const uint32_t w = ((const uint32_t *) mask_row)[c >> 5];
                    dst_row[c]       = ((w >> (c & 31)) & 1u) ? T(0.0f) : ninf;
                } else {
                    // kernel-lint: load16  # f16 mask cells, the bit words set the span of a lane
                    dst_row[c] = ((const T *) mask_row)[c];
                }
            };

            for (int64_t i = lid; i < n_top + n_extra; i += SYCL_TOP_K_MASK_WG) {
                if (i >= n_top) {
                    keep(*(const int32_t *) (extra_d + (i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3));
                    continue;
                }
                const int32_t p = *(const int32_t *) (top_k_row + i * sk0);
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (picked_d) {
                    if (!(picked_d[ir * n_top + i] > -INFINITY)) {
                        continue;
                    }
                } else if (score_d) {
                    const float s = *(const float *) (score_d + p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3);
                    if (!(s > -INFINITY)) {
                        continue;
                    }
                }
                if (!blocks_d) {
                    keep(p);
                    continue;
                }
                for (int64_t k = 0; k < n_blk; ++k) {
                    keep(*(const int32_t *) (blocks_d + k * sb0 + p * sb1));
                }
            }
        });
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);
    GGML_ASSERT(dst->type == dst->src[0]->type && dst->src[1]->type == GGML_TYPE_I32);

    if (ggml_sycl_kq_mask_is_bits(dst->src[0])) {
        // only the whole mask is packed (kq_mask_reader_taught), so its rows are back to back
        GGML_ASSERT(dst->type == GGML_TYPE_F16);
        top_k_mask_sycl<sycl::half, true>(ctx, dst);
        ggml_sycl_kq_mask_taught(ctx, dst);
        return;
    }
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_sycl<sycl::half, false>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_sycl<float, false>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[1] != nullptr && op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[2] != nullptr && op->src[2]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[3] != nullptr && op->src[3]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    const int n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    return n_group >= 1 && n_group <= 32;
}

template <typename T>
static void top_k_rows_grouped_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res    = dst->ne[0];
    const int64_t dst_ne1  = dst->ne[1];
    const int64_t ne1      = top_k->ne[1];
    const int64_t ne2      = top_k->ne[2];
    const int64_t n_pick   = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1   = (ne1 + n_group - 1) / n_group;
    const int64_t n_groups = n_grp1 * ne2 * top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if (n_groups == 0 || n_res == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<uint32_t> rows_of_alloc(ctx.pool(), std::max<int64_t>(1, n_groups * n_pick));
    uint32_t * rows_of_all = rows_of_alloc.get();

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_groups) * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ig  = item.get_group(0);
            const uint32_t ig1 = (uint32_t) ig / (uint32_t) n_grp1;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
            const int64_t  i3  = ig1 / (uint32_t) ne2;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
            const int64_t g   = ig - (int64_t) ig1 * n_grp1;
            const int64_t i2  = ig1 - i3 * ne2;
            const int64_t tid = item.get_local_id(0);
            const int64_t wg  = item.get_local_range(0);
            auto          grp = item.get_group();

            uint32_t * rows_of = rows_of_all + ig * n_pick;

            auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
                if (e >= n_res) {
                    return;
                }
                c = (c >= 0 && c < n_kv) ? c : -1;
                if constexpr (std::is_same_v<T, int32_t>) {
                    dst_d[g * sd1 + i2 * sd2 + i3 * sd3 + e] = c;
                } else {
                    for (int j = 0; j < n_group; ++j) {
                        const int64_t row = g * n_group + j;
                        if (row < dst_ne1) {
                            // kernel-lint: store16  # an f16 cell at a data dependent column
                            dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                        }
                    }
                }
            };

            for (int64_t p = tid; p < n_pick; p += wg) {
                rows_of[p] = 0;
            }
            sycl::group_barrier(grp);

            for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_top; k += wg) {
                const int     j  = (uint32_t) k / (uint32_t) n_top;  // NOLINT(custom-sycl-int-div): 32-bit, once per pick
                const int64_t i1 = g * n_group + j;
                if (i1 >= ne1) {
                    break;
                }
                const int32_t p = top_k_d[(k - j * n_top) * sk0 + i1 * sk1 + i2 * sk2 + i3 * sk3];
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score_d && !(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                    continue;
                }
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::global_space>(rows_of[p])
                    .fetch_or(1u << j);
            }
            sycl::group_barrier(grp);

            int64_t n_listed = 0;
            for (int64_t p0 = 0; p0 < n_pick; p0 += wg) {
                const int64_t  p    = p0 + tid;
                const uint32_t rows = p < n_pick ? rows_of[p] : 0;
                const int      flag = rows != 0 ? 1 : 0;

                const int rank  = sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                const int total = sycl::group_broadcast(grp, rank + flag, static_cast<size_t>(wg - 1));

                if (rows != 0) {
                    const int64_t e0 = (n_listed + rank) * n_blk;
                    for (int64_t i = 0; i < n_blk; ++i) {
                        emit(e0 + i, blocks_d ? blocks_d[i * sb0 + p * sb1] : static_cast<int32_t>(p), rows);
                    }
                }
                n_listed += total;
            }

            const int64_t e_extra = n_listed * n_blk;
            for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_extra; k += wg) {
                const int     j  = (uint32_t) k / (uint32_t) n_extra;  // NOLINT(custom-sycl-int-div): 32-bit, once per cell
                const int64_t i1 = g * n_group + j;
                emit(e_extra + k,
                     i1 < ne1 ? extra_d[(k - j * n_extra) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1,
                     1u << j);
            }
            for (int64_t e = e_extra + static_cast<int64_t>(n_group) * n_extra + tid; e < n_res; e += wg) {
                emit(e, -1, 0);
            }
        });
}

template <typename T>
static void top_k_rows_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_sycl<T>(ctx, dst);
        return;
    }

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t nrows   = ggml_nrows(dst);
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if (nrows == 0 || n_res == 0) {
        return;
    }

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    const size_t n_blocks_y = static_cast<size_t>((n_res + static_cast<int64_t>(block_size) - 1) / static_cast<int64_t>(block_size));
    const bool   use_slm    = n_top <= 4096;
    const size_t slm_elems  = use_slm ? static_cast<size_t>(std::max<int64_t>(1, n_top)) : 1;

    // the ids of a launch are below 2^31, so fastdiv is exact and list positions fit in 32 bits
    const int64_t n_list = n_top * n_blk;
    GGML_ASSERT(ggml_sycl_fits_fastdiv(n_list) && n_blk > 0);
    const sycl::uint3 div_blk = init_fastdiv_values(n_blk);

    stream->submit([&](sycl::handler & cgh) {
        // padded with INT32_MAX, which never ranks before a pick
        sycl::local_accessor<sycl::int4, 1> picks(sycl::range<1>((slm_elems + 3) / 4), cgh);
        sycl::local_accessor<int32_t, 1>    part_rank(sycl::range<1>(block_size), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nrows), n_blocks_y * block_size),
                              sycl::range<2>(1, block_size)),
            [=](sycl::nd_item<2> item) {
                const uint32_t ir  = item.get_group(0);
                const int      tid = item.get_local_id(1);
                const int      wg  = item.get_local_range(1);
                const int      e0  = item.get_group(1) * wg;
                const uint32_t ir1 = ir / (uint32_t) ne1;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
                const int64_t  i1  = ir - ir1 * (uint32_t) ne1;
                const int64_t  i2  = ir1 % (uint32_t) ne2;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group
                const int64_t  i3  = ir1 / (uint32_t) ne2;  // NOLINT(custom-sycl-int-div): 32-bit, once per work-group

                T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                const int32_t * picks_d =
                    reinterpret_cast<const int32_t *>(picks.get_multi_ptr<sycl::access::decorated::no>().get());

                // picks j*4 .. j*4+3 of the row
                auto pick4_mem = [&](int j) {
                    sycl::int4 v(INT32_MAX);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (4 * j + q < n_top) {
                            // kernel-lint: load1  # indices of a row with an arbitrary element stride
                            v[q] = top_k_row[(4 * j + q) * sk0];
                        }
                    }
                    return v;
                };

                // The slots of a pick share its rank. The group ranks each of its nk picks once: parts items per
                // pick, each against a slice of the row's picks.
                int k0 = 0;
                int nk = 0;
                int nr = 0;
                if (e0 < n_list) {
                    const int n4 = (n_top + 3) / 4;
                    k0           = fastdiv(e0, div_blk);
                    nk           = (int) fastdiv(sycl::min(e0 + wg, (int) n_list) - 1, div_blk) - k0 + 1;
                    if (use_slm) {
                        for (int j = tid; j < n4; j += wg) {
                            picks[j] = pick4_mem(j);
                        }
                        sycl::group_barrier(item.get_group());
                    }
                    const int parts = (uint32_t) wg / (uint32_t) nk;  // NOLINT(custom-sycl-int-div): 32-bit, outside the loops
                    nr              = parts * nk;
                    // NOLINTNEXTLINE(custom-sycl-int-div): 32-bit, outside the loops
                    const int slice = (uint32_t) (n4 + parts - 1) / (uint32_t) parts;
                    const int part  = (uint32_t) tid / (uint32_t) nk;  // NOLINT(custom-sycl-int-div): 32-bit, outside the loops
                    if (part < parts) {
                        const int     k  = k0 + tid - part * nk;
                        const int32_t p  = use_slm ? picks_d[k] : top_k_row[k * sk0];
                        const int     j1 = sycl::min((part + 1) * slice, n4);
                        int           r  = 0;
                        for (int j = part * slice; j < j1; ++j) {
                            const sycl::int4 pj = use_slm ? picks[j] : pick4_mem(j);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                r += (pj[q] < p || (pj[q] == p && 4 * j + q < k)) ? 1 : 0;
                            }
                        }
                        part_rank[tid] = r;
                    }
                    sycl::group_barrier(item.get_group());
                }

                const int e = e0 + tid;
                if (e < n_res) {
                    int32_t c = -1;
                    int64_t d = e;
                    if (e < n_list) {
                        const sycl::uint2 kb = fast_div_modulo((uint32_t) e, div_blk);
                        const int         k  = kb.x();
                        const int32_t     p  = use_slm ? picks_d[k] : top_k_row[k * sk0];
                        int               r  = 0;
                        for (int i = k - k0; i < nr; i += nk) {
                            r += part_rank[i];
                        }
                        d = r * n_blk + kb.y();
                        bool live = (p >= 0 && p < n_pick);
                        if (live && score_d) {
                            live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                        }
                        if (live) {
                            c = blocks_d ? blocks_d[kb.y() * sb0 + p * sb1] : p;
                        }
                    } else if (e < n_list + n_extra) {
                        c = extra_d[(e - n_list) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                    }
                    if (c < 0 || c >= n_kv) {
                        c = -1;
                    }

                    if constexpr (std::is_same_v<T, int32_t>) {
                        dst_row[d] = c;
                    } else {
                        // kernel-lint: store16  # an f16 cell at a data dependent column
                        dst_row[d] = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                    }
                }
            });
    });
}

void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_sycl<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
