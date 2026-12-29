// Slow GPU operations that stay in this file (lint/kernel-lint.py):
// Tensors packed for the transfer between devices: one element or block per lane of the types that are not sent as they
// are. Blocks are 2-byte aligned and the iq4 values come from a table; the time goes into the copy, not into this.
// kernel-lint-file: load8  # a value table lookup or a packed scale
// kernel-lint-file: load16  # an f16 element or factor
// kernel-lint-file: load1  # one mask cell or value per lane
// kernel-lint-file: store16  # a bf16 element

#include "send-recv.hpp"
#include "kq-mask-bits.hpp"

// The dequantizers of dequantize.hpp return dfloat, which is half in a GGML_SYCL_F16 build. These follow
// dequantize_row_* of ggml-quants.c operation for operation in f32, so a row expanded here matches the CPU.

// decode RECV_VALS values of a row: RECV_VALS / 2 from the returned column on, RECV_VALS / 2 from RECV_GAP columns further on.
// ib0 is the first block (or value) of the row, u the unit in the row
static constexpr int RECV_VALS = 16;

template <ggml_type type> static constexpr int RECV_GAP = type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS ? 16 : RECV_VALS / 2;

template <ggml_type type>
static inline int64_t recv_decode(const void * vx, int64_t ib0, uint32_t u, float (&v)[RECV_VALS]) {
    constexpr int H = RECV_VALS / 2;
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        // a block is 18 B, so the 8 quant bytes are only 2 B aligned
        const block_iq4_nl * x = (const block_iq4_nl *) vx + ib0 + u / 2;
        const uint16_t *     q = (const uint16_t *) x->qs + (u % 2) * (H / 2);
        const float          d = (float) x->d;
#pragma unroll
        for (int k = 0; k < H / 2; ++k) {
            const uint32_t w = q[k];
            v[2 * k]         = d * kvalues_iq4nl[w & 0xf];
            v[2 * k + 1]     = d * kvalues_iq4nl[(w >> 8) & 0xf];
            v[H + 2 * k]     = d * kvalues_iq4nl[(w >> 4) & 0xf];
            v[H + 2 * k + 1] = d * kvalues_iq4nl[w >> 12];
        }
        return (int64_t) u * RECV_VALS - (u % 2) * H;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        // sub-block s of 32 values; the 136 B blocks keep qs 4 B aligned
        const block_iq4_xs * x  = (const block_iq4_xs *) vx + ib0 + u / 16;
        const uint32_t       s  = (u % 16) / 2;
        const uint32_t *     q  = (const uint32_t *) x->qs + (u % 16) * (H / 4);
        const float          d  = (float) x->d;
        const int            ls = ((x->scales_l[s / 2] >> 4 * (s % 2)) & 0xf) | (((x->scales_h >> 2 * s) & 3) << 4);
        const float          dl = d * (ls - 32);
#pragma unroll
        for (int k = 0; k < H; ++k) {
            const uint32_t w = q[k / 4] >> (8 * (k % 4));
            v[k]             = dl * kvalues_iq4nl[w & 0xf];
            v[H + k]         = dl * kvalues_iq4nl[(w >> 4) & 0xf];
        }
        return (int64_t) u * RECV_VALS - (u % 2) * H;
    } else {
        using T = std::conditional_t<type == GGML_TYPE_F16, sycl::half, sycl::ext::oneapi::bfloat16>;
        const T * x = (const T *) vx + ib0 + (int64_t) u * RECV_VALS;
#pragma unroll
        for (int k = 0; k < RECV_VALS; ++k) {
            v[k] = (float) x[k];
        }
        return (int64_t) u * RECV_VALS;
    }
}

// y [ne] = the package rows [sne] expanded to f32 and repeated over dims 1 to 3 (ne[0] == sne[0]).
// Each source row is decoded once and written to all its repeats
template <ggml_type type>
static void recv_rows(const void * vx, float * y, const int64_t ne[4], const int64_t sne[4], queue_ptr stream) {
    const int64_t ne0 = ne[0], ne1 = ne[1], ne2 = ne[2];
    const int64_t s1 = sne[1], s2 = sne[2], s3 = sne[3];
    if (ne0 * s1 * s2 * s3 == 0) {
        return;
    }
    GGML_ASSERT(ne0 % ggml_blck_size(type) == 0);
    const int     r1 = ne[1] / s1, r2 = ne[2] / s2, r3 = ne[3] / s3;
    const int64_t blocks = ne0 / ggml_blck_size(type);
    GGML_ASSERT(ggml_sycl_fits_fastdiv(s2 * s3));
    const sycl::uint3 s2_fd = init_fastdiv_values(s2);

    auto repeat = [=](sycl::id<3> id, auto && store) {
        const sycl::uint2 j32 = fast_div_modulo((uint32_t) id[0], s2_fd);
        for (int i3 = 0; i3 < r3; ++i3) {
            for (int i2 = 0; i2 < r2; ++i2) {
                for (int i1 = 0; i1 < r1; ++i1) {
                    const int64_t row = ((i3 * s3 + j32.x()) * ne2 + i2 * s2 + j32.y()) * ne1 + i1 * s1 + id[1];
                    store(y + row * ne0);
                }
            }
        }
    };
    if (ne0 % RECV_VALS == 0) {
        stream->parallel_for(sycl::range<3>(s2 * s3, s1, ne0 / RECV_VALS), [=](sycl::id<3> id) {
            float         v[RECV_VALS];
            const int64_t col = recv_decode<type>(vx, (id[0] * s1 + id[1]) * blocks, (uint32_t) id[2], v);
            repeat(id, [&](float * yr) {
#pragma unroll
                for (int k = 0; k < RECV_VALS / 2; ++k) {
                    yr[col + k] = v[k];
                }
#pragma unroll
                for (int k = 0; k < RECV_VALS / 2; ++k) {
                    yr[col + RECV_GAP<type> + k] = v[RECV_VALS / 2 + k];
                }
            });
        });
    } else if constexpr (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        using T = std::conditional_t<type == GGML_TYPE_F16, sycl::half, sycl::ext::oneapi::bfloat16>;
        stream->parallel_for(sycl::range<3>(s2 * s3, s1, ne0), [=](sycl::id<3> id) {
            const float v = (float) ((const T *) vx)[(id[0] * s1 + id[1]) * ne0 + id[2]];
            repeat(id, [&](float * yr) { yr[id[2]] = v; });
        });
    }
}

static void recv_rows(ggml_type type, const void * x, float * y, const int64_t ne[4], const int64_t sne[4], queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:
            recv_rows<GGML_TYPE_IQ4_NL>(x, y, ne, sne, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            recv_rows<GGML_TYPE_IQ4_XS>(x, y, ne, sne, stream);
            break;
        case GGML_TYPE_F16:
            recv_rows<GGML_TYPE_F16>(x, y, ne, sne, stream);
            break;
        case GGML_TYPE_BF16:
            recv_rows<GGML_TYPE_BF16>(x, y, ne, sne, stream);
            break;
        default:
            GGML_ABORT("unsupported RECV type %s", ggml_type_name(type));
    }
}

bool ggml_sycl_recv_supported(const ggml_tensor * op) {
    const ggml_tensor * src0  = op->src[0];
    const int           codec = ggml_get_op_params_i32(op, 0);
    if (codec == GGML_SEND_CODEC_MASK_BITS) {
        return src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16 && ggml_is_contiguous(src0) &&
               ggml_is_contiguous(op) && src0->ne[0] == (op->ne[0] + 31) / 32;
    }
    if (codec == GGML_SEND_CODEC_BF16) {
        return src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) &&
               ggml_is_contiguous(op) && ggml_nelements(src0) == ggml_nelements(op);
    }
    if (codec != GGML_SEND_CODEC_ROWS || op->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(op) || ggml_nelements(src0) != ggml_nelements(op)) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

void ggml_sycl_op_recv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_recv_supported(dst));
    if (ggml_get_op_params_i32(dst, 0) == GGML_SEND_CODEC_MASK_BITS) {
        // the package rows are the packed rows of kq-mask-bits.hpp: a mask the backend keeps as bits takes them as
        // they are, one that has to be dense (no bits, or a reader that cannot take them) is expanded
        const int64_t nrows = ggml_nrows(dst);
        if (ggml_sycl_kq_mask_is_bits(dst)) {
            SYCL_CHECK(CHECK_TRY_ERROR(ctx.stream()->memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst->src[0]))));
        } else {
            // a compact mask has room for the bits only
            GGML_ASSERT(!dst->buffer || ggml_backend_buffer_get_alloc_size(dst->buffer, dst) >= ggml_nbytes(dst));
            ggml_sycl_kq_mask_to_f16(dst->src[0]->data, (sycl::half *) dst->data, dst->ne[0], nrows, ctx.stream());
        }
        return;
    }
    // both sides are contiguous: one flat row, whatever their shapes
    const int64_t ne[4] = { ggml_nelements(dst), 1, 1, 1 };
    recv_rows(dst->src[0]->type, dst->src[0]->data, (float *) dst->data, ne, ne, ctx.stream());
}

bool ggml_sycl_recv_repeat_fusable(const ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * recv = cgraph->nodes[i];
    const ggml_tensor * rep  = cgraph->nodes[i + 1];
    if (recv->op != GGML_OP_RECV || rep->op != GGML_OP_REPEAT || ggml_get_op_params_i32(recv, 1) != 1 ||
        !(recv->flags & GGML_TENSOR_FLAG_COMPUTE) || !(rep->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        recv->src[0] == nullptr || !ggml_sycl_recv_supported(recv)) {
        return false;
    }
    const ggml_tensor * src = rep->src[0];
    if (src != recv && (src->view_src != recv || src->view_offs != 0)) {
        return false;
    }
    return src->type == GGML_TYPE_F32 && rep->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
           ggml_is_contiguous(rep) && ggml_nelements(src) == ggml_nelements(recv) && rep->ne[0] == src->ne[0] &&
           rep->ne[0] % ggml_blck_size(recv->src[0]->type) == 0;
}

void ggml_sycl_op_recv_repeat(ggml_backend_sycl_context & ctx, ggml_tensor * recv, ggml_tensor * repeat) {
    const ggml_tensor * pkg = recv->src[0];
    recv_rows(pkg->type, pkg->data, (float *) repeat->data, repeat->ne, repeat->src[0]->ne, ctx.stream());
}

bool ggml_sycl_send_supported(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    if (ggml_get_op_params_i32(op, 0) == GGML_SEND_CODEC_MASK_BITS) {
        return (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) && op->type == GGML_TYPE_I32 &&
               src0->nb[0] == ggml_type_size(src0->type) && ggml_is_contiguous(op);
    }
    return ggml_get_op_params_i32(op, 0) == GGML_SEND_CODEC_BF16 && op->src[0]->type == GGML_TYPE_F32 &&
           op->type == GGML_TYPE_BF16 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
           ggml_nelements(op->src[0]) == ggml_nelements(op);
}

// one work-item per package word: 32 values of one row, bit set where the value is 0
template <typename T>
static void send_mask_bits(const ggml_tensor * src, uint32_t * y, int64_t nw, queue_ptr stream) {
    const char *  x   = (const char *) src->data;
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const size_t  nb1 = src->nb[1], nb2 = src->nb[2], nb3 = src->nb[3];
    if (nw * ne1 * ne2 * ne3 == 0) {
        return;
    }
    GGML_ASSERT(ggml_sycl_fits_fastdiv(ne2 * ne3));
    const sycl::uint3 ne2_fd = init_fastdiv_values(ne2);
    // whole words of aligned rows come in as 16 B vectors
    using vec_t = sycl::vec<T, 16 / sizeof(T)>;
    constexpr int VL   = 16 / sizeof(T);
    const bool    wide = ((uintptr_t) x | nb1 | nb2 | nb3) % 16 == 0;
    stream->parallel_for(sycl::range<3>(ne2 * ne3, ne1, nw), [=](sycl::id<3> id) {
        const sycl::uint2 i32  = fast_div_modulo((uint32_t) id[0], ne2_fd);
        const int64_t     c0   = (int64_t) id[2] * 32;
        const T *         p    = (const T *) (x + id[1] * nb1 + i32.y() * nb2 + i32.x() * nb3) + c0;
        uint32_t          word = 0;
        if (wide && c0 + 32 <= ne0) {
#pragma unroll
            for (int j = 0; j < 32 / VL; ++j) {
                const vec_t v = ((const vec_t *) p)[j];
#pragma unroll
                for (int k = 0; k < VL; ++k) {
                    word |= (uint32_t) ((float) v[k] == 0.0f) << (j * VL + k);
                }
            }
        } else {
            for (int k = 0; k < 32 && c0 + k < ne0; ++k) {
                word |= (uint32_t) ((float) p[k] == 0.0f) << k;
            }
        }
        y[(id[0] * ne1 + id[1]) * nw + id[2]] = word;
    });
}

void ggml_sycl_op_send(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_send_supported(dst));
    if (ggml_get_op_params_i32(dst, 0) == GGML_SEND_CODEC_MASK_BITS) {
        if (dst->src[0]->type == GGML_TYPE_F16) {
            send_mask_bits<sycl::half>(dst->src[0], (uint32_t *) dst->data, dst->ne[0], ctx.stream());
        } else {
            send_mask_bits<float>(dst->src[0], (uint32_t *) dst->data, dst->ne[0], ctx.stream());
        }
        return;
    }
    const float *                    x = (const float *) dst->src[0]->data;
    sycl::ext::oneapi::bfloat16 *    y = (sycl::ext::oneapi::bfloat16 *) dst->data;
    // round to nearest even, as ggml_compute_fp32_to_bf16
    ctx.stream()->parallel_for(sycl::range<1>(ggml_nelements(dst)), [=](sycl::id<1> id) {
        y[id[0]] = sycl::ext::oneapi::bfloat16(x[id[0]]);
    });
}
