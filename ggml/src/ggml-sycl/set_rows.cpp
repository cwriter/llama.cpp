#include "set_rows.hpp"
#include "host-kv.hpp"
#include "kv-soa.hpp"
#include "cpy.hpp"
#include "fill.hpp"
#include "float-types.hpp"
#include "kq-mask-bits.hpp"

#include "convert.hpp"
#include "ggml-quants.h"

#include <vector>

// Uniform updates let duplicate indices share one selection bit. out[L] = (selected ? value :
// initial) + addend(L), L the linear index of the SET_ROWS element, which out shares
template <typename TO, typename I, typename Addend>
static void set_rows_filled(ggml_backend_sycl_context & ctx, const ggml_tensor * sr, TO * out, float initial,
                            float value, Addend addend) {
    const ggml_tensor * indices = sr->src[1];
    const int64_t cols = sr->ne[0], rows = sr->ne[1], batches = sr->ne[2] * sr->ne[3];
    const int64_t ne2 = sr->ne[2], ni = indices->ne[0], ni1 = indices->ne[1], ni2 = indices->ne[2];
    const size_t nb0 = indices->nb[0], nb1 = indices->nb[1], nb2 = indices->nb[2];
    const char * ids = static_cast<const char *>(indices->data);
    const size_t words = (rows + 31) / 32;
    constexpr size_t block = 256;
    GGML_ASSERT(rows <= GGML_SYCL_FILL_SET_ROWS_MAX_ROWS);
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> selected(words, cgh);
        cgh.parallel_for(sycl::nd_range<1>(batches * block, block), [=](sycl::nd_item<1> item) {
            const size_t lane = item.get_local_linear_id();
            const int64_t batch = item.get_group_linear_id();
            for (size_t w = lane; w < words; w += block) {
                selected[w] = 0;
            }
            sycl::group_barrier(item.get_group());
            // NOLINTNEXTLINE(custom-sycl-int-div): 32-bit, once per work-group
            const uint32_t b3     = (uint32_t) batch / (uint32_t) ne2;
            const uint32_t b2     = (uint32_t) batch - b3 * (uint32_t) ne2;
            // NOLINTNEXTLINE(custom-sycl-int-div): 32-bit, once per work-group
            const size_t   offset = (b2 % (uint32_t) ni1) * nb1 + (b3 % (uint32_t) ni2) * nb2;
            for (int64_t i = lane; i < ni; i += block) {
                const int64_t row = *reinterpret_cast<const I *>(ids + offset + i * nb0);
                if (row >= 0 && row < rows) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> bits(selected[row >> 5]);
                    bits.fetch_or(1u << (row & 31));
                }
            }
            sycl::group_barrier(item.get_group());
            const int64_t base = batch * cols * rows;
            int64_t row = 0, col = lane;
            for (int64_t i = lane; i < cols * rows; i += block, col += block) {
                for (; col >= cols; col -= cols) {
                    ++row;
                }
                const float   v   = (selected[row >> 5] & (1u << (row & 31))) ? value : initial;
                // kernel-lint: store16  # an f16 output, one value per item: the base of a batch can be any multiple of 2 bytes
                out[base + i]     = static_cast<TO>(v + addend(base + i));
            }
        });
    });
}

struct set_rows_no_addend {
    float operator()(int64_t) const { return 0.0f; }
};

template <typename T>
struct set_rows_dense_addend {
    const T * data;
    // kernel-lint: load16  # an f16 addend, one value per item
    float operator()(int64_t i) const { return static_cast<float>(data[i]); }
};

// the packed causal mask (kq-mask-bits.hpp), whole and in its own row order
struct set_rows_bits_addend {
    const char * bits;
    size_t       rbyte;
    int64_t      ne0;
    float operator()(int64_t i) const {
        // NOLINTNEXTLINE(custom-sycl-int-div): the packed mask can hold more than 2^32 cells
        const int64_t  r = i / ne0;
        const int64_t  c = i - r * ne0;
        const uint32_t w = ((const uint32_t *) (bits + (size_t) r * rbyte))[c >> 5];
        return ((w >> (c & 31)) & 1u) ? 0.0f : -INFINITY;
    }
};

template <typename TO, typename Addend>
static void set_rows_filled_idx(ggml_backend_sycl_context & ctx, const ggml_tensor * sr, TO * out, float initial,
                                float value, Addend addend) {
    if (sr->src[1]->type == GGML_TYPE_I32) {
        set_rows_filled<TO, int32_t>(ctx, sr, out, initial, value, addend);
    } else {
        set_rows_filled<TO, int64_t>(ctx, sr, out, initial, value, addend);
    }
}

template <typename Addend>
static void set_rows_filled_out(ggml_backend_sycl_context & ctx, const ggml_tensor * sr, ggml_tensor * out,
                                float initial, float value, Addend addend) {
    if (out->type == GGML_TYPE_F16) {
        set_rows_filled_idx(ctx, sr, static_cast<sycl::half *>(out->data), initial, value, addend);
    } else {
        GGML_ASSERT(out->type == GGML_TYPE_F32);
        set_rows_filled_idx(ctx, sr, static_cast<float *>(out->data), initial, value, addend);
    }
}

void ggml_sycl_op_set_rows_filled(ggml_backend_sycl_context & ctx, ggml_tensor * dst, float initial, float value) {
    set_rows_filled_out(ctx, dst, dst, initial, value, set_rows_no_addend{});
}

void ggml_sycl_op_set_rows_filled_add(ggml_backend_sycl_context & ctx, ggml_tensor * add,
                                      const ggml_sycl_fill_set_rows_fold & f) {
    const ggml_tensor * m = f.addend;
    GGML_ASSERT(ggml_nelements(add) == ggml_nelements(f.set_rows) && ggml_is_contiguous(add) && ggml_is_contiguous(m));
    if (ggml_sycl_kq_mask_is_bits(m)) {
        // the packed mask only reaches a taught ADD whole (kq_mask_add_operand), so its rows are back to back
        const set_rows_bits_addend a{ static_cast<const char *>(m->data), ggml_sycl_kq_mask_row_bytes(m->ne[0]), m->ne[0] };
        set_rows_filled_out(ctx, f.set_rows, add, f.initial, f.value, a);
        ggml_sycl_kq_mask_taught(ctx, add);
    } else if (m->type == GGML_TYPE_F16) {
        set_rows_filled_out(ctx, f.set_rows, add, f.initial, f.value,
                            set_rows_dense_addend<sycl::half>{ static_cast<const sycl::half *>(m->data) });
    } else {
        set_rows_filled_out(ctx, f.set_rows, add, f.initial, f.value,
                            set_rows_dense_addend<float>{ static_cast<const float *>(m->data) });
    }
}

template<typename TIn, typename TOut>
static inline void convert(const char * src, char * dst) {
    // kernel-lint: store16  # an f16/bf16 element, the tensor type itself
    // kernel-lint: store8  # an f8 or 8-bit element, the tensor type itself
    *reinterpret_cast<TOut *>(dst) = ggml_sycl_cast<TOut>(*reinterpret_cast<const TIn *>(src));
}

// Byte offset of a row, in 64 bits: tensors may be larger than 2 GiB
static inline size_t set_rows_offset(size_t nb1, size_t nb2, size_t nb3, int64_t i1, int64_t i2, int64_t i3) {
    return i1 * nb1 + i2 * nb2 + i3 * nb3;
}

struct set_rows_pos {
    uint32_t i00, i01, i02, i03, i11, i12;
};

// Position of a work-item, n0 items per row. The runtime rejects launches of 2^31 items or more, so fastdiv is exact.
struct set_rows_split {
    sycl::uint3 n0, ne01, ne02, ne11, ne12;

    set_rows_split(int64_t n0, int64_t ne01, int64_t ne02, int64_t ne11, int64_t ne12) :
        n0(init_fastdiv_values(n0)), ne01(init_fastdiv_values(ne01)), ne02(init_fastdiv_values(ne02)),
        ne11(init_fastdiv_values(ne11)), ne12(init_fastdiv_values(ne12)) {}

    set_rows_pos operator()(uint32_t i) const {
        const sycl::uint2 r = fast_div_modulo(i, n0);
        const sycl::uint2 p = fast_div_modulo(r.x(), ne01);
        const sycl::uint2 q = fast_div_modulo(p.x(), ne02);
        return { r.y(), p.y(), q.y(), q.x(), fastmodulo(q.y(), ne11), fastmodulo(q.x(), ne12) };
    }
};

template <typename TIn, typename TIdx, typename blockType, int qk, cpy_kernel_t cpyblck>
static void set_rows_sycl_q(const char * __restrict__ src0_d,
                            const TIdx * __restrict__ src1_d,
                            blockType * __restrict__ dst_d,
                            // tensor dimensions src0 and src1
                            const int64_t ne00,
                            const int64_t ne01,
                            const int64_t ne02,
                            const int64_t ne03,
                            const int64_t ne10,
                            const int64_t ne11,
                            const int64_t ne12,
                            const int64_t ne13,
                            // strides for src0
                            const size_t  nb00,
                            const size_t  nb01,
                            const size_t  nb02,
                            const size_t  nb03,
                            // strides for src1
                            const size_t  nb10,
                            const size_t  nb11,
                            const size_t  nb12,
                            const size_t  nb13,
                            // strides for dst
                            const size_t  nb1,
                            const size_t  nb2,
                            const size_t  nb3,
                            queue_ptr     stream) {
    const int64_t total_blocks = (ne00 * ne01 * ne02 * ne03) / qk;
    constexpr int block_size   = 256;
    const int64_t grid_size    = ceil_div(total_blocks, block_size);
    if (total_blocks == 0) {
        return;
    }
    const set_rows_split split(ne00 / qk, ne01, ne02, ne11, ne12);

    // kernel-lint: private  # a block is quantized from an array of its values
    stream->parallel_for(sycl::nd_range<1>(grid_size * block_size, block_size), [=](sycl::nd_item<1> item_ct1) {
        const int64_t i = item_ct1.get_global_linear_id();
        if (i >= total_blocks) {
            return;
        }
        const set_rows_pos p = split((uint32_t) i);
        const char *  src_block   = src0_d + set_rows_offset(nb01, nb02, nb03, p.i01, p.i02, p.i03) + (size_t) p.i00 * qk * sizeof(TIn);
        const size_t  src1_offset = set_rows_offset(nb10, nb11, nb12, p.i01, p.i11, p.i12);
        const int64_t dst_row     = src1_d ? (int64_t) src1_d[src1_offset / sizeof(TIdx)] : p.i01;
        const size_t  dst_offset  = set_rows_offset(nb1, nb2, nb3, dst_row, p.i02, p.i03) + (size_t) p.i00 * sizeof(blockType);
        char * dst_block = reinterpret_cast<char *>(reinterpret_cast<char *>(dst_d) + dst_offset);
        if constexpr (std::is_same_v<TIn, float>) {
            cpyblck(src_block, dst_block);
        } else {
            float src_block_f32[qk];
            const TIn * src_block_t = reinterpret_cast<const TIn *>(src_block);
            for (int j = 0; j < qk; ++j) {
                src_block_f32[j] = (float) src_block_t[j];
            }
            cpyblck(reinterpret_cast<const char *>(src_block_f32), dst_block);
        }
    });
    GGML_UNUSED(ne10);
    GGML_UNUSED(ne13);
    GGML_UNUSED(nb00);
    GGML_UNUSED(nb13);
}

template<typename blockType>
using quantize_row_qk_t = void (*)(const float *, blockType *, int64_t);

using quantize_rows_f_t = size_t (*)(const float *, void *, int64_t, int64_t, const float *);

// Per-row SoA q8_0 write, the layout kv-soa.hpp documents. Same block-per-work-item mapping as
// set_rows_sycl_q(); only the destination offsets differ: quants pack from the row base, scales
// follow them in the row's tail.
template <typename TIn, typename TIdx>
static void set_rows_sycl_q8_0_soa(const char * __restrict__ src0_d, const TIdx * __restrict__ src1_d,
                                   char * __restrict__ dst_d,
                                   const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                   const int64_t ne03, const int64_t ne11, const int64_t ne12,
                                   const size_t nb01, const size_t nb02, const size_t nb03,
                                   const size_t nb10, const size_t nb11, const size_t nb12,
                                   const size_t nb1, const size_t nb2, const size_t nb3,
                                   queue_ptr stream) {
    const int64_t total_blocks = (ne00 / QK8_0) * ne01 * ne02 * ne03;
    constexpr int block_size   = 256;
    const int64_t grid_size    = ceil_div(total_blocks, block_size);
    if (total_blocks == 0) {
        return;
    }
    const set_rows_split split(ne00 / QK8_0, ne01, ne02, ne11, ne12);

    stream->parallel_for(sycl::nd_range<1>(grid_size * block_size, block_size), [=](sycl::nd_item<1> item) {
        const int64_t i = item.get_global_linear_id();
        if (i >= total_blocks) {
            return;
        }
        const set_rows_pos p = split((uint32_t) i);

        const int64_t i00         = (int64_t) p.i00 * QK8_0;
        const char *  src_block   = src0_d + set_rows_offset(nb01, nb02, nb03, p.i01, p.i02, p.i03) + i00 * sizeof(TIn);
        const size_t  src1_offset = set_rows_offset(nb10, nb11, nb12, p.i01, p.i11, p.i12);
        const int64_t dst_row     = src1_d[src1_offset / sizeof(TIdx)];

        char *        row_base = dst_d + set_rows_offset(nb1, nb2, nb3, dst_row, p.i02, p.i03);

        float src_f32[QK8_0];
        if constexpr (std::is_same_v<TIn, float>) {
            for (int j = 0; j < QK8_0; ++j) { src_f32[j] = ((const float *) src_block)[j]; }
        } else {
            for (int j = 0; j < QK8_0; ++j) { src_f32[j] = (float) ((const TIn *) src_block)[j]; }
        }

        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            amax = sycl::fmax(amax, sycl::fabs(src_f32[j]));
        }
        const float d  = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;

        size_t span_off;
        int    iblk_in_span;
        ggml_sycl_q8_0_locate<GGML_SYCL_LAYOUT_SOA_SPAN>(i00, span_off, iblk_in_span);
        char * span_base = row_base + span_off;

        int8_t * qs = (int8_t *) span_base + iblk_in_span * QK8_0;
        for (int j = 0; j < QK8_0; ++j) {
            qs[j] = (int8_t) sycl::round(src_f32[j] * id);
        }
        // kernel-lint: store16  # the f16 factor of a q8_0 block
        ((sycl::half *) (span_base + GGML_SYCL_KV_SOA_SPAN))[iblk_in_span] = (sycl::half) d;
    });
}

template <typename TIn, typename TIdx, typename blockType, int qk, quantize_row_qk_t<blockType> quantize_row>
static void set_rows_sycl_qk_host(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t ne03,
        const int64_t ne11,
        const int64_t ne12,
        const size_t nb01,
        const size_t nb02,
        const size_t nb03,
        const size_t nb10,
        const size_t nb11,
        const size_t nb12,
        const size_t nb1,
        const size_t nb2,
        const size_t nb3,
        queue_ptr stream) {
    GGML_ASSERT(ne00 % qk == 0);

    const size_t src0_bytes = ggml_nbytes(src0);
    const size_t src1_bytes = ggml_nbytes(src1);

    std::vector<char> src0_host(src0_bytes);
    std::vector<char> src1_host(src1_bytes);

    stream->memcpy(src0_host.data(), src0->data, src0_bytes);
    stream->memcpy(src1_host.data(), src1->data, src1_bytes);
    stream->wait();

    std::vector<float> src_row_f32(ne00);
    const int64_t nblocks = ne00 / qk;
    std::vector<blockType> dst_row_q(nblocks);

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i01 = 0; i01 < ne01; ++i01) {
                const int64_t i12 = i03 % ne12;
                const int64_t i11 = i02 % ne11;
                const int64_t i10 = i01;

                const size_t src1_offset = set_rows_offset(nb10, nb11, nb12, i10, i11, i12);
                const int64_t dst_row = *(const TIdx *) (src1_host.data() + src1_offset);

                const size_t src0_row_offset = set_rows_offset(nb01, nb02, nb03, i01, i02, i03);
                const TIn * src_row = reinterpret_cast<const TIn *>(src0_host.data() + src0_row_offset);

                for (int64_t i00 = 0; i00 < ne00; ++i00) {
                    src_row_f32[i00] = (float) src_row[i00];
                }

                quantize_row(src_row_f32.data(), dst_row_q.data(), ne00);

                const size_t dst_offset = set_rows_offset(nb1, nb2, nb3, dst_row, i02, i03);
                stream->memcpy((char *) dst->data + dst_offset, dst_row_q.data(), nblocks * sizeof(blockType));
                stream->wait();
            }
        }
    }
}

template <typename TIn, typename TIdx, typename blockType, int qk, quantize_rows_f_t quantize_rows>
static void set_rows_sycl_iq_host(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t ne03,
        const int64_t ne11,
        const int64_t ne12,
        const size_t nb01,
        const size_t nb02,
        const size_t nb03,
        const size_t nb10,
        const size_t nb11,
        const size_t nb12,
        const size_t nb1,
        const size_t nb2,
        const size_t nb3,
        queue_ptr stream) {
    GGML_ASSERT(ne00 % qk == 0);

    const size_t src0_bytes = ggml_nbytes(src0);
    const size_t src1_bytes = ggml_nbytes(src1);

    std::vector<char> src0_host(src0_bytes);
    std::vector<char> src1_host(src1_bytes);

    stream->memcpy(src0_host.data(), src0->data, src0_bytes);
    stream->memcpy(src1_host.data(), src1->data, src1_bytes);
    stream->wait();

    std::vector<float> src_row_f32(ne00);
    const int64_t nblocks = ne00 / qk;
    std::vector<blockType> dst_row_q(nblocks);

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i01 = 0; i01 < ne01; ++i01) {
                const int64_t i12 = i03 % ne12;
                const int64_t i11 = i02 % ne11;
                const int64_t i10 = i01;

                const size_t src1_offset = set_rows_offset(nb10, nb11, nb12, i10, i11, i12);
                const int64_t dst_row = *(const TIdx *) (src1_host.data() + src1_offset);

                const size_t src0_row_offset = set_rows_offset(nb01, nb02, nb03, i01, i02, i03);
                const TIn * src_row = reinterpret_cast<const TIn *>(src0_host.data() + src0_row_offset);

                for (int64_t i00 = 0; i00 < ne00; ++i00) {
                    src_row_f32[i00] = (float) src_row[i00];
                }

                quantize_rows(src_row_f32.data(), dst_row_q.data(), 1, ne00, nullptr);

                const size_t dst_offset = set_rows_offset(nb1, nb2, nb3, dst_row, i02, i03);
                stream->memcpy((char *) dst->data + dst_offset, dst_row_q.data(), nblocks * sizeof(blockType));
                stream->wait();
            }
        }
    }
}

template<typename TIn, typename TIdx, typename TOut>
static void k_set_rows(
        const char * __restrict__ src0, const TIdx * __restrict__ src1, char * __restrict__ dst,
        const set_rows_split & split,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        const size_t src_type_size, const size_t dst_type_size,
        const int64_t total_elements,
        const sycl::nd_item<1> & item_ct1) {

    const int64_t i = item_ct1.get_global_linear_id();
    if (i >= total_elements) {
        return;
    }

    const set_rows_pos p = split((uint32_t) i);

    const int64_t dst_row = *(const TIdx *)((const char *)src1 + set_rows_offset(nb10, nb11, nb12, p.i01, p.i11, p.i12));

    const char * src_elem = src0 + set_rows_offset(nb01, nb02, nb03, p.i01, p.i02, p.i03) + p.i00 * src_type_size;
    char * dst_elem = dst + set_rows_offset(nb1, nb2, nb3, dst_row, p.i02, p.i03) + p.i00 * dst_type_size;

    // kernel-lint: load16  # an f16/bf16 element, the tensor type itself
    convert<TIn, TOut>(src_elem, dst_elem);
}

template<typename TIn, typename TIdx, typename TOut>
static void set_rows_sycl(
        const char * src0_d, const TIdx * src1_d, char * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne11, const int64_t ne12, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        const size_t src_type_size, const size_t dst_type_size,
        queue_ptr stream) {

    const int64_t total_elements = ne00 * ne01 * ne02 * ne03;

    constexpr int block_size = 64;
    const int64_t grid_size = ceil_div(total_elements, block_size);
    if (total_elements == 0) {
        return;
    }
    const set_rows_split split(ne00, ne01, ne02, ne11, ne12);

    stream->parallel_for(
        sycl::nd_range<1>(grid_size * block_size, block_size),
        [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            k_set_rows<TIn, TIdx, TOut>(
                src0_d, src1_d, dst_d,
                split,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                src_type_size, dst_type_size,
                total_elements,
                item_ct1
            );
        }
    );
}

template<typename TIn, typename TIdx>
static void set_rows_sycl(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const char * src0_d = (const char *)src0->data;
    const TIdx * src1_d = (const TIdx *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    dpct::queue_ptr stream = ctx.stream();
    switch (dst->type) {
        case GGML_TYPE_F32:
            set_rows_sycl<TIn, TIdx, float>(
                src0_d, src1_d, (char *)dst->data,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                sizeof(TIn), sizeof(float),
                stream
            );
            break;
        case GGML_TYPE_F16:
            dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
            set_rows_sycl<TIn, TIdx, sycl::half>(
                src0_d, src1_d, (char *)dst->data,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                sizeof(TIn), sizeof(sycl::half),
                stream
            );
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            set_rows_sycl<TIn, TIdx, sycl::ext::oneapi::bfloat16>(
                src0_d, src1_d, (char *)dst->data,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                sizeof(TIn), sizeof(sycl::ext::oneapi::bfloat16),
                stream
            );
            break;
#endif
        case GGML_TYPE_F8_E4M3:
            set_rows_sycl<TIn, TIdx, ggml_fp8_e4m3_t>(
                src0_d, src1_d, (char *)dst->data,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                sizeof(TIn), sizeof(ggml_fp8_e4m3_t),
                stream
            );
            break;
        case GGML_TYPE_Q8_0:
            if (ggml_sycl_kv_is_soa(dst)) {
                set_rows_sycl_q8_0_soa<TIn, TIdx>(
                    src0_d, src1_d, (char *) dst->data, ne00, ne01, ne02, ne03,
                    ne11, ne12, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            } else {
                set_rows_sycl_q<TIn, TIdx, block_q8_0, QK8_0, cpy_blck_f32_q8_0>(
                    src0_d, src1_d, (block_q8_0 *) dst->data, ne00, ne01, ne02, ne03,
                    ne10, ne11, ne12, ne13, nb00, nb01,
                    nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            }
            break;
        case GGML_TYPE_Q1_0:
            set_rows_sycl_q<TIn, TIdx, block_q1_0, QK1_0, cpy_blck_f32_q1_0>(
                src0_d, src1_d, (block_q1_0 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q2_0:
            set_rows_sycl_q<TIn, TIdx, block_q2_0, QK2_0, cpy_blck_f32_q2_0>(
                src0_d, src1_d, (block_q2_0 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q5_1:
            set_rows_sycl_q<TIn, TIdx, block_q5_1, QK5_1, cpy_blck_f32_q5_1>(
                src0_d, src1_d, (block_q5_1 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q5_0:
            set_rows_sycl_q<TIn, TIdx, block_q5_0, QK5_0, cpy_blck_f32_q5_0>(
                src0_d, src1_d, (block_q5_0 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q4_1:
            set_rows_sycl_q<TIn, TIdx, block_q4_1, QK4_1, cpy_blck_f32_q4_1>(
                src0_d, src1_d, (block_q4_1 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q4_0:
            set_rows_sycl_q<TIn, TIdx, block_q4_0, QK4_0, cpy_blck_f32_q4_0>(
                src0_d, src1_d, (block_q4_0 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            set_rows_sycl_q<TIn, TIdx, block_iq4_nl, QK4_NL, cpy_blck_f32_iq4_nl>(
                src0_d, src1_d, (block_iq4_nl *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_MXFP4:
            set_rows_sycl_q<TIn, TIdx, block_mxfp4, QK_MXFP4, cpy_blck_f32_mxfp4>(
                src0_d, src1_d, (block_mxfp4 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_NVFP4:
            set_rows_sycl_q<TIn, TIdx, block_nvfp4, QK_NVFP4, cpy_blck_f32_nvfp4>(
                src0_d, src1_d, (block_nvfp4 *) dst->data, ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13, nb00, nb01,
                nb02, nb03, nb10, nb11, nb12, nb13, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q2_K:
            set_rows_sycl_qk_host<TIn, TIdx, block_q2_K, QK_K, quantize_row_q2_K_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_Q3_K:
            set_rows_sycl_qk_host<TIn, TIdx, block_q3_K, QK_K, quantize_row_q3_K_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_Q4_K:
            set_rows_sycl_qk_host<TIn, TIdx, block_q4_K, QK_K, quantize_row_q4_K_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_Q5_K:
            set_rows_sycl_qk_host<TIn, TIdx, block_q5_K, QK_K, quantize_row_q5_K_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_Q6_K:
            set_rows_sycl_qk_host<TIn, TIdx, block_q6_K, QK_K, quantize_row_q6_K_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            set_rows_sycl_iq_host<TIn, TIdx, block_iq2_xxs, QK_K, quantize_iq2_xxs>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ2_XS:
            set_rows_sycl_iq_host<TIn, TIdx, block_iq2_xs, QK_K, quantize_iq2_xs>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ2_S:
            set_rows_sycl_iq_host<TIn, TIdx, block_iq2_s, QK_K, quantize_iq2_s>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            set_rows_sycl_qk_host<TIn, TIdx, block_iq3_xxs, QK_K, quantize_row_iq3_xxs_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ3_S:
            set_rows_sycl_qk_host<TIn, TIdx, block_iq3_s, QK_K, quantize_row_iq3_s_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ1_S:
            set_rows_sycl_iq_host<TIn, TIdx, block_iq1_s, QK_K, quantize_iq1_s>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ1_M:
            set_rows_sycl_iq_host<TIn, TIdx, block_iq1_m, QK_K, quantize_iq1_m>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        case GGML_TYPE_IQ4_XS:
            set_rows_sycl_qk_host<TIn, TIdx, block_iq4_xs, QK_K, quantize_row_iq4_xs_ref>(
                src0, src1, dst,
                ne00, ne01, ne02, ne03,
                ne11, ne12,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream);
            break;
        default:
            GGML_ABORT("Unsupported tensor type: src0 %s src1 %s dst %s", ggml_type_name(dst->src[0]->type),
                ggml_type_name(dst->src[1]->type), ggml_type_name(dst->type));
            break;
    }
}

void ggml_sycl_op_set_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (ggml_sycl_host_kv_can_store_rows(dst)) {
        // quantize into device memory in the order of src0 (no indices: row i goes to row i), then copy whole rows
        ggml_sycl_pool_alloc<char> rows(ctx.pool(), ggml_nelements(src1) * dst->nb[1]);
        ggml_tensor idx = *src1;
        ggml_tensor tmp = *dst;
        idx.data   = nullptr;
        tmp.data   = rows.get();
        tmp.src[1] = &idx;
        GGML_SYCL_DISPATCH_FLOAT_TYPES(src0->type, TIn, set_rows_sycl<TIn, int32_t>(ctx, src0, &idx, &tmp););
        ggml_sycl_host_kv_store_rows(dst, rows.get(), ctx.stream());
        return;
    }
    if (ggml_sycl_is_host_kv(dst)) {
        const ggml_tensor * root = dst->view_src ? dst->view_src : dst;
        ggml_sycl_host_kv_invalidate(root->data, ggml_nbytes(root), ctx.stream());
    }

    GGML_SYCL_DISPATCH_FLOAT_TYPES(src0->type, TIn,
        if (src1->type == GGML_TYPE_I64) {
            set_rows_sycl<TIn, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_sycl<TIn, int32_t>(ctx, src0, src1, dst);
        });
}
