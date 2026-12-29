#ifndef GGML_SYCL_FWHT_HPP
#define GGML_SYCL_FWHT_HPP

#include "common.hpp"

// The butterflies on a row held in registers: value i * WARP_SIZE + lane is reg[i] of that lane.
template <int N> static inline void ggml_sycl_fwht_regs(const sycl::sub_group & sg, float (&reg)[N / WARP_SIZE]) {
    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");
    const int lane = sg.get_local_linear_id();

    // Butterflies inside the sub-group. The partner of a lane with bit h clear is the
    // lower index of the pair, so it takes the sum and the upper takes lower - upper.
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // Butterflies across registers: h is a multiple of WARP_SIZE, so the partner of
    // element i*WARP_SIZE + lane lives in reg[i + h/WARP_SIZE] on the same lane.
#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// The row in registers as N / 32 q8_0 blocks at blk, rounded as cpy_blck_f32_q8_0 does it.
// kernel-lint-scope: store8  # q8_0 codes, one per lane behind a 2-byte factor
template <int N> static inline void ggml_sycl_regs_to_q8_0(const sycl::sub_group & sg, const float (&reg)[N / WARP_SIZE], char * blk) {
    static_assert(WARP_SIZE * 2 == QK8_0 && N % QK8_0 == 0, "a block is two registers");
    const int lane = sg.get_local_linear_id();
#pragma unroll
    for (int b = 0; b < N / QK8_0; ++b, blk += sizeof(block_q8_0)) {
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(reg[2 * b]), sycl::fabs(reg[2 * b + 1])),
                                                   sycl::maximum<float>());
        const float d  = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        if (lane == 0) {
            // kernel-lint: store16  # the f16 factor of a q8_0 block of 34 bytes
            *(sycl::half *) blk = (sycl::half) d;
        }
        int8_t * qs = (int8_t *) (blk + sizeof(sycl::half));
        qs[lane]             = (int8_t) sycl::round(reg[2 * b] * id);
        qs[WARP_SIZE + lane] = (int8_t) sycl::round(reg[2 * b + 1] * id);
    }
}

// Fast Walsh-Hadamard transform, the fast path for a MUL_MAT whose src0 ggml has
// tagged GGML_HINT_SRC0_IS_HADAMARD. src0 is not read at all. Returns false if the
// shape is not one this can serve, in which case the caller must fall through to the
// ordinary mat-mul dispatch.
bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// The Hadamard MUL_MAT at node_idx and the SET_ROWS into a q8_0 cache that is its only reader, as one launch
// (GGML_SYCL_FUSE_FWHT_SET_ROWS). Returns the number of nodes it covers, or 0.
int ggml_sycl_fwht_set_rows(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int node_idx);
// true when the SET_ROWS at node_idx was already written by ggml_sycl_fwht_set_rows at its MUL_MAT
bool ggml_sycl_fwht_set_rows_done(const ggml_cgraph * cgraph, int node_idx);

#endif  // GGML_SYCL_FWHT_HPP
