//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_DMMV_HPP
#define GGML_SYCL_DMMV_HPP

#include "common.hpp"


void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Reordered MoE expert mat-vec with the f32 activation (ESIMD). Returns false for an unsupported type.
// Q2_0 is the exception: its weights are in the canonical layout.
bool ggml_sycl_mul_mat_vec_q_id_reorder_esimd(
    enum ggml_type src0_type, const void * vx_base, const float * y, const int32_t * ids_dev,
    float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t dst_row_stride, size_t src1_row_stride,
    size_t ids_token_stride, size_t dst_token_stride, size_t src1_token_stride,
    dpct::queue_ptr stream);

// Same, for the gate and up weights with the GLU folded in (IQ3_S, SWIGLU).
bool ggml_sycl_mul_mat_vec_q_id_reorder_glu_esimd(
    enum ggml_type src0_type, const void * vx_gate_base, const void * vx_up_base, const float * y,
    const int32_t * ids_dev, float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t dst_row_stride, size_t src1_row_stride,
    size_t ids_token_stride, size_t dst_token_stride, size_t src1_token_stride,
    ggml_glu_op glu_op, dpct::queue_ptr stream);

// up to GGML_SYCL_MV_SIBLINGS_MAX mat-vecs of one f32 activation, one token, one launch (GGML_SYCL_MV_SIBLINGS);
// weights q8_0 (reordered) or bf16, k % 32 == 0. False if not taken; nothing is launched then.
#define GGML_SYCL_MV_SIBLINGS_MAX 8
struct ggml_sycl_mv_sibling {
    const void * w;
    float *      dst;
    int64_t      nrows;
    ggml_type    type;
};
bool ggml_sycl_mv_siblings_esimd(const ggml_sycl_mv_sibling * mats, int n, const float * y, int64_t k,
                                 dpct::queue_ptr stream);

bool ggml_sycl_q8_0_siblings_esimd(const void * va, const void * vb, const float * y, float * oa, float * ob,
                                   int64_t k, int64_t ma, int64_t mb, int mode, dpct::queue_ptr stream);

// a reordered Q8_0 mat-vec (rows<16, 2>, K >= 4096) plus up to 8 rows of f32, f16 or bf16 (wtype) weights of the same
// activation, summed in f32, one token, one launch
bool ggml_sycl_q8_0_f32_rows_esimd(const void * vx, const void * wf, ggml_type wtype, const float * y, float * dst,
                                   float * dstf, int64_t ncols, int64_t nrows, int64_t nrows_f, dpct::queue_ptr stream);

// SWIGLU(gate, up) of two reordered Q8_0 mat-vecs for one token on ESIMD (GGML_SYCL_Q8_0_GLU_ESIMD); false if not taken
bool ggml_sycl_q8_0_glu_esimd(const void * vg, const void * vu, const float * y, float * dst, int64_t ncols,
                              int64_t nrows, dpct::queue_ptr stream);

// f32 mat-vec for one token with an epilogue (1: sigmoid, 2: softplus(x + bias[m]) * scale[m]) on ESIMD
// two one-token f32 mat-vecs over the same activation b in one launch, each with its own epilogue
// (0 none, 1 sigmoid, 2 softplus(x + bias) * scale); false when not supported
bool ggml_sycl_f32_mat_vec2_epi_esimd(const float * a0, float * dst0, int64_t M0, int64_t lda0, int epi0,
                                      const float * bias0, const float * scale0,
                                      const float * a1, float * dst1, int64_t M1, int64_t lda1, int epi1,
                                      const float * bias1, const float * scale1,
                                      const float * b, int64_t K, dpct::queue_ptr stream);

bool ggml_sycl_f32_mat_vec_epi_esimd(const float * a, const float * b, float * dst, int64_t M, int64_t K, int64_t lda,
                                     int epi, const float * bias, const float * scale, dpct::queue_ptr stream);

// f32 mat-vec dst[m] = sum_k a[m * lda + k] * b[k] on ESIMD (GGML_SYCL_F32_MMV_ESIMD); false if the shape is not taken
bool ggml_sycl_f32_mat_vec_esimd(const float * a, const float * b, float * dst, int64_t M, int64_t K, int64_t lda,
                                 dpct::queue_ptr stream);
// the same reading a 16-bit copy of the weights, wtype GGML_TYPE_F16 or GGML_TYPE_BF16; false for other types
bool ggml_sycl_mv16_mat_vec2_epi_esimd(const void * a0, float * dst0, int64_t M0, int64_t lda0, int epi0,
                                       const float * bias0, const float * scale0, const void * a1, float * dst1,
                                       int64_t M1, int64_t lda1, int epi1, const float * bias1, const float * scale1,
                                       ggml_type wtype0, ggml_type wtype1, const float * b, int64_t K,
                                       dpct::queue_ptr stream);
bool ggml_sycl_mv16_mat_vec_epi_esimd(const void * a, ggml_type wtype, const float * b, float * dst, int64_t M, int64_t K,
                                      int64_t lda, int epi, const float * bias, const float * scale, dpct::queue_ptr stream);
bool ggml_sycl_mv16_mat_vec_esimd(const void * a, ggml_type wtype, const float * b, float * dst, int64_t M, int64_t K,
                                  int64_t lda, dpct::queue_ptr stream);

// a bf16 weight [K, M] (row stride lda elements) times one f32 activation column, summed in f32 (GGML_SYCL_BF16_MV):
// the dmmv path converts the activation to f16 and sums in half2 in a GGML_SYCL_F16 build. K % 32 == 0. False if not
// taken; nothing is launched then.
bool ggml_sycl_bf16_mat_vec_esimd(const void * a, const float * b, float * dst, int64_t M, int64_t K, int64_t lda,
                                  dpct::queue_ptr stream);

// the same for a bf16 or f16 (wtype) weight, widened in registers; f16 needs K % 128 == 0
bool ggml_sycl_w16_mat_vec_esimd(const void * a, ggml_type wtype, const float * b, float * dst, int64_t M, int64_t K,
                                 int64_t lda, dpct::queue_ptr stream);

// Fused dense-FFN mat-vec: writes glu(gate . y, up . y) for same-type reordered
// weights (Q2_K..Q6_K, Q8_0) and a single F32 activation column, using the ESIMD DMMV kernels.
// vx is the up weight, vgate the gate weight. Only defined when GGML_SYCL_DMMV_HAS_ESIMD;
// returns false if the type is unhandled.
bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op, float glu_limit,
    const void * vx, const void * vgate, const float * y,
    float * dst, int ncols, int nrows, dpct::queue_ptr stream);

#endif // GGML_SYCL_DMMV_HPP
