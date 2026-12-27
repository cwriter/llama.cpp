#ifndef GGML_SYCL_FUSED_GEMM_ESIMD_HPP
#define GGML_SYCL_FUSED_GEMM_ESIMD_HPP

#include "fused-gemm.hpp"

// The grouped (MUL_MAT_ID) dequant GEMM, written with ESIMD so the dequantized weights go from
// registers straight into the dpas A operand: no SLM, no barrier. Same inputs and outputs as the
// joint_matrix grouped kernel of the 8 x NW x 16 sub-group-NW combination of T (sycl::half or
// bfloat16): NW = 16 on Xe2 and Xe-HPC, 8 on Xe-HPG (Arc A, ARL-H). The schedule's tiles, B packed as
// [K/2][Npad][2] T, and dst through dst_rows. The weight is in the reorder (SoA) layout if
// `reordered`, else in the canonical block layout. Returns false when the shape is not covered.
template <typename T> inline constexpr bool ggml_sycl_grouped_gemm_esimd_has = false;
#define FG_HAS_ESIMD(name, block, ...) template <> inline constexpr bool ggml_sycl_grouped_gemm_esimd_has<block> = true;
GGML_SYCL_FG_ESIMD_TYPES(FG_HAS_ESIMD)
#undef FG_HAS_ESIMD

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char * src0_dd, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                                  const T * packed, float * dst, int M, int Npad, int K, bool tight,
                                  const ggml_sycl_gg_rows & dst_rows, bool reordered, int64_t n_tiles,
                                  dpct::queue_ptr stream);

// Dense dequant GEMM: MR x 64 tiles over the whole K or over K ranges summed with atomics
// (GGML_SYCL_DENSE_ESIMD_KRANGES), thread order grouped by row blocks so concurrent threads share weight rows in L2.
// B packed as [K/2][Npad][2] T, dst [N][M]. Xe2 / Xe-HPC only (2D block loads); false when the shape is not covered.
template <typename block_q_t> bool ggml_sycl_dense_gemm_esimd_supported(const char * weights, int M, int K, bool reordered);

template <typename block_q_t, typename T>
bool ggml_sycl_dense_gemm_esimd(const char * weights, const T * packed, float * dst, int M, int N, int Npad, int K,
                                bool reordered, dpct::queue_ptr stream);

// The paired gate/up GEMM of the fused MoE chain (fg_gate_up_pack_kernel's contract): silu(gate) * up
// written as T (f16 or bf16, the packed B type) into the down GEMM's packed B. _ok says whether it would run, without launching.
template <typename block_q_t>
bool ggml_sycl_gate_up_esimd_ok(const char * gate, const char * up, size_t expert_stride, const void * input,
                                const void * output, int F, int K, int Npad, bool reordered);
template <typename block_q_t, typename T>
bool ggml_sycl_gate_up_esimd(const char * gate, const char * up, size_t expert_stride, const ggml_sycl_gg_tile * tiles,
                             const T * input, T * output, int F, int K, int Npad, bool merged,
                             bool reordered, int64_t n_tiles, dpct::queue_ptr stream);

// int8 XMX grouped GEMM of the iq4 formats (GGML_SYCL_MMID_INT8, default 0): B is src1 quantized per 32 values
// of a column, [K/4][Npad] dwords of 4 int8 along k and [K/32][Npad] f32 scales. _ok says whether it takes the
// call (decide before packing B); the GEMM then launches.
// k values per B scale the int8 GEMM wants packed: 32 (GGML_SYCL_MMID_INT8=1) or 256 (=2, deferred rescale)
int ggml_sycl_grouped_gemm_int8_span();
// GGML_SYCL_MMID_INT8=3: the two-part split, B as two int8 planes and scales of d / 254; planes() is 2 then, else 1.
// A packed B interleaves them per k step (8 rows of each in turn); rows quantized per token keep the second plane
// right after the first. With bmap the grouped GEMM reads B from such rows (bq, bd hold xrows rows), else packed.
bool ggml_sycl_grouped_gemm_int8_split();
int  ggml_sycl_grouped_gemm_int8_planes();
bool ggml_sycl_grouped_gemm_int8_ok(ggml_type type, const char * src0_dd, size_t expert_stride, int M, int K,
                                    int Npad, bool reordered);
bool ggml_sycl_grouped_gemm_int8(ggml_type type, const char * src0_dd, size_t expert_stride,
                                 const ggml_sycl_gg_tile * tiles, const uint32_t * bq, const float * bd, float * dst,
                                 int M, int Npad, int K, bool tight, const ggml_sycl_gg_rows & dst_rows, bool reordered,
                                 int64_t n_tiles, dpct::queue_ptr stream, const mmid_row_mapping * bmap = nullptr,
                                 int64_t bne1 = 1, int64_t xrows = 0);

// The paired gate/up GEMM of the MoE chain on the int8 path: silu(gate) * up of F rows from the int8 B of
// ggml_sycl_grouped_gemm_int8, stored as the down GEMM's B: int8 ([F/4][Npad] dwords at out_q, [F/32][Npad] scales
// at out_d) or, with out_d null, f16 pairs [F/2][Npad][2] at out_q. False when not covered (nothing launched).
// bmap (required): B read straight from x quantized once per token (fg_q8_quantize_rows: bq, bd hold xrows rows),
// column n of the batch taking row (i1 % bne1) + i2 * bne1 of its route bmap[n]; no packed copy.
bool ggml_sycl_gate_up_int8(ggml_type type, const char * gate, const char * up, size_t expert_stride,
                            const ggml_sycl_gg_tile * tiles, const uint32_t * bq, const float * bd, void * out_q,
                            float * out_d, int F, int K, int Npad, bool merged, bool reordered, int64_t n_tiles,
                            dpct::queue_ptr stream, const mmid_row_mapping * bmap, int64_t bne1, int64_t xrows);

// GGML_SYCL_MMID_ESIMD: 1 (default) takes the ESIMD kernels above where they apply, 0 never does
bool ggml_sycl_grouped_gemm_esimd_enabled();

#endif // GGML_SYCL_FUSED_GEMM_ESIMD_HPP
