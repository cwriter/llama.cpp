#ifndef GGML_SYCL_MOE_TILED_HPP
#define GGML_SYCL_MOE_TILED_HPP

#include "common.hpp"

// The routed FFN gate/up -> SwiGLU -> down on one device-built schedule, tile_batch expert tiles at a time, so the
// [n_ff, n_expert_used, n_tokens] activations are never materialized. gate is null when up holds both (gate first).
// With red_dst/red_w the down GEMM adds red_w * row into red_dst ([n_embd, n_tokens], zeroed first) instead of
// writing down, else the rows of skipped slots (id == -1) are left to the caller.
// Xe2 / Xe-HPC only. Returns false before queuing work when the chain is not covered.
bool ggml_sycl_moe_tiled(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                         const ggml_tensor * glu, ggml_tensor * down, int tile_batch, ggml_tensor * red_dst,
                         const ggml_tensor * red_w);

#endif // GGML_SYCL_MOE_TILED_HPP
