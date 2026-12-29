# Merge of upstream master on 2026-10-27

Upstream `19ff817f` merged into `performance_uplift_mega_branch` (`7faa54ca`) as a merge commit, like the 2026-10-20 update: no history rewrite, no force push. The branch's own history (including the re-attached pre-rebase history of `bf1f0092`) is untouched.

Nothing below was compiled or run with oneAPI: the merge was done in a container without the SYCL toolchain. The CPU build and the CPU `test-backend-ops` compile were checked (see the end). The first step on a GPU machine is a SYCL build and `test-backend-ops -o MUL_MAT_ID`, `-o MUL_MAT`, `-o FLASH_ATTN_EXT`, `-o GET_ROWS`.

## How the conflicts were resolved

17 files conflicted (75 hunks). Rule of thumb: where the branch already had its own, evolved version of what upstream did, the branch's code was kept and upstream's fixes were ported into it; where upstream reworked code the branch had not touched, upstream's version was taken.

- **SYCL graph record/replay (#28725, `7377bada`).** The branch carried an earlier copy of this PR and extended it (per-node blocker log, sparse attention exemption, MoE consumer check, reorder gate, device-local check). The branch's graph code is kept. Taken from upstream: `can_use_mul_mat_vec_q()` now takes the device (#31014, the XMX batch check needs it), the configurable `GGML_SYCL_GRAPH_EVICTION_TIMEOUT`, and the one-time "enabling / disabling SYCL graphs" log.
- **Pinned upload staging and `set_tensor_2d` (#30358).** The branch replaced the slot staging with a growing ring (`stg.used`, `stg.cap`), which upstream's `set_tensor_2d` (written against `staging.next/events/submitted`) cannot use. A branch version was written: contiguous destination rows are packed into host batches of at most 64 MiB, each sent with one `set_tensor` call (which copies into the pinned ring before returning). Non-contiguous rows, reordered MoE owners, packed KQ masks and SoA KV fall back to one `set_tensor` per row, as the generic path does.
- **Reorder temp memory bound (#31062).** Upstream bounds every reorder's temporary to 32 MiB (`reorder_qw_planar`, chunked MoE reorders). Q8_0, IQ3_S and IQ3_XXS dense reorders now use upstream's `reorder_qw_planar` (same byte layout as before; the branch versions were cosmetic variants of the old code). The branch keeps its own Q6_K dense reorder and its own MoE reorder structure (one shared temporary for all chunks); both are chunked through `GGML_SYCL_MEM_SAVE_REORDER_CHUNK`, which is on by default, so every reorder stays within a small temporary either way.
- **XMX multi-column mat-vec (#29864, `d81d0d8f`).** Added next to the branch's ESIMD multi-column kernels. Dispatch order in `ggml_sycl_mul_mat`: the branch's ESIMD n-cols (Q8_0, Q6_K, 2..N columns) first, then DMMV, then MMVQ, where upstream's XMX kernel takes reordered Q2_K..Q6_K and Q8_0 batches. Upstream's code reads `optimized_feature.reorder`; on the branch that is `is_reordered()`, translated everywhere.
- **Fused GEMM on reordered weights (#30604 part).** The branch already did this with its own signature (reordered flag after `ldc`, base pointer check); the branch's `fused-gemm.cpp/.hpp` are kept as they were.
- **IQ3 crash fix (#30604, `493253fe`).** Upstream changed `dequantize_block_iq3_{s,xxs}_reorder()` to take the block index and a pre-offset `y`, so that GET_ROWS can read reordered IQ3 (tied embeddings). The branch's vectorized IQ3_S version was moved to that signature.
- **convert.cpp (#30740 merged fp16/fp32 switches, #30775 fast Q8_0 dequant).** Upstream's merged `ggml_get_dequant_sycl<dst_t>` is taken, with the branch's additions re-applied: reordered IQ4_NL and IQ4_XS dequant, the IQ4_NL work-group size, the wide f32->f16 conversion, `is_reordered()`. The branch keeps its own wide Q8_0 reordered dequant; upstream's `dequantize_block_q8_0_reorder_wide(..., sycl::id<1>)` overload is present but unused (see benchmark 3).
- **fattn-mkl (#30684, explicit dependencies instead of host waits).** The branch had already removed those waits its own way (online Q8, one-pass softmax, `GGML_SYCL_MKL_FA_DRAIN`), so the branch's file is kept as is.
- **fattn-sparse (#30812, memset not always ordered).** The branch's mask compaction kernel already replaced that memset.
- **fattn (#30286, K/V head-size mismatch).** Upstream's reshape is applied before the branch's packed-mask handling.
- **llama side.** `memory_breakdown()` uses upstream's `llama_memory_bufs` plus the branch's KV rotation buffers; the rotation code now reads `no_alloc` from `ctxs_bufs` (upstream moved it out of `hparams`, #31141). The branch's SoA `kv_size % 256` assert stays; upstream dropped `n_pad` (#31200) but still rounds `n_ctx` to 256. qwen4exp's MTP layer takes upstream's `hc_mix` struct (#31142) and keeps the branch's KV catch-up early return.
- **tests.** `test_mul_mat_id` keeps the branch's `amax` and `b_off` and gains upstream's `skip` as the last parameter. Upstream dropped `amax` (#30924), so its new and changed call sites were rewritten to the branch's argument order; taken unchanged they would have silently passed `m_v` as `amax`, and `init_mul_mat_id_tensors(ctx, n_mats, amax)` would have turned `amax = 1.0f` into `skip = true`.

## MUL_MAT_ID with id == -1 (#26631)

Upstream lets a MUL_MAT_ID id be -1 ("skip this slot, the dst row is 0"). No model emits it yet; only test-backend-ops (`skip=1` cases). State on the branch:

- Handled: the host-scheduled path (counting sort skips them, a kernel zeroes their dst rows; this is upstream's code, ported into `ggml_sycl_mul_mat_id_host_sched`), the plain and reordered MMVQ MoE kernels (zero their rows), the route-ordered MMVQ path and the device-scheduled grouped GEMM (both drop -1 routes; `ggml_sycl_mmid_zero_skipped()` zeroes the rows after the launch).
- **Not handled:** the ESIMD MoE kernels in `dmmv.cpp` (`ggml_sycl_mul_mat_vec_q_id_reorder_esimd` and the fused gate/up ones) index the weights with the id unchecked, so a -1 reads one expert slice before the tensor. The `skip=1` test cases for IQ4_NL / Q8_0 / IQ3_S at a few tokens can hit them. Fix before any model starts emitting -1: an `if (i02 < 0)` guard that writes zeros, per kernel.

## Benchmarks to run (merged vs `7faa54ca`)

1. **XMX takes Q2_K/Q3_K/Q4_K single-column decode.** Upstream turns DMMV off for one column when `ggml_sycl_xmx_min_cols(type) == 1` and the reordered weight can use the XMX kernel (BMG and LNL only), so reordered Q4_K decode now runs the XMX DPAS kernel instead of the branch's tuned path. Upstream measured it against its own kernels, not the branch's. Compare tg with `GGML_SYCL_ENABLE_XMX_ESIMD=0` and `=1` on a Q4_K model (and Q4_K_M MoE). Also short batches (spec decode / MTP verify, 2..16 columns), where XMX competes with the branch's MMVQ.
2. **XMX fused gate/up.** `ggml_sycl_mul_mat_glu_fused` now first tries upstream's XMX GLU kernel for same-type Q2_K..Q6_K/Q8_0 pairs up to `GGML_SYCL_XMX_GLU_MAX_COLS` (16) columns, ahead of the branch's reorder / ESIMD GLU paths. Same A/B with `GGML_SYCL_ENABLE_XMX_ESIMD=0`.
3. **Q8_0 reordered dequant.** The branch's wide kernel vs upstream's #30775 version (switch `dequantize_row_q8_0_sycl_reorder` to it to test). Prefill of a Q8_0 model.
4. **qwen4exp QSA graph (#30965, #31243, #30640).** Upstream builds the QSA selection without the kq_mask and added `GGML_OP_TOP_K_MASK`. SYCL does not implement that op, so llama keeps the non-fused path, but that path was itself rebuilt upstream. The branch's QSA fusions (`GGML_SYCL_FUSE_QSA_*`) match graph patterns and silently stop firing if the pattern changed. Check that the fusions still fire (`GGML_SYCL_CENSUS` or the fusion debug log) and compare pp/tg and compute buffer size on qwen4exp. A SYCL `TOP_K_MASK` kernel is the likely follow-up if the old fusions no longer apply.
5. **Graph replay.** `GGML_SYCL_ENABLE_GRAPH=1` still records (the graph code is the branch's); check the log for the new one-time "enabling SYCL graphs" line and that the replay count is unchanged.

## Checked here

- CPU build of everything, including `test-backend-ops` with the merged MUL_MAT_ID test changes.
- Every top-level function of `ggml-sycl.cpp`, `mmvq.cpp`, `getrows.cpp`, `fusion.cpp`, `common.hpp`, `fattn.cpp` that matches neither the branch nor upstream (that is, one git combined from both) was read; three such mixes were wrong and fixed (upstream's `needs_sync` check inside the branch's MoE shape gate, which would have sent 2..8-token MoE batches to the host path; its assert in the host path; a duplicated `can_use_mul_mat_q`).


# Rebase of performance_uplift_mega_branch onto upstream master

Upstream base: ggml-org/llama.cpp `8345f33` (2026-10-05). Old base: `ec7630a` (2026-10-01).

## Dropped commits

- Three revert pairs that cancel exactly (net diff is empty): `c93ee68`/`6d7c508`, `0af8233`/`efcd206`, `1d61ac5`/`5c6d45a`.

## Removed as obsolete

- The QSA indexer score fusion (`qsa-score.cpp`, `GGML_SYCL_FUSE_QSA_SCORE`): no model builds its chain any more, see item 1 below. Its own commit, so it is easy to revert.

## Conflicts resolved

Upstream overlaps the branch in five places; each was resolved by hand:


- `4a213f8` (Checkpoint +50% prefill, +8% decode) vs upstream `392ded6` (#29186, Q8_0 DMMV ESIMD and MMVQ wide load). Upstream holds the reviewed version of the same kernels. Took upstream's code and comments, including its odd-row fix in the Q8_0 ESIMD kernel (`base1 = has_row1 ? ... : base0`, the branch read one row past the end for an odd row count). Kept the branch-only `GGML_SYCL_ESIMD_Q8_0` switch, which later branch code uses. Dropped the branch's `GGML_SYCL_GG_TRACE` print in the Q8_0 ESIMD launcher (debug only).
- `43e1893` / `69edc1f` (layout descriptor, device policy split) vs upstream `c328acc` (#28985), which added `onednn_optimized_gemm` to the old `optimize_feature`. It is a per-device fact, so it moved to the branch's `device_opt_feature`.
- `20115fe`, `787ed62`, `3d0eeba`: flag lists in `ggml-sycl.cpp` that both sides extended. All flags kept, no duplicates: `GGML_SYCL_MMVQ_WIDE` (upstream), `GGML_SYCL_ESIMD_Q8_0`, `GGML_SYCL_MMID_SCHED`, `GGML_SYCL_WIDE_LOADS`, and the `GGML_SYCL_ESIMD_DEFAULT` default.
- `d32d3c0` (`get_max_alloc_size`) vs upstream `631109b` (#23671, `alloc_buffer_n` / `get_alloc_size_n`): both add slots to the buffer-type interface. All kept, see item 6.
- `db41691` (port of the QSA mask fusion to the k-pool graph): followed the commit and removed the gather, top-k, cast+add and cont+add fusion flags it removes.
- `606cfb6` (new): the graph test that predicts which library a node uses now applies upstream's oneDNN check too.

## Upstream changes that affect the branch

Each item says whether it changes behaviour on the branch, and whether it needs an A/B benchmark against the pre-rebase branch (`8e4fb21`) to know if upstream's version is better or worse. Nothing below was run on a GPU: the rebase was done in a container without oneAPI, so the SYCL backend was not compiled here (see "Not verified").

### 1. Indexer score now uses `ggml_lightning_indexer` (#29825) - BREAKS a branch fusion, BENCHMARK

- Upstream builds the qwen4exp indexer score with the new `GGML_OP_LIGHTNING_INDEXER` op and an f16 pool mask, instead of MUL_MAT -> RELU -> per-head ADD chain.
- The branch's QSA score fusion (`qsa-score.cpp`) matched that old chain. No model builds it any more (qwen4exp always uses the op; glm5-next's non-fused fallback builds a different chain). It is removed in `sycl : drop the QSA score fusion` (`40037fa`), together with `GGML_SYCL_FUSE_QSA_SCORE`. Part B of `SYCL-int8-xmx-plan.md` is marked obsolete.
- The op now runs on the existing SYCL kernel `lightning-indexer.cpp`. Two risks:
  - **CPU fallback.** `supports_op` requires the query head size to be `WARP_SIZE * 8` = 128 and the mask to be F16. If the model's `indexer_head_size` is not 128, the op silently runs on the CPU. Check once with `GGML_SCHED_DEBUG=2` (or the verbose scheduler log) that `LIGHTNING_INDEXER` nodes are on SYCL devices.
  - **Speed.** The SYCL kernel is a plain per-row loop with no XMX. The removed fusion used a oneDNN GEMM plus a tiled reduction. Upstream's version should use less memory (no per-head score is materialized; the agent notes recorded -463 MiB per card for the fusion, and paging on card 0 without it), but it may be slower.
- **Benchmark:** qwen4exp, three B60s, same command as the agent notes (131k context, pipeline mode, MTP): compute buffer MiB per card, pp32k and fill-to-100k, old branch vs rebased. If the rebased branch is slower, the next step is a faster SYCL lightning indexer (an XMX or int8 version), not reviving the old fusion.

### 2. QSA mask construction changed (#29824) - probably still fused, VERIFY

- Upstream builds the -inf rows and the zeros from fresh `[n, 1, 1, 1]` tensors (`FILL -> REPEAT -> RESHAPE`) instead of a scalar cast from the selection list.
- The branch's mask matcher (`qsa-mask.cpp`, `qsa_mask_chain_from_fa`) follows views to `REPEAT(FILL(-inf))` and checks element counts and row strides, all of which still hold for the new shapes. The seed-scalar absorption loop simply finds nothing to absorb now; the two FILL source leaves are tiny.
- **Verify** that the fusion fires: compute buffer per card should match the pre-rebase build (the notes recorded -334 MiB per card from this fusion). If the buffer grows by roughly that amount, the matcher no longer matches and needs adjusting.

### 3. oneDNN reference-kernel check (#28985) - merged, CHECK THE LOG

- Upstream probes oneDNN at startup and skips oneDNN matmul and SDPA when oneDNN would only use reference kernels. The check was moved into the branch's `device_opt_feature`, and the branch's graph test that predicts which library a node uses was updated to ask the same question (`606cfb6`).
- On B60 oneDNN should have optimized kernels, so nothing changes. **Check the startup log** for `oneDNN has no optimized matmul for device`. If it appears, every oneDNN path is now off on that device and prefill numbers will move; benchmark pp512/pp2048 in that case.

### 4. Your Q8_0 ESIMD and wide-load PR landed upstream (#29186) - merged, quick BENCHMARK

- Upstream's version replaced the branch checkpoint's copy of the same kernels (see "Conflicts resolved" above). Upstream also fixes an out-of-bounds read of row `n+1` for an odd row count.
- `GGML_SYCL_ESIMD_Q8_0` (branch only) is kept. `ggml_sycl_supports_reorder_esimd` now has a redundant `GGML_TYPE_Q8_0` case from upstream behind the branch's early return; harmless.
- **Benchmark:** tg128 on a Q8_0-heavy model, old vs rebased. Expect no change.

### 5. Large register file for D=512 flash-attention vec kernels (#29062) - merged, BENCHMARK if relevant

- Only affects head size 512 on the vec kernel (Gemma global layers). Merged without conflict. If a D=512 model is in use, run tg128 old vs rebased.

### 6. Buffer-type interface: `alloc_buffer_n` / `get_alloc_size_n` (#23671) - merged

- Upstream and the branch (`get_max_alloc_size`) both added slots to `ggml_backend_buffer_type_i`. All are kept, in the order `alloc_buffer`, `alloc_buffer_n`, ..., `get_alloc_size`, `get_alloc_size_n`, `get_max_alloc_size`, `is_host`, and every backend's initializer was checked to have all slots. SYCL uses the defaults for the two new upstream slots.
- Weights now go through the default `alloc_buffer_n`, which sizes tensors with `get_alloc_size`. The branch's compact KQ mask and flash-attention scratch report sizes through `get_alloc_size` / `get_max_alloc_size` for graph tensors only, so weight placement should not change. **Verify** the model buffer sizes in the load log against the pre-rebase build.

### 7. k-pool graph shape and reserve fixes (#29958, #29819) - merged, RUN the realloc check

- Upstream makes the qwen4exp/glm5-next graph shape independent of `cache_safe`, removes the `cache_safe` graph API, and fixes reserve sizing. The branch's k-pool commit (`keep the k-pool layout before a sequence edit`) touches a different part of the same file and merged cleanly; they are complementary.
- The branch also has several reserve-related commits for MTP (`reserve again when the h_nextn export changes`, `reserve the MTP draft prompt graph without outputs`, ...). **Run** the model with MTP under `GGML_SCHED_DEBUG_REALLOC=1` (decode, prompt cache restore, `seq_rm` after rejected drafts). An abort means a reserve interaction between the two sets of fixes.

### 8. Probabilistic draft acceptance for MTP (#27694) - merged, behaviour change for benchmarks

- Upstream adds probabilistic sampling for simple draft and MTP. It merged cleanly with the branch's MTP server changes (`run the MTP draft catch-up one prompt batch late`, ...).
- At temperature > 0 the acceptance rate can differ from earlier runs, so MTP tg numbers are not directly comparable with older measurements. **Benchmark** MTP decode at temperature 0 (unchanged behaviour) and at the usual sampling temperature, and record the acceptance rate.

### 9. Recurrent state gather (#29856) - merged, no action

- One `get_rows` now gathers all `n_rs` states. No SYCL fusion matches `GET_ROWS` on states, and the gated delta net fusions read the views, so nothing on the branch depends on the old shape.

### Upstream ideas worth porting (not breakage)

- `CUDA: fuse shared experts into MMVQ` (#29184): the same fusion would fit the SYCL MoE mat-vec on qwen4exp, which has a shared expert.
- `CUDA: use MMVF for thin f16/bf16 mul_mat at small batch size` (#29633).

## Not verified

- **The SYCL backend was not compiled.** The container has no oneAPI compiler. All SYCL conflict resolutions were reviewed by hand; the first build on the B60 machine may still show compile errors. The CPU build of the core library and tests is recorded below.
- No GPU test or benchmark was run. Items 1, 2, 7 and 8 above need a run before the rebased branch replaces the old one.

## Checked here

- CPU build (Release, no native) of `ggml`, `llama`, `llama-server`, `test-alloc`, `test-llama-archs`, `test-backend-ops`: builds. The only warnings are the existing missing `fusion_absorbs` initializers in the CPU and meta backends (also present before the rebase).
- `test-alloc`: all pass, including upstream's new `alloc_buffer_n` / `get_alloc_size_n` tests next to the branch's `get_max_alloc_size`.
- `test-llama-archs`: 133/133 pass, including qwen4exp and glm5-next with the branch's MTP and k-pool changes on top of upstream's.
- Every positional `ggml_backend_buffer_type_i` initializer in the tree has both new upstream slots and the branch's slot.
- `test-recurrent-state-rollback` needs a model file; not run.

# Master merge 2026-11-16 (origin/master ef6bc6f36)

A merge commit, not a rebase: mega keeps its history and gets upstream as of ef6bc6f36. The rule is unchanged: keep the branch's evolved code, port upstream fixes into it, take upstream where the branch did not touch, never revert upstream.

## SYCL conflicts resolved

- `fused-gemm.cpp`, `fused-gemm.hpp`, the MUL_MAT_ID dispatch in `ggml-sycl.cpp`: **kept mega's**. Upstream's device MoE scheduler (#30156) is the upstream version of a scheduler mega already has, with a different tile struct (`ggml_sycl_gg_tile` vs `ggml_sycl_grouped_gemm_tile`), mega's fused gate/up/down (`ggml_sycl_mmid_tiled_moe`), the multi-node mat-vec and the skipped-slot zeroing. Taking both would have defined the scheduler twice. Upstream's Q2_K and Q3_K gather bits (8192, 16384) were already in mega; mega adds Q5_0 (32768) and Q2_0 (65536). The docs row lists all four.
- `GGML_SYCL_MMID_SCHED`: mega's definition (full tuning bitmask) is kept and upstream's duplicate global, env read and log line dropped. The default is 1 (device schedule on) as on master, changed after the merge commit.
- MoE weight reorder (`reorder_qw`, `opt_for_reorder_id`): mega's per-chunk reorder and `ggml_sycl_mul_mat_id_reorders_type()` are kept. Upstream also reorders Q8_0 and Q3_K experts unconditionally; mega's MoE reorder mat-vec has no Q3_K kernel, so doing that here would hand reordered Q3_K weights to a mat-vec that reads AoS. Upstream's `reorder_qw_q3_k_moe`/`reorder_qw_q8_0_moe` are merged but unreferenced. Upstream's Q3_K 16-byte alignment guard is kept after mega's restorable-layout guard (inert until Q3_K is reordered). **Ported after the merge:** Q3_K experts are now reordered on mega too (chunked `reorder_qw_q3_k_moe`, restorable streams, reordered MoE mat-vec and GLU); upstream's per-expert `reorder_qw_q3_k_moe` is replaced by it.
- MUL_MAT precision (#31896): oneDNN gate is mega's `ggml_sycl_src1_f16_ok(dst)` plus upstream's `ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED`. Upstream removed `GGML_PREC_DEFAULT`; the one mega use (the dense ESIMD gate in `graph_optimize`) now uses `ggml_prec_get_acc()`.
- `common.cpp`: upstream's BMG VRAM accounting (#31285, `GGML_SYCL_BMG_VRAM_CHECK`) and mega's `ggml_sycl_vram_fits` (`GGML_SYCL_VRAM_MARGIN_MIB`) both run on every device allocation. The margin is now documented.
- `dequantize.hpp`: upstream's vectorized reorder dequant (#30976), with mega's q6_K fix (scale read as float, not half) applied to it. IQ3_S reorder dequant is upstream's.
- `dmmv.cpp`: upstream's cleanup (#31325), with mega's `optimized_feature.is_reordered()`.
- `element_wise.cpp`: upstream's clamp (#31784) replaces mega's flat clamp kernel; mega's typed `unary_gated_op_flat_kernel` stays.
- `mmvq.cpp`: upstream's type check at the top of the MoE mat-vec; mega's type macro for the reorder launches (it covers all of upstream's explicit cases except Q3_K, see above).
- `fattn.cpp`: both mega's stage-cap/compact-mask gates and upstream's `ggml_sycl_flash_attn_ext_onednn_failed(device)` fallback (#30761).
- `fattn-onednn.cpp`, `fattn-mkl.cpp`: mega's (KV SoA reads); upstream's #30761 descriptor fix was already in mega.
- `CMakeLists.txt`: both `GGML_SYCL_XMX_EMULATION` and upstream's `GGML_SYCL_SUPPORT_XMX`; mega's AOT backend string (large-GRF mode) with upstream's status message. `common.hpp`'s mmvq XMX guard requires `GGML_SYCL_SUPPORT_XMX` and mega's `GGML_SYCL_MMVQ_XMX_AOT`.

## llama-side conflicts resolved

- **MTP device rows (#31927) vs the late draft catch-up (9f4f49f17).** Upstream keeps the target's hidden rows on the device (`dev_rows`, on by default for qwen4exp MTP). The next target decode overwrites them, so the branch's late catch-up, which reads them one batch later, cannot run with them. `can_process_prev()` is now `!dev_rows && !is_mem_shared`: **the late catch-up (pp32k 799 -> 1133) is off by default after the merge.** `LLAMA_SPEC_MTP_DEV_ROWS=0` keeps host rows and restores it. **BENCHMARK** MTP pp32k and decode both ways, then choose the default.
- KV rotation: upstream's `init_rotation`/`attn_rot_bufs` and per-layer `self_k_rot[il]`. One matrix per buffer type, named `cache_*k_rot` (no `_l<il>`), so the tensor-split regex in llama-model.cpp still matches. The branch's `ctxs_bufs_rot` and `get_k_rot()` getters are gone.
- Masks: upstream's `llm_attn_mask` rework; the branch's `ggml_set_binary_mask` is ported onto every new mask (kq, attn, kv_rows, no-cache, cross) and into the factored `build_top_k_mask` (now also for kimi-k31 and deepseek41). **VERIFY** the SYCL compact-mask path on the kv_rows mask (#29510), whose layout is new.
- qwen4exp: the MTP KV catch-up early return and late `inp_out_ids` are kept; `build_layer_kv` uses upstream's `build_rope(..., il)` (`sections` removed from models.h).
- llama-context: seam mode plus upstream's scheduler reuse (`sched_params_cur`); upstream's graph-result reuse in `sched_reserve` plus `stagger.clear()`; stagger slots own their `gf_res_prev`. `set_warmup` dropped (pruned upstream). `llama_io_write_host` uses the branch's async per-tensor reads when backends are given and upstream's `ggml_backend_tensor_get_n` otherwise.
- ggml-backend: the branch's `hv_tensor_user`, packed inputs and SEND/RECV, plus upstream's `hv_tensor_requires_copy` and `ggml_backend_sched_prefetch_inputs` (skipping packed inputs and SEND/RECV packages). Inputs of non-COMPUTE nodes are no longer copied: the branch's narrowing and seam nodes depend on the COMPUTE flag. **RUN** `GGML_SCHED_DEBUG_REALLOC=1` and the concurrent-prefill A/B.
- `GGML_OP_COUNT == 101` (SEND/RECV added, 3 ops pruned upstream).
- test-backend-ops: `MUL_MAT_VEC_FUSION` is now `MUL_MAT_FUSION`, so update `-o` filters. Upstream's 11-argument `test_mul_mat_id(...)` from #30156 is rewritten to the branch's argument order (it would otherwise have silently passed `65` as a float scale).
- server: upstream's `get_reuse()` checkpoint search and generic checkpoint buffers; the branch's `sync_if_pending` at checkpoint erasure and `llama_synchronize` before saving checkpoints.
- Auto-merged, **not audited against SYCL fusions**: #31443 (conv state tail without cont), #31660 (MTP conv snapshots in one set_rows), #29510 (flash_attn_ext_rows), #32078 (non-fused GDN removed). Check that the QSA/GDN fusions still fire (fusion census before/after).

## Auto-merged upstream SYCL code removed or adapted (found by the first SYCL compile)

- Upstream's device-schedule block inside the MUL_MAT_ID host-schedule path, its `ggml_sycl_mul_mat_id_device_sched_eligible`/`needs_sync`/`mul_mat_id_reorders_src0`, and its copies of `ggml_sycl_mul_mat_vec_q_id_supports_type`/`_reorder_supports_type`: removed. Mega's device path runs before the host path and has its own versions.
- `check_graph_compatibility`: upstream's device-local check and pre-record MoE reorder duplicated mega's scan and were removed. Upstream's OUT_PROD/CONV_3D/SOLVE_TRI rule is kept, but counted as a blocker in mega's style instead of returning early.
- **`supports_op` MUL_MAT with an F32/BF16 src1 request: upstream's refusal removed.** Mega serves those requests (`ggml_sycl_src1_prec`, `GGML_SYCL_DYNAMIC_REQUIRED_PRECISION`). Keeping the refusal would have sent those matmuls to the CPU.
- FLASH_ATTN_EXT with row lists (`src[5]`, #29510) stays unsupported on SYCL. llama probes it (`fused_kv_rows`), so SYCL runs the plain mask path.
- `rope-pair.hpp`: passes `ggml_rope_get_truncate(rope)` to `ggml_rope_yarn_corr_dims` (YaRN truncation, #30802/#30206).
- `common.hpp`: the host tile vector keeps mega's `ggml_sycl_gg_tile` type.
- **`fattn-mkl.cpp`, silent mix (found by test-backend-ops):** upstream's #30761 adds a per-batch KV offset `ib * nb[3]` inside `mkl_fa_dequant_chunk`. Mega already moves `K_desc.data`/`V_desc.data` to batch `ib`'s stream in the caller, and only when `K->ne[3] > 1`. The auto-merge applied both offsets: double offset for batched KV, and a whole-tensor overrun for broadcast KV (`ne[3] == 1`, `nb > 1`). The result was a segfault in the dequant memcpy, or NaNs when the overrun stayed in mapped memory (`FLASH_ATTN_EXT ... type_K=q8_0, kv_view=1, n_kv_max=2304`). Upstream's offset is removed; mega's descriptor offset covers its case.
- **DPAS FA for quantized KV (#31125) vs the sparse FA gather:** mega's sparse path gathers `n_kv_max` rows into pool buffers and re-dispatches over all `n_kv_g` rows, but zeroed only up to `GGML_PAD(count, 256)`. The older kernels tolerated the stale tail. Upstream's DPAS kernel computes masked cells (`s + -inf`, `0 * V`), so a stale q8_0 scale decoding to NaN poisoned the output (9 FA failures, q8_0/q4_0 with `n_kv_max`). All rows past the count are now zeroed. FLASH_ATTN_EXT: 4397/4397 twice.
- **Conv window fusion vs #31443:** upstream copies the conv state tail from the strided view directly (no `cont`). Mega's `ggml_sycl_match_conv_window` required `view -> cont -> cpy` and stopped firing: every GDN layer ran concat + ssm_conv + cpy again, +25 launches and ~105 us per token per card (-1.5% decode). The matcher now accepts both shapes and records each slot's tail view (`tail[]`, `cont[]` may be null).
- Follow-up: one new `ggml_sycl_kq_mask_to_f16` per token per card (2.4 us) since the merge: some reader of the packed mask is no longer taught. Small; not investigated.

# Master merge 2026-12-22 (origin/master 06a0bf671)

Merged into `performance_uplift_mega_branch` (`062f4811e`) as a merge commit, like every update since October: no history rewrite. Backup ref: `backup/mega-before-master-merge-20261222`. 38 files conflicted.

## Kept from mega, upstream's version not taken

Upstream merged several SYCL PRs whose mega versions are further along. Mega's files are kept whole:

- `grouped-gemm-core.hpp`, `fused-gemm*.{cpp,hpp}` (#32733; replaced by upstream's on 2026-12-29, see the end): mega's ESIMD grouped GEMM has the int8 GEMMs, every weight format and the 8-TU split. Upstream's `fused-gemm-esimd-xe2.cpp` (#34190, one device image per dpas width, built by including `fused-gemm-esimd.cpp` with `GGML_SYCL_GROUPED_GEMM_ESIMD_NW=16`) is deleted: it would compile mega's file a second time (duplicate symbols), and mega builds AOT per architecture. Upstream's `layout.hpp` (a `ggml_sycl_layout` template) is not on mega; mega's `common.hpp` has a `struct ggml_sycl_layout` of the same name.
- `lightning-indexer.cpp` (#31313 rework not taken). Upstream's `GGML_SYCL_LIGHTNING_INDEXER` (default 0) and `_XMX_TYPES`/`_XMX_SHAPES` globals, env reads and log lines came in auto-merged and redefined mega's `g_ggml_sycl_lightning_indexer` (default 2); upstream's copies are removed. Benchmark upstream's LI against mega's before the next merge.
- `mmvq.cpp`/`mmvq.hpp` (#33903): mega's MoE mat-vec. Note the stride argument order differs from upstream's (mega: dst_row, src1_row, ids_token, dst_token, src1_token, route_order).
- `topk-radix.cpp`.

## Ported into mega's code

- Indexed flash-attention bias (#34061, `src[6]` bias, `src[7]` bias_idxs): into mega's tile kernel (`bias_indexed` template flag, `fattn_bias_indexed` passed through `launch_fattn`). Bias with K/V row lists, or a non-indexed bias, is refused; the MKL, oneDNN and sparse paths refuse indexed bias.
- `GGML_SYCL_VRAM_CHECK` (upstream's rename, BMG and PVC) is read first, `GGML_SYCL_BMG_VRAM_CHECK` still works.
- `ggml_internal_top_k_rows` on SYCL (#34569): dispatch and supports_op added next to mega's TOP_K_MASK; `SYCL_TOP_K_MASK_BLOCK_SIZE` restored for its kernels.
- Scheduler: upstream now grows the scheduler in place (`ggml_backend_sched_set_graph_size`, #34398). Mega's per-node arrays (`hv_tensor_user`, `hv_copies_used`, `fusion_absorbed`) are reallocated there too.
- ggml-alloc: mega's plan cache sits next to upstream's shared buffer pool (#34202); the free path frees both.
- qwen4exp: upstream's model-owned `create_memory`/`get_memory_layers` (#35070) carry mega's MTP indexer filter (an index pool only when the nextn layers use QSA); the kpool input keeps mega's `check_reuse`. `n_embd_out` became `n_embd_nextn` (#34462) in mega's nextn buffer.
- qwen4exp `build_attn_qsa`: #34174 (`--kv-offload-dir`) expands the QSA selection before the K/V store so the store and the CPU row gather share one split. That put the indexer chain between the K rotation and the K-cache SET_ROWS and unhooked the SYCL norm+rope+rotation+q8_0 store fusion (one extra dispatch per QSA layer, decode and prefill; found by the fusion census). The early expand now runs only with `kv_offload_dir` set.
- QSA attention through K/V row lists: the probe for it used to fail on SYCL because `ggml_internal_top_k_rows` ran on the CPU (device mismatch); upstream's SYCL top_k_rows (#34569) makes it pass, so every QSA ubatch took the row lists. The row-list DPAS FA kernel costs 8.7 ms per prefill attention against ~1 ms for the masked kernels (unitrace, pp2048: +1040 ms device time, pp2048 3140 vs 4226 t/s). `sel_group` now gives prompts the n_kv-wide mask again (`LLAMA_QSA_PROMPT_ROWS=1` restores the lists); decode keeps the per-token lists. Prefill device time is back to parity (7207 vs 7206 ms). Open: a row-list prefill kernel that beats the mask path, then drop this.
- #35118 drops the gate `cont` and reshapes the attention output per head: the gate MUL still fuses (the census shows it unnamed after the reshape).
- KV cache: mega's shared rotation matrices (one per buffer type) with upstream's buffer-type choice.
- SSM_CONV: upstream's BF16 result type (#34215) and mega's mixed sx/weight types; CPU supports any float pair, the result is sx's type or F32.

## Tests (upstream split test-backend-ops.cpp into tests/test-backend-ops/, #35075)

Mega's changes were merged into the last unsplit upstream file first, then moved into the split files hunk by hunk, by context, and checked struct by struct against upstream's split. Things found on the way:

- Earlier merges had silently dropped upstream test code on mega: `test_ssm_conv_concat_fusion` (struct and cases), the BF16-src1 MUL_MAT/MUL_MAT_ID cases (#32533), and the `scale_storage`/`scale_gran == 3` init of `test_mul_mat_id`. All restored.
- `test_mul_mat_fusion` takes upstream's (post-split) version; mega's copy carried stale lane-scale code that upstream had since replaced. Mega keeps only `perf_whole_graph()`.
- `init_mul_mat_id_tensors(ctx, n_mats, skip)` keeps upstream's signature; mega's `amax` variant is `init_mul_mat_id_tensors_amax`. A middle `amax` parameter silently turned upstream's `skip` into `amax` before (see the 10-27 notes); `test_mul_mat_id`'s constructor still has mega's `amax`/`b_off` in the middle, and every upstream call site with more than 8 arguments was rewritten (`1.0f, m_v, 0, ...`). Check new upstream call sites at every merge.
- Constructor drift handled the same way: `test_argmax` (mega `ties` before upstream `non_cont`), `test_lightning_indexer` (`pool, fill` before upstream `pad`), `test_gated_delta_net` (mega `K, gather, rms_l2, out_norm` before upstream `type_qkv`), `test_ssm_conv[_bias_silu]` (upstream's BF16 cases pass F32 weights explicitly).
- Every case is registered from the file of its group (`--check-groups` passes, 36906 cases). Mega-only fused tests whose cases sit in loops with the plain op's cases (matmul siblings/stream/gate view/q8 rows/fusion guard/reused weight, fill consumers, ssm_conv window, indexer gather) stay next to them with a `group()` override; so do `test_gated_delta_net` and `test_lightning_indexer`, whose mega cases (gather/norms, fill) run the whole graph. `test_dsv4_hc_pre_up` derives from `test_dsv4_hc` and stays in other.cpp with an override. F16/BF16 and MTP top_k cases moved to other.cpp. `GGML_OP_COUNT` is 103 with mega's SEND/RECV.
- Upstream added test cases (for other backends) that SYCL claimed and aborted on, master too: non-contiguous CROSS_ENTROPY_LOSS(_BACK) (#34591, kernel asserts contiguity) and BF16-result IM2COL (#34283, kernel writes F16/F32). supports_op now says what the kernels do; both fixes belong upstream.
- Per-op suite (`-o <op>` per process, f8_e4m3 filtered), merged vs the pre-merge build: no new failures. ADD (base aborted on add_cast), SIGMOID, HARDSIGMOID and GROUP_NORM now pass from upstream fixes. Still failing on both: LEAKY_RELU v=1 (plus a new bf16 v=0 case at 1.29e-7 vs 1e-7), MUL_MAT_PREC_SRC1_*, PAD_REFLECT_1D, TIMESTEP_EMBEDDING, XIELU.
- Auto-merged code that did not compile: `build_qsa_mask` (upstream split mega's QSA selection into `build_qsa_sel` + `build_qsa_mask`) used mega's `n_list` local, which is `n_pool` there; `common_params` got upstream's `moe_cache_*` fields twice.

## Fork commits merged on top (fork/performance_uplift_mega_branch 1f98e3243)

The master merge was made on local mega `062f4811e` (feef5ee30 + 19 unpushed commits); the fork meanwhile got 4 commits on
feef5ee30. Merged after the master merge:

- `e29b9aaf0` moves the ESIMD dequant decoders from `fused-gemm-esimd.cpp` into `gemm-decode-esimd.hpp`, built from the
  feef5ee30 decoders. Mega's decoder changes since (IQ4 bit logic via `iq4nl-bits.hpp`, the int8 decoders, the paired
  formats) were applied to the header hunk by hunk; checked struct by struct (every format equals mega's, or the fork's
  where only the fork changed it). The fork folded q4_0/q4_1/q5_0/q5_1 into `gg_esimd_nibble<MR, HI, MIN>`; mega's q5_0
  int8 decoder lives there with `int8 = HI && !MIN`, so only q5_0 has the int8 path, as before.
- `5edc61eb6` XMX prefill FA (`GGML_SYCL_FA_XMX`, default on) next to mega's DPAS kernel: DPAS still takes K/V row lists
  and its opt-in prefill (`GGML_SYCL_FA_DPAS=2`) first. The XMX kernel now refuses row lists (`src[5]`) and the
  attention bias, which came with the master merge after it was written.
- `e083e01cd` packs masks by `GGML_TENSOR_FLAG_BINARY_MASK` instead of by name; upstream and mega flag every mask the
  models build (llama-graph, clef, qwen4exp pool mask). Its test changes were ported into the split test files.
- `1f98e3243` backports Glimmer 1.5 (#35153, #35170, #35195), all already in the master merged here: upstream's files kept.

# Master merge 2026-12-26 (origin/master 9835ebd03)

Merged into mega `4c5a550f1`. Conflicts: `common.hpp`, `concat.cpp`, the `fattn-*` files, `fused-gemm*`, `ggml-sycl.cpp`, `llama-context.cpp`, and `attention.cpp` and `gemm.cpp` of test-backend-ops. The SYCL side of upstream here is #32486 (F16 K/V and tiled Q8_0 in the DPAS attention), #32750 (dense dequant GEMM), #33487 (K/V row lists), #35073 (Panther Lake, Wildcat Lake), #35122, #35253, #35255, #35355 and #35708.

- The buffer reset hook that #35122 removes stays, mega still uses it.
- `glm-dsa.cpp` did not compile after the auto-merge: its memory constructor call lacked mega's SWA cache types (#35154).
- No test struct of either side was lost (checked by name).

## Old bugs of mega found on the way

- Weight scales (`ggml_get_src_scale`) are applied in `compute_forward` only, so a fusion that takes a mat-mul has to decline when there is one. The multi mat-vec, sibling, GLU, epilogue, q8 rows, f32 run, tiled MoE and MoE down + reduce fusions did not. 58 cases of MUL_MAT_FUSION, 0 with `GGML_SYCL_ENABLE_FUSION=0`.
- MUL_MAT_ID_REUSED_WEIGHT fails since 93637a459, when test-backend-ops began to put weights in the reorder buffer: the test ran a DUP of a weight view there, which supports_op refuses. The test asks supports_op now.

## Old bugs of upstream shown by new tests

- POOL_1D and POOL_2D claimed F16 inputs and aborted. supports_op takes F32 only; #35919 adds F16.
- oneDNN computes wrong 16-bit products if a matrix starts at an address that is not a multiple of 4 (BF16 batches with an odd number of values). `DnnlGemmWrapper::is_aligned` sends these to the other paths.

## Still failing, before the merge too

LEAKY_RELU, XIELU, TIMESTEP_EMBEDDING, PAD_REFLECT_1D (master too), MUL_MAT_BRANCHES (SIN ignores the row stride of a view, master too), MUL_MAT_PREC_SRC1_F32/BF16 (one NaN case each), GATED_DELTA_NET_CACHE_FUSION and GDN_PROLOGUE (one case each just above the limit).

## Measured

The merged tree before the fixes above. Qwen4-35B-A3B UD-Q4_K_XL on two B60s, `-lm none`, pp4096 / tg128 in t/s: master 1961 / 54.8, merged mega 3639 / 75.4. Perplexity over 6 chunks of 4096: master 3.128, mega 3.148 (+-0.063).

## Not verified

The fixes above on the GPU, speed and compute buffers against `4c5a550f1`, an image request, a longer perplexity run.

# pr/sycl-moe-decode-esimd (d6ecbf228) merged 2026-12-27

One-token MoE mat-vec kernels for all weight types (`moe-mv-esimd.cpp`). Differences to the PR branch:

- Mega's own one-token kernels in `dmmv.cpp` run first, these take what they decline: `GGML_SYCL_MOE_MV` 1 (default), 2 runs these first, 0 turns them off.
- Mega reorders weights at load, so the kernels only look at the layout flag. IQ4_XS keeps d, scales_h and scales_l in three streams here, in one on master: the decoder in `moe-mv-esimd.cpp` differs. All other reordered types have the same streams.
- Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL experts may be reordered here. The kernels read only their canonical blocks and decline then.
- `GGML_SYCL_MOE_MV=2` is not the default: with the production config of Flash-Next (three B60s) decode is the same as with 1 and as before the merge (52.4 / 52.3 / 52.5 t/s at 2k for before / 1 / 2, 51.1 / 51.4 / 51.3 at 16k). Mega's kernels already cover the types of that model.

## Image requests hung after the master merge

The master merge makes mtmd copy the image embeddings from the projector's card to a device buffer on the first model card (one per batch, 40 MiB at 4096 tokens), before it went through the host. That is the first user of the asynchronous Level Zero copy in `dev2dev_memcpy` (`GGML_SYCL_ASYNC_COPY` bit 1 with `GGML_SYCL_DEV2DEV_MEMCPY=1`), which waited for an event that no copy had signalled yet on its first use. That route is removed, the Level Zero copy is always synchronous.

# Grouped GEMM switched to upstream's (2026-12-29)

`fused-gemm*.{cpp,hpp}`, `grouped-gemm-core.hpp`, `layout.hpp` and `xmx-compat.hpp` are upstream's files. What mega still changes in them:

- `layout.hpp`: IQ4_XS keeps d, scales_h and scales_l in three streams, as mega's mat-vec kernels read them.
- `fused-gemm.cpp`: Q4_0, Q4_1, Q5_0 and Q5_1 are also read reordered.
- `ggml_sycl_grouped_gemm_rows::w`: the weighted sum of the tiled chain, in the ESIMD kernel only.
- `GGML_SYCL_GROUPED_GEMM_DECODERS_ONLY`: `moe-tiled.cpp` and `fattn-xmx.cpp` include `fused-gemm-esimd.cpp` for its weight decoders.

The tiled gate/up/SwiGLU/down chain lives in `moe-tiled.cpp` (ESIMD, Xe2 / Xe-HPC only) and the small split-K F32 GEMM in `small-gemm.cpp`. The int8 modes (`GGML_SYCL_MMID_INT8`), the joint_matrix gate/up pair and the schedule verify/tuning bits are gone.
