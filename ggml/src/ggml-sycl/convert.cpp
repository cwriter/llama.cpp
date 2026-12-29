#include "convert.hpp"
#include "dense-mv.hpp"
#include "dequantize.hpp"
#include "presets.hpp"

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k,
                             const sycl::nd_item<3> &item_ct1) {
    const int64_t i = 2 * (item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                       item_ct1.get_local_id(2));

    if (i >= k) {
        return;
    }

    const int64_t ib = i/qk; // block index
    const int64_t iqs = (i%qk)/qr; // quant index
    const int64_t iybs = i - i%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2 v;
    dequantize_kernel(vx, ib, iqs, v);

    y[iybs + iqs + 0] = v.x();
    y[iybs + iqs + y_offset] = v.y();
}

// kernel-lint: allow narrow dequantize_block(_nc)?_sycl<  # a lane expands two values of a packed block of 18 to 34 bytes, 2-byte aligned
template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_sycl(const void *__restrict__ vx,
                                  dst_t *__restrict__ y, const int64_t k,
                                  dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + 2*SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2*SYCL_DEQUANTIZE_BLOCK_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});
        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(1, 1, num_blocks) *
                    sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block<qk, qr, dequantize_kernel>(vx, y, k, item_ct1);
            });
    }
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q2_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#endif
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q3_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_0(vx, y, nb32, item_ct1);
                             });
    }
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // k % QK4_0 == 0 gives whole 32-element blocks, so the k/8 launch covers every row exactly.
    GGML_ASSERT(k % QK4_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_q4_0_reorder_wide(vx, y, k, idx);
        });
}

// kernel-lint: allow narrow dequantize_row_q8_0_sycl_reorder_impl<false  # fallback for tensors or buffers that are not 16-byte aligned
template <bool WIDE, typename dst_t>
static void dequantize_row_q8_0_sycl_reorder_impl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // one block per work item; a single sub group per work group left the memory pipe
    // mostly idle, so dispatch several sub groups instead
    constexpr int wg_size = 256;
    const int64_t n_blocks = (k + QK8_0 - 1) / QK8_0;
    const int64_t n_wg     = (n_blocks + wg_size - 1) / wg_size;
    GGML_ASSERT(k % QK8_0 == 0);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_wg) *
        sycl::range<3>(1, 1, wg_size),
        sycl::range<3>(1, 1, wg_size)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]]{
            if constexpr (WIDE) {
                dequantize_block_q8_0_reorder_wide(vx, y, k, item_ct1);
            } else {
                dequantize_block_q8_0_reorder(vx, y, k, item_ct1);
            }
        });
}

template <typename dst_t>
static void dequantize_row_q8_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    // the quant stream starts at vx and the blocks are 32 B, so vx and y decide the alignment
    if ((g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_CONVERT) && ((uintptr_t) vx | (uintptr_t) y) % 16 == 0) {
        dequantize_row_q8_0_sycl_reorder_impl<true>(vx, y, k, stream);
    } else {
        dequantize_row_q8_0_sycl_reorder_impl<false>(vx, y, k, stream);
    }
}

template <typename dst_t>
static void dequantize_row_q4_1_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_1(vx, y, nb32, item_ct1);
                             });
    }
}


// kernel-lint: allow narrow dequantize_row_[a-z0-9_K]+_sycl<  # a lane expands 1 to 8 values: scales and f16 factors of a super-block of 84 to 292 bytes or an 18-byte block, 2-byte aligned, and per-byte table lookups
template <typename dst_t>
static void dequantize_row_q4_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q4_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q4_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    const size_t  local_size  = 32;
    const size_t  global_size = nb * local_size;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                         [=](sycl::nd_item<1> item_ct1) {
                             dequantize_block_q4_K_reorder(vx, y + item_ct1.get_group(0) * QK_K, item_ct1.get_group(0), get_pointer(scale_local_acc), item_ct1, nb);
                         });
    });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q5_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(K_SCALE_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block_q5_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), get_pointer(scale_local_acc), item_ct1, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) { dequantize_block_q6_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq1_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_s(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq1_m_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_m(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xxs(
                                     vx, y, item_ct1, iq2xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xs(
                                     vx, y, item_ct1, iq2xs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                      dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_s(vx, y, item_ct1);
                             });
        });
    }
}


template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_xxs(
                                     vx, y, item_ct1, iq3xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                                dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_xxs_reorder(
                vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb,
                iq3xxs_grid, ksigns_iq2xs, kmask_iq2xs);
        });
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_s(
                                     vx, y, item_ct1, kmask_iq2xs, iq3s_grid);
                             });
        });
    }
}

// kernel-lint: allow narrow dequantize_row_(iq4_nl|iq4_xs|mxfp4)_sycl_reorder<  # the quants are dword loads; left are the per-nibble value table lookups and the f16 factor
template <typename dst_t>
static void dequantize_row_iq4_nl_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                               dpct::queue_ptr stream) {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    int constexpr WARP_K = WARP_SIZE * QK4_NL;
    const int n_warp = (k + WARP_K - 1) / WARP_K;
    GGML_ASSERT(k % 2 == 0);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_warp) *
        sycl::range<3>(1, 1, WARP_SIZE),
        sycl::range<3>(1, 1, WARP_SIZE)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]]{
            dequantize_block_iq4_nl_reorder(vx, y, k, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_q5_0_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK5_0 == 0);
    const int64_t n_wg = ceil_div(k / QK5_0, (int64_t) WARP_SIZE);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_wg * WARP_SIZE), sycl::range<3>(1, 1, WARP_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) { dequantize_block_q5_0_reorder(vx, y, k, item_ct1); });
}

template <typename Block, typename dst_t>
static void dequantize_row_q45_1_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK4_1 == 0);
    const int64_t n_wg = ceil_div(k / QK4_1, (int64_t) WARP_SIZE);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_wg * WARP_SIZE), sycl::range<3>(1, 1, WARP_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) { dequantize_block_q45_1_reorder<Block>(vx, y, k, item_ct1); });
}

// kernel-lint: allow narrow dequantize_row_(iq2_s|iq2_xs|iq3_s|q3_K|q45_1)_sycl_reorder<  # bit-packed scales and f16 factors from separate streams, one byte each per lane, and data dependent sign and grid lookups
template <typename dst_t>
static void dequantize_row_iq2_xs_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_K == 0);
    const int64_t n_wg = ceil_div(k / QK_K * (QK_K / 32), (int64_t) WARP_SIZE);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_wg * WARP_SIZE), sycl::range<3>(1, 1, WARP_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) { dequantize_block_iq2_xs_reorder(vx, y, k, item_ct1); });
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_K == 0);
    const int64_t n_wg = ceil_div(k / QK_K * (QK_K / 32), (int64_t) WARP_SIZE);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_wg * WARP_SIZE), sycl::range<3>(1, 1, WARP_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) { dequantize_block_iq2_s_reorder(vx, y, k, item_ct1); });
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                              dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_s_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2),
                                           item_ct1, nb, kmask_iq2xs, iq3s_grid);
        });
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
#if QK_K == 64
    dequantize_row_iq4_nl_sycl(vx, y, k, stream);
#else
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_xs(vx, y, item_ct1);
                      });
            });
      }
#endif
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl_reorder(const void * vx, dst_t * y, int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb * 32), sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> item) {
                dequantize_block_iq4_xs_reorder(vx, y, item, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_iq4_nl_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, iq4_nl_wg_size()),
                                        sycl::range<3>(1, 1, iq4_nl_wg_size())),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_nl(vx, y, item_ct1);
                      });
            });
      }
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_mxfp4(vx, y, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // Each 32-element block holds QK_MXFP4/2 = 16 qs bytes = 4 items, so the
    // k/8 launch covers the row exactly (k % QK_MXFP4 == 0 asserted).
    GGML_ASSERT(k % QK_MXFP4 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_mxfp4_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_nvfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            dequantize_block_nvfp4(vx, y, k);
        });
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i00 = 2 * (int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2));

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

    const int64_t ib = ibx0 + i00/qk; // block index
    const int64_t iqs = (i00%qk)/qr; // quant index
    const int64_t iybs = i00 - i00%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    #ifdef GGML_SYCL_F16
        sycl::half2 v;
    #else
        sycl::float2 v;
    #endif

    dequantize_kernel(vx, ib, iqs, v);

    const int64_t iy0 = ((i03*ne02 + i02)*ne01 + i01)*ne00 + iybs + iqs;
    y[iy0 + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iy0 + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc_sycl(const void *    vx,
                                  dst_t *         y,
                                  const int64_t   ne00,
                                  const int64_t   ne01,
                                  const int64_t   ne02,
                                  const int64_t   ne03,
                                  const int64_t   s01,
                                  const int64_t   s02,
                                  const int64_t   s03,
                                  dpct::queue_ptr stream) {
    const dpct::dim3 num_blocks((ne00 + 2 * SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2 * SYCL_DEQUANTIZE_BLOCK_SIZE), ne01,
                                ne02 * ne03);
    stream->parallel_for(sycl::nd_range<3>(num_blocks * sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) {
                             GGML_UNUSED(item_ct1);
                             dequantize_block_nc<qk, qr, dequantize_kernel>(vx, y, ne00, ne01, ne02, s01, s02, s03);
                         });
}
template <typename src_t, typename dst_t>
static void convert_unary_nc(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
                          const sycl::uint3 ne02_fd, const sycl::nd_item<3> & item_ct1) {

    const int64_t work_group_size = item_ct1.get_local_range(2);
    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);

    const sycl::uint2 i32 = fast_div_modulo((uint32_t) item_ct1.get_group(0), ne02_fd);
    const int64_t     i01 = item_ct1.get_group(1);
    const int64_t     i02 = i32.y();
    const int64_t     i03 = i32.x();

    // make each work-item deal with more elements since sycl global range can not exceed max int
    const src_t * x = static_cast<const src_t *>(vx);
    const int64_t ix = i03 * s03 + i02 * s02 + i01 * s01;
    const int64_t iy = ((i03 * ne02 + i02) * ne01 + i01) * ne00;

#pragma unroll
    for (int64_t i00 = global_id; i00 < ne00; i00 += work_group_size * item_ct1.get_group_range(2)) {
        y[iy + i00] = ggml_sycl_cast<dst_t>(x[ix + i00]);
    }
}

// kernel-lint: allow single convert_unary_nc_sycl<  # fallback for rows that are not whole aligned vectors, the f32 to f16 case has a vector path
template <typename src_t, typename dst_t>
static void convert_unary_nc_sycl(const void * __restrict__ vx, dst_t * __restrict__ y,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                  const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    GGML_ASSERT(ggml_sycl_fits_fastdiv(ne02 * ne03));
    const sycl::uint3 ne02_fd = init_fastdiv_values(std::max<int64_t>(ne02, 1));

    // f32 -> f16 rows of whole aligned vectors: 8 values per work-item, as convert_unary_sycl
    if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, sycl::half>) {
        if ((g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_CONVERT) && (ne00 | s01 | s02 | s03) % 8 == 0 &&
            (uintptr_t) vx % 32 == 0 && (uintptr_t) y % 16 == 0) {
            const float * x = (const float *) vx;
            queue->parallel_for(sycl::range<3>(ne02 * ne03, ne01, ne00 / 8), [=](sycl::id<3> ix) {
                const sycl::uint2 i32 = fast_div_modulo((uint32_t) ix[0], ne02_fd);
                const float *     row = x + i32.x() * s03 + i32.y() * s02 + ix[1] * s01;
                const sycl::vec<float, 8> v = ((const sycl::vec<float, 8> *) row)[ix[2]];
                sycl::vec<sycl::half, 8>  o;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[j] = static_cast<sycl::half>(v[j]);
                }
                ((sycl::vec<sycl::half, 8> *) (y + (ix[0] * ne01 + ix[1]) * ne00))[ix[2]] = o;
            });
            return;
        }
    }

    sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(ne00, SYCL_DEQUANTIZE_BLOCK_SIZE));

    // decrease global range when it exceeds the max int
    // TODO: Downsample logic is separated from the kernel, a rewrite is desirable
    // count every dimension: the range is (ne02*ne03) x ne01 x blocks, so ne01 alone can push it past INT_MAX
    int64_t        downsized_workgroup = downsample_sycl_global_range(
        (int64_t) (global_size[0] * global_size[1] * global_size[2]), SYCL_DEQUANTIZE_BLOCK_SIZE);
    GGML_ASSERT(downsized_workgroup >= 1);
    sycl::range<3> workgroup_size(1, 1, downsized_workgroup);

    queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size), [=](sycl::nd_item<3> item_ct1) {
        convert_unary_nc<src_t>(vx, y, ne00, ne01, ne02, s01, s02, s03, ne02_fd, item_ct1);
    });
}

template <typename src_t, typename dst_t>
static void convert_unary_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr queue) {
    // f32 -> f16 of a contiguous, aligned run: a work-item converts 8 values with one 32 B load and
    // one 16 B store, instead of one value behind 64-bit index math. Same conversion per value.
    if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, sycl::half>) {
        if ((g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_CONVERT) && k % 8 == 0 && (uintptr_t) vx % 32 == 0 &&
            (uintptr_t) y % 16 == 0) {
            const int64_t n = k / 8;
            const float * x = (const float *) vx;
            queue->parallel_for(sycl::nd_range<1>(ceil_div(n, (int64_t) 256) * 256, 256), [=](sycl::nd_item<1> it) {
                const int64_t i = it.get_global_id(0);
                if (i >= n) {
                    return;
                }
                const sycl::vec<float, 8> v = *(const sycl::vec<float, 8> *) (x + 8 * i);
                sycl::vec<sycl::half, 8>  o;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[j] = static_cast<sycl::half>(v[j]);
                }
                *(sycl::vec<sycl::half, 8> *) (y + 8 * i) = o;
            });
            return;
        }
    }
    convert_unary_nc_sycl<src_t>(vx, y, k, 1, 1, 1, k, k, k, queue);
}


static bool is_reordered_src0(const ggml_tensor * dst) {
    return dst->src[0]->extra &&
           ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.is_reordered();
}

template <typename dst_t>
static to_t_sycl_t<dst_t> ggml_get_dequant_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_sycl<QK1_0, QR1_0, dequantize_q1_0, dst_t>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_sycl<QK2_0, QR2_0, dequantize_q2_0, dst_t>;
        case GGML_TYPE_Q4_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_0_sycl_reorder;
            } else if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_0_sycl;
            } else {
                return dequantize_block_sycl<QK4_0, QR4_0, dequantize_q4_0, dst_t>;
            }
        case GGML_TYPE_Q4_1:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q45_1_sycl_reorder<block_q4_1>;
            }
            if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_1_sycl;
            } else {
                return dequantize_block_sycl<QK4_1, QR4_1, dequantize_q4_1, dst_t>;
            }
        case GGML_TYPE_Q5_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q5_0_sycl_reorder;
            }
            return dequantize_block_sycl<QK5_0, QR5_0, dequantize_q5_0, dst_t>;
        case GGML_TYPE_Q5_1:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q45_1_sycl_reorder<block_q5_1>;
            }
            return dequantize_block_sycl<QK5_1, QR5_1, dequantize_q5_1, dst_t>;
        case GGML_TYPE_Q8_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK8_0, QR8_0, dequantize_q8_0, dst_t>;
            }
        case GGML_TYPE_Q2_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q2_K_sycl_reorder;
            } else {
                return dequantize_row_q2_K_sycl;
            }
        case GGML_TYPE_Q3_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q3_K_sycl_reorder;
            } else {
                return dequantize_row_q3_K_sycl;
            }
        case GGML_TYPE_Q4_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_xs_sycl_reorder;
            }
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_s_sycl_reorder;
            }
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_xxs_sycl_reorder;
            } else {
                return dequantize_row_iq3_xxs_sycl;
            }
        case GGML_TYPE_IQ3_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_s_sycl_reorder;
            } else {
                return dequantize_row_iq3_s_sycl;
            }
        case GGML_TYPE_IQ4_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_xs_sycl_reorder;
            }
            return dequantize_row_iq4_xs_sycl;
        case GGML_TYPE_IQ4_NL:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_nl_sycl_reorder;
            }
            return dequantize_row_iq4_nl_sycl;
        case GGML_TYPE_MXFP4:
            if (is_reordered_src0(dst)) {
                return dequantize_row_mxfp4_sycl_reorder;
            }
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F32:
            if constexpr (std::is_same_v<dst_t, sycl::half>) {
                return convert_unary_sycl<float>;
            }
            break;
        case GGML_TYPE_F16:
            if constexpr (std::is_same_v<dst_t, float>) {
                return convert_unary_sycl<sycl::half>;
            }
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_F8_E4M3:
            return convert_unary_sycl<ggml_fp8_e4m3_t>;
        default:
            break;
    }
    GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
}

to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    return ggml_get_dequant_sycl<sycl::half>(type, dst);
}

// run r (0 to 15) of 16 values of block ib, which share one scale: the math of dequantize_block_q6_K_reorder() with 16 B loads
static void dequantize_run_q6_K_reorder(const void * vx, sycl::half * y, int64_t ib, int r, int64_t n_blocks) {
    const uint8_t * base = (const uint8_t *) vx;
    const uint8_t * ql   = base + ib * (QK_K / 2) + 64 * (r / 8) + 16 * (r % 4);
    const uint8_t * qh   = base + (QK_K / 2) * n_blocks + ib * (QK_K / 4) + 32 * (r / 8) + 16 * (r % 2);
    const int8_t *  sc   = (const int8_t *) base + (QK_K / 2 + QK_K / 4) * n_blocks + ib * (QK_K / 16) + r;
    const float     d    = (float) ((const sycl::half *) (base + (QK_K / 2 + QK_K / 4 + QK_K / 16) * n_blocks))[ib];
    const float     ds   = d * *sc;

    const int                    sl = r % 8 >= 4 ? 4 : 0;  // low or high ql nibble
    const int                    sh = 2 * (r % 8 / 2);     // qh bit pair
    const sycl::vec<uint8_t, 16> l  = *(const sycl::vec<uint8_t, 16> *) ql;
    const sycl::vec<uint8_t, 16> h  = *(const sycl::vec<uint8_t, 16> *) qh;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        sycl::vec<sycl::half, 8> o;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = ((l[8 * k + j] >> sl) & 0xF) | (((h[8 * k + j] >> sh) & 3) << 4);
            o[j]        = (sycl::half) (ds * (q - 32));
        }
        ((sycl::vec<sycl::half, 8> *) y)[k] = o;
    }
}

// a reordered tensor keeps each field in its own stream over the whole tensor, so a row slice needs
// the block offset and the total block count; only the layouts listed here can be sliced. nr == 0 only asks
// kernel-lint: allow narrow ggml_sycl_dequant_rows_to_f16  # one f16 factor per block and lane, the quants are vectors
bool ggml_sycl_dequant_rows_to_f16(ggml_tensor * dst, const void * src0_dd, int64_t r0, int64_t nr, sycl::half * y,
                                   dpct::queue_ptr stream) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t       ne00 = src0->ne[0];
    if (!is_reordered_src0(dst)) {
        const to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(src0->type, dst);
        if (!to_fp16) {
            return false;
        }
        if (nr > 0) {
            to_fp16((const char *) src0_dd + r0 * ggml_row_size(src0->type, ne00), y, nr * ne00, stream);
        }
        return true;
    }
    if (src0_dd == src0->data && src0->ne[2] == 1 && src0->ne[3] == 1 && g_ggml_sycl_enable_esimd &&
        ggml_sycl_dense_dequant_rows_esimd(src0->type, src0_dd, ne00, src0->ne[1], r0, nr, y, stream)) {
        return true;
    }
    if (src0_dd != src0->data || (src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q6_K)) {
        return false;
    }
    if (nr == 0) {
        return true;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_0: {
            const int64_t k  = ggml_nelements(src0);
            const int64_t i0 = r0 * ne00;
            stream->parallel_for(sycl::range<1>(nr * ne00 / 8), [=](sycl::id<1> i) {
                dequantize_block_q4_0_reorder_wide(src0_dd, y - i0, k, i + i0 / 8);
            });
            return true;
        }
        case GGML_TYPE_Q8_0: {
            const int64_t   n_blocks = ggml_nelements(src0) / QK8_0;
            const int64_t   ib0      = r0 * ne00 / QK8_0;
            const int64_t   nb       = nr * ne00 / QK8_0;
            const int8_t *  qs       = (const int8_t *) src0_dd;
            const sycl::half * d     = (const sycl::half *) (qs + n_blocks * QK8_0);
            if (((uintptr_t) qs | (uintptr_t) y) % 16 == 0) {
                // one block per work-item
                stream->parallel_for(sycl::range<1>(nb), [=](sycl::id<1> i) {
                    const float                     db = (float) d[ib0 + i[0]];
                    const sycl::vec<int8_t, 16> *   qb = (const sycl::vec<int8_t, 16> *) (qs + (ib0 + i[0]) * QK8_0);
                    sycl::vec<sycl::half, 8> *      yb = (sycl::vec<sycl::half, 8> *) (y + i[0] * QK8_0);
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const sycl::vec<int8_t, 16> q = qb[l];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            sycl::vec<sycl::half, 8> o;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                o[j] = (sycl::half) (db * q[8 * h + j]);
                            }
                            yb[2 * l + h] = o;
                        }
                    }
                });
                return true;
            }
            stream->parallel_for(sycl::range<1>(nb * QK8_0), [=](sycl::id<1> i) {
                const int64_t ib = ib0 + i[0] / QK8_0;
                y[i[0]] = (sycl::half) ((float) d[ib] * qs[ib0 * QK8_0 + i[0]]);
            });
            return true;
        }
        case GGML_TYPE_Q6_K: {
            const int64_t n_blocks = ggml_nelements(src0) / QK_K;
            const int64_t ib0      = r0 * ne00 / QK_K;
            const int64_t nb       = nr * ne00 / QK_K;
            if (((uintptr_t) src0_dd | (uintptr_t) y) % 16 == 0) {
                stream->parallel_for(sycl::range<1>(nb * (QK_K / 16)), [=](sycl::id<1> i) {
                    dequantize_run_q6_K_reorder(src0_dd, y + i[0] * 16, ib0 + i[0] / (QK_K / 16), i[0] % (QK_K / 16), n_blocks);
                });
                return true;
            }
            stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb * 64), sycl::range<3>(1, 1, 64)),
                                 [=](sycl::nd_item<3> it) {
                                     const int64_t g = it.get_group(2);
                                     dequantize_block_q6_K_reorder(src0_dd, y + g * QK_K, ib0 + g, it, n_blocks);
                                 });
            return true;
        }
        default:
            return false;
    }
}

to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor *dst) {
    return ggml_get_dequant_sycl<float>(type, dst);
}


#ifdef GGML_SYCL_HAS_BF16
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * /*dst*/) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
    }
}
#endif

to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_Q1_0:
            return dequantize_block_nc_sycl<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_nc_sycl<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_nc_sycl<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_nc_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_nc_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_nc_sycl<QK8_0, QR8_0, dequantize_q8_0>;
        default:
            return nullptr;
    }
}
