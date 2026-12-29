#ifndef GGML_SYCL_SG_BLOCK_IO_HPP
#define GGML_SYCL_SG_BLOCK_IO_HPP

#include "common.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

// One sub-group block message for N values per lane in global memory: value r of lane l is p[r * WARP_SIZE + l],
// in a sub-group of WARP_SIZE.
// Every lane must call these, with the same p. Without full_group the extension falls back to one access per lane
// and value.
// The hardware message is at most 8 values per lane, a longer row takes several.
template <int N, typename T> static inline void sg_block_load(const sycl::sub_group & sg, const T * p, T * out) {
    namespace syclex = sycl::ext::oneapi::experimental;
    constexpr int M = N > 8 ? 8 : N;
    static_assert(N % M == 0, "whole messages");
#pragma unroll
    for (int i = 0; i < N; i += M) {
        // kernel-lint: load16  # the fallback for rows that are not aligned for a block load
        syclex::group_load(
            sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p + i * WARP_SIZE),
            sycl::span<T, M>(out + i, M), syclex::properties(syclex::data_placement_striped, syclex::full_group));
    }
}

// ALIGNED: p is 16-byte aligned. Otherwise that is tested at run time, with per-lane stores when it is not
template <int N, bool ALIGNED = false, typename T>
static inline void sg_block_store(const sycl::sub_group & sg, T * p, T * in) {
    namespace syclex = sycl::ext::oneapi::experimental;
    constexpr int M = N > 8 ? 8 : N;
    static_assert(N % M == 0, "whole messages");
#pragma unroll
    for (int i = 0; i < N; i += M) {
        syclex::group_store(
            sg, sycl::span<T, M>(in + i, M),
            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p + i * WARP_SIZE)
                .get_decorated(),
            syclex::properties(syclex::data_placement_striped, syclex::full_group,
                               syclex::alignment<ALIGNED ? 16 : (int) alignof(T)>));
    }
}

#endif  // GGML_SYCL_SG_BLOCK_IO_HPP
