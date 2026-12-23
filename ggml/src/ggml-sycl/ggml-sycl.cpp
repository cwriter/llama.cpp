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

#include <algorithm>
#include <array>
#include <assert.h>
#include <atomic>
#include <thread>
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <float.h>
#include <limits>
#include <optional>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <stdlib.h>
#include <regex>
#include <mutex>
#include <thread>
#include <set>
#include <map>
#include <unordered_map>
#include <utility>

#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#endif
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif
#if SYCL_EXT_ONEAPI_VIRTUAL_MEM
#    include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#    include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#    define GGML_SYCL_SUPPORT_VMM
#endif
// beginning in oneDNN 3.12.3, "Enabled matmul and inner product primitives compatibility with SYCL Graph native recording mode on Intel GPUs."
#if GGML_SYCL_DNNL
#    include "dnnl_version.h"
#    if (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && (DNNL_VERSION_MINOR > 12 || (DNNL_VERSION_MINOR == 12 && DNNL_VERSION_PATCH >= 3))))
#        define GGML_SYCL_GRAPH_DNNL_SUPPORTED
#    endif
#endif
#include <sycl/half_type.hpp>

#include "ggml.h"
#include "ggml-sycl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-sycl/dense-mv.hpp"
#include "ggml-sycl/add-id.hpp"
#include "ggml-sycl/backend.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/element_wise.hpp"
#include "ggml-sycl/fwht.hpp"
#include "ggml-sycl/fused-gemm.hpp"
#include "ggml-sycl/fattn-sparse.hpp"
#include "ggml-sycl/gemm.hpp"
#include "ggml-sycl/getrows.hpp"
#include "ggml-sycl/send-recv.hpp"
#include "ggml-sycl/mem.hpp"
#include "ggml-sycl/norm.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml-sycl/qsa-mask.hpp"
#include "ggml-sycl/qsa-live.hpp"
#include "ggml-sycl/qsa-kpool.hpp"
#include "ggml-sycl/norm-rope.hpp"
#include "ggml-sycl/hc-ffn-tail.hpp"
#include "ggml-sycl/census.hpp"
#include "ggml-sycl/graph-dump.hpp"
#include "ggml-sycl/quantize.hpp"
#include "ggml-sycl/repeat_back.hpp"
#include "ggml-sycl/set_rows.hpp"
#include "ggml-sycl/set.hpp"
#include "ggml-sycl/dsv4-hc.hpp"
#include "ggml-sycl/lightning-indexer.hpp"
#include "ggml-sycl/top-k-mask.hpp"
#include "ggml-sycl/conv2d.hpp"
#include "ggml-sycl/conv2d-dw.hpp"
#include "ggml-sycl/conv2d-transpose.hpp"
#include "ggml-sycl/ssm_conv.hpp"
#include "ggml-sycl/float-types.hpp"
#include "ggml-sycl/sycl_hw.hpp"
#include "kq-mask-bits.hpp"
#include "kv-soa.hpp"
#include "moe-reduce.hpp"
#include "ggml-sycl/ssm_scan.hpp"
#include "ggml-sycl/fill.hpp"
#include "ggml-sycl/cumsum.hpp"
#include "ggml-sycl/diag.hpp"
#include "ggml-sycl/opt-step.hpp"
#include "ggml-sycl/solve_tri.hpp"
#include "ggml-sycl/gated_delta_net.hpp"
#include "ggml-sycl/pool.hpp"
#include "ggml-sycl/xmx-compat.hpp"
#include "ggml-sycl/cross_entropy_loss.hpp"
#include "ggml-sycl/pipe-trace.hpp"
#include <deque>
#include <functional>

#define MEM_SIZE_2M	0x00200000
#define MEM_SIZE_1G	0x40000000

static bool g_sycl_loaded = false;
int g_ggml_sycl_debug = 0;
int g_ggml_sycl_dev_debug = 0;
int g_ggml_sycl_enable_optimize = 1;
int g_ggml_sycl_enable_commu_fast = 0;
int g_ggml_sycl_enable_graph = 0;
int g_ggml_sycl_enable_dnn = 1;
int g_ggml_sycl_fa_onednn = 1;
int g_ggml_sycl_fa_onednn_max_kv = 0;
int g_ggml_sycl_enable_mkl_fa = 1;
int g_ggml_sycl_fa_max_mem_mib = 256;
int g_ggml_sycl_fa_dpas = 1;
int g_ggml_sycl_fa_xmx = 1;
int g_ggml_sycl_memtrace = 0;
int g_ggml_sycl_memtrace_step = 64;
int g_ggml_sycl_enable_vmm = 1;
int g_ggml_sycl_enable_fusion = 1;
int g_ggml_sycl_enable_esimd = GGML_SYCL_ESIMD_DEFAULT;
// Fallback for q8_0 mat-vec when the ESIMD kernel is unavailable or disabled: ESIMD claims
// q8_0 first, so this only runs otherwise. Bit-identical results, ~5% decode on its own.
int g_ggml_sycl_mmvq_wide = 1;
int g_ggml_sycl_esimd_q8_0 = 1;
int g_ggml_sycl_enable_xmx_esimd = 1;
int g_ggml_sycl_xmx_max_cols = GGML_SYCL_XMX_MAX_COLS_DEFAULT;
int g_ggml_sycl_xmx_glu_max_cols = GGML_SYCL_XMX_GLU_MAX_COLS;
int g_ggml_sycl_prioritize_dmmv = 0;
int g_ggml_sycl_moe_reorder = -1;
int g_ggml_sycl_moe_xmx = 1;
int g_ggml_sycl_fused_gemm = 1;
int g_ggml_sycl_grouped_gemm = 1;
int g_ggml_sycl_mmid_sched = GGML_SYCL_MMID_SCHED_DEVICE;
int g_ggml_sycl_wide_loads = GGML_SYCL_WIDE_LOADS_DEFAULT;
int g_ggml_sycl_lightning_indexer = GGML_SYCL_LIGHTNING_INDEXER_DEFAULT;
int g_ggml_sycl_moe_mmv_rows = 0;
int g_ggml_sycl_q8_0_mmv_tail = 1;
int g_ggml_sycl_q8_0_mmv_shapes = 1;
int g_ggml_sycl_fuse_hc_pre = 2;
int g_ggml_sycl_moe_esimd = 5;
int g_ggml_sycl_upload_queue = -1;
int g_ggml_sycl_fuse_qsa_fa_mask = 1;
int g_ggml_sycl_fuse_qsa_live = 1;
int g_ggml_sycl_fuse_qsa_kpool = 1;
int g_ggml_sycl_fuse_norm_rope = 1;
int g_ggml_sycl_fuse_hc_ffn_tail = 1;
int g_ggml_sycl_fuse_conv_window = 1;
int g_ggml_sycl_gdn_state_store = 1;
int g_ggml_sycl_gdn_state_gather = 1;
int g_ggml_sycl_qsa_fa_no_readback = 0;
int g_ggml_sycl_small_gemm = 1;
int g_ggml_sycl_mv_fuse = 1;
int g_ggml_sycl_topk_moe_radix = 1;
// bitmask of ggml_sycl_reorder_type; see GGML_SYCL_REORDER_DEFAULT in common.hpp
int g_ggml_sycl_reorder_types = GGML_SYCL_REORDER_DEFAULT;
int g_ggml_sycl_xmx_gather_types = GGML_SYCL_XMX_GATHER_TYPES_DEFAULT;
int g_ggml_sycl_xmx_gather_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_hwemul = 0;
int g_ggml_sycl_dynamic_precision = GGML_SYCL_DYNAMIC_PRECISION_DEFAULT;
int g_ggml_sycl_dynamic_required_precision = GGML_SYCL_DYNAMIC_PRECISION_F32;
static const char * ggml_sycl_dynamic_precision_names[] = { "F16", "BF16", "TF32", "F32" };

// value of a GGML_SYCL_DYNAMIC_PRECISION-style variable; def if unset or invalid
static int ggml_sycl_get_env_precision(const char * name, int def) {
    const char * env = getenv(name);
    if (!env) {
        return def;
    }
    std::string mode(env);
    for (char & c : mode) {
        c = (char) std::toupper((unsigned char) c);
    }
    for (int i = GGML_SYCL_DYNAMIC_PRECISION_F16; i <= GGML_SYCL_DYNAMIC_PRECISION_F32; i++) {
        if (mode == ggml_sycl_dynamic_precision_names[i]) {
            return i;
        }
    }
    GGML_LOG_WARN("%s: unknown %s=%s, using %s\n", __func__, name, env, ggml_sycl_dynamic_precision_names[def]);
    return def;
}
int g_ggml_sycl_use_async_mem_op = 0;
int g_ggml_sycl_use_async_mem_op_requested = 1;
int g_ggml_sycl_use_level_zero_api = 0;
int g_ggml_sycl_enable_flash_attention = 1;
int g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
int g_ggml_sycl_device_event_wait = 1;
int g_ggml_sycl_async_copy = GGML_SYCL_ASYNC_COPY_DEFAULT;
int g_ggml_sycl_copy_ring_depth = GGML_SYCL_COPY_RING_DEPTH_DEFAULT;
int g_ggml_sycl_staging_ring = 1;
int g_ggml_sycl_staging_mib = 512;
int g_ggml_sycl_fuse_types = GGML_SYCL_FUSE_DEFAULT;
int g_ggml_sycl_float_commutative = 1;
int g_ggml_sycl_kv_soa = 0;
int g_ggml_sycl_kq_mask_bits = GGML_SYCL_KQ_MASK_DEFAULT;
int g_ggml_sycl_usm_system = 0;
static int g_ggml_sycl_usm_system_place_on_gpu_device = 1;
static int g_ggml_sycl_reorder_on_load = 1;
int g_ggml_sycl_mem_save = GGML_SYCL_MEM_SAVE_DEFAULT;
size_t g_ggml_sycl_reorder_chunk_bytes = 32ull << 20;
int g_ggml_sycl_vram_check = 1;
int g_ggml_sycl_enable_host_pinned_mem = 1;
int g_ggml_sycl_host_pinned_mem_2g = 0;
int g_ggml_sycl_upload_staging_slots = 4;
int g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_LEVEL_ZERO;
int g_ggml_sycl_enable_sparse_fa = 1;
int g_ggml_sycl_fattn_tile_q8_0 = 0;
int g_ggml_sycl_fattn_prefer_vec = 0;
int g_ggml_sycl_debug_sparse_fa = 0;
int g_ggml_sycl_sparse_fa_margin = 256;
int g_ggml_sycl_graph_eviction_timeout = 10;
int g_ggml_sycl_graph_record_threshold = 8;

#if GGML_SYCL_DNNL
// ask oneDNN which matmul it picks for a small f16 problem
static bool ggml_sycl_dnnl_detect_optimized_gemm(int device) {
    using dt = dnnl::memory::data_type;

    try {
        const dnnl::memory::dims dims    = { 1, 64, 64 };
        const dnnl::memory::dims strides = { 64 * 64, 64, 1 };

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const auto & q   = dpct::dev_mgr::instance().get_device(device).default_queue();
        const auto   eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        const auto   pd  = dnnl::matmul::primitive_desc(eng,
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f32, strides), attr);

        const std::string impl = pd.impl_info_str();
        if (impl.find("ref") == std::string::npos) {
            return true;
        }

        GGML_LOG_WARN("%s: oneDNN has no optimized matmul for device %d (picks %s), using SYCL kernels\n",
                      __func__, device, impl.c_str());
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: oneDNN matmul probe failed on device %d (%s), using SYCL kernels\n",
                      __func__, device, e.what());
    }

    return false;
}
#endif

static ggml_sycl_device_info ggml_sycl_init() {
    // the staged reads copy out on the runtime's host-task threads; the runtime reads this once, at its first host task
#ifdef _WIN32
    if (getenv("SYCL_QUEUE_THREAD_POOL_SIZE") == nullptr) {
        _putenv_s("SYCL_QUEUE_THREAD_POOL_SIZE", "4");
    }
#else
    setenv("SYCL_QUEUE_THREAD_POOL_SIZE", "4", 0);
#endif
    GGML_SYCL_DEBUG("[SYCL] call ggml_sycl_init\n");
    ggml_sycl_device_info info = {};

    // Do not hard crash when there exists no SYCL devices.
    // We want to allow the user to use non-SYCL tools when SYCL is compiled (such as llama-quantize)
    try {
        info.device_count = dpct::dev_mgr::instance().device_count();
    } catch (sycl::exception const &exc) {
        GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
        info.device_count = 0;
    }
    if (info.device_count == 0) {
        GGML_LOG_ERROR("%s: failed to initialize: %s\n", GGML_SYCL_NAME, __func__);
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_SYCL_MAX_DEVICES);

    int64_t total_vram = 0;
/* This is a bit misleading;  reserved for later */
// #if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
// #else
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
// #endif
    for (int i = 0; i < info.device_count; ++i) {
        dpct::device_info prop;
        auto & device = dpct::dev_mgr::instance().get_device(i);

        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, device)));

#if !defined(GGML_SYCL_SUPPORT_VMM)
        info.devices[i].vmm = 0;
#else
        info.devices[i].vmm = device.has(sycl::aspect::ext_oneapi_virtual_mem);
        if (info.devices[i].vmm) {
            // NB: SYCL's get_mem_granularity always returns the _minimum_ granularity,
            // but the L0 API requires a larger page size for allocs above 2 MiB and
            // rejects non-multiples with UR_RESULT_ERROR_INVALID_VALUE [sic].
            // Here we clamp it to 2 MiB for simplicity, but other devices may require
            // calling zeVirtualMemQueryPageSize or yet unexposed public API.
            const size_t physical_page = 2ull << 20; // 2 MiB
            info.devices[i].vmm_granularity = std::max<size_t>(
                sycl::ext::oneapi::experimental::get_mem_granularity(
                    device, sycl::context(device)),
                physical_page);
        }
#endif

        info.default_tensor_split[i] = total_vram;
        total_vram += prop.get_global_mem_size();

        info.devices[i].cc =
            100 * prop.get_major_version() + 10 * prop.get_minor_version();
        info.devices[i].nsm = prop.get_max_compute_units() / 16; //16: Number of Xe Cores
        info.devices[i].opt_feature.reorder = device.ext_oneapi_architecture_is(syclex::arch_category::intel_gpu);
#if GGML_SYCL_DNNL
        info.devices[i].opt_feature.onednn_optimized_gemm = ggml_sycl_dnnl_detect_optimized_gemm(i);
#endif
        info.devices[i].smpbo = prop.get_local_mem_size();
        info.devices[i].warp_size = WARP_SIZE;
        info.devices[i].usm_system_support = device.has(sycl::aspect::usm_system_allocations);

#ifdef GGML_SYCL_GRAPH
        info.devices[i].graph_support        = device.has(sycl::aspect::ext_oneapi_limited_graph);
        info.devices[i].graph_update_support = device.has(sycl::aspect::ext_oneapi_graph);
#endif

        info.max_work_group_sizes[i] = prop.get_max_work_group_size();
        // Work-groups resident per Xe-core. The old formula divided the max work-group SIZE by
        // the compute-unit COUNT (1024/160 = 6 on BMG), which is not a meaningful quantity and
        // under-sized every flash-attention grid derived from it. Xe2 has 8 XVEs per Xe-core and
        // 8 threads per XVE, so a 4-sub-group work-group fits about 16 times.
        // NOTE: nsm above is still computed with the Xe-HPG ratio (16 EUs/Xe-core) and so reads
        // half the true Xe-core count on Xe2. It is left alone deliberately: getrows.cpp,
        // topk-radix.cpp and count-equal.cpp have empirically tuned constants that absorbed that
        // error, and correcting nsm without re-tuning them would regress those paths.
        info.devices[i].max_wg_per_cu = ggml_sycl_get_env("GGML_SYCL_MAX_WG_PER_CU", 16);
        info.devices[i].hw_info = get_device_hw_info(&device);

        // Only check GPU devices; CPU devices use OpenCL and would otherwise
        // disable Level Zero for the GPUs on systems without ONEAPI_DEVICE_SELECTOR set.
        if (device.is_gpu() && device.default_queue().get_backend() != sycl::backend::ext_oneapi_level_zero) {
            GGML_LOG_WARN("SYCL GPU device %d does not use Level Zero backend, disabling Level Zero memory API\n", i);
            info.ext_oneapi_level_zero = false;
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        if (info.ext_oneapi_level_zero && device.is_gpu() && device.default_queue().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device.default_queue().get_device());
            ze_device_properties_t props = {};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_result_t r = zeDeviceGetProperties(ze_dev, &props);
            if (r == ZE_RESULT_SUCCESS) {
                info.devices[i].l0_device_type_valid = true;
                info.devices[i].l0_discrete_gpu = !(props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
            }
        }
#endif
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //update g_ggml_sycl_use_level_zero_api according to the device support
    g_ggml_sycl_use_level_zero_api =
        info.ext_oneapi_level_zero && g_ggml_sycl_use_level_zero_api;
#endif

    return info;
}

ggml_sycl_device_info & ggml_sycl_info() {
    static ggml_sycl_device_info info = ggml_sycl_init();
    return info;
}

static void print_device_detail(int id, sycl::device &device, std::string device_type) {

    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(
        dpct::get_device_info(prop, device)));

    std::string version;
    version += std::to_string(prop.get_major_version());
    version += ".";
    version += std::to_string(prop.get_minor_version());

    device_type = std::regex_replace(device_type, std::regex("ext_oneapi_"), "");
    std::string name = std::string(prop.get_name());
    name = std::regex_replace(name, std::regex("\\(R\\)"), "");
    name = std::regex_replace(name, std::regex("\\(TM\\)"), "");

    auto global_mem_size = prop.get_global_mem_size()/1000000;
    GGML_LOG_INFO("|%2d|%19s|%39s|%7s|%7d|%8d|%5d|%6luM|%21s|\n", id, device_type.c_str(),
            name.c_str(), version.c_str(), prop.get_max_compute_units(),
            prop.get_max_work_group_size(), prop.get_max_sub_group_size(),
            global_mem_size, device.get_info<sycl::info::device::driver_version>().c_str());
}

static void print_device_opt_feature(int device_count) {
    GGML_LOG_INFO("SYCL Optimization Feature:\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|Reorder|\n");
    GGML_LOG_INFO(
        "|--|-------------------|-------|\n");
    std::map<std::string, size_t> DeviceNums;
    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      std::string device_type_s = device_type.str();
      device_type_s = std::regex_replace(device_type_s, std::regex("ext_oneapi_"), "");
      GGML_LOG_INFO("|%2d|%19s|%7s|\n", id, device_type_s.c_str(),
        ggml_sycl_info().devices[id].opt_feature.reorder ? "Y": "N");
    }

}
void ggml_backend_sycl_print_sycl_devices() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_print_sycl_devices\n");
    int device_count = dpct::dev_mgr::instance().device_count();
    std::map<std::string, size_t> DeviceNums;
    GGML_LOG_INFO("Found %d SYCL devices:\n", device_count);

    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |Max    |        |Max  |Global |                     |\n");
    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |compute|Max work|sub  |mem    |                     |\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|                                   "
        "Name|Version|units  |group   |group|size   |       Driver version|\n");
    GGML_LOG_INFO(
        "|--|-------------------|---------------------------------------|------"
        "-|-------|--------|-----|-------|---------------------|\n");

    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      print_device_detail(id, device, device_type.str());
    }

    print_device_opt_feature(device_count);
}

static const char* dev2dev_int2str(int dev2dev) {
    if (dev2dev == DEV2DEV_MEMCPY_SYCL) {
        return "SYCL API";
    } else if (dev2dev == DEV2DEV_MEMCPY_L0) {
        return "Level Zero API";
    } else if (dev2dev == DEV2DEV_MEMCPY_FORWARD) {
        return "Host Forward";
    } else {
        return "Unknown";
    }
}

/*
* There are several entry APIs to be called as first function in SYCL backend in different cases.
* It's the first internal function to be called by them in SYCL backend.
* This function is used to do initialize work for the SYCL backend and set the global variables.
*/
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static ze_result_t init_zes() {
    ze_result_t res = zesInit(0);
    if (res != ZE_RESULT_SUCCESS) {
        GGML_SYCL_DEBUG("Warning: [%s] zesInit failed with code %d. Sysman free-memory query be unavailable.\n",
                            __func__, (int) res);
    }
    return res;
}

static ze_result_t get_zes_init_res() {
    static ze_result_t zes_init_res = init_zes();
    GGML_SYCL_DEBUG("[SYCL] call %s: zesInit result: %d\n", __func__, (int) zes_init_res);
    return zes_init_res;
}
#endif

static void initialize_sycl_begining() {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //must be called in initialization stage, before any other Level Zero API calls
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    get_zes_init_res();
#endif
}

static void ggml_check_sycl() try {
    GGML_SYCL_DEBUG("[SYCL] ggml_check_sycl()\n");
    static bool initialized = false;

    if (!initialized) {
        initialize_sycl_begining();

        g_ggml_sycl_debug = ggml_sycl_get_env("GGML_SYCL_DEBUG", 0);
        g_ggml_sycl_dev_debug = ggml_sycl_get_env("GGML_SYCL_DEV_DEBUG", 0);
        g_ggml_sycl_enable_optimize = ggml_sycl_get_env("GGML_SYCL_ENABLE_OPT", 1);
        g_ggml_sycl_enable_commu_fast = ggml_sycl_get_env("GGML_SYCL_ENABLE_COMMU_FAST", 0);
        g_ggml_sycl_enable_graph = ggml_sycl_get_env("GGML_SYCL_ENABLE_GRAPH", 0);
        g_ggml_sycl_enable_dnn = ggml_sycl_get_env("GGML_SYCL_ENABLE_DNN", 1);
        g_ggml_sycl_fa_onednn = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN", 1);
        g_ggml_sycl_fa_onednn_max_kv = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MAX_KV", 0);
        g_ggml_sycl_enable_mkl_fa = ggml_sycl_get_env("GGML_SYCL_ENABLE_MKL_FA", 1);
        g_ggml_sycl_fa_max_mem_mib = ggml_sycl_get_env("GGML_SYCL_FA_MAX_MEM_MIB", 256);
        g_ggml_sycl_fa_dpas = ggml_sycl_get_env("GGML_SYCL_FA_DPAS", 1);
        g_ggml_sycl_fa_xmx = ggml_sycl_get_env("GGML_SYCL_FA_XMX", 1);
        g_ggml_sycl_memtrace = ggml_sycl_get_env("GGML_SYCL_MEMTRACE", 0);
        g_ggml_sycl_census = ggml_sycl_get_env("GGML_SYCL_CENSUS", 0);
        g_ggml_sycl_memtrace_step = ggml_sycl_get_env("GGML_SYCL_MEMTRACE_STEP", 64);
        g_ggml_sycl_enable_vmm = ggml_sycl_get_env("GGML_SYCL_ENABLE_VMM", 1);
        g_ggml_sycl_enable_fusion = ggml_sycl_get_env("GGML_SYCL_ENABLE_FUSION", 1);
        g_ggml_sycl_enable_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_ESIMD", GGML_SYCL_ESIMD_DEFAULT);
        g_ggml_sycl_mmvq_wide = ggml_sycl_get_env("GGML_SYCL_MMVQ_WIDE", 1);
        g_ggml_sycl_esimd_q8_0 = ggml_sycl_get_env("GGML_SYCL_ESIMD_Q8_0", 1);
        g_ggml_sycl_enable_xmx_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_XMX_ESIMD", 1);
        g_ggml_sycl_xmx_max_cols = std::max(0, ggml_sycl_get_env("GGML_SYCL_XMX_MAX_COLS", GGML_SYCL_XMX_MAX_COLS_DEFAULT));
        g_ggml_sycl_xmx_glu_max_cols =
            std::clamp(ggml_sycl_get_env("GGML_SYCL_XMX_GLU_MAX_COLS", GGML_SYCL_XMX_GLU_MAX_COLS), 0, GGML_SYCL_XMX_GLU_MAX_COLS);
        g_ggml_sycl_prioritize_dmmv = ggml_sycl_get_env("GGML_SYCL_PRIORITIZE_DMMV", 0);
        g_ggml_sycl_moe_reorder = ggml_sycl_get_env("GGML_SYCL_MOE_REORDER", -1);
        g_ggml_sycl_moe_xmx = ggml_sycl_get_env("GGML_SYCL_MOE_XMX", 1);
        g_ggml_sycl_fused_gemm = ggml_sycl_get_env("GGML_SYCL_FUSED_GEMM", 1);
        g_ggml_sycl_grouped_gemm = ggml_sycl_get_env("GGML_SYCL_GROUPED_GEMM", 1);
        g_ggml_sycl_mmid_sched = ggml_sycl_get_env("GGML_SYCL_MMID_SCHED", GGML_SYCL_MMID_SCHED_DEVICE);
        g_ggml_sycl_fuse_qsa_fa_mask = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA_FA_MASK", 1);
        g_ggml_sycl_fuse_qsa_live = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA_LIVE", 1);
        g_ggml_sycl_fuse_qsa_kpool = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA_KPOOL", 1);
        g_ggml_sycl_fuse_norm_rope = ggml_sycl_get_env("GGML_SYCL_FUSE_NORM_ROPE", 1);
        g_ggml_sycl_fuse_hc_ffn_tail = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_FFN_TAIL", 1);
        g_ggml_sycl_fuse_conv_window = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_WINDOW", 1);
        g_ggml_sycl_gdn_state_store = ggml_sycl_get_env("GGML_SYCL_GDN_STATE_STORE", 1);
        g_ggml_sycl_gdn_state_gather = ggml_sycl_get_env("GGML_SYCL_GDN_STATE_GATHER", 1);
        g_ggml_sycl_qsa_fa_no_readback = ggml_sycl_get_env("GGML_SYCL_QSA_FA_NO_READBACK", 0);
        g_ggml_sycl_small_gemm = ggml_sycl_get_env("GGML_SYCL_SMALL_GEMM", 1);
        g_ggml_sycl_mv_fuse = ggml_sycl_get_env("GGML_SYCL_MV_FUSE", 1);
        g_ggml_sycl_topk_moe_radix = ggml_sycl_get_env("GGML_SYCL_TOPK_MOE_RADIX", 1);
        g_ggml_sycl_reorder_types = ggml_sycl_get_env("GGML_SYCL_REORDER_TYPES", GGML_SYCL_REORDER_DEFAULT);
        g_ggml_sycl_graph_eviction_timeout = ggml_sycl_get_env("GGML_SYCL_GRAPH_EVICTION_TIMEOUT", 10);
        g_ggml_sycl_graph_record_threshold = std::max(1, ggml_sycl_get_env("GGML_SYCL_GRAPH_RECORD_THRESHOLD", 8));
        g_ggml_sycl_xmx_gather_types = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_TYPES", GGML_SYCL_XMX_GATHER_TYPES_DEFAULT);
        g_ggml_sycl_xmx_gather_shapes = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_hwemul = ggml_sycl_get_env("GGML_SYCL_HWEMUL", 0);
        if (g_ggml_sycl_hwemul != 0 && !ggml_sycl_xmx::emulated) {
            // the emulated architectures' instructions would run on this device's XMX and compute garbage
            GGML_LOG_WARN("GGML_SYCL_HWEMUL=%d is ignored: it needs a build with GGML_SYCL_XMX_EMULATION\n",
                          g_ggml_sycl_hwemul);
            g_ggml_sycl_hwemul = 0;
        }
        g_ggml_sycl_dynamic_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_DEFAULT);
        g_ggml_sycl_dynamic_required_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_REQUIRED_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_F32);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        g_ggml_sycl_use_level_zero_api = ggml_sycl_get_env("GGML_SYCL_USE_LEVEL_ZERO_API", 1);
#else
        g_ggml_sycl_use_level_zero_api = 0;
#endif
        g_ggml_sycl_dev2dev_memcpy = ggml_sycl_get_env("GGML_SYCL_DEV2DEV_MEMCPY", DEV2DEV_MEMCPY_SYCL);
        g_ggml_sycl_device_event_wait = ggml_sycl_get_env("GGML_SYCL_DEVICE_EVENT_WAIT", 1);
        g_ggml_sycl_async_copy = ggml_sycl_get_env("GGML_SYCL_ASYNC_COPY", GGML_SYCL_ASYNC_COPY_DEFAULT);
        g_ggml_sycl_copy_ring_depth = std::clamp(
            ggml_sycl_get_env("GGML_SYCL_COPY_RING_DEPTH", GGML_SYCL_COPY_RING_DEPTH_DEFAULT), 1,
            GGML_SYCL_COPY_RING_MAX_DEPTH);
        g_ggml_sycl_staging_ring = ggml_sycl_get_env("GGML_SYCL_STAGING_RING", 1);
        g_ggml_sycl_staging_mib = std::clamp(ggml_sycl_get_env("GGML_SYCL_STAGING_MIB", 512), 8, 4096);
        g_ggml_sycl_fuse_types = ggml_sycl_get_env("GGML_SYCL_FUSE_TYPES", GGML_SYCL_FUSE_DEFAULT);
        g_ggml_sycl_float_commutative = ggml_sycl_get_env("GGML_SYCL_FLOAT_COMMUTATIVE", 1);
        g_ggml_sycl_kv_soa = ggml_sycl_get_env("GGML_SYCL_KV_SOA", 0);
        g_ggml_sycl_kq_mask_bits = ggml_sycl_get_env("GGML_SYCL_KQ_MASK_BITS", GGML_SYCL_KQ_MASK_DEFAULT);
        g_ggml_sycl_wide_loads = ggml_sycl_get_env("GGML_SYCL_WIDE_LOADS", GGML_SYCL_WIDE_LOADS_DEFAULT);
        g_ggml_sycl_lightning_indexer = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER", GGML_SYCL_LIGHTNING_INDEXER_DEFAULT);
        g_ggml_sycl_moe_mmv_rows = ggml_sycl_get_env("GGML_SYCL_MOE_MMV_ROWS", 0);
        if (g_ggml_sycl_moe_mmv_rows != 1 && g_ggml_sycl_moe_mmv_rows != 2 && g_ggml_sycl_moe_mmv_rows != 4) {
            g_ggml_sycl_moe_mmv_rows = 0;
        }
        g_ggml_sycl_moe_esimd = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 5);
        g_ggml_sycl_q8_0_mmv_tail = ggml_sycl_get_env("GGML_SYCL_Q8_0_MMV_TAIL", 1) != 0;
        g_ggml_sycl_q8_0_mmv_shapes = ggml_sycl_get_env("GGML_SYCL_Q8_0_MMV_SHAPES", 1) != 0;
        g_ggml_sycl_fuse_hc_pre = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_PRE", 2);
        g_ggml_sycl_upload_queue = ggml_sycl_get_env("GGML_SYCL_UPLOAD_QUEUE", -1);
        g_ggml_sycl_get_mem_api = ggml_sycl_get_env("GGML_SYCL_GET_MEM_API", MEMORY_API_TYPE_LEVEL_ZERO);
        if (g_ggml_sycl_use_level_zero_api == 0) {
            g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
            g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_SYCL;
        }

#ifdef SYCL_FLASH_ATTN
        g_ggml_sycl_enable_flash_attention = ggml_sycl_get_env("GGML_SYCL_ENABLE_FLASH_ATTN", 1);
#else
        g_ggml_sycl_enable_flash_attention = 0;
#endif

        g_ggml_sycl_usm_system = ggml_sycl_get_env("GGML_SYCL_USM_SYSTEM", 0);
        g_ggml_sycl_usm_system_place_on_gpu_device = ggml_sycl_get_env("GGML_SYCL_USM_SYSTEM_PLACE_ON_GPU_DEVICE", 1);
        g_ggml_sycl_reorder_on_load = ggml_sycl_get_env("GGML_SYCL_REORDER_ON_LOAD", 1);
        g_ggml_sycl_mem_save = ggml_sycl_get_env("GGML_SYCL_MEM_SAVE", GGML_SYCL_MEM_SAVE_DEFAULT);
        g_ggml_sycl_reorder_chunk_bytes = (size_t) std::max(1, ggml_sycl_get_env("GGML_SYCL_REORDER_CHUNK_KIB", 32 * 1024)) << 10;
        // GGML_SYCL_BMG_VRAM_CHECK is the former name
        g_ggml_sycl_vram_check =
            ggml_sycl_get_env("GGML_SYCL_VRAM_CHECK", ggml_sycl_get_env("GGML_SYCL_BMG_VRAM_CHECK", 1));
        g_ggml_sycl_enable_host_pinned_mem =
            ggml_sycl_get_env("GGML_SYCL_ENABLE_HOST_PINNED_MEM", 1);

        g_ggml_sycl_host_pinned_mem_2g =
            ggml_sycl_get_env("GGML_SYCL_HOST_PINNED_MEM_2G", 0) & g_ggml_sycl_enable_host_pinned_mem;
        g_ggml_sycl_upload_staging_slots = std::max(0, ggml_sycl_get_env("GGML_SYCL_UPLOAD_STAGING_SLOTS", 4));

        g_ggml_sycl_enable_sparse_fa  = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 1);
        g_ggml_sycl_fattn_tile_q8_0   = ggml_sycl_get_env("GGML_SYCL_FATTN_TILE_Q8_0", 0);
        g_ggml_sycl_fattn_prefer_vec  = ggml_sycl_get_env("GGML_SYCL_FATTN_PREFER_VEC", 0);
        g_ggml_sycl_debug_sparse_fa   = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);
        g_ggml_sycl_sparse_fa_margin  = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);

        GGML_SYCL_DEBUG("[SYCL] call ggml_check_sycl\n");

        GGML_LOG_INFO("Build with Macros:\n");
#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_DNNL: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_DNNL: no\n");
#endif

#if defined(GGML_SYCL_F16)
        GGML_LOG_INFO("  GGML_SYCL_F16: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_F16: no\n");
#endif

#if defined(GGML_SYCL_XMX_EMULATION)
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: yes (dpas and joint_matrix in software, slow)\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: no\n");
#endif

#if defined(GGML_SYCL_FORCE_MMQ)
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_XMX)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: no\n");
#endif

#if defined(GGML_SYCL_GRAPH)
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no\n");
#endif
#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: no\n");
#endif

        //Print the running environment variables for SYCL backend
        GGML_LOG_INFO("Running with Environment Variables:\n");
        GGML_LOG_INFO("  GGML_SYCL_DEBUG: %d\n", g_ggml_sycl_debug);
        GGML_LOG_INFO("  GGML_SYCL_DEV_DEBUG: %d\n", g_ggml_sycl_dev_debug);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s)\n", g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_DEVICE_EVENT_WAIT: %d\n", g_ggml_sycl_device_event_wait);
        GGML_LOG_INFO("  GGML_SYCL_ASYNC_COPY: %d (peer=%d l0_async=%d src_ring=%d)\n", g_ggml_sycl_async_copy,
                      (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_PEER) ? 1 : 0,
                      (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_L0) ? 1 : 0,
                      (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_SRC_RING) ? 1 : 0);
        GGML_LOG_INFO("  GGML_SYCL_COPY_RING_DEPTH: %d\n", g_ggml_sycl_copy_ring_depth);
        GGML_LOG_INFO("  GGML_SYCL_STAGING_RING: %d (%d MiB)\n", g_ggml_sycl_staging_ring, g_ggml_sycl_staging_mib);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_TYPES: 0x%x (elementwise=%d mul_add=%d moe_reduce=%d moe_glu_id=%d unary_mul_b=%d norm_scale=%d glu_ncols=%d flat_batch=%d)\n",
                      g_ggml_sycl_fuse_types,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_ELEMENTWISE) != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_MUL_ADD)     != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_MOE_REDUCE)  != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_MOE_GLU_ID)  != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_UNARY_MUL_B) != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_NORM_SCALE)  != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_GLU_NCOLS)   != 0,
                      (g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_FLAT_BATCH)  != 0);
        GGML_LOG_INFO("  GGML_SYCL_FLOAT_COMMUTATIVE: %d\n", g_ggml_sycl_float_commutative);
        GGML_LOG_INFO("  GGML_SYCL_KV_SOA: %d\n", g_ggml_sycl_kv_soa);
        GGML_LOG_INFO("  GGML_SYCL_KQ_MASK_BITS: %d (pack=%d tail=%d compact=%d)\n", g_ggml_sycl_kq_mask_bits,
                      g_ggml_sycl_kq_mask_bits ? 1 : 0, (g_ggml_sycl_kq_mask_bits & 2) ? 1 : 0,
                      (g_ggml_sycl_kq_mask_bits & 4) ? 1 : 0);
        GGML_LOG_INFO("  GGML_SYCL_MOE_MMV_ROWS: %d\n", g_ggml_sycl_moe_mmv_rows);
        GGML_LOG_INFO("  GGML_SYCL_MOE_ESIMD: %d\n", g_ggml_sycl_moe_esimd);
        GGML_LOG_INFO("  GGML_SYCL_Q8_0_MMV_TAIL: %d\n", g_ggml_sycl_q8_0_mmv_tail);
        GGML_LOG_INFO("  GGML_SYCL_Q8_0_MMV_SHAPES: %d\n", g_ggml_sycl_q8_0_mmv_shapes);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_HC_PRE: %d\n", g_ggml_sycl_fuse_hc_pre);
        GGML_LOG_INFO("  GGML_SYCL_UPLOAD_QUEUE: %d (-1 = on with the Level Zero v2 adapter)\n", g_ggml_sycl_upload_queue);
        GGML_LOG_INFO("  GGML_SYCL_WIDE_LOADS: 0x%x (hc=%d gdn=%d convert=%d)\n", g_ggml_sycl_wide_loads,
                      (g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_HC) != 0,
                      (g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_GDN) != 0,
                      (g_ggml_sycl_wide_loads & GGML_SYCL_WIDE_CONVERT) != 0);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER: %d\n", g_ggml_sycl_lightning_indexer);
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s)\n", g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#else
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#endif

#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: %d\n", g_ggml_sycl_enable_dnn);
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: DNN disabled by compile flag\n");
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#endif
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN_MAX_KV: %d\n", g_ggml_sycl_fa_onednn_max_kv);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_MKL_FA: %d\n", g_ggml_sycl_enable_mkl_fa);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS: %d\n", g_ggml_sycl_fa_dpas);
        GGML_LOG_INFO("  GGML_SYCL_FA_XMX: %d\n", g_ggml_sycl_fa_xmx);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE: %d\n", g_ggml_sycl_memtrace);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE_STEP: %d\n", g_ggml_sycl_memtrace_step);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_COMMU_FAST: %d\n", g_ggml_sycl_enable_commu_fast);
#ifdef SYCL_FLASH_ATTN
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d\n", g_ggml_sycl_enable_flash_attention);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d disabled by compile flag\n",
            g_ggml_sycl_enable_flash_attention);
#endif

#ifdef GGML_SYCL_GRAPH
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: %d\n", g_ggml_sycl_enable_graph);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_EVICTION_TIMEOUT: %d\n", g_ggml_sycl_graph_eviction_timeout);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_RECORD_THRESHOLD: %d\n", g_ggml_sycl_graph_record_threshold);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: graph disabled by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_OPT: %d\n", g_ggml_sycl_enable_optimize);
        GGML_LOG_INFO("  GGML_SYCL_MOE_REORDER: %d\n", g_ggml_sycl_moe_reorder);
        GGML_LOG_INFO("  GGML_SYCL_MOE_XMX: %d\n", g_ggml_sycl_moe_xmx);
        GGML_LOG_INFO("  GGML_SYCL_FUSED_GEMM: %d\n", g_ggml_sycl_fused_gemm);
        GGML_LOG_INFO("  GGML_SYCL_GROUPED_GEMM: %d\n", g_ggml_sycl_grouped_gemm);
        GGML_LOG_INFO("  GGML_SYCL_MMID_SCHED: %d\n", g_ggml_sycl_mmid_sched);
        GGML_LOG_INFO("  GGML_SYCL_MMVQ_WIDE: %d\n", g_ggml_sycl_mmvq_wide);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_QSA_FA_MASK: %d\n", g_ggml_sycl_fuse_qsa_fa_mask);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_QSA_LIVE: %d\n", g_ggml_sycl_fuse_qsa_live);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_QSA_KPOOL: %d\n", g_ggml_sycl_fuse_qsa_kpool);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_NORM_ROPE: %d\n", g_ggml_sycl_fuse_norm_rope);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_HC_FFN_TAIL: %d\n", g_ggml_sycl_fuse_hc_ffn_tail);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_CONV_WINDOW: %d\n", g_ggml_sycl_fuse_conv_window);
        GGML_LOG_INFO("  GGML_SYCL_GDN_STATE_STORE: %d\n", g_ggml_sycl_gdn_state_store);
        GGML_LOG_INFO("  GGML_SYCL_GDN_STATE_GATHER: %d\n", g_ggml_sycl_gdn_state_gather);
        GGML_LOG_INFO("  GGML_SYCL_QSA_FA_NO_READBACK: %d\n", g_ggml_sycl_qsa_fa_no_readback);
        GGML_LOG_INFO("  GGML_SYCL_SMALL_GEMM: %d\n", g_ggml_sycl_small_gemm);
        GGML_LOG_INFO("  GGML_SYCL_MV_FUSE: %d\n", g_ggml_sycl_mv_fuse);
        GGML_LOG_INFO("  GGML_SYCL_TOPK_MOE_RADIX: %d\n", g_ggml_sycl_topk_moe_radix);
        GGML_LOG_INFO("  GGML_SYCL_REORDER_TYPES: 0x%x (iq3_s=%d iq4_nl=%d q8_0=%d iq3_xxs=%d iq4_xs=%d q5_0=%d iq2_s=%d)\n",
                      g_ggml_sycl_reorder_types,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_S)  != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_NL) != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_Q8_0)   != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_XXS) != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_XS) != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_Q5_0) != 0,
                      (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ2_S) != 0);
        GGML_LOG_INFO("  GGML_SYCL_FA_MAX_MEM_MIB: %d\n", g_ggml_sycl_fa_max_mem_mib);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_TYPES: %d\n", g_ggml_sycl_xmx_gather_types);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_SHAPES: %d\n", g_ggml_sycl_xmx_gather_shapes);
        GGML_LOG_INFO("  GGML_SYCL_HWEMUL: %d\n", g_ggml_sycl_hwemul);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_precision]);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_required_precision]);

#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: %d\n", g_ggml_sycl_enable_vmm);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: virtual memory extension is not available\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FUSION: %d\n", g_ggml_sycl_enable_fusion);
        GGML_LOG_INFO("  GGML_SYCL_UPLOAD_STAGING_SLOTS: %d\n", g_ggml_sycl_upload_staging_slots);

#if defined(__INTEL_LLVM_COMPILER)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d (ncols=%d)\n", g_ggml_sycl_enable_esimd,
                      (g_ggml_sycl_enable_esimd & GGML_SYCL_ESIMD_NCOLS) != 0);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d disabled by compile flag\n", g_ggml_sycl_enable_esimd);
#endif
        GGML_LOG_INFO("  GGML_SYCL_ESIMD_Q8_0: %d\n", g_ggml_sycl_esimd_q8_0);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_XMX_ESIMD: %d\n", g_ggml_sycl_enable_xmx_esimd);
        GGML_LOG_INFO("  GGML_SYCL_XMX_MAX_COLS: %d\n", g_ggml_sycl_xmx_max_cols);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GLU_MAX_COLS: %d\n", g_ggml_sycl_xmx_glu_max_cols);

        GGML_LOG_INFO("  GGML_SYCL_PRIORITIZE_DMMV: %d\n", g_ggml_sycl_prioritize_dmmv);

        g_ggml_sycl_use_async_mem_op_requested = ggml_sycl_get_env("GGML_SYCL_USE_ASYNC_MEM_OP", 1);
        GGML_LOG_INFO("  GGML_SYCL_USE_ASYNC_MEM_OP: %d\n", g_ggml_sycl_use_async_mem_op_requested);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: %d\n", g_ggml_sycl_use_level_zero_api);
#else
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: Disable Level Zero API usage by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_USM_SYSTEM: 0x%x (alloc=%d mapped_weights=%d)\n",
                      g_ggml_sycl_usm_system,
                      (g_ggml_sycl_usm_system & GGML_SYCL_USM_SYSTEM_ALLOC)          != 0,
                      (g_ggml_sycl_usm_system & GGML_SYCL_USM_SYSTEM_MAPPED_WEIGHTS) != 0);
        GGML_LOG_INFO("  GGML_SYCL_USM_SYSTEM_PLACE_ON_GPU_DEVICE: %d\n", g_ggml_sycl_usm_system_place_on_gpu_device);
        GGML_LOG_INFO("  GGML_SYCL_REORDER_ON_LOAD: %d\n", g_ggml_sycl_reorder_on_load);
        GGML_LOG_INFO("  GGML_SYCL_MEM_SAVE: 0x%x\n", g_ggml_sycl_mem_save);
        GGML_LOG_INFO("  GGML_SYCL_VRAM_CHECK: %d\n", g_ggml_sycl_vram_check);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_HOST_PINNED_MEM: %d\n", g_ggml_sycl_enable_host_pinned_mem);
        GGML_LOG_INFO("  GGML_SYCL_HOST_PINNED_MEM_2G: %d\n", g_ggml_sycl_host_pinned_mem_2g);

        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA: %d\n", g_ggml_sycl_enable_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_FATTN_TILE_Q8_0: %d\n", g_ggml_sycl_fattn_tile_q8_0);
        GGML_LOG_INFO("  GGML_SYCL_FATTN_PREFER_VEC: %d\n", g_ggml_sycl_fattn_prefer_vec);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\n", g_ggml_sycl_debug_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_MARGIN: %d\n", g_ggml_sycl_sparse_fa_margin);

/* NOT REMOVE, keep it for next optimize for XMX.
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
#else
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
#endif
*/
#ifdef GGML_SYCL_GRAPH
        if (g_ggml_sycl_enable_graph) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_limited_graph)) {
                    GGML_LOG_WARN("SYCL device %u does not support SYCL graphs\n", i);
                }
            }
        }

        // Async USM allocation/free is also useful outside the graph path: it avoids the host waits in the reorder
        // staging path while preserving queue ordering semantics. Graph support still depends on the extension being
        // available, but it no longer needs to control the non-graph fast path.
#if SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
        g_ggml_sycl_use_async_mem_op = g_ggml_sycl_use_async_mem_op_requested || g_ggml_sycl_enable_graph;
        if (g_ggml_sycl_use_async_mem_op) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_async_memory_alloc)) {
                    g_ggml_sycl_use_async_mem_op = 0;
                    break;
                }
            }
        }
#endif
#endif
        if (CHECK_TRY_ERROR(g_all_sycl_device_count =
                            dpct::dev_mgr::instance().device_count()) != 0) {
            initialized = true;
            g_sycl_loaded = false;
            return;
        }
        GGML_ASSERT(g_all_sycl_device_count <= GGML_SYCL_MAX_DEVICES);

        initialized = true;
        g_sycl_loaded = true;
        ggml_backend_sycl_print_sycl_devices();
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/*
device_index: device index from 0 to n (continue numbers).
    It is used for device select/set in SYCL backend internal data structure.
*/
inline void check_allow_gpu_index(const int device_index) {
  if (device_index >= ggml_sycl_info().device_count) {
    char error_buf[256];
    snprintf(
        error_buf,
        sizeof(error_buf),
        "%s error: device_index:%d is out of range: [0-%d]",
        __func__,
        device_index,
        ggml_sycl_info().device_count - 1);
    GGML_LOG_ERROR("%s\n", error_buf);
    assert(false);
  }
}

GGML_API void ggml_backend_sycl_get_gpu_list(int *id_list, int max_len) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_gpu_list\n");
    for(int i=0;i<max_len;i++) id_list[i] = -1;

    for (int i=0;i< ggml_sycl_info().device_count;i++){
        if (i>=max_len) break;
        id_list[i] = i;
    }
    return;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void free_aligned_mem_host(void * memblock) {
#ifdef _WIN32
    _aligned_free(memblock);
#else
    free(memblock);
#endif
}

// sycl buffer

// Freeing pinned host memory makes the driver wait until every device sharing the context has finished
// all queued work, so a free during pipelined prefill drains the pipeline (measured 1.35 s on a 13k prompt).
// Pinned blocks are therefore only freed when no queue on any device has work left.
static bool ggml_sycl_all_queues_idle();

// A byte ring of pinned memory for host uploads, one per device. An upload waits only for the oldest
// uploads whose bytes it reuses. Each copy is queued behind all earlier work on the device, and in
// pipeline mode that includes a wait on another device, so a small ring stalls the host thread that
// feeds every device. The ring belongs to the device rather than to a buffer: compute buffers are
// reallocated per request, and a new ring would have to grow, and drop its old blocks, all over again.
struct ggml_sycl_host_staging {
    // Chunked so the host copy of one chunk runs while the previous chunk is still on the wire.
    static constexpr size_t chunk_max = 8*1024*1024;
    static constexpr size_t first_cap = 64*1024*1024;

    struct entry {
        size_t      off;
        size_t      size;
        sycl::event ev;
    };
    std::mutex        mtx;
    char *            data = nullptr;
    size_t            cap  = 0;
    size_t            head = 0;
    std::deque<entry> used;  // oldest first
    // blocks left behind by a growth, freed once no device has work queued
    std::vector<char *> retired;
    // the newest upload out of a retired block; uploads are in order, so the older ones are done with it
    std::optional<sycl::event> retired_last;

    void free_retired_if_idle(sycl::queue & q) {
        if (retired.empty() || !ggml_sycl_all_queues_idle()) {
            return;
        }
        for (char * p : retired) {
            sycl::free(p, q);
        }
        retired.clear();
    }

    // waits for every queued upload; a buffer must not be freed while one may still write to it
    void wait_all() {
        if (retired_last) {
            retired_last->wait_and_throw();
            retired_last.reset();
        }
        for (auto & e : used) {
            e.ev.wait_and_throw();
        }
        used.clear();
    }
};

// Never freed: the blocks live until the process exits, and a static destructor would run after the SYCL
// runtime is gone.
static ggml_sycl_host_staging & ggml_sycl_upload_staging(int device) {
    static ggml_sycl_host_staging * stg = new ggml_sycl_host_staging[GGML_SYCL_MAX_DEVICES];
    return stg[device];
}

struct ggml_backend_sycl_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    queue_ptr stream;
    std::string name;
    device_opt_feature opt_feature;
    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    bool is_usm_system;
    // 16-bit copies of f32 weights for the one-token mat-vecs (GGML_SYCL_F32_MV_TYPES)
    std::unordered_map<const ggml_tensor *, void *> mv16_copies;

    ggml_backend_sycl_buffer_context(int device, void * dev_ptr, queue_ptr stream, bool is_usm_system) :
        device(device), dev_ptr(dev_ptr), stream(stream), is_usm_system(is_usm_system) {
            check_allow_gpu_index(device);
            name = (GGML_SYCL_NAME + std::to_string(device));
            opt_feature = ggml_sycl_info().devices[device].opt_feature;
        }

    ~ggml_backend_sycl_buffer_context() {
        {
            auto & stg = ggml_sycl_upload_staging(device);
            std::lock_guard<std::mutex> lock(stg.mtx);
            stg.wait_all();
        }
        for (auto & c : mv16_copies) {
            SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(c.second, *stream)));
        }
        if (dev_ptr != nullptr) {
            ggml_sycl_set_device(device);
            if (is_usm_system)
                free_aligned_mem_host(dev_ptr);
            else
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(dev_ptr, *stream)));
        }

        //release extra used by tensors
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra);
        }

    }
};

struct ggml_backend_sycl_buffer_type_context {
    int device;
    std::string name;

    // each buffer type has its own stream
    queue_ptr stream = nullptr;

    // weights are written in the reordered layout, see ggml_sycl_reorders_on_load()
    bool reorder = false;
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft);

static bool ggml_backend_buffer_is_sycl(ggml_backend_buffer_t buffer) {
    return buffer->buft->iface.get_name == ggml_backend_sycl_buffer_type_get_name;
}

static bool ggml_backend_sycl_buft_is_reorder(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_sycl_buffer_type_get_name &&
           static_cast<const ggml_backend_sycl_buffer_type_context *>(buft->context)->reorder;
}

inline bool ggml_sycl_supports_reorder_mul_mat_sycl(enum ggml_type type);
inline bool ggml_sycl_supports_reorder_mmvq(enum ggml_type type);
static bool ggml_sycl_has_reorder_planes(ggml_type type);
static const ggml_tensor * ggml_sycl_moe_slice_root(const ggml_tensor * t);
static bool ggml_sycl_moe_cache_reorders_type(ggml_type type);
static inline bool ggml_sycl_mul_mat_id_reorders_type(enum ggml_type type);

// the shape and alignment the kernels need to read reordered expert slices
static bool ggml_sycl_expert_slices_fit_reorder(const ggml_tensor * t) {
    // The MXFP4 reorder kernels use 8-byte vector loads, so every expert slice must stay aligned.
    if (t->type == GGML_TYPE_MXFP4 && (t->nb[2] % 16 != 0 || (uintptr_t) t->data % 16 != 0)) {
        return false;
    }
    // The grouped GEMM loads reordered Q3_K qs and hmask as 16-byte vectors.
    if (t->type == GGML_TYPE_Q3_K && ((t->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) t->data % 16 != 0)) {
        return false;
    }
    return ggml_is_contiguous(t) && t->ne[3] == 1 && t->nb[2] <= INT_MAX;
}

// The weights a reorder buffer holds in the reordered layout: 2D (MUL_MAT) or 3D (MUL_MAT_ID, each expert slice on its
// own), and of a type whose reordered layout every path of that op reads.
static bool ggml_sycl_reorders_on_load(int device, const ggml_tensor * t) {
    if (!g_ggml_sycl_enable_optimize || !ggml_sycl_info().devices[device].opt_feature.reorder || t->view_src != nullptr ||
        t->ne[3] != 1 || !ggml_is_contiguous(t) || !ggml_sycl_has_reorder_planes(t->type)) {
        return false;
    }
    if (t->ne[2] > 1) {
        return ggml_sycl_mul_mat_id_reorders_type(t->type) && ggml_sycl_expert_slices_fit_reorder(t);
    }
    if (ggml_sycl_dense_mv_supports_type(t->type)) {
        // measured on Xe2 only
        return g_ggml_sycl_enable_esimd && t->ne[0] % 256 == 0 &&
               ggml_sycl_xmx_supports_arch(ggml_sycl_info().devices[device].hw_info.arch);
    }
    return ggml_sycl_supports_reorder_mmvq(t->type) &&
           (!g_ggml_sycl_prioritize_dmmv || ggml_sycl_supports_reorder_mul_mat_sycl(t->type));
}

// Xe2 reads a weight about 1.4% slower if a copy from the host wrote it last than after any write on the device, even
// with the same bytes. So write it once more in place.
static void ggml_sycl_rewrite_on_device(const ggml_tensor * weight, dpct::queue_ptr stream) {
    uint64_t * x = (uint64_t *) weight->data;
    stream->parallel_for(sycl::range<1>(ggml_nbytes(weight) / sizeof(uint64_t)), [=](sycl::id<1> i) {
        volatile uint64_t * p = x + i[0]; // volatile: keep the store
        *p = *p;
    });
}

// Pages of a system allocation that a copy wrote stay in host memory. The GPU then reads them over PCIe for each
// token, or takes slow page faults on the first one.
static void ggml_sycl_place_on_gpu_device(const ggml_tensor * weight, dpct::queue_ptr stream) {
    const ggml_backend_buffer_t buffer = weight->view_src ? weight->view_src->buffer : weight->buffer;
    if (!g_ggml_sycl_usm_system_place_on_gpu_device || !buffer || !ggml_backend_buffer_is_sycl(buffer) ||
        !static_cast<const ggml_backend_sycl_buffer_context *>(buffer->context)->is_usm_system) {
        return;
    }
    // the driver moves blocks of 2 MiB, the first and last one can be shared with other tensors
    const uintptr_t base  = (uintptr_t) ggml_backend_buffer_get_base(buffer);
    const uintptr_t end   = base + ggml_backend_buffer_get_size(buffer);
    const uintptr_t first = std::max(base, (uintptr_t) weight->data / MEM_SIZE_2M * MEM_SIZE_2M);
    const uintptr_t last  = std::min(end, GGML_PAD((uintptr_t) weight->data + ggml_nbytes(weight), (uintptr_t) MEM_SIZE_2M));
    // the runtime starts the prefetch with the next command on this queue
    SYCL_CHECK(CHECK_TRY_ERROR(stream->prefetch((const void *) first, last - first)));
}

static void ggml_sycl_upload_join_all();

static void
ggml_backend_sycl_buffer_free_buffer(ggml_backend_buffer_t buffer) try {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);
    ggml_sycl_upload_join_all();

    delete ctx;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void * ggml_backend_sycl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status
ggml_backend_sycl_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                     ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        if (ggml_backend_sycl_buft_is_reorder(buffer->buft) && ggml_sycl_moe_slice_root(tensor)) {
            tensor->extra = tensor->view_src->extra; // whole expert slices have the layout of the weight
        }
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_backend_sycl_buft_is_reorder(buffer->buft) && ggml_sycl_reorders_on_load(ctx->device, tensor)) {
        ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
        extra->optimized_feature.set_reordered(tensor->type);
        tensor->extra = extra;
        ctx->tensor_extras.push_back(extra);
        return GGML_STATUS_SUCCESS;
    }

    // a compute buffer copy of a host weight (e.g. -ncmoe experts offloaded for prompt processing) is
    // refilled in the normal layout before every run, so reordering it is wasted work
    if (g_ggml_sycl_enable_optimize && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // set reorder extra buffer based on supported type
        switch (tensor->type) {
            case GGML_TYPE_IQ3_XXS:
                if (!(g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_S) &&
                    !(tensor->ne[2] > 1 && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_XXS))) {
                    break;
                }
                [[fallthrough]];
            case GGML_TYPE_IQ3_S:
                if (tensor->type == GGML_TYPE_IQ3_S && !(g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_S)) {
                    break;
                }
                [[fallthrough]];
            case GGML_TYPE_IQ4_NL:
                if (tensor->type == GGML_TYPE_IQ4_NL && !(g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_NL)) {
                    break;
                }
                [[fallthrough]];
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_IQ2_S:
                // MoE expert weights only, like iq4_xs below
                if ((tensor->type == GGML_TYPE_Q5_0 || tensor->type == GGML_TYPE_IQ2_S) &&
                    (tensor->ne[2] <= 1 ||
                     !(g_ggml_sycl_reorder_types &
                       (tensor->type == GGML_TYPE_Q5_0 ? GGML_SYCL_REORDER_Q5_0 : GGML_SYCL_REORDER_IQ2_S)))) {
                    break;
                }
                [[fallthrough]];
            case GGML_TYPE_IQ4_XS:
                if (tensor->type == GGML_TYPE_IQ4_XS &&
                    (tensor->ne[2] <= 1 || !(g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_XS))) {
                    break;
                }
                [[fallthrough]];
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_MXFP4:{
                // a compute buffer copy of a host weight (e.g. -ncmoe experts offloaded for prompt processing) is
                // refilled in the normal layout before every run, so reordering it is wasted work
                if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                    break;
                }
                ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
                tensor->extra                 = extra;
                ctx->tensor_extras.push_back(extra);
                // llama.cpp names the KV cache tensors cache_k_l* / cache_v_l*; nothing else in
                // a non-weight buffer carries that prefix. The QSA indexer cache (cache_idx_*) is
                // written and read in half rows (raw | pooled key), less than a span, so it stays canonical
                if (strncmp(tensor->name, "cache_", 6) == 0 && strncmp(tensor->name, "cache_idx_", 10) != 0 &&
                    ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    ggml_sycl_kv_soa_mark(tensor);
                }
                break;
            }
            default:
                break;
        }
    }

    // The causal mask is f16, so the quantized switch above never sees it, and it lives in a compute
    // buffer, which the switch skips: marking it must not depend on that condition. An unmarked mask
    // is written dense, and get_alloc_size may already have sized it for the packed form.
    if (tensor->type == GGML_TYPE_F16 && ggml_sycl_kq_mask_eligible(tensor)) {
        ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
        tensor->extra                 = extra;
        ctx->tensor_extras.push_back(extra);
        ggml_sycl_kq_mask_mark(tensor);
    }

    if (ggml_is_quantized(tensor->type)) {
        // initialize padding to 0 to avoid possible NaN values
        size_t original_size = ggml_nbytes(tensor);
        size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size && tensor->view_src == nullptr) {
            // The kernels that may read the padding run later on this in-order queue, and uploads only write
            // [0, original_size), so a compute buffer need not wait. The scheduler places its packed split inputs
            // again for every graph, and a wait there drained the device pipeline once per ubatch
            sycl::event ev = ctx->stream->memset((char *) tensor->data + original_size, 0, padded_size - original_size);
            if (ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                SYCL_CHECK(CHECK_TRY_ERROR(ev.wait()));
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// The MoE reorder layouts a host-side transfer can permute back: per type, the reorder streams in order, each
// `size` bytes a block taken from byte `aos` of the canonical block. Other readers of these weights get the
// canonical bytes back (ggml_sycl_moe_check_consumers).
struct ggml_sycl_moe_stream {
    size_t size;
    size_t aos;
};

// Only device cache copies support planes with two fields.
static int ggml_sycl_moe_planes(ggml_type type, ggml_sycl_moe_plane * p, bool host = false) {
    int count = 0;
    fg_visit_type(type, true, [&](auto tag) {
        using layout = fg_soa_layout<typename decltype(tag)::type>;
        if (layout::use == fg_soa_use::host || (!host && layout::use == fg_soa_use::cache)) {
            count = layout::nstreams;
            std::copy_n(layout::planes, count, p);
        }
    });
    return count;
}

static int ggml_sycl_moe_streams(ggml_type type, ggml_sycl_moe_stream * st) {
    ggml_sycl_moe_plane planes[4];
    const int count = ggml_sycl_moe_planes(type, planes, true);
    for (int i = 0; i < count; ++i) {
        GGML_ASSERT(planes[i].n_seg == 1);
        st[i] = { planes[i].size[0], planes[i].aos[0] };
    }
    return count;
}

static bool ggml_sycl_moe_restorable_type(ggml_type type) {
    ggml_sycl_moe_plane planes[4];
    return ggml_sycl_moe_planes(type, planes, true) > 0;
}

// The planes of every reordered weight layout, dense or MoE. A dense weight is laid out like one expert slice
static int ggml_sycl_reorder_planes(ggml_type type, ggml_sycl_moe_plane * p) {
    // the types below are not in fg_soa_layout, the fused GEMM reads only their canonical blocks
#define PLANE(block, member) { 1, { offsetof(block, member), 0 }, { sizeof(block::member), 0 } }
    switch (type) {
        case GGML_TYPE_Q4_0:
            p[0] = PLANE(block_q4_0, qs);
            p[1] = PLANE(block_q4_0, d);
            return 2;
        case GGML_TYPE_Q4_1:
            p[0] = PLANE(block_q4_1, qs);
            p[1] = PLANE(block_q4_1, dm);
            return 2;
        case GGML_TYPE_Q5_1:
            p[0] = PLANE(block_q5_1, qs);
            p[1] = PLANE(block_q5_1, qh);
            p[2] = PLANE(block_q5_1, dm);
            return 3;
        case GGML_TYPE_IQ2_XS:
            p[0] = PLANE(block_iq2_xs, qs);
            p[1] = PLANE(block_iq2_xs, scales);
            p[2] = PLANE(block_iq2_xs, d);
            return 3;
        default:
            break;
    }
#undef PLANE
    int count = 0;
    fg_visit_type(type, true, [&](auto tag) {
        using layout = fg_soa_layout<typename decltype(tag)::type>;
        count = layout::nstreams;
        std::copy_n(layout::planes, count, p);
    });
    return count;
}

static bool ggml_sycl_has_reorder_planes(ggml_type type) {
    ggml_sycl_moe_plane planes[4];
    return ggml_sycl_reorder_planes(type, planes) > 0;
}

// Copy one plane field of n blocks between the canonical blocks and the plane. N: bytes of the field, 0 if not constant
template <bool TO_PLANE, size_t N>
static void ggml_sycl_copy_plane_fields(char * plane, char * blocks, size_t stride, const ggml_sycl_moe_plane & p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        char * block = blocks + i * stride;
        for (int s = 0; s < p.n_seg; ++s) {
            const size_t size = N ? N : p.size[s];
            memcpy(TO_PLANE ? plane : block + p.aos[s], TO_PLANE ? block + p.aos[s] : plane, size);
            plane += size;
        }
    }
}

template <bool TO_PLANE>
static void ggml_sycl_copy_plane(char * plane, char * blocks, size_t stride, const ggml_sycl_moe_plane & p, size_t n) {
    switch (p.n_seg == 1 ? p.size[0] : 0) {
        case 2:   return ggml_sycl_copy_plane_fields<TO_PLANE, 2>  (plane, blocks, stride, p, n);
        case 4:   return ggml_sycl_copy_plane_fields<TO_PLANE, 4>  (plane, blocks, stride, p, n);
        case 12:  return ggml_sycl_copy_plane_fields<TO_PLANE, 12> (plane, blocks, stride, p, n);
        case 16:  return ggml_sycl_copy_plane_fields<TO_PLANE, 16> (plane, blocks, stride, p, n);
        case 32:  return ggml_sycl_copy_plane_fields<TO_PLANE, 32> (plane, blocks, stride, p, n);
        case 64:  return ggml_sycl_copy_plane_fields<TO_PLANE, 64> (plane, blocks, stride, p, n);
        case 128: return ggml_sycl_copy_plane_fields<TO_PLANE, 128>(plane, blocks, stride, p, n);
        default:  return ggml_sycl_copy_plane_fields<TO_PLANE, 0>  (plane, blocks, stride, p, n);
    }
}

// Write bytes [begin, begin + size) of the reordered layout of one slice, read from its canonical blocks
static void ggml_sycl_reorder_fill(char * dst, const char * canonical, ggml_type type, size_t nblocks, size_t begin, size_t size) {
    ggml_sycl_moe_plane planes[4];
    const int    n_planes = ggml_sycl_reorder_planes(type, planes);
    const size_t stride   = ggml_type_size(type);
    const size_t end      = begin + size;
    char *       blocks   = const_cast<char *>(canonical);  // only read
    size_t start = 0;
    for (int f = 0; f < n_planes; ++f) {
        const size_t n    = planes[f].size[0] + planes[f].size[1];
        const size_t stop = std::min(end, start + nblocks * n);
        size_t       pos  = std::max(begin, start);
        while (pos < stop) {
            const size_t ib   = (pos - start) / n;
            const size_t skip = (pos - start) % n;
            const size_t full = skip == 0 ? (stop - pos) / n : 0;
            if (full > 0) {
                ggml_sycl_copy_plane<true>(dst + (pos - begin), blocks + ib * stride, stride, planes[f], full);
                pos += full * n;
            } else {
                // a field that a chunk border cuts
                char field[QK_K];
                GGML_ASSERT(n <= sizeof(field));
                ggml_sycl_copy_plane<true>(field, blocks + ib * stride, stride, planes[f], 1);
                const size_t part = std::min(n - skip, stop - pos);
                memcpy(dst + (pos - begin), field + skip, part);
                pos += part;
            }
        }
        start += nblocks * n;
    }
    GGML_ASSERT(start == nblocks * stride);
}

// the same for a whole weight, where each expert slice has its own planes
static void ggml_sycl_reorder_fill(char * dst, const char * canonical, const ggml_tensor * weight, size_t begin, size_t size) {
    const size_t slice   = weight->ne[2] > 1 ? weight->nb[2] : ggml_nbytes(weight);
    const size_t nblocks = slice / ggml_type_size(weight->type);
    const size_t end     = begin + size;
    for (size_t pos = begin; pos < end;) {
        const size_t start = pos / slice * slice;
        const size_t n     = std::min(end, start + slice) - pos;
        ggml_sycl_reorder_fill(dst + (pos - begin), canonical + start, weight->type, nblocks, pos - start, n);
        pos += n;
    }
}

// The weight a view of whole expert slices reads, the view itself if it is not a view, nullptr for any other
// view. The MoE cache gives the matmuls such views of its banks, so the view shares the layout of the bank
static const ggml_tensor * ggml_sycl_moe_slice_root(const ggml_tensor * t) {
    const ggml_tensor * r = t->view_src;
    if (r == nullptr) {
        return t;
    }
    if (r->view_src != nullptr || r->ne[2] <= 1 || r->ne[3] != 1 || t->ne[3] != 1 || t->type != r->type ||
        t->ne[0] != r->ne[0] || t->ne[1] != r->ne[1] || t->nb[1] != r->nb[1] || t->nb[2] != r->nb[2] ||
        t->view_offs % r->nb[2] != 0) {
        return nullptr;
    }
    return r;
}

// The types whose experts the MoE cache holds in the reordered layout. For the others, converting each uploaded expert
// costs more than their reordered kernels gain.
static bool ggml_sycl_moe_cache_reorders_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
            return true;
        default:
            return false;
    }
}

static const ggml_tensor * ggml_sycl_moe_reordered_owner(const ggml_tensor * tensor) {
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    if (!ggml_sycl_has_reorder_planes(tensor->type) || !tensor->buffer || !ggml_backend_buffer_is_sycl(tensor->buffer)) {
        return nullptr;
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(tensor->extra);
    return extra && extra->optimized_feature.is_reordered() ? tensor : nullptr;
}

static void ggml_sycl_moe_weight_transfer(const ggml_tensor * tensor, void * data, size_t offset, size_t size, bool write) {
    const ggml_tensor * owner = ggml_sycl_moe_reordered_owner(tensor);
    GGML_ASSERT(owner);
    const size_t view_offset = (const char *) tensor->data - (const char *) owner->data;
    const size_t nbytes = ggml_nbytes(owner);
    GGML_ASSERT(view_offset <= nbytes && offset <= nbytes - view_offset && size <= nbytes - view_offset - offset);
    offset += view_offset;
    if (size == 0) {
        return;
    }
    const size_t slice_bytes = owner->ne[2] > 1 ? owner->nb[2] : nbytes;
    const size_t block_bytes = ggml_type_size(owner->type);
    GGML_ASSERT(slice_bytes > 0 && slice_bytes % block_bytes == 0);
    const size_t nblocks = slice_bytes / block_bytes;
    ggml_sycl_moe_plane planes[4];
    const int n_planes = ggml_sycl_reorder_planes(owner->type, planes);
    GGML_ASSERT(n_planes > 0);
    auto * ctx = static_cast<ggml_backend_sycl_buffer_context *>(owner->buffer->context);
    ggml_sycl_set_device(ctx->device);
    std::vector<uint8_t> packed(slice_bytes);
    std::vector<uint8_t> canonical(slice_bytes);
    auto permute = [&](bool to_soa) {
        size_t plane = 0;
        for (int f = 0; f < n_planes; ++f) {
            char * soa    = (char *) packed.data() + plane;
            char * blocks = (char *) canonical.data();
            if (to_soa) {
                ggml_sycl_copy_plane<true>(soa, blocks, block_bytes, planes[f], nblocks);
            } else {
                ggml_sycl_copy_plane<false>(soa, blocks, block_bytes, planes[f], nblocks);
            }
            plane += nblocks * (planes[f].size[0] + planes[f].size[1]);
        }
        GGML_ASSERT(plane == slice_bytes);
    };
    for (size_t start = offset - offset % slice_bytes; start < offset + size; start += slice_bytes) {
        GGML_ASSERT(slice_bytes <= nbytes - start);
        auto * device = (uint8_t *) owner->data + start;
        SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream->memcpy(packed.data(), device, slice_bytes).wait()));
        permute(false);
        const size_t begin = std::max(start, offset);
        const size_t end = std::min(start + slice_bytes, offset + size);
        auto * host = (uint8_t *) data + begin - offset;
        auto * bytes = (uint8_t *) canonical.data() + begin - start;
        if (write) {
            memcpy(bytes, host, end - begin);
            permute(true);
            SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream->memcpy(device, packed.data(), slice_bytes).wait()));
        } else {
            memcpy(host, bytes, end - begin);
        }
    }
}

// GGML_SYCL_UPLOAD_QUEUE: staged uploads go on a separate in-order queue per device. On the Level
// Zero v2 adapter a copy enqueued behind a barrier that waits on another device's event blocks the
// host until that event completes, which serializes pipeline parallelism (the compute queues of all
// devices but the first carry such barriers). The upload queue never receives one, so it never has a
// foreign dependency. Both directions are ordered with same-device events, so the semantics are those
// of the single queue: an upload starts after the work already queued on the compute queue (an
// earlier ubatch may still read the old bytes), and the compute queue waits for the uploads before it
// runs anything else.
struct ggml_sycl_upload_queue_state {
    sycl::queue * q       = nullptr;
    sycl::queue * compute = nullptr;
    sycl::event   last;
    bool          pending = false;
};
static ggml_sycl_upload_queue_state g_ggml_sycl_upload_q[GGML_SYCL_MAX_DEVICES];

// -1 (default): only on the v2 adapter, the one that needs it. On the v1 adapter a second queue
// costs the overlap instead (pipelined pp32k 1598 -> 818 on qwen4exp), so it stays off there.
static bool ggml_sycl_use_upload_queue(const sycl::queue & q) {
    static const bool use = [&] {
        if (g_ggml_sycl_upload_queue >= 0) {
            return g_ggml_sycl_upload_queue != 0;
        }
        const std::string platform = q.get_device().get_platform().get_info<sycl::info::platform::name>();
        return platform.find("Level-Zero V2") != std::string::npos;
    }();
    return use;
}

static sycl::event ggml_sycl_upload_memcpy(int device, sycl::queue & compute, void * dst, const void * src, size_t n) {
    ggml_sycl_upload_queue_state & u = g_ggml_sycl_upload_q[device];
    if (u.q == nullptr) {
        u.q = new sycl::queue(compute.get_context(), compute.get_device(), sycl::property::queue::in_order{});
    }
    u.compute = &compute;
    const std::optional<sycl::event> tail = compute.ext_oneapi_get_last_event();
    u.last    = tail ? u.q->memcpy(dst, src, n, *tail) : u.q->memcpy(dst, src, n);
    u.pending = true;
    return u.last;
}

// order the compute queue after the uploads; called before anything else is queued on the device
static void ggml_sycl_upload_join(int device) {
    ggml_sycl_upload_queue_state & u = g_ggml_sycl_upload_q[device];
    if (u.pending) {
        u.compute->ext_oneapi_submit_barrier({ u.last });
        u.pending = false;
    }
}

static void ggml_sycl_upload_join_all() {
    for (int d = 0; d < GGML_SYCL_MAX_DEVICES; ++d) {
        ggml_sycl_upload_join(d);
    }
}

static bool ggml_sycl_all_queues_idle() {
    for (int d = 0; d < ggml_sycl_info().device_count; ++d) {
        const ggml_sycl_upload_queue_state & u = g_ggml_sycl_upload_q[d];
        if ((u.q != nullptr && !u.q->ext_oneapi_empty()) || !dpct::get_device(d).default_queue().ext_oneapi_empty()) {
            return false;
        }
    }
    return true;
}

static void ggml_backend_sycl_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // a whole weight of a reorder buffer goes through the staging below, which writes it in the reordered layout
    const bool reorder = ggml_backend_sycl_buft_is_reorder(buffer->buft) && ggml_sycl_moe_reordered_owner(tensor) == tensor &&
                         offset == 0 && size == ggml_nbytes(tensor);
    if (!reorder && ggml_sycl_moe_reordered_owner(tensor)) {
        ggml_sycl_moe_weight_transfer(tensor, const_cast<void *>(data), offset, size, true);
        return;
    }
    // A caller always hands over canonical bytes (a session file has to be readable by any build),
    // so permute into span order here rather than making every writer aware of the layout. The
    // staging loop below memcpy()s out of this buffer on the host, so the local outlives the copy.
    // The producer always hands over a dense f16 mask; pack it here so only the bits are sent.
    std::vector<char> mask_buf;
    // a compact mask is allocated at its packed size: one that was not marked would be written dense, past its allocation
    GGML_ASSERT((tensor->view_src != nullptr || ggml_sycl_kq_mask_is_bits(tensor) ||
                 offset + size <= ggml_backend_buffer_get_alloc_size(buffer, tensor)) &&
                "set_tensor past the allocation; an unmarked compact KQ mask?");
    if (ggml_sycl_kq_mask_is_bits(tensor)) {
        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor) &&
                    "a packed mask must be written whole; see kq-mask-bits.hpp");
        const int64_t nrows = ggml_nelements(tensor) / tensor->ne[0];
        mask_buf.resize(ggml_sycl_kq_mask_row_bytes(tensor->ne[0]) * nrows);
        bool packed;
        {
            ggml_sycl_pipe_trace_scope pack_scope("PACK", ((ggml_backend_sycl_buffer_context *) buffer->context)->device, tensor->name, size);
            packed = ggml_sycl_kq_mask_pack(mask_buf.data(), data, tensor->ne[0], nrows);
        }
        if (packed) {
            data = mask_buf.data();
            size = mask_buf.size();
        } else {
            // a value one bit cannot hold: this upload stays dense, and its readers see that.
            // Later allocations stay dense too, but one already compacted has no room for it
            ggml_sycl_kq_mask_compact_veto("an upload holds values other than 0 and -inf", tensor->name);
            if (ggml_sycl_kq_mask_is_compact(tensor)) {
                GGML_ABORT("compact KQ mask %s was handed values other than 0 and -inf; "
                           "run without GGML_SYCL_KQ_MASK_BITS bit 2", tensor->name);
            }
            static_cast<ggml_tensor_extra_gpu *>(tensor->extra)->optimized_feature.layout.kind =
                GGML_SYCL_LAYOUT_CANONICAL;
        }
    }

    const bool soa = ggml_sycl_kv_is_soa(tensor);
    GGML_ASSERT((!soa || ggml_sycl_kv_soa_range_ok(offset, size)) &&
                "a SoA KV write must cover whole spans; see kv-soa.hpp");
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_pipe_trace_scope trace_scope("SET", ctx->device, tensor->name, size);
    ggml_sycl_set_device(ctx->device);

    queue_ptr stream = ctx->stream;
    // The host reads the source with a plain memcpy, so the device never DMAs straight out of
    // mmap()ed pages - the reason the old path bounced through a malloc'd buffer. The block is
    // pinned and reused, and the chunks pipeline instead of draining the queue once per tensor.
    // Ordering holds because this is the same in-order queue the device computes on.
    auto & stg = ggml_sycl_upload_staging(ctx->device);
    std::lock_guard<std::mutex> stg_lock(stg.mtx);
    // graph inputs are uploaded every ubatch, and in pipeline mode several ubatches are in flight
    const bool   ring    = g_ggml_sycl_staging_ring != 0;
    const bool   compute = ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    const size_t slots   = std::max(1, g_ggml_sycl_upload_staging_slots);
    const size_t max_cap = ring && compute ? (size_t) g_ggml_sycl_staging_mib << 20 : slots * stg.chunk_max;
    if (g_ggml_sycl_upload_staging_slots > 0 && stg.data == nullptr) {
        const size_t cap = std::min(max_cap, stg.first_cap);
        stg.data = (char *) sycl::malloc_host(cap, *stream);
        stg.cap  = stg.data != nullptr ? cap : 0;
    }
    if (g_ggml_sycl_upload_staging_slots > 0 && stg.data != nullptr) {
        stg.free_retired_if_idle(*stream);
        auto done = [](const sycl::event & ev) {
            return ev.get_info<sycl::info::event::command_execution_status>() ==
                   sycl::info::event_command_status::complete;
        };
        // forget finished uploads, so the list stays as short as what is in flight
        while (!stg.used.empty() && done(stg.used.front().ev)) {
            stg.used.pop_front();
        }
        // whether reusing [lo, hi) would have to wait for an upload
        auto busy = [&](size_t lo, size_t hi) {
            for (const auto & e : stg.used) {
                if (e.off < hi && e.off + e.size > lo && !done(e.ev)) {
                    return true;
                }
            }
            return false;
        };
        // wait for, and forget, the oldest uploads that overlap [lo, hi)
        auto claim = [&](size_t lo, size_t hi) {
            while (!stg.used.empty() && stg.used.front().off < hi && stg.used.front().off + stg.used.front().size > lo) {
                if (!done(stg.used.front().ev)) {
                    ggml_sycl_pipe_trace_scope slot_scope("SLOTW", ctx->device, tensor->name, hi - lo);
                    stg.used.front().ev.wait_and_throw();
                }
                stg.used.pop_front();
            }
        };
        char *       dst       = (char *) tensor->data + offset;
        const char * src       = (const char *) data;
        size_t       remaining = size;
        // a SoA chunk must hold whole spans, as the permute works one span at a time
        const size_t align = soa ? ggml_sycl_q8_0_access<GGML_SYCL_LAYOUT_SOA_SPAN>::span_size : 1;
        while (remaining > 0) {
            const size_t chunk_max = std::min(stg.chunk_max, stg.cap / slots) / align * align;
            const size_t chunk     = std::min(remaining, chunk_max);
            // the legacy mode spends a whole slot on every chunk
            const size_t span      = ring ? GGML_PAD(chunk, 256) : chunk_max;
            const bool   wrap      = stg.head + span > stg.cap;
            const bool   blocks    = wrap ? busy(stg.head, stg.cap) || busy(0, span) : busy(stg.head, stg.head + span);
            // a wait here holds up every device this thread feeds, so grow the ring instead
            if (blocks && ring && stg.cap < max_cap) {
                const size_t cap  = std::min(max_cap, 2 * stg.cap);
                char *       grown = (char *) sycl::malloc_host(cap, *stream);
                if (grown != nullptr) {
                    // the old block is freed once no device has work queued; its uploads finish before that
                    stg.retired.push_back(stg.data);
                    if (!stg.used.empty()) {
                        stg.retired_last = stg.used.back().ev;
                    }
                    stg.used.clear();
                    stg.data = grown;
                    stg.cap  = cap;
                    stg.head = 0;
                    continue;
                }
            }
            if (wrap) {
                claim(stg.head, stg.cap);  // the skipped tail holds the oldest uploads
                stg.head = 0;
            }
            claim(stg.head, stg.head + span);
            char * stage = stg.data + stg.head;
            if (soa) {
                ggml_sycl_kv_soa_canonical_to_span(stage, src, chunk);
            } else if (reorder) {
                ggml_sycl_reorder_fill(stage, (const char *) data, tensor, size - remaining, chunk);
            } else {
                memcpy(stage, src, chunk);
            }
            stg.used.push_back({ stg.head, span, ggml_sycl_use_upload_queue(*stream)
                ? ggml_sycl_upload_memcpy(ctx->device, *stream, dst, stage, chunk)
                : stream->memcpy(dst, stage, chunk) });
            stg.head  += span;
            src       += chunk;
            dst       += chunk;
            remaining -= chunk;
        }
        if (ctx->is_usm_system && ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !stg.used.empty()) {
            stg.used.back().ev.wait_and_throw();
            ggml_sycl_place_on_gpu_device(tensor, stream);
        } else if (reorder && ggml_sycl_xmx_supports_arch(ggml_sycl_info().devices[ctx->device].hw_info.arch)) {
            ggml_sycl_upload_join(ctx->device);
            ggml_sycl_rewrite_on_device(tensor, stream);
        }
        return;
    }

    // no pinned memory available: fall back to the old malloc bounce
    ggml_sycl_upload_join(ctx->device);
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::dev_mgr::instance().get_device(ctx->device).queues_wait_and_throw()));
    char * host_buf = (char *) malloc(size);
    if (soa) {
        ggml_sycl_kv_soa_canonical_to_span(host_buf, data, size);
    } else if (reorder) {
        ggml_sycl_reorder_fill(host_buf, (const char *) data, tensor, 0, size);
    } else {
        memcpy(host_buf, data, size);
    }
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy((char *) tensor->data + offset, host_buf, size).wait()));
    free(host_buf);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// host tasks of the staged reads, per device: an out-of-order queue, so the copy-outs of different chunks can run
// on the runtime's host-task threads at the same time, and nothing on the compute queue waits behind them
static sycl::queue & ggml_sycl_host_task_queue(const sycl::queue & q, int device) {
    static std::mutex                   mtx;
    static std::unique_ptr<sycl::queue> queues[GGML_SYCL_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mtx);
    if (!queues[device]) {
        queues[device] = std::make_unique<sycl::queue>(q.get_context(), q.get_device());
    }
    return *queues[device];
}

// Large reads go through the pinned staging block, as a copy into pageable memory is slow. The
// caller often hands over freshly allocated memory, where the first write to each 4 KiB page takes a
// page fault. The device copies of the chunks stay on the compute queue, after the work that produced
// the tensor. Host tasks touch the destination pages while the copies are in flight and copy each chunk
// out of its pinned slot when it lands, on the SYCL runtime's host-task threads (SYCL_QUEUE_THREAD_POOL_SIZE,
// raised to 4 in ggml_sycl_init), so no thread is created per read. Returns false when there is no
// staging, and the caller copies directly.
static bool ggml_sycl_buffer_download_staged(ggml_backend_sycl_buffer_context * ctx, char * dst, const char * src,
                                             size_t size, bool soa) {
    constexpr size_t min_size  = 1*1024*1024;
    constexpr size_t chunk_max = 1*1024*1024;
    constexpr size_t n_max     = 4;
    constexpr size_t page      = 4096;
    if (size < min_size) {
        return false;
    }
    // a block of its own per device, so a download never waits for the uploads queued in the ring
    static char * stage_blocks[GGML_SYCL_MAX_DEVICES] = {};
    static std::mutex stage_mtx[GGML_SYCL_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(stage_mtx[ctx->device]);
    char *& stage_data = stage_blocks[ctx->device];
    if (stage_data == nullptr) {
        stage_data = (char *) sycl::malloc_host(n_max * chunk_max, *ctx->stream);
    }
    if (stage_data == nullptr) {
        return false;
    }

    // a SoA chunk must hold whole spans, as the unpermute works one span at a time
    const size_t align  = soa ? ggml_sycl_q8_0_access<GGML_SYCL_LAYOUT_SOA_SPAN>::span_size : 1;
    const size_t chunk  = chunk_max / align * align;
    const size_t n_chnk = (size + chunk - 1) / chunk;

    sycl::queue & q  = *ctx->stream;
    sycl::queue & hq = ggml_sycl_host_task_queue(q, ctx->device);
    sycl::event   slot_free[n_max];   // the last copy-out of each slot
    bool          slot_used[n_max] = {};
    for (size_t i = 0; i < n_chnk; ++i) {
        const size_t slot  = i % n_max;
        const size_t off   = i * chunk;
        const size_t n     = std::min(chunk, size - off);
        char *       stage = stage_data + slot * chunk_max;
        char *       d     = dst + off;

        // the device may refill a slot only after the previous chunk was copied out of it
        const sycl::event cp = slot_used[slot] ? q.memcpy(stage, src + off, n, slot_free[slot])
                                               : q.memcpy(stage, src + off, n);
        const sycl::event touch = hq.submit([&](sycl::handler & h) {
            h.host_task([=]() {
                for (size_t j = 0; j < n; j += page) {
                    ((volatile char *) d)[j] = 0;
                }
            });
        });
        slot_free[slot] = hq.submit([&](sycl::handler & h) {
            h.depends_on({ cp, touch });
            h.host_task([=]() {
                if (soa) {
                    ggml_sycl_kv_soa_span_to_canonical(d, stage, n);
                } else {
                    memcpy(d, stage, n);
                }
            });
        });
        slot_used[slot] = true;
    }
    for (size_t s = 0; s < n_max; ++s) {
        if (slot_used[s]) {
            slot_free[s].wait_and_throw();
        }
    }
    return true;
}

// Copy n_copies rows in one call. -sm tensor uploads split weights this way; the generic fallback does one
// set_tensor per row. set_tensor copies its source into the pinned staging before it returns, so contiguous
// destination rows are packed into bounded host batches and each batch goes up as one staged upload.
static void ggml_backend_sycl_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                   const void * data, size_t offset, size_t size,
                                                   size_t n_copies, size_t stride_tensor,
                                                   size_t stride_data) try {
    const char * src = (const char *) data;
    if (stride_tensor != size || n_copies <= 1 || ggml_sycl_moe_reordered_owner(tensor) ||
        ggml_sycl_kq_mask_is_bits(tensor) || ggml_sycl_kv_is_soa(tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_sycl_buffer_set_tensor(buffer, tensor, src + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }
    constexpr size_t  batch_max      = 64u << 20;
    const size_t      rows_per_batch = std::max<size_t>(1, batch_max / size);
    std::vector<char> pack(std::min(n_copies, rows_per_batch) * size);
    for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_batch) {
        const size_t n = std::min(rows_per_batch, n_copies - i0);
        for (size_t i = 0; i < n; ++i) {
            memcpy(pack.data() + i * size, src + (i0 + i) * stride_data, size);
        }
        ggml_backend_sycl_buffer_set_tensor(buffer, tensor, pack.data(), offset + i0 * size, n * size);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    if (ggml_sycl_moe_reordered_owner(tensor)) {
        ggml_sycl_moe_weight_transfer(tensor, data, offset, size, false);
        return;
    }
    // Hand back canonical bytes whatever the device holds, so a session file stays portable.
    const bool soa  = ggml_sycl_kv_is_soa(tensor);
    const bool bits = ggml_sycl_kq_mask_is_bits(tensor);
    GGML_ASSERT((!bits || (offset == 0 && size == ggml_nbytes(tensor))) &&
                "a packed mask must be read whole; see kq-mask-bits.hpp");
    GGML_ASSERT((!soa || ggml_sycl_kv_soa_range_ok(offset, size)) &&
                "a SoA KV read must cover whole spans; see kv-soa.hpp");
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_pipe_trace_scope trace_scope("GET", ctx->device, tensor->name, size);
    ggml_sycl_upload_join(ctx->device);

    ggml_sycl_set_device(ctx->device);
    auto stream = dpct::dev_mgr::instance().get_device(ctx->device).default_queue();

    // a packed mask holds fewer bytes than size, and a compact one has no more allocated
    if (!bits && !ggml_sycl_buffer_download_staged(ctx, (char *) data, (const char *) tensor->data + offset, size, soa)) {
        SYCL_CHECK(CHECK_TRY_ERROR(stream.memcpy(data, (const char *) tensor->data + offset, size).wait()));

        if (soa) {
            // spans keep their byte range, so this unpermutes in place
            ggml_sycl_kv_soa_span_to_canonical(data, data, size);
        }
    }

    if (bits) {
        // hand back the dense mask the caller expects, from however few bytes actually hold it
        const int64_t     nrows = ggml_nelements(tensor) / tensor->ne[0];
        std::vector<char> packed(ggml_sycl_kq_mask_row_bytes(tensor->ne[0]) * nrows);
        SYCL_CHECK(CHECK_TRY_ERROR(stream.memcpy(packed.data(), tensor->data, packed.size()).wait()));
        ggml_sycl_kq_mask_unpack(data, packed.data(), tensor->ne[0], nrows);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static bool ggml_sycl_is_l0_discrete_gpu(int device) {
    return ggml_sycl_info().devices[device].l0_discrete_gpu;
}
#endif

static void memcpy_host_forward(sycl::queue &q_dst, sycl::queue &q_src, void *ptr_dst,
                         const void *ptr_src, size_t size) {
    char *host_buf = (char *)malloc(size);
    if (host_buf == nullptr) {
        GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory for host staging\n", __func__, size);
        GGML_ABORT("fatal error");
    }
    q_src.memcpy(host_buf, (const char *)ptr_src, size).wait();
    q_dst.memcpy((char *)ptr_dst, host_buf, size).wait();
    free(host_buf);
}
static bool sycl_queue_wait_for_queue(const queue_ptr & q_dst, const queue_ptr & q_src);

// Returns true when the destination queue was ordered behind the copy ON THE DEVICE, so the
// caller does not have to drain it on the host. Returns false when the copy was already
// synchronized internally (L0 host-sync or host staging), which is equally safe for the
// synchronous-by-contract callers - it just costs a host round-trip.
static bool dev2dev_memcpy(int device_dst, sycl::queue &q_dst, int device_src, sycl::queue &q_src, void *ptr_dst,
                    const void *ptr_src, size_t size) {

    // A VMM-backed peer allocation can be several non-contiguous physical blocks behind one
    // virtual range, and a single un-split copy across a block end hangs the GPU on every current
    // driver (compute-runtime #995; the fix, #996, is still open). We issue one flat
    // zeCommandListAppendMemoryCopy and never split, so the only safe thing is to stay off the
    // peer and L0 routes here and let the host-staged path below carry the copy.
    const bool p2p_block_hazard =
        g_ggml_sycl_enable_vmm && size > GGML_SYCL_P2P_BLOCK_SPLIT_BYTES && device_dst != device_src;
    if (p2p_block_hazard) {
        static std::once_flag warned;
        std::call_once(warned, [&]() {
            GGML_LOG_WARN("[SYCL] cross-device copy of %zu bytes exceeds the %zu-byte P2P block "
                          "split threshold while GGML_SYCL_ENABLE_VMM=1. Falling back to a "
                          "host-staged copy: an un-split peer copy can cross a "
                          "zeVirtualMemMap() block end and hang the GPU (intel/compute-runtime "
                          "#995; fix #996 is not yet merged). Set GGML_SYCL_ENABLE_VMM=0 to use "
                          "the fast peer path.\n",
                          size, GGML_SYCL_P2P_BLOCK_SPLIT_BYTES);
        });
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_L0 && !p2p_block_hazard) {
        // Use Level Zero direct copy for dGPU-to-dGPU transfers.
        const bool l0_copy_supported =
            ggml_sycl_is_l0_discrete_gpu(device_dst) && ggml_sycl_is_l0_discrete_gpu(device_src);
        if (g_ggml_sycl_use_level_zero_api && l0_copy_supported) {
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_context());
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_device());
            // One immediate command list per destination device, kept for the process. Building
            // and tearing one down around every copy costs more than the copy on short tensors.
            // The command list is ASYNCHRONOUS so the append does not block the host; a ring of
            // host-visible events in the same L0 context lets the copy be ordered against the
            // destination SYCL queue on the device. The source side cannot be ordered this way:
            // its queue lives in a different SYCL/L0 context and events do not cross contexts,
            // which is why the caller still drains the source.
            struct l0_copy_slot {
                ze_command_list_handle_t       cl   = nullptr;
                ze_event_pool_handle_t         pool = nullptr;
                std::vector<ze_event_handle_t> evs;
                size_t                         next = 0;
            };
            constexpr uint32_t L0_EV_RING = 64;
            static std::mutex                                cl_mtx;
            static std::map<ze_device_handle_t, l0_copy_slot> cl_cache;
            ze_command_list_handle_t cl = nullptr;
            ze_event_handle_t        ev = nullptr;
            ze_result_t              r  = ZE_RESULT_SUCCESS;
            {
                std::lock_guard<std::mutex> lock(cl_mtx);
                l0_copy_slot & slot = cl_cache[ze_dev];
                if (slot.cl == nullptr) {
                    // SYNCHRONOUS blocks the host inside the append; ASYNCHRONOUS needs the event
                    // ring below to re-establish ordering, so the two travel together.
                    const bool l0_async = (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_L0) != 0;
                    ze_command_queue_desc_t cq_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0,
                                                    0, l0_async ? ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS
                                                                : ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
                                                    ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
                    r = zeCommandListCreateImmediate(ze_ctx, ze_dev, &cq_desc, &slot.cl);
                    if (r == ZE_RESULT_SUCCESS && l0_async) {
                        // HOST_VISIBLE is required to hand the event to sycl::make_event below.
                        ze_event_pool_desc_t ep_desc = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                                        ZE_EVENT_POOL_FLAG_HOST_VISIBLE, L0_EV_RING};
                        if (zeEventPoolCreate(ze_ctx, &ep_desc, 1, &ze_dev, &slot.pool) == ZE_RESULT_SUCCESS) {
                            for (uint32_t i = 0; i < L0_EV_RING; ++i) {
                                ze_event_desc_t   e_desc = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, i, 0,
                                                            ZE_EVENT_SCOPE_FLAG_HOST};
                                ze_event_handle_t e      = nullptr;
                                if (zeEventCreate(slot.pool, &e_desc, &e) != ZE_RESULT_SUCCESS) {
                                    break;
                                }
                                slot.evs.push_back(e);
                            }
                        }
                    }
                }
                cl = slot.cl;
                if (cl != nullptr && (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_L0) && !slot.evs.empty()) {
                    ev = slot.evs[slot.next % slot.evs.size()];
                    slot.next++;
                    // A slot is reused only after its previous copy retired. At ring depth 64 that
                    // is a query rather than a wait in every realistic case.
                    if (zeEventQueryStatus(ev) != ZE_RESULT_SUCCESS) {
                        zeEventHostSynchronize(ev, UINT64_MAX);
                    }
                    zeEventHostReset(ev);
                }
            }
            if (r == ZE_RESULT_SUCCESS && cl != nullptr) {
                GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by L0\n");
                r = zeCommandListAppendMemoryCopy(cl, ptr_dst, ptr_src, size, ev, 0, nullptr);
                if (r == ZE_RESULT_SUCCESS) {
                    if (ev != nullptr) {
                        sycl::event sev = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
                            { ev, sycl::ext::oneapi::level_zero::ownership::keep }, q_dst.get_context());
                        q_dst.ext_oneapi_submit_barrier({ sev });
                        return true;
                    }
                    // Either the bit is off - the list is SYNCHRONOUS and the append has already
                    // completed - or the event ring could not be created, in which case the async
                    // list must be synchronized here. Distinguishing them by the flag keeps the
                    // default path exactly as it was before this change.
                    if (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_L0) {
                        zeCommandListHostSynchronize(cl, UINT64_MAX);
                    }
                    return false;
                }
            }
        }
    }
#endif

    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL && !p2p_block_hazard) {
        if (q_dst.get_device().ext_oneapi_can_access_peer(q_src.get_device(),
                                                          sycl::ext::oneapi::peer_access::access_supported)) {
            GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by SYCL\n");
            q_dst.get_device().ext_oneapi_enable_peer_access(q_src.get_device());
            SYCL_CHECK(CHECK_TRY_ERROR(q_dst.memcpy(ptr_dst, ptr_src, size).wait()));
            return false;
        }
    }

    // Host-staged copy
    if(g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_FORWARD) {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for setting GGML_SYCL_DEV2DEV_MEMCPY=2\n");
    } else {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for SYCL/L0 fallback\n");
    }
    memcpy_host_forward(q_dst, q_src, ptr_dst, ptr_src, size);
    return false;
}

static bool
ggml_backend_sycl_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                    const ggml_tensor *src,
                                    ggml_tensor *dst) try {
    bool is_cpy_supported = ggml_backend_buffer_is_sycl(src->buffer);
    if (ggml_sycl_moe_reordered_owner(src) || ggml_sycl_moe_reordered_owner(dst)) {
        return false;
    }
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    if (is_cpy_supported) {
        // a raw byte copy carries the layout with it, so it is only correct when both sides agree
        GGML_ASSERT(ggml_sycl_kv_is_soa(src) == ggml_sycl_kv_is_soa(dst) &&
                    "cpy_tensor across different KV layouts; see kv-soa.hpp");
        ggml_backend_sycl_buffer_context * src_ctx = (ggml_backend_sycl_buffer_context *)src->buffer->context;
        ggml_backend_sycl_buffer_context * dst_ctx = (ggml_backend_sycl_buffer_context *)dst->buffer->context;

        queue_ptr stream_dst = dst_ctx->stream;
        queue_ptr stream_src = src_ctx->stream;
        size_t size = ggml_nbytes(src);
        ggml_sycl_pipe_trace_scope trace_scope("BCPY", dst_ctx->device, dst->name, size);
        ggml_sycl_upload_join(src_ctx->device);
        ggml_sycl_upload_join(dst_ctx->device);
        // a packed mask copies as its bits when both sides are packed; a mixed pair falls back
        // to the host path, which unpacks on the way out and packs on the way in
        const bool src_bits = ggml_sycl_kq_mask_is_bits(src);
        if (src_bits != ggml_sycl_kq_mask_is_bits(dst)) {
            return false;
        }
        if (src_bits) {
            size = ggml_sycl_kq_mask_row_bytes(src->ne[0]) * (size_t) (ggml_nelements(src) / src->ne[0]);
            GGML_ASSERT(size <= ggml_compacted_nbytes(src) && size <= ggml_compacted_nbytes(dst));
        }

        // This entry point is synchronous by contract, so the copy is still waited out below.
        // Reaching it does not need both devices drained on the host: a barrier on the source
        // queue is what the read actually depends on, and the destination queue is in-order, so
        // its own pending work already precedes the write. That substitution is only sound when
        // the copy will be enqueued on stream_dst - the host-staged route inside dev2dev_memcpy
        // does not run on it, and a barrier would not order them - so the drains stay for every
        // case peer_dst_enqueue() does not claim.
        //
        // The Level Zero route (DEV2DEV_MEMCPY_L0) orders its own destination: it appends to an
        // asynchronous immediate command list and signals a host-visible L0 event that
        // dev2dev_memcpy turns into a barrier on stream_dst. So the DESTINATION drain can go for
        // that route too. The SOURCE drain cannot: the source queue is in a different SYCL/L0
        // context and L0 events are context-scoped, so nothing on the destination side can wait
        // on the source's producing work. Unifying the backend on one multi-device SYCL context
        // is what would remove this last drain, and would make this whole shim unnecessary.
        const bool dst_enqueued =
            (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_PEER) &&
            g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL &&
            stream_dst->get_device().ext_oneapi_can_access_peer(
                stream_src->get_device(), sycl::ext::oneapi::peer_access::access_supported) &&
            sycl_queue_wait_for_queue(stream_dst, stream_src);
        const bool dst_self_ordered = g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_L0 &&
                                      (g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_L0) &&
                                      !(g_ggml_sycl_enable_vmm && size > GGML_SYCL_P2P_BLOCK_SPLIT_BYTES &&
                                        dst_ctx->device != src_ctx->device);
        ggml_sycl_set_device(src_ctx->device);
        if (!dst_enqueued) {
            SYCL_CHECK(CHECK_TRY_ERROR(
                dpct::dev_mgr::instance().get_device(src_ctx->device).queues_wait_and_throw()));
            if (!dst_self_ordered) {
                ggml_sycl_set_device(dst_ctx->device);
                SYCL_CHECK(CHECK_TRY_ERROR(
                    dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
            }
        }
        ggml_sycl_set_device(dst_ctx->device);

        //todo. it's dirty solutino to walkaroud known issue:device2device cross GPUs.
        dev2dev_memcpy(dst_ctx->device, *stream_dst, src_ctx->device, *stream_src, dst->data, src->data, size);

//todo, it's known issue：error in device2device cross GPUs. reused when the issue is fixed. DON"T remove
#if 0
        SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy(
            (char *)dst->data, (const char *)src->data, size).wait()));

        /*
        DPCT1009:201: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
#endif
        return true;
    }
    return false;
    GGML_UNUSED(buffer);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_buffer_clear(ggml_backend_buffer_t buffer,
                                           uint8_t value) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, buffer->size);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    ggml_sycl_set_device(ctx->device);
    ggml_sycl_upload_join(ctx->device);
    queue_ptr stream = ctx->stream;
    SYCL_CHECK(
        CHECK_TRY_ERROR(dpct::get_current_device().queues_wait_and_throw()));

    constexpr size_t MAX_CHUNK = 2ULL << 30;  // 2 GiB
    for (size_t off = 0; off < buffer->size; off += MAX_CHUNK) {
        size_t chunk = std::min(buffer->size - off, MAX_CHUNK);
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memset(static_cast<char*>(ctx->dev_ptr) + off, value, chunk)
                .wait()
        ));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                   size_t offset, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu value=%u\n", size, offset, value);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    SYCL_CHECK(ggml_sycl_set_device(ctx->device));
    ggml_sycl_upload_join(ctx->device);
    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    if (size == 0) {
        return;  // Nothing to do
    }
    if (tensor->data == nullptr) {
        GGML_ABORT("Error: Tensor data pointer is null.\n");
    }
    void * target_ptr = static_cast<char *>(tensor->data) + offset;
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memset(target_ptr, value, size)));
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).wait()));
}

static void ggml_backend_sycl_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    if (buffer == nullptr) {
        return;
    }

    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    if (ctx != nullptr) {
        for (ggml_tensor_extra_gpu * extra : ctx->tensor_extras) {
            release_extra_gpu(extra);
        }
        ctx->tensor_extras.clear();  // reset the tensor_extras vector
    }
}

static const ggml_backend_buffer_i ggml_backend_sycl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_sycl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_sycl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_sycl_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_sycl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_sycl_buffer_clear,
    /* .reset           = */ ggml_backend_sycl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl buffer type

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool check_usm_system(int device, size_t size) {
    bool use_usm_system = (g_ggml_sycl_usm_system & GGML_SYCL_USM_SYSTEM_ALLOC) && size >= ((size_t)4 * MEM_SIZE_1G);

    if (use_usm_system && !ggml_sycl_info().devices[device].usm_system_support) {
        GGML_LOG_INFO("Device does not support USM system allocations\n");
        use_usm_system = false;
    }

    return use_usm_system;
}

inline void * aligned_malloc_host(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

static ggml_backend_buffer_t
ggml_backend_sycl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                           size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, size);
    ggml_check_sycl();

    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_sycl_set_device(buft_ctx->device);
    const queue_ptr stream = buft_ctx->stream;
    size = std::max(size, (size_t)1); // syclMalloc returns null for size 0
    /*
    Alignment below ensures best performance. While in theory it could lead to
    wasting memory, this is acceptable because in practice only few buffers are
    allocated and even less exceed the minimum size accepted here for USM system
    allocations.
     */
    size_t alignment = MEM_SIZE_2M;
    size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    bool use_usm_system = check_usm_system(buft_ctx->device, aligned_size);

    void * dev_ptr;
    if (use_usm_system) {
        GGML_SYCL_DEBUG("[SYCL] allocating %zu Bytes with USM system\n", size);
        dev_ptr = (void *)aligned_malloc_host(alignment, aligned_size);
        if (!dev_ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
    } else {
        SYCL_CHECK(CHECK_TRY_ERROR(dev_ptr = (void *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!dev_ptr) {
          GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
          return nullptr;
        }
    }
    ggml_backend_sycl_buffer_context * ctx = new  ggml_backend_sycl_buffer_context(buft_ctx->device, dev_ptr, buft_ctx->stream, use_usm_system);
    return ggml_backend_buffer_init(buft, ggml_backend_sycl_buffer_interface, ctx, size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static size_t ggml_backend_sycl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static bool is_bmg_g31_arch(int device) {
    return ggml_sycl_info().devices[device].hw_info.arch == gpu_arch::intel_gpu_bmg_g31;
}

static size_t ggml_backend_sycl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    int device = ctx->device;
    // use the buft device, the current device may differ on multi-GPU systems
    size_t max_alloc_size = dpct::get_device(device).get_max_mem_alloc_size();
    if (g_ggml_sycl_host_pinned_mem_2g) {
        return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
    } else {
        if(is_bmg_g31_arch(device)) {
            //Todo, it's workaround for BMG-G31, which has a known issue with large allocations.
            //The max alloc size is reduced to 60% of the reported max alloc size.
            //remove it after https://github.com/intel/compute-runtime/issues/998 is fixed.
            max_alloc_size = max_alloc_size*0.6;
        }
        return max_alloc_size;

    }
    GGML_UNUSED(buft);
}

// On by default since 2026-10-17: at -c 131072 -ub 1024 the full [n_pool, n_tokens] f32 score (128 MiB)
// set the compute buffer peak on every card; tiled and compact it is gone (-80..-120 MiB per card in
// pipeline mode), prefill slightly faster, text unchanged. One stream and < 65536 pools only, else the
// full score is kept.
static constexpr int GGML_SYCL_INDEXER_QUERY_TILE_DEFAULT = 256;

static bool ggml_sycl_indexer_compact_on() {
    static const bool enabled = ggml_sycl_get_env("GGML_SYCL_INDEXER_COMPACT", 1) != 0;
    return enabled;
}

struct ggml_sycl_indexer_workspace {
    size_t scores = 0;
    size_t selected = 0;
    size_t size = 0;
};

static ggml_sycl_indexer_workspace ggml_sycl_indexer_workspace_size(const ggml_tensor * top) {
    static const int tile = ggml_sycl_get_env("GGML_SYCL_INDEXER_QUERY_TILE", GGML_SYCL_INDEXER_QUERY_TILE_DEFAULT);
    const ggml_tensor * score = top->src[0];
    if (!ggml_sycl_indexer_compact_on() || !g_ggml_sycl_enable_fusion || tile < 8 || tile > 4096 ||
        top->op != GGML_OP_TOP_K || top->type != GGML_TYPE_I32 || !ggml_is_contiguous(top) ||
        !score || score->op != GGML_OP_LIGHTNING_INDEXER || score->type != GGML_TYPE_F32 ||
        (score->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(score) ||
        score->ne[0] <= 0 || score->ne[0] >= 65536 || score->ne[1] <= 0 || score->ne[2] != 1 || score->ne[3] != 1) {
        return {};
    }
    const size_t bytes = ggml_nbytes(top);
    const size_t scores = (size_t) score->ne[0] * std::min<int64_t>(tile + 7, score->ne[1]) * sizeof(float);
    if (bytes > (SIZE_MAX - scores - 255) / 2) {
        return {};
    }
    const size_t offset = (bytes + 255) & ~size_t(255);
    return { offset, offset + scores, offset + scores + bytes };
}

static size_t ggml_backend_sycl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // Reserve the additional scratch so it's visible to the graph allocator
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_sycl_flash_attn_ext_get_alloc_size(tensor)
        : ggml_nbytes(tensor);
    size = std::max(size, ggml_sycl_indexer_workspace_size(tensor).size);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    const auto * buft_ctx = (const ggml_backend_sycl_buffer_type_context *) buft->context;
    return ggml_sycl_kq_mask_alloc_size(buft_ctx->device, tensor, size);
}

// only flash attention reports scratch that depends on the batch and the KV length
static size_t ggml_backend_sycl_buffer_type_get_max_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t size = ggml_backend_sycl_buffer_type_get_alloc_size(buft, tensor);
    if (tensor->op != GGML_OP_FLASH_ATTN_EXT) {
        return size;
    }
    return std::max(size, ggml_sycl_flash_attn_ext_get_max_alloc_size(tensor));
}

// a KQ mask is packed into bits on upload (see kq-mask-bits.hpp), a KV cache tensor may be kept in SoA spans and an
// expert weight reordered (init_tensor), so their bytes in memory are not the ones they were given. Any other
// quantized tensor is stored as given: init_tensor attaches no layout to it, and to nothing in a compute buffer
static bool ggml_backend_sycl_buffer_type_set_tensor_is_copy(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (ggml_sycl_kq_mask_eligible(tensor) || ggml_backend_sycl_buft_is_reorder(buft)) {
        return false;
    }
    return !ggml_is_quantized(tensor->type) || (strncmp(tensor->name, "cache_", 6) != 0 && tensor->ne[2] <= 1);
}

static const ggml_backend_buffer_type_i ggml_backend_sycl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_sycl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_sycl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .get_max_alloc_size  = */ ggml_backend_sycl_buffer_type_get_max_alloc_size,
    /* .set_tensor_is_copy  = */ ggml_backend_sycl_buffer_type_set_tensor_is_copy,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);


    auto dev_count = ggml_backend_sycl_get_device_count();

    if (device>=dev_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, dev_count-1);
        GGML_ASSERT(device<dev_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < dev_count; i++) {
            auto & device_i = dpct::dev_mgr::instance().get_device(i);
            queue_ptr stream = &(device_i.default_queue());
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), stream},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

static ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(ggml_backend_sycl_context * ctx) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_buffer_type\n");

    int device = ctx->device;
    if (device>=ggml_sycl_info().device_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, ggml_sycl_info().device_count-1);
        GGML_ASSERT(device<ggml_sycl_info().device_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < ggml_sycl_info().device_count; i++) {
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ nullptr,
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), ctx->stream(i, 0)},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

// sycl split buffer

static int64_t get_row_rounding(ggml_type type, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split) {
    int64_t min_compute_capability = INT_MAX;
    int64_t max_compute_capability = INT_MIN;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if (tensor_split[i] < (i + 1 < ggml_sycl_info().device_count ? tensor_split[i + 1] : 1.0f)) {
            if (min_compute_capability > ggml_sycl_info().devices[i].cc) {
                min_compute_capability = ggml_sycl_info().devices[i].cc;
            }
            if (max_compute_capability < ggml_sycl_info().devices[i].cc) {
                max_compute_capability = ggml_sycl_info().devices[i].cc;
            }
        }
    }

    switch(type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return 64;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return 1;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_IQ3_S:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q6_K:
            return 64;
        default:
            GGML_ABORT("fatal error");
    }
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor->type, tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;
    if (id == ggml_sycl_info().device_count - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_sycl_split_buffer_type_context {
    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
};

struct ggml_backend_sycl_split_buffer_context {
    ~ggml_backend_sycl_split_buffer_context() try {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra, streams);
        }
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    std::vector<queue_ptr> streams;
};

static void ggml_backend_sycl_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_sycl_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status
ggml_backend_sycl_split_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                           ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};

    ctx->tensor_extras.push_back(extra);
    // consumers index the queues by device id, so size the vector once with one queue per device
    if (ctx->streams.empty()) {
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            ctx->streams.push_back(&(dpct::get_device(i).default_queue()));
        }
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        char * buf;
        SYCL_CHECK(CHECK_TRY_ERROR(buf = (char *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!buf) {
            char err_buf[1024];
            snprintf(err_buf, 1023, "%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
            throw std::runtime_error(err_buf);
        }
        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            /*
            DPCT1009:209: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(CHECK_TRY_ERROR(
                (*stream)
                    .memset(buf + original_size, 0, size - original_size)
                    .wait()));
        }

        extra->data_device[i] = buf;

        for (int64_t is = 0; is < GGML_SYCL_MAX_STREAMS; ++is) {
            /*
            DPCT1009:210: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(
                CHECK_TRY_ERROR(extra->events[i][is] = new sycl::event()));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                          ggml_tensor *tensor, const void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        /*
        DPCT1009:211: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(extra->data_device[i], buf_host, original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                          const ggml_tensor *tensor, void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        /*
        DPCT1009:212: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(buf_host, extra->data_device[i], original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static struct ggml_backend_buffer_i ggml_backend_sycl_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_sycl_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_sycl_split_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl split buffer type

static const char * ggml_backend_sycl_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Split";

    GGML_UNUSED(buft);
}

// A tensor without a buffer is the pool scratch of a fusion (an absorbed output, e.g. the MoE down
// reduction's), which is device memory and never split. The per-expert MUL_MAT_ID fallback hands such
// a dst and src1 to the ordinary matmul, which used to read buffer->buft here and segfault at 0x58.
static bool ggml_backend_buffer_is_sycl_split(ggml_backend_buffer_t buffer) {
   return buffer != nullptr && buffer->buft->iface.get_name == ggml_backend_sycl_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_sycl_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_sycl_split_buffer_context * ctx = new ggml_backend_sycl_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_sycl_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_sycl_split_buffer_type_context * ctx = (ggml_backend_sycl_split_buffer_type_context *)buft->context;

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_sycl_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_sycl_split_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_split_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_split_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_split_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_sycl_split_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .get_max_alloc_size  = */ NULL, // defaults to get_alloc_size
    /* .set_tensor_is_copy  = */ NULL, // defaults to true
    /* .is_host             = */ ggml_backend_sycl_split_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_sycl_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_split_buffer_type\n");

    GGML_UNUSED(main_device);

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    ggml_check_sycl();
    // FIXME: this is not thread safe
    static std::map<std::array<float, GGML_SYCL_MAX_DEVICES>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_SYCL_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_sycl_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find(tensor_split_arr);
    if (it != buft_map.end()) {
        return &it->second;
    }

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_sycl_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), 0),
        /* .context = */ new ggml_backend_sycl_split_buffer_type_context{tensor_split_arr},
    };

    auto result = buft_map.emplace(tensor_split_arr, buft);
    return &result.first->second;
}

// host buffer type

struct ggml_backend_sycl_device_context {
    int device;
    std::string name;
    std::string description;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_sycl_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Host";

    GGML_UNUSED(buft);
}

static int ggml_backend_sycl_host_buffer_type_device(ggml_backend_buffer_type_t buft) {
    return static_cast<const ggml_backend_sycl_device_context *>(buft->device->context)->device;
}

//host pinned memory
static void * ggml_backend_sycl_host_malloc(int device, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_malloc of size %.2f MiB on device %d\n", size / 1024.0 / 1024.0, device);
    void * ptr = nullptr;
    try {
        ggml_check_sycl();
        // USM host memory is page-locked and device-accessible by construction
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        ptr = sycl::malloc_host(size, q, sycl::property_list{});
    } catch (...) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        GGML_LOG_WARN("%s: failed to allocate %.2f MiB of pinned memory\n", __func__,
                size / 1024.0 / 1024.0);
    }

    return ptr;
}

static void ggml_backend_sycl_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context == nullptr) {
        return;
    }
    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buffer->buft);
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(buffer->context, q)));
    } else {
        free_aligned_mem_host((void *) buffer->context);
    }
}

static ggml_backend_buffer_t ggml_backend_sycl_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = g_ggml_sycl_enable_host_pinned_mem ?
                     ggml_backend_sycl_host_malloc(ggml_backend_sycl_host_buffer_type_device(buft), size) :
                     aligned_malloc_host(TENSOR_ALIGNMENT, size);
    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    // FIXME: this is a hack to avoid having to implement a new buffer type
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_sycl_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_sycl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {

    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buft);
        size_t max_alloc_size = dpct::dev_mgr::instance().get_device(device).get_max_mem_alloc_size();
        if (g_ggml_sycl_host_pinned_mem_2g) {
            return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
        } else {
            return max_alloc_size;
        }
    } else {
        return SIZE_MAX;
    }
}

static ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_for_device(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_buffer_type_for_device on device %d\n", device);

    // the vector is never resized after this, so the returned pointers stay valid
    static std::vector<ggml_backend_buffer_type> buffer_types_host = [] {
        std::vector<ggml_backend_buffer_type> bufts(ggml_backend_sycl_get_device_count());
        for (size_t i = 0; i < bufts.size(); i++) {
            bufts[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_sycl_host_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_sycl_host_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size        = */ ggml_backend_sycl_host_buffer_type_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .get_max_alloc_size  = */ NULL, // defaults to get_alloc_size
                    /* .set_tensor_is_copy  = */ NULL, // defaults to true
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ nullptr,
            };
        }
        return bufts;
    }();

    GGML_ASSERT(device >= 0 && device < (int) buffer_types_host.size());

    return &buffer_types_host[device];
}

// TODO: this function is unused and is a temporary hack to avoid breaking changes
ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type() {
    return ggml_backend_sycl_host_buffer_type_for_device(0);
}

// buffer pool for sycl (legacy)
struct ggml_sycl_pool_leg : public ggml_sycl_pool {
    static const int MAX_SYCL_BUFFERS = 256;
    static constexpr size_t POOL_RELEASE_MIN_BYTES = 16ull << 20;

    int device;
    queue_ptr qptr;
    struct ggml_sycl_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_sycl_buffer buffer_pool[MAX_SYCL_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_sycl_pool_leg(queue_ptr qptr_, int device_) : device(device_), qptr(qptr_) {}

    ~ggml_sycl_pool_leg() {
#ifdef DEBUG_SYCL_POOL
        int    n_cached    = 0;
        size_t bytes_cached = 0;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr != nullptr) {
                ++n_cached;
                bytes_cached += buffer_pool[i].size;
            }
        }
        GGML_LOG_INFO("%s: %d buffers, cached = %.2f MiB\n", __func__,
                      n_cached, bytes_cached / 1024.0 / 1024.0);
        const auto slots = format_slots_in_alloc_order();
        if (!slots.empty()) {
            GGML_LOG_INFO("%s: slots MiB: %s\n", __func__, slots.c_str());
        }
#endif

        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

#ifdef DEBUG_SYCL_POOL
    std::string format_slots_in_alloc_order() const {
        std::string line;
        char buf[32];
        bool first = true;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr == nullptr) {
                continue;
            }
            if (!first) {
                line += '/';
            }
            first = false;
            snprintf(buf, sizeof(buf), "%.2f", buffer_pool[i].size / 1024.0 / 1024.0);
            line += buf;
        }
        return line;
    }
#endif

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_sycl_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_sycl_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            ggml_sycl_census_pool_alloc(device, false, size, *actual_size, false, pool_size);
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_sycl_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            ggml_sycl_census_pool_alloc(device, false, size, *actual_size, false, pool_size);
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);

        if (g_ggml_sycl_mem_save & GGML_SYCL_MEM_SAVE_POOL_RELEASE) {
            release_smaller(size);
        }

        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *)ggml_sycl_malloc_device(look_ahead_size, *qptr, GGML_SYCL_MEM_POOL_LEG)));
        if (!ptr) {
            // callers launch kernels on the result, so a null here would fault the GPU
            GGML_ABORT("%s: can't allocate %zu bytes on device %d\n", __func__, look_ahead_size, device);
        }

        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        ggml_sycl_census_pool_alloc(device, false, size, look_ahead_size, true, pool_size);

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_DEBUG("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, id, nnz,
                (uint32_t)(max_size/1024/1024), (uint32_t)(g_sycl_pool_size[id]/1024/1024), (uint32_t)(size/1024/1024));
#endif

        // GGML_SYCL_DEBUG("ggml_sycl_pool_malloc_leg look_ahead_size=%zu, return %p\n", look_ahead_size, ptr);
        return ptr;
    }

    // A request that fits no cached buffer usually is a larger version of an earlier one (a longer
    // ubatch), so cached buffers between POOL_RELEASE_MIN_BYTES and its size are likely dead: give
    // them back. A recorded SYCL graph can still point at a cached buffer, so never with graphs.
    void release_smaller(size_t size) {
        if (g_ggml_sycl_enable_graph || size < POOL_RELEASE_MIN_BYTES) {
            return;
        }
        bool waited = false;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr == nullptr || b.size < POOL_RELEASE_MIN_BYTES || b.size >= size) {
                continue;
            }
            if (!waited) {
                // the pool hands a buffer back before the kernels that use it have run
                SYCL_CHECK(CHECK_TRY_ERROR(qptr->wait()));
                waited = true;
            }
            SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
            pool_size -= b.size;
            b.ptr  = nullptr;
            b.size = 0;
        }
    }

    void free(void * ptr, size_t size) override {
        ggml_sycl_census_pool_free(device, false, size);
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_WARN("WARNING: sycl buffer pool full, increase MAX_sycl_BUFFERS\n");
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(ptr, *qptr)));
        pool_size -= size;
    }
};

// pool with virtual memory management
#if defined(GGML_SYCL_SUPPORT_VMM)
struct ggml_sycl_pool_vmm : public ggml_sycl_pool {
    static const size_t SYCL_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int           device;
    sycl::context ctx;
    sycl::device  dev;

    uintptr_t pool_addr = 0;
    size_t    pool_used = 0;
    size_t    pool_size = 0;
    size_t    granularity;

    // physical_mem owns the commits (unlike cuMemMap)
    struct mapping {
        sycl::ext::oneapi::experimental::physical_mem phys;
        void * map_ptr;
    };
    std::vector<mapping> mappings;

    explicit ggml_sycl_pool_vmm(queue_ptr qptr_, int device_) :
        device(device_),
        ctx(qptr_->get_context()),
        dev(qptr_->get_device()),
        granularity(ggml_sycl_info().devices[device_].vmm_granularity) {
    }

    ~ggml_sycl_pool_vmm() {
        if (pool_addr == 0) {
            return;
        }

        // Per spec, unmap must (a) match the exact (ptr, size) of an earlier
        // physical_mem::map() call and (b) precede destruction of the
        // physical_mem objects (their dtors won't unmap).
        for (auto & m : mappings) {
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::unmap(
                m.map_ptr, m.phys.size(), ctx)));
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::free_virtual_mem(
            pool_addr, SYCL_POOL_VMM_MAX_SIZE, ctx)));
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        size = GGML_PAD(size, SYCL_BUFFER_ALIGNMENT);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = GGML_PAD(size - avail, granularity);

            GGML_ASSERT(pool_size + reserve_size <= SYCL_POOL_VMM_MAX_SIZE);

            if (ggml_sycl_memtrace_enabled()) {
                GGML_LOG_INFO(GGML_SYCL_MEMTRACE_TAG " pool_vmm[%d] committing %5zu MiB (pool %5zu -> %5zu MiB)\n",
                              device, reserve_size / (1024 * 1024), pool_size / (1024 * 1024),
                              (pool_size + reserve_size) / (1024 * 1024));
                ggml_sycl_memtrace_report("before pool_vmm commit");
            }

            // allocate more physical memory
            std::optional<sycl::ext::oneapi::experimental::physical_mem> phys;
            SYCL_CHECK(CHECK_TRY_ERROR(phys.emplace(dev, ctx, reserve_size)));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    pool_addr = sycl::ext::oneapi::experimental::reserve_virtual_mem(
                        SYCL_POOL_VMM_MAX_SIZE, ctx)));
            }

            // map at the end of the pool
            void * map_ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(
                map_ptr = phys->map(pool_addr + pool_size, reserve_size,
                                    sycl::ext::oneapi::experimental::address_access_mode::read_write)));

            // stash these so we could unmap this exact range in dtor
            mappings.push_back({
                std::move(*phys),
                map_ptr,
            });

            // add to the pool
            pool_size += reserve_size;
            ggml_sycl_memtrace_add(GGML_SYCL_MEM_POOL_VMM, map_ptr, reserve_size);

#ifdef DEBUG_SYCL_MALLOC
            GGML_LOG_INFO("sycl pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
                          device, (unsigned long long) (pool_size/1024/1024),
                          (unsigned long long) (reserve_size/1024/1024));
#endif
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = reinterpret_cast<void *>(pool_addr + pool_used);
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: allocated %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: freed %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == reinterpret_cast<void *>(pool_addr + pool_used));
    }
};
#endif // defined(GGML_SYCL_SUPPORT_VMM)

struct ggml_sycl_pool_host : public ggml_sycl_pool {
    queue_ptr qptr;
    int       device;

    struct ggml_sycl_buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    // Set arbitrarly to 64
    static constexpr int          MAX_POOL_SIZE{ 64 };
    std::vector<ggml_sycl_buffer> buffer_pool = std::vector<ggml_sycl_buffer>(MAX_POOL_SIZE);
    size_t                        pool_size   = 0;
    int                           counter     = 0;

    explicit ggml_sycl_pool_host(queue_ptr qptr_, int device_) : qptr(qptr_), device(device_) {}

    ~ggml_sycl_pool_host() {
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
                b.ptr = nullptr;
                pool_size -= b.size;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        if (counter == MAX_POOL_SIZE) {
            // the pool wrapped around, no slot is reserved for this allocation
            void * ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
            if (!ptr) {
                GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
                return nullptr;
            }
            pool_size    += size;
            *actual_size = size;
            counter      = 0;
            ggml_sycl_census_pool_alloc(device, true, size, size, true, pool_size);
            return ptr;
        }
        ggml_sycl_buffer & b = buffer_pool[counter];
        ++counter;

        if (b.ptr != nullptr) {
            if (b.size >= size) {
                // hand out the cached buffer, free() puts it back into the pool
                void * ptr = b.ptr;
                *actual_size = b.size;
                ggml_sycl_census_pool_alloc(device, true, size, b.size, false, pool_size);
                b.ptr = nullptr;
                b.size = 0;
                return ptr;
            }
            // the cached buffer is too small, replace it
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
            pool_size -= b.size;
            b.ptr = nullptr;
            b.size = 0;
        }

        void * ptr;
        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
        pool_size    += size;
        *actual_size = size;
        ggml_sycl_census_pool_alloc(device, true, size, size, true, pool_size);
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        // if the pool is not completed add the pointer to it in place of the first nullptr found.
        // Otherwise free the buffer, all slots are cached.
        ggml_sycl_census_pool_free(device, true, size);
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr  = ptr;
                b.size = size;
                return;
            }
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(ptr, *qptr)));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_host(queue_ptr qptr, int device) {
    // return pool for the host to speed up memory management
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_host(qptr, device));
}

// GGML_SYCL_POOL_MIB > 0: the device pool is one block of that size, taken when the pool is made (at load, by
// the warmup) and never grown. A request that does not fit aborts with the size it needed.
struct ggml_sycl_pool_arena : public ggml_sycl_pool {
    static constexpr size_t ALIGN = 256;

    int       device;
    queue_ptr qptr;
    char *    base = nullptr;
    size_t    size = 0;
    size_t    used = 0;
    size_t    peak = 0;
    std::map<size_t, size_t> free_blocks;  // offset -> size, coalesced

    ggml_sycl_pool_arena(queue_ptr qptr_, int device_, size_t size_) : device(device_), qptr(qptr_), size(size_) {
        base = (char *) ggml_sycl_malloc_device(size, *qptr, GGML_SYCL_MEM_POOL_LEG);
        if (!base) {
            GGML_ABORT("%s: can't allocate the %zu MiB pool on device %d (GGML_SYCL_POOL_MIB)\n", __func__, size >> 20, device);
        }
        free_blocks[0] = size;
    }

    ~ggml_sycl_pool_arena() {
        GGML_LOG_INFO("%s: device %d pool peak %.1f of %zu MiB\n", __func__, device, peak / 1048576.0, size >> 20);
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(base, *qptr)));
    }

    void * alloc(size_t req, size_t * actual_size) override {
        const size_t n = std::max(ALIGN, (req + ALIGN - 1) / ALIGN * ALIGN);
        for (auto it = free_blocks.begin(); it != free_blocks.end(); ++it) {
            if (it->second < n) {
                continue;
            }
            const size_t off  = it->first;
            const size_t rest = it->second - n;
            free_blocks.erase(it);
            if (rest > 0) {
                free_blocks[off + n] = rest;
            }
            used += n;
            peak = std::max(peak, used);
            *actual_size = n;
            ggml_sycl_census_pool_alloc(device, false, req, n, false, size);
            return base + off;
        }
        GGML_ABORT("%s: pool on device %d is full: %.1f MiB requested, %.1f of %zu MiB in use; raise GGML_SYCL_POOL_MIB\n",
                   __func__, device, req / 1048576.0, used / 1048576.0, size >> 20);
    }

    void free(void * ptr, size_t n) override {
        ggml_sycl_census_pool_free(device, false, n);
        size_t off = (char *) ptr - base;
        used -= n;
        auto next = free_blocks.lower_bound(off);
        if (next != free_blocks.end() && off + n == next->first) {
            n += next->second;
            next = free_blocks.erase(next);
        }
        if (next != free_blocks.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) {
                prev->second += n;
                return;
            }
        }
        free_blocks[off] = n;
    }
};

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_device(queue_ptr qptr, int device) {
    static const size_t arena_mib = (size_t) ggml_sycl_get_env("GGML_SYCL_POOL_MIB", 0);
    if (arena_mib > 0) {
        return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_arena(qptr, device, arena_mib << 20));
    }
#if defined(GGML_SYCL_SUPPORT_VMM)
    if (g_ggml_sycl_enable_vmm && ggml_sycl_info().devices[device].vmm) {
        return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_vmm(qptr, device));
    }
#endif // defined(GGML_SYCL_SUPPORT_VMM)
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_leg(qptr, device));
}

/// kernels
typedef void (*ggml_sycl_op_mul_mat_t)(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream);



static void mul_mat_p021_f16_f32(
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nchannels_x, const int nchannels_y,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / (nchannels_y / nchannels_x);

    const int nrows_y = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst = row_x;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        // x is transposed and permuted
        const int ix = row_x*nchannels_x*ncols_x + channel_x*ncols_x + col_x;
        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        const int row_y = col_x;


        // y is not transposed but permuted
        const int iy = channel*nrows_y + row_y;

        tmp += xi * y[iy];
    }

    // dst is not transposed and not permuted
    const int idst = channel*nrows_dst + row_dst;

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void mul_mat_vec_nc_bf16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor, const sycl::nd_item<3> &item_ct1) {

    const sycl::ext::oneapi::bfloat16 *x = (const sycl::ext::oneapi::bfloat16 *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst = row_x;
    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x; col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);
        if (col_x >= ncols_x) {
            break;
        }

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel*channel_stride_y + col_x;
        tmp += (float) x[ix] * y[iy];
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}
#endif

static void mul_mat_vec_nc_f16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x, const int nrows_x,
    const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst   = row_x;

    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        const int row_y = col_x;

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel * channel_stride_y + row_y;

        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        tmp += xi * y[iy];
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

static void k_sum_rows_f32(const float * x, float * dst, const int ncols,
                           const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(1);
    const int col = item_ct1.get_local_id(2);

    float sum = 0.0f;
    for (int i = col; i < ncols; i += item_ct1.get_local_range(2)) {
        sum += x[row * ncols + i];
    }

    sum = warp_reduce_sum(sum, item_ct1);

    if (col == 0) {
        dst[row] = sum;
    }
}


template<typename T>
static inline void ggml_sycl_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template <ggml_sort_order order, typename T>
__dpct_inline__ static void
k_argsort_i32(const T *x, int *dst, const int ncols, int ncols_pad,
                  const int tasks_per_thread, const sycl::nd_item<3> &item_ct1,
                  uint8_t *dpct_local) {
    // bitonic sort
    int col_index =  item_ct1.get_local_id(2);
    int row = item_ct1.get_group(1);

    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col >= ncols_pad) {
            return;
        }
    }

    const T * x_row = x + row * ncols;
    auto dst_row = (int *)dpct_local;

    // initialize indices
    for (int i=0;i<tasks_per_thread;i++){
        int col = col_index*tasks_per_thread+i;
        dst_row[col] = col;
    }

    sycl::group_barrier(item_ct1.get_group());

    for (uint32_t k = 2; k <= (uint32_t) ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int i = 0; i < tasks_per_thread; i++) {
                int col = col_index * tasks_per_thread + i;
                int ixj = col ^ j;
                if (ixj > col) {
                    if ((col & k) == 0) {
                        if (dst_row[col] >= ncols ||
                            (dst_row[ixj] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] > x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] <
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    } else {
                        if (dst_row[ixj] >= ncols ||
                            (dst_row[col] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] < x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] >
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    }
                }
                sycl::group_barrier(item_ct1.get_group());
            }
        }
    }

    // copy the result to dst without the padding
    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col < ncols) {
            dst[row * ncols + col] = dst_row[col];
        }
    }
}

static void scale_f32(const float * x, float * dst, const float scale, const float bias, const int k,
                      const sycl::nd_item<3> &item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                  item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    dst[i] = scale * x[i] + bias;
}


static void ggml_mul_mat_p021_f16_f32_sycl(const void *vx, const float *y,
                                           float *dst, const int ncols_x,
                                           const int nrows_x,
                                           const int nchannels_x,
                                           const int nchannels_y,
                                           queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_p021_f16_f32(vx, y, dst, ncols_x, nrows_x, nchannels_x,
                                     nchannels_y, item_ct1);
            });
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void ggml_mul_mat_vec_nc_bf16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_nc_bf16_f32(vx, y, dst, ncols_x, nrows_x,
                                    stride0_x, stride1_x, stride2_x, stride3_x,
                                    channel_stride_y, nchannels_y / nchannels_x, item_ct1);
        });
}
#endif

static void ggml_mul_mat_vec_nc_f16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_nc_f16_f32(vx, y, dst, ncols_x, nrows_x,
                                       stride0_x, stride1_x, stride2_x, stride3_x,
                                       channel_stride_y, nchannels_y / nchannels_x, item_ct1);
            });
    }
}



static void scale_f32_sycl(const float *x, float *dst, const float scale, const float bias,
                           const int k, queue_ptr stream) {
    const int num_blocks = (k + SYCL_SCALE_BLOCK_SIZE - 1) / SYCL_SCALE_BLOCK_SIZE;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) *
                              sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE),
                          sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE)),
        [=](sycl::nd_item<3> item_ct1) {
            scale_f32(x, dst, scale, bias, k, item_ct1);
        });
}


static void sum_rows_f32_sycl(const float *x, float *dst, const int ncols,
                              const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1)
                             [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 k_sum_rows_f32(x, dst, ncols, item_ct1);
                             });
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static void init_argsort_indices_padded(
        int * idx,
        const int nrows,
        const int ncols_pad,
        const sycl::nd_item<1> & item_ct1) {
    const size_t gid = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    idx[gid] = (int) (gid % (size_t) ncols_pad);
}

template <ggml_sort_order order, typename T>
static void argsort_i32_global_pass(const T *                x,
                                        int *                    idx,
                                        const int                ncols,
                                        const int                nrows,
                                        const int                ncols_pad,
                                        const int                j,
                                        const int                k,
                                        const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols_pad);
    const int col = (int) (gid % (size_t) ncols_pad);
    const int ixj = col ^ j;

    if (ixj <= col || ixj >= ncols_pad) {
        return;
    }

    const size_t base  = (size_t) row * (size_t) ncols_pad;
    const size_t pos_a = base + (size_t) col;
    const size_t pos_b = base + (size_t) ixj;

    const int a = idx[pos_a];
    const int b = idx[pos_b];
    const T * x_row = x + (size_t) row * ncols;

    bool do_swap = false;

    if ((col & k) == 0) {
        if (a >= ncols ||
            (b < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x_row[a] > x_row[b] :
                  x_row[a] < x_row[b]))) {
            do_swap = true;
        }
    } else {
        if (b >= ncols ||
            (a < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x_row[a] < x_row[b] :
                  x_row[a] > x_row[b]))) {
            do_swap = true;
        }
    }

    if (do_swap) {
        idx[pos_a] = b;
        idx[pos_b] = a;
    }
}

static void copy_argsort_indices_unpadded(const int *              idx_padded,
                                          int *                    dst,
                                          const int                nrows,
                                          const int                ncols,
                                          const int                ncols_pad,
                                          const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols);
    const int col = (int) (gid % (size_t) ncols);

    dst[(size_t) row * (size_t) ncols + (size_t) col] = idx_padded[(size_t) row * (size_t) ncols_pad + (size_t) col];
}

template<typename T>
static void argsort_i32_sycl(const T *x, int *dst, const int ncols,
                                 const int nrows, ggml_sort_order order,
                                 queue_ptr stream, int device, ggml_sycl_pool & pool) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);
    const size_t shared_mem = (size_t) ncols_pad * sizeof(int);
    const size_t smpbo = ggml_sycl_info().devices[device].smpbo;

    if (shared_mem > smpbo) {
        ggml_sycl_pool_alloc<int> idx_padded_alloc(pool, (size_t) nrows * (size_t) ncols_pad);
        int *                     idx_padded = idx_padded_alloc.get();

        constexpr size_t block_size     = 256;
        const size_t     total_padded   = (size_t) nrows * (size_t) ncols_pad;
        const size_t     nblocks_padded = (total_padded + block_size - 1) / block_size;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item_ct1) { init_argsort_indices_padded(idx_padded, nrows, ncols_pad, item_ct1); });

        for (uint32_t k = 2; k <= (uint32_t) ncols_pad; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                if (order == GGML_SORT_ORDER_ASC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_i32_global_pass<GGML_SORT_ORDER_ASC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                             k, item_ct1);
                        });
                } else if (order == GGML_SORT_ORDER_DESC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_i32_global_pass<GGML_SORT_ORDER_DESC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                              k, item_ct1);
                        });
                } else {
                    GGML_ABORT("invalid sort order");
                }
            }
        }

        const size_t total   = (size_t) nrows * (size_t) ncols;
        const size_t nblocks = (total + block_size - 1) / block_size;
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nblocks * block_size), sycl::range<1>(block_size)),
                             [=](sycl::nd_item<1> item_ct1) {
                                 copy_argsort_indices_unpadded(idx_padded, dst, nrows, ncols, ncols_pad, item_ct1);
                             });

        return;
    }

    int nth = 1;
    int max_block_size = ggml_sycl_info().max_work_group_sizes[device];
    while (nth < ncols_pad && nth < max_block_size)
        nth *= 2;
    if (nth > max_block_size)
        nth = max_block_size;

    const int tasks_per_thread = ncols_pad / nth;

    const sycl::range<3> block_dims(1, 1, nth);
    const sycl::range<3> block_nums(1, nrows, 1);

    if (order == GGML_SORT_ORDER_ASC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_i32<GGML_SORT_ORDER_ASC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (order == GGML_SORT_ORDER_DESC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_i32<GGML_SORT_ORDER_DESC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else {
        GGML_ABORT("fatal error");
    }
}

// Scan and block merge, shared by every launch shape below so a partitioned row uses the
// same insertion order as an unpartitioned one.
//
// src_map  != nullptr: report src_map[col] instead of col, so a merge pass can carry the
//                      original column index through.
// out_vals != nullptr: also emit the k winning values, for a later merge pass.
// swap01:              emit in the output order the single-pass path uses.
template<typename T>
static void top_k_scan_merge(
    const T *       src_vals,
    const int32_t * src_map,
    const int       begin,
    const int       end,
    const int       k,
    const int       block_size,
    float *         shared_vals,
    int *           shared_idx,
    float *         out_vals,
    int32_t *       out_idx,
    const bool      swap01,
    const sycl::nd_item<1> & item_ct1
) {
    const int tid = item_ct1.get_local_id(0);

    // The running top-k lives in SLM (shared local memory) rather than a private array:
    // an array indexed by a runtime position cannot be register-allocated, so a private
    // one lands in scratch, i.e. device memory, and insertion is this kernel's dominant
    // cost.
    //
    // Lane-strided (lv[i * block_size]) rather than lane-blocked (lv[i]) so a given i is
    // contiguous across lanes; a k-strided layout would put every lane of a shift step in
    // the same SLM bank.
    float * lv = shared_vals + tid;
    int * li = shared_idx + tid;

    for (int i = 0; i < k; i++) {
        lv[i * block_size] = -FLT_MAX;
        li[i * block_size] = -1;
    }

    // The k-th best, cached in a register. The reject test is taken for the large
    // majority of elements scanned, and in that case touches no memory.
    float kth = -FLT_MAX;

    for (int col = begin + tid; col < end; col += block_size) {
        float val = (float) src_vals[col];

        if (val > kth) {
            int pos = k - 1;
            while (pos > 0 && val > lv[(pos - 1) * block_size]) {
                pos--;
            }

            for (int i = k - 1; i > pos; i--) {
                lv[i * block_size] = lv[(i - 1) * block_size];
                li[i * block_size] = li[(i - 1) * block_size];
            }
            lv[pos * block_size] = val;
            li[pos * block_size] = src_map ? src_map[col] : col;

            kth = lv[(k - 1) * block_size];
        }
    }

    sycl::group_barrier(item_ct1.get_group());

    if (tid != 0) {
        return;
    }

    // Same treatment for the merge accumulator, past the per-lane region.
    float * fv = shared_vals + (size_t) k * block_size;
    int * fi = shared_idx + (size_t) k * block_size;

    for (int i = 0; i < k; i++) {
        fv[i] = -FLT_MAX;
        fi[i] = -1;
    }

    float fkth = -FLT_MAX;

    // Candidates are visited in the same (t, i) order as before, so tie-breaking is
    // unchanged.
    for (int t = 0; t < block_size; t++) {
        for (int i = 0; i < k; i++) {
            float val = shared_vals[i * block_size + t];

            if (val <= fkth) {
                // Lane t's list is sorted descending, so once one of its entries loses
                // to the k-th best, every later entry loses too. fkth only rises, so
                // that stays true for the rest of the merge. This turns the merge from
                // block_size*k steps into roughly block_size plus the candidates
                // accepted.
                break;
            }

            int idx = shared_idx[i * block_size + t];

            int pos = k - 1;
            while (pos > 0 && val > fv[pos - 1]) {
                pos--;
            }

            for (int j = k - 1; j > pos; j--) {
                fv[j] = fv[j - 1];
                fi[j] = fi[j - 1];
            }
            fv[pos] = val;
            fi[pos] = idx;

            fkth = fv[k - 1];
        }
    }

    if (out_vals) {
        for (int i = 0; i < k; i++) {
            out_vals[i] = fv[i];
        }
    }

    for (int i = 0; i < k; i++) {
        out_idx[i] = fi[i];
    }

    if (swap01 && k > 1) {
        int32_t temp = out_idx[0];
        out_idx[0] = out_idx[1];
        out_idx[1] = temp;
    }
}

template<typename T>
static void top_k_sycl(
    ggml_backend_sycl_context & ctx,
    const T * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    // A row is scanned by exactly one work-group, so a vocabulary-sized row leaves the
    // rest of the device idle. What the scan is short of is memory requests in flight,
    // not bandwidth or per-request latency, so lanes in flight is the lever: split the
    // row across independent work-groups, have each emit its partition's top-k, and
    // merge those nsplit*k candidates in a second launch.
    //
    // split_block trades parallelism against SLM residency. Its cost is
    // (split_block + 1) * k * 8 bytes of SLM per group, so at the k <= 32 ceiling 128
    // lanes need about 33 KB, which leaves a single resident group per Xe-core. Revisit
    // if the supported k ever grows.
    constexpr int split_block = 128;
    constexpr int max_splits  = 128;
    constexpr int min_cols    = 8192;

    int nsplit = 1;
    if (ncols >= min_cols) {
        // A partition is then always >= split_block = 128 columns, hence always more than
        // the k <= 32 ceiling, so no pass is ever padded with -FLT_MAX sentinels.
        const int64_t want = ncols / split_block;
        nsplit = (int) (want > max_splits ? max_splits : want);
    }

    if (nsplit > 1) {
        const int nchunk = (int) ((ncols + nsplit - 1) / nsplit);
        const size_t ncand = (size_t) nrows * nsplit * k;

        ggml_sycl_pool_alloc<float>   part_vals(ctx.pool(), ncand);
        ggml_sycl_pool_alloc<int32_t> part_idx(ctx.pool(), ncand);

        float *   pv = part_vals.get();
        int32_t * pi = part_idx.get();

        const sycl::range<1> block_dims(split_block);

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows * nsplit) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int grp = item_ct1.get_group(0);
                    const int row = grp / nsplit;
                    const int part = grp % nsplit;

                    const int begin = part * nchunk;
                    int end = begin + nchunk;
                    if (end > (int) ncols) {
                        end = (int) ncols;
                    }

                    top_k_scan_merge(
                        src + (int64_t) row * ncols, nullptr, begin, end, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        pv + (size_t) grp * k, pi + (size_t) grp * k, false, item_ct1);
                });
        });

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int row = item_ct1.get_group(0);
                    const size_t off = (size_t) row * nsplit * k;

                    top_k_scan_merge(
                        pv + off, pi + off, 0, nsplit * k, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
                });
        });

        return;
    }

    // Short rows: one work-item per column and k work-group argmax rounds.
    // Ties take the lower column.
    const int wg = std::max(WARP_SIZE, next_power_of_2((int) ncols));
    if (wg <= ggml_sycl_info().max_work_group_sizes[ctx.device]) {
        main_stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nrows * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item_ct1) {
                const int64_t row = item_ct1.get_group(0);
                const int     tid = item_ct1.get_local_id(0);
                const auto    grp = item_ct1.get_group();

                // NaN is never preferred, and every round still has a winner since k <= ncols
                const float x     = tid < ncols ? (float) src[row * ncols + tid] : -INFINITY;
                const float val   = sycl::isnan(x) ? -INFINITY : x;
                bool        taken = tid >= ncols;
                for (int i = 0; i < k; i++) {
                    const float cand   = taken ? -INFINITY : val;
                    const float best   = sycl::reduce_over_group(grp, cand, sycl::maximum<float>());
                    const int   winner = sycl::reduce_over_group(grp, !taken && cand == best ? tid : INT_MAX,
                                                                 sycl::minimum<int>());
                    if (tid == winner) {
                        dst_indices[row * k + i] = tid;
                        taken = true;
                    }
                }
            });
        return;
    }

    const int block_size = 128;

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((block_size + 1) * k), cgh);
        sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((block_size + 1) * k), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int row = item_ct1.get_group(0);

                if (row >= nrows) return;

                top_k_scan_merge(
                    src + (int64_t) row * ncols, nullptr, 0, (int) ncols, k, block_size,
                    shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                    shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                    nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
            });
    });
}

template<typename T>
static void argmax_i32_sycl(const T *x, int *dst, const int ncols,
                               const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, SYCL_ARGMAX_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    constexpr size_t shared_count = SYCL_ARGMAX_BLOCK_SIZE;

    stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<T, 1> shared_data(
            sycl::range<1>(shared_count), cgh);
        sycl::local_accessor<int, 1> shared_indices(
            sycl::range<1>(shared_count), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                const int tid = item_ct1.get_local_id(2);
                const int row = item_ct1.get_global_id(1);

                T max_val = T(-INFINITY);
                int max_idx = -1;

                for (int64_t col = tid; col < ncols; col += SYCL_ARGMAX_BLOCK_SIZE) {
                    const T val = x[row * ncols + col];
                    if (val >= max_val) {
                        max_val = val;
                        max_idx = col;
                    }
                }

                shared_data[tid] = max_val;
                shared_indices[tid] = max_idx;
                sycl::group_barrier(item_ct1.get_group());

                for (int stride = SYCL_ARGMAX_BLOCK_SIZE/2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        const T val1 = shared_data[tid];
                        const T val2 = shared_data[tid + stride];
                        if (val2 > val1 || (val2 == val1 && shared_indices[tid + stride] > shared_indices[tid])) {
                            shared_data[tid] = val2;
                            shared_indices[tid] = shared_indices[tid + stride];
                        }
                    }
                    sycl::group_barrier(item_ct1.get_group());
                }


                if (tid == 0) {
                    dst[row] = shared_indices[0];
                }
            });
    });
}

static dpct::err0 ggml_sycl_cpy_tensor_2d(void *dst,
                                          const struct ggml_tensor *src,
                                          int64_t i3, int64_t i2,
                                          int64_t i1_low, int64_t i1_high,
                                          queue_ptr stream) try {

    dpct::memcpy_direction kind;
    char * src_ptr;
    if (src->buffer == nullptr) {
        // pool scratch of a fusion (see ggml_backend_buffer_is_sycl_split): device memory
        kind    = dpct::device_to_device;
        src_ptr = (char *) src->data;
    } else if (ggml_backend_buffer_is_host(src->buffer)) {
        kind = dpct::host_to_device;
        //GGML_SYCL_DEBUG("%s: Host buffer type src tensor\n", __func__);
        src_ptr = (char *) src->data;
        // GGML_SYCL_DEBUG("ggml_sycl_cpy_tensor_2d  GGML_BACKEND_TYPE_CPU src_ptr %p\n", src_ptr);
    } else if (ggml_backend_buffer_is_sycl(src->buffer)) {
        // If buffer is a SYCL buffer
        //GGML_SYCL_DEBUG("%s: SYCL buffer type src tensor\n", __func__);
        kind    = dpct::device_to_device;
        src_ptr = (char *) src->data;
    } else if (ggml_backend_buffer_is_sycl_split(src->buffer)) {
        /*
        If buffer is a SYCL split buffer
        */
        //GGML_SYCL_DEBUG("%s: Split buffer type src tensor\n", __func__);
        GGML_ASSERT(i1_low == 0 && i1_high == src->ne[1]);
        kind = dpct::device_to_device;
        ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) src->extra;
        int id;
        SYCL_CHECK(CHECK_TRY_ERROR(
            id = get_current_device_id()));
        // GGML_SYCL_DEBUG("current device index %d\n", id);
        src_ptr = (char *) extra->data_device[id];
    } else {
        // GGML_SYCL_DEBUG("GGML_ABORT("fatal error")\n");
        GGML_ABORT("fatal error");
    }
    char * dst_ptr = (char *) dst;

    GGML_TENSOR_LOCALS_1(int64_t, ne, src, ne);
    GGML_TENSOR_LOCALS(int64_t, nb, src, nb);
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        // GGML_SYCL_DEBUG("stream->memcpy: dst_ptr=%p, x=%p, size=%lu\n", dst_ptr, x, i1_diff * nb1);
        // return CHECK_TRY_ERROR(stream->memcpy(dst_ptr, x, i1_diff * nb1));
        return CHECK_TRY_ERROR(dpct::async_dpct_memcpy(dst_ptr, x, i1_diff * nb1,
                                    kind, *stream));

    } else if (nb0 == ts) {
        return CHECK_TRY_ERROR(
            dpct::async_dpct_memcpy(dst_ptr, ts * ne0 / bs, x, nb1,
                                    ts * ne0 / bs, i1_diff, kind, *stream));
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            dpct::err0 r = CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                rd, ts / bs, rx, nb0, ts / bs, ne0, kind, *stream));
            /*
            DPCT1001:85: The statement could not be removed.
            */
            /*
            DPCT1000:86: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (r != 0) return r;
        }
        return 0;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if GGML_SYCL_DNNL
// F32 GEMMs below this size (row_diff * src1_ncols * ne10) call oneMKL directly instead of oneDNN
static constexpr int64_t SYCL_F32_DNNL_MIN_GEMM_FLOPS = 256 * 256 * 256;
#endif

// GGML_SYCL_F32_MV_TYPES: the 16-bit types the one-token mat-vecs of f32 weights (the MoE router) may read a copy in,
// bit 0 BF16, bit 1 F16 (default 3). The first set type the device supports wins; none keeps f32. Only the ESIMD
// mat-vecs read the copy. BF16 needs the compiler's bfloat16 extension only: the kernels widen it by a shift.
static ggml_type ggml_sycl_mv16_type(const queue_ptr & stream) {
    static const int mask = ggml_sycl_get_env("GGML_SYCL_F32_MV_TYPES", 3);
    if (!g_ggml_sycl_enable_esimd) {
        return GGML_TYPE_F32;
    }
    const sycl::device dev = stream->get_device();
#ifdef GGML_SYCL_HAS_BF16
    if (mask & 1) {
        return GGML_TYPE_BF16;
    }
#endif
    if ((mask & 2) && dev.has(sycl::aspect::fp16)) {
        return GGML_TYPE_F16;
    }
    return GGML_TYPE_F32;
}

struct ggml_sycl_mv16_weight {
    const void * data = nullptr;
    ggml_type    type = GGML_TYPE_F32;
};

// the weight types the one-token f32 mat-vec fusions (matvec epilogue, f32 siblings) take: f32, which they read
// through a 16-bit copy, and f16 / bf16 weights (llama stores F32 weights those hold exactly so), read as they are;
// the kernels widen the weight in registers and sum in f32 either way
static bool ggml_sycl_mv16_weight_type_ok(ggml_type type) {
#ifdef GGML_SYCL_HAS_BF16
    if (type == GGML_TYPE_BF16) {
        return g_ggml_sycl_enable_esimd;
    }
#endif
    if (type == GGML_TYPE_F16) {
        return g_ggml_sycl_enable_esimd;
    }
    return type == GGML_TYPE_F32;
}

// the 16-bit copy of weight w, made on first use and kept as long as its buffer; empty when off, w is not an f32
// weight, or the queue is recording a graph
static ggml_sycl_mv16_weight ggml_sycl_mv16_copy(const ggml_tensor * w, const queue_ptr & stream) {
    // already 16-bit: the kernels widen it and sum in f32, as for the copy
    if ((w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16) && ggml_sycl_mv16_weight_type_ok(w->type) &&
        ggml_is_contiguous(w)) {
        return { w->data, w->type };
    }
    if (w->type != GGML_TYPE_F32 || w->view_src || !w->buffer || !ggml_backend_buffer_is_sycl(w->buffer) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_is_contiguous(w)) {
        return {};
    }
    auto * bctx = (ggml_backend_sycl_buffer_context *) w->buffer->context;
    static ggml_type types[GGML_SYCL_MAX_DEVICES] = {};
    static bool      known[GGML_SYCL_MAX_DEVICES] = {};
    if (!known[bctx->device]) {
        types[bctx->device] = ggml_sycl_mv16_type(stream);
        known[bctx->device] = true;
    }
    const ggml_type type = types[bctx->device];
    if (type == GGML_TYPE_F32) {
        return {};
    }
    auto it = bctx->mv16_copies.find(w);
    if (it != bctx->mv16_copies.end()) {
        return { it->second, type };
    }
    if (stream->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) {
        return {};
    }
    const int64_t n = ggml_nelements(w);
    auto * h = (uint16_t *) ggml_sycl_malloc_device(n * sizeof(uint16_t), *stream);
    if (!h) {
        return {};
    }
    const float * src = (const float *) w->data;
    if (type == GGML_TYPE_BF16) {
        // round to nearest even; the qwen4exp router weights are bf16 values, so this is exact there
        stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t u = sycl::bit_cast<uint32_t>(src[i]);
            h[i] = (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        });
    } else {
        stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { h[i] = sycl::bit_cast<uint16_t>((sycl::half) src[i]); });
    }
    bctx->mv16_copies[w] = h;
    GGML_LOG_DEBUG("%s: %s copy of %s [%lld x %lld]\n", __func__, ggml_type_name(type), w->name, (long long) w->ne[0],
                   (long long) w->ne[1]);
    return { h, type };
}

// GGML_SYCL_BF16X3_MIN_ROWS (default 128): the fewest weight rows for which a bf16 weight with an F32 request runs
// as one bf16 GEMM over the exactly split activation. The split writes and rereads the activation three times; with
// few rows (the qwen4exp hc injects, [10240, 4]) widening the small weight to f32 costs far less, and the f32 GEMM
// is cheap there. With many rows (the router, 512) the f32 GEMM's compute is the larger cost.
static int64_t ggml_sycl_bf16x3_min_rows() {
    static const int64_t rows = ggml_sycl_get_env("GGML_SYCL_BF16X3_MIN_ROWS", 128);
    return rows;
}

inline void ggml_sycl_op_mul_mat_sycl(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream) try {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne00 == ne10);

    const int64_t row_diff = row_high - row_low;

    int id;
    SYCL_CHECK(
        CHECK_TRY_ERROR(id = get_current_device_id()));

    const int64_t ne0 = dst->ne[0]; // used by MKL only
    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int ldc = id == ctx.device ? ne0 : row_diff; // used by MKL only

    if (src1_ncols == 1 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && row_low == 0 &&
        row_diff == src0->ne[1] && row_diff >= 128 && (const void *) src0_dd_i == src0->data) {
        const ggml_sycl_mv16_weight w16 = ggml_sycl_mv16_copy(src0, stream);
        if (w16.data && ggml_sycl_mv16_mat_vec_esimd(w16.data, w16.type, src1_ddf_i, dst_dd_i, row_diff, ne10, ne00, stream)) {
            return;
        }
    }

#ifdef GGML_SYCL_F16
    bool use_fp16 = true;  // TODO(Yu) SYCL capability check
#else
    bool use_fp16 = false;
#endif

#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    // Fast path for bf16 src0
    if (src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
        ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device()) && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] &&
        (ggml_sycl_src1_bf16_ok(dst) || (src1->type == GGML_TYPE_F32 && row_diff >= ggml_sycl_bf16x3_min_rows()))) {
        using bf16_t = sycl::ext::oneapi::bfloat16;
        if (!ggml_sycl_src1_bf16_ok(dst)) {
            // F32 requested [TAG_GGML_PREC] (llama stores F32 weights bf16 holds exactly as bf16): split each f32
            // activation exactly into three bf16 parts (8 significand bits each, 24 in all) and run one bf16 GEMM
            // over the 3N columns. A bf16 x bf16 product is exact in f32 and the GEMM accumulates in f32, so the
            // sum of the three slices is the f32 GEMM up to summation order, and the weight is read as it is.
            const int64_t n   = src1_ncols * ne10;
            const int64_t m   = src1_ncols * row_diff;
            ggml_sycl_pool_alloc<bf16_t> parts(ctx.pool(), 3 * n);
            ggml_sycl_pool_alloc<float>  slices(ctx.pool(), 3 * m);
            bf16_t *      p   = parts.get();
            const float * x   = src1_ddf_i;
            stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                const float  v   = x[i];
                const bf16_t hi  = bf16_t(v);
                const float  r1  = v - (float) hi;  // exact: the bits rounding dropped
                const bf16_t mid = bf16_t(r1);
                const bf16_t lo  = bf16_t(r1 - (float) mid);
                p[i]         = hi;
                p[n + i]     = mid;
                p[2 * n + i] = lo;
            });
            DnnlGemmWrapper::row_gemm(ctx, row_diff, 3 * src1_ncols, ne10,
                                      src0_dd_i, DnnlGemmWrapper::to_dt<bf16_t>(),
                                      p, DnnlGemmWrapper::to_dt<bf16_t>(),
                                      slices.get(), DnnlGemmWrapper::to_dt<float>(), stream, /*f16_math=*/false);
            const float * c = slices.get();
            float *       d = dst_dd_i;
            stream->parallel_for(sycl::range<1>(m), [=](sycl::id<1> i) { d[i] = (c[2 * m + i] + c[m + i]) + c[i]; });
            GGML_UNUSED(src1_ddq_i);
            GGML_UNUSED(src1_padded_row_size);
            return;
        }
        ggml_sycl_pool_alloc<bf16_t> src1_as_bf16(ctx.pool(), src1_ncols*ne10);
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_ddf_i, src1_as_bf16.get(), src1_ncols*ne10, stream);
        } else {
            stream->memcpy(src1_as_bf16.get(), src1_ddf_i, src1_ncols*ne10*sizeof(bf16_t));
        }
        DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10,
                                  src0_dd_i, DnnlGemmWrapper::to_dt<bf16_t>(),
                                  src1_as_bf16.get(), DnnlGemmWrapper::to_dt<bf16_t>(),
                                  dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
        GGML_UNUSED(dst);
        GGML_UNUSED(src1_ddq_i);
        GGML_UNUSED(src1_padded_row_size);
        return;
    }
#endif

    // dequantize inside the GEMM instead of writing the f16 weights out and reading them back; src1
    // goes in its own type, so there is no separate conversion pass
    if (g_ggml_sycl_fused_gemm && ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {
        // the reorder (SoA) offsets are relative to the start of the reordered region, so the
        // fused GEMM only runs on a reordered weight when it gets that base pointer
        const auto * src0_extra_fg  = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool   src0_reordered = src0_extra_fg && src0_extra_fg->optimized_feature.is_reordered();
        if ((!src0_reordered || src0_dd_i == (const char *) src0->data) &&
            ggml_sycl_fused_dequant_gemm(src0->type, src0_dd_i, src1_ddf_i, src1->type, ggml_sycl_src1_prec(dst),
                                         dst_dd_i, row_diff, src1_ncols, ne10, ldc, src0_reordered, ctx.pool(),
                                         stream)) {
            return;
        }
    }

    // the f16 route converts src1 to f16 [TAG_GGML_PREC]
    use_fp16 = use_fp16 && ggml_sycl_src1_f16_ok(dst);
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && use_fp16 && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        ggml_sycl_pool_alloc<sycl::half> src1_as_f16(ctx.pool());
        if (src1->type != GGML_TYPE_F16) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_sycl(src1_ddf_i, src1_as_f16.get(), ne, stream);
        }
        const sycl::half *src1_ptr = src1->type == GGML_TYPE_F16
                ? (const sycl::half *)src1_ddf_i
                : src1_as_f16.get();

        // the f16 copy of src0 is pool scratch outside the graph plan: convert a wide weight in row slices
        // of GGML_SYCL_DEQUANT_SLICE_KIB (0 = whole) and run one GEMM per slice
        static const size_t slice_bytes = (size_t) ggml_sycl_get_env("GGML_SYCL_DEQUANT_SLICE_KIB", 16384) << 10;
        int64_t slice_rows = row_diff;
        if (src0->type != GGML_TYPE_F16 && slice_bytes > 0 && (size_t) row_diff * ne00 * sizeof(sycl::half) > slice_bytes &&
            ggml_sycl_dequant_rows_to_f16(dst, src0_dd_i, 0, 0, nullptr, stream)) {
            slice_rows = std::max<int64_t>(64, slice_bytes / (ne00 * sizeof(sycl::half)) / 64 * 64);
        }

        ggml_sycl_pool_alloc<sycl::half> src0_as_f16(ctx.pool());
        if (src0->type != GGML_TYPE_F16) {
            src0_as_f16.alloc(std::min(slice_rows, row_diff) * ne00);
        }
        // the ESIMD decoders of these types are also the faster ones for a whole weight
        const auto * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool dequant_rows = slice_rows < row_diff ||
                                  (ggml_sycl_dense_mv_supports_type(src0->type) && src0_extra && src0_extra->optimized_feature.is_reordered() &&
                                   ggml_sycl_dequant_rows_to_f16(dst, src0_dd_i, 0, 0, nullptr, stream));
        for (int64_t r0 = 0; r0 < row_diff; r0 += slice_rows) {
            const int64_t nr = std::min(slice_rows, row_diff - r0);
            const sycl::half * src0_ptr = (const sycl::half *) src0_dd_i + r0 * ne00;
            if (src0->type != GGML_TYPE_F16) {
                scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                     " : converting src0 to fp16");
                if (!dequant_rows) {
                    const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src0->type, dst);
                    GGML_ASSERT(to_fp16_sycl != nullptr);
                    to_fp16_sycl(src0_dd_i, src0_as_f16.get(), row_diff * ne00, stream);
                } else {
                    GGML_ASSERT(ggml_sycl_dequant_rows_to_f16(dst, src0_dd_i, r0, nr, src0_as_f16.get(), stream));
                }
                src0_ptr = src0_as_f16.get();
            }
            float * dst_ptr = dst_dd_i + r0;

#if GGML_SYCL_DNNL
            if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx, nr, src1_ncols, ne10, src0_ptr, DnnlGemmWrapper::to_dt<sycl::half>(),
                                          src1_ptr, DnnlGemmWrapper::to_dt<sycl::half>(), dst_ptr,
                                          DnnlGemmWrapper::to_dt<float>(), stream, true, nr == row_diff ? 0 : ldc);
            }
            else
#endif
            {
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm(
                    *stream, oneapi::mkl::transpose::trans,
                    oneapi::mkl::transpose::nontrans, nr, src1_ncols, ne10,
                    &alpha, src0_ptr, dpct::library_data_t::real_half, ne00,
                    src1_ptr, dpct::library_data_t::real_half, ne10, &beta,
                    dst_ptr, dpct::library_data_t::real_float, ldc,
                    dpct::library_data_t::real_float)));
            }
        }
    } else {
        ggml_sycl_pool_alloc<float> src0_ddq_as_f32(ctx.pool());
        ggml_sycl_pool_alloc<float> src1_ddq_as_f32(ctx.pool());
        if (src0->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src0->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_sycl(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src1->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_sycl(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }
        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        {
#if GGML_SYCL_DNNL
            const int64_t gemm_flops = (int64_t)row_diff * src1_ncols * ne10;
            const bool use_mkl_direct = gemm_flops < SYCL_F32_DNNL_MIN_GEMM_FLOPS;
            if (g_ggml_sycl_enable_dnn && !use_mkl_direct && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                // f16 math only where the op allows f16 operands [TAG_GGML_PREC]
                DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10, src0_ddf_i,
                                          DnnlGemmWrapper::to_dt<float>(), src1_ddf1_i, DnnlGemmWrapper::to_dt<float>(),
                                          dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream, ggml_sycl_src1_f16_ok(dst));
            }
            else
#endif
            {
                // one split-K kernel in place of the library GEMM for the small shapes
                if (g_ggml_sycl_small_gemm &&
                    ggml_sycl_small_gemm_f32(src0_ddf_i, src1_ddf1_i, dst_dd_i, row_diff, src1_ncols, ne10, ne00, ldc, stream)) {
                    return;
                }
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                SYCL_CHECK(CHECK_TRY_ERROR(oneapi::mkl::blas::column_major::gemm(
                    *stream, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, row_diff,
                    src1_ncols, ne10, dpct::get_value(&alpha, *stream), src0_ddf_i, ne00, src1_ddf1_i, ne10,
                    dpct::get_value(&beta, *stream), dst_dd_i, ldc)));
            }
        }
    }
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void ggml_sycl_op_sum(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ne = ggml_nelements(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ne <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ne, 1, main_stream);
}

inline void ggml_sycl_op_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);

    main_stream->parallel_for(
        sycl::range<1>(nrows),
        [=](sycl::id<1> row) {
            dst_dd[row] /= ncols;
        }
    );
}


template<typename T>
static void ggml_sycl_op_argsort_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const T * src0_dd = static_cast<const T *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);


    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);

    GGML_ASSERT(ncols > 0 && ncols <= (1 << 30) && nrows <= INT32_MAX / ncols);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

    argsort_i32_sycl(src0_dd, (int *)dst_dd, ncols, nrows, order,
                         main_stream, ctx.device, ctx.pool());
}

inline void ggml_sycl_op_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_SYCL_DISPATCH_FLOAT_TYPES(dst->src[0]->type, T,
        ggml_sycl_op_argsort_impl<T>(ctx, dst));
}

template<typename T>
static void ggml_sycl_op_top_k_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const T * src0_dd = static_cast<const T *>(src0->data);
    int32_t * dst_dd = static_cast<int32_t *>(dst->data);

    const int k = dst->ne[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    GGML_ASSERT(k > 0);
    GGML_ASSERT(k <= ncols);

    if (k <= SYCL_TOP_K_SCAN_MERGE_MAX_K) {
        top_k_sycl(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    } else {
        ggml_sycl_top_k_radix(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    }
}

static void ggml_sycl_op_top_k(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_SYCL_DISPATCH_FLOAT_TYPES(dst->src[0]->type, T,
        ggml_sycl_op_top_k_impl<T>(ctx, dst));
}

template<typename T>
static void ggml_sycl_op_argmax_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const T * src0_dd = static_cast<const T *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols > 0 && ncols <= INT32_MAX && nrows <= INT32_MAX / ncols);

    argmax_i32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_SYCL_DISPATCH_FLOAT_TYPES(dst->src[0]->type, T,
        ggml_sycl_op_argmax_impl<T>(ctx, dst));
}

static void tri_f32_sycl(
    const float * src,
    float * dst,
    const int64_t ne0,
    const int64_t ne1,
    const int64_t ne2,
    const int64_t ne3,
    const ggml_tri_type ttype,
    dpct::queue_ptr main_stream
) {
    const size_t total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;

    main_stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> tid) {
        const int64_t idx = (int64_t) tid[0];

        const int64_t i0 = idx % ne0;
        const int64_t t1 = idx / ne0;
        const int64_t i1 = t1 % ne1;

        bool keep = false;
        switch (ttype) {
            case GGML_TRI_TYPE_LOWER:      keep = (i0 <  i1); break;
            case GGML_TRI_TYPE_LOWER_DIAG: keep = (i0 <= i1); break;
            case GGML_TRI_TYPE_UPPER:      keep = (i0 >  i1); break;
            case GGML_TRI_TYPE_UPPER_DIAG: keep = (i0 >= i1); break;
            default: keep = false; break;
        }

        dst[idx] = keep ? src[idx] : 0.0f;
    });
}

static void ggml_sycl_op_tri(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    const int64_t ne0 = src0->ne[0];
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];
    const int64_t ne3 = src0->ne[3];

    tri_f32_sycl(src0_dd, dst_dd, ne0, ne1, ne2, ne3, ttype, main_stream);
}

static void scale_f32_strided_sycl(const float * x, float * dst, const float scale, const float bias,
                                   const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                   const int64_t nelements,
                                   const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   dpct::queue_ptr stream) {
    constexpr int64_t BLOCK = 256;
    const int64_t n_blocks = (nelements + BLOCK - 1) / BLOCK;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_blocks * BLOCK), sycl::range<1>(BLOCK)),
        [=](sycl::nd_item<1> it) {
            const int64_t i = it.get_global_id(0);
            if (i >= nelements) {
                return;
            }
            const int64_t i3 = i / (ne2 * ne1 * ne0);
            const int64_t r3 = i - i3 * ne2 * ne1 * ne0;
            const int64_t i2 = r3 / (ne1 * ne0);
            const int64_t r2 = r3 - i2 * ne1 * ne0;
            const int64_t i1 = r2 / ne0;
            const int64_t i0 = r2 - i1 * ne0;
            const float v = *(const float *) ((const char *) x + i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03);
            dst[i] = v * scale + bias;
        });
}

inline void ggml_sycl_op_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    // the kernel indexes in 32-bit
    GGML_ASSERT(ggml_nelements(dst->src[0]) <= INT32_MAX);

    //scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(dst->src[0]), main_stream);
    /*
    DPCT1010:87: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
const ggml_tensor * src0 = dst->src[0];
if (ggml_is_contiguous(src0)) {
    scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(src0), main_stream);
} else {
    GGML_ASSERT(ggml_is_contiguous(dst));
    scale_f32_strided_sycl(src0_dd, dst_dd, scale, bias,
                           src0->ne[0], src0->ne[1], src0->ne[2], ggml_nelements(src0),
                           src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3], main_stream);
}


    SYCL_CHECK(0);
}

static void ggml_sycl_set_peer_access(const int n_tokens, [[maybe_unused]] int main_device) {
    static bool peer_access_enabled = false;

    const bool enable_peer_access = n_tokens <= GGML_SYCL_PEER_MAX_BATCH_SIZE;

    if (peer_access_enabled == enable_peer_access) {
        return;
    }

#ifdef NDEBUG
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));

        for (int id_other = 0; id_other < ggml_sycl_info().device_count; ++id_other) {
            if (i == id_other) {
                continue;
            }
            if (i != main_device && id_other != main_device) {
                continue;
            }

            // int can_access_peer;
            // SYCL_CHECK(syclDeviceCanAccessPeer(&can_access_peer, id, id_other));
            // if (can_access_peer) {
            //     if (enable_peer_access) {
            //         SYCL_CHECK(syclDeviceEnablePeerAccess(id_other, 0));
            //     } else {
            //         SYCL_CHECK(syclDeviceDisablePeerAccess(id_other));
            //     }
            // }
        }
    }
#endif // NDEBUG

    peer_access_enabled = enable_peer_access;
}

template <template <int> typename quantize_f>
static void ggml_sycl_op_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                 const ggml_tensor *src1, ggml_tensor *dst,
                                 ggml_sycl_op_mul_mat_t op) try {

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne);

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    const int64_t nrows1 = ggml_nrows(src1);

    GGML_ASSERT(ne03 == ne13);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    const int nb2 = dst->nb[2];
    const int nb3 = dst->nb[3];

    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(dst->buffer));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src1->buffer));

    GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0);

    const int64_t i02_divisor = ne12 / ne02;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    ggml_tensor_extra_gpu * src0_extra = (ggml_tensor_extra_gpu *) src0->extra;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
    if (split) {
        // TODO: check that src0->buffer->buft is a split buffer type, replace GGML_BACKEND_TYPE_GPU_SPLIT check
        // GGML_ASSERT(src0->buffer != nullptr && src0->buffer->buft == ...);
        ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    struct dev_data {
        ggml_sycl_pool_alloc<char> src0_dd_alloc;
        ggml_sycl_pool_alloc<float> src1_ddf_alloc;
        ggml_sycl_pool_alloc<char> src1_ddq_alloc;
        ggml_sycl_pool_alloc<float> dst_dd_alloc;

        char *src0_dd = nullptr;
        float *src1_ddf = nullptr; // float
        char *src1_ddq = nullptr;  // q8_1
        float *dst_dd = nullptr;

        int64_t row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_SYCL_MAX_DEVICES];

    int used_devices = 0;
    queue_ptr main_stream = ctx.stream();

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        // by default, use all rows
        dev[i].row_low  = 0;
        dev[i].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(src0->type, tensor_split);

            if (i != 0) {
                dev[i].row_low  = ne01*tensor_split[i];
                if (dev[i].row_low < ne01) {
                    dev[i].row_low -= dev[i].row_low % rounding;
                }
            }

            if (i != ggml_sycl_info().device_count - 1) {
                dev[i].row_high  = ne01*tensor_split[i + 1];
                if (dev[i].row_high < ne01) {
                    dev[i].row_high -= dev[i].row_high % rounding;
                }
            }
        }
    }

    constexpr bool quantize_enabled = !std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>,
                                                      no_quantize_q8_1<QK8_1 / WARP_SIZE>>;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = i == ctx.device;
        const bool  dst_on_device = i == ctx.device;

        ggml_sycl_set_device(i);
        queue_ptr stream = ctx.stream(i, 0);

        if (src0_is_contiguous) {
            // a split tensor keeps its rows in the per-device slices of the tensor extra
            dev[i].src0_dd = split ? (char *) src0_extra->data_device[i] : (char *) src0->data;
        } else {
            dev[i].src0_dd = dev[i].src0_dd_alloc.alloc(ctx.pool(i), ggml_nbytes(src0));
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[i].src1_ddf = (float *) src1->data;
        } else {
            dev[i].src1_ddf = dev[i].src1_ddf_alloc.alloc(ctx.pool(i), ggml_nelements(src1));
        }

        if constexpr(quantize_enabled) {
            dev[i].src1_ddq = dev[i].src1_ddq_alloc.alloc(ctx.pool(i), nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs);

            if (src1_on_device && src1_is_contiguous) {
                scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                     /*num_src=*/2, " : converting src1 to Q8_1");
                try {
                    quantize_row_q8_1_sycl<quantize_f>(dev[i].src1_ddf, dev[i].src1_ddq, ne10, nrows1, src1_padded_col_size, stream);
                } catch (sycl::exception const &exc) {
                    std::cerr << "Quantize_row_q8_1_sycl error" << exc.what() << "Exception caught at file:" << __FILE__
                              << ", line:" << __LINE__ << std::endl;
                    std::exit(1);
                }
            }
        }

        if (dst_on_device) {
            dev[i].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[i].row_high - dev[i].row_low)*ne1 : ggml_nelements(dst);
            dev[i].dst_dd = dev[i].dst_dd_alloc.alloc(ctx.pool(i), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_sycl_set_device(ctx.device);
        SYCL_CHECK(CHECK_TRY_ERROR(
            *src0_extra->events[ctx.device][0] =
                ctx.stream()->ext_oneapi_submit_barrier()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = split ? (src1_col_0/src1_col_stride) % GGML_SYCL_MAX_STREAMS : 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
                continue;
            }

            const bool src1_on_device = i == ctx.device;
            const bool  dst_on_device = i == ctx.device;
            const int64_t row_diff = dev[i].row_high - dev[i].row_low;

            ggml_sycl_set_device(i);
            queue_ptr stream = ctx.stream(i, is);

            // wait for main GPU data if necessary
            if (split && (i != ctx.device || is != 0)) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier(
                    {*src0_extra->events[ctx.device][0]})));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                const size_t src1_ddq_i_offset = (i0*ne11 + src1_col_0) * src1_padded_col_size*q8_1_ts/q8_1_bs;

                // for split tensors the data begins at i0 == i0_offset_low
                char  *  src0_dd_i =  dev[i].src0_dd + (i0/i02_divisor) * (ne01*ne00*src0_ts)/src0_bs;
                float * src1_ddf_i = (float *) ((char *) dev[i].src1_ddf +
                    (i0*ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type));
                char  * src1_ddq_i = dev[i].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[i].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (i == ctx.device) {
                    dst_dd_i += dev[i].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (i != ctx.device) {
                        if constexpr (quantize_enabled) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            SYCL_CHECK(
                                CHECK_TRY_ERROR(stream
                                                    ->memcpy(src1_ddq_i, src1_ddq_i_source,
                                                             src1_ncols * src1_padded_col_size * q8_1_ts / q8_1_bs)
                                                    .wait()));
                        } else {
                            // src1 is not split, on the main device it lives at dev[ctx.device].src1_ddf
                            const char * src1_ddf_i_source = (const char *) dev[ctx.device].src1_ddf +
                                (i0 * ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type);

                            SYCL_CHECK(
                                CHECK_TRY_ERROR(dev2dev_memcpy(i, *stream, ctx.device, *main_stream, src1_ddf_i, src1_ddf_i_source,
                                                               src1_ncols * ne10 * ggml_type_size(src1->type))));
                        }
                    }
                } else {
                    if (src1_on_device) {
                        SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src1_ddf_i, src1, i03, i02, src1_col_0,
                                                           src1_col_0 + src1_ncols, stream));
                    } else {
                        GGML_ABORT("src1 is non-contiguous and not on device");
                    }

                    if constexpr (quantize_enabled) {
                        scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                             /*num_src=*/2, " : converting src1 to Q8_1");
                        try {
                            quantize_row_q8_1_sycl<quantize_q8_1>(src1_ddf_i, src1_ddq_i, ne10, src1_ncols,
                                                                  src1_padded_col_size, stream);
                        } catch (const sycl::exception & exc) {
                            std::cerr << "Quantize_row_q8_1_sycl error" << exc.what()
                                      << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
                            std::exit(1);
                        }
                    }
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i02 % i02_divisor == 0) {
                    SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src0_dd_i, src0, i03, i02/i02_divisor, dev[i].row_low, dev[i].row_high, stream));
                }
                if (src1->type == GGML_TYPE_F16) {
                    src1_padded_col_size = (i0 * ne11 + src1_col_0) * ne10;
                }
                // do the computation
                SYCL_CHECK(CHECK_TRY_ERROR(op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[i].row_low, dev[i].row_high, src1_ncols, src1_padded_col_size, stream)));

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[i].row_low;

                        SYCL_CHECK(CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                            dhf_dst_i, ne0 * sizeof(float), dst_dd_i,
                            row_diff * sizeof(float), row_diff * sizeof(float),
                            src1_ncols, dpct::device_to_device, *stream)));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        SYCL_CHECK(CHECK_TRY_ERROR(
                            stream->memcpy(dhf_dst_i, dst_dd_i,
                                           src1_ncols * ne0 * sizeof(float)).wait()));
                    }
                }

                // add event for the main device to wait on until other device is done
                if (split && (i != ctx.device || is != 0)) {
                    SYCL_CHECK(CHECK_TRY_ERROR(
                        *src0_extra->events[i][is] =
                            stream->ext_oneapi_submit_barrier()));
                }
            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_sycl_info().device_count > 1) {
        int64_t is_max = (ne11 + MUL_MAT_SRC1_COL_STRIDE - 1) / MUL_MAT_SRC1_COL_STRIDE;
        is_max = is_max <= GGML_SYCL_MAX_STREAMS ? is_max : GGML_SYCL_MAX_STREAMS;

        ggml_sycl_set_device(ctx.device);
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if (dev[i].row_low == dev[i].row_high) {
                continue;
            }
            for (int64_t is = 0; is < is_max; ++is) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    ctx.stream()->ext_oneapi_submit_barrier(
                        {*src0_extra->events[i][is]})));
            }
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_repeat_back(ctx, dst);
}

static void ggml_sycl_get_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows(ctx, dst);
}

static void ggml_sycl_get_rows_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows_back(ctx, dst);
}

static void ggml_sycl_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_norm(ctx, dst);
}

static void ggml_sycl_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_rms_norm(ctx, dst);
}

static void ggml_sycl_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_rms_norm_back(ctx, dst);
}

static void ggml_sycl_l2_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_l2_norm(ctx, dst);
}

static void ggml_sycl_group_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_group_norm(ctx, dst);
}

static void ggml_sycl_mul_mat_vec_p021(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                       const ggml_tensor *src1,
                                       ggml_tensor *dst) try {
    GGML_ASSERT(ggml_is_permuted(src0) && ggml_is_permuted(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]); // 0213 permutation
    GGML_ASSERT(src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]); // 0213 permutation
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    ggml_mul_mat_p021_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, ne02, ne12, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_mul_mat_vec_nc(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                     const ggml_tensor *src1,
                                     ggml_tensor *dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                || src0->type == GGML_TYPE_BF16
#endif
    );
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[1] == 1);
    GGML_ASSERT(src1->ne[3] == 1);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];
    const int64_t nb12 = src1->nb[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    const void * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

#ifdef GGML_SYCL_HAS_BF16
    if (src0->type == GGML_TYPE_BF16) {
        const int64_t stride0_x = src0->nb[0] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride1_x = src0->nb[1] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride2_x = src0->nb[2] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride3_x = src0->nb[3] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t channel_stride_y = nb12 / sizeof(float);
        ggml_mul_mat_vec_nc_bf16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                           stride0_x, stride1_x, stride2_x, stride3_x,
                                           ne02, ne12, channel_stride_y, main_stream);
        return;
    }
#endif

    const int64_t stride0_x = src0->nb[0] / sizeof(sycl::half);
    const int64_t stride1_x = src0->nb[1] / sizeof(sycl::half);
    const int64_t stride2_x = src0->nb[2] / sizeof(sycl::half);
    const int64_t stride3_x = src0->nb[3] / sizeof(sycl::half);

    const int64_t channel_stride_y = nb12 / sizeof(float);

    ggml_mul_mat_vec_nc_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                     stride0_x, stride1_x, stride2_x, stride3_x,
                                     ne02, ne12, channel_stride_y, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void k_compute_batched_ptrs(const sycl::half * src0_as_f16, const sycl::half * src1_as_f16, void * dst,
                                   const void ** ptrs_src, void ** ptrs_dst, int64_t ne12, int64_t ne13, int64_t ne23,
                                   size_t nb02, size_t nb03, size_t nb12, size_t nb13, size_t nbd2, size_t nbd3,
                                   int64_t r2, int64_t r3, const sycl::nd_item<3> & item_ct1) {
    const int64_t i13 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i12 = item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    const uint8_t * src0_bytes = reinterpret_cast<const uint8_t *>(src0_as_f16);
    const uint8_t * src1_bytes = reinterpret_cast<const uint8_t *>(src1_as_f16);
    uint8_t *       dst_bytes  = static_cast<uint8_t *>(dst);

    ptrs_src[0 * ne23 + i12 + i13 * ne12] = src0_bytes + i02 * nb02 + i03 * nb03;
    ptrs_src[1 * ne23 + i12 + i13 * ne12] = src1_bytes + i12 * nb12 + i13 * nb13;
    ptrs_dst[0 * ne23 + i12 + i13 * ne12] = dst_bytes + i12 * nbd2 + i13 * nbd3;
}

static void ggml_sycl_mul_mat_batched_sycl(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    // TODO: see https://github.com/ggml-org/llama.cpp/pull/13155
    // Batched mul_mat requires a rewrite to support both oneDNN and non-contiguous dst
    GGML_ASSERT(ggml_is_contiguous(dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr queue = ctx.stream();

    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    const sycl::half * src0_f16 = static_cast<const sycl::half *>(src0->data);
    float *            dst_ddf  = static_cast<float *>(dst->data);

    const sycl::half * src1_f16       = static_cast<const sycl::half *>(src1->data);
#if GGML_SYCL_DNNL
    const size_t       type_size_src0 = ggml_type_size(src0->type);
#endif
    const size_t       type_size_src1 = ggml_type_size(src1->type);

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // SRC1 strides
    int64_t                          s11 = nb11 / type_size_src1;
    int64_t                          s12 = nb12 / type_size_src1;
    int64_t                          s13 = nb13 / type_size_src1;
    ggml_sycl_pool_alloc<sycl::half> src1_f16_alloc(ctx.pool());

    // convert src1 to fp16
    if (src1->type != GGML_TYPE_F16) {
        scope_op_debug_print    scope_dbg_print(__func__, "/to_fp16_nc_sycl", dst, /*num_src=*/2,
                                                " : converting src1 to fp16");

#if GGML_SYCL_DNNL
        // iterate tensor dims and find the slowest moving dim and stride
        int last_dim=0;
        int last_str=0;
        size_t largest_str=0;
        for(int i = 0; i< 4; i++){
            // last stride is always the largest
            if(src1->nb[i] == largest_str){
                if(src1->ne[last_dim] == 1){
                    last_str = i;
                    last_dim = i;
                }
            }
            if(src1->nb[i] > largest_str){
                largest_str = src1->nb[i];
                last_str = i;
                last_dim = i;
            }

        }
        // oneDNN handles strided data and does not need overhead of ggml_get_to_fp16_nc_sycl
        const int64_t ne_src1 = src1->nb[last_str] * src1->ne[last_dim] / type_size_src1;
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
        GGML_ASSERT(to_fp16_sycl != nullptr);
        to_fp16_sycl(src1_f16, src1_f16_alloc.get(), ne_src1, queue);
        // same element layout as src1, so s11, s12, s13 still apply (also for oneMKL when oneDNN is disabled at runtime)
        src1_f16 = src1_f16_alloc.get();
# else
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_nc_sycl_t to_fp16_nc_sycl = ggml_get_to_fp16_nc_sycl(src1->type);
        GGML_ASSERT(to_fp16_nc_sycl != nullptr);
        to_fp16_nc_sycl(src1_f16, src1_f16_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, queue);

        src1_f16 = src1_f16_alloc.get();
        s11      = ne10;
        s12      = ne11 * s11;
        s13      = ne12 * s12;

        is_src1_cont_2 = true;
#endif
    }

    ggml_sycl_pool_alloc<sycl::half> dst_f16(ctx.pool());

    dpct::library_data_t mkl_compute_type = dpct::library_data_t::real_float;
    dpct::library_data_t mkl_data_type    = dpct::library_data_t::real_float;

    // dst strides
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    const float alpha_f32 = 1.0f;
    const float beta_f32  = 0.0f;

    const void * alpha = &alpha_f32;
    const void * beta  = &beta_f32;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne01 == static_cast<int64_t>(nb1/nb0));
    GGML_ASSERT(ne10 == ne00);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

#if GGML_SYCL_DNNL
    if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
            int64_t str_a0 = nb00 / type_size_src0;
            int64_t str_a1 = nb01 / type_size_src0;
            int64_t str_a2 = nb02 / type_size_src0;

            int64_t str_b0 = nb10 / type_size_src1;
            int64_t str_b1 = nb11 / type_size_src1;
            int64_t str_b2 = nb12 / type_size_src1;

            auto launch_gemm_for_batches =
                [&ctx, queue](const sycl::half * src0, const sycl::half * src1, float * dst, int64_t a0, int64_t a1,
                              int64_t batcha, int64_t /*b0*/, int64_t b1, int64_t batchb, int64_t sa0, int64_t sa1,
                              int64_t sa2, int64_t sb0, int64_t sb1, int64_t sb2, int64_t /*sd2*/) {
                    DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0, DnnlGemmWrapper::to_dt<sycl::half>(), sa0, sa1, sa2,
                                          src1, DnnlGemmWrapper::to_dt<sycl::half>(), sb0, sb1, sb2, dst,
                                          DnnlGemmWrapper::to_dt<float>(), queue, batcha, batchb);
                };

            const bool cont_batches_dim2_a = nb02 * ne02 == nb03;
            const bool cont_batches_dim2_b = nb12 * ne12 == nb13;
            const bool cont_batches_dim3_a = ne02 == 1 && nb02 * ne01 == nb03;
            const bool cont_batches_dim3_b = ne12 == 1 && nb12 * ne11 == nb13;
            if (cont_batches_dim2_a && cont_batches_dim2_b) {
                // A batch is considered contiguous if the dimension 2 is not strided
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a2, str_b0, str_b1,
                        str_b2, nb2 / sizeof(float));
            } else if (cont_batches_dim3_a && cont_batches_dim3_b) {
                // This case is similar to the one above with the difference that only the batch in dimension 3 is used and the dimension 2 is of size 1.
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                int64_t str_a3 = nb03 / type_size_src0;
                int64_t str_b3 = nb13 / type_size_src1;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a3, str_b0, str_b1,
                        str_b3, nb2 / sizeof(float));
            } else {
                for (int64_t b_a = 0; b_a < ne03; b_a++) {
                    const sycl::half *src0_f16_shifted
                            = src0_f16 + (nb03 * b_a / type_size_src0);
                    const sycl::half *src1_f16_shifted
                            = src1_f16 + (nb13 * b_a / type_size_src1);
                    float *dst_shifted = dst_ddf + (nb3 * b_a / sizeof(float));
                    int64_t batches0 = ne02;
                    int64_t batches1 = ne12;
                    launch_gemm_for_batches(src0_f16_shifted, src1_f16_shifted, dst_shifted,
                            ne00, ne01, batches0, ne10, ne11, batches1, str_a0, str_a1,
                            str_a2, str_b0, str_b1, str_b2, nb2 / sizeof(float));
                }
            }

    }
    else
#endif
    {
        if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
            // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
            const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
            const int64_t smb = ne12 == 1 ? s13       : s12;

            // there is no broadcast and src0, src1 are contiguous across dims 2, 3
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(*queue, oneapi::mkl::transpose::trans,
                                                        oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                                                        src0_f16, dpct::library_data_t::real_half, nb01 / nb00, sma,
                                                        src1_f16, dpct::library_data_t::real_half, s11, smb, beta, dst_ddf,
                                                        mkl_data_type, ne0, ne1 * ne0, ne12 * ne13, mkl_compute_type)));
        } else {
            const int ne23 = ne12 * ne13;

            ggml_sycl_pool_alloc<const void *>         ptrs_src(ctx.pool(), 2 * ne23);
            ggml_sycl_pool_alloc<void *>               ptrs_dst(ctx.pool(), 1 * ne23);
            ggml_sycl_pool_alloc<matrix_info_t<float>> matrix_info(ctx.host_pool(), 1);

            sycl::range<3> block_dims(1, ne12, ne13);
            queue->submit([&](sycl::handler & cgh) {
                const void ** ptrs_src_get = ptrs_src.get();
                void **       ptrs_dst_get = ptrs_dst.get();
                size_t        nb12_scaled  = src1->type == GGML_TYPE_F16 ? nb12 : s12 * sizeof(sycl::half);
                size_t        nb13_scaled  = src1->type == GGML_TYPE_F16 ? nb13 : s13 * sizeof(sycl::half);
                cgh.parallel_for(sycl::nd_range<3>(block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_compute_batched_ptrs(src0_f16, src1_f16, dst_ddf, ptrs_src_get, ptrs_dst_get, ne12, ne13, ne23, nb02,
                                           nb03, nb12_scaled, nb13_scaled, nbd2, nbd3, r2, r3, item_ct1);
                });
            });

            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(
                *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                (const void **) (ptrs_src.get() + 0 * ne23), dpct::library_data_t::real_half, nb01 / nb00,
                (const void **) (ptrs_src.get() + 1 * ne23), dpct::library_data_t::real_half, s11, beta,
                (void **) (ptrs_dst.get() + 0 * ne23), mkl_data_type, ne0, ne23, mkl_compute_type, matrix_info.get())));
        }
    }
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

enum class mul_mat_algo {
    DMMV         = 0,
    MMVQ         = 1,
    MUL_MAT_SYCL = 2,
};

inline bool ggml_sycl_supports_mmq(enum ggml_type type) {
    // TODO: accuracy issues in MMQ
    GGML_UNUSED(type);
    return false;
}

inline bool ggml_sycl_supports_reorder_mul_mat_sycl(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return !g_ggml_sycl_prioritize_dmmv;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_mmvq(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_S) != 0;
        default:
            return false;
    }
}

static bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // q8_0 keeps its own switch: unlike the K-quants it also has a reorder MMVQ kernel,
    // so the two are worth A/B testing in one binary
    if (type == GGML_TYPE_Q8_0) {
        return g_ggml_sycl_esimd_q8_0 != 0;
    }
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

static bool ggml_sycl_supports_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// Helper functions to unify device memory allocation for both async and sync paths
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        // async_malloc throws on out-of-memory; return nullptr like the sync path so callers can fall back.
        void * ptr = nullptr;
        try {
            ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: async_malloc of %zu bytes failed: %s\n", __func__, size, e.what());
            ggml_sycl_memtrace_fail(GGML_SYCL_MEM_ASYNC, size);
            return nullptr;
        }
        ggml_sycl_memtrace_add(GGML_SYCL_MEM_ASYNC, ptr, size);
        return ptr;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    return ggml_sycl_malloc_device(size, *stream);
}

static inline void sycl_ext_free(dpct::queue_ptr stream, void * ptr) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        ggml_sycl_memtrace_del(ptr);
        syclex::async_free(*stream, ptr);
        return;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    ggml_sycl_free_device(ptr, *stream);
}

// RAII wrapper for temporary reorder buffers with optional host memory fallback.
// When device allocation fails and GGML_SYCL_HOST_MEM_FALLBACK is enabled,
// falls back to host memory so the reorder kernel can still run (over PCIe).
// Device access to host memory requires Linux kernel 6.8+ (Ubuntu 26.04+).
struct sycl_reorder_temp_buffer {
    void *          ptr  = nullptr;
    dpct::queue_ptr stream;

    sycl_reorder_temp_buffer(dpct::queue_ptr stream, size_t size) : stream(stream) {
        ptr = sycl_ext_malloc_device(stream, size);
#ifdef GGML_SYCL_HOST_MEM_FALLBACK
        if (!ptr) {
            ptr = sycl::malloc_host(size, *stream);
            if (ptr) {
                host_fallback = true;
                GGML_LOG_WARN("%s: device alloc of %zu bytes failed, using host memory fallback\n", __func__, size);
            }
        }
#endif
    }

    ~sycl_reorder_temp_buffer() {
        if (!ptr) {
            return;
        }
        if (host_fallback) {
            sycl::free(ptr, *stream);
        } else {
            sycl_ext_free(stream, ptr);
        }
    }

    explicit operator bool() const { return ptr != nullptr; }

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

// Reorder a 2D tensor of quantized blocks in place into [head of every block][tail of every block] without a
// full-size temporary copy. The head is the contiguous `head_bytes` at `head_offset` inside each block. Heads only
// move towards the front, so they are packed in chunks that never overwrite unread blocks. The tail overlaps
// blocks that are not packed yet, so `write_tail(x, ib, tail, nblocks)` first writes every block's remaining fields
// (in their final layout, relative to the start of the tail) into a side buffer that is copied to the end afterwards.
template <typename block_t, typename tail_fn_t>
static bool reorder_qw_planar(const char * name, uint8_t * data_device, size_t size, size_t head_offset,
                              size_t head_bytes, tail_fn_t write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));

    const int64_t nblocks    = size / sizeof(block_t);
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / sizeof(block_t)));
    sycl_reorder_temp_buffer tmp(stream, chunk_blocks * sizeof(block_t));
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_blocks * sizeof(block_t));
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event event = stream->parallel_for(nblocks, [=](auto i) {
        const int64_t ib = i;
        write_tail(((const block_t *) data_device)[ib], ib, tail_buf, nblocks);
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);

        SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(tmp_buf, data_device + b0 * sizeof(block_t),
                                                          n_chunk * sizeof(block_t))));
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait();
        }

        uint8_t * head_ptr = data_device + b0 * head_bytes;
        event = stream->parallel_for(n_chunk, [=](auto i) {
            const int64_t   ib  = i;
            const uint8_t * src = tmp_buf + ib * sizeof(block_t) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                head_ptr[ib * head_bytes + j] = src[j];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }

    SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(data_device + head_bytes * nblocks, tail_buf, tail_bytes)));
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows / 2 == size / sizeof(block_q4_0) * (QK4_0 / 2));
    return reorder_qw_planar<block_q4_0>(__func__, data_device, size, offsetof(block_q4_0, qs), QK4_0 / 2,
        [](const block_q4_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q8_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows == size / sizeof(block_q8_0) * QK8_0);
    return reorder_qw_planar<block_q8_0>(__func__, data_device, size, offsetof(block_q8_0, qs), QK8_0,
        [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q4_K>(__func__, data_device, size, offsetof(block_q4_K, qs), QK_K / 2,
        [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

// Each expert is a separate set of planes, even when a chunk contains multiple experts.
template <typename T>
static bool reorder_qw_moe(uint8_t * data, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    using layout = fg_soa_layout<T>;
    static_assert(layout::total == sizeof(T) && layout::nstreams > 1);
    GGML_ASSERT(expert_bytes > 0 && expert_bytes % sizeof(T) == 0);
    GGML_ASSERT(n_expert > 0 && expert_bytes <= SIZE_MAX / (size_t) n_expert);
    const size_t nb = expert_bytes / sizeof(T);

    // MXFP4 always chunks to avoid paging on nearly full devices.
    size_t limit = expert_bytes * (size_t) n_expert;
    if constexpr (std::is_same_v<T, block_mxfp4>) {
        limit = 32u << 20;
    } else if (g_ggml_sycl_mem_save & GGML_SYCL_MEM_SAVE_REORDER_CHUNK) {
        limit = g_ggml_sycl_reorder_chunk_bytes;
    }
    const size_t chunk = std::clamp<size_t>(limit / expert_bytes, 1, n_expert);
    sycl_reorder_temp_buffer tmp(stream, chunk * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__, chunk * expert_bytes);
        return false;
    }
    auto * buf = static_cast<uint8_t *>(tmp.ptr);
    // The in-order queue keeps the next copy behind the kernel that reads this chunk.
    for (size_t e = 0; e < (size_t) n_expert; e += chunk) {
        const size_t count = std::min(chunk, (size_t) n_expert - e);
        uint8_t * dst = data + e * expert_bytes;
        sycl::event copy;
        SYCL_CHECK(CHECK_TRY_ERROR(copy = stream->memcpy(buf, dst, count * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy.wait();
        }
        auto event = stream->parallel_for(sycl::range<2>(count, nb), [=](sycl::id<2> id) {
            const size_t ib = id[1];
            const uint8_t * src = buf + id[0] * expert_bytes + ib * sizeof(T);
            uint8_t * base = dst + id[0] * expert_bytes;
#pragma unroll
            for (int i = 0; i < layout::nstreams; ++i) {
                const auto & p = layout::planes[i];
                uint8_t * out = base + ib * layout::stream[i];
                // On B60 the byte loop is faster for small blocks and memcpy is faster for large ones.
                if constexpr (sizeof(T) <= 64) {
                    for (size_t j = 0; j < p.size[0]; ++j) {
                        out[j] = src[p.aos[0] + j];
                    }
                } else {
                    memcpy(out, src + p.aos[0], p.size[0]);
                }
                if (p.n_seg == 2) {
                    memcpy(out + p.size[0], src + p.aos[1], p.size[1]);
                }
                base += nb * layout::stream[i];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }
    return true;
}

static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q2_K>(__func__, data_device, size, offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q3_K>(__func__, data_device, size, offsetof(block_q3_K, qs), QK_K / 4,
        [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * hmask  = tail;
            uint8_t * scales = hmask + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                hmask[ib * (QK_K / 8) + j] = x.hmask[j];
            }
            for (int j = 0; j < 12; ++j) {
                scales[ib * 12 + j] = x.scales[j];
            }
            ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q5_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q5_K>(__func__, data_device, size, offsetof(block_q5_K, qs), QK_K / 2,
        [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                qh[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

// Writes blocks [ib0, ib0 + n) of the whole-tensor [ql][qh][scales][d] layout, reading them from src.
static sycl::event reorder_qw_q6_k_blocks(uint8_t * data_device, int nblocks, const uint8_t * src, int ib0, int n,
                                          dpct::queue_ptr stream) {
    auto *       ql_ptr     = data_device;
    auto *       qh_ptr     = ql_ptr + (QK_K / 2) * nblocks;
    auto *       scales_ptr = qh_ptr + (QK_K / 4) * nblocks;
    sycl::half * dm_ptr     = (sycl::half *) (scales_ptr + (QK_K / 16) * nblocks);

    return stream->parallel_for(n, [=](auto i) {
        const block_q6_K * x  = (const block_q6_K *) src;
        const int          ib = ib0 + (int) i;
        const int          is = i;

        const uint8_t * ql              = x[is].ql;
        const uint8_t * qh              = x[is].qh;
        uint8_t *       base_ql_ptr     = ql_ptr + (QK_K / 2) * ib;
        uint8_t *       base_qh_ptr     = qh_ptr + (QK_K / 4) * ib;
        uint8_t *       base_scales_ptr = scales_ptr + (QK_K / 16) * ib;

        for (int j = 0; j < QK_K / 2; ++j) {
            base_ql_ptr[j] = ql[j];
        }
        for (int j = 0; j < QK_K / 4; ++j) {
            base_qh_ptr[j] = qh[j];
        }

        for (int j = 0; j < QK_K / 16; ++j) {
            base_scales_ptr[j] = x[is].scales[j];
        }

        dm_ptr[ib] = x[is].d;
    });
}

// Same bytes as reorder_qw_q6_k, without a temp buffer of the whole tensor. Only the blocks whose
// source lies past the ql region can be overwritten out of order (by qh, scales and d), so those are
// saved first; the rest go through a small temp in increasing block order, which only writes ql below them.
static bool reorder_qw_q6_k_chunked(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    const size_t bs      = sizeof(block_q6_K);
    const int    nblocks = size / bs;
    const int    t0      = (int) ((size_t) nblocks * (QK_K / 2) / bs);
    const int    chunk   = (int) std::max<size_t>(1, g_ggml_sycl_reorder_chunk_bytes / bs);

    sycl_reorder_temp_buffer tail(stream, (size_t) (nblocks - t0) * bs);
    sycl_reorder_temp_buffer tmp(stream, (size_t) std::max(1, std::min(chunk, t0)) * bs);
    if (!tail || !tmp) {
        GGML_LOG_WARN("%s: failed to allocate reorder temp buffers, skipping reorder\n", __func__);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail.ptr);
    uint8_t * tmp_buf  = static_cast<uint8_t *>(tmp.ptr);

    sycl::event ev;
    SYCL_CHECK(CHECK_TRY_ERROR(ev = stream->memcpy(tail_buf, data_device + (size_t) t0 * bs, (size_t) (nblocks - t0) * bs)));
    if (!g_ggml_sycl_use_async_mem_op) {
        ev.wait();
    }
    for (int b0 = 0; b0 < nblocks;) {
        const int       b1  = b0 < t0 ? std::min(b0 + chunk, t0) : std::min(b0 + chunk, nblocks);
        const uint8_t * src = tail_buf + (size_t) (b0 - t0) * bs;
        if (b0 < t0) {
            SYCL_CHECK(CHECK_TRY_ERROR(ev = stream->memcpy(tmp_buf, data_device + (size_t) b0 * bs, (size_t) (b1 - b0) * bs)));
            if (!g_ggml_sycl_use_async_mem_op) {
                ev.wait();
            }
            src = tmp_buf;
        }
        ev = reorder_qw_q6_k_blocks(data_device, nblocks, src, b0, b1 - b0, stream);
        if (!g_ggml_sycl_use_async_mem_op) {
            ev.wait_and_throw();
        }
        b0 = b1;
    }
    return true;
}

static bool reorder_qw_q6_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_q6_K) == 0);
    GGML_ASSERT(offset % sizeof(block_q6_K) == 0);

    const int nblocks = size / sizeof(block_q6_K);

    if ((g_ggml_sycl_mem_save & GGML_SYCL_MEM_SAVE_REORDER_CHUNK) && size > g_ggml_sycl_reorder_chunk_bytes) {
        return reorder_qw_q6_k_chunked(data_device, size, stream);
    }

    sycl_reorder_temp_buffer tmp(stream, size);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__, size);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event copy_event;
    SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, data_device, size)));
    if (!g_ggml_sycl_use_async_mem_op) {
        copy_event.wait();
    }

    auto reorder_event = reorder_qw_q6_k_blocks(data_device, nblocks, tmp_buf, 0, nblocks, stream);
    if (!g_ggml_sycl_use_async_mem_op) {
        reorder_event.wait_and_throw();
    }
    return true;
}

static bool reorder_qw_iq3_s(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_s>(__func__, data_device, size, offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

static bool reorder_qw_iq3_xxs(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_xxs>(__func__, data_device, size, offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t * data_device = (uint8_t *) src0->data;
    size_t ncols = src0->ne[0];
    size_t nrows = src0->ne[1];
    size_t size = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        const size_t  expert_bytes = src0->nb[2];
        const int64_t n_expert     = src0->ne[2];
        bool reordered = false;
        fg_visit_type(src0->type, true, [&](auto tag) {
            using block = typename decltype(tag)::type;
            if constexpr (fg_soa_layout<block>::use != fg_soa_use::dense_only) {
                reordered = reorder_qw_moe<block>(data_device, expert_bytes, n_expert, stream);
            }
        });
        return reordered;
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            return reorder_qw_q4_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q8_0:
            return reorder_qw_q8_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q2_K:
            return reorder_qw_q2_k(data_device, size, 0, stream);
        case GGML_TYPE_Q3_K:
            return reorder_qw_q3_k(data_device, size, 0, stream);
        case GGML_TYPE_Q4_K:
            return reorder_qw_q4_k(data_device, size, 0, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k(data_device, size, 0, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k(data_device, size, 0, stream);
        case GGML_TYPE_IQ3_XXS:
            return reorder_qw_iq3_xxs(data_device, size, stream);
        case GGML_TYPE_IQ3_S:
            return reorder_qw_iq3_s(data_device, size, stream);
        default:
            return false;
    }
}

static bool should_reorder_tensor(ggml_backend_sycl_context& ctx, const ggml_tensor * dst) {
    return g_ggml_sycl_enable_optimize && //allow optimize, controlled by $GGML_SYCL_ENABLE_OPT
           ctx.opt_feature.reorder &&      //allow this device due to good perf, skip the devices with bad perf.
           dst->op == GGML_OP_MUL_MAT &&   //limit to some supported cases of Q4_0, to do for more cases.
           // ne[1] <= 8 so multi-column decode (spec / MTP verify) also bootstraps the reorder;
           // all reorderable types have a _switch_ncols kernel.
           dst->src[1]->ne[1] <= 8 && dst->src[1]->ne[2]==1 && dst->src[1]->ne[3]==1;
}

static void opt_for_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0, const ggml_tensor * /* src1 */,
                            ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (!should_reorder_tensor(*ctx, dst)) {
        return;
    }

    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.is_reordered() ||
        (src0->type == GGML_TYPE_IQ3_XXS && !extra->optimized_feature.reorder_allowed)) {
        return;  // Skip permutations and already reordered tensors
    }

    switch (mm_algorithm) {
        case mul_mat_algo::DMMV:
            if (!ggml_sycl_supports_reorder_dmmv(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MMVQ:
            if (!ggml_sycl_supports_reorder_mmvq(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MUL_MAT_SYCL:
            if (!ggml_sycl_supports_reorder_mul_mat_sycl(src0->type)) {
                return;
            }
            break;
    }

    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.set_reordered(src0->type);  // and so it is not reordered twice
        ggml_sycl_place_on_gpu_device(src0, ctx->stream());
    }
}

// Lazily reorder supported MoE expert weights once their fused path is used.
// The only types opt_for_reorder_id() reorders. Shared with the graph compatibility check so
// the two cannot drift: MUL_MAT_ID has its own, narrower list than MUL_MAT.
static inline bool ggml_sycl_mul_mat_id_reorders_type(enum ggml_type type) {
    return type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_MXFP4 ||
           (type == GGML_TYPE_IQ3_S  && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_S)) ||
           (type == GGML_TYPE_IQ4_NL && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_NL)) ||
           (type == GGML_TYPE_Q8_0   && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_Q8_0)) ||
           (type == GGML_TYPE_IQ3_XXS && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ3_XXS)) ||
           (type == GGML_TYPE_IQ4_XS && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ4_XS)) ||
           (type == GGML_TYPE_Q5_0   && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_Q5_0)) ||
           (type == GGML_TYPE_IQ2_S  && (g_ggml_sycl_reorder_types & GGML_SYCL_REORDER_IQ2_S));
}

static void opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * w) {
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder) {
        return;
    }
    if (!ggml_sycl_mul_mat_id_reorders_type(w->type)) {
        return;
    }
    // a view of whole expert slices (the MoE cache banks) takes the layout of the weight it views, which is
    // reordered as a whole. Only for the layouts its fills and copies can convert on the device
    const ggml_tensor * src0 = w;
    if (w->view_src != nullptr) {
        ggml_sycl_moe_plane planes[4];
        src0 = ggml_sycl_moe_slice_root(w);
        if (src0 == nullptr || src0->extra == nullptr || ggml_sycl_moe_planes(src0->type, planes) == 0) {
            return;
        }
        const_cast<ggml_tensor *>(w)->extra = src0->extra;
    }
    if (!ggml_sycl_expert_slices_fit_reorder(src0)) {
        return;
    }
    if (ggml_sycl_moe_restorable_type(src0->type) &&
        (src0->view_src || ggml_backend_buffer_is_sycl_split(src0->buffer))) {
        return;
    }
    // The reordered IQ2_XXS mat-vec and dequantizer load each sub-block's sign/scale word as 4 bytes; a slice
    // of an odd number of 66-byte blocks would put every other expert at 2 mod 4.
    if (src0->type == GGML_TYPE_IQ2_XXS && (src0->nb[2] % 4 != 0 || (uintptr_t) src0->data % 4 != 0)) {
        return;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.is_reordered()) {
        return;
    }
    if (ggml_sycl_moe_restorable_type(src0->type) && !extra->optimized_feature.reorder_allowed) {
        return;
    }
    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.set_reordered(src0->type);
        ggml_sycl_place_on_gpu_device(src0, ctx->stream());
    }
}


static bool can_use_dequantize_mul_mat_vec(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // The F16/BF16 qk=1 kernel iterates with stride 2*DMMV_X, requiring ne[0] to be
    // a multiple of 2*DMMV_X. Quantized types use block-structured kernels that only
    // need ne[0] % DMMV_X == 0.
    const int64_t dmmv_x_required = (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16) ?
                                    2*GGML_SYCL_DMMV_X : GGML_SYCL_DMMV_X;
    return ggml_sycl_supports_dmmv(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[0] % dmmv_x_required == 0 && src1->ne[1] == 1;
}

// The reordered ESIMD q8_0 / q6_K kernels over 2..GGML_SYCL_ESIMD_MAX_NCOLS columns, which read the f32
// activation directly: shape, type and flag checks only. The layout is installed and checked by
// ggml_sycl_esimd_ncols_ready().
static bool can_use_esimd_ncols(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (!(g_ggml_sycl_enable_esimd & GGML_SYCL_ESIMD_NCOLS) || g_ggml_sycl_prioritize_dmmv) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    // q8_0 keeps honouring GGML_SYCL_ESIMD_Q8_0
    if (!ggml_sycl_supports_reorder_esimd(src0->type) || !ggml_sycl_supports_reorder_mmvq(src0->type)) {
        return false;
    }
    // the kernel writes dst->data columns directly and reads src0 as one reordered 2D matrix
    if (ggml_backend_buffer_is_sycl_split(src0->buffer) || !ggml_is_contiguous(src0) || src0->ne[2] != 1 ||
        src0->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t max_ncols = src0->type == GGML_TYPE_Q8_0 ? GGML_SYCL_ESIMD_MAX_NCOLS_Q8_0 : GGML_SYCL_ESIMD_MAX_NCOLS;
    if (src1->ne[1] < 2 || src1->ne[1] > max_ncols) {
        return false;
    }
    if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
        return false;
    }
    // MUL_MAT only, one 2D activation: the same cases the reorder is installed for
    return should_reorder_tensor(ctx, dst);
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#endif
}

// install the reorder layout the kernel reads, as the N=1 DMMV path does; false if it is not there
static bool ggml_sycl_esimd_ncols_ready(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                        const ggml_tensor * src1, ggml_tensor * dst) {
    opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    return extra && extra->optimized_feature.is_reordered();
}

// reordered weights of the types in ggml_sycl_xmx_supports_type() take the XMX kernel for wider batches
static bool can_use_xmx_batch(int device, const ggml_tensor * src0, const ggml_tensor * src1) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    return ggml_sycl_xmx_enabled(device) && ggml_sycl_xmx_supports_type(src0->type) && extra &&
           extra->optimized_feature.is_reordered() && ggml_sycl_xmx_supports_shape(src0->ne[0], src1->ne[1]) &&
           (uintptr_t) src0->data % 64 == 0 && src1->ne[1] >= ggml_sycl_xmx_min_cols(src0->type) &&
           src1->ne[1] <= g_ggml_sycl_xmx_max_cols && src1->ne[2] == 1 &&
           src1->ne[3] == 1;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

static bool can_use_mul_mat_vec_q(int device, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (src0->type == GGML_TYPE_IQ4_XS && extra && extra->optimized_feature.is_reordered()) {
        return false;
    }
    return ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src1->ne[1] <= MMVQ_MAX_BATCH_SIZE || can_use_xmx_batch(device, src0, src1));
}

static bool can_use_mul_mat_q(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // mmvq and mmq need the __dp4a instruction which is available for gen12+
    // Workaround in https://github.com/ggml-org/llama.cpp/commit/95f84d5ce8b449a9b16009434aca800df504a02e
    if (!ggml_sycl_supports_mmq(src0->type) || src0->type == GGML_TYPE_IQ2_XXS) {
        return false;
    }
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
    if (src1->ne[1] > MMQ_MAX_BATCH_SIZE) {
        return false;
    }
#endif // GGML_SYCL_SUPPORT_XMX && !GGML_SYCL_FORCE_MMQ
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
}

static void ggml_sycl_op_mul_mat_dense_mv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                          ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                          const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high,
                                          const int64_t src1_ncols, const int64_t src1_padded_row_size, const queue_ptr & stream) {
    static const int max_cols_env = ggml_sycl_get_env("GGML_SYCL_DENSE_MV_MAX_COLS", 0);
    const int        max_cols     = max_cols_env > 0 ? max_cols_env : ggml_sycl_dense_mv_max_cols(src0->type);
    if (src1_ncols <= max_cols && src1->type == GGML_TYPE_F32 &&
        ggml_sycl_dense_mv_esimd(src0->type, src0_dd_i, src1_ddf_i, dst_dd_i, src0->ne[0], row_high - row_low, src1_ncols,
                                 src1->ne[0], dst->ne[0], stream)) {
        return;
    }
    ggml_sycl_op_mul_mat_sycl(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high, src1_ncols,
                              src1_padded_row_size, stream);
}

static void ggml_sycl_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    // Handle HADAMARAD hint given from further up the pipeline and pass it to the correct
    // kernel.
    //
    // The op check is not redundant: this backend also routes MUL_MAT_ID through here with a
    // stack copy of dst, which carries MUL_MAT_ID's own op_params. ggml_mul_mat_set_hint()
    // asserts GGML_OP_MUL_MAT for the same reason.
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
        ggml_sycl_op_fwht(ctx, src1, dst)) {
        return;
    }

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);

    static const int dense_esimd_max_cols = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_MAX_COLS", 0);
    if (dense_esimd_max_cols > 0 && g_ggml_sycl_enable_esimd && !split && dst->op == GGML_OP_MUL_MAT &&
        ggml_is_quantized(src0->type) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 2 && src1->ne[1] <= dense_esimd_max_cols && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool reordered = extra && extra->optimized_feature.is_reordered();
        if (ggml_sycl_dense_dequant_gemm_esimd(src0->type, src0->data, (const float *) src1->data,
                                               ggml_sycl_src1_prec(dst), (float *) dst->data,
                                               src0->ne[1], src1->ne[1], src0->ne[0], reordered,
                                               ctx.pool(), ctx.stream())) {
            return;
        }
    }

    // not for one expert of a MUL_MAT_ID: its row length can be one the dense kernel does not take
    if (dst->op == GGML_OP_MUL_MAT && src0->buffer && ggml_backend_sycl_buft_is_reorder(src0->buffer->buft) &&
        ggml_sycl_dense_mv_supports_type(src0->type)) {
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_dense_mv);
        return;
    }

    // One 2D weight against a contiguous activation with batch dims (the MTP eh_proj, [K, 4 streams,
    // n_tokens]): ggml_sycl_op_mul_mat() would loop once per batch index, each with its own
    // quantize and launch, and never installs the reorder layout for a 3D activation. The product
    // is the same as one matrix with ne11*ne12*ne13 columns, so run it as that, as CUDA does.
    if ((g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_FLAT_BATCH) && !split && dst->op == GGML_OP_MUL_MAT &&
        ggml_is_quantized(src0->type) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] * src1->ne[3] > 1 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const int64_t ncols = src1->ne[1] * src1->ne[2] * src1->ne[3];
        // just past the mat-vec batch limit the product would drop to the GEMM path, which at 12
        // columns costs 4x a mat-vec of 8; up to a few mat-vec widths, run it as column chunks
        const int64_t chunk = ncols > MMVQ_MAX_BATCH_SIZE && ncols <= 3 * MMVQ_MAX_BATCH_SIZE ? MMVQ_MAX_BATCH_SIZE : ncols;
        for (int64_t c0 = 0; c0 < ncols; c0 += chunk) {
            const int64_t nc = std::min(chunk, ncols - c0);
            ggml_tensor src1_flat = *src1;
            ggml_tensor dst_flat  = *dst;
            src1_flat.data  = (char *) src1->data + c0 * src1->nb[1];
            src1_flat.ne[1] = nc;
            src1_flat.ne[2] = src1_flat.ne[3] = 1;
            src1_flat.nb[2] = src1_flat.nb[3] = src1_flat.nb[1] * nc;
            dst_flat.data  = (char *) dst->data + c0 * dst->nb[1];
            dst_flat.ne[1] = nc;
            dst_flat.ne[2] = dst_flat.ne[3] = 1;
            dst_flat.nb[2] = dst_flat.nb[3] = dst_flat.nb[1] * nc;
            dst_flat.src[1] = &src1_flat;
            ggml_sycl_mul_mat(ctx, src0, &src1_flat, &dst_flat);
        }
        return;
    }

    // GGML_SYCL_BF16_MV (default 1): a bf16 weight against one f32 token, summed in f32. The dmmv route would convert
    // the activation to f16 and sum in half2 here, which the qwen4exp hyper-connection streams (bf16 hc, router, ssm
    // and ple weights in some quants) do not survive: the output is garbage within a few layers.
    // An f16 weight takes it when its matmul requests F32 [TAG_GGML_PREC] (llama stores F32 weights that f16 holds
    // exactly so): dmmv may not convert the activation then, and the library route would widen the weight first.
    static const bool bf16_mv = ggml_sycl_get_env("GGML_SYCL_BF16_MV", 1) != 0;
    const bool w16_mv = (src0->type == GGML_TYPE_BF16 && bf16_mv) || (src0->type == GGML_TYPE_F16 && !ggml_sycl_src1_f16_ok(dst));
    if (w16_mv && !split && dst->op == GGML_OP_MUL_MAT && src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && src1->ne[1] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 &&
        src1->ne[3] == 1 && src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % src0->nb[0] == 0 &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        ggml_sycl_w16_mat_vec_esimd(src0->data, src0->type, (const float *) src1->data, (float *) dst->data, src0->ne[1],
                                    src0->ne[0], src0->nb[1] / src0->nb[0], ctx.stream())) {
        return;
    }

    int64_t min_compute_capability = INT_MAX;

    if (split) {
        ggml_backend_sycl_split_buffer_type_context * buft_ctx =
            (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        auto & tensor_split = buft_ctx->tensor_split;
        for (int id = 0; id < ggml_sycl_info().device_count; ++id) {
            // skip devices that are not going to do any work:
            if (tensor_split[id] >= (id + 1 < ggml_sycl_info().device_count ? tensor_split[id + 1] : 1.0f)) {
                continue;
            }

            if (min_compute_capability > ggml_sycl_info().devices[id].cc) {
                min_compute_capability = ggml_sycl_info().devices[id].cc;
            }
        }
    } else {
        min_compute_capability = ggml_sycl_info().devices[ctx.device].cc;
    }

    bool use_dequantize_mul_mat_vec = false;
    bool use_mul_mat_vec_q          = false;
    bool use_mul_mat_q              = false;

    // check data types and tensor shapes for custom matrix multiplication kernels:
    const auto choose = [&]() {
        use_dequantize_mul_mat_vec = can_use_dequantize_mul_mat_vec(src0, src1, dst);
        if (src1->ne[1] == 1 && ggml_sycl_xmx_min_cols(src0->type) == 1 && can_use_xmx_batch(ctx.device, src0, src1)) {
            use_dequantize_mul_mat_vec = false;
        }
#ifdef GGML_SYCL_F16
        // dmmv may convert src1 to f16 in this build [TAG_GGML_PREC]
        use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && ggml_sycl_src1_f16_ok(dst);
#endif

        use_mul_mat_vec_q = can_use_mul_mat_vec_q(ctx.device, src0, src1, dst);

        use_mul_mat_q = can_use_mul_mat_q(src0, src1, dst);

        // a reordered q5_0 / iq2_s expert slice (the per-expert MUL_MAT_ID loop) is read only by the reordered
        // mat-vec and the reorder-aware dequantize, not by dmmv or mmq
        if ((src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_IQ2_S) && src0->extra &&
            static_cast<const ggml_tensor_extra_gpu *>(src0->extra)->optimized_feature.is_reordered()) {
            use_dequantize_mul_mat_vec = false;
            use_mul_mat_q              = false;
        }

        // When reorder is enabled, both ESIMD, MMVQ and DMMV kernels may be used. For
        // best performance use ESIMD when supported, followed by MMVQ, and finally DMMV.
        // But the reordered ESIMD path cannot be used without reordered MMVQ. A later
        // multi-token call (ne[1] in 2..8) will take the MMVQ path and it would read the
        // reordered bytes as if they were still the unreordered layout.

        if (!g_ggml_sycl_prioritize_dmmv && ((should_reorder_tensor(ctx, dst) &&
                                              ggml_sycl_supports_reorder_mmvq(src0->type)))) {
            bool use = g_ggml_sycl_enable_esimd && ggml_sycl_supports_reorder_esimd(src0->type);
            // Arc770 get benefit with Q4_0 by skipping MMVQ path
            if (!(ggml_sycl_info().devices[ctx.device].hw_info.arch ==
                        gpu_arch::intel_gpu_acm_g10 &&
                    src0->type == GGML_TYPE_Q4_0)) {
                use = use || !use_mul_mat_vec_q;
            }
            use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && use;
        }
    };
    choose();

    // The first mat-vec of a weight reorders it in the DMMV / MMVQ branch below. Do that here and choose again, so the
    // first call takes the kernel of the later ones: the XMX kernels only take reordered weights, and a different
    // kernel on the first call makes the result depend on whether the weight was used before. (The ESIMD ncols branch
    // reorders before it runs.)
    const auto * extra0 = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!split && extra0 && !extra0->optimized_feature.is_reordered() && (use_dequantize_mul_mat_vec || use_mul_mat_vec_q) &&
        !can_use_esimd_ncols(ctx, src0, src1, dst)) {
        opt_for_reorder(&ctx, src0, src1, dst, use_dequantize_mul_mat_vec ? mul_mat_algo::DMMV : mul_mat_algo::MMVQ);
        if (extra0->optimized_feature.is_reordered()) {
            choose();
        }
    }

    if (!split && src0->type == GGML_TYPE_F16 && ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
        // TODO: Refactor and cleanup of mul mat dispatching.
        if (src0->ne[3] == 1 && src1->ne[3] == 1) {
            // KQ single-batch
            // mmv p021 was specific for these dimensions
            ggml_sycl_mul_mat_vec_p021(ctx, src0, src1, dst);
        } else {
            // The kernel from the if path is faster for that specific case, but does not support all mul mats.
            ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
        }
    } else if (!split && (src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                          || src0->type == GGML_TYPE_BF16
#endif
                         ) && !ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
        // KQV single-batch
        ggml_sycl_mul_mat_vec_nc(ctx, src0, src1, dst);
    } else if (!split && src0->type == GGML_TYPE_F16 && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
        // KQ + KQV multi-batch
        ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
    } else if (!split && can_use_esimd_ncols(ctx, src0, src1, dst) && ggml_sycl_esimd_ncols_ready(ctx, src0, src1, dst)) {
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_dequantize_mul_mat_vec);
    } else if (use_dequantize_mul_mat_vec) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_dequantize_mul_mat_vec);
    } else if (use_mul_mat_vec_q) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
        ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
        if (extra && extra->optimized_feature.is_reordered()) {
            ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        } else {
            ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        }
    } else if (use_mul_mat_q) {
        ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_q);
    } else {
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_sycl);
    }
}

// GGML_SYCL_FUSE_MATVEC_EPI: an f32 mat-vec (one token) and the elementwise tail that consumes only it, as one
// ESIMD launch: SIGMOID (qwen4exp ssm beta, shared-expert gate) or ADD(bias) -> SOFTPLUS -> MUL(scale) (the ssm
// alpha gate). No-op reshapes/views in between are followed. The kernel runs at the mat-vec and writes the last
// node, so graph_optimize keeps the mat-vec's activation allocated until then.
struct ggml_sycl_matvec_epi_match {
    ggml_tensor *       mm      = nullptr;
    ggml_tensor *       last    = nullptr;
    const ggml_tensor * bias    = nullptr;
    const ggml_tensor * scale   = nullptr;
    int                 epi     = 0;
    int                 last_idx = -1;
};

static bool ggml_sycl_fuse_matvec_epi_enabled() {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_FUSE_MATVEC_EPI", 1) != 0;
    return on && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd;
}

static bool ggml_sycl_match_matvec_epilogue(const ggml_cgraph * cgraph, int i, ggml_sycl_matvec_epi_match & m,
                                            bool any_tokens) {
    if (!ggml_sycl_fuse_matvec_epi_enabled()) {
        return false;
    }
    ggml_tensor *       mm   = cgraph->nodes[i];
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || !ggml_sycl_mv16_weight_type_ok(src0->type) || src1->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        (!any_tokens && src1->ne[1] != 1) || src0->ne[1] > 512 || src0->ne[0] % 128 != 0 ||
        !src0->buffer || ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return false;
    }
    const int64_t M = src0->ne[1];

    int              idxs[16];
    enum ggml_op     ops[16];
    int              n   = 0;
    const ggml_tensor * cur = mm;
    int              j   = i + 1;
    auto push = [&](int k) { idxs[n] = k; ops[n] = cgraph->nodes[k]->op; ++n; };
    auto skip_views = [&]() {
        while (j < cgraph->n_nodes && n < 12 &&
               (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW) &&
               cgraph->nodes[j]->src[0] == cur && ggml_is_contiguous(cgraph->nodes[j])) {
            cur = cgraph->nodes[j];
            push(j++);
        }
    };
    auto is_vec = [&](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == M;
    };
    push(i);
    skip_views();
    if (j >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * nj = cgraph->nodes[j];
    if (nj->op == GGML_OP_UNARY && ggml_get_unary_op(nj) == GGML_UNARY_OP_SIGMOID && nj->src[0] == cur) {
        push(j);
        m.epi = 1;
    } else if (nj->op == GGML_OP_ADD && nj->src[0] == cur && is_vec(nj->src[1])) {
        m.bias = nj->src[1];
        cur    = nj;
        push(j++);
        skip_views();
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_UNARY ||
            ggml_get_unary_op(cgraph->nodes[j]) != GGML_UNARY_OP_SOFTPLUS || cgraph->nodes[j]->src[0] != cur) {
            return false;
        }
        cur = cgraph->nodes[j];
        push(j++);
        skip_views();
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL) {
            return false;
        }
        nj = cgraph->nodes[j];
        if (nj->src[0] == cur && is_vec(nj->src[1])) {
            m.scale = nj->src[1];
        } else if (nj->src[1] == cur && is_vec(nj->src[0])) {
            m.scale = nj->src[0];
        } else {
            return false;
        }
        push(j);
        m.epi = 2;
    } else {
        return false;
    }
    ggml_tensor * last = cgraph->nodes[j];
    if (last->type != GGML_TYPE_F32 || !ggml_is_contiguous(last) || ggml_nelements(last) != M * src1->ne[1]) {
        return false;
    }
    const int outputs[1] = { j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outputs, 1)) {
        return false;
    }
    m.mm       = mm;
    m.last     = last;
    m.last_idx = j;
    return true;
}

bool ggml_sycl_matvec_skips_output(const ggml_cgraph * cgraph, int node_idx) {
    ggml_sycl_matvec_epi_match m;
    return ggml_sycl_match_matvec_epilogue(cgraph, node_idx, m, /*any_tokens=*/false);
}

// {mul_mat(gate), mul_mat(up), GLU} over the standard (non-reorder) weight layout,
// for quant pairs the reorder kernel does not cover (mixed gate/up types, e.g. UD-Q4_K_XL's
// iq4_xs gate + q5_K up). Two launches replace five: one shared q8_1 quantization and one
// dual-GEMV+GLU.
static bool ggml_sycl_mul_mat_glu_mmvq_plain(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // weights already migrated to the reorder layout would be misread by the plain kernel
    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if ((extra_u && extra_u->optimized_feature.is_reordered()) || (extra_g && extra_g->optimized_feature.is_reordered())) {
        return false;
    }

    // the plain kernel only covers q5_K / iq4_xs pairs: bail before quantizing the activation
    const auto plain_type = [](ggml_type t) { return t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS; };
    if (!plain_type(wu->type) || !plain_type(wg->type)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (plain layout)");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_q8_1>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_plain(wg->type, wu->type, ggml_get_glu_op(glu), wg->data, wu->data,
                                             src1_ddq, (float *) glu->data, (int) ne00, (int) wu->ne[1],
                                             (int) ne11,
                                             /*stride_col_y=*/src1_padded_cols / QK8_1,
                                             /*stride_col_dst=*/(int) glu->ne[0], stream);
    GGML_UNUSED(gate);
}

// Gate and up weights of one type on the XMX engines: one launch reads the activations once and applies the GLU.
// Both weights must already be in the reorder layout. Returns false if the kernel declined.
static bool ggml_sycl_mul_mat_glu_xmx(ggml_backend_sycl_context & ctx,
                                      ggml_tensor *               glu,
                                      ggml_tensor *               up,
                                      const ggml_tensor *         wu,
                                      const ggml_tensor *         wg,
                                      const ggml_tensor *         act) {
    const auto * eu = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * eg = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    GGML_ASSERT(eu && eu->optimized_feature.is_reordered());
    GGML_ASSERT(eg && eg->optimized_feature.is_reordered());
    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int       stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (XMX)");

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(), (size_t) ne11 * stride_y_bytes);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_xmx(ctx.device, wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                           (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11, stride_y_bytes,
                                           /*stride_col_dst=*/(int) glu->ne[0], stream);
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// {mul_mat(gate), mul_mat(up), GLU} on the reorder layout via the ESIMD DMMV kernel, for
// same-type K-quant or Q8_0 pairs and a single activation column. It reads the F32 activation
// directly, so one launch replaces three and no q8_1 quantization is needed.
static bool ggml_sycl_mul_mat_glu_dmmv_esimd(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // the kernel reads the activation while writing the output; glu may reuse the dead activation's memory
    const char * act_begin = (const char *) act->data;
    const char * glu_begin = (const char *) glu->data;
    if (act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act)) {
        return false;
    }

    // install the reorder (SoA) layout the kernel needs, as the unfused DMMV path would
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::DMMV);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::DMMV);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.is_reordered() || !extra_g->optimized_feature.is_reordered()) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (ESIMD)");

    return ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(wu->type, ggml_get_glu_op(glu), wu->data, wg->data,
                                                              (const float *) act->data, (float *) glu->data,
                                                              (int) wu->ne[0], (int) wu->ne[1], ctx.stream());
}
#endif

// Fused dense-FFN mat-vec for the {mul_mat(gate), mul_mat(up), GLU} subgraph at node_idx.
// Returns false if it declined, in which case the caller runs the three nodes normally.
static bool ggml_sycl_mul_mat_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return false;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * act  = up->src[1];

    // the kernels below write f32; a GLU stored narrower for its readers runs unfused [GGML_SCHED_NARROW]
    if (glu->type != GGML_TYPE_F32) {
        return false;
    }

    // this writes glu->data directly rather than the per-device row slices that
    // ggml_sycl_op_mul_mat() stitches back together, so it cannot serve split weights
    if (ggml_backend_buffer_is_sycl_split(wu->buffer) || ggml_backend_buffer_is_sycl_split(wg->buffer)) {
        return false;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // single-column same-type K-quant or Q8_0 pairs take the ESIMD kernel, as the unfused mul-mats
    // would via DMMV; if the reorder layout could not be installed, fall through to mmvq
    if (g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
        ggml_sycl_supports_reorder_esimd(wu->type) &&
        ggml_sycl_mul_mat_glu_dmmv_esimd(ctx, glu, gate, up, wu, wg, act)) {
        return true;
    }
#endif

    // with DMMV prioritised the unfused path would not have gone through mmvq at all
    if (g_ggml_sycl_prioritize_dmmv) {
        return false;
    }

    // gate and up of one type the XMX kernel handles, it needs the reorder layout like the unfused mmvq path
    if (wg->type == wu->type && ggml_sycl_xmx_supports_type(wu->type) && gate->src[1] == act &&
        act->ne[1] >= ggml_sycl_xmx_min_cols(wu->type) && act->ne[1] <= g_ggml_sycl_xmx_glu_max_cols) {
        opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
        opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);
        if (can_use_xmx_batch(ctx.device, wu, act) && can_use_xmx_batch(ctx.device, wg, act) &&
            ggml_sycl_mul_mat_glu_xmx(ctx, glu, up, wu, wg, act)) {
            return true;
        }
    }

    // the kernels below take up to MMVQ_MAX_BATCH_SIZE columns, a wider batch got here for the XMX kernel
    if (act->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    // quant pairs the reorder kernel does not serve (mixed gate/up types, q5_K off BMG) take the
    // standard-layout fused path instead; same-type q4_K / q5_K keep the reorder path below
    const bool reorder_pair = wg->type == wu->type &&
        (wu->type == GGML_TYPE_Q4_K || wu->type == GGML_TYPE_Q8_0 || (wu->type == GGML_TYPE_Q5_K && ggml_sycl_q5_k_mmvq_reuse(ctx.device)));
    if (!reorder_pair) {
        const auto is_plain_type = [](ggml_type type) {
            return type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS;
        };
        if (!is_plain_type(wu->type) || !is_plain_type(wg->type)) {
            return false;
        }
        return ggml_sycl_mul_mat_glu_mmvq_plain(ctx, glu, gate, up, wu, wg, act);
    }

    // past 5 columns the two unfused q5_K GEMVs are faster than the fused kernel
    if (wu->type == GGML_TYPE_Q5_K && act->ne[1] > 5) {
        return false;
    }

    // install the reorder (SoA) layout the fused kernel needs, as the unfused mmvq path would;
    // a no-op once done. after the bail checks so a declined op does not pay for it.
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.is_reordered() || !extra_g->optimized_feature.is_reordered()) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    // one token of a Q8_0 SWIGLU pair: the ESIMD kernel reads the f32 activation, no q8_1 launch
    if (ne11 == 1 && wu->type == GGML_TYPE_Q8_0 && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && !ggml_get_op_params_i32(glu, 1) &&
        act->type == GGML_TYPE_F32 && ggml_is_contiguous(act) && ggml_is_contiguous(glu) && glu->ne[1] == 1 &&
        ggml_sycl_q8_0_glu_esimd(wg->data, wu->data, (const float *) act->data, (float *) glu->data, ne00, wu->ne[1],
                                 ctx.stream())) {
        return true;
    }

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    // one activation, quantized once and fully consumed into src1_ddq before the GEMV on this
    // in-order queue, so glu->data aliasing the dead activation needs no memory-range check
    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
                                             (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_reorder(wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                               (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11,
                                               /*stride_col_y_bytes=*/src1_padded_cols * (int) sizeof(block_q8_1) /
                                                   QK8_1,
                                               /*stride_col_dst=*/(int) glu->ne[0], stream);
}

// Batch the run of consecutive L2_NORM siblings starting at node_idx into one launch.
// Returns the number of extra graph nodes consumed, or 0 if the run is shorter than two
// (the caller then runs the norm through the per-tensor kernel).
static int ggml_sycl_l2_norm_batch_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    if (ggml_sycl_info().device_count != 1 || node->type != GGML_TYPE_F32 ||
        node->src[0]->type != GGML_TYPE_F32 || node->src[0]->ne[0] >= 1024) {
        return 0;
    }

    ggml_tensor * batch[GGML_SYCL_L2_BATCH_MAX];
    int           count = 0;
    int           last  = node_idx;
    float         eps0;
    memcpy(&eps0, node->op_params, sizeof(float));

    // Conservative aliasing test: the batched norms run concurrently in one kernel,
    // so none may read what another writes, and none may write where another writes.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ab = (const char *) a->data;
        const char * bb = (const char *) b->data;
        return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
    };

    for (int j = node_idx; j < cgraph->n_nodes && count < GGML_SYCL_L2_BATCH_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
            nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
            (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch; cannot break a run of adjacent norms
        }
        if (nj->op != GGML_OP_L2_NORM || nj->type != GGML_TYPE_F32 ||
            nj->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(nj, node) ||
            !ggml_are_same_shape(nj->src[0], node->src[0])) {
            break;  // any other launch ends the run
        }
        bool same_nb = true;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (nj->nb[d] != node->nb[d] || nj->src[0]->nb[d] != node->src[0]->nb[d]) {
                same_nb = false;
                break;
            }
        }
        if (!same_nb) {
            break;  // one nb[] stride set is shared by the whole batch
        }
        float epsj;
        memcpy(&epsj, nj->op_params, sizeof(float));
        if (epsj != eps0) {
            break;  // eps mismatch ends the run
        }
        bool indep = true;
        for (int k = 0; k < count; ++k) {
            if (overlaps(nj->src[0], batch[k]) || overlaps(nj, batch[k])) {
                indep = false;
                break;
            }
        }
        if (!indep) {
            break;  // an overlapping tensor would race inside one launch
        }
        batch[count++] = nj;
        last           = j;
    }
    if (count < 2) {
        return 0;  // a lone norm falls through to the per-tensor kernel
    }
    ggml_sycl_l2_norm_batch(ctx, batch, count);
    return last - node_idx;
}


__dpct_inline__ static void k_copy_src1_to_contiguous(
    const char *__restrict__ src1_original, char *__restrict__ src1_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping,
    int64_t ne11, int64_t ne10, size_t nb11, size_t nb12,
    const sycl::nd_item<3> &item_ct1) {
    const int32_t src1_row = item_ct1.get_group(2);

    const int32_t iid1 = row_mapping[src1_row].i2;
    const int32_t id   = row_mapping[src1_row].i1;

    const int64_t i11 = id % ne11;
    const int64_t i12 = iid1;

    const float * src1_row_original = (const float *)(src1_original + i11*nb11 + i12*nb12);
    float * src1_row_contiguous = (float *)(src1_contiguous + src1_row*nb11);

#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < ne10;
         i += item_ct1.get_local_range(2)) {
        src1_row_contiguous[i] = src1_row_original[i];
    }
}

__dpct_inline__ static void k_copy_dst_from_contiguous(
    char *__restrict__ dst_original, const char *__restrict__ dst_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    const float * dst_row_contiguous = (const float *)(dst_contiguous + i*nb1);
    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

#pragma unroll
    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = dst_row_contiguous[j];
    }
}

__dpct_inline__ static void k_zero_dst_rows(
    char *__restrict__ dst_original,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = 0.0f;
    }
}

// Zero the dst rows of skipped MUL_MAT_ID slots (id == -1). For the device-side paths that drop
// such routes instead of writing them: the route-ordered mat-vec and the device-scheduled GEMM.
static void ggml_sycl_mmid_zero_skipped(queue_ptr stream, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(ids->nb[0] == sizeof(int32_t));
    const char *  ids_data = (const char *) ids->data;
    const size_t  ids_nb1  = ids->nb[1];
    char *        dst_data = (char *) dst->data;
    const size_t  nb1      = dst->nb[1];
    const size_t  nb2      = dst->nb[2];
    const int64_t ne0      = dst->ne[0];
    const int     nth      = (int) std::min<int64_t>(ne0, 256);
    stream->parallel_for(sycl::nd_range<2>(sycl::range<2>(ids->ne[1], ids->ne[0] * nth), sycl::range<2>(1, nth)),
                         [=](sycl::nd_item<2> item) {
                             const int64_t iid1 = item.get_group(0);
                             const int64_t id   = item.get_group(1);
                             if (*(const int32_t *) (ids_data + iid1 * ids_nb1 + id * sizeof(int32_t)) != -1) {
                                 return;
                             }
                             float * row = (float *) (dst_data + id * nb1 + iid1 * nb2);
                             for (int64_t j = item.get_local_id(1); j < ne0; j += nth) {
                                 row[j] = 0.0f;
                             }
                         });
}

// Shape and layout gate of the device-side MoE path below.
static bool ggml_sycl_mul_mat_id_mmvq_shape_ok(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst)
{
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    // Above this the grouped path wins: it gathers rows per expert and issues a dense GEMM,
    // reusing activations across tokens, which a mat-vec per route cannot. Measured on
    // 3x Arc Pro B60 at ubatch 1024: taking the device path for a whole prefill ubatch is
    // 145 t/s against 323 for the grouped fallback.
    if (ne12 > 8) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
    // experts may be strided (nb[2] > ne[1]*nb[1]); the kernels need packed rows within an expert
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) return false;
    if (!ggml_is_contiguous(src1)) return false;

    const int64_t n_ids_per_group = ids->ne[0];
    if (ids->ne[1] != ne12 || ids->nb[0] != sizeof(int32_t)) return false;
    if (ne11 != 1 && ne11 != n_ids_per_group) return false;
    return true;
}

// Device-side MoE path. `nodes` are MUL_MAT_ID nodes that share src[1] and src[2] and have the
// same weight geometry; more than one of them is computed by a single launch.
// Returns false to fall back to the per-expert loop below.
static bool ggml_sycl_mul_mat_id_mmvq_fused(
    ggml_backend_sycl_context & ctx, ggml_tensor * const * nodes, int n_nodes)
{
    GGML_ASSERT(n_nodes >= 1 && n_nodes <= GGML_SYCL_MMVQ_MULTI_MAX);

    ggml_tensor *       dst  = nodes[0];
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    if (!ggml_sycl_mul_mat_id_mmvq_shape_ok(src0, src1, ids, dst)) {
        return false;
    }
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_ids_per_group = ids->ne[0];
    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    const int       n_experts_used   = (int) n_ids_per_group;
    const int       n_tokens         = (int) ne12;
    const int       nrows            = (int) src0->ne[1];

    // Lazily reorder supported expert weights into a per-expert SoA layout, then run the reorder
    // GEMV. Placed after the bail checks so a non-dispatchable op does not pay the reorder cost.
    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra =
        static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool use_reorder = src0_extra && src0_extra->optimized_feature.is_reordered();

    // building the route order costs a few dispatches, and the serial prefix sum over every
    // expert is the bulk of it, so only take the ordered path once enough routes share a bucket
    const int64_t n_routes_hint = (int64_t) ne12 * n_ids_per_group;
    const bool    ordered_hint  = g_ggml_sycl_moe_reorder > 0 ||
        (g_ggml_sycl_moe_reorder < 0 && n_routes_hint >= 64);
    // only the plain mat-vec grid stacks several weights; decline so the caller runs them singly
    if (n_nodes > 1 && (use_reorder || ordered_hint)) {
        return false;
    }
    for (int k = 1; k < n_nodes; ++k) {
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(nodes[k]->src[0]->extra);
        if (extra && extra->optimized_feature.is_reordered()) {
            return false;  // one block layout serves the whole group
        }
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // reads the f32 activation itself, so the q8_1 quantize below is skipped
    // the down shape of the persistent kernels: 640 columns, 20 Q5_0 / 10 Q2_0 blocks per row
    const bool down_esimd_shape = ne10 == 640 && n_experts_used <= 16 && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0;
    if (use_reorder && !ordered_hint && g_ggml_sycl_moe_esimd >= 1 && g_ggml_sycl_enable_esimd &&
        (src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q3_K ||
         (src0->type == GGML_TYPE_Q5_0 && down_esimd_shape)) &&
        src0->nb[2] % 4 == 0) {
        return ggml_sycl_mul_mat_vec_q_id_reorder_esimd(
            src0->type, src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, (int) ne12,
            /*expert_weight_stride=*/ src0->nb[2],
            /*dst_row_stride=*/ dst->nb[1],
            /*src1_row_stride=*/ ne11 == 1 ? 0 : src1->nb[1], ids->nb[1], dst->nb[2], src1->nb[2], stream);
    }
    // Q2_0 is never reordered, so this reads the canonical blocks
    if (!use_reorder && !ordered_hint && n_nodes == 1 && g_ggml_sycl_moe_esimd >= 1 &&
        g_ggml_sycl_enable_esimd && src0->type == GGML_TYPE_Q2_0 && down_esimd_shape) {
        return ggml_sycl_mul_mat_vec_q_id_reorder_esimd(
            src0->type, src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, (int) ne12,
            /*expert_weight_stride=*/ src0->nb[2],
            /*dst_row_stride=*/ dst->nb[1],
            /*src1_row_stride=*/ ne11 == 1 ? 0 : src1->nb[1], ids->nb[1], dst->nb[2], src1->nb[2], stream);
    }
#endif

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * ne12 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();
    if (use_reorder) {
        quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    } else {
        quantize_row_q8_1_sycl<quantize_q8_1>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    }

    const size_t bytes_per_qrow = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    const int n_experts = (int) src0->ne[2];
    const int64_t n_routes = n_routes_hint;
    const bool use_route_order = ordered_hint;
    ggml_sycl_pool_alloc<uint32_t> expert_counts(ctx.pool());
    ggml_sycl_pool_alloc<uint32_t> expert_offsets(ctx.pool());
    ggml_sycl_pool_alloc<uint32_t> expert_cursors(ctx.pool());
    ggml_sycl_pool_alloc<uint32_t> sorted_routes(ctx.pool());
    ggml_sycl_pool_alloc<uint32_t> active_experts(ctx.pool());
    ggml_sycl_moe_route_order route_order = {};
    const ggml_sycl_moe_route_order * route_order_ptr = nullptr;

    if (use_route_order) {
        GGML_ASSERT(n_experts > 0 && n_routes > 0 && n_routes <= UINT32_MAX);
        expert_counts.alloc(n_experts);
        expert_offsets.alloc((size_t) n_experts + 1);
        expert_cursors.alloc(n_experts);
        sorted_routes.alloc(n_routes);
        active_experts.alloc((size_t) n_experts + 1);   // last slot is the active count
        ggml_sycl_build_moe_route_order(
            (const int32_t *) ids->data, ids->nb[1], n_experts, n_experts_used, (int) ne12,
            expert_counts.get(), expert_offsets.get(), expert_cursors.get(), sorted_routes.get(),
            active_experts.get(), stream);
        // at most one distinct expert per route, so this bounds the compacted list
        const int n_active_max = (int) std::min<int64_t>(n_experts, n_routes);
        route_order = { expert_offsets.get(), sorted_routes.get(), n_experts,
                        active_experts.get(), active_experts.get() + n_experts, n_active_max,
                        (int) n_routes };
        route_order_ptr = &route_order;
    }

    if (use_reorder) {
        const bool ok = ggml_sycl_mul_mat_vec_q_id_reorder(
            src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, (int) ne12,
            /*expert_weight_stride=*/ src0->nb[2],
            /*dst_row_stride=*/ dst->nb[1],
            src1_row_stride, ids->nb[1], dst->nb[2], src1_token_stride, route_order_ptr, stream);
        if (ok && use_route_order) {
            ggml_sycl_mmid_zero_skipped(stream, ids, dst);  // the route order drops id == -1
        }
        return ok;
    }

    ggml_sycl_mmvq_moe_multi mats = {};
    mats.n_mats = n_nodes;
    for (int k = 0; k < n_nodes; ++k) {
        mats.vx_base[k]  = nodes[k]->src[0]->data;
        mats.dst_base[k] = (float *) nodes[k]->data;
    }

    const bool ok = ggml_sycl_mul_mat_vec_q_id(
        src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
        (float *) dst->data, (int) ne10, nrows, n_experts_used, (int) ne12,
        /*expert_weight_stride=*/ src0->nb[2],
        /*dst_row_stride=*/ dst->nb[1],
        src1_row_stride, ids->nb[1], dst->nb[2], src1_token_stride, route_order_ptr, &mats, stream);
    if (ok && use_route_order) {
        ggml_sycl_mmid_zero_skipped(stream, ids, dst);  // the route order drops id == -1; n_nodes is 1 here
    }
    return ok;
}

// counting sort of the routed rows by expert id (row_id_i, as chosen by the router):
// builds a projection of a memory layout where each expert's slice is contiguous
static void mmid_counting_sort_rows(
        const ggml_tensor * ids, const char * ids_host,
        int64_t n_ids, int64_t n_as, int64_t n_routed_rows,
        std::vector<int64_t> & expert_counts,
        std::vector<int64_t> & expert_row_offsets,
        std::vector<mmid_row_mapping> & routed_row_src,
        std::vector<mmid_row_mapping> & skipped_row_dst) {

    // frequencies: how many routed rows each expert "owns"
    expert_counts.assign(n_as, 0);
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));
            if (row_id_i == -1) {
                continue;
            }
            expert_counts[row_id_i]++;
        }
    }

    // where each expert's slice starts (row indices) and the previous ends
    expert_row_offsets.assign(n_as + 1, 0);
    for (int64_t i02 = 0; i02 < n_as; i02++) {
        expert_row_offsets[i02 + 1] = expert_row_offsets[i02] + expert_counts[i02];
    }

    std::vector<int64_t> expert_row_next = expert_row_offsets;
    routed_row_src.resize(n_routed_rows);
    skipped_row_dst.clear();
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));

            // a skipped slot has no expert, its dst row is zeroed instead
            if (row_id_i == -1) {
                skipped_row_dst.push_back({(int32_t) id, (int32_t) iid1});
                continue;
            }

            // find and validate the next free row for a given expert (row_id_i)
            const int64_t routed_row = expert_row_next[row_id_i]++;
            GGML_ASSERT(routed_row >= expert_row_offsets[row_id_i]);
            GGML_ASSERT(routed_row < expert_row_offsets[row_id_i + 1]);
            routed_row_src[routed_row] = {(int32_t) id, (int32_t) iid1};
        }
    }
    routed_row_src.resize(expert_row_offsets[n_as]);
}

// Device-scheduled MUL_MAT_ID. The routing stays on the device, so there is no queue drain and
// no host counting sort. Takes a pool and a queue rather than the context on purpose: the host
// staging buffers live on the context, and this arm must not be able to reach them.
static bool ggml_sycl_mul_mat_id_device_sched(ggml_sycl_pool & pool, queue_ptr stream,
                                              unsigned int max_work_group_size, ggml_tensor * dst) {
    GGML_UNUSED(max_work_group_size);
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int64_t ne01 = src0->ne[1];
    const int64_t n_as = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne0  = dst->ne[0];
    const size_t  nb02 = src0->nb[2];
    const size_t  nb11 = src1->nb[1];
    const size_t  nb12 = src1->nb[2];
    const size_t  nb1  = dst->nb[1];
    const size_t  nb2  = dst->nb[2];

    const int64_t n_ids         = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_routed_rows = n_tokens * n_ids;

    if (!g_ggml_sycl_grouped_gemm || n_routed_rows <= 0) {
        return false;
    }
    // ids may be a view, so the row stride is nb[1] and the element stride must be plain int32
    if (ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // the XMX paths accumulate in f32, which meets any accumulator request
    if (nb11 != sizeof(float) * ne10 || nb1 != sizeof(float) * ne0) {
        return false;
    }

    const auto *  extra     = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool    reordered = extra && extra->optimized_feature.is_reordered();
    const int32_t src1_prec = ggml_sycl_src1_prec(dst);

    if (!ggml_sycl_grouped_dequant_gemm_dev_ok(src0->type, ne01, ne10, n_routed_rows, n_as, reordered, src1_prec,
                                               stream)) {
        return false;
    }

    const int64_t n_tiles_max = ggml_sycl_grouped_gemm_max_tiles(n_routed_rows, n_as);

    ggml_sycl_pool_alloc<mmid_row_mapping>  row_mapping(pool, n_routed_rows);
    ggml_sycl_pool_alloc<ggml_sycl_gg_tile> tiles(pool, n_tiles_max);
    ggml_sycl_pool_alloc<uint32_t>          expert_offsets(pool, n_as + 1);

    if (!ggml_sycl_build_mmid_schedule((const int32_t *) ids->data, ids->nb[1], n_as, n_ids, n_tokens, n_tiles_max,
                                       row_mapping.get(), tiles.get(), expert_offsets.get(), stream)) {
        return false;
    }

    // the B pack reads src1 and the GEMM writes dst through the route map, so neither is staged
    // in an expert-major copy
    const ggml_sycl_gg_rows src1_rows = { (char *) src1->data, row_mapping.get(), ne11, nb11, nb12 };
    const ggml_sycl_gg_rows dst_rows  = { (char *) dst->data, row_mapping.get(), dst->ne[1], nb1, nb2 };

    // the type and device gates above are the whole decision, so this cannot decline here
    const bool launched = ggml_sycl_grouped_dequant_gemm_dev(
        src0->type, src0->data, nb02, src1_rows, src1_prec, dst_rows,
        tiles.get(), n_tiles_max, ne01, ne10, n_routed_rows, reordered, pool, stream);
    GGML_ASSERT(launched && "device-scheduled grouped GEMM declined after its gate passed");

    // the schedule drops skipped slots (id == -1), so their dst rows are zeroed here
    ggml_sycl_mmid_zero_skipped(stream, ids, dst);
    return true;
}

// Read the device-built schedule back and check it against the host one. The expert offsets and
// the tile table must match exactly; the row mapping only per slice and only as a multiset,
// because the device sort orders a slice by atomic arrival and the host by (token, slot).
static void mmid_verify_device_schedule(ggml_sycl_pool & pool, queue_ptr stream, const ggml_tensor * ids,
                                        int64_t n_as, int64_t n_ids, int64_t n_routed_rows,
                                        const std::vector<int64_t> & expert_row_offsets,
                                        const std::vector<mmid_row_mapping> & host_rows) {
    const int64_t n_tokens    = ids->ne[1];
    const int64_t n_tiles_max = ggml_sycl_grouped_gemm_max_tiles(n_routed_rows, n_as);
    if (ids->nb[0] != sizeof(int32_t)) {
        return;
    }

    ggml_sycl_pool_alloc<mmid_row_mapping>  d_rows(pool, n_routed_rows);
    ggml_sycl_pool_alloc<ggml_sycl_gg_tile> d_tiles(pool, n_tiles_max);
    ggml_sycl_pool_alloc<uint32_t>          d_off(pool, n_as + 1);
    if (!ggml_sycl_build_mmid_schedule((const int32_t *) ids->data, ids->nb[1], n_as, n_ids, n_tokens, n_tiles_max,
                                       d_rows.get(), d_tiles.get(), d_off.get(), stream)) {
        return;
    }

    std::vector<mmid_row_mapping>  dev_rows(n_routed_rows);
    std::vector<ggml_sycl_gg_tile> dev_tiles(n_tiles_max);
    std::vector<uint32_t>          dev_off(n_as + 1);
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dev_rows.data(), d_rows.get(), n_routed_rows * sizeof(mmid_row_mapping))));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dev_tiles.data(), d_tiles.get(), n_tiles_max * sizeof(ggml_sycl_gg_tile))));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dev_off.data(), d_off.get(), (n_as + 1) * sizeof(uint32_t))));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    for (int64_t e = 0; e <= n_as; ++e) {
        if ((int64_t) dev_off[e] != expert_row_offsets[e]) {
            GGML_ABORT("mmid schedule: expert offset %ld device=%u host=%ld", (long) e, dev_off[e],
                       (long) expert_row_offsets[e]);
        }
    }

    std::vector<ggml_sycl_gg_tile> want;
    for (int64_t e = 0; e < n_as; ++e) {
        const int64_t end = expert_row_offsets[e + 1];
        for (int64_t n0 = expert_row_offsets[e]; n0 < end; n0 += GGML_SYCL_FG_BN) {
            want.push_back({ (int32_t) e, (int32_t) n0, (int32_t) std::min(n0 + GGML_SYCL_FG_BN, end) });
        }
    }
    if ((int64_t) want.size() > n_tiles_max) {
        GGML_ABORT("mmid schedule: %ld tiles exceed the bound %ld", (long) want.size(), (long) n_tiles_max);
    }
    for (int64_t t = 0; t < n_tiles_max; ++t) {
        const ggml_sycl_gg_tile got = dev_tiles[t];
        const ggml_sycl_gg_tile exp = t < (int64_t) want.size() ? want[t] : ggml_sycl_gg_tile{ 0, 0, 0 };
        if (got.expert != exp.expert || got.n0 != exp.n0 || got.n1 != exp.n1) {
            GGML_ABORT("mmid schedule: tile %ld device=(%d,%d,%d) host=(%d,%d,%d)", (long) t, got.expert, got.n0,
                       got.n1, exp.expert, exp.n0, exp.n1);
        }
    }

    auto by_row = [](const mmid_row_mapping & a, const mmid_row_mapping & b) {
        return a.i2 != b.i2 ? a.i2 < b.i2 : a.i1 < b.i1;
    };
    for (int64_t e = 0; e < n_as; ++e) {
        const int64_t b = expert_row_offsets[e];
        const int64_t n = expert_row_offsets[e + 1] - b;
        std::vector<mmid_row_mapping> a(dev_rows.begin() + b, dev_rows.begin() + b + n);
        std::vector<mmid_row_mapping> h(host_rows.begin() + b, host_rows.begin() + b + n);
        std::sort(a.begin(), a.end(), by_row);
        std::sort(h.begin(), h.end(), by_row);
        for (int64_t i = 0; i < n; ++i) {
            if (a[i].i1 != h[i].i1 || a[i].i2 != h[i].i2) {
                GGML_ABORT("mmid schedule: expert %ld row %ld device=(%d,%d) host=(%d,%d)", (long) e, (long) i,
                           a[i].i1, a[i].i2, h[i].i1, h[i].i2);
            }
        }
    }
}

// Host-scheduled MUL_MAT_ID: the routing is read back and sorted on the CPU, which costs a full
// queue drain per node. This is the correctness oracle for the device-scheduled arm above.
static void ggml_sycl_mul_mat_id_host_sched(ggml_backend_sycl_context & ctx,
                                            ggml_tensor *dst) try {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer) && "mul_mat_id does not support split buffers");

    const ggml_tensor *ids = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS

    const queue_ptr stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    if (ggml_sycl_mul_mat_id_mmvq_fused(ctx, &dst, 1)) {
        return;
    }

    // The per-expert loop below reads the experts in whatever layout they have: reorder MXFP4 here as well, so prompt processing does not depend on a single-token decode having run first.
    if (src0->type == GGML_TYPE_MXFP4) {
        opt_for_reorder_id(&ctx, src0);
    }

    std::vector<char> ids_host(ggml_nbytes(ids));
    const char * ids_dev = (const char *) ids->data;

    SYCL_CHECK(CHECK_TRY_ERROR(
        stream->memcpy(ids_host.data(), ids_dev, ggml_nbytes(ids))));

    // also ensures ctx.mmid_row_mapping_host and ctx.mmid_tile_schedule_host are drained before we
    // refill them: the grouped GEMM enqueues an async copy out of the tile schedule, so removing
    // this wait would let the next node overwrite a buffer the device is still reading
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    ggml_tensor src0_row = *src0;
    ggml_tensor src1_row = *src1;
    ggml_tensor dst_row = *dst;

    char *src0_original = (char *)src0->data;
    char *src1_original = (char *)src1->data;
    char *dst_original = (char *)dst->data;

    src0_row.ne[2] = 1;
    src0_row.ne[3] = 1;
    src0_row.nb[3] = nb02;

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[2] = nb1;
    dst_row.nb[3] = nb1;
    if (ne12 == 1) {
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
            for (int64_t id = 0; id < n_ids; id++) {
                const int32_t i02 = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                const int64_t i11 = id % ne11;
                const int64_t i12 = iid1;

                const int64_t i1 = id;
                const int64_t i2 = i12;

            if (i02 == -1) { // skipped slot
                SYCL_CHECK(CHECK_TRY_ERROR(
                        stream->memset(dst_original + i1*nb1 + i2*nb2, 0, ne0*sizeof(float))));
                continue;
            }

            src0_row.data = src0_original + i02*nb02;
            src1_row.data = src1_original + i11*nb11 + i12*nb12;
            dst_row.data = dst_original + i1*nb1 + i2*nb2;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
            }
        }
    } else {
        const int64_t n_routed_rows = ids->ne[1] * n_ids;
        ggml_sycl_pool_alloc<char> src1_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne10);
        ggml_sycl_pool_alloc<char>  dst_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne0);

        src1_row.data = src1_contiguous.get();
        dst_row.data  =  dst_contiguous.get();

        // how many "owned" routed rows to pass to each expert
        std::vector<int64_t> expert_row_counts;
        // where each expert's slice starts and the previous ends (row indices, right-exclusive)
        std::vector<int64_t> expert_row_offsets;
        // the sources (slot/token pairs) of contiguous rows to guide k_copy_src1_to_contiguous
        std::vector<mmid_row_mapping> & routed_row_src = ctx.mmid_row_mapping_host;
        // the slot/token pairs of the skipped slots, whose dst rows are zeroed
        std::vector<mmid_row_mapping> skipped_row_dst;

        mmid_counting_sort_rows(ids, ids_host.data(), n_ids, n_as, n_routed_rows,
                                expert_row_counts, expert_row_offsets, routed_row_src, skipped_row_dst);

        const int64_t n_valid_rows = (int64_t) routed_row_src.size();

        if (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_VERIFY) {
            mmid_verify_device_schedule(ctx.pool(), stream, ids, n_as, n_ids, n_routed_rows,
                                        expert_row_offsets, routed_row_src);
        }

        ggml_sycl_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool(), n_routed_rows);
        SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(dev_row_mapping.get(), routed_row_src.data(), n_valid_rows*sizeof(mmid_row_mapping))));

        const unsigned int max_work_group_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
        assert(max_work_group_size % (WARP_SIZE * WARP_SIZE) == 0);

        if (!skipped_row_dst.empty()) {
            ggml_sycl_pool_alloc<mmid_row_mapping> dev_skipped(ctx.pool(), skipped_row_dst.size());
            SYCL_CHECK(CHECK_TRY_ERROR(
                    stream->memcpy(dev_skipped.get(), skipped_row_dst.data(), skipped_row_dst.size()*sizeof(mmid_row_mapping))));

            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, skipped_row_dst.size());
            stream->submit([&](sycl::handler &cgh) {
                mmid_row_mapping *__restrict dev_skipped_get = dev_skipped.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_zero_dst_rows(dst_original, dev_skipped_get, ne0, nb1, nb2, item_ct1);
                    });
            });
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne10, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                char *__restrict src1_contiguous_get =
                    src1_contiguous.get();
                mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_src1_to_contiguous(
                            src1_original, src1_contiguous_get,
                            dev_row_mapping_get,
                            ne11, ne10, nb11, nb12,
                            item_ct1);
                    });
            });
        }

        // The reorder is applied lazily and only the mat-vec path triggers it, so a prefill
        // that runs before any decode always saw unreordered weights. Trigger it here too,
        // but only for a type the grouped kernel can consume reordered: for any other type a
        // reordered tensor makes ggml_sycl_grouped_dequant_gemm() decline the launch.
        if (ggml_sycl_fused_dequant_gemm_reorder_ok(src0->type)) {
            opt_for_reorder_id(&ctx, src0);
        }

        // one launch for all experts instead of one GEMM per expert
        // every expert slice is reordered on its own, so one flag decides the whole launch
        const auto * src0_extra_gg     = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool   src0_reordered_gg = src0_extra_gg && src0_extra_gg->optimized_feature.is_reordered();

        bool grouped = false;
        if (g_ggml_sycl_grouped_gemm && ggml_is_contiguous(src0) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && nb11 == sizeof(float)*ne10 && nb1 == sizeof(float)*ne0) {
            grouped = ggml_sycl_grouped_dequant_gemm(src0->type, src0_original, nb02,
                                                     (const float *) src1_contiguous.get(), ggml_sycl_src1_prec(dst),
                                                     (float *) dst_contiguous.get(),
                                                     expert_row_offsets.data(), n_as, ne01, ne10, n_valid_rows,
                                                     src0_reordered_gg,
                                                     ctx.mmid_tile_schedule_host, ctx.pool(), stream);
        }

        for (int64_t i02 = 0; i02 < n_as && !grouped; i02++) {
            const int64_t num_src1_rows = expert_row_counts[i02];

            if (num_src1_rows == 0) {
                continue;
            }

            const int64_t expert_row_offset = expert_row_offsets[i02];

            src0_row.data = src0_original + i02*nb02;

            GGML_ASSERT(nb11 == sizeof(float)*ne10);
            GGML_ASSERT(nb1 == sizeof(float)*ne0);
            src1_row.data = src1_contiguous.get() + expert_row_offset*nb11;
            src1_row.ne[1] = num_src1_rows;

            src1_row.nb[1] = nb11;
            src1_row.nb[2] = num_src1_rows*nb11;
            src1_row.nb[3] = num_src1_rows*nb11;

            dst_row.data = dst_contiguous.get() + expert_row_offset*nb1;
            dst_row.ne[1] = num_src1_rows;
            dst_row.nb[1] = nb1;
            dst_row.nb[2] = num_src1_rows*nb1;
            dst_row.nb[3] = num_src1_rows*nb1;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                const char *__restrict dst_contiguous_get =
                    dst_contiguous.get();
                const mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_dst_from_contiguous(dst_original,
                                                   dst_contiguous_get,
                                                   dev_row_mapping_get,
                                                   ne0, nb1, nb2, item_ct1);
                    });
            });
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Fill dst with a NaN byte pattern, so an arm that never writes is caught instead of comparing
// equal against the other arm's leftovers.
static void mmid_poison_dst(queue_ptr stream, ggml_tensor * dst) {
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(dst->data, 0xFF, ggml_nbytes(dst))));
}

static bool mmid_all_poison(const std::vector<char> & buf) {
    for (const char c : buf) {
        if ((unsigned char) c != 0xFF) {
            return false;
        }
    }
    return true;
}

static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    if (ggml_sycl_mul_mat_id_mmvq_fused(ctx, &dst, 1)) {
        return;
    }

    const int  sched      = g_ggml_sycl_mmid_sched;
    const bool want_dev   = (sched & GGML_SYCL_MMID_SCHED_DEVICE) != 0;
    const bool verify_dst = (sched & GGML_SYCL_MMID_SCHED_VERIFY_DST) != 0;
    // the per-row branch below ne12 == 1 is the host path's own; the device arm only replaces
    // the grouped one
    const bool grouped = dst->src[1]->ne[2] != 1;

    if (!want_dev || !grouped) {
        ggml_sycl_mul_mat_id_host_sched(ctx, dst);
        return;
    }

    const queue_ptr    stream = ctx.stream();
    const unsigned int max_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];

    // The reorder is lazy and the host path triggers it for itself. Do it here too, or the device
    // arm decodes the canonical layout while the host arm decodes the SoA one: same values, but a
    // different A stage, so the two arms stop agreeing to the last bit.
    if (ggml_sycl_fused_dequant_gemm_reorder_ok(dst->src[0]->type)) {
        opt_for_reorder_id(&ctx, dst->src[0]);
    }

    if (!verify_dst) {
        if (ggml_sycl_mul_mat_id_device_sched(ctx.pool(), stream, max_wg, dst)) {
            return;
        }
        ggml_sycl_mul_mat_id_host_sched(ctx, dst);
        return;
    }

    // whole-op A/B: both arms write a poisoned buffer, and the two results must be bitwise equal
    const size_t      nbytes = ggml_nbytes(dst);
    std::vector<char> dev_out(nbytes);
    std::vector<char> host_out(nbytes);

    mmid_poison_dst(stream, dst);
    const bool ran = ggml_sycl_mul_mat_id_device_sched(ctx.pool(), stream, max_wg, dst);
    if (!ran) {
        ggml_sycl_mul_mat_id_host_sched(ctx, dst);
        return;
    }
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dev_out.data(), dst->data, nbytes)));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    mmid_poison_dst(stream, dst);
    ggml_sycl_mul_mat_id_host_sched(ctx, dst);
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(host_out.data(), dst->data, nbytes)));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    if (mmid_all_poison(dev_out)) {
        GGML_ABORT("mmid A/B: the device arm never wrote %s", dst->name);
    }
    if (mmid_all_poison(host_out)) {
        GGML_ABORT("mmid A/B: the host arm never wrote %s", dst->name);
    }
    for (size_t i = 0; i < nbytes; ++i) {
        if (dev_out[i] != host_out[i]) {
            const size_t e = i / sizeof(float);
            GGML_ABORT("mmid A/B: %s differs at float %zu device=%.9g host=%.9g", dst->name, e,
                       (double) ((const float *) dev_out.data())[e], (double) ((const float *) host_out.data())[e]);
        }
    }
}

static void ggml_sycl_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_scale(ctx, dst);
}

static void ggml_sycl_pool2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool2d(ctx, dst);
}

static void ggml_sycl_pool1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool1d(ctx, dst);
}

static void ggml_sycl_im2col(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col(ctx, dst);
}

static void ggml_sycl_im2col_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col_3d(ctx, dst);
}

static void ggml_sycl_col2im_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_col2im_1d(ctx, dst);
}

static void ggml_sycl_conv_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_conv_3d(ctx, dst);
}

static void ggml_sycl_sum(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum(ctx, dst);
}

static void ggml_sycl_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum_rows(ctx, dst);
}

static void ggml_sycl_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_mean(ctx, dst);
}

static void ggml_sycl_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_argsort(ctx, dst);
}

static void ggml_sycl_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_argmax(ctx, dst);
}


static void ggml_sycl_set_main_device(const int main_device) try {
    if (get_current_device_id() == main_device) {
        return;
    }
    check_allow_gpu_index(main_device);
    SYCL_CHECK(ggml_sycl_set_device(main_device));

    if (g_ggml_sycl_debug) {
        dpct::device_info prop;
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, dpct::dev_mgr::instance().get_device(main_device))));
        GGML_LOG_INFO("Using device %d (%s) as main device\n",
                main_device, prop.get_name());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_op_mul_mat_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != nullptr && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float *      dst_d   = (float *) dst->data;
    const char * scale_d = (const char *) scale->data;
    queue_ptr    stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // MUL_MAT_ID always checks ids so skipped slots (expert < 0) stay zero even for infinite per-tensor scales;
    // per-expert scales index by expert (scalar [n_expert] or 2D per-channel [n_out, n_expert]).
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    constexpr int64_t block_size = 256;
    if (is_id) {
        const ggml_tensor * ids     = dst->src[2];
        const char *        ids_d   = (const char *) ids->data;
        const size_t        ids_nb0 = ids->nb[0];
        const size_t        ids_nb1 = ids->nb[1];
        const size_t        ch_str  = per_channel_expert ? scale->nb[0] : (!per_expert && scale->ne[0] == ne0 ? scale->nb[0] : 0);
        const size_t        exp_str = per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0;
        const int64_t       total   = ne0 * ne1 * ne2;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = i / (ne0 * ne1);
                const int32_t expert = *(const int32_t *) (ids_d + i1 * ids_nb0 + i2 * ids_nb1);
                if (expert < 0) {
                    return;
                }
                dst_d[i] *= *(const float *) (scale_d + i0 * ch_str + (int64_t) expert * exp_str);
            });
    } else {
        const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
        const size_t  snb0 = scale->nb[0], snb1 = scale->nb[1], snb2 = scale->nb[2], snb3 = scale->nb[3];
        const int64_t total = ne0 * ne1 * ne2 * ne3;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const size_t  si = (i0 % sne0) * snb0 + (i1 % sne1) * snb1 + (i2 % sne2) * snb2 + (i3 % sne3) * snb3;
                dst_d[i] *= *(const float *) (scale_d + si);
            });
    }
}

static bool ggml_sycl_compute_forward(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst) try {
    GGML_SYCL_DEBUG("[SYCL] ggml_sycl_compute_forward: dst=%s, op=%s\n", dst->name, ggml_op_name(dst->op));
    if (!g_sycl_loaded) return false;

    if (dst->src[0] != nullptr && ggml_backend_buffer_is_sycl_split(dst->src[0]->buffer)) {
        ggml_sycl_set_peer_access(dst->src[1]->ne[1], ctx.device);
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_sycl_argmax(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_sycl_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_sycl_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_sycl_conv_3d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_sycl_op_conv_transpose_1d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_sycl_op_conv2d_transpose(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_sycl_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_sycl_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_sycl_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_sycl_get_rows_back(ctx, dst);
            break;
        case GGML_OP_RECV:
            ggml_sycl_op_recv(ctx, dst);
            break;
        case GGML_OP_SEND:
            ggml_sycl_op_send(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_sycl_op_set(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_sycl_op_set_rows(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_sycl_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_sycl_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_sycl_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_sycl_op_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_sycl_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_sycl_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_sycl_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_sycl_sub(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_sycl_count_equal(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_sycl_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_sycl_mul(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_sycl_log(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_sycl_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_NEG:
                    ggml_sycl_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_sycl_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_sycl_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_sycl_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_sycl_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_sycl_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_sycl_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_sycl_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_sycl_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_sycl_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_sycl_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_sycl_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_sycl_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_sycl_softplus(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_sycl_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_ABS:
                    ggml_sycl_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_sycl_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_sycl_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_sycl_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_sycl_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_sycl_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_sycl_trunc(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_sycl_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_sycl_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_sycl_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_sycl_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_sycl_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_sycl_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_sycl_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_sycl_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_sycl_group_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_sycl_op_concat(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_sycl_op_pad_reflect_1d(ctx,dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_sycl_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_sycl_pad(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_sycl_leaky_relu(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_sycl_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_sycl_rms_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_sycl_l2_norm(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            /* ggml_sycl_mul_mat_id is dependent on ggml_sycl_mul_mat */
            ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            if (ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            ggml_sycl_mul_mat_id(ctx, dst);
            if (ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_sycl_op_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_sycl_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_sycl_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_sycl_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_sycl_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_sycl_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_sycl_clamp(ctx, dst);
            break;
        case GGML_OP_CPY:
            if (!ggml_sycl_kq_mask_try_cpy(ctx, dst)) {
                ggml_sycl_cpy(ctx, dst->src[0], dst->src[1]);
            }
            break;
        case GGML_OP_CONT:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            GGML_SYCL_DEBUG("%s: Tensor NO-OP\n", __func__);
            break;
        case GGML_OP_TRI:
            ggml_sycl_op_tri(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_sycl_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_sycl_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_sycl_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_sycl_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_sycl_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_sycl_rope_back(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_sycl_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_sycl_im2col_3d(ctx, dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_sycl_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_sycl_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_sycl_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_sycl_sum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_sycl_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_sycl_mean(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_sycl_argsort(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(dst);
                if (id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                    ggml_sycl_op_top_k_rows(ctx, dst);
                } else {
                    return false;
                }
            }
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_sycl_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_sycl_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_sycl_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_sycl_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_sycl_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_sycl_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_sycl_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_sycl_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_sycl_ssm_scan(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_sycl_fill(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_sycl_cumsum(ctx, dst);
            break;
        case GGML_OP_DIAG:
            ggml_sycl_diag(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_sycl_solve_tri(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_sycl_roll(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_sycl_arange(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_sycl_flash_attn_ext(ctx, dst);
            break;
        default:
            return false;
    }

    return true;
} catch (sycl::exception & e) {
    std::cerr << e.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::cerr << "Error OP "<<ggml_op_name(dst->op)<< std::endl;
    std::exit(1);
}

GGML_API void ggml_backend_sycl_get_device_description(int device, char *description,
                                      size_t description_size) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_description\n");
    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
        prop, dpct::dev_mgr::instance().get_device(device))));
    snprintf(description, description_size, "%s", prop.get_name());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool sycl_get_mem_info(int device, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] [%s] g_ggml_sycl_get_mem_api=%d\n",
        __func__, g_ggml_sycl_get_mem_api);

    MemoryAPIType mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    mem_api_type = get_zes_init_res() == ZE_RESULT_SUCCESS ?
        (MemoryAPIType) g_ggml_sycl_get_mem_api : MemoryAPIType::MEMORY_API_TYPE_SYCL;
#else
    mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;
#endif
    bool res = get_memory_size(dpct::dev_mgr::instance().get_device(device),
        *free, *total, mem_api_type);
    GGML_SYCL_DEBUG("[SYCL] [%s] total = %zu free = %zu\n", __func__, *total, *free);
    return res;
}

void ggml_backend_sycl_get_device_memory(int device, size_t * free, size_t * total) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_memory\n");
    if (!sycl_get_mem_info(device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    ggml_sycl_memtrace_report_device("device memory query", device, *free, *total);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_sycl_get_name(ggml_backend_t backend) {

    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    return sycl_ctx->name.c_str();
}

static void ggml_backend_sycl_free(ggml_backend_t backend) {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    delete sycl_ctx;
    delete backend;
}

// The reordered MoE weight written at [offset, offset + size) of tensor, if the write covers whole expert slices
static const ggml_tensor * ggml_sycl_moe_reordered_slices(const ggml_tensor * tensor, size_t offset, size_t size) {
    const ggml_tensor * root = tensor;
    while (root->view_src) {
        root = root->view_src;
    }
    if (root->ne[2] <= 1 || !root->buffer || !ggml_backend_buffer_is_sycl(root->buffer) ||
        ggml_backend_buffer_is_sycl_split(root->buffer) || !ggml_sycl_moe_cache_reorders_type(root->type)) {
        return nullptr;
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(root->extra);
    if (!extra || !extra->optimized_feature.is_reordered()) {
        return nullptr;
    }
    const size_t start = (size_t) ((const char *) tensor->data - (const char *) root->data) + offset;
    if (size == 0 || start % root->nb[2] != 0 || size % root->nb[2] != 0 || start + size > ggml_nbytes(root)) {
        return nullptr;
    }
    return root;
}

// Converts n expert slices between the canonical blocks and the planes of ggml_sycl_reorder_planes(), from src to dst
// on the queue: into the planes for the slices the MoE cache fills, back for the ones it copies out. Every byte
// range of these types is even, so each work item moves one 16-bit word and the writes are coalesced
static void ggml_sycl_moe_convert_slices(ggml_type type, const uint8_t * src, uint8_t * dst, size_t slice_bytes,
                                         int64_t n, bool to_planes, const queue_ptr & stream) {
    struct segments {
        uint32_t aos[8];     // start in the canonical block
        uint32_t size[8];    // bytes per block
        uint32_t pstart[8];  // the segment's plane in the slice: [pstart, pend)
        uint32_t pend[8];
        uint32_t segoff[8];  // start in the plane's bytes of one block
        uint32_t step[8];    // the plane's bytes per block
        int      n;
    } sg = {};
    ggml_sycl_moe_plane p[4];
    const int    n_planes    = ggml_sycl_reorder_planes(type, p);
    const size_t block_bytes = ggml_type_size(type);
    GGML_ASSERT(n_planes > 0 && slice_bytes % block_bytes == 0 && block_bytes % 2 == 0 && slice_bytes <= UINT32_MAX);
    const size_t nblocks = slice_bytes / block_bytes;
    size_t off = 0;
    for (int i = 0; i < n_planes; ++i) {
        const size_t step = p[i].size[0] + (p[i].n_seg > 1 ? p[i].size[1] : 0);
        size_t segoff = 0;
        for (int k = 0; k < p[i].n_seg; ++k) {
            GGML_ASSERT(p[i].aos[k] % 2 == 0 && p[i].size[k] % 2 == 0);
            sg.aos[sg.n]    = (uint32_t) p[i].aos[k];
            sg.size[sg.n]   = (uint32_t) p[i].size[k];
            sg.pstart[sg.n] = (uint32_t) off;
            sg.pend[sg.n]   = (uint32_t) (off + nblocks * step);
            sg.segoff[sg.n] = (uint32_t) segoff;
            sg.step[sg.n]   = (uint32_t) step;
            segoff += p[i].size[k];
            sg.n++;
        }
        off += nblocks * step;
    }
    GGML_ASSERT(off == slice_bytes);
    const uint32_t block = (uint32_t) block_bytes;
    const size_t   words = slice_bytes / 2;
    SYCL_CHECK(CHECK_TRY_ERROR(stream->parallel_for(sycl::range<1>(words * (size_t) n), [=](sycl::id<1> id) {
        const size_t   e    = id[0] / words;
        const uint32_t o    = (uint32_t) (id[0] % words) * 2;  // the byte written in the slice
        uint32_t       from = 0;
        for (int k = 0; k < sg.n; ++k) {
            if (to_planes) {
                if (o >= sg.pstart[k] && o < sg.pend[k]) {
                    const uint32_t r = o - sg.pstart[k];
                    const uint32_t w = r % sg.step[k];
                    if (w >= sg.segoff[k] && w < sg.segoff[k] + sg.size[k]) {
                        from = r / sg.step[k] * block + sg.aos[k] + (w - sg.segoff[k]);
                    }
                }
            } else {
                const uint32_t ob = o % block;
                if (ob >= sg.aos[k] && ob < sg.aos[k] + sg.size[k]) {
                    from = sg.pstart[k] + o / block * sg.step[k] + sg.segoff[k] + (ob - sg.aos[k]);
                }
            }
        }
        *(uint16_t *) (dst + e * slice_bytes + o) = *(const uint16_t *) (src + e * slice_bytes + from);
    })));
}

// The MoE cache fills whole slices of its banks with canonical experts: upload them and convert them into the
// slots on the queue, behind the kernels that read the previous experts of those slots
static bool ggml_sycl_moe_fill_reordered(ggml_backend_sycl_context * ctx, ggml_tensor * tensor, const void * data,
                                         size_t offset, size_t size) {
    const ggml_tensor * root = ggml_sycl_moe_reordered_slices(tensor, offset, size);
    if (root == nullptr) {
        return false;
    }
    const queue_ptr stream = ctx->stream(ctx->device, 0);
    ggml_sycl_pipe_trace_scope trace_scope("SETR", ctx->device, tensor->name, size);
    ggml_sycl_pool_alloc<uint8_t> tmp(ctx->pool(), size);
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tmp.get(), data, size)));
    ggml_sycl_moe_convert_slices(root->type, tmp.get(), (uint8_t *) tensor->data + offset, root->nb[2],
                                 (int64_t) (size / root->nb[2]), true, stream);
    return true;
}

static void ggml_backend_sycl_set_tensor_async(ggml_backend_t backend,
                                               ggml_tensor *tensor,
                                               const void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_sycl_upload_join(sycl_ctx->device);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT((buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) || ggml_backend_sycl_buft_is_reorder(buf->buft)) &&
                "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    if (ggml_sycl_moe_fill_reordered(sycl_ctx, tensor, data, offset, size)) {
        return;
    }
    if (ggml_sycl_kq_mask_is_bits(tensor) || ggml_sycl_kv_is_soa(tensor) || ggml_sycl_moe_reordered_owner(tensor)) {
        // packing and permuting work on a host copy, which the staged upload takes care of
        ggml_backend_sycl_buffer_set_tensor(buf, tensor, data, offset, size);
        return;
    }
    ggml_sycl_pipe_trace_scope trace_scope("SETA", sycl_ctx->device, tensor->name, size);
    SYCL_CHECK(CHECK_TRY_ERROR(
        (stream)->memcpy((char *)tensor->data + offset, data, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Async reads into pageable memory (state checkpoints) go through pinned blocks: the device copy is queued
// in order, and the host copy into the destination happens at the next synchronize. The blocks are reused
// after every synchronize and never freed, as a free would wait for every device (ggml_sycl_all_queues_idle).
struct ggml_sycl_async_download {
    static constexpr size_t block_min = 32*1024*1024;

    struct pending {
        const char * src;
        char *       dst;
        size_t       size;
    };
    std::mutex                                 mtx;
    std::vector<std::pair<char *, size_t>>     blocks;  // pointer, capacity
    size_t                                     cur  = 0;  // block in use
    size_t                                     used = 0;  // bytes used in it
    std::vector<pending>                       todo;

    char * alloc(size_t size, sycl::queue & q) {
        size = GGML_PAD(size, 256);
        for (; cur < blocks.size(); ++cur, used = 0) {
            if (used + size <= blocks[cur].second) {
                char * p = blocks[cur].first + used;
                used += size;
                return p;
            }
        }
        const size_t cap = std::max(block_min, size);
        char *       p   = (char *) sycl::malloc_host(cap, q);
        if (p == nullptr) {
            return nullptr;
        }
        blocks.push_back({ p, cap });
        cur  = blocks.size() - 1;
        used = size;
        return p;
    }

    // the device copies must be complete
    void finish() {
        for (const auto & t : todo) {
            memcpy(t.dst, t.src, t.size);
        }
        todo.clear();
        cur  = 0;
        used = 0;
    }
};

static ggml_sycl_async_download & ggml_sycl_async_download_state(int device) {
    static ggml_sycl_async_download * st = new ggml_sycl_async_download[GGML_SYCL_MAX_DEVICES];
    return st[device];
}

static void ggml_backend_sycl_get_tensor_async(ggml_backend_t backend,
                                               const ggml_tensor *tensor,
                                               void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_sycl_upload_join(sycl_ctx->device);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT((buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) || ggml_backend_sycl_buft_is_reorder(buf->buft)) &&
                "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    if (ggml_sycl_kq_mask_is_bits(tensor) || ggml_sycl_kv_is_soa(tensor) || ggml_sycl_moe_reordered_owner(tensor)) {
        // unpacking and unpermuting need the bytes in hand, so this one copy has to be synchronous
        ggml_backend_sycl_buffer_get_tensor(buf, tensor, data, offset, size);
        return;
    }
    const char * src = (const char *) tensor->data + offset;
    if (sycl::get_pointer_type(data, stream->get_context()) == sycl::usm::alloc::unknown) {
        // pageable memory: a direct copy can make the driver block, so bounce through pinned memory
        auto & dl = ggml_sycl_async_download_state(sycl_ctx->device);
        std::lock_guard<std::mutex> lock(dl.mtx);
        char * stage = dl.alloc(size, *stream);
        if (stage != nullptr) {
            ggml_sycl_pipe_trace_scope trace_scope("GETA", sycl_ctx->device, tensor->name, size);
            SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(stage, src, size)));
            // fault the destination in now, while the device works, rather than in synchronize
            for (size_t j = 0; j < size; j += 4096) {
                ((volatile char *) data)[j] = 0;
            }
            dl.todo.push_back({ stage, (char *) data, size });
            return;
        }
    }
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy(data, src, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Enable peer access once per ordered device pair. Asking twice is an error, and this runs
// on the copy path, so the set is kept rather than the question re-asked.
static bool sycl_enable_peer_access_once(int device_dst, int device_src, sycl::queue & q_dst,
                                         sycl::queue & q_src) {
    static std::mutex                    mtx;
    static std::set<std::pair<int, int>> enabled;
    sycl::device                         dev_dst = q_dst.get_device();
    sycl::device                         dev_src = q_src.get_device();
    if (!dev_dst.ext_oneapi_can_access_peer(dev_src, sycl::ext::oneapi::peer_access::access_supported)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mtx);
    if (enabled.insert({ device_dst, device_src }).second) {
        dev_dst.ext_oneapi_enable_peer_access(dev_src);
    }
    return true;
}

// Order q_dst behind everything currently queued on q_src, device-side. Both queues must share
// a context, which a SYCL wait list requires. Returns false when they do not.
static bool sycl_queue_wait_for_queue(const queue_ptr & q_dst, const queue_ptr & q_src) {
    if (q_dst == q_src) {
        return true;  // in-order queue already orders the copy behind its own prior work
    }
    if (q_src->get_context() != q_dst->get_context()) {
        return false;
    }
    sycl::event src_done;
    SYCL_CHECK(CHECK_TRY_ERROR(src_done = q_src->ext_oneapi_submit_barrier()));
    SYCL_CHECK(CHECK_TRY_ERROR(q_dst->ext_oneapi_submit_barrier({ src_done })));
    return true;
}

// Ring of staging buffers on each source device for cross-device copies (ASYNC_COPY_SRC_RING).
// Slots grow to the largest tensor seen and are never freed; they hold split-boundary
// activations, a few MiB each.
struct sycl_copy_ring_slot {
    void *      ptr  = nullptr;
    size_t      size = 0;
    sycl::event read_done;  // the destination's read of this slot
};

// Copy src (on q_src's device) to dst through the next ring slot. Returns false, having queued
// nothing, when the slot cannot be allocated.
static bool sycl_copy_via_src_ring(int device_src, sycl::queue & q_src, sycl::queue & q_dst, void * dst,
                                   const void * src, size_t nbytes) {
    static std::mutex          mtx;
    static sycl_copy_ring_slot ring[GGML_SYCL_MAX_DEVICES][GGML_SYCL_COPY_RING_MAX_DEPTH];
    static int                 next[GGML_SYCL_MAX_DEVICES] = {};

    std::lock_guard<std::mutex> lock(mtx);
    sycl_copy_ring_slot &       slot = ring[device_src][next[device_src]];
    if (slot.size < nbytes) {
        slot.read_done.wait();  // growth is rare: once per new largest tensor
        if (slot.ptr != nullptr) {
            sycl::free(slot.ptr, q_src);
        }
        const size_t size = GGML_PAD(nbytes, 1u << 20);
        slot.ptr          = sycl::malloc_device(size, q_src);
        slot.size         = slot.ptr != nullptr ? size : 0;
        if (slot.ptr == nullptr) {
            return false;
        }
    }
    next[device_src] = (next[device_src] + 1) % g_ggml_sycl_copy_ring_depth;

    sycl::event staged;
    SYCL_CHECK(CHECK_TRY_ERROR(staged = q_src.memcpy(slot.ptr, src, nbytes, slot.read_done)));
    SYCL_CHECK(CHECK_TRY_ERROR(slot.read_done = q_dst.memcpy(dst, slot.ptr, nbytes, staged)));
    return true;
}

// Copy into this backend without draining anything on the host. Returning true tells the
// scheduler it no longer has to synchronize the destination backend around the copy, so every
// ordering this replaces has to be re-established on the device:
//   - the destination queue is in-order, which covers the write-after-read on dst;
//   - a cross-device read is placed behind a barrier on the source queue, which covers the
//     read-after-write on src;
//   - the source queue may not overwrite src until the destination has read it (write-after-read
//     on src, which pipeline mode hits: the source runs its next ubatch into the same compute
//     buffer). SRC_RING copies src into a ring slot on its own queue, so the source only waits
//     when that slot comes round again; without it the source queue waits for the read itself;
//   - a host source is staged through pinned memory by set_tensor, which copies it out
//     synchronously, so the caller may reuse the source buffer as soon as this returns.
// A copy of whole slices of a reordered MoE weight into a canonical tensor on the same device (the MoE cache
// handing the experts it holds to the copy of a host weight for a large batch) restores the layout on the way
static bool ggml_sycl_moe_copy_restored(ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_sycl(backend_dst) || src->type != dst->type || !ggml_is_contiguous(src) ||
        !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst) || dst->buffer == nullptr) {
        return false;
    }
    const ggml_tensor * root = ggml_sycl_moe_reordered_slices(src, 0, ggml_nbytes(src));
    if (root == nullptr) {
        return false;
    }
    const ggml_tensor * dst_root = dst->view_src ? dst->view_src : dst;
    const auto * dst_extra = static_cast<const ggml_tensor_extra_gpu *>(dst_root->extra);
    auto * ctx = static_cast<ggml_backend_sycl_context *>(backend_dst->context);
    const auto * src_bctx = static_cast<const ggml_backend_sycl_buffer_context *>(root->buffer->context);
    if ((dst_extra && dst_extra->optimized_feature.is_reordered()) || src_bctx->device != ctx->device ||
        dst->buffer->buft != ggml_backend_sycl_buffer_type(ctx->device)) {
        return false;
    }
    ggml_sycl_upload_join(ctx->device);
    ggml_sycl_pipe_trace_scope trace_scope("CPYR", ctx->device, dst->name, ggml_nbytes(dst));
    ggml_sycl_moe_convert_slices(root->type, (const uint8_t *) src->data, (uint8_t *) dst->data, root->nb[2],
                                 (int64_t) (ggml_nbytes(src) / root->nb[2]), false, ctx->stream(ctx->device, 0));
    return true;
}

static bool ggml_backend_sycl_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                               const ggml_tensor * src, ggml_tensor * dst) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    if (ggml_sycl_moe_copy_restored(backend_dst, src, dst)) {
        return true;
    }
    if (ggml_sycl_moe_reordered_owner(src) || ggml_sycl_moe_reordered_owner(dst)) {
        return false;
    }
    if (!g_ggml_sycl_async_copy || !ggml_backend_is_sycl(backend_dst)) {
        return false;
    }
    ggml_backend_sycl_context * dst_ctx = (ggml_backend_sycl_context *) backend_dst->context;
    ggml_sycl_pipe_trace_scope trace_scope("CPY", dst_ctx->device, dst->name, ggml_nbytes(dst));
    ggml_sycl_upload_join(dst_ctx->device);
    if (ggml_backend_is_sycl(backend_src)) {
        ggml_sycl_upload_join(((ggml_backend_sycl_context *) backend_src->context)->device);
    }
    if (dst->buffer->buft != ggml_backend_sycl_buffer_type(dst_ctx->device)) {
        return false;
    }
    // the copy is a flat byte move, so only identically laid out tensors qualify; a packed mask
    // goes through the synchronous path, which packs and unpacks
    const size_t nbytes = ggml_nbytes(dst);
    if (ggml_nbytes(src) != nbytes || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        ggml_sycl_kq_mask_is_bits(src) || ggml_sycl_kq_mask_is_bits(dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_sycl(src->buffer)) {
        // host source, including the CPU splits an -ot override creates
        if (!ggml_backend_buffer_is_host(src->buffer)) {
            return false;
        }
        ggml_backend_sycl_buffer_set_tensor(dst->buffer, dst, src->data, 0, nbytes);
        return true;
    }

    const ggml_backend_sycl_buffer_context * src_bctx =
        (const ggml_backend_sycl_buffer_context *) src->buffer->context;
    const queue_ptr & q_dst = dst_ctx->stream(dst_ctx->device, 0);
    const queue_ptr & q_src = dst_ctx->stream(src_bctx->device, 0);

    if (src_bctx->device != dst_ctx->device) {
        if (!sycl_enable_peer_access_once(dst_ctx->device, src_bctx->device, *q_dst, *q_src)) {
            return false;
        }
    }
    if (q_dst == q_src) {
        // one in-order queue orders the copy behind the writer and ahead of later writers
        SYCL_CHECK(CHECK_TRY_ERROR(q_dst->memcpy(dst->data, src->data, nbytes)));
        return true;
    }
    if (q_src->get_context() != q_dst->get_context()) {
        return false;  // a SYCL wait list needs a shared context
    }
    if ((g_ggml_sycl_async_copy & GGML_SYCL_ASYNC_COPY_SRC_RING) &&
        sycl_copy_via_src_ring(src_bctx->device, *q_src, *q_dst, dst->data, src->data, nbytes)) {
        return true;
    }
    sycl::event src_done;
    sycl::event read_done;
    SYCL_CHECK(CHECK_TRY_ERROR(src_done = q_src->ext_oneapi_submit_barrier()));
    SYCL_CHECK(CHECK_TRY_ERROR(read_done = q_dst->memcpy(dst->data, src->data, nbytes, src_done)));
    SYCL_CHECK(CHECK_TRY_ERROR(q_src->ext_oneapi_submit_barrier({ read_done })));
    return true;

    GGML_UNUSED(backend_src);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_synchronize(ggml_backend_t backend) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    static const bool trace_bt = getenv("GGML_SYCL_PIPE_TRACE_BT") != nullptr;
    const std::string trace_where = trace_bt && ggml_sycl_pipe_trace_on() ? ggml_sycl_pipe_trace_bt(1) : std::string();
    ggml_sycl_pipe_trace_scope trace_scope("SYNC", sycl_ctx->device, trace_where.c_str());
    ggml_sycl_upload_join(sycl_ctx->device);
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->wait()));
    {
        auto & dl = ggml_sycl_async_download_state(sycl_ctx->device);
        std::lock_guard<std::mutex> lock(dl.mtx);
        dl.finish();
    }
    {
        auto & stg = ggml_sycl_upload_staging(sycl_ctx->device);
        std::lock_guard<std::mutex> lock(stg.mtx);
        stg.free_retired_if_idle(*stream);
    }

    GGML_UNUSED(backend);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_sycl_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// build_rs gathers the ubatch's recurrent states into a fresh tensor (GET_ROWS of the cache by s_copy)
// and the gated delta net reads s0 from it. With one sequence the gather is a 3 MiB copy per recurrent
// layer and token on qwen4exp that only feeds the gated delta net, which can read the cache rows itself.
// Map each GET_ROWS whose only computed reader is one gated delta net's whole s0 to that gated delta net.
// One sequence only: each kernel thread reads its own s0 column before it writes any state, so the
// in-place write back (fused cache, or a later CPY) cannot race the read; with several sequences one
// sequence's source row can be another's destination.
using ggml_sycl_gdn_state_gathers = std::unordered_map<const ggml_tensor *, const ggml_tensor *>;

static ggml_sycl_gdn_state_gathers ggml_sycl_match_gdn_state_gathers(const ggml_cgraph * cgraph) {
    ggml_sycl_gdn_state_gathers readers; // gather -> its gated delta net, nullptr = none yet or not skippable
    std::unordered_map<const ggml_tensor *, bool> bad;
    if (!g_ggml_sycl_gdn_state_gather || !g_ggml_sycl_enable_fusion) {
        return readers;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_F32 && !(n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_I32 &&
            n->src[0]->nb[0] == sizeof(float) && n->src[0]->nb[1] % sizeof(float) == 0 &&
            n->ne[1] == 1 && n->ne[2] == 1 && n->ne[3] == 1) {
            readers[n] = nullptr;
            continue;
        }
        if (readers.empty() || ggml_sycl_is_view_or_noop(n)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = n->src[k];
            if (src == nullptr) {
                continue;
            }
            const auto it = readers.find(src->view_src ? src->view_src : src);
            if (it == readers.end()) {
                continue;
            }
            // the only computed reader: a gated delta net taking the whole gather as s0
            const bool s0 = n->op == GGML_OP_GATED_DELTA_NET && k == 5 && src->view_offs == 0 &&
                            ggml_nelements(src) == ggml_nelements(it->first) && ggml_is_contiguous(src);
            if (!s0 || it->second != nullptr) {
                bad[it->first] = true;
            }
            it->second = n;
        }
    }
    for (auto it = readers.begin(); it != readers.end();) {
        it = (it->second == nullptr || bad.count(it->first)) ? readers.erase(it) : std::next(it);
    }
    return readers;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
// returns the number of following nodes to skip (0 = no fusion)
// ported from ggml_cuda_try_gdn_cache_fusion - pure graph inspection, backend-agnostic
static int ggml_sycl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                          ggml_sycl_gated_delta_net_fused_cache & fused_state_cpy) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output, and the cpy
    // found below is taken to be its only reader, as it is in every graph that builds this op
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || gdn->src[6] != nullptr ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the cpy must be the first node the compute loop below runs, so nothing can read the cache first.
    // skip exactly what that loop skips: views, no-ops, and nodes the graph does not compute.
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view, with the per-seq stride D that the kernel assumes.
    // ggml_cpy pins src to the same element count, so src needs no shape check of its own.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static int ggml_sycl_try_add_n_fusion(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }
    constexpr int max_nodes = 8;
    ggml_tensor * nodes[max_nodes] = {};
    nodes[0] = cgraph->nodes[node_idx];
    if (nodes[0]->op != GGML_OP_ADD || nodes[0]->type != GGML_TYPE_F32) {
        return 0;
    }

    int n_nodes = 1;
    while (n_nodes < max_nodes && node_idx + n_nodes < cgraph->n_nodes) {
        ggml_tensor * next = cgraph->nodes[node_idx + n_nodes];
        if (next->op != GGML_OP_ADD || next->type != GGML_TYPE_F32 || next->src[0] != nodes[n_nodes - 1] ||
            !ggml_sycl_can_fuse(cgraph, node_idx + n_nodes - 1, { GGML_OP_ADD, GGML_OP_ADD }, {})) {
            break;
        }
        const ggml_tensor * operand = next->src[1];
        if (operand->type != GGML_TYPE_F32 || operand->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(operand, next)) {
            break;
        }
        nodes[n_nodes++] = next;
    }
    const ggml_tensor * first0 = nodes[0]->src[0];
    const ggml_tensor * first1 = nodes[0]->src[1];
    if (first0->type != GGML_TYPE_F32 || first1->type != GGML_TYPE_F32 ||
        first0->nb[0] != sizeof(float) || first1->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(first0, nodes[0]) || !ggml_are_same_shape(first1, nodes[0]) ||
        ggml_nelements(nodes[0]) >= ((int64_t) 1 << 31)) {
        return 0;
    }

    ggml_tensor * scale = nullptr;
    const int scale_idx = node_idx + n_nodes;
    if (scale_idx < cgraph->n_nodes) {
        ggml_tensor * candidate = cgraph->nodes[scale_idx];
        if (candidate->op == GGML_OP_SCALE && candidate->src[0] == nodes[n_nodes - 1] &&
            candidate->type == GGML_TYPE_F32 && ggml_are_same_shape(candidate, nodes[n_nodes - 1]) &&
            ggml_is_contiguous(candidate) &&
            ggml_can_fuse(cgraph, scale_idx - 1, { GGML_OP_ADD, GGML_OP_SCALE })) {
            scale = candidate;
        }
    }
    if (n_nodes < 3 && scale == nullptr) {
        return 0;
    }
    ggml_sycl_op_add_n_fused(ctx, nodes, n_nodes, scale);
    return n_nodes - 1 + (scale != nullptr ? 1 : 0);
}

// Conservative byte-range test; ggml-alloc reuses buffers, so two nodes can share an address.
static bool ggml_sycl_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * ab = (const char *) a->data;
    const char * bb = (const char *) b->data;
    return ab != nullptr && bb != nullptr && ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
}

// The scores of the picks, [n_top, n_tokens] in pick order, which the tiled indexer writes next to its
// top-k when a reader needs them; the tensor itself is never materialized
static float * ggml_sycl_indexer_picked_data(const ggml_tensor * score, const ggml_tensor * top);

static bool ggml_sycl_match_indexer_topk(const ggml_cgraph * graph, int i,
                                         ggml_tensor * & view_out, ggml_tensor * & selected_scores_out,
                                         ggml_tensor ** top_k_mask_out = nullptr) {
    static const int tile = ggml_sycl_get_env("GGML_SYCL_INDEXER_QUERY_TILE", GGML_SYCL_INDEXER_QUERY_TILE_DEFAULT);
    // Keep compact allocation eligibility stable for the worst-case reservation.
    auto * score = graph->nodes[i];
    if (tile < 8 || tile > 4096 || !g_ggml_sycl_enable_fusion || i + 1 >= graph->n_nodes ||
        score->op != GGML_OP_LIGHTNING_INDEXER || score->type != GGML_TYPE_F32 ||
        (score->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(score) ||
        (score->ne[1] <= tile && !ggml_sycl_indexer_compact_on()) || score->ne[2] != 1 || score->ne[3] != 1 || score->ne[0] >= 65536) {
        return false;
    }
    auto * top = graph->nodes[i + 1];
    const auto * q = score->src[0];
    const auto * k = score->src[1];
    const auto * w = score->src[2];
    const auto * m = score->src[3];
    if (top->op != GGML_OP_TOP_K || top->src[0] != score || top->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(top) || top->ne[1] != score->ne[1] || top->ne[2] != 1 || top->ne[3] != 1 || q->ne[3] != 1 || k->ne[3] != 1 ||
        q->ne[2] != score->ne[1] || k->ne[2] != score->ne[0] ||
        w->ne[1] != score->ne[1] || w->ne[2] != 1 || w->ne[3] != 1 ||
        m->ne[1] < score->ne[1] || m->ne[2] != 1 || m->ne[3] != 1) {
        return false;
    }
    ggml_tensor * view = nullptr;
    ggml_tensor * selected_scores = nullptr;
    ggml_tensor * top_k_mask = nullptr;
    int32_t       n_readers = 1;  // the top-k
    for (int j = i + 1; j < graph->n_nodes; ++j) {
        auto * node = graph->nodes[j];
        for (const auto * src : node->src) {
            if (src != score || node == top) {
                continue;
            }
            ++n_readers;
            // TOP_K_MASK reads the score of each of its picks only, which the tiled indexer keeps
            if (node->op == GGML_OP_TOP_K_MASK && !top_k_mask && node->src[1] == top && node->src[2] == score &&
                node->src[0] != score && node->src[3] != score && node->src[4] != score) {
                top_k_mask = node;
                continue;
            }
            if (view || node->op != GGML_OP_RESHAPE || node->src[0] != score ||
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) || node->ne[0] != 1 ||
                node->ne[1] != score->ne[0] || node->ne[2] != score->ne[1] || node->ne[3] != 1) {
                return false;
            }
            view = node;
        }
    }
    if (view) {
        for (int j = i + 2; j < graph->n_nodes; ++j) {
            auto * node = graph->nodes[j];
            for (const auto * src : node->src) {
                if (src != view) {
                    continue;
                }
                if (selected_scores || node->op != GGML_OP_GET_ROWS || node->src[0] != view || node->src[1] != top ||
                    node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
                    ggml_nelements(node) != ggml_nelements(top)) {
                    return false;
                }
                selected_scores = node;
            }
        }
        if (!selected_scores) {
            return false;
        }
    }
    // a reader in another split (another backend) would be handed a score that was never computed
    {
        const size_t pos = ggml_hash_find(&graph->visited_hash_set, score);
        if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(graph->visited_hash_set.used, pos) ||
            graph->use_counts[pos] != n_readers) {
            return false;
        }
    }
    const bool picked = selected_scores || top_k_mask;
    if (ggml_sycl_indexer_compact_on() ? !ggml_sycl_indexer_workspace_size(top).size
        : ggml_nbytes(score) < ggml_nbytes(top) * (picked ? 2 : 1)) {
        return false;
    }
    if (selected_scores) {
        for (int j = i + 2; j < graph->n_nodes && graph->nodes[j] != selected_scores; ++j) {
            if (graph->nodes[j]->op == GGML_OP_LIGHTNING_INDEXER) {
                return false;
            }
        }
    }
    view_out = view;
    selected_scores_out = selected_scores;
    if (top_k_mask_out) {
        *top_k_mask_out = top_k_mask;
    }
    return true;
}

static float * ggml_sycl_indexer_picked_data(const ggml_tensor * score, const ggml_tensor * top) {
    if (score->data) {
        return (float *) ((char *) score->data + ggml_nbytes(top));
    }
    return (float *) ((char *) top->data + ggml_sycl_indexer_workspace_size(top).selected);
}

const float * ggml_sycl_indexer_picked(const ggml_backend_sycl_context & ctx, const ggml_tensor * top) {
    for (const auto & p : ctx.indexer_picked) {
        if (p.first == top) {
            return p.second;
        }
    }
    return nullptr;
}


static bool ggml_sycl_indexer_topk_tiled(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int i,
                                        ggml_tensor * & selected_scores_out) {
    ggml_tensor * view = nullptr;
    ggml_tensor * selected_scores = nullptr;
    ggml_tensor * top_k_mask = nullptr;
    if (!ggml_sycl_match_indexer_topk(graph, i, view, selected_scores, &top_k_mask)) {
        return false;
    }
    auto * score = graph->nodes[i];
    auto * top = graph->nodes[i + 1];
    const auto * q = score->src[0];
    const auto * k = score->src[1];
    const auto * w = score->src[2];
    const auto * m = score->src[3];
    float weight_value;
    const bool constant_weight = ggml_sycl_constant_input(graph, w, weight_value);
    const int tile = ggml_sycl_get_env("GGML_SYCL_INDEXER_QUERY_TILE", GGML_SYCL_INDEXER_QUERY_TILE_DEFAULT);
    const auto workspace = ggml_sycl_indexer_workspace_size(top);
    void * staging = score->data ? score->data : top->data;
    GGML_ASSERT(staging);
    if (score->data) {
        if (ggml_nbytes(score) < ggml_nbytes(top) * (selected_scores || top_k_mask ? 2 : 1) ||
            ggml_sycl_tensors_overlap(score, top)) {
            return false;
        }
        for (const ggml_tensor * input : { q, k, w, m }) {
            if (ggml_sycl_tensors_overlap(score, input)) {
                return false;
            }
        }
    }
    ggml_sycl_pool_alloc<float> scores;
    float * values = nullptr;
    float * selected = nullptr;
    if (score->data) {
        values = scores.alloc(ctx.pool(), (size_t) score->ne[0] * std::min<int64_t>(tile + 7, score->ne[1]));
    } else {
        GGML_ASSERT(workspace.size);
        values = (float *) ((char *) top->data + workspace.scores);
    }
    selected = ggml_sycl_indexer_picked_data(score, top);
    for (int64_t first = 0; first < score->ne[1];) {
        // Keep short tails on the same XMX path as the full query batch.
        const int64_t count = score->ne[1] - first <= tile + 7 ? score->ne[1] - first : tile;
        ggml_tensor qt = *q, wt = *w, mt = *m, st = *score, tk = *top;
        qt.data = (char *) q->data + first * q->nb[2];
        qt.ne[2] = count;
        wt.data = constant_weight ? nullptr : (char *) w->data + first * w->nb[1];
        wt.ne[1] = count;
        // a packed mask (kq-mask-bits.hpp) keeps its f16 nb[] but stores packed rows
        const size_t m_row = ggml_sycl_kq_mask_is_bits(m) ? ggml_sycl_kq_mask_row_bytes(m->ne[0]) : m->nb[1];
        mt.data = (char *) m->data + first * m_row;
        mt.ne[1] = count;
        st.data = values;
        st.ne[1] = count;
        st.nb[2] = st.nb[3] = st.nb[1] * count;
        st.src[0] = &qt;
        st.src[2] = &wt;
        st.src[3] = &mt;
        tk.data = (char *) staging + first * top->nb[1];
        tk.ne[1] = count;
        tk.src[0] = &st;
        ggml_sycl_op_lightning_indexer(ctx, &st, constant_weight ? &weight_value : nullptr);
        if (ggml_sycl_kq_mask_is_bits(m)) {
            ggml_sycl_kq_mask_taught(ctx, score);  // the op reported the tile copy, the graph knows the node
        }
        ggml_sycl_op_top_k(ctx, &tk);
        if (selected_scores || top_k_mask) {
            const auto * indices = (const int32_t *) tk.data;
            auto * selected_tile = selected + first * top->ne[0];
            const int64_t width = score->ne[0], n_top = top->ne[0];
            ctx.stream()->parallel_for(sycl::range<1>((size_t) count * n_top), [=](sycl::id<1> id) {
                const size_t row = id[0] / n_top;
                selected_tile[id[0]] = values[row * width + indices[id[0]]];
            });
        }
        first += count;
    }
    selected_scores_out = selected_scores;
    if (top_k_mask) {
        // its TOP_K_MASK reads these instead of the score, which holds the top-k staging now
        ctx.indexer_picked.emplace_back(top, selected);
    }
    static std::atomic<int> trace_left{ getenv("GGML_SYCL_INDEXER_QUERY_TRACE") ? 12 : 0 };
    if (trace_left.fetch_sub(1) > 0) {
        fprintf(stderr, "[INDEXER-TILE] fired queries=%ld pools=%ld tile=%d selected_scores=%d\n",
                (long) score->ne[1], (long) score->ne[0], tile, selected_scores != nullptr);
    }
    return true;
}

// GGML_SYCL_MV_FUSE_TRACE=N is the line budget of each trace below; unset or 0 means silent.
static int ggml_sycl_mv_fuse_trace_budget() {
    const char * env = getenv("GGML_SYCL_MV_FUSE_TRACE");
    return env ? atoi(env) : 0;
}

// Proof that a group formed, rather than an assumption that it did.
static void ggml_sycl_mv_fuse_trace(const char * what, ggml_tensor * const * group, int count, int span) {
    static std::atomic<int> trace_left{ ggml_sycl_mv_fuse_trace_budget() };
    if (trace_left.fetch_sub(1) <= 0) {
        return;
    }

    char names[320];
    int  off = 0;
    for (int k = 0; k < count && off >= 0 && off < (int) sizeof(names); ++k) {
        off += snprintf(names + off, sizeof(names) - off, "%s%s[rows=%d]", k ? " + " : "",
                        group[k]->src[0]->name, (int) group[k]->src[0]->ne[1]);
    }
    GGML_LOG_INFO("[MV] fused %d %s K=%d cols=%d span=%d nodes : %s\n", count, what,
                  (int) group[0]->src[1]->ne[0], (int) group[0]->src[1]->ne[1], span, names);
}

// Why a group did not form: name the next node that reads the same activation, how many
// launches sit between, and whether moving it up here would be safe. Diagnostic only.
static void ggml_sycl_mv_fuse_trace_miss(const ggml_cgraph * cgraph, int node_idx) {
    static std::atomic<int> trace_left{ ggml_sycl_mv_fuse_trace_budget() };
    if (trace_left.load(std::memory_order_relaxed) <= 0) {
        return;
    }

    const ggml_tensor * first = cgraph->nodes[node_idx];
    const ggml_tensor * act   = first->src[1];

    constexpr int max_between = 48;
    const ggml_tensor * between[max_between];
    int                 n_between = 0;

    for (int j = node_idx + 1; j < cgraph->n_nodes && n_between < max_between; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (nj->op == first->op && nj->src[1] == act && nj->src[0]->type == first->src[0]->type) {
            // it could move up to node_idx only if nothing in between writes what it reads,
            // and nothing reads or writes where it would write
            bool hoistable = true;
            for (int b = 0; b < n_between && hoistable; ++b) {
                const ggml_tensor * nb = between[b];
                hoistable = !ggml_sycl_tensors_overlap(nj, nb);
                for (int t = 0; t < GGML_MAX_SRC && hoistable; ++t) {
                    if (nb->src[t]) {
                        hoistable = !ggml_sycl_tensors_overlap(nj, nb->src[t]);
                    }
                    if (nj->src[t] && hoistable) {
                        hoistable = !ggml_sycl_tensors_overlap(nj->src[t], nb);
                    }
                }
            }
            if (trace_left.fetch_sub(1) > 0) {
                GGML_LOG_INFO("[MV] miss %s + %s : %d launches between, hoist %s\n", first->src[0]->name,
                              nj->src[0]->name, n_between, hoistable ? "safe" : "blocked");
            }
            return;
        }
        between[n_between++] = nj;
    }
}

// a reordered Q8_0 mat-vec with K >= 4096 and the f32 (or f16 / bf16, summed in f32) mat-vec of at most 8 rows right
// behind it that reads the same activation (qwen4exp: hc_*_down and hc_*_inject, see ggml_sycl_hoist_q8_f32_rows), one
// token, in one launch
static bool ggml_sycl_q8_f32_rows_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int i) {
    static const int on = ggml_sycl_get_env("GGML_SYCL_Q8_0_F32_ROWS", 1);
    if (!on || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !g_ggml_sycl_q8_0_mmv_shapes ||
        !ggml_sycl_supports_reorder_esimd(GGML_TYPE_Q8_0) || g_ggml_sycl_prioritize_dmmv || i + 1 >= graph->n_nodes) {
        return false;
    }
    ggml_tensor * a = graph->nodes[i];
    ggml_tensor * b = graph->nodes[i + 1];
    const ggml_tensor * act = a->src[1];
    if (b->op != GGML_OP_MUL_MAT || !(b->flags & GGML_TENSOR_FLAG_COMPUTE) || b->src[1] != act ||
        act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || act->ne[1] != 1 || act->ne[2] != 1 || act->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * wa = a->src[0];
    const ggml_tensor * wb = b->src[0];
    if (wa->type != GGML_TYPE_Q8_0 || ggml_backend_buffer_is_sycl_split(wa->buffer) || !ggml_is_contiguous(wa) ||
        wa->ne[2] != 1 || wa->ne[3] != 1 || wa->ne[0] != act->ne[0] || !can_use_dequantize_mul_mat_vec(wa, act, a) ||
        !ggml_sycl_mv16_weight_type_ok(wb->type) || ggml_backend_buffer_is_sycl_split(wb->buffer) || !ggml_is_contiguous(wb) ||
        wb->ne[0] != act->ne[0] || wb->ne[1] > 8 || wb->ne[2] != 1 || wb->ne[3] != 1 ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        ggml_sycl_tensors_overlap(a, b) || ggml_sycl_tensors_overlap(b, act) || ggml_sycl_tensors_overlap(a, act)) {
        return false;
    }
    opt_for_reorder(&ctx, a->src[0], act, a, mul_mat_algo::DMMV);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(wa->extra);
    if (!extra || !extra->optimized_feature.is_reordered()) {
        return false;
    }
    scope_op_debug_print scope_dbg_print(__func__, b, /*num_src=*/2);
    return ggml_sycl_q8_0_f32_rows_esimd(wa->data, wb->data, wb->type, (const float *) act->data, (float *) a->data,
                                         (float *) b->data, act->ne[0], wa->ne[1], wb->ne[1], ctx.stream());
}

// GGML_SYCL_MV_SIBLINGS (default 1): the mat-vecs of one f32 activation, of q8_0 and bf16 weights, in one ESIMD
// launch (ggml_sycl_mv_siblings_esimd). It takes a run of adjacent siblings only where it saves over the q8_0 pair
// kernel: three or more, or a bf16 one (whose unfused path also converts the activation). graph_optimize moves the
// siblings together (ggml_sycl_hoist_mv_siblings).
static bool ggml_sycl_mv_siblings_on() {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_MV_SIBLINGS", 1) != 0;
    return on && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd && !g_ggml_sycl_prioritize_dmmv &&
           g_ggml_sycl_q8_0_mmv_shapes && ggml_sycl_supports_reorder_esimd(GGML_TYPE_Q8_0);
}

// structural, so graph_optimize can ask it for any batch size; the fused launch adds act->ne[1] == 1
static bool ggml_sycl_mv_sibling_eligible(const ggml_cgraph * cgraph, int idx, const ggml_tensor * act) {
    const ggml_tensor * n = cgraph->nodes[idx];
    if (n->op != GGML_OP_MUL_MAT || n->src[1] != act || n->type != GGML_TYPE_F32 || n->view_src ||
        !ggml_is_contiguous(n) || !(n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[0] % 32 || act->ne[0] < 2048 || act->ne[0] >= 4096) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    if ((w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_BF16) || !ggml_is_contiguous(w) || w->ne[0] != act->ne[0] ||
        w->ne[2] != 1 || w->ne[3] != 1 || n->ne[0] != w->ne[1] || (w->buffer && ggml_backend_buffer_is_sycl_split(w->buffer))) {
        return false;
    }
    // leave the gate/up mat-vecs to the GLU fusions
    for (int j = idx + 1; j < cgraph->n_nodes && j <= idx + 64; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        if (c->op == GGML_OP_GLU && (c->src[0] == n || c->src[1] == n)) {
            return false;
        }
    }
    return true;
}

static int ggml_sycl_mv_siblings_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_sycl_mv_siblings_on()) {
        return 0;
    }
    const ggml_tensor * act = cgraph->nodes[i]->src[1];
    if (!act || act->ne[1] != 1 || !ggml_sycl_mv_sibling_eligible(cgraph, i, act)) {
        return 0;
    }
    ggml_tensor * group[GGML_SYCL_MV_SIBLINGS_MAX];
    int           count = 0;
    int           last  = i;
    bool          bf16  = false;
    for (int j = i; j < cgraph->n_nodes && count < GGML_SYCL_MV_SIBLINGS_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!ggml_sycl_mv_sibling_eligible(cgraph, j, act)) {
            break;
        }
        // the launch writes every destination at once, and reads the activation and the weights throughout
        bool indep = !ggml_sycl_tensors_overlap(nj, act) && !ggml_sycl_tensors_overlap(nj, nj->src[0]);
        for (int k = 0; k < count && indep; ++k) {
            indep = !ggml_sycl_tensors_overlap(nj, group[k]) && !ggml_sycl_tensors_overlap(nj, group[k]->src[0]);
        }
        if (!indep) {
            break;
        }
        bf16 = bf16 || nj->src[0]->type == GGML_TYPE_BF16;
        group[count++] = nj;
        last           = j;
    }
    if (count < 2 || (count < 3 && !bf16)) {
        return 0;
    }
    ggml_sycl_mv_sibling mats[GGML_SYCL_MV_SIBLINGS_MAX];
    for (int k = 0; k < count; ++k) {
        ggml_tensor * w = group[k]->src[0];
        if (w->type == GGML_TYPE_Q8_0) {
            if (!can_use_dequantize_mul_mat_vec(w, act, group[k])) {
                return 0;
            }
            opt_for_reorder(&ctx, w, act, group[k], mul_mat_algo::DMMV);
            const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
            if (!extra || !extra->optimized_feature.is_reordered()) {
                return 0;
            }
        }
        mats[k] = { w->data, (float *) group[k]->data, w->ne[1], w->type };
    }
    scope_op_debug_print scope_dbg_print(__func__, group[0], /*num_src=*/2, " : mixed-type mat-vec siblings");
    if (!ggml_sycl_mv_siblings_esimd(mats, count, (const float *) act->data, act->ne[0], ctx.stream())) {
        return 0;
    }
    ggml_sycl_mv_fuse_trace("mv_siblings", group, count, last - i + 1);
    return last - i;
}

static ggml_tensor * ggml_sycl_q8_sibling_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int i) {
    static const int mode = ggml_sycl_get_env("GGML_SYCL_Q8_0_SIBLINGS", 1);
    if ((mode != 1 && mode != 2) || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd ||
        !g_ggml_sycl_q8_0_mmv_shapes || !ggml_sycl_supports_reorder_esimd(GGML_TYPE_Q8_0) ||
        g_ggml_sycl_prioritize_dmmv) {
        return nullptr;
    }
    auto * first = graph->nodes[i];
    const auto * act = first->src[1];
    if (act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || act->ne[1] != 1 || act->ne[2] != 1 ||
        act->ne[3] != 1 || act->ne[0] < 2048 || act->ne[0] >= 4096 || act->ne[0] % QK8_0) {
        return nullptr;
    }
    auto eligible = [&](ggml_tensor * node) {
        if (node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            node->src[1] != act || node->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(node) || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
            return false;
        }
        const auto * w = node->src[0];
        return w->type == GGML_TYPE_Q8_0 && !ggml_backend_buffer_is_sycl_split(w->buffer) &&
            ggml_is_contiguous(w) && w->ne[0] == act->ne[0] && w->ne[1] == node->ne[0] &&
            w->ne[1] > 0 && w->ne[1] <= INT32_MAX - 3 && w->ne[2] == 1 && w->ne[3] == 1 &&
            can_use_dequantize_mul_mat_vec(w, act, node);
    };
    if (!eligible(first)) { return nullptr; }
    for (int j = i + 1; j < graph->n_nodes && j <= i + 96; ++j) {
        auto * second = graph->nodes[j];
        if (!eligible(second)) { continue; }
        // Do not bypass the existing gate/up/GLU fusion.
        bool safe = true;
        for (int n = j + 1; n < graph->n_nodes && safe; ++n) {
            auto * consumer = graph->nodes[n];
            if (consumer->op == GGML_OP_GLU && (consumer->src[0] == second || consumer->src[1] == second)) {
                safe = false;
            }
        }
        ggml_tensor * pair[] = {first, second};
        for (auto * out : pair) {
            for (auto * in : {act, (const ggml_tensor *) first->src[0], (const ggml_tensor *) second->src[0]}) {
                safe = safe && !ggml_sycl_tensors_overlap(out, in);
            }
        }
        safe = safe && !ggml_sycl_tensors_overlap(first, second);
        // The later output must stay live across every intervening read and write, including aliases.
        for (int n = i + 1; n < j && safe; ++n) {
            const auto * between = graph->nodes[n];
            if (ggml_sycl_is_view_or_noop(between) || !(between->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }
            safe = !ggml_sycl_tensors_overlap(second, between);
            for (int t = 0; t < GGML_MAX_SRC && safe; ++t) {
                if (between->src[t]) { safe = !ggml_sycl_tensors_overlap(second, between->src[t]); }
                if (second->src[t] && safe) { safe = !ggml_sycl_tensors_overlap(second->src[t], between); }
            }
        }
        if (!safe) {
            ggml_sycl_mv_fuse_trace_miss(graph, i);
            return nullptr;
        }
        for (auto * node : pair) {
            opt_for_reorder(&ctx, node->src[0], act, node, mul_mat_algo::DMMV);
            const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(node->src[0]->extra);
            if (!extra || !extra->optimized_feature.is_reordered()) { return nullptr; }
        }
        if (!ggml_sycl_q8_0_siblings_esimd(first->src[0]->data, second->src[0]->data, (const float *) act->data,
                                          (float *) first->data, (float *) second->data, act->ne[0], first->ne[0],
                                          second->ne[0], mode, ctx.stream())) {
            return nullptr;
        }
        ggml_sycl_mv_fuse_trace("q8_esimd", pair, 2, j - i + 1);
        return second;
    }
    return nullptr;
}

// Group adjacent mat-vecs that read the same activation: one quantize and one launch serve
// them all. Returns the number of extra graph nodes consumed, or 0 if it declined.
static int ggml_sycl_mul_mat_multi_mmvq_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_mv_fuse || g_ggml_sycl_prioritize_dmmv) {
        return 0;
    }

    ggml_tensor *        first = cgraph->nodes[node_idx];
    const ggml_tensor *  act   = first->src[1];
    const enum ggml_type wtype = first->src[0]->type;

    if (!ggml_sycl_supports_reorder_mmvq(wtype) || !ggml_sycl_mul_mat_vec_q_multi_reorder_supports_type(wtype)) {
        return 0;
    }
    // for these the unfused path takes the ESIMD dequantize kernel, which is the faster one
    if (g_ggml_sycl_enable_esimd && ggml_sycl_supports_reorder_esimd(wtype) &&
        can_use_dequantize_mul_mat_vec(first->src[0], act, first)) {
        return 0;
    }
    if (act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[1] > MMVQ_MAX_BATCH_SIZE || act->ne[0] % (int64_t) ggml_blck_size(wtype) != 0) {
        return 0;
    }

    ggml_tensor * group[GGML_SYCL_MMVQ_MULTI_MAX];
    int           count = 0;
    int           last  = node_idx;

    for (int j = node_idx; j < cgraph->n_nodes && count < GGML_SYCL_MMVQ_MULTI_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch; cannot break a run of siblings
        }
        if (nj->op != GGML_OP_MUL_MAT || nj->src[1] != act) {
            break;
        }
        const ggml_tensor * w = nj->src[0];
        // the fused launch writes nj->data directly, so split weights are out
        if (w->type != wtype || ggml_backend_buffer_is_sycl_split(w->buffer) || !ggml_is_contiguous(w) ||
            w->ne[0] != act->ne[0] || w->ne[2] != 1 || w->ne[3] != 1) {
            break;
        }
        if (nj->type != GGML_TYPE_F32 || !ggml_is_contiguous(nj) || nj->ne[0] != w->ne[1] ||
            nj->ne[1] != act->ne[1] || nj->ne[2] != 1 || nj->ne[3] != 1) {
            break;
        }
        bool indep = true;
        for (int k = 0; k < count && indep; ++k) {
            indep = !ggml_sycl_tensors_overlap(nj, group[k]);
        }
        if (!indep) {
            break;  // the group writes its destinations concurrently
        }
        group[count++] = nj;
        last           = j;
    }

    if (count < 2) {
        ggml_sycl_mv_fuse_trace_miss(cgraph, node_idx);
        return 0;
    }

    // install the reorder (SoA) layout the fused kernel needs, as the unfused mmvq path would
    for (int k = 0; k < count; ++k) {
        opt_for_reorder(&ctx, group[k]->src[0], act, group[k], mul_mat_algo::MMVQ);
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(group[k]->src[0]->extra);
        if (!extra || !extra->optimized_feature.is_reordered()) {
            return 0;
        }
        // for several columns the ESIMD and XMX kernels of the unfused path are the faster ones
        if (act->ne[1] > 1 && (can_use_esimd_ncols(ctx, group[k]->src[0], act, group[k]) || can_use_xmx_batch(ctx.device, group[k]->src[0], act))) {
            return 0;
        }
    }

    scope_op_debug_print scope_dbg_print(__func__, first, /*num_src=*/2, " : fused mat-vec group");

    ggml_sycl_mmvq_multi mats = {};
    mats.n_mats              = count;
    for (int k = 0; k < count; ++k) {
        mats.vx[k]             = group[k]->src[0]->data;
        mats.dst[k]            = (float *) group[k]->data;
        mats.nrows[k]          = (int) group[k]->src[0]->ne[1];
        mats.row_begin[k]      = mats.nrows_total;
        mats.stride_col_dst[k] = (int) group[k]->ne[0];
        mats.nrows_total      += mats.nrows[k];
    }

    const int64_t   ne00             = act->ne[0];
    const int64_t   ne11             = act->ne[1];
    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    // one activation, quantized once and fully consumed into src1_ddq before the GEMV on this
    // in-order queue, so a destination aliasing the dead activation needs no range check
    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
                                             (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    if (!ggml_sycl_mul_mat_vec_q_multi_reorder(wtype, mats, src1_ddq, (int) ne00, (int) ne11,
                                               src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1, stream)) {
        return 0;
    }

    ggml_sycl_mv_fuse_trace("mul_mat", group, count, last - node_idx + 1);
    return last - node_idx;
}

// MUL_MAT_ID counterpart: adjacent expert mat-vecs that share the activation and the id table.
// gate and up MoE mat-vecs over one activation, folded with the GLU that consumes them. The
// sibling batcher cannot help here: ggml_sycl_mul_mat_id_mmvq_fused() declines any group of more
// than one node once the weights are reordered, because only the plain grid stacks weights. This
// runs one sub-group per output column doing both dot products instead, so the gate and up
// intermediates are never written and the GLU never gets a launch of its own.
static bool ggml_sycl_glu_id_why(const char * reason) {
    static const char * env = getenv("GGML_SYCL_GLU_ID_WHY");
    static std::atomic<int> left{ env ? atoi(env) : 0 };
    if (left.fetch_sub(1) > 0) {
        fprintf(stderr, "[GLUID] declined: %s\n", reason);
    }
    return false;
}

static bool ggml_sycl_mul_mat_id_glu_mmvq_fused(ggml_backend_sycl_context & ctx, ggml_tensor * gate,
                                                ggml_tensor * up, ggml_tensor * glu) {
    if (!(g_ggml_sycl_fuse_types & GGML_SYCL_FUSE_MOE_GLU_ID)) {
        return false;
    }

    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];

    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return ggml_sycl_glu_id_why("glu op");
    }
    // the kernel activates src[0] and multiplies by src[1]; a swapped GLU reverses that
    if (ggml_get_op_params_i32(glu, 1)) {
        return ggml_sycl_glu_id_why("swapped");
    }
    if (!ggml_sycl_mul_mat_id_mmvq_shape_ok(wg, src1, ids, gate)) {
        return ggml_sycl_glu_id_why("shape_ok");
    }
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(wg->type)) {
        return ggml_sycl_glu_id_why("type");
    }
    // one set of block offsets and one grid serve both weights
    if (wu->type != wg->type || !ggml_are_same_shape(wu, wg) || !ggml_are_same_stride(wu, wg)) {
        return ggml_sycl_glu_id_why("weight pair");
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(glu, gate) || glu->ne[0] != wg->ne[1]) {
        return ggml_sycl_glu_id_why("glu shape");
    }

    // both slices must already carry the SoA layout the reorder GEMV indexes
    opt_for_reorder_id(&ctx, wg);
    opt_for_reorder_id(&ctx, wu);
    const auto * eg = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    const auto * eu = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    if (!eg || !eg->optimized_feature.is_reordered() || !eu || !eu->optimized_feature.is_reordered()) {
        return ggml_sycl_glu_id_why("not reordered");
    }

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int     n_experts_used = (int) ids->ne[0];
    const int     nrows          = (int) wg->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // reads the f32 activation itself, so the q8_1 quantize below is skipped
    // the IQ4_XS / IQ3_XXS / IQ2_S kernels decline shapes they do not take, then the q8_1 path below runs
    if (g_ggml_sycl_moe_esimd >= 2 && g_ggml_sycl_enable_esimd &&
        (wg->type == GGML_TYPE_IQ3_S || wg->type == GGML_TYPE_IQ4_XS || wg->type == GGML_TYPE_IQ3_XXS ||
         wg->type == GGML_TYPE_IQ2_S || wg->type == GGML_TYPE_Q3_K) &&
        glu_op == GGML_GLU_OP_SWIGLU &&
        wg->nb[2] % 4 == 0) {
        scope_op_debug_print scope_dbg_print(__func__, glu, /*num_src=*/0);
        const bool done = ggml_sycl_mul_mat_vec_q_id_reorder_glu_esimd(
            wg->type, wg->data, wu->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) glu->data, (int) ne10, nrows, n_experts_used, (int) ne12,
            /*expert_weight_stride=*/ wg->nb[2],
            /*dst_row_stride=*/ glu->nb[1],
            /*src1_row_stride=*/ ne11 == 1 ? 0 : src1->nb[1], ids->nb[1], glu->nb[2], src1->nb[2], glu_op, stream);
        if (done || wg->type == GGML_TYPE_IQ3_S) {
            return done;
        }
    }
#endif

    ggml_sycl_pool_alloc<char> src1_q8_alloc(
        ctx.pool(), (size_t) ne11 * ne12 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();
    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>(
        (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12), src1_padded_cols, stream);

    const size_t bytes_per_qrow    = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride   = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    scope_op_debug_print scope_dbg_print(__func__, glu, /*num_src=*/0);
    return ggml_sycl_mul_mat_vec_q_id_reorder_glu(
        wg->type, wg->data, wu->data, src1_ddq, (const int32_t *) ids->data,
        (float *) glu->data, (int) ne10, nrows, n_experts_used, (int) ne12,
        /*expert_weight_stride=*/ wg->nb[2],
        /*dst_row_stride=*/ glu->nb[1],
        src1_row_stride, ids->nb[1], glu->nb[2], src1_token_stride, glu_op, stream);
}

static int ggml_sycl_mul_mat_id_multi_mmvq_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph,
                                                 int node_idx) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_mv_fuse) {
        return 0;
    }

    ggml_tensor *       first = cgraph->nodes[node_idx];
    const ggml_tensor * act   = first->src[1];
    const ggml_tensor * ids   = first->src[2];
    const ggml_tensor * w0    = first->src[0];

    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(w0->type)) {
        return 0;
    }

    ggml_tensor * group[GGML_SYCL_MMVQ_MULTI_MAX];
    int           count = 0;
    int           last  = node_idx;

    for (int j = node_idx; j < cgraph->n_nodes && count < GGML_SYCL_MMVQ_MULTI_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch; cannot break a run of siblings
        }
        if (nj->op != GGML_OP_MUL_MAT_ID || nj->src[1] != act || nj->src[2] != ids) {
            break;
        }
        // one grid, one set of block offsets and one set of destination strides for the group
        const ggml_tensor * w = nj->src[0];
        if (w->type != w0->type || !ggml_are_same_shape(w, w0) || !ggml_are_same_stride(w, w0) ||
            nj->type != first->type || !ggml_are_same_shape(nj, first) || !ggml_are_same_stride(nj, first)) {
            break;
        }
        bool indep = true;
        for (int k = 0; k < count && indep; ++k) {
            indep = !ggml_sycl_tensors_overlap(nj, group[k]);
        }
        if (!indep) {
            break;  // the group writes its destinations concurrently
        }
        group[count++] = nj;
        last           = j;
    }

    if (count < 2) {
        ggml_sycl_mv_fuse_trace_miss(cgraph, node_idx);
        return 0;
    }

    scope_op_debug_print scope_dbg_print(__func__, first, /*num_src=*/3, " : fused mat-vec group");

    if (!ggml_sycl_mul_mat_id_mmvq_fused(ctx, group, count)) {
        return 0;
    }

    ggml_sycl_mv_fuse_trace("mul_mat_id", group, count, last - node_idx + 1);
    return last - node_idx;
}

static int ggml_sycl_mmid_tiled_moe_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int i) {
    static const int tile_batch = ggml_sycl_get_env("GGML_SYCL_MMID_MOE_TILE", 128);
    if (!tile_batch || !g_ggml_sycl_enable_fusion || i + 3 >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * up = graph->nodes[i];
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * glu = nullptr;
    ggml_tensor * down = nullptr;
    int skip = 0;
    if (ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + 3 })) {
        glu = graph->nodes[i + 2];
        gate = glu->src[0];
        up = glu->src[1];
        down = graph->nodes[i + 3];
        if (!((gate == graph->nodes[i] && up == graph->nodes[i + 1]) ||
              (up == graph->nodes[i] && gate == graph->nodes[i + 1]))) {
            return 0;
        }
        skip = 3;
    } else if (i + 4 < graph->n_nodes && ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + 4 })) {
        const auto * gate_view = graph->nodes[i + 1];
        const auto * up_view = graph->nodes[i + 2];
        glu = graph->nodes[i + 3];
        down = graph->nodes[i + 4];
        if (glu->src[0] != gate_view || glu->src[1] != up_view ||
            gate_view->view_src != up || up_view->view_src != up || gate_view->view_offs != 0 ||
            up_view->view_offs != (size_t) glu->ne[0] * sizeof(float) ||
            !ggml_are_same_shape(gate_view, glu) || !ggml_are_same_shape(up_view, glu) ||
            gate_view->nb[1] != up->nb[1] || gate_view->nb[2] != up->nb[2] ||
            up_view->nb[1] != up->nb[1] || up_view->nb[2] != up->nb[2]) {
            return 0;
        }
        skip = 4;
    } else {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1)) {
        return 0;
    }
    // the expert output is never materialized when the reduction it feeds is computed from the GEMM
    ggml_sycl_moe_reduce_match red;
    const bool reduce = ggml_sycl_match_moe_down_reduce(graph, i + skip, red);
    const ggml_tensor * out = reduce ? red.dst : down;
    // The down output is written early and must not overwrite an input needed by a later tile.
    for (const ggml_tensor * input : std::initializer_list<const ggml_tensor *>{ up->src[0], up->src[1], up->src[2], down->src[0],
                                       gate ? gate->src[0] : nullptr, reduce ? red.weights : nullptr }) {
        if (input && (ggml_sycl_tensors_overlap(out, input) || ggml_backend_buffer_is_sycl_split(input->buffer))) {
            return 0;
        }
    }
    for (const ggml_tensor * op : { up, gate, (const ggml_tensor *) down }) {
        if (op && ggml_sycl_fused_dequant_gemm_reorder_ok(op->src[0]->type)) {
            opt_for_reorder_id(&ctx, op->src[0]);
        }
    }
    if (!ggml_sycl_mmid_tiled_moe(ctx, up, gate, glu, down, tile_batch, reduce ? red.dst : nullptr,
                                  reduce ? red.weights : nullptr)) {
        return 0;
    }
    static std::atomic<int> trace_left{ getenv("GGML_SYCL_MMID_MOE_TRACE") ? 12 : 0 };
    if (trace_left.fetch_sub(1) > 0) {
        fprintf(stderr, "[MMID-MOE] fired tokens=%ld tiles_per_batch=%d\n", (long) up->ne[2], tile_batch);
    }
    return skip;
}

static int ggml_backend_sycl_fusion_absorbs(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx);
static int ggml_sycl_li_gather_absorbs(const ggml_cgraph * cgraph, int node_idx);

// GGML_SYCL_F32_SIBLINGS: two one-token f32 mat-vecs that read the same activation, each with the epilogue it
// fuses (sigmoid, softplus * scale) or none, back to back in node order, in one launch (qwen4exp: the router
// and the shared-expert gate, the GDN alpha and beta gates). graph_optimize moves the second one next to the
// first and keeps the activation live until the second output, which the launch writes early.
struct ggml_sycl_f32_mv_run {
    ggml_tensor *       mm    = nullptr;
    ggml_tensor *       out   = nullptr;  // the epilogue's last node, or mm
    const ggml_tensor * bias  = nullptr;
    const ggml_tensor * scale = nullptr;
    int                 epi   = 0;
    int                 last  = -1;
};

static bool ggml_sycl_f32_siblings_on() {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_F32_SIBLINGS", 1) != 0;
    return on && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd;
}

static bool ggml_sycl_f32_mv_run_at(const ggml_cgraph * g, int i, ggml_sycl_f32_mv_run & r, bool any_tokens) {
    ggml_tensor * n = g->nodes[i];
    if (n->op != GGML_OP_MUL_MAT || n->type != GGML_TYPE_F32 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * a = n->src[0];
    const ggml_tensor * x = n->src[1];
    if (!ggml_sycl_mv16_weight_type_ok(a->type) || !ggml_is_contiguous(a) || a->ne[2] != 1 || a->ne[3] != 1 || x->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || a->ne[0] != x->ne[0] || a->ne[0] % 128 != 0 || !ggml_is_contiguous(n) ||
        (!any_tokens && ggml_nrows(x) != 1)) {
        return false;
    }
    ggml_sycl_matvec_epi_match em;
    if (ggml_sycl_match_matvec_epilogue(g, i, em, any_tokens)) {
        r = { em.mm, em.last, em.bias, em.scale, em.epi, em.last_idx };
    } else {
        r = { n, n, nullptr, nullptr, 0, i };
    }
    return true;
}

// the run at i and the run right after it (view nodes in between are skipped) read the same activation
static bool ggml_sycl_f32_siblings_at(const ggml_cgraph * g, int i, ggml_sycl_f32_mv_run & r0, ggml_sycl_f32_mv_run & r1,
                                      bool any_tokens) {
    if (!ggml_sycl_f32_siblings_on() || !ggml_sycl_f32_mv_run_at(g, i, r0, any_tokens)) {
        return false;
    }
    int j = r0.last + 1;
    auto is_view = [](ggml_op op) {
        return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
    };
    while (j < g->n_nodes && is_view(g->nodes[j]->op)) {
        ++j;
    }
    return j < g->n_nodes && ggml_sycl_f32_mv_run_at(g, j, r1, any_tokens) && r1.mm->src[1] == r0.mm->src[1];
}

static bool ggml_sycl_compute_forward(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst);

// Expert rows the down projection left in pool scratch for the hc_post + norm FFN tail to sum itself, keyed
// by the reduction output that is then never written. Lives from the down projection to the tail kernel.
struct ggml_sycl_moe_scratch {
    std::unique_ptr<ggml_sycl_pool_alloc<char>> mem;
    ggml_tensor                                 experts;
    const ggml_tensor *                         weights = nullptr;
};
static std::unordered_map<const ggml_tensor *, ggml_sycl_moe_scratch> g_ggml_sycl_moe_scratch;

// the hc_post + norm FFN tail that reads the reduction output red, if one follows within the window
static bool ggml_sycl_moe_tail_reads(const ggml_cgraph * cgraph, int i, const ggml_tensor * red) {
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 96; ++k) {
        if (cgraph->nodes[k]->op != GGML_OP_SCALE || k + 3 >= cgraph->n_nodes || cgraph->nodes[k + 3]->op != GGML_OP_DSV4_HC_POST) {
            continue;
        }
        ggml_sycl_hc_ffn_tail tail;
        if (ggml_sycl_match_hc_ffn_tail(cgraph, k, tail) && tail.x.reduced == red) {
            return true;
        }
    }
    return false;
}

// GGML_SYCL_MOE_DOWN_REDUCE outside the tiled prefill path: the down projection writes the experts to
// pool scratch (decode: n_expert_used rows), then the weighted reduction writes its output from there -
// or, when an hc_post + norm FFN tail reads that output, the tail sums the scratch rows itself and the
// reduction never launches (GGML_SYCL_MOE_TAIL_SCRATCH)
static bool ggml_sycl_moe_down_reduce_run(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool tail_scratch = ggml_sycl_get_env("GGML_SYCL_MOE_TAIL_SCRATCH", 1) != 0;
    ggml_sycl_moe_reduce_match rm;
    if (!ggml_sycl_match_moe_down_reduce(cgraph, i, rm)) {
        return false;
    }
    ggml_tensor * d = cgraph->nodes[i];
    auto scratch = std::make_unique<ggml_sycl_pool_alloc<char>>(ctx.pool(), ggml_nbytes(d));
    ggml_tensor dc = *d;
    dc.data = scratch->get();
    if (!ggml_sycl_compute_forward(ctx, &dc)) {
        GGML_ABORT("%s: MUL_MAT_ID %s did not run", __func__, d->name);
    }
    if (tail_scratch && dc.nb[1] % 16 == 0 && dc.nb[2] % 16 == 0 && ggml_sycl_moe_tail_reads(cgraph, i, rm.dst)) {
        ggml_sycl_moe_scratch & e = g_ggml_sycl_moe_scratch[rm.dst];
        e.mem     = std::move(scratch);
        e.experts = dc;
        e.weights = rm.weights;
        return true;
    }
    rm.experts = &dc;
    ggml_sycl_op_moe_weighted_reduction(ctx, rm);
    return true;
}

// the fused hc_pre reads the up weight in the reordered Q8_0 layout: reorder it here when the
// plain mat-vec would have, and decline when it would not
static bool ggml_sycl_hc_pre_up_weight_ready(ggml_backend_sycl_context & ctx, const ggml_sycl_dsv4_hc_pre_up_match & match) {
    const ggml_tensor * w = match.up->src[0];
    if (w->view_src || !w->buffer || !ggml_backend_buffer_is_sycl(w->buffer) || ggml_backend_buffer_is_sycl_split(w->buffer)) {
        return false;
    }
    opt_for_reorder(&ctx, w, match.unary, match.up, mul_mat_algo::DMMV);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    return extra && extra->optimized_feature.is_reordered();
}

static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {
    ggml_sycl_kq_mask_graph kq_mask;
    ggml_sycl_kq_mask_graph_begin(*sycl_ctx, cgraph, kq_mask);
    g_ggml_sycl_moe_scratch.clear();  // scratch only ever spans one graph

    ggml_sycl_conv_window_match conv_window;

    const ggml_sycl_gdn_state_gathers gdn_gathers = ggml_sycl_match_gdn_state_gathers(cgraph);

    ggml_sycl_census_graph * census = nullptr;
    if (g_ggml_sycl_census) {
        std::vector<int> absorbed_by(cgraph->n_nodes, -1);
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const int n = ggml_backend_sycl_fusion_absorbs(nullptr, cgraph, j);
            for (int k = 0; k < n; ++k) {
                absorbed_by[j + k] = j;
            }
        }
        census = ggml_sycl_census_begin(*sycl_ctx, cgraph, absorbed_by);
    }
    ggml_sycl_graph_dump * dump = ggml_sycl_graph_dump_begin(*sycl_ctx, cgraph);

    const bool    trace      = ggml_sycl_pipe_trace_on();
    double        trace_t    = trace ? ggml_sycl_pipe_trace_now() : 0.0;
    ggml_tensor * trace_prev = nullptr;
    auto trace_node = [&](ggml_tensor * next) {
        const double t = ggml_sycl_pipe_trace_now();
        if (trace_prev && t - trace_t > 300.0) {
            char d[160];
            snprintf(d, sizeof(d), "%s:%s", ggml_op_desc(trace_prev), trace_prev->name);
            for (char * c = d; *c; ++c) {
                if (*c == ' ') {
                    *c = '_';
                }
            }
            ggml_sycl_pipe_trace_host("NODE", sycl_ctx->device, trace_t, d, ggml_nbytes(trace_prev));
        }
        trace_t    = ggml_sycl_pipe_trace_now();
        trace_prev = next;
    };
    struct trace_last {
        bool on; std::function<void()> f;
        ~trace_last() { if (on) f(); }
    } trace_flush{ trace, [&] { trace_node(nullptr); } };

    ggml_tensor * q8_sibling_pending = nullptr;
    ggml_tensor * indexer_top = nullptr;
    void * indexer_data = nullptr;
    void * indexer_selected_data = nullptr;
    ggml_tensor * indexer_selected = nullptr;
    sycl_ctx->indexer_picked.clear();

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (trace) {
            trace_node(node);
        }
        if (census) {
            ggml_sycl_census_visit(census, i);
        }
        ggml_sycl_graph_dump_visit(dump, i);
        if (node == q8_sibling_pending) {
            q8_sibling_pending = nullptr;
            continue;
        }
        if (node == indexer_top) {
            if (node->data != indexer_data) {
                sycl_ctx->stream()->memcpy(node->data, indexer_data, ggml_nbytes(node));
            }
            indexer_top = nullptr;
            continue;
        }
        if (node == indexer_selected) {
            if (node->data && (node->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_sycl_qsa_mask_absorbs(cgraph, i)) {
                sycl_ctx->stream()->memcpy(node->data, indexer_selected_data, ggml_nbytes(node));
            }
            indexer_selected = nullptr;
            continue;
        }
        if (ggml_sycl_is_view_or_noop(node)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // the nodes of a QSA mask chain whose flash attention reads the selection list itself
        if (ggml_sycl_qsa_mask_absorbs(cgraph, i)) {
            continue;
        }

        if (ggml_sycl_fill_absorbs(cgraph, i, false)) {
            continue;
        }
        if (ggml_sycl_recv_repeat_fusable(cgraph, i)) {
            ggml_sycl_op_recv_repeat(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_SET_ROWS) {
            float initial, value;
            if (ggml_sycl_fill_set_rows(cgraph, node, initial, value)) {
                ggml_sycl_op_set_rows_filled(*sycl_ctx, node, initial, value);
                continue;
            }
        }
        if (node->op == GGML_OP_ADD) {
            ggml_sycl_fill_set_rows_fold fold;
            if (ggml_sycl_fill_set_rows_add(cgraph, node, fold)) {
                ggml_sycl_op_set_rows_filled_add(*sycl_ctx, node, fold);
                continue;
            }
        }

        if (node->op == GGML_OP_LIGHTNING_INDEXER && !indexer_selected &&
            ggml_sycl_indexer_topk_tiled(*sycl_ctx, cgraph, i, indexer_selected)) {
            indexer_top = cgraph->nodes[i + 1];
            indexer_data = node->data ? node->data : indexer_top->data;
            indexer_selected_data = node->data ? (char *) node->data + ggml_nbytes(indexer_top)
                : (char *) indexer_top->data + ggml_sycl_indexer_workspace_size(indexer_top).selected;
            continue;
        }

        if (node->op == GGML_OP_LIGHTNING_INDEXER) {
            float value;
            if (ggml_sycl_constant_input(cgraph, node->src[2], value)) {
                ggml_sycl_op_lightning_indexer(*sycl_ctx, node, &value);
                continue;
            }
        }

        // the MoE down projection whose expert output is never materialized
        if (node->op == GGML_OP_MUL_MAT_ID && ggml_sycl_moe_down_reduce_run(*sycl_ctx, cgraph, i)) {
            continue;
        }

        // the elementwise steps of the QSA selection list, computed at its final cast
        if (ggml_sycl_qsa_live_absorbs(cgraph, i)) {
            continue;
        }
        if (node->op == GGML_OP_CPY && ggml_sycl_qsa_live(*sycl_ctx, cgraph, i)) {
            continue;
        }

        // a q8_0 cache write already done at its Hadamard MUL_MAT
        if (node->op == GGML_OP_SET_ROWS && ggml_sycl_fwht_set_rows_done(cgraph, i)) {
            continue;
        }
        // the QSA indexer key cache writes, each chain computed at its SET_ROWS
        if (ggml_sycl_qsa_kpool_absorbs(cgraph, i)) {
            continue;
        }
        // the MoE reduction and shared-expert add that the hc_post + norm fusion computes itself
        if (ggml_sycl_hc_ffn_tail_absorbs(cgraph, i)) {
            continue;
        }
        if (node->op == GGML_OP_SET_ROWS && ggml_sycl_qsa_kpool(*sycl_ctx, cgraph, i)) {
            continue;
        }

        if (kq_mask.tail) {
            ggml_sycl_kq_mask_graph_at(kq_mask, node);
        }

        // before any ADD fusion can take it: an ADD of the packed mask runs from the bits
        if (node->op == GGML_OP_ADD && kq_mask.readers.size() && ggml_sycl_kq_mask_try_add(*sycl_ctx, node)) {
            continue;
        }

        // the conv window: skip the concat and the tail cont + cpy, run all of it at the ssm_conv
        if (conv_window.concat == nullptr && node->op == GGML_OP_CONCAT &&
            ggml_sycl_match_conv_window(cgraph, i, conv_window)) {
            continue;
        }
        if (conv_window.concat != nullptr) {
            if (std::find(conv_window.cont, conv_window.cont + conv_window.n_slots, node) != conv_window.cont + conv_window.n_slots ||
                std::find(conv_window.cpy, conv_window.cpy + conv_window.n_slots, node) != conv_window.cpy + conv_window.n_slots) {
                continue;
            }
            if (node == conv_window.conv) {
                ggml_sycl_ssm_conv_window(*sycl_ctx, conv_window);
                i           = conv_window.last_idx;
                conv_window = {};
                continue;
            }
        }

        if (node->op == GGML_OP_CONT && ggml_sycl_match_gate_view(cgraph, i) >= 0) {
            continue;
        }
        if (node->op == GGML_OP_UNARY && ggml_sycl_match_gate_view(cgraph, i) >= 0) {
            ggml_sycl_op_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], node->src[0]->src[0]);
            i++;
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int skip = ggml_sycl_mmid_tiled_moe_fused(*sycl_ctx, cgraph, i);
            if (skip) {
                i += skip;
                continue;
            }
        }

        const int nodes_to_skip = ggml_sycl_fuse(*sycl_ctx, cgraph, i);
        if (nodes_to_skip != 0) {
            i += nodes_to_skip;
            continue;
        }

        // flash attention whose dense QSA mask was absorbed: run it off the selection list
        if (node->op == GGML_OP_FLASH_ATTN_EXT && ggml_sycl_qsa_fa_mask(*sycl_ctx, cgraph, i)) {
            continue;
        }

#ifndef NDEBUG
        assert(node->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                assert(node->src[j]->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) ||
                       ggml_backend_sycl_buft_is_reorder(node->src[j]->buffer->buft));
            }
        }
#endif
        // the pooled-key gather the lightning indexer reads through its index (same test as fusion_absorbs)
        if (node->op == GGML_OP_GET_ROWS && ggml_sycl_li_gather_absorbs(cgraph, i)) {
            continue;
        }
        // recurrent-state gather read only by a gated delta net: hand the cache rows to it instead
        if (node->op == GGML_OP_GET_ROWS && !gdn_gathers.empty()) {
            const auto it = gdn_gathers.find(node);
            if (it != gdn_gathers.end()) {
                sycl_ctx->gdn_gather = { it->second, (const float *) node->src[0]->data,
                                         (const int32_t *) node->src[1]->data, (int64_t) (node->src[0]->nb[1] / sizeof(float)) };
                continue;
            }
        }
        // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            if (!ggml_sycl_gdn_qk_norm_now(node) || !ggml_sycl_match_gdn_qk_norm(cgraph, i, &sycl_ctx->gdn_qk_norm)) {
                sycl_ctx->gdn_qk_norm = {};
            }
            ggml_sycl_gated_delta_net_fused_cache fused_state_cpy;
            const int gdn_nodes_to_skip = ggml_sycl_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
            if (gdn_nodes_to_skip > 0) {
                ggml_sycl_op_gated_delta_net_fused_cache(*sycl_ctx, node, fused_state_cpy);
                i += gdn_nodes_to_skip;
                continue;
            }
        }
        // a q/k L2 norm (rms_norm + scale) that its gated delta net does itself
        if (node->op == GGML_OP_RMS_NORM) {
            const int gdn_idx = ggml_sycl_gdn_qk_norm_reader(cgraph, i);
            if (gdn_idx >= 0 && ggml_sycl_gdn_qk_norm_now(cgraph->nodes[gdn_idx])) {
                i++;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            ggml_sycl_norm_gate_match ng;
            if (ggml_sycl_match_rms_norm_gate(cgraph, i, ng)) {
                ggml_sycl_op_rms_norm_gate_fused(*sycl_ctx, ng.rms, ng.mul_w, ng.gate, const_cast<ggml_tensor *>(ng.out));
                i = ng.last_idx;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            if (const int n = ggml_sycl_rms_norm_rope(*sycl_ctx, cgraph, i)) {
                i += n - 1;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
            ggml_sycl_op_rms_norm_fused_add(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_op_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM && ggml_sycl_can_fuse_rms_norm_scale(cgraph, i)) {
            ggml_sycl_op_rms_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_MUL) {
            ggml_sycl_moe_reduce_match moe_match;
            if (ggml_sycl_match_moe_weighted_reduction(cgraph, i, moe_match)) {
                if (!ggml_sycl_moe_reduce_by_down(cgraph, moe_match, i)) {
                    ggml_sycl_op_moe_weighted_reduction(*sycl_ctx, moe_match);
                }
                i += moe_match.node_count - 1;
                continue;
            }
        }

        if (node->op == GGML_OP_MUL &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD }, {})) {
            ggml_sycl_op_mul_add_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        if (node->op == GGML_OP_ADD) {
            const int add_n_skip = ggml_sycl_try_add_n_fusion(*sycl_ctx, cgraph, i);
            if (add_n_skip > 0) {
                i += add_n_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_ADD }, {})) {
            ggml_sycl_op_add_add_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { ggml_get_unary_op(node) })) {
            ggml_sycl_op_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        // ADD(bias) + UNARY + MUL(scale) with both broadcast over dim 0, the form the branch
        // above cannot take; ggml_get_unary_op() asserts, so check the op first.
        if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL },
                               { ggml_get_unary_op(cgraph->nodes[i + 1]) })) {
            ggml_sycl_op_add_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_UNARY && ggml_sycl_can_fuse_unary_mul_bcast(cgraph, i)) {
            ggml_sycl_op_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        // scale -> silu -> up mat-vec -> hc_pre in one launch; it runs here and writes the hc_pre.
        // graph_optimize keeps the scale input allocated until then.
        if (node->op == GGML_OP_SCALE) {
            ggml_sycl_dsv4_hc_pre_up_match hc_match;
            if (ggml_sycl_match_dsv4_hc_pre_up(cgraph, i, hc_match) &&
                ggml_sycl_hc_pre_up_weight_ready(*sycl_ctx, hc_match)) {
                ggml_sycl_op_dsv4_hc_pre_up_fused(*sycl_ctx, hc_match);
                i = hc_match.last;
                continue;
            }
        }

        // The hyper-connection gate is 2*sigmoid(inject/hc) over an (hc, n_tokens) tensor - a
        // few floats per token built by three kernel launches, once per layer. Fold the chain
        // into hc_post, which then reads its input and applies it inline. Tested before the
        // plain scale+unary fusion below: both start at this SCALE, and this one absorbs more.
        if (node->op == GGML_OP_SCALE &&
            ggml_sycl_can_fuse(cgraph, i,
                               { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST },
                               { GGML_UNARY_OP_SIGMOID })) {
            const ggml_tensor * scale1 = cgraph->nodes[i + 2];
            ggml_sycl_dsv4_hc_post_gate gate;
            gate.src = node->src[0];
            memcpy(&gate.s0, (const float *) node->op_params + 0, sizeof(float));
            memcpy(&gate.b0, (const float *) node->op_params + 1, sizeof(float));
            memcpy(&gate.s1, (const float *) scale1->op_params + 0, sizeof(float));
            memcpy(&gate.b1, (const float *) scale1->op_params + 1, sizeof(float));
            // and the grouped RMS norm * gamma of the next hyper-connection mix, when that comes next,
            // computing the FFN output it combines when that tail was absorbed
            if (ggml_sycl_hc_post_norm_at(cgraph, i)) {
                ggml_sycl_hc_ffn_tail tail;
                const bool has_tail = ggml_sycl_match_hc_ffn_tail(cgraph, i, tail);
                // the expert rows the down projection left in scratch: sum them here instead of the reduction
                auto scratch = has_tail && tail.x.reduced ? g_ggml_sycl_moe_scratch.find(tail.x.reduced)
                                                          : g_ggml_sycl_moe_scratch.end();
                if (scratch != g_ggml_sycl_moe_scratch.end()) {
                    tail.x.experts = &scratch->second.experts;
                    tail.x.weights = scratch->second.weights;
                    tail.x.reduced = nullptr;
                }
                const bool ran = ggml_sycl_op_dsv4_hc_post_fused_gate_norm(*sycl_ctx, cgraph->nodes[i + 3], gate, cgraph->nodes[i + 4],
                                                                           cgraph->nodes[i + 5], has_tail ? &tail.x : nullptr);
                if (scratch != g_ggml_sycl_moe_scratch.end()) {
                    g_ggml_sycl_moe_scratch.erase(scratch);  // in-order queue: the pool may hand it out again
                }
                if (ran) {
                    i += 5;
                    continue;
                }
                // the tail's nodes never ran, so nothing else can produce its output
                GGML_ASSERT(!has_tail);
            }
            ggml_sycl_op_dsv4_hc_post_fused_gate(*sycl_ctx, cgraph->nodes[i + 3], gate);
            i += 3;
            continue;
        }

        // ggml_get_unary_op() asserts on a non-unary node, so check the shape before asking
        if (node->op == GGML_OP_SCALE && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY },
                               { ggml_get_unary_op(cgraph->nodes[i + 1]) })) {
            ggml_sycl_op_scale_unary_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        // Batch consecutive independent same-shape F32 L2_NORM siblings (the GDN q/k
        // norms) into one launch; sources are strided views of the fused qkv buffer, so
        // the scan skips the interleaved view nodes instead of breaking on them.
        if (node->op == GGML_OP_L2_NORM) {
            const int l2_batch_skip = ggml_sycl_l2_norm_batch_fused(*sycl_ctx, cgraph, i);
            if (l2_batch_skip > 0) {
                i += l2_batch_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, nullptr, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT) {
            if (const int n = ggml_sycl_fwht_set_rows(*sycl_ctx, cgraph, i)) {
                i += n - 1;
                continue;
            }
        }
        if (node->op == GGML_OP_MUL_MAT) {
            ggml_sycl_f32_mv_run r0, r1;
            if (ggml_sycl_f32_siblings_at(cgraph, i, r0, r1, /*any_tokens=*/false)) {
                scope_op_debug_print scope_dbg_print("ggml_sycl_f32_siblings_fused", r1.out, /*num_src=*/0);
                const ggml_tensor * a0 = r0.mm->src[0];
                const ggml_tensor * a1 = r1.mm->src[0];
                const ggml_sycl_mv16_weight h0 = ggml_sycl_mv16_copy(a0, sycl_ctx->stream());
                const ggml_sycl_mv16_weight h1 = h0.data ? ggml_sycl_mv16_copy(a1, sycl_ctx->stream()) : ggml_sycl_mv16_weight{};
                if (h1.data && ggml_sycl_mv16_mat_vec2_epi_esimd(
                        h0.data, (float *) r0.out->data, a0->ne[1], a0->ne[0], r0.epi,
                        r0.bias ? (const float *) r0.bias->data : nullptr, r0.scale ? (const float *) r0.scale->data : nullptr,
                        h1.data, (float *) r1.out->data, a1->ne[1], a1->ne[0], r1.epi,
                        r1.bias ? (const float *) r1.bias->data : nullptr, r1.scale ? (const float *) r1.scale->data : nullptr,
                        h0.type, h1.type, (const float *) r0.mm->src[1]->data, a0->ne[0], sycl_ctx->stream())) {
                    i = r1.last;
                    continue;
                }
                if (a0->type == GGML_TYPE_F32 && a1->type == GGML_TYPE_F32 && ggml_sycl_f32_mat_vec2_epi_esimd(
                        (const float *) a0->data, (float *) r0.out->data, a0->ne[1], a0->ne[0], r0.epi,
                        r0.bias ? (const float *) r0.bias->data : nullptr, r0.scale ? (const float *) r0.scale->data : nullptr,
                        (const float *) a1->data, (float *) r1.out->data, a1->ne[1], a1->ne[0], r1.epi,
                        r1.bias ? (const float *) r1.bias->data : nullptr, r1.scale ? (const float *) r1.scale->data : nullptr,
                        (const float *) r0.mm->src[1]->data, a0->ne[0], sycl_ctx->stream())) {
                    i = r1.last;
                    continue;
                }
            }
        }
        if (node->op == GGML_OP_MUL_MAT) {
            ggml_sycl_matvec_epi_match em;
            if (ggml_sycl_match_matvec_epilogue(cgraph, i, em, /*any_tokens=*/false)) {
                scope_op_debug_print scope_dbg_print("ggml_sycl_matvec_epi_fused", em.last, /*num_src=*/0);
                const ggml_tensor * a = em.mm->src[0];
                const ggml_sycl_mv16_weight h = ggml_sycl_mv16_copy(a, sycl_ctx->stream());
                if (h.data && ggml_sycl_mv16_mat_vec_epi_esimd(h.data, h.type, (const float *) em.mm->src[1]->data,
                                                               (float *) em.last->data, a->ne[1], a->ne[0], a->ne[0], em.epi,
                                                               em.bias ? (const float *) em.bias->data : nullptr,
                                                               em.scale ? (const float *) em.scale->data : nullptr,
                                                               sycl_ctx->stream())) {
                    i = em.last_idx;
                    continue;
                }
                if (a->type == GGML_TYPE_F32 && ggml_sycl_f32_mat_vec_epi_esimd((const float *) a->data, (const float *) em.mm->src[1]->data,
                                                    (float *) em.last->data, a->ne[1], a->ne[0], a->ne[0], em.epi,
                                                    em.bias ? (const float *) em.bias->data : nullptr,
                                                    em.scale ? (const float *) em.scale->data : nullptr,
                                                    sycl_ctx->stream())) {
                    i = em.last_idx;
                    continue;
                }
            }
        }
        if (node->op == GGML_OP_MUL_MAT && ggml_sycl_mul_mat_glu_fused(*sycl_ctx, cgraph, i)) {
            i += 2;
            continue;
        }

        // gate + up + GLU for the MoE experts: the views between them are metadata, so match the
        // span rather than requiring consecutive indices
        // gate and up are siblings, not a chain, so ggml_can_fuse() cannot express this: the
        // subgraph form with the GLU as the only materialised output is the matcher for it
        if (node->op == GGML_OP_MUL_MAT_ID && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
            ggml_can_fuse_subgraph(cgraph, i,
                                   { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU },
                                   { i + 2 })) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = cgraph->nodes[i];
            ggml_tensor * up   = cgraph->nodes[i + 1];
            if (glu->src[0] == up && glu->src[1] == gate) {
                std::swap(gate, up);
            }
            if (glu->src[0] == gate && glu->src[1] == up &&
                ggml_sycl_mul_mat_id_glu_mmvq_fused(*sycl_ctx, gate, up, glu)) {
                i += 2;
                continue;
            }
        }

        if (node->op == GGML_OP_MUL_MAT) {
            if (const int skip = ggml_sycl_mv_siblings_fused(*sycl_ctx, cgraph, i)) {
                i += skip;
                continue;
            }
        }
        if (node->op == GGML_OP_MUL_MAT && ggml_sycl_q8_f32_rows_fused(*sycl_ctx, cgraph, i)) {
            i++;
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && !q8_sibling_pending) {
            q8_sibling_pending = ggml_sycl_q8_sibling_fused(*sycl_ctx, cgraph, i);
            if (q8_sibling_pending) { continue; }
        }

        // after the GLU fusion above: that one also absorbs the GLU, so it wins when both match
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            const int mv_skip = node->op == GGML_OP_MUL_MAT
                                    ? ggml_sycl_mul_mat_multi_mmvq_fused(*sycl_ctx, cgraph, i)
                                    : ggml_sycl_mul_mat_id_multi_mmvq_fused(*sycl_ctx, cgraph, i);
            if (mv_skip > 0) {
                i += mv_skip;
                continue;
            }
        }

        bool ok = ggml_sycl_compute_forward(*sycl_ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }
    ggml_sycl_kq_mask_graph_end(kq_mask);
    if (census) {
        ggml_sycl_census_end(census);
    }
    ggml_sycl_graph_dump_end(dump);
}

#ifdef GGML_SYCL_GRAPH
// SYCL async memory allocation extensions are available but lead to a hang when reordering
// is needed (see https://github.com/intel/llvm/pull/21170)
// TODO: Remove this when the intel.Dockerfile ONEAPI_VERSION is updated to include the fix
static bool graph_needs_reorder(ggml_backend_sycl_context * ctx, const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_sycl_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!should_reorder_tensor(*ctx, node)) {
            continue;
        }

        const ggml_tensor * src0 = node->src[0];
        // a view of expert slices is reordered through the weight it views (opt_for_reorder_id)
        if (src0 != nullptr && src0->extra == nullptr && src0->view_src != nullptr && node->op == GGML_OP_MUL_MAT_ID) {
            src0 = ggml_sycl_moe_slice_root(src0);
        }
        const ggml_tensor_extra_gpu * extra = src0 != nullptr
            ? static_cast<const ggml_tensor_extra_gpu *>(src0->extra)
            : nullptr;
        if (extra != nullptr && !extra->optimized_feature.is_reordered()) {
            GGML_LOG_DEBUG("%s: disabling SYCL graphs due to needing reorder\n", __func__);
            return true;
        }
    }

    return false;
}

static const void * ggml_sycl_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_sycl_graph_update_required(ggml_sycl_graph * graph, ggml_cgraph * cgraph) {
    bool res = false;

    if (cgraph->uid != 0 && cgraph->uid == graph->uid) {
        GGML_SYCL_DEBUG("[SYCL-GRAPH] graph id %" PRIu64 " reused\n", cgraph->uid);
        GGML_ASSERT((int) graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// Match the oneDNN paths in ggml_sycl_mul_mat() and ggml_sycl_op_mul_mat_sycl().
static bool mul_mat_uses_onednn(ggml_backend_sycl_context * ctx, ggml_tensor * dst) {
#if GGML_SYCL_DNNL && !defined(GGML_SYCL_GRAPH_DNNL_SUPPORTED)
    if (!g_ggml_sycl_enable_dnn || !ggml_sycl_dnnl_has_optimized_gemm(ctx->device)) {
        return false;
    }

    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    if (!ggml_backend_buffer_is_sycl_split(src0->buffer) && src0->type == GGML_TYPE_F16) {
        if (ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
            return !(src0->ne[3] == 1 && src1->ne[3] == 1);
        }
        if (!ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
            return false;
        }
        if (!ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
            return true;
        }
    }

    if (can_use_dequantize_mul_mat_vec(src0, src1, dst) || can_use_mul_mat_vec_q(ctx->device, src0, src1, dst) ||
        can_use_mul_mat_q(src0, src1, dst)) {
        return false;
    }

#if defined(GGML_SYCL_HAS_BF16)
    if (src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0)) {
        return true;
    }
#endif
#ifdef GGML_SYCL_F16
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && ggml_sycl_src1_f16_ok(dst) &&
        ggml_is_contiguous(src0) && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        return true;
    }
#endif
    return src0->ne[1] * src1->ne[1] * src0->ne[0] >= GGML_SYCL_SK_MAX_MNK;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
#endif
}

// One line per node that makes a cgraph ineligible for graph replay. Replay is worth far more than
// these nodes cost - 12 oneMKL GEMM calls per token measured at 0.038 ms, against ~20 ms/token of
// host-side dispatch overhead that replay would remove - so naming them precisely is the point.
static void log_graph_blocker(const ggml_tensor * node, const char * kind, const char * why) {
    const ggml_tensor * s0 = node->src[0];
    const ggml_tensor * s1 = node->src[1];
    auto bufname = [](const ggml_tensor * t) {
        return (t && t->buffer) ? ggml_backend_buffer_name(t->buffer) : "<none>";
    };
    // Every locality rejection so far reports buf=<none>, i.e. node->buffer == nullptr, on nodes that
    // passed the view/noop skip and carry GGML_TENSOR_FLAG_COMPUTE. A node that executes must have
    // storage, so print what it does have: the data pointer, whether it is a view, and its flags.
    GGML_LOG_DEBUG("[GRAPH-BLOCKER-X] name='%s' op=%s data=%p view_src=%s%s flags=0x%x\n",
                   node->name, ggml_op_name(node->op), (void *) node->data,
                   node->view_src ? node->view_src->name : "<null>",
                   node->view_src ? (node->view_src->buffer ? "" : " (view_src has no buffer)") : "",
                   (unsigned) node->flags);
    GGML_LOG_DEBUG("[GRAPH-BLOCKER] %-14s name='%s' %s%s%s buf=%s"
                   " src0[%s %ld,%ld,%ld,%ld buf=%s] src1[%s %ld,%ld,%ld,%ld buf=%s]\n",
                   ggml_op_name(node->op), node->name, kind,
                   why ? " why=" : "", why ? why : "", bufname(node),
                   s0 ? ggml_type_name(s0->type) : "-",
                   s0 ? (long) s0->ne[0] : 0, s0 ? (long) s0->ne[1] : 0,
                   s0 ? (long) s0->ne[2] : 0, s0 ? (long) s0->ne[3] : 0, bufname(s0),
                   s1 ? ggml_type_name(s1->type) : "-",
                   s1 ? (long) s1->ne[0] : 0, s1 ? (long) s1->ne[1] : 0,
                   s1 ? (long) s1->ne[2] : 0, s1 ? (long) s1->ne[3] : 0, bufname(s1));
}

// Reports if ggml_sycl_mul_mat_id() runs this node entirely on device. The fallback path
// copies ids to the host and waits on the queue, which a graph recording cannot do.
// Conservative about the reorder decision: it is made lazily by opt_for_reorder_id(), so a
// type the reorder variant cannot take is rejected even before the weights are reordered.
static bool mul_mat_id_runs_on_device(ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return false;
    }
    if (ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return false;
    }
    if (!ggml_sycl_mul_mat_id_mmvq_shape_ok(src0, src1, ids, dst)) {
        if (!(g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_DEVICE) ||
            (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_VERIFY_DST) ||
            !g_ggml_sycl_grouped_gemm || src1->ne[2] == 1 || !ggml_is_contiguous(src0) ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->nb[1] != sizeof(float) * src1->ne[0] || dst->nb[1] != sizeof(float) * dst->ne[0] ||
            ids->ne[0] <= 0 || ids->ne[1] <= 0 || ids->ne[1] > INT32_MAX / ids->ne[0]) {
            return false;
        }
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool reordered = extra && extra->optimized_feature.is_reordered();
        return ggml_sycl_grouped_dequant_gemm_dev_ok(src0->type, src0->ne[1], src1->ne[0],
                                                     ids->ne[0] * ids->ne[1], src0->ne[2], reordered,
                                                     ggml_sycl_src1_prec(dst), ctx.stream());
    }
    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type)) {
        return false;
    }
    // only a type opt_for_reorder_id() actually reorders can end up on the reorder variant,
    // which covers fewer types than the plain one. ggml_sycl_supports_reorder_mmvq() is the
    // MUL_MAT list and is wider, so it is the wrong question to ask here.
    return !ggml_sycl_mul_mat_id_reorders_type(src0->type) ||
           ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type);
}

// A sycl_ex::command_graph records for one device, so every tensor the node touches must
// live on this backend's device. With the model split over several devices the scheduler
// hands each backend its own cgraph, so those graphs are still recordable one by one.
// Split buffers are not: they dispatch across all devices from a single node.
static bool node_is_device_local(ggml_backend_buffer_type_t device_buft, const ggml_tensor * node) {
    if (node->buffer == nullptr || node->buffer->buft != device_buft) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * src = node->src[j];
        if (src == nullptr || src->buffer == nullptr) {
            continue;
        }
        if (ggml_backend_buffer_is_sycl_split(src->buffer)) {
            return false;
        }
        // host and other backends' buffers are read through their own copies, not recorded
        const bool reorder_buft = ggml_backend_sycl_buft_is_reorder(src->buffer->buft) && src->buffer->buft->device == device_buft->device;
        if (ggml_backend_buffer_is_sycl(src->buffer) && src->buffer->buft != device_buft && !reorder_buft) {
            return false;
        }
    }
    return true;
}

static bool check_graph_compatibility(ggml_backend_sycl_context * ctx, ggml_cgraph * cgraph) {
    // ggml_backend_sycl_buffer_type() takes a global lock, so resolve it once for the scan
    const ggml_backend_buffer_type_t device_buft = ggml_backend_sycl_buffer_type(ctx->device);

    // Scan every node rather than returning at the first blocker: one run then names all of them,
    // which is what makes this actionable. The scan result is cached per cgraph uid by the caller.
    int n_blockers = 0;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        // skip the nodes that ggml_backend_sycl_graph_compute_impl() does not run
        if (ggml_sycl_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // An unallocated node cannot be executed: the compute loop would write through a null
        // data pointer. Every locality rejection observed on this model was exactly this case -
        // 680 nodes with buffer == nullptr, data == (nil), view_src == null, flags == 0x10 - so
        // treating them as blockers rejected the whole cgraph over nodes nothing runs. If that
        // reading is wrong and one of them *is* executed, this crashes on the first token rather
        // than degrading quietly, which is the failure mode we want while establishing it.
        if (node->buffer == nullptr || node->data == nullptr) {
            continue;
        }

        if (!node_is_device_local(device_buft, node)) {
            log_graph_blocker(node, "not device local", nullptr);
            n_blockers++;
            continue;
        }

        const ggml_op node_op      = node->op;
        bool          uses_library = false;

        switch (node_op) {
            default:
                break;
            case GGML_OP_MUL_MAT_ID:
                // the fallback path of ggml_sycl_mul_mat_id() does a blocking host wait on the
                // sycl queue after submitting a memcpy operation, but wait() can't be called on
                // a queue that is recording to a graph. The device-side path does neither.
                if (!mul_mat_id_runs_on_device(*ctx, node)) {
                    log_graph_blocker(node, "MUL_MAT_ID host-wait fallback", nullptr);
                    n_blockers++;
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (ggml_sycl_fattn_sparse_graph_compatible(ctx->device, node)) {
                    break;
                }
                if (ggml_sycl_flash_attn_ext_needs_sync(ctx->device, node)) {
                    log_graph_blocker(node, "attention host-wait path", nullptr);
                    n_blockers++;
                }
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                uses_library = ggml_sycl_flash_attn_ext_uses_onednn(ctx->device, node);
#endif
                break;
            case GGML_OP_MUL_MAT:
                // We cannot use graphs with ggml_sycl_mul_mat() when SYCL async memory allocation extensions are not available,
                // as SYCL malloc / free and host wait calls are not supported when recording to a graph which are all present
                // in reordering.
                if (!g_ggml_sycl_use_async_mem_op) {
                    GGML_LOG_DEBUG(
                        "%s: disabling SYCL graphs due to unsupported node type when using a compiler without the "
                        "oneAPI async memory allocation extension "
                        "%s\n",
                        __func__, ggml_op_name(node_op));
                    return false;
                }
                uses_library = mul_mat_uses_onednn(ctx, node);
                break;
            case GGML_OP_OUT_PROD:
            case GGML_OP_CONV_3D:
            case GGML_OP_SOLVE_TRI:
                // these call oneMKL and wait on the host
                log_graph_blocker(node, "oneMKL host wait", nullptr);
                n_blockers++;
                break;
        }

        if (uses_library) {
            log_graph_blocker(node, "uses unsupported oneDNN", nullptr);
            n_blockers++;
        }
    }
    if (n_blockers > 0) {
        GGML_LOG_DEBUG("%s: disabling SYCL graphs, %d blocking node(s) on device %d\n", __func__, n_blockers,
                       ctx->device);
        return false;
    }
    return true;
}
#endif

static void ggml_sycl_moe_check_consumers(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        // a view reads nothing; the nodes that read it are checked against its owner
        if (ggml_sycl_is_view_or_noop(node)) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (!src || !ggml_sycl_moe_restorable_type(src->type)) {
                continue;
            }
            const ggml_tensor * owner = src;
            while (owner->view_src) {
                owner = owner->view_src;
            }
            if (owner->ne[2] <= 1 || !owner->buffer || !ggml_backend_buffer_is_sycl(owner->buffer)) {
                continue;
            }
            auto * extra = static_cast<ggml_tensor_extra_gpu *>(owner->extra);
            // the matmul reads a view of whole slices in the owner's layout (opt_for_reorder_id)
            if (!extra || (node->op == GGML_OP_MUL_MAT_ID && j == 0 && ggml_sycl_moe_slice_root(src) == owner)) {
                continue;
            }
            extra->optimized_feature.reorder_allowed = false;
            if (!extra->optimized_feature.is_reordered()) {
                continue;
            }
            // A view or another reader needs canonical bytes; do this before graph recording.
            const size_t slice_bytes = owner->nb[2];
            std::vector<uint8_t> canonical(slice_bytes);
            for (int64_t e = 0; e < owner->ne[2]; ++e) {
                const size_t offset = (size_t) e * slice_bytes;
                ggml_sycl_moe_weight_transfer(owner, canonical.data(), offset, slice_bytes, false);
                SYCL_CHECK(CHECK_TRY_ERROR(ctx.stream()->memcpy((char *) owner->data + offset, canonical.data(), slice_bytes).wait()));
            }
            extra->optimized_feature.layout = {};
#ifdef GGML_SYCL_GRAPH
            ctx.sycl_graphs.clear();
#endif
        }
    }
}

static ggml_status ggml_backend_sycl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sycl_ctx = static_cast<ggml_backend_sycl_context *>(backend->context);
    ggml_sycl_upload_join(sycl_ctx->device);
    // walking every node's sources costs ~150 us per call on a 2400-node decode graph; a reused graph (same
    // uid) has the same consumers, and a weight it restored stays canonical, so check each graph once
    static const bool moe_check_cache = ggml_sycl_get_env("GGML_SYCL_MOE_CHECK_CACHE", 1) != 0;
    bool moe_checked = false;
    for (uint64_t uid : sycl_ctx->moe_consumers_checked_uid) {
        moe_checked = moe_checked || (cgraph->uid != 0 && uid == cgraph->uid);
    }
    if (!moe_check_cache || !moe_checked) {
        ggml_sycl_moe_check_consumers(*sycl_ctx, cgraph);
        const int n = (int) (sizeof(sycl_ctx->moe_consumers_checked_uid)/sizeof(sycl_ctx->moe_consumers_checked_uid[0]));
        sycl_ctx->moe_consumers_checked_uid[sycl_ctx->moe_consumers_checked_pos] = cgraph->uid;
        sycl_ctx->moe_consumers_checked_pos = (sycl_ctx->moe_consumers_checked_pos + 1) % n;
    }
    static int trace_seq[GGML_SYCL_MAX_DEVICES] = {};
    const bool trace = ggml_sycl_pipe_trace_on();
    const int  seq   = trace ? trace_seq[sycl_ctx->device]++ : 0;
    char       trace_detail[160];
    if (trace) {
        snprintf(trace_detail, sizeof(trace_detail), "#%d:n=%d:%s..%s", seq, cgraph->n_nodes,
                 cgraph->n_nodes ? cgraph->nodes[0]->name : "", cgraph->n_nodes ? cgraph->nodes[cgraph->n_nodes - 1]->name : "");
        for (char * c = trace_detail; *c; ++c) {
            if (*c == ' ') {
                *c = '_';
            }
        }
        ggml_sycl_pipe_trace_mark(*sycl_ctx->stream(sycl_ctx->device, 0), sycl_ctx->device, "B", seq);
    }
    ggml_sycl_pipe_trace_scope trace_scope("GC", sycl_ctx->device, trace ? trace_detail : "");
    struct trace_end_mark {
        bool on; ggml_backend_sycl_context * ctx; int seq;
        ~trace_end_mark() { if (on) ggml_sycl_pipe_trace_mark(*ctx->stream(ctx->device, 0), ctx->device, "E", seq); }
    } trace_end{ trace, sycl_ctx, seq };

    // set the device on every call: a graph replay does not go through
    // ggml_backend_sycl_graph_compute_impl()
    ggml_sycl_set_main_device(sycl_ctx->device);

    // set the device on every call: a graph replay does not go through
    // ggml_backend_sycl_graph_compute_impl()
    ggml_sycl_set_main_device(sycl_ctx->device);

#ifdef GGML_SYCL_GRAPH
    bool              use_sycl_graph = false;
    ggml_sycl_graph * graph          = nullptr;

    if (g_ggml_sycl_enable_graph) {
        if (!ggml_sycl_info().devices[sycl_ctx->device].graph_support) {
            // the device does not change, so report this once
            if (sycl_ctx->graph_compatible != false) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported graph feature on device\n", __func__);
                GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                sycl_ctx->graph_compatible = false;
            }
        } else {
            graph = sycl_ctx->sycl_graph(ggml_sycl_graph_get_key(cgraph));

            // The nodes of a cgraph do not change while its uid does not, so the compatibility scan
            // runs again only when the uid changes. A uid of 0 means it is not set.
            if (cgraph->uid == 0 || cgraph->uid != graph->compatible_uid) {
                graph->compatible_uid = cgraph->uid;
                graph->compatible     = check_graph_compatibility(sycl_ctx, cgraph);
                graph->needs_reorder  = true;

                if (sycl_ctx->graph_compatible != graph->compatible) {
                    if (graph->compatible) {
                        GGML_LOG_INFO("%s: enabling SYCL graphs\n", __func__);
                    } else {
                        GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                    }
                    sycl_ctx->graph_compatible = graph->compatible;
                }
            }

            // an eager call applies the reorder, so once needs_reorder is confirmed false for this
            // uid it stays false: every weight it names is now reordered, and reorder is one-way.
            if (graph->needs_reorder) {
                graph->needs_reorder = graph_needs_reorder(sycl_ctx, cgraph);
            }
            use_sycl_graph = graph->compatible && !graph->needs_reorder;
        }
    }
    if (use_sycl_graph) {
        const bool properties_changed = ggml_sycl_graph_update_required(graph, cgraph);
        bool replay_graph = false;
        bool sycl_graph_update_required = false;

        graph->stable_calls = properties_changed ? 0 : std::min(graph->stable_calls, g_ggml_sycl_graph_record_threshold - 1) + 1;
        if (!graph->warmup_complete) {
            // Warmup: record only after GGML_SYCL_GRAPH_RECORD_THRESHOLD calls in a row with no property change.
            if (!properties_changed && graph->stable_calls >= g_ggml_sycl_graph_record_threshold) {
                graph->warmup_complete = true;
                replay_graph = true;
                sycl_graph_update_required = true;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup complete\n");
            }
        } else {
            // Post-warmup: replay graph while properties remain stable.
            if (properties_changed) {
                graph->warmup_complete = false;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup reset\n");
            } else {
                replay_graph = true;
                sycl_graph_update_required = graph->exec_graph == nullptr;
            }
        }

        if (replay_graph) {
            if (sycl_graph_update_required) {
                const bool graph_update_support = ggml_sycl_info().devices[sycl_ctx->device].graph_update_support;

                sycl_ex::command_graph model_sycl_graph(*(sycl_ctx->stream()), {sycl_ex::property::graph::assume_buffer_outlives_graph{}});

                model_sycl_graph.begin_recording(*(sycl_ctx->stream()));
                ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
                model_sycl_graph.end_recording();

                if (!graph->exec_graph || !graph_update_support) {
                    auto exec_graph = graph_update_support ? model_sycl_graph.finalize(sycl_ex::property::graph::updatable{}) :
                                                             model_sycl_graph.finalize();
                    graph->exec_graph = std::make_unique<
                        sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                } else {
                    try {
                        graph->exec_graph->update(model_sycl_graph);
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] update success\n");
                    } catch (sycl::exception const & e) {
                        // the executable graph cannot be updated due to violated constraints,
                        // so finalize the recorded graph again
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] Exception when updating graph, %s\n", e.what());
                        auto exec_graph = model_sycl_graph.finalize({sycl_ex::property::graph::updatable{}});
                        graph->exec_graph = std::make_unique<
                            sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                    }
                }
            }

            sycl_ctx->stream()->ext_oneapi_graph(*(graph->exec_graph));
        } else {
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
        }
    } else
#endif
    {
        ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_sycl_event_record(ggml_backend_t backend, ggml_backend_event_t event)
try
{
    ggml_backend_sycl_context *sycl_ctx =
        (ggml_backend_sycl_context *)backend->context;

    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);

    const queue_ptr &stream = sycl_ctx->stream(sycl_ctx->device, 0);
    ggml_sycl_pipe_trace_scope trace_scope("EVREC", sycl_ctx->device);
    ggml_sycl_upload_join(sycl_ctx->device);
    // Record the current state of the queue
    SYCL_CHECK(CHECK_TRY_ERROR(*sycl_event = stream->ext_oneapi_submit_barrier()));
}
catch (sycl::exception const &exc)
{
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    sycl::event* sycl_event = static_cast<sycl::event*>(event->context);

    if (!ggml_backend_is_sycl(backend)) {
        GGML_ABORT("fatal error");
    }
    ggml_sycl_pipe_trace_scope trace_scope("EVWAIT", ((ggml_backend_sycl_context *) backend->context)->device, "",
        ((const ggml_backend_sycl_device_context *) event->device->context)->device);
    ggml_sycl_upload_join(((ggml_backend_sycl_context *) backend->context)->device);

    // Order the queues on the device rather than stalling the host, the SYCL equivalent of
    // cudaStreamWaitEvent. event_record leaves a barrier on the producing queue, so a barrier
    // that takes it as a wait list carries the same dependency without a round trip. The
    // scheduler calls this to keep a split from overwriting an input the backend is still
    // reading, and every such overwrite is enqueued on this same in-order queue, so the
    // dependency holds. A wait list may only name events from the queue's own context, so a
    // producer elsewhere still has to be waited out on the host.
    if (g_ggml_sycl_device_event_wait) {
        ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
        const queue_ptr &           stream   = sycl_ctx->stream(sycl_ctx->device, 0);
        const ggml_backend_sycl_device_context * ev_dev =
            (const ggml_backend_sycl_device_context *) event->device->context;
        if (sycl_ctx->stream(ev_dev->device, 0)->get_context() == stream->get_context()) {
            SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier({ *sycl_event })));
            return;
        }
    }

    SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
} catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

// report the copies that a fusion reads through, so ggml-alloc never reserves their dst.
// every predicate here is purely structural, so it holds for every later execution
// GET_ROWS of q8_0 rows read only as the K of a lightning indexer (the qwen4exp pooled keys, [128, n_pool] f32,
// 48 MiB per card at -np 3 -c 393216): the indexer reads the rows through the index, so the GET_ROWS is never
// computed and gets no buffer. Its rows and index must stay unwritten until the indexer reads them.
static int ggml_sycl_li_gather_absorbs(const ggml_cgraph * cgraph, int node_idx) {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_LI_GATHER", 1) != 0;
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    if (!on || !g_ggml_sycl_enable_fusion || g_ggml_sycl_lightning_indexer <= 0 || gr->op != GGML_OP_GET_ROWS ||
        gr->src[0]->type != GGML_TYPE_Q8_0 || (gr->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT))) {
        return 0;
    }
    int li = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        // views of the gathered tensor are fine; any other reader of it means it has to exist
        const bool chain = (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE) && n->view_src == gr;
        for (int s = 0; s < GGML_MAX_SRC && !chain; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src || (src != gr && src->view_src != gr)) {
                continue;
            }
            if (n->op != GGML_OP_LIGHTNING_INDEXER || s != 1 || li >= 0 || ggml_sycl_li_k_gather(src) != gr) {
                return 0;
            }
            li = j;
        }
    }
    if (li < 0 || ggml_sycl_written_between(cgraph, gr->src[0], node_idx, li) ||
        ggml_sycl_written_between(cgraph, gr->src[1], node_idx, li)) {
        return 0;
    }
    return 1;
}

static int ggml_backend_sycl_fusion_absorbs(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    GGML_UNUSED(backend);
    // a RECV expanded straight into the REPEAT after it
    if (ggml_sycl_recv_repeat_fusable(cgraph, node_idx)) {
        return 1;
    }
    // the pooled-key gather, which the lightning indexer reads through its index instead
    if (ggml_sycl_li_gather_absorbs(cgraph, node_idx)) {
        return 1;
    }
    if (ggml_sycl_fill_absorbs(cgraph, node_idx, true)) {
        return 1;
    }
    if (ggml_sycl_indexer_compact_on()) {
        ggml_tensor * view = nullptr;
        ggml_tensor * selected = nullptr;
        const auto * node = cgraph->nodes[node_idx];
        if (node->op == GGML_OP_LIGHTNING_INDEXER && ggml_sycl_match_indexer_topk(cgraph, node_idx, view, selected)) {
            return 1;
        }
        if (node->op == GGML_OP_RESHAPE && node->view_src && node->view_src->op == GGML_OP_LIGHTNING_INDEXER) {
            for (int i = 0; i < node_idx; ++i) {
                if (cgraph->nodes[i] == node->view_src && ggml_sycl_match_indexer_topk(cgraph, i, view, selected) && view == node) {
                    return 1;
                }
            }
        }
    }
    if (cgraph->nodes[node_idx]->op == GGML_OP_CONT && ggml_sycl_match_gate_view(cgraph, node_idx) >= 0) {
        return 1;
    }
    // the QSA mask chain, which flash attention reads from the selection list instead
    if (const int n = ggml_sycl_qsa_mask_absorbs(cgraph, node_idx)) {
        return n;
    }
    // the elementwise steps of the QSA selection list, computed at its final cast
    if (const int n = ggml_sycl_qsa_live_absorbs(cgraph, node_idx)) {
        return n;
    }
    // the QSA indexer key cache writes, each chain computed at its SET_ROWS
    if (const int n = ggml_sycl_qsa_kpool_absorbs(cgraph, node_idx)) {
        return n;
    }
    // the conv window: concat, tail conts, ssm_conv and bias add, which the window kernel never writes
    if (ggml_sycl_conv_window_absorbs(cgraph, node_idx)) {
        return 1;
    }
    // the MoE reduction and shared-expert add that the hc_post + norm fusion computes itself
    if (const int n = ggml_sycl_hc_ffn_tail_absorbs(cgraph, node_idx)) {
        return n;
    }
    // the MoE weighted reduction's mul, views and inner adds, which its fused kernel never writes
    if (const int n = ggml_sycl_moe_reduce_absorbs(cgraph, node_idx)) {
        return n;
    }
    // the MoE down projection, whose expert output the reduction is computed without
    if (const int n = ggml_sycl_moe_down_reduce_absorbs(cgraph, node_idx)) {
        return n;
    }
    // both of these run at the node they absorb and write the next one, reading the absorbed
    // node's own input; marking it absorbed keeps that input live and reserves no dst for it
    if (ggml_sycl_can_fuse_unary_mul_bcast(cgraph, node_idx)) {
        return 1;
    }
    if (ggml_sycl_can_fuse_rms_norm_scale(cgraph, node_idx)) {
        return 1;
    }
    return 0;
}

// node j can move right behind node i only if no node in between computes or writes any of its sources
// (a computed weight as much as the activation)
static bool ggml_sycl_can_hoist(const ggml_cgraph * cgraph, int i, int j) {
    const ggml_tensor * moved = cgraph->nodes[j];
    for (int s = 0; s < GGML_MAX_SRC && moved->src[s]; ++s) {
        if (ggml_sycl_written_between(cgraph, moved->src[s], i, j)) {
            return false;
        }
        for (int n = i + 1; n < j; ++n) {
            if (cgraph->nodes[n] == moved->src[s]) {
                return false;
            }
        }
    }
    return true;
}

// The MoE reduction reads the mul's operands at the node where the add chain ends, so those
// tensors have to outlive their last use as the graph sees it. Without this ggml-alloc is free
// to hand their memory to something in between and the fusion would read its own output.
// Move the next Q8_0 mat-vec that reads the same activation right behind the first one, so the sibling
// kernel can run both at once and ggml-alloc gives the second output its buffer at that point.
// Only the order changes: the moved node reads a weight and an activation that is already computed.
static void ggml_sycl_hoist_q8_siblings(ggml_cgraph * cgraph) {
    static const int mode = ggml_sycl_get_env("GGML_SYCL_Q8_0_SIBLINGS", 1);
    if (!mode || !g_ggml_sycl_enable_fusion) {
        return;
    }
    auto feeds_glu = [&](int idx) {
        for (int n = idx + 1; n < cgraph->n_nodes; ++n) {
            const ggml_tensor * c = cgraph->nodes[n];
            if (c->op == GGML_OP_GLU && (c->src[0] == cgraph->nodes[idx] || c->src[1] == cgraph->nodes[idx])) {
                return true;
            }
        }
        return false;
    };
    auto q8_mv = [](const ggml_tensor * n, const ggml_tensor * act) {
        return n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && n->src[1] == act &&
               n->type == GGML_TYPE_F32 && n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 &&
               n->src[0]->ne[0] >= 2048 && n->src[0]->ne[0] < 4096; // the rows the sibling kernel takes
    };
    for (int i = 0; i < cgraph->n_nodes - 1; ++i) {
        const ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || a->src[1]->type != GGML_TYPE_F32 || !q8_mv(a, a->src[1]) || q8_mv(cgraph->nodes[i + 1], a->src[1])) {
            continue;
        }
        const ggml_tensor * act = a->src[1];
        int j = -1;
        for (int n = i + 1; n < cgraph->n_nodes && n <= i + 96; ++n) {
            if (q8_mv(cgraph->nodes[n], act)) {
                j = n;
                break;
            }
        }
        if (j < 0 || !ggml_sycl_can_hoist(cgraph, i, j) || feeds_glu(i) || feeds_glu(j)) {
            continue;
        }
        std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
        ++i;
    }
}

// Move the later mat-vec siblings ggml_sycl_mv_siblings_fused takes right behind the first one. Done for every batch
// size, so the node order (which ggml-alloc matches by index) does not depend on it; only the order changes, and a
// moved node reads only the activation, computed before the first sibling, and a weight.
static void ggml_sycl_hoist_mv_siblings(ggml_cgraph * cgraph) {
    if (!ggml_sycl_mv_siblings_on()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes - 1; ++i) {
        const ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || !ggml_sycl_mv_sibling_eligible(cgraph, i, a->src[1])) {
            continue;
        }
        const ggml_tensor * act = a->src[1];
        int  cand[GGML_SYCL_MV_SIBLINGS_MAX];
        int  n_cand = 0;
        bool bf16   = a->src[0]->type == GGML_TYPE_BF16;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 96 && n_cand < GGML_SYCL_MV_SIBLINGS_MAX - 1; ++j) {
            if (ggml_sycl_mv_sibling_eligible(cgraph, j, act) && ggml_sycl_can_hoist(cgraph, i, j)) {
                cand[n_cand++] = j;
                bf16 = bf16 || cgraph->nodes[j]->src[0]->type == GGML_TYPE_BF16;
            }
        }
        if (n_cand < 1 || (n_cand < 2 && !bf16)) {
            continue;  // what the fused launch would not take; the q8_0 pair hoist handles pairs
        }
        int last = i;
        for (int c = 0; c < n_cand; ++c) {
            const int j = cand[c];  // positions after last are not shifted by rotating earlier ones up
            std::rotate(cgraph->nodes + last + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++last;
        }
        i = last;
    }
}

// Move a small f32 mat-vec (at most 8 rows) right behind the Q8_0 mat-vec with K >= 4096 that reads the same
// activation, so both run in one launch (ggml_sycl_q8_f32_rows_fused). Only the order changes.
static void ggml_sycl_hoist_q8_f32_rows(ggml_cgraph * cgraph) {
    static const int on = ggml_sycl_get_env("GGML_SYCL_Q8_0_F32_ROWS", 1);
    if (!on || !g_ggml_sycl_enable_fusion) {
        return;
    }
    auto f32_rows = [](const ggml_tensor * n, const ggml_tensor * act) {
        return n->op == GGML_OP_MUL_MAT && n->src[1] == act && ggml_sycl_mv16_weight_type_ok(n->src[0]->type) && n->type == GGML_TYPE_F32 &&
               n->src[0]->ne[1] <= 8 && n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 && n->src[0]->ne[0] == act->ne[0];
    };
    for (int i = 0; i < cgraph->n_nodes - 1; ++i) {
        const ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || a->src[0]->type != GGML_TYPE_Q8_0 || a->src[0]->ne[0] < 4096 ||
            a->src[1]->type != GGML_TYPE_F32 || f32_rows(cgraph->nodes[i + 1], a->src[1])) {
            continue;
        }
        const ggml_tensor * act = a->src[1];
        int j = -1;
        for (int n = i + 1; n < cgraph->n_nodes && n <= i + 64; ++n) {
            if (f32_rows(cgraph->nodes[n], act)) {
                j = n;
                break;
            }
        }
        if (j < 0 || !ggml_sycl_can_hoist(cgraph, i, j)) {
            continue;
        }
        std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
        ++i;
    }
}

// Move an f32 mat-vec run (the mat-vec and its fused epilogue) right in front of an earlier f32 mat-vec run
// that reads the same activation, so ggml_sycl_f32_siblings_at finds them back to back. In front, not behind:
// the first run's consumers (the router's top-k) stay right after it. Only the order changes.
static void ggml_sycl_hoist_f32_siblings(ggml_cgraph * cgraph) {
    if (!ggml_sycl_f32_siblings_on()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes - 1; ++i) {
        ggml_sycl_f32_mv_run a, b;
        if (!ggml_sycl_f32_mv_run_at(cgraph, i, a, /*any_tokens=*/true) ||
            ggml_sycl_f32_siblings_at(cgraph, i, a, b, /*any_tokens=*/true)) {
            continue;
        }
        const ggml_tensor * act = a.mm->src[1];
        int j = -1;
        for (int n = a.last + 1; n < cgraph->n_nodes && n <= a.last + 64; ++n) {
            if (ggml_sycl_f32_mv_run_at(cgraph, n, b, /*any_tokens=*/true) && b.mm->src[1] == act) {
                j = n;
                break;
            }
        }
        if (j < 0) {
            continue;
        }
        // the run's sources must exist before i and stay unwritten until j; sources inside the run move with it
        bool ok = true;
        for (int k = j; k <= b.last && ok; ++k) {
            const ggml_tensor * moved = cgraph->nodes[k];
            for (int s = 0; s < GGML_MAX_SRC && moved->src[s] && ok; ++s) {
                const ggml_tensor * src = moved->src[s];
                bool in_run = false;
                for (int q = j; q < k; ++q) {
                    in_run = in_run || cgraph->nodes[q] == src || cgraph->nodes[q] == src->view_src;
                }
                if (in_run) {
                    continue;
                }
                if (ggml_sycl_written_between(cgraph, src, i - 1, j)) {
                    ok = false;
                }
                for (int q = i; q < j && ok; ++q) {
                    ok = cgraph->nodes[q] != src && cgraph->nodes[q] != src->view_src;
                }
            }
        }
        if (!ok) {
            continue;
        }
        std::rotate(cgraph->nodes + i, cgraph->nodes + j, cgraph->nodes + b.last + 1);
        i += b.last - j + 1 + a.last - i;  // past both runs
    }
}

static void ggml_backend_sycl_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                                             ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(backend);
    ggml_sycl_hoist_q8_siblings(cgraph);
    ggml_sycl_hoist_q8_f32_rows(cgraph);
    ggml_sycl_hoist_f32_siblings(cgraph);
    ggml_sycl_hoist_mv_siblings(cgraph);
    // the norm + rope fusion that continues through the rotation (and the cache write) reads the norm's input
    // at the norm and writes the span's last node, which ggml-alloc must not place over that input
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * x    = nullptr;
        const ggml_tensor * last = nullptr;
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            const int n = ggml_sycl_rms_norm_rope_span(cgraph, i, &x, &last);
            if (n > 3) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x->view_src ? x->view_src : x),
                                      const_cast<ggml_tensor *>(last));
                i += n - 1;
            }
        }
    }
    // the f32 sibling launch writes the second output at the first mat-vec: the activation must outlive it
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_f32_mv_run r0, r1;
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && ggml_sycl_f32_siblings_at(cgraph, i, r0, r1, /*any_tokens=*/true)) {
            ggml_tensor * act = r0.mm->src[1];
            params->add_alloc_dep(params->user_data, act->view_src ? act->view_src : act, r1.out);
            i = r1.last;
        }
    }
    // The skipped copy input must survive until the fused multiply.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_CONT) {
            continue;
        }
        const int unary_idx = ggml_sycl_match_gate_view(cgraph, i);
        if (unary_idx >= 0) {
            ggml_tensor * x = cgraph->nodes[i]->src[0];
            params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, cgraph->nodes[unary_idx + 1]);
        }
    }
    // before ggml-alloc sizes anything: a compact KQ mask is only allowed when every reader is taught
    ggml_sycl_kq_mask_compact_check(cgraph);
    // the tail of a packed KQ mask is lent as scratch for the whole split, so the mask must stay
    // allocated to the end of it; see kq-mask-bits.hpp
    if (cgraph->n_nodes > 0) {
        if (ggml_tensor * mask = ggml_sycl_kq_mask_read_by(cgraph)) {
            params->add_alloc_dep(params->user_data, mask, cgraph->nodes[cgraph->n_nodes - 1]);
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL) {
            continue;
        }
        ggml_sycl_moe_reduce_match match;
        if (!ggml_sycl_match_moe_weighted_reduction(cgraph, i, match)) {
            continue;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
        i += match.node_count - 1;
    }
    // the fused hc_pre reads the scale input at the scale node but writes the hc_pre output, so
    // the input must stay allocated until the hc_pre or that output could take its memory.
    // Added for any token count, so that the topology does not change with the ubatch size.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_dsv4_hc_pre_up_match match;
        if (cgraph->nodes[i]->op == GGML_OP_SCALE && ggml_sycl_match_dsv4_hc_pre_up(cgraph, i, match, /*any_tokens=*/true)) {
            params->add_alloc_dep(params->user_data, match.scale->src[0], match.dst);
        }
    }
    // the fused hc_post + norm reads x, the residual and the gate input while it writes the norm's output
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        ggml_tensor * const * n = cgraph->nodes + i;
        if (n[0]->op == GGML_OP_SCALE && n[1]->op == GGML_OP_UNARY && n[2]->op == GGML_OP_SCALE &&
            n[3]->op == GGML_OP_DSV4_HC_POST && n[4]->op == GGML_OP_RMS_NORM && n[5]->op == GGML_OP_MUL &&
            ggml_sycl_dsv4_hc_post_norm_ok(n[3], n[4], n[5])) {
            for (ggml_tensor * t : { n[3]->src[0], n[3]->src[1], n[0]->src[0] }) {
                params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, n[5]);
            }
            // and what the FFN tail it computes in place of x reads
            ggml_sycl_hc_ffn_tail tail;
            if (ggml_sycl_match_hc_ffn_tail(cgraph, i, tail)) {
                for (const ggml_tensor * t : { tail.x.experts, tail.x.weights, tail.x.shexp, tail.x.sgate, tail.x.reduced }) {
                    if (t) {
                        ggml_tensor * b = const_cast<ggml_tensor *>(t->view_src ? t->view_src : t);
                        params->add_alloc_dep(params->user_data, b, n[5]);
                    }
                }
            }
            i += 5;
        }
    }
    // a fused mat-vec epilogue reads the activation at the mat-vec and writes the tail's last node
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_matvec_epi_match em;
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && ggml_sycl_match_matvec_epilogue(cgraph, i, em, /*any_tokens=*/true)) {
            ggml_tensor * x = em.mm->src[1];
            params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, em.last);
            i = em.last_idx;
        }
    }
    // a gated delta net that norms its own q/k reads the raw rows, so they must live until it runs
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_gdn_qk_norm m;
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET && ggml_sycl_match_gdn_qk_norm(cgraph, i, &m)) {
            for (const ggml_tensor * x : { m.q, m.k }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x->view_src ? x->view_src : x), cgraph->nodes[i]);
            }
        }
    }
    // the fused gated norm reads x and the gate input at the norm but writes the final mul
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_norm_gate_match ng;
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && ggml_sycl_match_rms_norm_gate(cgraph, i, ng)) {
            for (const ggml_tensor * t : { ng.rms->src[0], ng.gate->src[0] }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t->view_src ? t->view_src : t),
                                      const_cast<ggml_tensor *>(ng.out));
            }
        }
    }
    // a skipped state gather is read at its gated delta net, so its row ids must live that long.
    // The match does not depend on the token count, so the topology does not change with the ubatch size.
    for (const auto & [gather, gdn] : ggml_sycl_match_gdn_state_gathers(cgraph)) {
        params->add_alloc_dep(params->user_data, gather->src[1], const_cast<ggml_tensor *>(gdn));
    }
    // the fused conv window reads state and x at the ssm_conv, after their last use in the graph (the concat)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_conv_window_match match;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_sycl_match_conv_window(cgraph, i, match)) {
            continue;
        }
        ggml_tensor * until = cgraph->nodes[match.last_idx];
        for (ggml_tensor * src : { match.concat->src[0], match.concat->src[1] }) {
            ggml_tensor * t = src->view_src ? src->view_src : src;
            params->add_alloc_dep(params->user_data, t, until);
        }
        i = match.last_idx;
    }
}

// GGML_BACKEND_SCHED_SEAM_RESPECT_FUSIONS: false when this backend would fuse node_idx - 1 with node_idx,
// so a device boundary between them would cost that fusion. Best effort: the absorbed spans, the gated
// hc_post + norm, rms norm * w (+ rope) and the elementwise pairs; a fusion missing here is cut silently.
// GGML_SCHED_NARROW: a MUL_MAT of this many columns or more takes the GEMM route, which converts its f32
// activation to f16 first [TAG_GGML_PREC]. The narrower routes (mat-vec, XMX batch, MMQ, the fused dequant GEMM)
// stop well below it and read f32
static bool ggml_sycl_mul_mat_reads_src1_f16(const ggml_tensor * node) {
#ifdef GGML_SYCL_F16
    static const int64_t min_cols = ggml_sycl_get_env("GGML_SYCL_NARROW_MIN_COLS", 128);
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    return node->op == GGML_OP_MUL_MAT && node->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
           (ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F16) && ggml_is_contiguous(src0) &&
           ggml_is_contiguous(src1) && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->ne[1] >= min_cols && ggml_prec_get_acc(node) == GGML_PREC_UNDEFINED &&
           ggml_get_op_params_i32(node, 1) != GGML_HINT_SRC0_IS_HADAMARD && ggml_sycl_src1_f16_ok(node) &&
           !(src0->buffer && ggml_backend_buffer_is_sycl_split(src0->buffer));
#else
    GGML_UNUSED(node);
    return false;
#endif
}

static ggml_type ggml_backend_sycl_src_read_type(ggml_backend_t backend, const ggml_tensor * node, int j) {
    GGML_UNUSED(backend);
    static const bool on = ggml_sycl_get_env("GGML_SYCL_NARROW", 1) != 0;
    if (on && j == 1 && ggml_sycl_mul_mat_reads_src1_f16(node)) {
        return GGML_TYPE_F16;
    }
    return node->src[j]->type;
}

// A node may be stored narrower only where every kernel that can write it knows. Decided by structure, since
// graph_optimize reorders the split later:
// - a gated MUL, x * sigmoid or silu of a gate (the gated norm's output, the attention output gate), is written by
//   the fused gated norm, the UNARY + MUL and gate-view fusions or bin_bcast, and all of them store f16. A MUL right
//   after a norm (norm * weight) is written by the norm fusions, and a gate fed by an ADD by the alpha gate and
//   mat-vec epilogue fusions, which store f32
// - a SILU of a projection or of a SCALE (the hyper-connection gate MLP) is written by the unary kernel or the
//   SCALE + UNARY fusion, which store f16. A SILU of the short conv is written by the SSM_CONV fusions, in f32
// - a two-source GLU of dense projections (the shared expert) is written by the GLU kernel, which stores f16; the
//   mat-vec GLU fusions decline it. A GLU of expert projections belongs to the MoE chains, which keep f32
static bool ggml_backend_sycl_can_store_type(ggml_backend_t backend, const ggml_cgraph * graph, int node_idx, ggml_type type) {
    GGML_UNUSED(backend);
    const ggml_tensor * node = graph->nodes[node_idx];
    if (type != GGML_TYPE_F16 || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    switch (node->op) {
        case GGML_OP_UNARY:
            return ggml_get_unary_op(node) == GGML_UNARY_OP_SILU && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                   (a->op == GGML_OP_SCALE || a->op == GGML_OP_MUL_MAT);
        case GGML_OP_GLU: {
            const ggml_glu_op op = ggml_get_glu_op(node);
            return (op == GGML_GLU_OP_SWIGLU || op == GGML_GLU_OP_GEGLU || op == GGML_GLU_OP_REGLU) && b != nullptr &&
                   a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                   ggml_is_contiguous(b) && ggml_are_same_shape(a, node) && ggml_are_same_shape(b, node) &&
                   a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT;
        }
        case GGML_OP_MUL: {
            if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
                return false;
            }
            auto is_gate = [](const ggml_tensor * u) {
                return u->op == GGML_OP_UNARY && (ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(u) == GGML_UNARY_OP_SILU) &&
                       u->src[0]->op != GGML_OP_ADD;
            };
            const ggml_tensor * u = is_gate(b) ? b : is_gate(a) ? a : nullptr;
            if (u == nullptr) {
                return false;
            }
            const ggml_tensor * x = u == b ? a : b;
            return x->op != GGML_OP_RMS_NORM && x != u;
        }
        default:
            return false;
    }
}

static bool ggml_backend_sycl_graph_cut_ok(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx) {
    if (node_idx <= 0 || node_idx >= cgraph->n_nodes || !g_ggml_sycl_enable_fusion) {
        return true;
    }
    // an absorbed node runs inside a later node: the cut would separate them
    if (ggml_backend_sycl_fusion_absorbs(backend, cgraph, node_idx - 1) > 0) {
        return false;
    }
    for (int j = std::max(0, node_idx - 5); j < node_idx; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SCALE && ggml_sycl_hc_post_norm_at(cgraph, j) && j + 5 >= node_idx) {
            return false;
        }
    }
    const ggml_tensor * a = cgraph->nodes[node_idx - 1];
    const ggml_tensor * b = cgraph->nodes[node_idx];
    if (a->op == GGML_OP_RMS_NORM && b->op == GGML_OP_MUL && ggml_can_fuse(cgraph, node_idx - 1, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        return false;
    }
    if (node_idx >= 2 && b->op == GGML_OP_ROPE && a->op == GGML_OP_MUL && cgraph->nodes[node_idx - 2]->op == GGML_OP_RMS_NORM &&
        ggml_can_fuse(cgraph, node_idx - 2, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE })) {
        return false;
    }
    if ((a->op == GGML_OP_MUL && b->op == GGML_OP_ADD) || (a->op == GGML_OP_ADD && b->op == GGML_OP_ADD)) {
        if (ggml_can_fuse(cgraph, node_idx - 1, { a->op, b->op })) {
            return false;
        }
    }
    return true;
}

static ggml_backend_i ggml_backend_sycl_interface = {
    /* .get_name                = */ ggml_backend_sycl_get_name,
    /* .free                    = */ ggml_backend_sycl_free,
    /* .set_tensor_async        = */ ggml_backend_sycl_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_sycl_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_sycl_cpy_tensor_async,
                                           // // TODO: update for the new
                                           // interface
    /* .synchronize             = */ ggml_backend_sycl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_sycl_graph_compute,
    /* .event_record            = */ ggml_backend_sycl_event_record,
    /* .event_wait              = */ ggml_backend_sycl_event_wait,
    /* .graph_optimize          = */ ggml_backend_sycl_graph_optimize,
    /* .fusion_absorbs          = */ ggml_backend_sycl_fusion_absorbs,
    /* .graph_cut_ok            = */ ggml_backend_sycl_graph_cut_ok,
    /* .src_read_type           = */ ggml_backend_sycl_src_read_type,
    /* .can_store_type          = */ ggml_backend_sycl_can_store_type,
};

static ggml_guid_t ggml_backend_sycl_guid() {
    static ggml_guid guid = { 0x58, 0x05, 0x13, 0x8f, 0xcd, 0x3a, 0x61, 0x9d, 0xe7, 0xcd, 0x98, 0xa9, 0x03, 0xfd, 0x7c, 0x53 };
    return &guid;
}

bool ggml_backend_is_sycl(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_sycl_guid());
}

int ggml_backend_sycl_get_device_count(void) {
    return ggml_sycl_info().device_count;
}


// backend device

static const char * ggml_backend_sycl_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_sycl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_sycl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    if (!sycl_get_mem_info(ctx->device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    GGML_SYCL_DEBUG("[SYCL] call %s total %zu free %zu\n", __func__, *total, *free);
    ggml_sycl_memtrace_report_device("device memory query (dev)", ctx->device, *free, *total);
}

static enum ggml_backend_dev_type ggml_backend_sycl_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    const sycl_device_info & info = ggml_sycl_info().devices[ctx->device];
    if (info.l0_device_type_valid && !info.l0_discrete_gpu) {
        return GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_sycl_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_sycl_device_get_name(dev);
    props->description = ggml_backend_sycl_device_get_description(dev);
    props->type        = ggml_backend_sycl_device_get_type(dev);
    ggml_backend_sycl_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_SYCL_NO_PINNED") == nullptr;
#ifdef GGML_SYCL_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_sycl_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    return ggml_backend_sycl_host_buffer_type_for_device(ctx->device);
}

static ggml_backend_buffer_t ggml_backend_sycl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

static bool do_ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    const ggml_tensor * src0_scale = ggml_get_src_scale(op, 0);
    if (src0_scale != nullptr) {
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) ||
            src0_scale->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(op) ||
            (src0_scale->buffer != nullptr && ggml_backend_buffer_is_sycl_split(src0_scale->buffer)) ||
            (op->src[0]->buffer != nullptr && ggml_backend_buffer_is_sycl_split(op->src[0]->buffer))) {
            return false;
        }
    }

    ggml_backend_sycl_device_context *sycl_ctx =
        (ggml_backend_sycl_device_context *)dev->context;
    int device = sycl_ctx->device;
    switch (op->op) {
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_CONV_2D:
            // WHCN: contiguous [KW,KH,IC,OC] kernel and [W,H,C,N] input
            // CWHN: channel-fastest input (C fastest) and kernel with OC fastest
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) ||
                   (op->src[1]->nb[2] == ggml_type_size(op->src[1]->type) &&
                    op->src[0]->nb[3] == ggml_type_size(op->src[0]->type));
        case GGML_OP_CONV_2D_DW: {
            // WHCN: contiguous [KW,KH,1,C] kernel and [W,H,C,N] input
            // CWHN: channel-fastest input and kernel (C fastest)
            const ggml_tensor * kernel = op->src[0];
            const ggml_tensor * input  = op->src[1];
            const bool whcn = ggml_is_contiguous(kernel) && ggml_is_contiguous(input);
            const bool cwhn = ggml_is_contiguous_channels(input) &&
                              kernel->nb[3] == ggml_type_size(kernel->type) &&
                              kernel->nb[0] == kernel->ne[3] * kernel->nb[3] &&
                              kernel->nb[1] == kernel->ne[0] * kernel->nb[0];
            return (kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || kernel->type == GGML_TYPE_BF16
#endif
                   ) &&
                   input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && (whcn || cwhn);
        }
        case GGML_OP_CONV_TRANSPOSE_2D:
            return true;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_CEIL:
                    return true;
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]) &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                           op->src[0]->type == op->type;
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                    return false;
                }
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];

                if (a->ne[3] != b->ne[3]) {
                    return false;
                }

                // ggml_sycl_mul_mat_id() gathers and scatters src1 rows as f32 (the device schedule, the grouped
                // GEMM and the per-expert loop all assume it); a BF16 or F16 src1 (#32533) is not implemented
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32) {
                    return false;
                }

                ggml_type src0_type = op->src[0]->type;

                // TODO: The configuration below needs more work to be supported with oneDNN
                if (ggml_is_permuted(a) && !ggml_is_contiguous(a) &&
                    a->ne[2] > 1 && a->ne[3] > 1 && src0_type == GGML_TYPE_F16) {
                  return false;
                }

                // TODO: This specific configuration can fail with oneDNN and needs more debugging
                if (!ggml_is_permuted(a) && ggml_is_permuted(b) && b->ne[2] > 1 && b->ne[3] > 1 &&
                    a->ne[0] > 128 && a->ne[2] == 1 && src0_type == GGML_TYPE_F16) {
                    return false;
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src0_type == GGML_TYPE_TQ1_0 || src0_type == GGML_TYPE_PTQ1_0) {
                    return false;
                }

                return true;
            }
        case GGML_OP_OUT_PROD:
            return ggml_is_contiguous(op->src[0]) && op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 ||
                    (op->src[0]->type == GGML_TYPE_Q1_0 && op->src[0]->ne[2] == op->src[1]->ne[2] &&
                     op->src[0]->ne[3] == op->src[1]->ne[3])) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_I32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_RECV:
            return ggml_sycl_recv_supported(op);
        case GGML_OP_SEND:
            return ggml_sycl_send_supported(op);
        case GGML_OP_GET_ROWS_BACK:
            // return true;
             return op->type == GGML_TYPE_F32 &&
                 (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                 op->src[1]->type == GGML_TYPE_I32 &&
                 op->ne[2] == 1 && op->ne[3] == 1;
         case GGML_OP_SET:
               return (op->type == GGML_TYPE_F32) &&
                      (op->src[0] && op->src[1]) &&
                      (op->src[0]->type == GGML_TYPE_F32) &&
                      (op->src[1]->type == GGML_TYPE_F32);

        case GGML_OP_SET_ROWS:
            {
                if (op->type == GGML_TYPE_TQ2_0 || op->type == GGML_TYPE_TQ1_0 || op->type == GGML_TYPE_PTQ1_0) {
                    return false;
                }
                return ggml_sycl_float_type_supported(op->src[0]->type) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_TOP_K_MASK:
            return ggml_sycl_top_k_mask_supported(op);
        case GGML_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32 ||
                 op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_Q8_0 ||
                 op->src[1]->type == GGML_TYPE_Q5_1 || op->src[1]->type == GGML_TYPE_Q5_0 ||
                 op->src[1]->type == GGML_TYPE_Q4_1 || op->src[1]->type == GGML_TYPE_Q4_0 ||
                 op->src[1]->type == GGML_TYPE_IQ4_NL) &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->src[3]->type == GGML_TYPE_F16 &&
                op->type == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == WARP_SIZE * 8;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;

                if (src0_type == GGML_TYPE_F16) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_BF16) {
                    if (src1_type == GGML_TYPE_Q4_0 || //big error in ut
                        src1_type == GGML_TYPE_Q4_1 || //big error in ut
                        src1_type == GGML_TYPE_Q8_0 || //big error in ut
                        src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_F32) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src1_type == GGML_TYPE_F32) {
                    if (src0_type == GGML_TYPE_Q1_0 ||
                        src0_type == GGML_TYPE_NVFP4 ||
                        src0_type == GGML_TYPE_Q2_K ||
                        src0_type == GGML_TYPE_Q3_K ||
                        src0_type == GGML_TYPE_Q4_K ||
                        src0_type == GGML_TYPE_Q5_K ||
                        src0_type == GGML_TYPE_Q6_K ||
                        src0_type == GGML_TYPE_IQ2_XXS ||
                        src0_type == GGML_TYPE_IQ2_XS ||
                        src0_type == GGML_TYPE_IQ2_S ||
                        src0_type == GGML_TYPE_IQ3_XXS ||
                        src0_type == GGML_TYPE_IQ1_S ||
                        src0_type == GGML_TYPE_IQ1_M ||
                        src0_type == GGML_TYPE_IQ3_S ||
                        src0_type == GGML_TYPE_IQ4_NL ||
                        src0_type == GGML_TYPE_IQ4_XS
                    ) {
                        return false;
                    }
                }

                if (src0_type == src1_type) {
                    if (src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_TQ2_0 ||
                        src1_type == GGML_TYPE_TQ1_0 ||
                        src1_type == GGML_TYPE_PTQ1_0) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src1_type == GGML_TYPE_TQ2_0 ||
                    src0_type == GGML_TYPE_TQ1_0 || src1_type == GGML_TYPE_TQ1_0 ||
                    src0_type == GGML_TYPE_PTQ1_0 || src1_type == GGML_TYPE_PTQ1_0) {
                    return false;
                }

                return true;
            }
        case GGML_OP_REPEAT_BACK:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32;
            }
        case GGML_OP_CONCAT:
        case GGML_OP_DUP:
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_REPEAT:
            return true;
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_is_contiguous(op->src[0]) && op-> type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return true;
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_RMS_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_SCALE:
            // the scale kernel is f32 only, and reads src0 flat
            // return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   (ggml_is_contiguous(op->src[0]) || ggml_is_contiguous(op));
        case GGML_OP_CONT:
            return true;
        case GGML_OP_TRI:
            {
                const ggml_tensor * src0 = op->src[0];
                return src0 &&
                       op->type == GGML_TYPE_F32 &&
                       ggml_is_contiguous(src0);
            }
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            // F32 input, F16 or F32 result (the BF16 result cases came with #34283)
            return op->src[1]->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
        case GGML_OP_UPSCALE:
            return true;
        case GGML_OP_COL2IM_1D:
            return ggml_is_contiguous(op->src[0]) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || op->type == GGML_TYPE_BF16
#endif
                   ) &&
                   op->src[0]->type == op->type;
        case GGML_OP_CONV_3D: {
            const int32_t * opts = (const int32_t *) op->op_params;
            // zero kernel volume, channels or output makes the im2col GEMM degenerate (k == 0 or m == 0)
            // and MKL BLAS rejects it; let those fall back to the CPU backend
            const int64_t knl_n_total = op->src[0]->ne[0] * op->src[0]->ne[1] * op->src[0]->ne[2] * opts[9];
            const int64_t patch_total = op->ne[0] * op->ne[1] * op->ne[2] * opts[10];
            return op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   knl_n_total > 0 && patch_total > 0;
        }
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_ARGMAX:
        case GGML_OP_ARGSORT: {
            const ggml_tensor * src0 = op->src[0];
            return src0 && op->type == GGML_TYPE_I32 &&
                ggml_sycl_float_type_supported(src0->type) && ggml_is_contiguous(src0) && src0->ne[0] > 0 &&
                src0->ne[0] <= (op->op == GGML_OP_ARGSORT ? (1 << 30) : INT32_MAX) &&
                ggml_nrows(src0) <= INT32_MAX / src0->ne[0];
        }
        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                ggml_sycl_float_type_supported(src0->type) &&
                ggml_is_contiguous(src0) &&
                src0->ne[0] <= INT32_MAX &&
                k > 0 && k <= src0->ne[0];
        }
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(op);
                return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0 &&
                       ggml_sycl_internal_top_k_rows_supported(op);
            }
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_ACC:
            return true;
        case GGML_OP_PAD:
            if (ggml_get_op_params_i32(op, 8) != 0) {
                return false;
            }
            return true;
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // replay of pending tokens (src[6..9]) always has a single state slot
            return op->src[0]->type == GGML_TYPE_F32 && (op->src[6] == nullptr || ggml_get_op_params_i32(op, 0) == 1);
        case GGML_OP_SSM_CONV:
            return op->type == GGML_TYPE_F32 &&
                   ggml_sycl_float_type_supported(op->src[0]->type) &&
                   ggml_sycl_float_type_supported(op->src[1]->type) &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   op->src[0]->ne[0] > 0 && op->src[0]->ne[1] > 0 && op->ne[1] > 0 &&
                   op->src[0]->ne[0] <= INT32_MAX / op->src[0]->ne[1] &&
                   op->ne[1] <= INT32_MAX / op->src[0]->ne[1];
        case GGML_OP_ROLL:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % WARP_SIZE == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % WARP_SIZE == 0;
            } else {
                // TODO Mamba-1 not yet ported to SYCL
                return false;
            }
        case GGML_OP_FILL:
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;
        case GGML_OP_CUMSUM:
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            // the kernel reads contiguous rows (the non_cont cases came with #34591)
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op->src[2]);
        case GGML_OP_SOLVE_TRI:
            return op->src[0]->ne[0] <= SYCL_SOLVE_TRI_MAX_N && op->src[1]->ne[0] <= SYCL_SOLVE_TRI_MAX_K;
        case GGML_OP_FLASH_ATTN_EXT:
            // K/V row lists (src[5]) are read through the list; only the indexed bias is supported
            return (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op)) &&
                   ggml_sycl_flash_attn_ext_supported(device, op);
        default:
            return false;
    }

    GGML_UNUSED(dev);
}

// A weight that llama.cpp keeps on the host lands in a buffer made by ggml_backend_cpu_buffer_from_ptr,
// over the mapping of the model file. That buffer type is private to ggml-backend, so match it by name.
// Plain "CPU" is a different type and holds the compute buffers and the graph inputs, which must keep
// the copies the scheduler makes for them.
// USM promises device access to ANONYMOUS host pointers only - sycl::aspect::usm_system_allocations
// is about malloc'd memory. The previous attempt claimed "CPU_Mapped", which is an mmap'd file-backed
// MAP_PRIVATE page, and a device fault on one needs SVM support for file-backed VMAs that this stack
// does not have: it died with UR_RESULT_ERROR_DEVICE_LOST. So claim the plain "CPU" buffer instead,
// which the loader produces for --load-mode none / dio, and which is exactly the case USM covers.
// "CPU_Mapped" stays excluded on purpose: enabling the bit must not be able to re-trigger that fault.
static bool ggml_backend_sycl_is_usm_host_buft(ggml_backend_buffer_type_t buft) {
    const char * name = ggml_backend_buft_name(buft);
    return strcmp(name, "CPU") == 0;
}

static bool ggml_backend_sycl_is_mapped_host_buft(ggml_backend_buffer_type_t buft) {
    return ggml_backend_sycl_is_usm_host_buft(buft);
}

// Claiming that buffer type is the whole scheduling change: ggml_backend_sched asks supports_buft both
// to pick the backend of an op from the buffer its weight is in, and to decide whether that weight has
// to be copied into the split. Saying yes moves the op here and removes the copy at the same time.
static bool ggml_backend_sycl_gathers_mapped_host(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    // DISABLED 2026-09-24. The idea is sound - a weight kept out of VRAM by the lazy loader sits in
    // a "CPU_Mapped" buffer, which forces its GET_ROWS onto the CPU backend and so costs a
    // host-blocking queue drain per graph (ggml-backend.cpp, the n_inputs == 0 cross-backend case).
    // Claiming that buffer type here moves the gather to the device and removes the drain.
    //
    // It does not work on this hardware. With the bit set, a run dies with
    //     UR_RESULT_ERROR_OUT_OF_RESOURCES ... Error OP REPEAT
    //     UR_RESULT_ERROR_DEVICE_LOST
    // i.e. the GPU is reset. The weight is an mmap'd file-backed MAP_PRIVATE page, and servicing a
    // device fault on one needs GPU SVM support for file-backed VMAs. sycl::aspect::
    // usm_system_allocations only promises that malloc'd (anonymous) pointers work, so the check
    // below is not the right capability test and there is no test that is. The failing op is
    // REPEAT rather than GET_ROWS, so the supports_op narrowing at the other site is also leakier
    // than intended.
    //
    // Re-enable only with a real capability probe: allocate a file-backed mapping, touch it from a
    // one-line kernel, and see whether the device survives.
    //
    // RE-ENABLED 2026-09-25 for ANONYMOUS host buffers only. The analysis above is the reason it is
    // now viable: the fault was specific to file-backed pages, and the predicate above no longer
    // claims those. With --load-mode none the weight sits in a plain "CPU" buffer, i.e. malloc'd
    // memory, which is what usm_system_allocations actually promises. Still gated on the
    // MAPPED_WEIGHTS bit and on the device reporting usm_system_support, so the default is unchanged.

    if (!(g_ggml_sycl_usm_system & GGML_SYCL_USM_SYSTEM_MAPPED_WEIGHTS)) {
        return false;
    }
    const ggml_backend_sycl_device_context * sycl_ctx = (const ggml_backend_sycl_device_context *) dev->context;
    if (!ggml_sycl_info().devices[sycl_ctx->device].usm_system_support) {
        return false;
    }
    return ggml_backend_sycl_is_mapped_host_buft(buft);
}

// Such a weight is read across the bus every time. That pays for a gather, which reads one row per
// index, and for nothing else: a mat-mul would stream the whole weight per token. Every other op keeps
// the backend it had, so only the gather moves.
static bool ggml_backend_sycl_op_reads_mapped_weight(const ggml_tensor * op) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (src != nullptr && src->buffer != nullptr &&
            ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_sycl_is_mapped_host_buft(ggml_backend_buffer_get_type(src->buffer))) {
            return true;
        }
    }
    return false;
}

// only MUL_MAT (2D) and MUL_MAT_ID (3D) read a tensor of a reorder buffer, and only as their weight
static bool ggml_backend_sycl_op_misreads_reordered(const ggml_tensor * op) {
    if (ggml_sycl_is_view_or_noop(op)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (src == nullptr) {
            continue;
        }
        const ggml_backend_buffer_t buffer = src->view_src ? src->view_src->buffer : src->buffer;
        if (buffer == nullptr || !ggml_backend_sycl_buft_is_reorder(buffer->buft)) {
            continue;
        }
        const int device = static_cast<const ggml_backend_sycl_buffer_type_context *>(buffer->buft->context)->device;
        // MUL_MAT_ID also reads a view of whole expert slices (the MoE cache)
        const bool experts = src->ne[2] > 1;
        const ggml_tensor * weight = experts ? ggml_sycl_moe_slice_root(src) : src;
        if (op->op != (experts ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT) || i != 0 || !weight || !ggml_sycl_reorders_on_load(device, weight) ||
            (weight != src && !ggml_sycl_moe_cache_reorders_type(weight->type))) {
            return true;
        }
    }
    return false;
}

static bool ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    bool res = do_ggml_backend_sycl_device_supports_op(dev, op);
    if (res && op->op != GGML_OP_GET_ROWS && (g_ggml_sycl_usm_system & GGML_SYCL_USM_SYSTEM_MAPPED_WEIGHTS) &&
        ggml_backend_sycl_op_reads_mapped_weight(op)) {
        res = false;
    }
    res = res && !ggml_backend_sycl_op_misreads_reordered(op);
    GGML_SYCL_DEBUG("[SYCL] call %s op->op=%s op->type=%s -> %s\n", __func__, ggml_op_name(op->op),
                    ggml_type_name(op->type), res ? "true" : "false");
    return res;
}

static bool ggml_backend_sycl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name != ggml_backend_sycl_buffer_type_get_name) {
        return ggml_backend_sycl_gathers_mapped_host(dev, buft);
    }
    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return buft_ctx->device == sycl_ctx->device;
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_sycl_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return get_op_batch_size(op) >= sycl_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t
ggml_backend_sycl_device_event_new(ggml_backend_dev_t dev) {

#ifdef GGML_SYCL_NO_PEER_COPY
    return nullptr;
#else
  sycl::event *event_ptr = new sycl::event();

  return new ggml_backend_event{
      /* .device = */ dev,
      /* .context = */ event_ptr,
  };
#endif
}

static void ggml_backend_sycl_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  if (event == nullptr) {
    return;
  }

  if (event->context != nullptr) {
    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
    delete sycl_event;
    event->context = nullptr;
  }

  delete event;
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


static void ggml_backend_sycl_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);

  sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
  ggml_sycl_pipe_trace_scope trace_scope("EVSYNC", ((const ggml_backend_sycl_device_context *) event->device->context)->device);
  SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static const ggml_backend_device_i ggml_backend_sycl_device_interface = {
    /* .get_name                = */ ggml_backend_sycl_device_get_name,
    /* .get_description         = */ ggml_backend_sycl_device_get_description,
    /* .get_memory              = */ ggml_backend_sycl_device_get_memory,
    /* .get_type                = */ ggml_backend_sycl_device_get_type,
    /* .get_props               = */ ggml_backend_sycl_device_get_props,
    /* .init_backend            = */ ggml_backend_sycl_device_init,
    /* .get_buffer_type         = */ ggml_backend_sycl_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_sycl_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ ggml_backend_sycl_device_buffer_from_host_ptr,
    /* .supports_op             = */ ggml_backend_sycl_device_supports_op,
    /* .supports_buft           = */ ggml_backend_sycl_device_supports_buft,
    /* .offload_op              = */ ggml_backend_sycl_device_offload_op,
    /* .event_new               = */ ggml_backend_sycl_device_event_new,
    /* .event_free              = */ ggml_backend_sycl_device_event_free,
    /* .event_synchronize       = */ ggml_backend_sycl_device_event_synchronize,
};

// backend reg

struct ggml_backend_sycl_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_sycl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_SYCL_NAME;
}

static size_t ggml_backend_sycl_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_sycl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// ==========================================================================
// Tensor parallelism (--split-mode tensor) for the SYCL backend.
//
// The meta-backend invokes these three entry points via get_proc_address:
//   * ggml_backend_sycl_comm_init             - one-time per-graph setup
//   * ggml_backend_sycl_comm_allreduce_tensor - per-allreduce step
//   * ggml_backend_sycl_comm_free             - tear-down
//
// For N=2 (dual-GPU), this is a degenerate ring allreduce with dual paths
// chosen by tensor size:
//
//   * Small (nelem < 32K): FP32 direct memcpy + per-device ADD
//     kernel. The kernel depends_on() its corresponding memcpy event
//     so it doesn't read partial data. Both devices run in parallel.
//
//   * Large (nelem >= 32K): BF16-compressed. Each device compresses
//     its FP32 partial to BF16 locally, cross-device memcpys
//     to the peer (half the PCI bandwidth), where it is decompressed
//     and added into the local FP32 partial. 6 SYCL submissions per
//     allreduce (2 compress + 2 memcpy + 2 decompress-add) vs the
//     4 for the small path, but the bandwidth saving > 6 GB/s PCIe x 2
//     dominates for larger tensors.
//
// Storage: A persistent uint8_t buffer per device, sized to
// 4 * nelem bytes. Both paths reinterpret the same bytes (small path
// as nelem floats; large path as outbox + inbox = 2*nelem uint16_t
// each, using the full 4*nelem byte budget either way). Single
// alloc+free per device keeps the SYCL pool's strict-LIFO invariant
// trivial.
//
// For non-(N=2 FP32 contiguous) cases, comm_init or comm_allreduce_tensor
// returns null/false, causing the meta-backend to use its generic
// butterfly all-reduce fallback.
// ==========================================================================

struct ggml_backend_sycl_comm_context {
    std::vector<ggml_backend_t> backends;
    // ONE persistent per-device byte buffer, 4*nelem bytes.  Both the
    // FP32 small-tensor path and the BF16 large-tensor path share it
    // by reinterpreting.
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf0;
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf1;
    int64_t buf_nelem = 0;

    // pinned host staging per device context, reused across calls (queues are in-order)
    uint8_t * host_out[2] = { nullptr, nullptr };
    uint8_t * host_in[2]  = { nullptr, nullptr };  // only used by the 4-buffer path (separate SYCL contexts)
    size_t    host_bytes  = 0;

    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    using exchange_fn_t = void (*)(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                   void * dst0, const void * src1, void * dst1, const void * src0,
                                   size_t nbytes);
    exchange_fn_t comm_exchange = nullptr; // Moves same context check out of hot path; tests only once

    void free_host() {
        for (int i = 0; i < 2; ++i) {
            const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
            if (host_out[i]) { sycl::free(host_out[i], sctx); host_out[i] = nullptr; }
            if (host_in[i])  { sycl::free(host_in[i],  sctx); host_in[i]  = nullptr; }
        }
        host_bytes = 0;
    }
};

// dst0 <- src1 and dst1 <- src0 through pinned host memory.
static void ggml_sycl_comm_exchange_fast(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                         void * dst0, const void * src1, void * dst1, const void * src0,
                                         size_t nbytes) {

    // Increases Linux tensor split prompt eval speeds on par with layer split speeds
    // Reallocate host buffers if they are too small
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        comm->host_out[0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());

        GGML_ASSERT(comm->host_out[0] && comm->host_out[1]);
        comm->host_bytes = nbytes;
    }

    // Step 1: Concurrently copy from GPUs into host buffers (Asynchronous)
    sycl::event e_d2h_0 = q0->memcpy(comm->host_out[0], src0, nbytes);
    sycl::event e_d2h_1 = q1->memcpy(comm->host_out[1], src1, nbytes);

    // Step 2: Asynchronous Barrier Interlocking (NO HOST BLOCKING), wait() causes MTP conflicts
    q0->ext_oneapi_submit_barrier({e_d2h_1}); // q0 waits for q1's device-to-host copy
    q1->ext_oneapi_submit_barrier({e_d2h_0}); // q1 waits for q0's device-to-host copy

    // Step 3: Cross-upload directly from the opposing host buffer.
    sycl::event e_h2d_0 = q0->memcpy(dst0, comm->host_out[1], nbytes); // q0 pulls from host_out[1]
    sycl::event e_h2d_1 = q1->memcpy(dst1, comm->host_out[0], nbytes); // q1 pulls from host_out[0]

    // Step 4: Finalize the exchange before returning to host code
    e_h2d_0.wait();
    e_h2d_1.wait();
}

// dst0 <- src1 and dst1 <- src0 through pinned host memory, with a single host wait
static void ggml_sycl_comm_exchange(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                    void * dst0, const void * src1, void * dst1, const void * src0,
                                    size_t nbytes) {
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        comm->host_out[0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_in[0]  = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        comm->host_in[1]  = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        GGML_ASSERT(comm->host_out[0] && comm->host_in[0] && comm->host_out[1] && comm->host_in[1]);
        comm->host_bytes = nbytes;
    }

    sycl::event e0 = q0->memcpy(comm->host_out[0], src0, nbytes);
    sycl::event e1 = q1->memcpy(comm->host_out[1], src1, nbytes);
    e0.wait();
    e1.wait();
    std::memcpy(comm->host_in[0], comm->host_out[1], nbytes);
    std::memcpy(comm->host_in[1], comm->host_out[0], nbytes);
    q0->memcpy(dst0, comm->host_in[0], nbytes);
    q1->memcpy(dst1, comm->host_in[1], nbytes);
}

void * ggml_backend_sycl_comm_init(ggml_backend_t * backends, size_t n_backends) try {
    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_sycl(backends[i])) {
            return nullptr;
        }
    }

    // Initial version: N=2 only. For N!=2, returning null makes the
    // meta-backend skip this backend-specific allreduce entirely.
    if (n_backends != 2) {
        return nullptr;
    }

    auto * ctx = new ggml_backend_sycl_comm_context;
    ctx->backends.assign(backends, backends + n_backends);
    auto * sctx0 = (ggml_backend_sycl_context *) backends[0]->context;
    auto * sctx1 = (ggml_backend_sycl_context *) backends[1]->context;
    ctx->buf0 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx0->pool());
    ctx->buf1 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx1->pool());

#if defined(_WIN32) || defined(_WIN64) // Not supported on Windows
    ctx->comm_exchange = ggml_sycl_comm_exchange;
#else
    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    ctx->comm_exchange = (g_ggml_sycl_enable_commu_fast && sctx0->stream()->get_context() == sctx1->stream()->get_context())
                       ? ggml_sycl_comm_exchange_fast
                       : ggml_sycl_comm_exchange;
#endif
    return ctx;
}
catch (const sycl::exception &) { return nullptr; }
catch (...)                     { return nullptr; }

void ggml_backend_sycl_comm_free(void * comm_ctx_v) {
    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    if (comm_ctx == nullptr) {
        return;
    }

    // Sync both per-device queues so the pool_alloc destructors don't
    // return memory still in use by the last kernel.
    if (comm_ctx->backends.size() == 2) {
        auto * sctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
        auto * sctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
        try {
            sctx0->stream()->wait();
            sctx1->stream()->wait();
            comm_ctx->free_host();
        } catch (...) { /* best effort during shutdown */ }
    }

    delete comm_ctx;
}

bool ggml_backend_sycl_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) try {
    if (comm_ctx_v == nullptr) {
        return false;
    }

    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->backends.size();

    // Fast path: N=2, F32/F16, contiguous, matching shapes.
    if (n_backends != 2) {
        return false;
    }
    // Accept F32 or F16 inputs natively (types must match). F16 takes the
    // direct 2-byte memcpy + add path below; other types return false so the
    // meta-backend uses its generic all-reduce.
    if (tensors[0]->type != tensors[1]->type) {
        return false;
    }
    if (tensors[0]->type != GGML_TYPE_F32 && tensors[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(tensors[0]) || !ggml_is_contiguous(tensors[1])) {
        return false;
    }
    if (ggml_nelements(tensors[0]) != ggml_nelements(tensors[1])) {
        return false;
    }

    const int64_t nelem  = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0) {
        return true;
    }

    auto * ctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
    auto * ctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
    queue_ptr q0 = ctx0->stream();
    queue_ptr q1 = ctx1->stream();

    // Grow per-device byte buffers if needed (4 * nelem bytes each).
    if (comm_ctx->buf_nelem < nelem) {
        comm_ctx->buf0->realloc(nelem * 4);
        comm_ctx->buf1->realloc(nelem * 4);
        comm_ctx->buf_nelem = nelem;
    }
    uint8_t * buf0 = comm_ctx->buf0->get();
    uint8_t * buf1 = comm_ctx->buf1->get();

    // F16 native path: direct 2-byte cross-device copy + add, skipping the
    // F32 round-trip the meta-backend fallback would force. The devices are in separate SYCL
    // contexts (a raw peer-USM q->memcpy would be a silent no-op), so copies go through host memory.
    if (tensors[0]->type == GGML_TYPE_F16) {
        sycl::half * f16_out0 = (sycl::half *) tensors[0]->data;
        sycl::half * f16_out1 = (sycl::half *) tensors[1]->data;
        sycl::half * f16_tmp0 = (sycl::half *) buf0;
        sycl::half * f16_tmp1 = (sycl::half *) buf1;

        comm_ctx->comm_exchange(comm_ctx, q0, q1, f16_tmp0, tensors[1]->data, f16_tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out0[i] = (sycl::half) ((float) f16_out0[i] + (float) f16_tmp0[i]);
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out1[i] = (sycl::half) ((float) f16_out1[i] + (float) f16_tmp1[i]);
            });
        });
        return true;
    }

    float * out0 = (float *) tensors[0]->data;
    float * out1 = (float *) tensors[1]->data;

    // BF16 threshold: above this, the PCIe savings from halving the
    // cross-device bytes outweigh the 2 extra compress kernels.
    // Below: stay on the FP32 fast path.  Threshold mirrors the CUDA
    // NCCL allreduce pattern for n_backends=2.
    static constexpr int64_t BF16_THRESHOLD = 32768;

    if (nelem < BF16_THRESHOLD) {
        // FP32 small path: 4 SYCL submissions per allreduce.
        float * tmp0 = (float *) buf0;
        float * tmp1 = (float *) buf1;

        // separate SYCL contexts: a raw peer-USM q->memcpy is a silent no-op, so stage through host memory
        comm_ctx->comm_exchange(comm_ctx, q0, q1, tmp0, tensors[1]->data, tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out0[i] += tmp0[i];
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out1[i] += tmp1[i];
            });
        });
        return true;
    }

    // BF16 large path: 6 SYCL submissions per allreduce, but the
    // cross-device memcpy is HALF the bytes. Pure bit-shift
    // conversion (no rounding) — matches ggml's truncating fp32->bf16.
    uint16_t * outbox0 = (uint16_t *) buf0;
    uint16_t * inbox0  = outbox0 + nelem;
    uint16_t * outbox1 = (uint16_t *) buf1;
    uint16_t * inbox1  = outbox1 + nelem;

    // Phase A: compress each device's local partial in parallel.
    q0->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox0[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out0[i]) >> 16);
    });

    q1->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox1[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out1[i]) >> 16);
    });

    // Phase B: exchange the compressed bytes (in-order queues keep this after the compress kernels).
    const size_t bf16_bytes = nelem * sizeof(uint16_t);
    comm_ctx->comm_exchange(comm_ctx, q0, q1, inbox0, outbox1, inbox1, outbox0, bf16_bytes);

    // Phase C: decompress + add into local FP32 partial.
    q0->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out0[i] += sycl::bit_cast<float>(((uint32_t) inbox0[i]) << 16);
        });
    });

    q1->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out1[i] += sycl::bit_cast<float>(((uint32_t) inbox1[i]) << 16);
        });
    });

    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

// Weights of mat-muls, converted to the reordered layout on the host while they are uploaded. The model loader takes it
// before the default buffer type for each weight that supports_op accepts. NULL-terminated, empty when off.
static ggml_backend_buffer_type_t * ggml_backend_sycl_device_get_extra_bufts(ggml_backend_dev_t dev) {
    static std::mutex mutex;
    static ggml_backend_buffer_type   types[GGML_SYCL_MAX_DEVICES];
    static ggml_backend_buffer_type_t lists[GGML_SYCL_MAX_DEVICES][2] = {};

    const int device = static_cast<const ggml_backend_sycl_device_context *>(dev->context)->device;
    std::lock_guard<std::mutex> lock(mutex);
    if (g_ggml_sycl_reorder_on_load && g_ggml_sycl_enable_optimize && lists[device][0] == nullptr &&
        ggml_sycl_info().devices[device].opt_feature.reorder) {
        queue_ptr stream = &dpct::dev_mgr::instance().get_device(device).default_queue();
        types[device] = {
            /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
            /* .device   = */ dev,
            /* .context  = */ new ggml_backend_sycl_buffer_type_context{device, GGML_SYCL_NAME + std::to_string(device) + "_Reorder", stream, true},
        };
        lists[device][0] = &types[device];
    }
    return lists[device];
}

static void *ggml_backend_sycl_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    GGML_UNUSED(reg);

    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_sycl_split_buffer_type;
    }

    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return (void *)ggml_backend_sycl_device_get_extra_bufts;
    }

    // Tensor parallelism (--split-mode tensor) entry points.
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_sycl_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_sycl_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_tensor;
    }

    // SYCL doesn't support registering host memory, left here for reference
    // "ggml_backend_register_host_buffer"
    // "ggml_backend_unregister_host_buffer"
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_sycl_reg_interface = {
    /* .get_name          = */ ggml_backend_sycl_reg_get_name,
    /* .get_device_count  = */ ggml_backend_sycl_reg_get_device_count,
    /* .get_device        = */ ggml_backend_sycl_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_sycl_reg_get_proc_address,
};


// backend registry

ggml_backend_reg_t ggml_backend_sycl_reg() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_reg\n");
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_check_sycl();
            ggml_backend_sycl_reg_context * ctx = new ggml_backend_sycl_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_sycl_info().device_count; i++) {
                ggml_backend_sycl_device_context * dev_ctx = new ggml_backend_sycl_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_SYCL_NAME + std::to_string(i);

                ggml_sycl_set_device(i);

                dpct::device_info prop;
                SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
                    prop, dpct::dev_mgr::instance().get_device(i))));

                dev_ctx->description = prop.get_name();
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface       = */ ggml_backend_sycl_device_interface,
                    /* .reg         = */ &reg,
                    /* .context     = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_sycl_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

static void set_device_active(int device) {
    ggml_sycl_device_info & info = ggml_sycl_info();
    info.devices[device].active = true;
    int cnt = 0;
    for (int i = 0; i < info.device_count; i++) {
        if (info.devices[i].active)
            cnt++;
    }
    info.active_device_count = cnt;
}

ggml_backend_t ggml_backend_sycl_init(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_init. device=%d\n", device);
    ggml_check_sycl();

    check_allow_gpu_index(device);

    ggml_backend_sycl_context * ctx = new ggml_backend_sycl_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return nullptr;
    };

    set_device_active(device);
    ggml_backend_t sycl_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_sycl_guid(),
        /* .iface   = */ ggml_backend_sycl_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), device),
        /* .context = */ ctx
    };

    return sycl_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_sycl_reg)
