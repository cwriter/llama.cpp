#pragma once

#include "common.hpp"

#ifdef GGML_SYCL_HAS_BF16
#define GGML_SYCL_BF16_TYPE(M, ...) M(GGML_TYPE_BF16, sycl::ext::oneapi::bfloat16, __VA_ARGS__)
#else
#define GGML_SYCL_BF16_TYPE(M, ...)
#endif

#define GGML_SYCL_FLOAT_TYPES(M, ...) \
    M(GGML_TYPE_F32, float, __VA_ARGS__) \
    M(GGML_TYPE_F16, sycl::half, __VA_ARGS__) \
    GGML_SYCL_BF16_TYPE(M, __VA_ARGS__)

#define GGML_SYCL_FLOAT_TYPE_CASE(TYPE, CPP_TYPE, TYPE_NAME, ...) \
    case TYPE: { using TYPE_NAME = CPP_TYPE; __VA_ARGS__; } break;

#define GGML_SYCL_DISPATCH_FLOAT_TYPES(TYPE, TYPE_NAME, ...) \
    do { \
        switch (TYPE) { \
            GGML_SYCL_FLOAT_TYPES(GGML_SYCL_FLOAT_TYPE_CASE, TYPE_NAME, __VA_ARGS__) \
            default: GGML_ABORT("unsupported float type %s", ggml_type_name(TYPE)); \
        } \
    } while (0)

inline bool ggml_sycl_float_type_supported(ggml_type type) {
    switch (type) {
#define GGML_SYCL_FLOAT_TYPE_SUPPORTED(TYPE, CPP_TYPE, ...) case TYPE:
        GGML_SYCL_FLOAT_TYPES(GGML_SYCL_FLOAT_TYPE_SUPPORTED, )
#undef GGML_SYCL_FLOAT_TYPE_SUPPORTED
            return true;
        default:
            return false;
    }
}
