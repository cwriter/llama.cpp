// Mat-muls with the weight in an extra buffer type of a GPU device, checked against the CPU backend.
// Also checks that such a buffer gives back the bytes it was given, whole and in parts.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> random_floats(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = dist(rng);
    }
    return v;
}

struct mul_mat_case {
    ggml_type type;
    int64_t k, m, n, n_batch;
    int64_t n_as = 1; // more than 1: MUL_MAT_ID with n_batch of n_as experts for each of n tokens
};

struct mul_mat_graph {
    ggml_context_ptr        ctx_w, ctx;
    ggml_backend_buffer_ptr buf_w, buf;
    ggml_tensor *           w   = nullptr;
    ggml_tensor *           out = nullptr;
    ggml_cgraph *           gf  = nullptr;

    // false if the device does not take the mat-mul with a weight in this buffer type
    bool init(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const mul_mat_case & c, const std::vector<uint8_t> & weight, const std::vector<float> & x) {
        ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ctx_w.reset(ggml_init(params));
        ctx.reset(ggml_init(params));
        w = c.n_as > 1 ? ggml_new_tensor_3d(ctx_w.get(), c.type, c.k, c.m, c.n_as) : ggml_new_tensor_2d(ctx_w.get(), c.type, c.k, c.m);
        buf_w.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), buft));
        ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tensor * inp = nullptr;
        ggml_tensor * ids = nullptr;
        if (c.n_as > 1) {
            inp = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.k, c.n_batch, c.n);
            ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_batch, c.n);
            out = ggml_mul_mat_id(ctx.get(), w, inp, ids);
        } else {
            inp = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.k, c.n, c.n_batch);
            out = ggml_mul_mat(ctx.get(), w, inp);
        }
        if (!ggml_backend_supports_op(backend, out)) {
            return false;
        }
        gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        ggml_backend_tensor_set(w, weight.data(), 0, weight.size());
        ggml_backend_tensor_set(inp, x.data(), 0, x.size() * sizeof(float));
        if (ids) {
            std::vector<int32_t> experts(c.n_batch * c.n);
            for (int64_t i = 0; i < (int64_t) experts.size(); ++i) {
                experts[i] = (i / c.n_batch * 5 + i % c.n_batch) % c.n_as;
            }
            ggml_backend_tensor_set(ids, experts.data(), 0, experts.size() * sizeof(int32_t));
        }
        return true;
    }

    std::vector<float> run(ggml_backend_t backend) {
        std::vector<float> y(ggml_nelements(out));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            y.assign(y.size(), NAN);
            return y;
        }
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        return y;
    }
};

static double nmse(const std::vector<float> & ref, const std::vector<float> & y) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        err += (double) (ref[i] - y[i]) * (ref[i] - y[i]);
        sum += (double) ref[i] * ref[i];
    }
    return err / sum;
}

static bool test_bytes(ggml_tensor * w, std::vector<uint8_t> bytes) {
    std::vector<uint8_t> got(bytes.size());
    ggml_backend_tensor_get(w, got.data(), 0, got.size());
    if (got != bytes) {
        return false;
    }
    // a part that starts and ends inside a block
    const size_t offset = bytes.size() / 3 + 1;
    const size_t size   = bytes.size() / 4 + 3;
    for (size_t i = 0; i < size; ++i) {
        bytes[offset + i] ^= 0x5a;
    }
    ggml_backend_tensor_set(w, bytes.data() + offset, offset, size);
    std::fill(got.begin(), got.end(), 0);
    ggml_backend_tensor_get(w, got.data() + offset, offset, size);
    if (memcmp(got.data() + offset, bytes.data() + offset, size) != 0) {
        return false;
    }
    ggml_backend_tensor_get(w, got.data(), 0, got.size());
    return got == bytes;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));

    int n_ok = 0, n_fail = 0, n_skip = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        ggml_backend_buffer_type_t * bufts = get_extra_bufts ? get_extra_bufts(dev) : nullptr;
        if (!bufts || !*bufts) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        for (; *bufts; ++bufts) {
            auto check = [&](const mul_mat_case & c, const std::vector<uint8_t> & weight) {
                const auto x = random_floats(c.k * c.n * c.n_batch, 2);
                mul_mat_graph dev_graph, cpu_graph;
                if (!dev_graph.init(backend.get(), *bufts, c, weight, x)) {
                    n_skip++;
                    return;
                }
                cpu_graph.init(cpu.get(), ggml_backend_cpu_buffer_type(), c, weight, x);
                const double err   = nmse(cpu_graph.run(cpu.get()), dev_graph.run(backend.get()));
                const bool   bytes = c.n > 1 || (c.n_as == 1 && c.n_batch > 1) || test_bytes(dev_graph.w, weight);
                if (err <= 5e-4 && bytes) {
                    n_ok++;
                } else {
                    n_fail++;
                    printf("%s %s k=%d m=%d n=%d batch=%d experts=%d: NMSE %g%s\n", ggml_backend_buft_name(*bufts), ggml_type_name(c.type), (int) c.k, (int) c.m, (int) c.n, (int) c.n_batch, (int) c.n_as, err, bytes ? "" : ", bytes differ");
                }
            };
            for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_F16 }) {
                for (const auto & [k, m] : { std::pair<int64_t, int64_t>{ 256, 64 }, { 768, 33 }, { 1024, 512 }, { 2560, 100 }, { 6656, 256 }, { 2048, 4608 } }) {
                    const std::vector<float> imatrix(k, 1.0f);
                    std::vector<uint8_t> weight(ggml_row_size(type, k) * m);
                    ggml_quantize_chunk(type, random_floats(k * m, 1).data(), weight.data(), 0, m, k, imatrix.data());
                    for (int64_t n : { 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 31, 32, 64, 100, 512 }) {
                        for (int64_t n_batch : { 1, 3 }) {
                            check({ type, k, m, n, n_batch }, weight);
                        }
                    }
                }
            }
            for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_MXFP4, GGML_TYPE_Q4_0 }) {
                for (const auto & [k, m] : { std::pair<int64_t, int64_t>{ 256, 64 }, { 768, 48 }, { 1024, 512 }, { 2560, 100 }, { 640, 256 } }) {
                    if (k % ggml_blck_size(type) != 0) {
                        continue;
                    }
                    const int64_t n_as = 8;
                    const std::vector<float> imatrix(k, 1.0f);
                    std::vector<uint8_t> weight(ggml_row_size(type, k) * m * n_as);
                    ggml_quantize_chunk(type, random_floats(k * m * n_as, 1).data(), weight.data(), 0, m * n_as, k, imatrix.data());
                    for (int64_t n : { 1, 2, 5, 16, 64, 300 }) {
                        for (int64_t n_used : { 1, 3 }) {
                            check({ type, k, m, n, n_used, n_as }, weight);
                        }
                    }
                }
            }
        }
    }
    printf("%d passed, %d failed, %d not supported\n", n_ok, n_fail, n_skip);
    return n_fail == 0 ? 0 : 1;
}
