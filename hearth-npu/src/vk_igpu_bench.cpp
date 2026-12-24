#include "vk_igpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1] : "build/cpp/shaders/q8nx_gemm.spv";
    const uint32_t rb_total = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 256; // 8192 rows
    const uint32_t kc = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 8;         // 2048 cols
    const uint32_t M = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 16;

    const uint32_t out_dim = rb_total * 32;
    const uint32_t in_dim = kc * 256;
    const size_t w_bytes = static_cast<size_t>(rb_total) * kc * 8704;

    char err[256]{};
    hearth_vk_ctx *vk = hearth_vk_create(spv_path, err, sizeof(err));
    if (!vk) {
        std::fprintf(stderr, "hearth_vk_create failed: %s\n", err);
        return 1;
    }
    std::printf("Vulkan iGPU: %s\n", hearth_vk_device_name(vk));

    // Page-aligned synthetic Q8NX weights
    void *w_raw_ptr = nullptr;
    if (posix_memalign(&w_raw_ptr, 4096, w_bytes) != 0) return 2;
    auto *w_raw = static_cast<uint8_t *>(w_raw_ptr);

    uint32_t rng = 123456789u;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    for (uint32_t r = 0; r < rb_total; ++r) {
        for (uint32_t k = 0; k < kc; ++k) {
            uint8_t *blk = w_raw + static_cast<size_t>(r * kc + k) * 8704;
            auto *scales = reinterpret_cast<uint16_t *>(blk);
            auto *quants = reinterpret_cast<int8_t *>(blk + 512);
            for (int i = 0; i < 256; ++i) {
                float s = (static_cast<int>(next_u32() % 200) - 100) * 0.0005f;
                scales[i] = f32_to_bf16(s);
            }
            for (int i = 0; i < 8192; ++i) {
                quants[i] = static_cast<int8_t>((static_cast<int>(next_u32() % 255)) - 127);
            }
        }
    }

    std::vector<float> X(static_cast<size_t>(M) * in_dim);
    for (float &v : X) v = (static_cast<int>(next_u32() % 2000) - 1000) * 0.001f;

    hearth_vk_weight_view *wv = hearth_vk_import_weights(vk, w_raw, w_bytes, err, sizeof(err));
    if (!wv) {
        std::fprintf(stderr, "hearth_vk_import_weights failed: %s\n", err);
        free(w_raw_ptr);
        hearth_vk_destroy(vk);
        return 3;
    }

    std::vector<float> Y_gpu(static_cast<size_t>(M) * out_dim, 0.0f);
    double gpu_ms = 0.0;
    // Warmup
    if (hearth_vk_q8nx_gemm(vk, wv, 0, rb_total, kc, M, X.data(), in_dim, Y_gpu.data(), out_dim, 0, &gpu_ms, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "hearth_vk_q8nx_gemm failed: %s\n", err);
        return 4;
    }
    // Timed runs
    double best_ms = 1e9;
    for (int it = 0; it < 10; ++it) {
        hearth_vk_q8nx_gemm(vk, wv, 0, rb_total, kc, M, X.data(), in_dim, Y_gpu.data(), out_dim, 0, &gpu_ms, err, sizeof(err));
        if (gpu_ms < best_ms) best_ms = gpu_ms;
    }

    // CPU reference check on first 4 row-blocks
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    const uint32_t check_rb = rb_total < 4 ? rb_total : 4;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < check_rb; ++r) {
            for (uint32_t t = 0; t < 32; ++t) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < kc; ++k) {
                    const uint8_t *blk = w_raw + static_cast<size_t>(r * kc + k) * 8704;
                    const auto *scales = reinterpret_cast<const uint16_t *>(blk);
                    const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
                    for (uint32_t g = 0; g < 8; ++g) {
                        float gacc = 0.0f;
                        for (uint32_t c = 0; c < 32; ++c) {
                            gacc += static_cast<float>(quants[g * 1024 + c * 32 + t]) *
                                    X[static_cast<size_t>(m) * in_dim + k * 256 + g * 32 + c];
                        }
                        acc += gacc * bf16_to_f32(scales[g * 32 + t]);
                    }
                }
                float gv = Y_gpu[static_cast<size_t>(m) * out_dim + r * 32 + t];
                dot += static_cast<double>(acc) * gv;
                na += static_cast<double>(acc) * acc;
                nb += static_cast<double>(gv) * gv;
                double e = std::fabs(static_cast<double>(acc) - gv);
                if (e > max_err) max_err = e;
            }
        }
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    double gflops = (2.0 * M * out_dim * in_dim) / (best_ms * 1e6);
    std::printf("Shape M=%u x [%u x %u]: best=%.3f ms (%.1f GFLOP/s), cos=%.8f, max_err=%.6f\n",
                M, out_dim, in_dim, best_ms, gflops, cos_sim, max_err);

    hearth_vk_destroy_weights(vk, wv);
    hearth_vk_destroy(vk);
    free(w_raw_ptr);
    return (cos_sim > 0.9999) ? 0 : 5;
}
