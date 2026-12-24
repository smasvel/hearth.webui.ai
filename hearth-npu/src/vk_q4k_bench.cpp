#include "vk_igpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t kQ4kChunkBytes = 4736;
static constexpr uint32_t kExpBytes = 16 * 8 * kQ4kChunkBytes; // 606,208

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

static float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static void q4k_eval_rb_ref(const uint8_t *w_base, uint32_t r, uint32_t kc,
                            const float *x, float *dst32) {
    float acc[32] = {0.0f};
    for (uint32_t k = 0; k < kc; ++k) {
        const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
        const uint8_t *scales = blk;
        const uint8_t *mins = blk + 256;
        const uint8_t *qs = blk + 512;
        const auto *S_ptr = reinterpret_cast<const uint16_t *>(blk + 4608);
        const auto *M_ptr = reinterpret_cast<const uint16_t *>(blk + 4672);
        float S_v[32], M_v[32];
        for (int rr = 0; rr < 32; ++rr) {
            S_v[rr] = bf16_to_f32(S_ptr[rr]);
            M_v[rr] = bf16_to_f32(M_ptr[rr]);
        }
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            float qacc[32] = {0.0f}, sx = 0.0f;
            for (int c = 0; c < 32; ++c) {
                const float xc = xk[g * 32 + c];
                sx += xc;
                const uint8_t *qcol = qs + (g * 32 + c) * 16;
                for (int b = 0; b < 16; ++b) {
                    const uint8_t v = qcol[b];
                    qacc[2 * b] += static_cast<float>(v & 0x0Fu) * xc;
                    qacc[2 * b + 1] += static_cast<float>(v >> 4) * xc;
                }
            }
            for (int rr = 0; rr < 32; ++rr) {
                acc[rr] += (S_v[rr] * scales[g * 32 + rr]) * qacc[rr] +
                           (M_v[rr] * mins[g * 32 + rr]) * sx;
            }
        }
    }
    std::memcpy(dst32, acc, 32 * sizeof(float));
}

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1] : "build/cpp/shaders/q8nx_gemm.spv";
    char err[256]{};
    hearth_vk_ctx *vk = hearth_vk_create(spv_path, err, sizeof(err));
    if (!vk) {
        std::fprintf(stderr, "hearth_vk_create failed: %s\n", err);
        return 1;
    }
    std::printf("Vulkan iGPU: %s\n", hearth_vk_device_name(vk));

    uint32_t rng = 987654321u;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    const size_t w_total = 8ull * kExpBytes;
    std::vector<uint8_t> gate_w(w_total), up_w(w_total), down_w(w_total);
    auto fill_q4k = [&](std::vector<uint8_t> &buf) {
        const size_t n_chunks = buf.size() / kQ4kChunkBytes;
        for (size_t i = 0; i < n_chunks; ++i) {
            uint8_t *blk = buf.data() + i * kQ4kChunkBytes;
            for (int j = 0; j < 512; ++j) blk[j] = static_cast<uint8_t>(next_u32() & 0x3Fu);
            for (int j = 512; j < 4608; ++j) blk[j] = static_cast<uint8_t>(next_u32() & 0xFFu);
            auto *S = reinterpret_cast<uint16_t *>(blk + 4608);
            auto *M = reinterpret_cast<uint16_t *>(blk + 4672);
            for (int r = 0; r < 32; ++r) {
                S[r] = f32_to_bf16((static_cast<int>(next_u32() % 200) - 100) * 0.0001f);
                M[r] = f32_to_bf16((static_cast<int>(next_u32() % 200) - 100) * 0.0001f);
            }
        }
    };
    fill_q4k(gate_w);
    fill_q4k(up_w);
    fill_q4k(down_w);

    std::vector<float> X(2048);
    for (float &v : X) v = (static_cast<int>(next_u32() % 2000) - 1000) * 0.001f;
    float top_w[8] = {0.20f, 0.18f, 0.15f, 0.12f, 0.11f, 0.09f, 0.08f, 0.07f};

    const uint8_t *g_ptrs[8], *u_ptrs[8], *d_ptrs[8];
    for (int e = 0; e < 8; ++e) {
        g_ptrs[e] = gate_w.data() + e * kExpBytes;
        u_ptrs[e] = up_w.data() + e * kExpBytes;
        d_ptrs[e] = down_w.data() + e * kExpBytes;
    }

    // CPU reference
    std::vector<float> Y_ref(2048, 0.0f);
    for (int e = 0; e < 8; ++e) {
        float h[512];
        for (uint32_t r = 0; r < 16; ++r) {
            float g32[32], u32[32];
            q4k_eval_rb_ref(g_ptrs[e], r, 8, X.data(), g32);
            q4k_eval_rb_ref(u_ptrs[e], r, 8, X.data(), u32);
            for (int i = 0; i < 32; ++i) h[r * 32 + i] = silu_f(g32[i]) * u32[i];
        }
        for (uint32_t r = 0; r < 64; ++r) {
            float d32[32];
            q4k_eval_rb_ref(d_ptrs[e], r, 2, h, d32);
            for (int i = 0; i < 32; ++i) Y_ref[r * 32 + i] += top_w[e] * d32[i];
        }
    }

    std::vector<float> Y_gpu(2048, 0.0f);
    double gpu_ms = 0.0;
    if (hearth_vk_q4k_moe_8exp_ptrs(vk, g_ptrs, u_ptrs, d_ptrs, top_w, X.data(), Y_gpu.data(),
                                    16, 8, 64, 2, kExpBytes, &gpu_ms, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "hearth_vk_q4k_moe_8exp_ptrs failed: %s\n", err);
        return 2;
    }

    double best_ms = 1e9;
    for (int it = 0; it < 10; ++it) {
        hearth_vk_q4k_moe_8exp_ptrs(vk, g_ptrs, u_ptrs, d_ptrs, top_w, X.data(), Y_gpu.data(),
                                    16, 8, 64, 2, kExpBytes, &gpu_ms, err, sizeof(err));
        if (gpu_ms < best_ms) best_ms = gpu_ms;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    for (int i = 0; i < 2048; ++i) {
        dot += static_cast<double>(Y_ref[i]) * Y_gpu[i];
        na += static_cast<double>(Y_ref[i]) * Y_ref[i];
        nb += static_cast<double>(Y_gpu[i]) * Y_gpu[i];
        double e = std::fabs(static_cast<double>(Y_ref[i]) - Y_gpu[i]);
        if (e > max_err) max_err = e;
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    for (int i = 0; i < 8; ++i) {
        std::printf("  [%d] ref=%.6f gpu=%.6f\n", i, Y_ref[i], Y_gpu[i]);
    }
    std::printf("Q4K 8-expert MoE (14.5 MB): best=%.3f ms (%.1f GB/s), cos=%.8f, max_err=%.6f\n",
                best_ms, (3.0 * w_total) / (best_ms * 1e6), cos_sim, max_err);

    hearth_vk_destroy(vk);
    return (cos_sim > 0.9999) ? 0 : 3;
}
