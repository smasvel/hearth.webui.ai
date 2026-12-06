#include "hearth_npu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t float_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_float(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string xclbin = (argc > 1) ? argv[1] : "build/kernels/aie.xclbin";
    const std::string insts = (argc > 2) ? argv[2] : "build/kernels/insts_main_sequence.bin";
    const uint32_t n_tiles = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 16u;
    const int iters = (argc > 4) ? std::atoi(argv[4]) : 5;

    char err[512] = {0};
    hearth_npu_ctx *ctx = hearth_npu_open(xclbin.c_str(), insts.c_str(), n_tiles, err, sizeof(err));
    if (!ctx) {
        std::fprintf(stderr, "ERROR opening NPU context: %s\n", err);
        return 1;
    }

    char dev_name[128] = {0}, kern_name[128] = {0};
    hearth_npu_info(ctx, dev_name, sizeof(dev_name), kern_name, sizeof(kern_name));
    std::printf("Opened AMD NPU device=%s kernel=%s tiles=%u (32x32 BF16)\n", dev_name, kern_name, n_tiles);

    const size_t total = static_cast<size_t>(n_tiles) * 32u * 32u;
    std::vector<uint16_t> A(total), B(total), C(total);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < total; ++i) {
        A[i] = float_to_bf16(dist(rng));
        B[i] = float_to_bf16(dist(rng));
    }

    hearth_npu_run_stats stats{};
    double best_kernel_us = 1e18;
    for (int it = 0; it < iters; ++it) {
        int rc = hearth_npu_bf16_gemm_tiles(ctx, A.data(), B.data(), C.data(), &stats, err, sizeof(err));
        if (rc != 0) {
            std::fprintf(stderr, "ERROR executing NPU kernel (rc=%d): %s\n", rc, err);
            hearth_npu_close(ctx);
            return 2;
        }
        if (stats.kernel_us < best_kernel_us) best_kernel_us = stats.kernel_us;
        std::printf("  iter %d: kernel=%.1f us  total=%.1f us  state=%u\n",
                    it + 1, stats.kernel_us, stats.total_us, stats.kernel_state);
    }

    // CPU reference verification
    double max_abs_err = 0.0;
    double dot = 0.0, norm_npu = 0.0, norm_ref = 0.0;
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const size_t base = static_cast<size_t>(t) * 1024u;
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 32; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    acc += bf16_to_float(A[base + i * 32 + k]) * bf16_to_float(B[base + k * 32 + j]);
                }
                const float ref = bf16_to_float(float_to_bf16(acc));
                const float got = bf16_to_float(C[base + i * 32 + j]);
                const double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
                if (diff > max_abs_err) max_abs_err = diff;
                dot += static_cast<double>(got) * ref;
                norm_npu += static_cast<double>(got) * got;
                norm_ref += static_cast<double>(ref) * ref;
            }
        }
    }
    const double cosine = dot / (std::sqrt(norm_npu) * std::sqrt(norm_ref) + 1e-12);
    const double flops = static_cast<double>(n_tiles) * 2.0 * 32.0 * 32.0 * 32.0;
    const double gflops = (flops / (best_kernel_us * 1e-6)) / 1e9;
    std::printf("VERIFY: max_abs_err=%.6f  cosine=%.8f  best_kernel=%.1f us (%.3f GFLOP/s on 1 AIE2P core)\n",
                max_abs_err, cosine, best_kernel_us, gflops);

    hearth_npu_close(ctx);
    return (max_abs_err <= 0.0625 && cosine > 0.9999) ? 0 : 3;
}
