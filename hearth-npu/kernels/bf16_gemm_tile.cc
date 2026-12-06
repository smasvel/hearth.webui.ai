// Custom AIE2P (AMD XDNA2) compute-tile kernel: 32x32 BF16 matrix multiply with FP32 accumulation.
// Compiled by Peano (llvm-aie clang++ --target=aie2p-none-unknown-elf) and linked into an MLIR-AIE xclbin.
//
// Computes C[32][32] = A[32][32] * B[32][32] where A, B, C are row-major bfloat16 tiles.
// Tile size 32 matches Hearth's Qwen4 Q4NX row_block_size (32x256 AIE2P layout).

#include <stdint.h>

extern "C" {

void bf16_matmul_32x32(const __bf16 *__restrict A,
                       const __bf16 *__restrict B,
                       __bf16 *__restrict C) {
    constexpr int M = 32;
    constexpr int K = 32;
    constexpr int N = 32;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<float>(A[i * K + k]) * static_cast<float>(B[k * N + j]);
            }
            C[i * N + j] = static_cast<__bf16>(acc);
        }
    }
}

}  // extern "C"
