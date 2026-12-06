// Vectorized AIE2P (AMD XDNA2) compute-tile kernel: 32x32 BF16 matrix multiply using aie_api SIMD.
// Processes all 32 output columns per row in parallel via 512-bit aie::vector<bfloat16, 32> + aie::mac
// with 32-lane FP32 accumulation (aie::accum<accfloat, 32>).

#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" {

void bf16_matmul_32x32_vec(const bfloat16 *__restrict A,
                           const bfloat16 *__restrict B,
                           bfloat16 *__restrict C) {
    constexpr int M = 32;
    constexpr int K = 32;
    constexpr int N = 32;

    for (int i = 0; i < M; ++i) {
        aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
        const bfloat16 *__restrict a_row = A + i * K;
        for (int k = 0; k < K; ++k) {
            const aie::vector<bfloat16, 32> b_vec = aie::load_v<32>(B + k * N);
            acc = aie::mac(acc, b_vec, a_row[k]);
        }
        aie::store_v(C + i * N, acc.to_vector<bfloat16>());
    }
}

}  // extern "C"
