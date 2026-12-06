// Milestone 7: Batched M=16 Prompt Prefill AIE2P FLM Q8NX (32x256) GEMM kernel
// using native AIE2P `aie::mmul<8, 8, 8, int8_t, int8_t, 32>` (512 MACs/cycle matrix unit!!).
//
// Loads each 8,704-byte weight chunk ONCE and multiplies against 16 tokens in parallel.
// Host pre-quantizes X[16][2048] per-32-group into int8 + float scale and packs into 8x8 tiles:
//
// Input `x_half_bytes` (18,432 B per 1024-col half, 64-byte aligned):
//   [0..16383]      int8_t xq[4 chunks][8 groups][4 k8_blocks][2 m8_halves][64]
//                   Each 64-byte slice is row-major [8 tokens, 8 cols] for `mmul<8, 8, 8>`.
//   [16384..18431]  float  x_scales[4 chunks][8 groups][16 tokens]
// Output `y_out` (16 x 32 bfloat16 = 1,024 B): row-major [16 tokens, 32 rows].

#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {

static inline aie::vector<float, 32> load_bf16_as_f32(const bfloat16 *__restrict ptr) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(ptr));
    return tmp.to_vector<float>();
}

// Rearrange 4 consecutive columns (each 32 rows of int8) into four [4x8] row-major blocks:
//   b0: rows 0..7, b1: rows 8..15, b2: rows 16..23, b3: rows 24..31
static inline void pack_4x32_to_four_4x8(const int8_t *__restrict ptr,
                                         aie::vector<int8_t, 32> &b0,
                                         aie::vector<int8_t, 32> &b1,
                                         aie::vector<int8_t, 32> &b2,
                                         aie::vector<int8_t, 32> &b3) {
    const aie::vector<int8_t, 32> v0 = aie::load_v<32>(ptr + 0);
    const aie::vector<int8_t, 32> v1 = aie::load_v<32>(ptr + 32);
    const aie::vector<int8_t, 32> v2 = aie::load_v<32>(ptr + 64);
    const aie::vector<int8_t, 32> v3 = aie::load_v<32>(ptr + 96);

    const auto z01 = aie::interleave_zip(v0, v1, 8);
    const auto z23 = aie::interleave_zip(v2, v3, 8);
    const auto out01 = aie::interleave_zip(z01.first, z23.first, 16);
    const auto out23 = aie::interleave_zip(z01.second, z23.second, 16);
    b0 = out01.first;
    b1 = out01.second;
    b2 = out23.first;
    b3 = out23.second;
}

static inline void q8nx_m16_gemm_chunk(const int8_t *__restrict chunk_i8,
                                       const int8_t *__restrict xq_chunk,
                                       const float *__restrict x_scales_chunk,
                                       float *__restrict acc_io) {
    using MMUL = aie::mmul<8, 8, 8, int8_t, int8_t, acc32>;

    const bfloat16 *__restrict scales = reinterpret_cast<const bfloat16 *>(chunk_i8);
    const int8_t *__restrict quants = chunk_i8 + 512;

    for (int g = 0; g < 8; ++g) {
        const aie::vector<float, 32> s_base = load_bf16_as_f32(scales + g * 32);
        const int8_t *__restrict qbase = quants + g * 32 * 32;
        const int8_t *__restrict xg_ptr = xq_chunk + g * (4 * 2 * 64);
        const float *__restrict sg_ptr = x_scales_chunk + g * 16;

        // 8 mmul accumulators: 2 token halves (0..7, 8..15) x 4 row blocks (0..7, 8..15, 16..23, 24..31)
        MMUL c00, c01, c02, c03;
        MMUL c10, c11, c12, c13;

        for (int k8 = 0; k8 < 4; ++k8) {
            aie::vector<int8_t, 32> lo0, lo1, lo2, lo3;
            aie::vector<int8_t, 32> hi0, hi1, hi2, hi3;
            pack_4x32_to_four_4x8(qbase + (k8 * 8 + 0) * 32, lo0, lo1, lo2, lo3);
            pack_4x32_to_four_4x8(qbase + (k8 * 8 + 4) * 32, hi0, hi1, hi2, hi3);

            const aie::vector<int8_t, 64> b0 = aie::concat(lo0, hi0);
            const aie::vector<int8_t, 64> b1 = aie::concat(lo1, hi1);
            const aie::vector<int8_t, 64> b2 = aie::concat(lo2, hi2);
            const aie::vector<int8_t, 64> b3 = aie::concat(lo3, hi3);

            const aie::vector<int8_t, 64> a0 = aie::load_v<64>(xg_ptr + (k8 * 2 + 0) * 64);
            const aie::vector<int8_t, 64> a1 = aie::load_v<64>(xg_ptr + (k8 * 2 + 1) * 64);

            if (k8 == 0) {
                c00.mul(a0, b0); c01.mul(a0, b1); c02.mul(a0, b2); c03.mul(a0, b3);
                c10.mul(a1, b0); c11.mul(a1, b1); c12.mul(a1, b2); c13.mul(a1, b3);
            } else {
                c00.mac(a0, b0); c01.mac(a0, b1); c02.mac(a0, b2); c03.mac(a0, b3);
                c10.mac(a1, b0); c11.mac(a1, b1); c12.mac(a1, b2); c13.mac(a1, b3);
            }
        }

        // Dequantize & accumulate tokens 0..7
        {
            const aie::vector<int32_t, 64> v0 = c00.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v1 = c01.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v2 = c02.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v3 = c03.to_vector<int32_t>();
            for (int m = 0; m < 8; ++m) {
                const aie::vector<int32_t, 32> row_i32 = aie::concat(
                    v0.extract<8>(m), v1.extract<8>(m), v2.extract<8>(m), v3.extract<8>(m));
                const aie::vector<float, 32> q_f32 = aie::to_float(row_i32);
                const aie::vector<float, 32> s_m = aie::mul(s_base, sg_ptr[m]);
                const aie::vector<float, 32> delta = aie::mul(s_m, q_f32);
                const aie::vector<float, 32> prev = aie::load_v<32>(acc_io + m * 32);
                aie::store_v(acc_io + m * 32, aie::add(prev, delta));
            }
        }

        // Dequantize & accumulate tokens 8..15
        {
            const aie::vector<int32_t, 64> v0 = c10.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v1 = c11.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v2 = c12.to_vector<int32_t>();
            const aie::vector<int32_t, 64> v3 = c13.to_vector<int32_t>();
            for (int m = 0; m < 8; ++m) {
                const aie::vector<int32_t, 32> row_i32 = aie::concat(
                    v0.extract<8>(m), v1.extract<8>(m), v2.extract<8>(m), v3.extract<8>(m));
                const aie::vector<float, 32> q_f32 = aie::to_float(row_i32);
                const aie::vector<float, 32> s_m = aie::mul(s_base, sg_ptr[8 + m]);
                const aie::vector<float, 32> delta = aie::mul(s_m, q_f32);
                const aie::vector<float, 32> prev = aie::load_v<32>(acc_io + (8 + m) * 32);
                aie::store_v(acc_io + (8 + m) * 32, aie::add(prev, delta));
            }
        }
    }
}

}  // namespace

extern "C" {

void q8nx_m16_zero_acc(float *__restrict acc_out) {
    const aie::vector<float, 32> z = aie::zeros<float, 32>();
    for (int m = 0; m < 16; ++m) {
        aie::store_v(acc_out + m * 32, z);
    }
}

void q8nx_m16_gemm_4chunks(const int8_t *__restrict w_4chunks,
                           const int8_t *__restrict x_half_bytes,
                           float *__restrict acc_io) {
    const float *__restrict x_scales = reinterpret_cast<const float *>(x_half_bytes + 16384);
    for (int k = 0; k < 4; ++k) {
        q8nx_m16_gemm_chunk(w_4chunks + k * 8704,
                            x_half_bytes + k * (8 * 4 * 2 * 64),
                            x_scales + k * (8 * 16),
                            acc_io);
    }
}

void q8nx_m16_store_bf16(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    for (int m = 0; m < 16; ++m) {
        aie::accum<accfloat, 32> tmp;
        tmp.from_vector(aie::load_v<32>(acc_in + m * 32));
        aie::store_v(y_out + m * 32, tmp.to_vector<bfloat16>());
    }
}

}  // extern "C"
