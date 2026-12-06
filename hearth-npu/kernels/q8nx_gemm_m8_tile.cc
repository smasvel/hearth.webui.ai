// Milestone 6: Batched M=8 Prompt Prefill AIE2P FLM Q8NX (32x256) GEMM kernel.
// Loads each 8,704-byte weight chunk ONCE and multiplies against 8 tokens X[8][256] in parallel
// using pure integer SIMD `aie::mac(acc32, int8x32, int16)` -> 8x higher prefill weight reuse!
//
// Inputs/Outputs per chunk:
//   - chunk_i8 : 8704 B Q8NX (32 rows x 256 cols)
//   - x_8x256  : 8 x 256 bfloat16 (row-major: token m at offset m*256)
//   - acc_io   : 8 x 32 float32  (row-major: token m output 32 rows at offset m*32)

#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {

static inline aie::vector<float, 32> load_bf16_as_f32(const bfloat16 *__restrict ptr) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(ptr));
    return tmp.to_vector<float>();
}

static inline void quantize_x32_to_i16(const bfloat16 *__restrict x32,
                                       int16_t *__restrict xq_out,
                                       float &scale_out) {
    const aie::vector<float, 32> xf = load_bf16_as_f32(x32);
    const float amax = aie::reduce_max(aie::abs(xf));
    if (amax == 0.0f) {
        scale_out = 0.0f;
        aie::store_v(xq_out, aie::zeros<int16_t, 32>());
        return;
    }
    const float inv_s = 32767.0f / amax;
    scale_out = amax * (1.0f / 32767.0f);
    const aie::vector<float, 32> scaled = aie::mul(xf, inv_s);
    const aie::vector<int32_t, 32> xi32 = aie::to_fixed(scaled, 0);
    aie::accum<acc32, 32> tmp;
    tmp.from_vector(xi32);
    aie::store_v(xq_out, tmp.to_vector<int16_t>());
}

}  // namespace

extern "C" {

void q8nx_m8_zero_acc(float *__restrict acc_out) {
    const aie::vector<float, 32> z = aie::zeros<float, 32>();
    for (int m = 0; m < 8; ++m) {
        aie::store_v(acc_out + m * 32, z);
    }
}

void q8nx_m8_gemm_chunk_32x256(const int8_t *__restrict chunk_i8,
                               const bfloat16 *__restrict x_8x256,
                               float *__restrict acc_io) {
    const bfloat16 *__restrict scales = reinterpret_cast<const bfloat16 *>(chunk_i8);
    const int8_t *__restrict quants = chunk_i8 + 512;

    alignas(64) int16_t xq[8][32];
    float x_scale[8];

    for (int g = 0; g < 8; ++g) {
        for (int m = 0; m < 8; ++m) {
            quantize_x32_to_i16(x_8x256 + m * 256 + g * 32, xq[m], x_scale[m]);
        }

        const aie::vector<float, 32> s_base = load_bf16_as_f32(scales + g * 32);
        const int8_t *__restrict qbase = quants + g * 32 * 32;

        // Accumulate 4 tokens at a time (keeps 4 acc32 registers live, zero register spill!)
        for (int m_blk = 0; m_blk < 8; m_blk += 4) {
            aie::accum<acc32, 32> a0 = aie::zeros<acc32, 32>();
            aie::accum<acc32, 32> a1 = aie::zeros<acc32, 32>();
            aie::accum<acc32, 32> a2 = aie::zeros<acc32, 32>();
            aie::accum<acc32, 32> a3 = aie::zeros<acc32, 32>();

            for (int c = 0; c < 32; ++c) {
                const aie::vector<int8_t, 32> qv = aie::load_v<32>(qbase + c * 32);
                a0 = aie::mac(a0, qv, xq[m_blk + 0][c]);
                a1 = aie::mac(a1, qv, xq[m_blk + 1][c]);
                a2 = aie::mac(a2, qv, xq[m_blk + 2][c]);
                a3 = aie::mac(a3, qv, xq[m_blk + 3][c]);
            }

            const aie::vector<float, 32> f0 = aie::to_float(a0.to_vector<int32_t>());
            const aie::vector<float, 32> f1 = aie::to_float(a1.to_vector<int32_t>());
            const aie::vector<float, 32> f2 = aie::to_float(a2.to_vector<int32_t>());
            const aie::vector<float, 32> f3 = aie::to_float(a3.to_vector<int32_t>());

            const aie::vector<float, 32> s0 = aie::mul(s_base, x_scale[m_blk + 0]);
            const aie::vector<float, 32> s1 = aie::mul(s_base, x_scale[m_blk + 1]);
            const aie::vector<float, 32> s2 = aie::mul(s_base, x_scale[m_blk + 2]);
            const aie::vector<float, 32> s3 = aie::mul(s_base, x_scale[m_blk + 3]);

            aie::store_v(acc_io + (m_blk + 0) * 32, aie::add(aie::load_v<32>(acc_io + (m_blk + 0) * 32), aie::vector<float, 32>(aie::mul(s0, f0))));
            aie::store_v(acc_io + (m_blk + 1) * 32, aie::add(aie::load_v<32>(acc_io + (m_blk + 1) * 32), aie::vector<float, 32>(aie::mul(s1, f1))));
            aie::store_v(acc_io + (m_blk + 2) * 32, aie::add(aie::load_v<32>(acc_io + (m_blk + 2) * 32), aie::vector<float, 32>(aie::mul(s2, f2))));
            aie::store_v(acc_io + (m_blk + 3) * 32, aie::add(aie::load_v<32>(acc_io + (m_blk + 3) * 32), aie::vector<float, 32>(aie::mul(s3, f3))));
        }
    }
}

void q8nx_m8_store_bf16(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    for (int m = 0; m < 8; ++m) {
        aie::accum<accfloat, 32> tmp;
        tmp.from_vector(aie::load_v<32>(acc_in + m * 32));
        aie::store_v(y_out + m * 32, tmp.to_vector<bfloat16>());
    }
}

// Accumulate 4 contiguous Q8NX chunks (34,816 B) against 8 tokens x 1024 (x_half laid out as [4_chunks][8_tokens][256]).
void q8nx_m8_gemm_4chunks(const int8_t *__restrict w_4chunks,
                          const bfloat16 *__restrict x_4x8x256,
                          float *__restrict acc_io) {
    for (int k = 0; k < 4; ++k) {
        q8nx_m8_gemm_chunk_32x256(w_4chunks + k * 8704, x_4x8x256 + k * 8 * 256, acc_io);
    }
}

}  // extern "C"
