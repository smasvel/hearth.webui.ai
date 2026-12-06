// Milestone 6: Ultra-fast AIE2P (AMD XDNA2) FLM Q8NX (32x256, 8704 B/chunk) GEMV kernel.
// Eliminates ALL bf16/float conversions from the 256-column inner loop by quantizing each
// 32-element group of x[256] to int16 (15-bit mantissa -> higher precision than BF16!) and
// running pure 1-cycle integer SIMD `aie::mac(acc32, int8x32, int16)`!
//
// Chunk layout (8704 bytes, 64-byte aligned):
//   [0..511]     bfloat16 scales[8][32]   (8 groups x 32 rows)
//   [512..8703]  int8_t   quants[256][32] (256 cols x 32 rows, signed int8)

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
    // Pack int32 -> int16 cleanly using accumulator shift 0
    aie::accum<acc32, 32> tmp;
    tmp.from_vector(xi32);
    aie::store_v(xq_out, tmp.to_vector<int16_t>());
}

}  // namespace

extern "C" {

void q8nx_fast_zero_acc32(float *__restrict acc_out) {
    aie::store_v(acc_out, aie::zeros<float, 32>());
}

void q8nx_fast_gemv_chunk_32x256(const int8_t *__restrict chunk_i8,
                                 const bfloat16 *__restrict x_256,
                                 float *__restrict acc_io) {
    const bfloat16 *__restrict scales = reinterpret_cast<const bfloat16 *>(chunk_i8);
    const int8_t *__restrict quants = chunk_i8 + 512;

    aie::vector<float, 32> acc = aie::load_v<32>(acc_io);
    alignas(64) int16_t xq[32];

    for (int g = 0; g < 8; ++g) {
        float x_scale = 0.0f;
        quantize_x32_to_i16(x_256 + g * 32, xq, x_scale);
        if (x_scale == 0.0f) continue;

        aie::accum<acc32, 32> q_acc0 = aie::zeros<acc32, 32>();
        aie::accum<acc32, 32> q_acc1 = aie::zeros<acc32, 32>();
        const int8_t *__restrict qbase = quants + g * 32 * 32;

        // Pure integer SIMD MAC: 2 columns per 512-bit load, ZERO float/bf16 casts!
        for (int c = 0; c < 32; c += 2) {
            const int16_t x0 = xq[c];
            const int16_t x1 = xq[c + 1];
            const aie::vector<int8_t, 64> q64 = aie::load_v<64>(qbase + c * 32);
            q_acc0 = aie::mac(q_acc0, q64.extract<32>(0), x0);
            q_acc1 = aie::mac(q_acc1, q64.extract<32>(1), x1);
        }

        const aie::vector<int32_t, 32> q_sum = aie::add(q_acc0.to_vector<int32_t>(), q_acc1.to_vector<int32_t>());
        const aie::vector<float, 32> q_f32 = aie::to_float(q_sum);
        const aie::vector<float, 32> s_g = aie::mul(load_bf16_as_f32(scales + g * 32), x_scale);
        const aie::vector<float, 32> scaled = aie::mul(s_g, q_f32);
        acc = aie::add(acc, scaled);
    }

    aie::store_v(acc_io, acc);
}

void q8nx_fast_store_bf16_32(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(acc_in));
    aie::store_v(y_out, tmp.to_vector<bfloat16>());
}

// Accumulate 4 contiguous Q8NX chunks (34,816 B = 32x1024) in one single call!
void q8nx_fast_gemv_4chunks(const int8_t *__restrict w_4chunks,
                            const bfloat16 *__restrict x_1024,
                            float *__restrict acc_io) {
    for (int k = 0; k < 4; ++k) {
        q8nx_fast_gemv_chunk_32x256(w_4chunks + k * 8704, x_1024 + k * 256, acc_io);
    }
}

}  // extern "C"
