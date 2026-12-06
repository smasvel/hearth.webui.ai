// Milestone 6: Ultra-fast AIE2P (AMD XDNA2) FLM Q4_K (32x256, 4736 B/chunk) GEMV kernel.
// Combines zero-scalar-loop SIMD nibble unpack (aie::bit_and + aie::downshift + interleave_zip)
// with pure integer `aie::mac(acc32, uint8x32, int16)` — ZERO bf16/float casts in inner loop!

#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {

static inline aie::vector<float, 32> load_bf16_as_f32(const bfloat16 *__restrict ptr) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(ptr));
    return tmp.to_vector<float>();
}

static inline aie::vector<float, 32> load_u8_as_f32(const uint8_t *__restrict ptr) {
    return aie::to_float(aie::load_v<32>(ptr));
}

static inline void quantize_x32_to_i16(const bfloat16 *__restrict x32,
                                       int16_t *__restrict xq_out,
                                       float &scale_out,
                                       float &sum_x_out) {
    const aie::vector<float, 32> xf = load_bf16_as_f32(x32);
    sum_x_out = aie::reduce_add(xf);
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

void q4k_fast_zero_acc32(float *__restrict acc_out) {
    aie::store_v(acc_out, aie::zeros<float, 32>());
}

void q4k_fast_gemv_chunk_32x256(const int8_t *__restrict chunk_i8,
                                const bfloat16 *__restrict x_256,
                                float *__restrict acc_io) {
    const uint8_t *__restrict raw = reinterpret_cast<const uint8_t *>(chunk_i8);
    const uint8_t *__restrict scales = raw;
    const uint8_t *__restrict mins = raw + 256;
    const uint8_t *__restrict qs = raw + 512;
    const bfloat16 *__restrict S_ptr = reinterpret_cast<const bfloat16 *>(raw + 4608);
    const bfloat16 *__restrict M_ptr = reinterpret_cast<const bfloat16 *>(raw + 4672);

    const aie::vector<float, 32> S_vec = load_bf16_as_f32(S_ptr);
    const aie::vector<float, 32> M_vec = load_bf16_as_f32(M_ptr);
    const aie::vector<uint8_t, 32> mask_lo = aie::broadcast<uint8_t, 32>(0x0Fu);
    aie::vector<float, 32> acc = aie::load_v<32>(acc_io);
    alignas(64) int16_t xq[32];

    for (int g = 0; g < 8; ++g) {
        float x_scale = 0.0f;
        float sum_x = 0.0f;
        quantize_x32_to_i16(x_256 + g * 32, xq, x_scale, sum_x);

        const aie::vector<float, 32> u_g = aie::mul(M_vec, load_u8_as_f32(mins + g * 32));
        const aie::vector<float, 32> offset = aie::mul(u_g, sum_x);

        if (x_scale == 0.0f) {
            acc = aie::add(acc, offset);
            continue;
        }

        aie::accum<acc32, 32> q_acc0 = aie::zeros<acc32, 32>();
        aie::accum<acc32, 32> q_acc1 = aie::zeros<acc32, 32>();
        const uint8_t *__restrict qbase = qs + g * 32 * 16;

        for (int c = 0; c < 32; c += 2) {
            const int16_t x0 = xq[c];
            const int16_t x1 = xq[c + 1];
            const aie::vector<uint8_t, 32> packed = aie::load_v<32>(qbase + c * 16);
            const aie::vector<uint8_t, 32> lo = aie::bit_and(packed, mask_lo);
            const aie::vector<uint8_t, 32> hi = aie::downshift(packed, 4);
            const auto zipped = aie::interleave_zip(lo, hi, 1);

            q_acc0 = aie::mac(q_acc0, zipped.first, x0);
            q_acc1 = aie::mac(q_acc1, zipped.second, x1);
        }

        const aie::vector<int32_t, 32> q_sum = aie::add(q_acc0.to_vector<int32_t>(), q_acc1.to_vector<int32_t>());
        const aie::vector<float, 32> q_f32 = aie::to_float(q_sum);
        const aie::vector<float, 32> ts = aie::mul(S_vec, load_u8_as_f32(scales + g * 32));
        const aie::vector<float, 32> t_g = aie::mul(ts, x_scale);
        const aie::vector<float, 32> scaled = aie::mul(t_g, q_f32);
        acc = aie::add(acc, aie::add(scaled, offset));
    }

    aie::store_v(acc_io, acc);
}

void q4k_fast_store_bf16_32(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(acc_in));
    aie::store_v(y_out, tmp.to_vector<bfloat16>());
}

// Complete 32x2048 Q4_K row-block (8 contiguous chunks = 37,888 B) in one single call!
void q4k_fast_gemv_8chunks(const int8_t *__restrict w_8chunks,
                           const bfloat16 *__restrict x_2048,
                           bfloat16 *__restrict y_out) {
    alignas(64) float acc[32];
    q4k_fast_zero_acc32(acc);
    for (int k = 0; k < 8; ++k) {
        q4k_fast_gemv_chunk_32x256(w_8chunks + k * 4736, x_2048 + k * 256, acc);
    }
    q4k_fast_store_bf16_32(acc, y_out);
}

}  // extern "C"
