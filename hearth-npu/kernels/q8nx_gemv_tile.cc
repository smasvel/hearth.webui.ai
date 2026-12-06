// Vectorized AIE2P (AMD XDNA2) FLM Q8NX (32x256, 8704 B/chunk) dequant + GEMV kernel.
// Milestone 5: 64-byte aligned 2-column-per-iteration unrolled SIMD loads + pipelined aie::mac.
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

static inline aie::vector<bfloat16, 32> i8_to_bf16(const aie::vector<int8_t, 32> &vi) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::to_float(vi));
    return tmp.to_vector<bfloat16>();
}

}  // namespace

extern "C" {

void q8nx_zero_acc32(float *__restrict acc_out) {
    const aie::vector<float, 32> z = aie::zeros<float, 32>();
    aie::store_v(acc_out, z);
}

void q8nx_gemv_chunk_32x256(const int8_t *__restrict chunk_i8,
                            const bfloat16 *__restrict x_256,
                            float *__restrict acc_io) {
    const bfloat16 *__restrict scales = reinterpret_cast<const bfloat16 *>(chunk_i8);
    const int8_t *__restrict quants = chunk_i8 + 512;

    aie::vector<float, 32> acc = aie::load_v<32>(acc_io);

    for (int g = 0; g < 8; ++g) {
        const aie::vector<float, 32> s_g = load_bf16_as_f32(scales + g * 32);
        aie::accum<accfloat, 32> q_acc0 = aie::zeros<accfloat, 32>();
        aie::accum<accfloat, 32> q_acc1 = aie::zeros<accfloat, 32>();
        const int col_base = g * 32;

        // 512-bit (64-byte) aligned loads: 2 columns x 32 rows per load, independent accumulators.
        for (int c = 0; c < 32; c += 2) {
            const bfloat16 x0 = x_256[col_base + c];
            const bfloat16 x1 = x_256[col_base + c + 1];
            const aie::vector<int8_t, 64> q64 = aie::load_v<64>(quants + (col_base + c) * 32);
            q_acc0 = aie::mac(q_acc0, i8_to_bf16(q64.extract<32>(0)), x0);
            q_acc1 = aie::mac(q_acc1, i8_to_bf16(q64.extract<32>(1)), x1);
        }
        const aie::vector<float, 32> q_f32 = aie::add(q_acc0.to_vector<float>(), q_acc1.to_vector<float>());
        const aie::vector<float, 32> scaled = aie::mul(s_g, q_f32);
        acc = aie::add(acc, scaled);
    }

    aie::store_v(acc_io, acc);
}

void q8nx_store_bf16_32(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(acc_in));
    aie::store_v(y_out, tmp.to_vector<bfloat16>());
}

}  // extern "C"
