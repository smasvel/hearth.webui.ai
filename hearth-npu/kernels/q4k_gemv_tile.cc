// Vectorized AIE2P (AMD XDNA2) FLM Q4_K (32x256 q4k_block_t, 4736 B/chunk) dequant + GEMV kernel.
// Milestone 5: 100% SIMD nibble unpacking (2 columns / 32 packed bytes per iteration using
// aie::bit_and + aie::downshift + aie::interleave_zip) — zero scalar byte loops!
//
// Chunk layout (4736 bytes, 64-byte aligned):
//   [0..255]     uint8_t  scales[8][32]  (8 groups x 32 rows)
//   [256..511]   uint8_t  mins[8][32]    (8 groups x 32 rows)
//   [512..4607]  uint8_t  qs[256][16]    (256 cols x 16 nibble-pair bytes: lo=even row, hi=odd row)
//   [4608..4671] bfloat16 S[32]          (super-block scale per row)
//   [4672..4735] bfloat16 M[32]          (negated super-block min per row; kernel ADDS M * m)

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

static inline aie::vector<bfloat16, 32> u8_to_bf16(const aie::vector<uint8_t, 32> &vu) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::to_float(vu));
    return tmp.to_vector<bfloat16>();
}

}  // namespace

extern "C" {

void q4k_zero_acc32(float *__restrict acc_out) {
    const aie::vector<float, 32> z = aie::zeros<float, 32>();
    aie::store_v(acc_out, z);
}

void q4k_gemv_chunk_32x256(const int8_t *__restrict chunk_i8,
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

    for (int g = 0; g < 8; ++g) {
        const aie::vector<float, 32> t_g = aie::mul(S_vec, load_u8_as_f32(scales + g * 32));
        const aie::vector<float, 32> u_g = aie::mul(M_vec, load_u8_as_f32(mins + g * 32));

        aie::accum<accfloat, 32> q_acc = aie::zeros<accfloat, 32>();
        float sum_x = 0.0f;
        const int col_base = g * 32;

        // Process 2 columns (32 packed bytes = 64 nibbles) per SIMD iteration.
        for (int c = 0; c < 32; c += 2) {
            const bfloat16 x0 = x_256[col_base + c];
            const bfloat16 x1 = x_256[col_base + c + 1];
            sum_x += static_cast<float>(x0) + static_cast<float>(x1);

            const aie::vector<uint8_t, 32> packed = aie::load_v<32>(qs + (col_base + c) * 16);
            const aie::vector<uint8_t, 32> lo = aie::bit_and(packed, mask_lo);
            const aie::vector<uint8_t, 32> hi = aie::downshift(packed, 4);
            // interleave_zip(lo, hi):
            //   .first  = [lo[0], hi[0], ..., lo[15], hi[15]] -> column c   (32 rows)
            //   .second = [lo[16], hi[16], ..., lo[31], hi[31]] -> column c+1 (32 rows)
            const auto zipped = aie::interleave_zip(lo, hi, 1);

            q_acc = aie::mac(q_acc, u8_to_bf16(zipped.first), x0);
            q_acc = aie::mac(q_acc, u8_to_bf16(zipped.second), x1);
        }

        const aie::vector<float, 32> q_f32 = q_acc.to_vector<float>();
        const aie::vector<float, 32> scaled = aie::mul(t_g, q_f32);
        const aie::vector<float, 32> offset = aie::mul(u_g, sum_x);
        acc = aie::add(acc, aie::add(scaled, offset));
    }

    aie::store_v(acc_io, acc);
}

void q4k_store_bf16_32(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(acc_in));
    aie::store_v(y_out, tmp.to_vector<bfloat16>());
}

}  // extern "C"
