// Milestone 7: Host-pre-quantized AIE2P (AMD XDNA2) FLM Q8NX (32x256, 8704 B/chunk) GEMV kernel.
// Host quantizes x[2048] ONCE per projection into per-32-group int16 + float scale,
// eliminating 32x redundant FP32 reduce_max / divide / to_fixed across all 32 AIE2P cores!
//
// Input `x_half_bytes` (2,176 B per 1024-col half, 64-byte aligned):
//   [0..2047]     int16_t xq[1024]     (4 chunks x 8 groups x 32 cols)
//   [2048..2175]  float   x_scales[32] (4 chunks x 8 groups)

#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {

static inline aie::vector<float, 32> load_bf16_as_f32(const bfloat16 *__restrict ptr) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(ptr));
    return tmp.to_vector<float>();
}

static inline void q8nx_m7_gemv_chunk(const int8_t *__restrict chunk_i8,
                                      const int16_t *__restrict xq_256,
                                      const float *__restrict x_scales_8,
                                      aie::vector<float, 32> &acc) {
    const bfloat16 *__restrict scales = reinterpret_cast<const bfloat16 *>(chunk_i8);
    const int8_t *__restrict quants = chunk_i8 + 512;

    for (int g = 0; g < 8; ++g) {
        const float xs = x_scales_8[g];
        if (xs == 0.0f) continue;

        const int16_t *__restrict xg = xq_256 + g * 32;
        const int8_t *__restrict qbase = quants + g * 32 * 32;

        aie::accum<acc32, 32> a0 = aie::zeros<acc32, 32>();
        aie::accum<acc32, 32> a1 = aie::zeros<acc32, 32>();
        aie::accum<acc32, 32> a2 = aie::zeros<acc32, 32>();
        aie::accum<acc32, 32> a3 = aie::zeros<acc32, 32>();

        // 4-column unrolled pure integer SIMD MAC (2 x 512-bit weight loads per iter)
        for (int c = 0; c < 32; c += 4) {
            const aie::vector<int8_t, 64> q01 = aie::load_v<64>(qbase + c * 32);
            const aie::vector<int8_t, 64> q23 = aie::load_v<64>(qbase + (c + 2) * 32);
            a0 = aie::mac(a0, q01.extract<32>(0), xg[c + 0]);
            a1 = aie::mac(a1, q01.extract<32>(1), xg[c + 1]);
            a2 = aie::mac(a2, q23.extract<32>(0), xg[c + 2]);
            a3 = aie::mac(a3, q23.extract<32>(1), xg[c + 3]);
        }

        const aie::vector<int32_t, 32> s01 = aie::add(a0.to_vector<int32_t>(), a1.to_vector<int32_t>());
        const aie::vector<int32_t, 32> s23 = aie::add(a2.to_vector<int32_t>(), a3.to_vector<int32_t>());
        const aie::vector<float, 32> q_f32 = aie::to_float(aie::add(s01, s23));
        const aie::vector<float, 32> s_g = aie::mul(load_bf16_as_f32(scales + g * 32), xs);
        const aie::vector<float, 32> scaled = aie::mul(s_g, q_f32);
        acc = aie::add(acc, scaled);
    }
}

}  // namespace

extern "C" {

void q8nx_m7_zero_acc32(float *__restrict acc_out) {
    aie::store_v(acc_out, aie::zeros<float, 32>());
}

void q8nx_m7_gemv_4chunks(const int8_t *__restrict w_4chunks,
                          const int8_t *__restrict x_half_bytes,
                          float *__restrict acc_io) {
    const int16_t *__restrict xq = reinterpret_cast<const int16_t *>(x_half_bytes);
    const float *__restrict x_scales = reinterpret_cast<const float *>(x_half_bytes + 2048);
    aie::vector<float, 32> acc = aie::load_v<32>(acc_io);
    for (int k = 0; k < 4; ++k) {
        q8nx_m7_gemv_chunk(w_4chunks + k * 8704, xq + k * 256, x_scales + k * 8, acc);
    }
    aie::store_v(acc_io, acc);
}

void q8nx_m7_store_bf16_32(const float *__restrict acc_in, bfloat16 *__restrict y_out) {
    aie::accum<accfloat, 32> tmp;
    tmp.from_vector(aie::load_v<32>(acc_in));
    aie::store_v(y_out, tmp.to_vector<bfloat16>());
}

}  // extern "C"
