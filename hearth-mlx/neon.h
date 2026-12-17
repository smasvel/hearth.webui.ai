// Decode sixteen adjacent K-quant weights for a projection or prompt tile.
#include <arm_neon.h>

#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
// Split activations into three signed bytes with a shared block scale.
struct Activations {
  int8x16_t digits[16][3];
  float unit;
  float sums[8];
};
inline void split_input(const float *x, Activations &a) {
  float32x4_t peak = {};
  for (int i = 0; i < 256; i += 4)
    peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + i)));
  float maximum = vmaxvq_f32(peak);
  a.unit = maximum / 127.f;
  float inverse = maximum > 0 ? 127.f / maximum : 0;
  for (int i = 0; i < 16; ++i) {
    float32x4_t r[4], sum = {};
    for (int j = 0; j < 4; ++j) {
      auto v = vld1q_f32(x + 16 * i + 4 * j);
      sum = vaddq_f32(sum, v);
      r[j] = vmulq_n_f32(v, inverse);
    }
    if (i % 2 == 0)
      a.sums[i / 2] = 0;
    a.sums[i / 2] += vaddvq_f32(sum);
    for (int t = 0; t < 3; ++t) {
      int16x4_t half[4];
      for (int j = 0; j < 4; ++j) {
        auto digit = vcvtnq_s32_f32(r[j]);
        half[j] = vmovn_s32(digit);
        r[j] = vmulq_n_f32(vsubq_f32(r[j], vcvtq_f32_s32(digit)), 254.f);
      }
      a.digits[i][t] = vcombine_s8(vmovn_s16(vcombine_s16(half[0], half[1])),
                                   vmovn_s16(vcombine_s16(half[2], half[3])));
    }
  }
}
#endif

template <int K, int Size, int Batch>
inline void neon_row(BYTES p, const float *x, int blocks, float *dst, int rows
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
                     ,
                     const Activations *input = nullptr
#endif
) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
  float result = 0;
#endif
  float32x4_t acc[Batch == 2 ? 8 : 4] = {};
  for (int i = 0; i < blocks; ++i, p += Size) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
    int32x4_t total[3] = {};
    float offset_sum = 0;
#endif
    float d = scale16(p + (K == 14 ? 208 : 0));
    float m = K == 14 ? 0 : scale16(p + 2);
#pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
      float scale = d, bias = 0;
      if constexpr (K != 14) {
        int a = p[4 + (g & 3)], b = p[8 + (g & 3)], c = p[12 + (g & 3)];
        scale *= g < 4 ? a & 63 : (c & 15) | ((a >> 6) << 4);
        bias = -m * (g < 4 ? b & 63 : (c >> 4) | ((b >> 6) << 4));
      }
      for (int j = 0; j < 32; j += 16) {
        uint8x16_t q;
        if constexpr (K == 14) {
          auto lo = vld1q_u8(p + (g / 4) * 64 + (g & 1) * 32 + j);
          auto hi = vld1q_u8(p + 128 + (g / 4) * 32 + j);
          if (g & 2)
            lo = vshrq_n_u8(lo, 4);
          hi = vshlq_u8(hi, vdupq_n_s8(4 - 2 * (g & 3)));
          q = vorrq_u8(vandq_u8(lo, vdupq_n_u8(15)),
                       vandq_u8(hi, vdupq_n_u8(48)));
          scale = d * int8_t(p[192 + 2 * g + j / 16]);
          bias = -32 * scale;
        } else {
          auto lo = vld1q_u8(p + (K == 12 ? 16 : 48) + (g / 2) * 32 + j);
          q = g & 1 ? vshrq_n_u8(lo, 4) : vandq_u8(lo, vdupq_n_u8(15));
          if constexpr (K == 13) {
            auto hi = vshlq_u8(vld1q_u8(p + 16 + j), vdupq_n_s8(4 - g));
            q = vorrq_u8(q, vandq_u8(hi, vdupq_n_u8(16)));
          }
        }
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
        if constexpr (Batch == 1) {
          auto levels = vreinterpretq_s8_u8(q);
          if (K == 14)
            levels = vsubq_s8(levels, vdupq_n_s8(32));
          int factor = K == 14 ? int8_t(p[192 + 2 * g + j / 16])
                               : (g < 4 ? p[4 + g] & 63
                                        : (p[8 + g] & 15) | ((p[g] >> 6) << 4));
          if (K != 14 && !j)
            offset_sum += bias * input[i].sums[g];
          for (int t = 0; t < 3; ++t) {
            auto dot = vdotq_s32(vdupq_n_s32(0), levels,
                                 input[i].digits[2 * g + j / 16][t]);
            total[t] = vmlaq_n_s32(total[t], dot, factor);
          }
          continue;
        }
#endif
        auto a = vmovl_u8(vget_low_u8(q)), b = vmovl_high_u8(q);
        uint32x4_t parts[] = {vmovl_u16(vget_low_u16(a)), vmovl_high_u16(a),
                              vmovl_u16(vget_low_u16(b)), vmovl_high_u16(b)};
        for (int l = 0; l < 4; ++l) {
          auto levels = vcvtq_f32_u32(parts[l]);
          auto weights = vfmaq_n_f32(vdupq_n_f32(bias), levels, scale);
          int offset = 256 * i + 32 * g + j + 4 * l;
          if constexpr (Batch == 0) {
            vst1q_f32(dst + offset, weights);
          } else {
            for (int t = 0; t < Batch; ++t)
              acc[4 * t + l] =
                  vfmaq_f32(acc[4 * t + l], weights,
                            vld1q_f32(x + offset + 256 * t * blocks));
          }
        }
      }
    }
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
    if constexpr (Batch == 1) {
      float dot = vaddvq_s32(total[0]) +
                  (vaddvq_s32(total[1]) + vaddvq_s32(total[2]) / 254.f) / 254.f;
      result += d * input[i].unit * dot + offset_sum;
    }
#endif
  }
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
  if constexpr (Batch == 1) {
    *dst = result;
    return;
  }
#endif
  for (int t = 0; t < Batch; ++t) {
    auto a = acc + 4 * t;
    dst[t * rows] =
        vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
  }
}
