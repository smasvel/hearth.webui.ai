// Milestone 5: Pure C++20 40-layer Qwen4-35B-A3B (`qwen4exp`) autoregressive inference runner.
// Zero-copy mmap of `model.q4nx` + pread `ple_table.safetensors` + OpenMP AVX2/AVX-512 host ops
// + double-buffered 16-core & 32-core AIE2P NPU kernels via `hearth_npu_pool`.

#include "hearth_npu.h"
#ifdef HEARTH_NPU_HAS_VULKAN
#include "vk_igpu.h"
#include "vk_decode.h"
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

constexpr int kNumLayers = 40;
constexpr int kHidden = 2048;
constexpr int kHcMult = 4;
constexpr int kHcDim = kHidden * kHcMult;  // 8192
constexpr int kHcLowRank = 256;
constexpr int kNumExperts = 256;
constexpr int kTopKExperts = 8;
constexpr int kMoeInter = 512;
constexpr int kRopeDim = 64;
constexpr float kRopeTheta = 10000000.0f;
constexpr float kRmsEps = 1e-6f;
constexpr int kVocabSize = 248320;
constexpr size_t kQ4kChunkBytes = 4736;
constexpr size_t kQ8nxChunkBytes = 8704;

constexpr float kIq4nlTable[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

void write_err_q4(char *buf, size_t len, const std::string &msg) {
    if (!buf || len == 0) return;
    std::strncpy(buf, msg.c_str(), len - 1);
    buf[len - 1] = '\0';
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            f_bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x03FFu;
            f_bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &f_bits, sizeof(f));
    return f;
}

inline float silu_f(float x) {
    float xc = std::max(-40.0f, std::min(40.0f, x));
    return xc / (1.0f + std::exp(-xc));
}

inline float sigmoid_f(float x) {
    float xc = std::max(-40.0f, std::min(40.0f, x));
    return 1.0f / (1.0f + std::exp(-xc));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -40.0f) return 0.0f;
    return std::log1p(std::exp(x));
}

void rms_norm_vec(const float *x, const float *w, float *out, int n, float eps = kRmsEps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void matvec_f32(const float *W, const float *x, float *y, int rows, int cols) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (rows >= 256)
#endif
    for (int r = 0; r < rows; ++r) {
        const float *wr = W + static_cast<size_t>(r) * cols;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int c = 0;
        for (; c + 3 < cols; c += 4) {
            acc0 += wr[c] * x[c];
            acc1 += wr[c + 1] * x[c + 1];
            acc2 += wr[c + 2] * x[c + 2];
            acc3 += wr[c + 3] * x[c + 3];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; c < cols; ++c) sum += wr[c] * x[c];
        y[r] = sum;
    }
}

void matvec_f32_batch(const float *W, const float *X_flat, float *Y_flat, int M, int rows, int cols) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (rows >= 64)
#endif
    for (int r = 0; r < rows; ++r) {
        const float *wr = W + static_cast<size_t>(r) * cols;
        for (int m = 0; m < M; ++m) {
            const float *xm = X_flat + static_cast<size_t>(m) * cols;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            for (; c + 31 < cols; c += 32) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c), _mm512_loadu_ps(xm + c), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c + 16), _mm512_loadu_ps(xm + c + 16), a1);
            }
            float sum = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#else
            float sum = 0.0f;
#endif
            for (; c < cols; ++c) sum += wr[c] * xm[c];
            Y_flat[static_cast<size_t>(m) * rows + r] = sum;
        }
    }
}

void f32_to_bf16_vec(const float *src, uint16_t *dst, int n) {
    int i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 31 < n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512(dst + i, reinterpret_cast<__m512i>(bh));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

void bf16_to_f32_vec(const uint16_t *src, float *dst, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
        _mm512_storeu_ps(dst + i, f);
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

void matvec_bf16(const uint16_t *W, const float *x, float *y, int rows, int cols) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    alignas(64) uint16_t x_bf16_stack[kHcDim];
    std::vector<uint16_t> x_bf16_heap;
    uint16_t *x_bf16 = x_bf16_stack;
    if (cols > kHcDim) {
        x_bf16_heap.resize(static_cast<size_t>(cols));
        x_bf16 = x_bf16_heap.data();
    }
    f32_to_bf16_vec(x, x_bf16, cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (rows >= 256)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t *wr = W + static_cast<size_t>(r) * cols;
        int c = 0;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (; c + 63 < cols; c += 64) {
            __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + c));
            __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + c + 32));
            __m512bh x0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16 + c));
            __m512bh x1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16 + c + 32));
            acc0 = _mm512_dpbf16_ps(acc0, w0, x0);
            acc1 = _mm512_dpbf16_ps(acc1, w1, x1);
        }
        for (; c + 31 < cols; c += 32) {
            __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + c));
            __m512bh x0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16 + c));
            acc0 = _mm512_dpbf16_ps(acc0, w0, x0);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; c < cols; ++c) sum += bf16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (rows >= 256)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t *wr = W + static_cast<size_t>(r) * cols;
        int c = 0;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (; c + 31 < cols; c += 32) {
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + c));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + c + 16));
            __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
            __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
            acc0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(x + c), acc0);
            acc1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + c + 16), acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
        float sum = 0.0f;
#endif
        for (; c < cols; ++c) sum += bf16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
#endif
}

// Batched BF16 GEMM (M <= 16): loads each weight row ONCE across all M tokens using native Zen 5 `_mm512_dpbf16_ps`!
void gemm_bf16_batch(const uint16_t *W, const float *X_flat, float *Y_flat, int M, int rows, int cols) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    std::vector<uint16_t> X_bf16(static_cast<size_t>(M) * cols);
    for (int m = 0; m < M; ++m) {
        f32_to_bf16_vec(X_flat + static_cast<size_t>(m) * cols, X_bf16.data() + static_cast<size_t>(m) * cols, cols);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (rows >= 64)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t *wr = W + static_cast<size_t>(r) * cols;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cnt = std::min(8, M - m0);
            __m512 acc[8];
            for (int j = 0; j < cnt; ++j) acc[j] = _mm512_setzero_ps();
            int c = 0;
            for (; c + 31 < cols; c += 32) {
                __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + c));
                for (int j = 0; j < cnt; ++j) {
                    __m512bh xj = reinterpret_cast<__m512bh>(_mm512_loadu_si512(X_bf16.data() + static_cast<size_t>(m0 + j) * cols + c));
                    acc[j] = _mm512_dpbf16_ps(acc[j], w0, xj);
                }
            }
            for (int j = 0; j < cnt; ++j) {
                float sum = _mm512_reduce_add_ps(acc[j]);
                const float *xm = X_flat + static_cast<size_t>(m0 + j) * cols;
                for (int cc = c; cc < cols; ++cc) sum += bf16_to_f32(wr[cc]) * xm[cc];
                Y_flat[static_cast<size_t>(m0 + j) * rows + r] = sum;
            }
        }
    }
#else
    for (int m = 0; m < M; ++m) {
        matvec_bf16(W, X_flat + static_cast<size_t>(m) * cols, Y_flat + static_cast<size_t>(m) * rows, rows, cols);
    }
#endif
}

// Host pre-quantizer for Milestone 7 `q8nx_1024_m7` (M=1, 4,352 B: 2 halves x [int16[1024] + float[32]]).
void pack_x_q8nx_m7_i16(const float *x_2048, uint8_t *out_4352) {
    for (int h = 0; h < 2; ++h) {
        uint8_t *dst = out_4352 + h * 2176;
        auto *xq = reinterpret_cast<int16_t *>(dst);
        auto *xs = reinterpret_cast<float *>(dst + 2048);
        for (int k = 0; k < 4; ++k) {
            for (int g = 0; g < 8; ++g) {
                const float *xg = x_2048 + ((h * 4 + k) * 8 + g) * 32;
                float amax = 0.0f;
                for (int c = 0; c < 32; ++c) amax = std::max(amax, std::abs(xg[c]));
                int16_t *qdst = xq + (k * 8 + g) * 32;
                if (amax == 0.0f) {
                    xs[k * 8 + g] = 0.0f;
                    std::memset(qdst, 0, 32 * sizeof(int16_t));
                } else {
                    const float inv_s = 32767.0f / amax;
                    xs[k * 8 + g] = amax * (1.0f / 32767.0f);
                    for (int c = 0; c < 32; ++c) {
                        int v = static_cast<int>(std::lrintf(xg[c] * inv_s));
                        qdst[c] = static_cast<int16_t>(std::max(-32767, std::min(32767, v)));
                    }
                }
            }
        }
    }
}

// Host pre-quantizer for Milestone 7 `q8nx_gemm_m16_m7` (M<=16, 36,864 B: 2 halves x [int8[16*1024] + float[16*32]]).
void pack_x_q8nx_m16_i8(const float *X_flat, int M, uint8_t *out_36864) {
    std::memset(out_36864, 0, 36864);
    for (int h = 0; h < 2; ++h) {
        uint8_t *dst = out_36864 + h * 18432;
        auto *xq_base = reinterpret_cast<int8_t *>(dst);
        auto *xs_base = reinterpret_cast<float *>(dst + 16384);
        for (int k = 0; k < 4; ++k) {
            for (int g = 0; g < 8; ++g) {
                int8_t *xg_ptr = xq_base + (k * 8 + g) * (4 * 2 * 64);
                float *sg_ptr = xs_base + (k * 8 + g) * 16;
                const int col_off = ((h * 4 + k) * 8 + g) * 32;
                for (int m = 0; m < M; ++m) {
                    const float *xm = X_flat + static_cast<size_t>(m) * kHidden + col_off;
                    float amax = 0.0f;
                    for (int c = 0; c < 32; ++c) amax = std::max(amax, std::abs(xm[c]));
                    if (amax == 0.0f) {
                        sg_ptr[m] = 0.0f;
                        continue;
                    }
                    const float inv_s = 127.0f / amax;
                    sg_ptr[m] = amax * (1.0f / 127.0f);
                    const int m_half = m >> 3;
                    const int m_in_8 = m & 7;
                    for (int k8 = 0; k8 < 4; ++k8) {
                        int8_t *blk = xg_ptr + (k8 * 2 + m_half) * 64 + m_in_8 * 8;
                        for (int cc = 0; cc < 8; ++cc) {
                            int v = static_cast<int>(std::lrintf(xm[k8 * 8 + cc] * inv_s));
                            blk[cc] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
                        }
                    }
                }
            }
        }
    }
}

// Single row-block (32 rows x kc*256 cols) Zen 5 AVX-512 VNNI (`vpdpwssd`) evaluator over FLM Q8NX.
// Uses host-pre-quantized int16 `xq` (256*kc) + float `xs` (8*kc) -> 32 MACs per `vpdpwssd` instruction!
inline void quantize_x_i16_sum(const float *x, int kc, int16_t *xq_out, float *xs_out, float *xsum_out) {
    for (int k = 0; k < kc; ++k) {
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            const float *xg = xk + g * 32;
            float amax = 0.0f, s = 0.0f;
            for (int c = 0; c < 32; ++c) {
                s += xg[c];
                const float a = std::fabs(xg[c]);
                if (a > amax) amax = a;
            }
            if (xsum_out) xsum_out[k * 8 + g] = s;
            int16_t *qd = xq_out + (k * 8 + g) * 32;
            if (amax == 0.0f) {
                xs_out[k * 8 + g] = 0.0f;
                std::memset(qd, 0, 32 * sizeof(int16_t));
            } else {
                const float inv_s = 32767.0f / amax;
                xs_out[k * 8 + g] = amax * (1.0f / 32767.0f);
                for (int c = 0; c < 32; ++c) {
                    const int v = static_cast<int>(std::lrintf(xg[c] * inv_s));
                    qd[c] = static_cast<int16_t>(v > 32767 ? 32767 : (v < -32767 ? -32767 : v));
                }
            }
        }
    }
}

inline void q8nx_rb_eval_vnni(const uint8_t *raw, int r, int kc,
                              const int16_t *xq, const float *xs, float *y_dst32) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512 acc_lo = _mm512_setzero_ps();
    __m512 acc_hi = _mm512_setzero_ps();
    const __m512i perm_lo_sc = _mm512_set_epi32(27,26,25,24, 19,18,17,16, 11,10,9,8, 3,2,1,0);
    const __m512i perm_hi_sc = _mm512_set_epi32(31,30,29,28, 23,22,21,20, 15,14,13,12, 7,6,5,4);
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
        if (k + 1 < kc) _mm_prefetch(reinterpret_cast<const char *>(blk + kQ8nxChunkBytes), _MM_HINT_T0);
        const auto *scales = reinterpret_cast<const uint16_t *>(blk);
        const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
        for (int g = 0; g < 8; ++g) {
            const float xsg = xs[k * 8 + g];
            if (xsg == 0.0f) continue;
            const int16_t *xg = xq + (k * 8 + g) * 32;
            const int8_t *qbase = quants + g * 32 * 32;
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i b0 = _mm512_setzero_si512();
            __m512i b1 = _mm512_setzero_si512();
            for (int c = 0; c < 32; c += 4) {
                const uint32_t x01 = static_cast<uint16_t>(xg[c]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[c + 1])) << 16);
                const uint32_t x23 = static_cast<uint16_t>(xg[c + 2]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[c + 3])) << 16);
                const __m512i vx01 = _mm512_set1_epi32(static_cast<int>(x01));
                const __m512i vx23 = _mm512_set1_epi32(static_cast<int>(x23));
                const __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 0) * 32)));
                const __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 1) * 32)));
                const __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 2) * 32)));
                const __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 3) * 32)));
                a0 = _mm512_dpwssd_epi32(a0, _mm512_unpacklo_epi16(w0, w1), vx01);
                a1 = _mm512_dpwssd_epi32(a1, _mm512_unpackhi_epi16(w0, w1), vx01);
                b0 = _mm512_dpwssd_epi32(b0, _mm512_unpacklo_epi16(w2, w3), vx23);
                b1 = _mm512_dpwssd_epi32(b1, _mm512_unpackhi_epi16(w2, w3), vx23);
            }
            const __m512 q_lo = _mm512_cvtepi32_ps(_mm512_add_epi32(a0, b0));
            const __m512 q_hi = _mm512_cvtepi32_ps(_mm512_add_epi32(a1, b1));
            const uint16_t *sg = scales + g * 32;
            const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg))), 16));
            const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg + 16))), 16));
            const __m512 vxs = _mm512_set1_ps(xsg);
            const __m512 s_lo = _mm512_mul_ps(_mm512_permutex2var_ps(s0, perm_lo_sc, s1), vxs);
            const __m512 s_hi = _mm512_mul_ps(_mm512_permutex2var_ps(s0, perm_hi_sc, s1), vxs);
            acc_lo = _mm512_fmadd_ps(q_lo, s_lo, acc_lo);
            acc_hi = _mm512_fmadd_ps(q_hi, s_hi, acc_hi);
        }
    }
    const __m512i out_perm0 = _mm512_set_epi32(23,22,21,20, 7,6,5,4, 19,18,17,16, 3,2,1,0);
    const __m512i out_perm1 = _mm512_set_epi32(31,30,29,28, 15,14,13,12, 27,26,25,24, 11,10,9,8);
    _mm512_storeu_ps(y_dst32,      _mm512_permutex2var_ps(acc_lo, out_perm0, acc_hi));
    _mm512_storeu_ps(y_dst32 + 16, _mm512_permutex2var_ps(acc_lo, out_perm1, acc_hi));
#else
    (void)raw; (void)r; (void)kc; (void)xq; (void)xs; (void)y_dst32;
#endif
}

// Single row-block (32 rows x kc*256 cols) Zen 5 AVX-512 evaluator over FLM Q8NX.
inline void q8nx_rb_eval_cpu(const uint8_t *raw, int r, int kc, const float *x, float *y_dst32) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
        if (k + 1 < kc) _mm_prefetch(reinterpret_cast<const char *>(blk + kQ8nxChunkBytes), _MM_HINT_T0);
        const auto *scales = reinterpret_cast<const uint16_t *>(blk);
        const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            __m512 q0 = _mm512_setzero_ps();
            __m512 q1 = _mm512_setzero_ps();
            const int8_t *qbase = quants + g * 32 * 32;
            for (int c = 0; c < 32; c += 2) {
                __m512 vxc0 = _mm512_set1_ps(xk[g * 32 + c]);
                __m512 vxc1 = _mm512_set1_ps(xk[g * 32 + c + 1]);
                __m128i b00 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 32));
                __m128i b01 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 32 + 16));
                __m128i b10 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 1) * 32));
                __m128i b11 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 1) * 32 + 16));
                q0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b00)), vxc0, q0);
                q1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b01)), vxc0, q1);
                q0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b10)), vxc1, q0);
                q1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b11)), vxc1, q1);
            }
            const uint16_t *sg = scales + g * 32;
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg))), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg + 16))), 16));
            acc0 = _mm512_fmadd_ps(q0, s0, acc0);
            acc1 = _mm512_fmadd_ps(q1, s1, acc1);
        }
    }
    _mm512_storeu_ps(y_dst32, acc0);
    _mm512_storeu_ps(y_dst32 + 16, acc1);
#else
    alignas(64) float acc[32] = {0.0f};
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
        const auto *scales = reinterpret_cast<const uint16_t *>(blk);
        const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            alignas(64) float qacc[32] = {0.0f};
            for (int c = 0; c < 32; ++c) {
                const float xc = xk[g * 32 + c];
                const int8_t *qcol = quants + (g * 32 + c) * 32;
                for (int rr = 0; rr < 32; ++rr) qacc[rr] += static_cast<float>(qcol[rr]) * xc;
            }
            const uint16_t *sg = scales + g * 32;
            for (int rr = 0; rr < 32; ++rr) acc[rr] += qacc[rr] * bf16_to_f32(sg[rr]);
        }
    }
    std::memcpy(y_dst32, acc, 32 * sizeof(float));
#endif
}

// Fast Zen 5 AVX-512 VNNI OpenMP CPU matvec directly over unmodified FLM Q8NX `(rb, kc, 8704)` blocks.
void q8nx_matvec_cpu(const uint8_t *raw, int rb, int kc, const float *x, float *y_out) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (kc <= 64) {
        alignas(64) int16_t xq[16384];
        alignas(64) float xs[512];
        quantize_x_i16_sum(x, kc, xq, xs, nullptr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
        for (int r = 0; r < rb; ++r) {
            q8nx_rb_eval_vnni(raw, r, kc, xq, xs, y_out + r * 32);
        }
        return;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < rb; ++r) {
        q8nx_rb_eval_cpu(raw, r, kc, x, y_out + r * 32);
    }
}

// Batched row-block Q8NX evaluator (M <= 16 tokens sharing ONE pass over row-block r's weights!).
inline void q8nx_gemm_rb_cpu(const uint8_t *raw, int r, int kc, const float *X_flat, int in_dim,
                             int M, float *Y_flat, int out_dim) {
#if defined(__AVX512F__)
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cnt = std::min(8, M - m0);
        __m512 acc0[8], acc1[8];
        for (int j = 0; j < cnt; ++j) { acc0[j] = _mm512_setzero_ps(); acc1[j] = _mm512_setzero_ps(); }
        for (int k = 0; k < kc; ++k) {
            const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
            const auto *scales = reinterpret_cast<const uint16_t *>(blk);
            const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
            for (int g = 0; g < 8; ++g) {
                __m512 q0[8], q1[8];
                for (int j = 0; j < cnt; ++j) { q0[j] = _mm512_setzero_ps(); q1[j] = _mm512_setzero_ps(); }
                const int8_t *qbase = quants + g * 32 * 32;
                const int col_base = k * 256 + g * 32;
                for (int c = 0; c < 32; ++c) {
                    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 32));
                    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 32 + 16));
                    __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b0));
                    __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b1));
                    for (int j = 0; j < cnt; ++j) {
                        __m512 vxc = _mm512_set1_ps(X_flat[static_cast<size_t>(m0 + j) * in_dim + col_base + c]);
                        q0[j] = _mm512_fmadd_ps(w0, vxc, q0[j]);
                        q1[j] = _mm512_fmadd_ps(w1, vxc, q1[j]);
                    }
                }
                const uint16_t *sg = scales + g * 32;
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg))), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg + 16))), 16));
                for (int j = 0; j < cnt; ++j) {
                    acc0[j] = _mm512_fmadd_ps(q0[j], s0, acc0[j]);
                    acc1[j] = _mm512_fmadd_ps(q1[j], s1, acc1[j]);
                }
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float *dst = Y_flat + static_cast<size_t>(m0 + j) * out_dim + r * 32;
            _mm512_storeu_ps(dst, acc0[j]);
            _mm512_storeu_ps(dst + 16, acc1[j]);
        }
    }
#else
    for (int m = 0; m < M; ++m) {
        q8nx_rb_eval_cpu(raw, r, kc, X_flat + static_cast<size_t>(m) * in_dim,
                         Y_flat + static_cast<size_t>(m) * out_dim + r * 32);
    }
#endif
}

// Batched AVX-512 VNNI (`vpdpwssd`) row-block Q8NX evaluator (6 tokens per weight pass!).
inline void q8nx_gemm_rb_vnni(const uint8_t *raw, int r, int kc,
                              const int16_t *XQ_flat, int xq_stride,
                              const float *XS_flat, int xs_stride,
                              int M, float *Y_flat, int out_dim) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i perm_lo_sc = _mm512_set_epi32(27,26,25,24, 19,18,17,16, 11,10,9,8, 3,2,1,0);
    const __m512i perm_hi_sc = _mm512_set_epi32(31,30,29,28, 23,22,21,20, 15,14,13,12, 7,6,5,4);
    const __m512i out_perm0 = _mm512_set_epi32(23,22,21,20, 7,6,5,4, 19,18,17,16, 3,2,1,0);
    const __m512i out_perm1 = _mm512_set_epi32(31,30,29,28, 15,14,13,12, 27,26,25,24, 11,10,9,8);

    for (int m0 = 0; m0 < M; m0 += 6) {
        const int cnt = std::min(6, M - m0);
        __m512 acc_lo[6], acc_hi[6];
        for (int j = 0; j < cnt; ++j) { acc_lo[j] = _mm512_setzero_ps(); acc_hi[j] = _mm512_setzero_ps(); }
        for (int k = 0; k < kc; ++k) {
            const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
            if (k + 1 < kc) _mm_prefetch(reinterpret_cast<const char *>(blk + kQ8nxChunkBytes), _MM_HINT_T0);
            const auto *scales = reinterpret_cast<const uint16_t *>(blk);
            const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
            for (int g = 0; g < 8; ++g) {
                const int gidx = k * 8 + g;
                const int8_t *qbase = quants + g * 32 * 32;
                __m512i a0[6], a1[6];
                for (int j = 0; j < cnt; ++j) { a0[j] = _mm512_setzero_si512(); a1[j] = _mm512_setzero_si512(); }
                for (int c = 0; c < 32; c += 2) {
                    const __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 0) * 32)));
                    const __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qbase + (c + 1) * 32)));
                    const __m512i wlo = _mm512_unpacklo_epi16(w0, w1);
                    const __m512i whi = _mm512_unpackhi_epi16(w0, w1);
                    for (int j = 0; j < cnt; ++j) {
                        const int16_t *xg = XQ_flat + static_cast<size_t>(m0 + j) * xq_stride + gidx * 32 + c;
                        const uint32_t x01 = static_cast<uint16_t>(xg[0]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[1])) << 16);
                        const __m512i vx01 = _mm512_set1_epi32(static_cast<int>(x01));
                        a0[j] = _mm512_dpwssd_epi32(a0[j], wlo, vx01);
                        a1[j] = _mm512_dpwssd_epi32(a1[j], whi, vx01);
                    }
                }
                const uint16_t *sg = scales + g * 32;
                const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg))), 16));
                const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sg + 16))), 16));
                const __m512 s_lo = _mm512_permutex2var_ps(s0, perm_lo_sc, s1);
                const __m512 s_hi = _mm512_permutex2var_ps(s0, perm_hi_sc, s1);
                for (int j = 0; j < cnt; ++j) {
                    const __m512 vxs = _mm512_set1_ps(XS_flat[static_cast<size_t>(m0 + j) * xs_stride + gidx]);
                    acc_lo[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0[j]), _mm512_mul_ps(s_lo, vxs), acc_lo[j]);
                    acc_hi[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1[j]), _mm512_mul_ps(s_hi, vxs), acc_hi[j]);
                }
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float *dst = Y_flat + static_cast<size_t>(m0 + j) * out_dim + r * 32;
            _mm512_storeu_ps(dst,      _mm512_permutex2var_ps(acc_lo[j], out_perm0, acc_hi[j]));
            _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(acc_lo[j], out_perm1, acc_hi[j]));
        }
    }
#else
    (void)raw; (void)r; (void)kc; (void)XQ_flat; (void)xq_stride; (void)XS_flat; (void)xs_stride;
    (void)M; (void)Y_flat; (void)out_dim;
#endif
}

void q8nx_gemm_cpu_batch(const uint8_t *raw, int rb, int kc, const float *X_flat, int in_dim,
                         int M, float *Y_flat, int out_dim) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int xs_stride = kc * 8;
    std::vector<int16_t> XQ(static_cast<size_t>(M) * in_dim);
    std::vector<float> XS(static_cast<size_t>(M) * xs_stride);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        quantize_x_i16_sum(X_flat + static_cast<size_t>(m) * in_dim, kc,
                           XQ.data() + static_cast<size_t>(m) * in_dim,
                           XS.data() + static_cast<size_t>(m) * xs_stride,
                           nullptr);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < rb; ++r) {
        q8nx_gemm_rb_vnni(raw, r, kc, XQ.data(), in_dim, XS.data(), xs_stride, M, Y_flat, out_dim);
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < rb; ++r) {
        q8nx_gemm_rb_cpu(raw, r, kc, X_flat, in_dim, M, Y_flat, out_dim);
    }
#endif
}

// Zero-stack-deinterleave Zen 5 AVX-512 FLM Q4_K row-block evaluator (1 token).
inline void q4k_eval_rb_1(const uint8_t *w_base, int r, int kc, const float *x, float *dst32) {
#if defined(__AVX512F__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i mask_ff = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m512 acc_even = _mm512_setzero_ps();
    __m512 acc_odd = _mm512_setzero_ps();
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
        if (k + 1 < kc) {
            _mm_prefetch(reinterpret_cast<const char *>(blk + kQ4kChunkBytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(blk + kQ4kChunkBytes + 512), _MM_HINT_T0);
        }
        const uint8_t *scales = blk;
        const uint8_t *mins = blk + 256;
        const uint8_t *qs = blk + 512;
        const __m512i S_all = _mm512_loadu_si512(blk + 4608);
        const __m512i M_all = _mm512_loadu_si512(blk + 4672);
        const __m512 vSe = _mm512_castsi512_ps(_mm512_slli_epi32(S_all, 16));
        const __m512 vSo = _mm512_castsi512_ps(_mm512_and_epi32(S_all, mask_hi16));
        const __m512 vMe = _mm512_castsi512_ps(_mm512_slli_epi32(M_all, 16));
        const __m512 vMo = _mm512_castsi512_ps(_mm512_and_epi32(M_all, mask_hi16));
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            __m512 qe = _mm512_setzero_ps(), qo = _mm512_setzero_ps();
            float sx = 0.0f;
            const uint8_t *qbase = qs + g * 32 * 16;
            for (int c = 0; c < 32; ++c) {
                const float xc = xk[g * 32 + c];
                sx += xc;
                const __m512 vxc = _mm512_set1_ps(xc);
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 16));
                const __m128i lo = _mm_and_si128(p, mask0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask0f);
                qe = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), vxc, qe);
                qo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), vxc, qo);
            }
            const __m512i sw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(scales + g * 32)));
            const __m512i mw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + g * 32)));
            const __m512 se = _mm512_cvtepi32_ps(_mm512_and_epi32(sw, mask_ff));
            const __m512 so = _mm512_cvtepi32_ps(_mm512_srli_epi32(sw, 8));
            const __m512 me = _mm512_cvtepi32_ps(_mm512_and_epi32(mw, mask_ff));
            const __m512 mo = _mm512_cvtepi32_ps(_mm512_srli_epi32(mw, 8));
            const __m512 vsx = _mm512_set1_ps(sx);
            acc_even = _mm512_fmadd_ps(_mm512_mul_ps(vSe, se), qe, _mm512_fmadd_ps(_mm512_mul_ps(vMe, me), vsx, acc_even));
            acc_odd  = _mm512_fmadd_ps(_mm512_mul_ps(vSo, so), qo, _mm512_fmadd_ps(_mm512_mul_ps(vMo, mo), vsx, acc_odd));
        }
    }
    alignas(64) float eo[16], oo[16];
    _mm512_store_ps(eo, acc_even);
    _mm512_store_ps(oo, acc_odd);
    for (int b = 0; b < 16; ++b) { dst32[2 * b] = eo[b]; dst32[2 * b + 1] = oo[b]; }
#else
    alignas(64) float acc[32] = {0.0f};
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
        const uint8_t *scales = blk, *mins = blk + 256, *qs = blk + 512;
        const auto *S_ptr = reinterpret_cast<const uint16_t *>(blk + 4608);
        const auto *M_ptr = reinterpret_cast<const uint16_t *>(blk + 4672);
        float S_v[32], M_v[32];
        for (int rr = 0; rr < 32; ++rr) { S_v[rr] = bf16_to_f32(S_ptr[rr]); M_v[rr] = bf16_to_f32(M_ptr[rr]); }
        const float *xk = x + k * 256;
        for (int g = 0; g < 8; ++g) {
            float qacc[32] = {0.0f}, sx = 0.0f;
            for (int c = 0; c < 32; ++c) {
                const float xc = xk[g * 32 + c]; sx += xc;
                const uint8_t *qcol = qs + (g * 32 + c) * 16;
                for (int b = 0; b < 16; ++b) {
                    const uint8_t v = qcol[b];
                    qacc[2 * b] += static_cast<float>(v & 0x0Fu) * xc;
                    qacc[2 * b + 1] += static_cast<float>(v >> 4) * xc;
                }
            }
            for (int rr = 0; rr < 32; ++rr)
                acc[rr] += (S_v[rr] * scales[g * 32 + rr]) * qacc[rr] + (M_v[rr] * mins[g * 32 + rr]) * sx;
        }
    }
    std::memcpy(dst32, acc, 32 * sizeof(float));
#endif
}

// Multi-token Q4_K row-block evaluator (loads Q4_K weights ONCE for `count` tokens sharing an expert!).
inline void q4k_eval_rb_multi(const uint8_t *w_base, int r, int kc,
                              const float *const *x_ptrs, int count,
                              float dst32_out[][32]) {
    if (count == 1) {
        q4k_eval_rb_1(w_base, r, kc, x_ptrs[0], dst32_out[0]);
        return;
    }
#if defined(__AVX512F__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i mask_ff = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    for (int t0 = 0; t0 < count; t0 += 4) {
        const int cnt = std::min(4, count - t0);
        __m512 ae[4], ao[4];
        for (int j = 0; j < cnt; ++j) { ae[j] = _mm512_setzero_ps(); ao[j] = _mm512_setzero_ps(); }
        for (int k = 0; k < kc; ++k) {
            const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
            const uint8_t *scales = blk, *mins = blk + 256, *qs = blk + 512;
            const __m512i S_all = _mm512_loadu_si512(blk + 4608);
            const __m512i M_all = _mm512_loadu_si512(blk + 4672);
            const __m512 vSe = _mm512_castsi512_ps(_mm512_slli_epi32(S_all, 16));
            const __m512 vSo = _mm512_castsi512_ps(_mm512_and_epi32(S_all, mask_hi16));
            const __m512 vMe = _mm512_castsi512_ps(_mm512_slli_epi32(M_all, 16));
            const __m512 vMo = _mm512_castsi512_ps(_mm512_and_epi32(M_all, mask_hi16));
            for (int g = 0; g < 8; ++g) {
                __m512 qe[4], qo[4];
                float sx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int j = 0; j < cnt; ++j) { qe[j] = _mm512_setzero_ps(); qo[j] = _mm512_setzero_ps(); }
                const uint8_t *qbase = qs + g * 32 * 16;
                const int col_base = k * 256 + g * 32;
                for (int c = 0; c < 32; ++c) {
                    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + c * 16));
                    const __m512 vlo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p, mask0f)));
                    const __m512 vhi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f)));
                    for (int j = 0; j < cnt; ++j) {
                        const float xc = x_ptrs[t0 + j][col_base + c];
                        sx[j] += xc;
                        const __m512 vxc = _mm512_set1_ps(xc);
                        qe[j] = _mm512_fmadd_ps(vlo, vxc, qe[j]);
                        qo[j] = _mm512_fmadd_ps(vhi, vxc, qo[j]);
                    }
                }
                const __m512i sw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(scales + g * 32)));
                const __m512i mw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + g * 32)));
                const __m512 dse = _mm512_mul_ps(vSe, _mm512_cvtepi32_ps(_mm512_and_epi32(sw, mask_ff)));
                const __m512 dso = _mm512_mul_ps(vSo, _mm512_cvtepi32_ps(_mm512_srli_epi32(sw, 8)));
                const __m512 dme = _mm512_mul_ps(vMe, _mm512_cvtepi32_ps(_mm512_and_epi32(mw, mask_ff)));
                const __m512 dmo = _mm512_mul_ps(vMo, _mm512_cvtepi32_ps(_mm512_srli_epi32(mw, 8)));
                for (int j = 0; j < cnt; ++j) {
                    const __m512 vsx = _mm512_set1_ps(sx[j]);
                    ae[j] = _mm512_fmadd_ps(dse, qe[j], _mm512_fmadd_ps(dme, vsx, ae[j]));
                    ao[j] = _mm512_fmadd_ps(dso, qo[j], _mm512_fmadd_ps(dmo, vsx, ao[j]));
                }
            }
        }
        for (int j = 0; j < cnt; ++j) {
            alignas(64) float eo[16], oo[16];
            _mm512_store_ps(eo, ae[j]);
            _mm512_store_ps(oo, ao[j]);
            float *dst = dst32_out[t0 + j];
            for (int b = 0; b < 16; ++b) { dst[2 * b] = eo[b]; dst[2 * b + 1] = oo[b]; }
        }
    }
#else
    for (int j = 0; j < count; ++j) q4k_eval_rb_1(w_base, r, kc, x_ptrs[j], dst32_out[j]);
#endif
}

// Zen 5 AVX-512 VNNI (`vpdpwssd`) FLM Q4_K row-block evaluator (pre-quantized int16 x + precomputed group sums).
inline void q4k_eval_rb_vnni(const uint8_t *w_base, int r, int kc,
                             const int16_t *xq, const float *xs, const float *xsum, float *dst32) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mask_ff = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m512 acc_a = _mm512_setzero_ps();
    __m512 acc_b = _mm512_setzero_ps();
    const __m512i perm_sc_a = _mm512_set_epi32(27,26,25,24, 19,18,17,16, 11,10,9,8, 3,2,1,0);
    const __m512i perm_sc_b = _mm512_set_epi32(31,30,29,28, 23,22,21,20, 15,14,13,12, 7,6,5,4);
    for (int k = 0; k < kc; ++k) {
        const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
        if (k + 1 < kc) {
            _mm_prefetch(reinterpret_cast<const char *>(blk + kQ4kChunkBytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(blk + kQ4kChunkBytes + 512), _MM_HINT_T0);
        }
        const uint8_t *scales = blk, *mins = blk + 256, *qs = blk + 512;
        const __m512i S_all = _mm512_loadu_si512(blk + 4608);
        const __m512i M_all = _mm512_loadu_si512(blk + 4672);
        const __m512 vSe = _mm512_castsi512_ps(_mm512_slli_epi32(S_all, 16));
        const __m512 vSo = _mm512_castsi512_ps(_mm512_and_epi32(S_all, mask_hi16));
        const __m512 vMe = _mm512_castsi512_ps(_mm512_slli_epi32(M_all, 16));
        const __m512 vMo = _mm512_castsi512_ps(_mm512_and_epi32(M_all, mask_hi16));
        const __m512 vSa = _mm512_permutex2var_ps(vSe, perm_sc_a, vSo);
        const __m512 vSb = _mm512_permutex2var_ps(vSe, perm_sc_b, vSo);
        const __m512 vMa = _mm512_permutex2var_ps(vMe, perm_sc_a, vMo);
        const __m512 vMb = _mm512_permutex2var_ps(vMe, perm_sc_b, vMo);
        for (int g = 0; g < 8; ++g) {
            const float xsg = xs[k * 8 + g];
            const float sxg = xsum[k * 8 + g];
            const int16_t *xg = xq + (k * 8 + g) * 32;
            const uint8_t *qbase = qs + g * 32 * 16;
            __m512i qa0 = _mm512_setzero_si512(), qb0 = _mm512_setzero_si512();
            __m512i qa1 = _mm512_setzero_si512(), qb1 = _mm512_setzero_si512();
            for (int c = 0; c < 32; c += 4) {
                const uint32_t x01 = static_cast<uint16_t>(xg[c]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[c + 1])) << 16);
                const uint32_t x23 = static_cast<uint16_t>(xg[c + 2]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[c + 3])) << 16);
                const __m512i vx01 = _mm512_set1_epi32(static_cast<int>(x01));
                const __m512i vx23 = _mm512_set1_epi32(static_cast<int>(x23));

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 0) * 16));
                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 1) * 16));
                const __m256i p0_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), _mm_srli_epi16(p0, 4), 1);
                const __m256i p1_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p1), _mm_srli_epi16(p1, 4), 1);
                const __m512i w0 = _mm512_cvtepu8_epi16(_mm256_and_si256(p0_eh, mask0f));
                const __m512i w1 = _mm512_cvtepu8_epi16(_mm256_and_si256(p1_eh, mask0f));
                qa0 = _mm512_dpwssd_epi32(qa0, _mm512_unpacklo_epi16(w0, w1), vx01);
                qb0 = _mm512_dpwssd_epi32(qb0, _mm512_unpackhi_epi16(w0, w1), vx01);

                const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 2) * 16));
                const __m128i p3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 3) * 16));
                const __m256i p2_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p2), _mm_srli_epi16(p2, 4), 1);
                const __m256i p3_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p3), _mm_srli_epi16(p3, 4), 1);
                const __m512i w2 = _mm512_cvtepu8_epi16(_mm256_and_si256(p2_eh, mask0f));
                const __m512i w3 = _mm512_cvtepu8_epi16(_mm256_and_si256(p3_eh, mask0f));
                qa1 = _mm512_dpwssd_epi32(qa1, _mm512_unpacklo_epi16(w2, w3), vx23);
                qb1 = _mm512_dpwssd_epi32(qb1, _mm512_unpackhi_epi16(w2, w3), vx23);
            }
            const __m512 qfa = _mm512_cvtepi32_ps(_mm512_add_epi32(qa0, qa1));
            const __m512 qfb = _mm512_cvtepi32_ps(_mm512_add_epi32(qb0, qb1));
            const __m512i sw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(scales + g * 32)));
            const __m512i mw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + g * 32)));
            const __m512 se = _mm512_cvtepi32_ps(_mm512_and_epi32(sw, mask_ff));
            const __m512 so = _mm512_cvtepi32_ps(_mm512_srli_epi32(sw, 8));
            const __m512 me = _mm512_cvtepi32_ps(_mm512_and_epi32(mw, mask_ff));
            const __m512 mo = _mm512_cvtepi32_ps(_mm512_srli_epi32(mw, 8));
            const __m512 vxs = _mm512_set1_ps(xsg);
            const __m512 vsx = _mm512_set1_ps(sxg);
            const __m512 sa = _mm512_mul_ps(_mm512_mul_ps(vSa, _mm512_permutex2var_ps(se, perm_sc_a, so)), vxs);
            const __m512 sb = _mm512_mul_ps(_mm512_mul_ps(vSb, _mm512_permutex2var_ps(se, perm_sc_b, so)), vxs);
            const __m512 ma = _mm512_mul_ps(vMa, _mm512_permutex2var_ps(me, perm_sc_a, mo));
            const __m512 mb = _mm512_mul_ps(vMb, _mm512_permutex2var_ps(me, perm_sc_b, mo));
            acc_a = _mm512_fmadd_ps(sa, qfa, _mm512_fmadd_ps(ma, vsx, acc_a));
            acc_b = _mm512_fmadd_ps(sb, qfb, _mm512_fmadd_ps(mb, vsx, acc_b));
        }
    }
    const __m512i p_ev = _mm512_set_epi32(23,22,21,20, 7,6,5,4, 19,18,17,16, 3,2,1,0);
    const __m512i p_od = _mm512_set_epi32(31,30,29,28, 15,14,13,12, 27,26,25,24, 11,10,9,8);
    const __m512 ev = _mm512_permutex2var_ps(acc_a, p_ev, acc_b);
    const __m512 od = _mm512_permutex2var_ps(acc_a, p_od, acc_b);
    alignas(64) float eo[16], oo[16];
    _mm512_store_ps(eo, ev);
    _mm512_store_ps(oo, od);
    for (int b = 0; b < 16; ++b) { dst32[2 * b] = eo[b]; dst32[2 * b + 1] = oo[b]; }
#else
    (void)w_base; (void)r; (void)kc; (void)xq; (void)xs; (void)xsum; (void)dst32;
#endif
}

// Single-barrier Zen 5 AVX-512 VNNI OpenMP pass over ALL 8 MoE experts' `gate` + `up` (`16 rb x 8 kc` each),
// fusing `h_out[e] = SiLU(gate[e] @ x) * (up[e] @ x)` directly into `h_out[8][512]`.
void q4k_moe_gate_up_8exp_cpu(const uint8_t *const *gate_ptrs,
                              const uint8_t *const *up_ptrs,
                              const float *x,
                              float h_out[kTopKExperts][kMoeInter]) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    alignas(64) int16_t xq[kHidden];
    alignas(64) float xs[64], xsum[64];
    quantize_x_i16_sum(x, 8, xq, xs, xsum);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(12)
#endif
    for (int er = 0; er < kTopKExperts * 16; ++er) {
        const int e = er / 16;
        const int r = er % 16;
        alignas(64) float g32[32], u32[32];
        q4k_eval_rb_vnni(gate_ptrs[e], r, 8, xq, xs, xsum, g32);
        q4k_eval_rb_vnni(up_ptrs[e], r, 8, xq, xs, xsum, u32);
        float *dst = h_out[e] + r * 32;
        for (int i = 0; i < 32; ++i) dst[i] = silu_f(g32[i]) * u32[i];
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int er = 0; er < kTopKExperts * 16; ++er) {
        const int e = er / 16;
        const int r = er % 16;
        alignas(64) float g32[32], u32[32];
        q4k_eval_rb_1(gate_ptrs[e], r, 8, x, g32);
        q4k_eval_rb_1(up_ptrs[e], r, 8, x, u32);
        float *dst = h_out[e] + r * 32;
        for (int i = 0; i < 32; ++i) dst[i] = silu_f(g32[i]) * u32[i];
    }
#endif
}

// Single-barrier Zen 5 AVX-512 VNNI OpenMP pass over ALL 8 MoE `down` experts (`64 rb x 2 kc` each)
// accumulating `sum_e top_w[e] * (W_down[e] @ h[e])` directly into `y_out[2048]`.
void q4k_moe_down_8exp_cpu(const uint8_t *const *w_ptrs,
                           const float h_in[kTopKExperts][kMoeInter],
                           const float *top_w,
                           float *y_out) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    alignas(64) int16_t hq[kTopKExperts][kMoeInter];
    alignas(64) float hs[kTopKExperts][16], hsum[kTopKExperts][16];
    for (int e = 0; e < kTopKExperts; ++e) {
        quantize_x_i16_sum(h_in[e], 2, hq[e], hs[e], hsum[e]);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads(12)
#endif
    for (int r = 0; r < 64; ++r) {
        alignas(64) float acc_tot[32] = {0.0f};
        alignas(64) float tmp[32];
        for (int e = 0; e < kTopKExperts; ++e) {
            if (e + 1 < kTopKExperts) {
                const uint8_t *nxt = w_ptrs[e + 1] + static_cast<size_t>(r * 2) * kQ4kChunkBytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 512), _MM_HINT_T0);
            }
            q4k_eval_rb_vnni(w_ptrs[e], r, 2, hq[e], hs[e], hsum[e], tmp);
            const float wr = top_w[e];
            for (int rr = 0; rr < 32; ++rr) acc_tot[rr] += wr * tmp[rr];
        }
        std::memcpy(y_out + r * 32, acc_tot, 32 * sizeof(float));
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads(12)
#endif
    for (int r = 0; r < 64; ++r) {
        alignas(64) float acc_tot[32] = {0.0f};
        alignas(64) float tmp[32];
        for (int e = 0; e < kTopKExperts; ++e) {
            if (e + 1 < kTopKExperts) {
                const uint8_t *nxt = w_ptrs[e + 1] + static_cast<size_t>(r * 2) * kQ4kChunkBytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 512), _MM_HINT_T0);
            }
            q4k_eval_rb_1(w_ptrs[e], r, 2, h_in[e], tmp);
            const float wr = top_w[e];
            for (int rr = 0; rr < 32; ++rr) acc_tot[rr] += wr * tmp[rr];
        }
        std::memcpy(y_out + r * 32, acc_tot, 32 * sizeof(float));
    }
#endif
}

// Fast AVX-512 dot products and AXPY for Sparse Indexer (128-dim) and Full GQA (256-dim).
inline float dot128_f32(const float *a, const float *b) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#else
    float acc = 0.0f;
    for (int i = 0; i < 128; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline float dot256_f32(const float *a, const float *b) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    for (int i = 0; i < 256; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#else
    float acc = 0.0f;
    for (int i = 0; i < 256; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline void axpy256_f32(float alpha, const float *x, float *y) {
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(alpha);
    for (int i = 0; i < 256; i += 64) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
        _mm512_storeu_ps(y + i + 16, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
        _mm512_storeu_ps(y + i + 32, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32)));
        _mm512_storeu_ps(y + i + 48, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48)));
    }
#else
    for (int i = 0; i < 256; ++i) y[i] += alpha * x[i];
#endif
}

// Fast AVX-512 single-head DeltaNet state update (128x128 S matrix kept hot in L1 registers).
inline void deltanet_update_head_128(float *S,
                                     const float *qh,
                                     const float *kh,
                                     const float *vh,
                                     float decay,
                                     float beta,
                                     float *o_h) {
#if defined(__AVX512F__)
    const __m512 vdec = _mm512_set1_ps(decay);
    __m512 vk[8], vq[8];
    for (int j = 0; j < 8; ++j) {
        vk[j] = _mm512_loadu_ps(kh + j * 16);
        vq[j] = _mm512_loadu_ps(qh + j * 16);
    }
    for (int vi = 0; vi < 128; ++vi) {
        float *Srow = S + vi * 128;
        __m512 sreg[8];
        __m512 vp0 = _mm512_setzero_ps(), vp1 = _mm512_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            sreg[j] = _mm512_mul_ps(_mm512_loadu_ps(Srow + j * 16), vdec);
            if (j & 1) vp1 = _mm512_fmadd_ps(sreg[j], vk[j], vp1);
            else       vp0 = _mm512_fmadd_ps(sreg[j], vk[j], vp0);
        }
        const float v_pred = _mm512_reduce_add_ps(_mm512_add_ps(vp0, vp1));
        const __m512 vdelta = _mm512_set1_ps((vh[vi] - v_pred) * beta);
        __m512 vo0 = _mm512_setzero_ps(), vo1 = _mm512_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            __m512 sn = _mm512_fmadd_ps(vdelta, vk[j], sreg[j]);
            _mm512_storeu_ps(Srow + j * 16, sn);
            if (j & 1) vo1 = _mm512_fmadd_ps(sn, vq[j], vo1);
            else       vo0 = _mm512_fmadd_ps(sn, vq[j], vo0);
        }
        o_h[vi] = _mm512_reduce_add_ps(_mm512_add_ps(vo0, vo1));
    }
#else
    for (int vi = 0; vi < 128; ++vi) {
        float *Srow = S + vi * 128;
        float v_pred = 0.0f;
        for (int d = 0; d < 128; ++d) {
            float s_dec = Srow[d] * decay;
            Srow[d] = s_dec;
            v_pred += s_dec * kh[d];
        }
        const float delta = (vh[vi] - v_pred) * beta;
        float o_val = 0.0f;
        for (int d = 0; d < 128; ++d) {
            float s_new = Srow[d] + delta * kh[d];
            Srow[d] = s_new;
            o_val += s_new * qh[d];
        }
        o_h[vi] = o_val;
    }
#endif
}

// Batched AVX-512 VNNI (`vpdpwssd`) multi-token Q4_K evaluator (6 tokens per weight pass!).
inline void q4k_eval_rb_multi_vnni(const uint8_t *w_base, int r, int kc,
                                   const int16_t *const *xq_ptrs,
                                   const float *const *xs_ptrs,
                                   const float *const *xsum_ptrs,
                                   int count, float *dst32_flat) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mask_ff = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m512i perm_sc_a = _mm512_set_epi32(27,26,25,24, 19,18,17,16, 11,10,9,8, 3,2,1,0);
    const __m512i perm_sc_b = _mm512_set_epi32(31,30,29,28, 23,22,21,20, 15,14,13,12, 7,6,5,4);
    const __m512i p_ev = _mm512_set_epi32(23,22,21,20, 7,6,5,4, 19,18,17,16, 3,2,1,0);
    const __m512i p_od = _mm512_set_epi32(31,30,29,28, 15,14,13,12, 27,26,25,24, 11,10,9,8);

    for (int t0 = 0; t0 < count; t0 += 6) {
        const int cnt = std::min(6, count - t0);
        __m512 acc_a[6], acc_b[6];
        for (int j = 0; j < cnt; ++j) { acc_a[j] = _mm512_setzero_ps(); acc_b[j] = _mm512_setzero_ps(); }
        for (int k = 0; k < kc; ++k) {
            const uint8_t *blk = w_base + static_cast<size_t>(r * kc + k) * kQ4kChunkBytes;
            if (k + 1 < kc) _mm_prefetch(reinterpret_cast<const char *>(blk + kQ4kChunkBytes), _MM_HINT_T0);
            const uint8_t *scales = blk, *mins = blk + 256, *qs = blk + 512;
            const __m512i S_all = _mm512_loadu_si512(blk + 4608);
            const __m512i M_all = _mm512_loadu_si512(blk + 4672);
            const __m512 vSe = _mm512_castsi512_ps(_mm512_slli_epi32(S_all, 16));
            const __m512 vSo = _mm512_castsi512_ps(_mm512_and_epi32(S_all, mask_hi16));
            const __m512 vMe = _mm512_castsi512_ps(_mm512_slli_epi32(M_all, 16));
            const __m512 vMo = _mm512_castsi512_ps(_mm512_and_epi32(M_all, mask_hi16));
            const __m512 vSa = _mm512_permutex2var_ps(vSe, perm_sc_a, vSo);
            const __m512 vSb = _mm512_permutex2var_ps(vSe, perm_sc_b, vSo);
            const __m512 vMa = _mm512_permutex2var_ps(vMe, perm_sc_a, vMo);
            const __m512 vMb = _mm512_permutex2var_ps(vMe, perm_sc_b, vMo);
            for (int g = 0; g < 8; ++g) {
                const uint8_t *qbase = qs + g * 32 * 16;
                const int gidx = k * 8 + g;
                __m512i qa[6], qb[6];
                for (int j = 0; j < cnt; ++j) { qa[j] = _mm512_setzero_si512(); qb[j] = _mm512_setzero_si512(); }
                for (int c = 0; c < 32; c += 2) {
                    const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 0) * 16));
                    const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qbase + (c + 1) * 16));
                    const __m256i p0_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), _mm_srli_epi16(p0, 4), 1);
                    const __m256i p1_eh = _mm256_inserti128_si256(_mm256_castsi128_si256(p1), _mm_srli_epi16(p1, 4), 1);
                    const __m512i w0 = _mm512_cvtepu8_epi16(_mm256_and_si256(p0_eh, mask0f));
                    const __m512i w1 = _mm512_cvtepu8_epi16(_mm256_and_si256(p1_eh, mask0f));
                    const __m512i wlo = _mm512_unpacklo_epi16(w0, w1);
                    const __m512i whi = _mm512_unpackhi_epi16(w0, w1);
                    for (int j = 0; j < cnt; ++j) {
                        const int16_t *xg = xq_ptrs[t0 + j] + gidx * 32 + c;
                        const uint32_t x01 = static_cast<uint16_t>(xg[0]) | (static_cast<uint32_t>(static_cast<uint16_t>(xg[1])) << 16);
                        const __m512i vx01 = _mm512_set1_epi32(static_cast<int>(x01));
                        qa[j] = _mm512_dpwssd_epi32(qa[j], wlo, vx01);
                        qb[j] = _mm512_dpwssd_epi32(qb[j], whi, vx01);
                    }
                }
                const __m512i sw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(scales + g * 32)));
                const __m512i mw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + g * 32)));
                const __m512 se = _mm512_cvtepi32_ps(_mm512_and_epi32(sw, mask_ff));
                const __m512 so = _mm512_cvtepi32_ps(_mm512_srli_epi32(sw, 8));
                const __m512 me = _mm512_cvtepi32_ps(_mm512_and_epi32(mw, mask_ff));
                const __m512 mo = _mm512_cvtepi32_ps(_mm512_srli_epi32(mw, 8));
                const __m512 sa_base = _mm512_mul_ps(vSa, _mm512_permutex2var_ps(se, perm_sc_a, so));
                const __m512 sb_base = _mm512_mul_ps(vSb, _mm512_permutex2var_ps(se, perm_sc_b, so));
                const __m512 ma = _mm512_mul_ps(vMa, _mm512_permutex2var_ps(me, perm_sc_a, mo));
                const __m512 mb = _mm512_mul_ps(vMb, _mm512_permutex2var_ps(me, perm_sc_b, mo));
                for (int j = 0; j < cnt; ++j) {
                    const __m512 vxs = _mm512_set1_ps(xs_ptrs[t0 + j][gidx]);
                    const __m512 vsx = _mm512_set1_ps(xsum_ptrs[t0 + j][gidx]);
                    acc_a[j] = _mm512_fmadd_ps(_mm512_mul_ps(sa_base, vxs), _mm512_cvtepi32_ps(qa[j]), _mm512_fmadd_ps(ma, vsx, acc_a[j]));
                    acc_b[j] = _mm512_fmadd_ps(_mm512_mul_ps(sb_base, vxs), _mm512_cvtepi32_ps(qb[j]), _mm512_fmadd_ps(mb, vsx, acc_b[j]));
                }
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const __m512 ev = _mm512_permutex2var_ps(acc_a[j], p_ev, acc_b[j]);
            const __m512 od = _mm512_permutex2var_ps(acc_a[j], p_od, acc_b[j]);
            alignas(64) float eo[16], oo[16];
            _mm512_store_ps(eo, ev);
            _mm512_store_ps(oo, od);
            float *dst = dst32_flat + static_cast<size_t>(t0 + j) * 32;
            for (int b = 0; b < 16; ++b) { dst[2 * b] = eo[b]; dst[2 * b + 1] = oo[b]; }
        }
    }
#else
    (void)w_base; (void)r; (void)kc; (void)xq_ptrs; (void)xs_ptrs; (void)xsum_ptrs; (void)count; (void)dst32_flat;
#endif
}

// Milestone 8+: Expert-grouped batched MoE FFN across arbitrary M (up to 256!) prefill tokens!
// Deduplicates active experts across all tokens in the batch so each unique expert's
// Q4_K gate/up/down weights are loaded from DDR5 ONCE for all tokens routed to it,
// using Zen 5 AVX-512 VNNI (`vpdpwssd`) for ~10x higher prefill throughput!
void q4k_moe_batch_grouped_cpu(const uint8_t *gate_exps_ptr,
                               const uint8_t *up_exps_ptr,
                               const uint8_t *down_exps_ptr,
                               const float *X_flat,
                               int M,
                               const int *top_ids_flat,
                               const float *top_ws_flat,
                               float *Y_flat) {
    constexpr size_t kQ4ExpBytes = 16 * 8 * kQ4kChunkBytes;
    constexpr size_t kQ4DownBytes = 64 * 2 * kQ4kChunkBytes;

    struct ActiveExp {
        int exp_id;
        std::vector<int> tok;
        std::vector<float> w;
    };
    std::array<int, kNumExperts> exp_to_u;
    exp_to_u.fill(-1);
    std::vector<ActiveExp> active;
    active.reserve(static_cast<size_t>(std::min(M * kTopKExperts, kNumExperts)));

    for (int m = 0; m < M; ++m) {
        const int *ids_m = top_ids_flat + static_cast<size_t>(m) * kTopKExperts;
        const float *ws_m = top_ws_flat + static_cast<size_t>(m) * kTopKExperts;
        for (int e = 0; e < kTopKExperts; ++e) {
            const int eid = ids_m[e];
            int u = exp_to_u[eid];
            if (u < 0) {
                u = static_cast<int>(active.size());
                exp_to_u[eid] = u;
                ActiveExp ae;
                ae.exp_id = eid;
                ae.tok.reserve(16);
                ae.w.reserve(16);
                active.push_back(std::move(ae));
            }
            auto &ae = active[static_cast<size_t>(u)];
            ae.tok.push_back(m);
            ae.w.push_back(ws_m[e]);
        }
    }

    const int n_unique = static_cast<int>(active.size());
    std::vector<int> u_offsets(static_cast<size_t>(n_unique) + 1, 0);
    for (int u = 0; u < n_unique; ++u) u_offsets[u + 1] = u_offsets[u] + static_cast<int>(active[u].tok.size());
    const int total_pairs = u_offsets[n_unique];
    std::vector<float> h_buf(static_cast<size_t>(total_pairs) * kMoeInter);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    std::vector<int16_t> XQ(static_cast<size_t>(M) * kHidden);
    std::vector<float> XS(static_cast<size_t>(M) * 64);
    std::vector<float> XSUM(static_cast<size_t>(M) * 64);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        quantize_x_i16_sum(X_flat + static_cast<size_t>(m) * kHidden, 8,
                           XQ.data() + static_cast<size_t>(m) * kHidden,
                           XS.data() + static_cast<size_t>(m) * 64,
                           XSUM.data() + static_cast<size_t>(m) * 64);
    }

    // Step A: Gate + Up + SiLU across all (unique_expert, row_block) using VNNI!
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(12)
#endif
    for (int ur = 0; ur < n_unique * 16; ++ur) {
        const int u = ur / 16;
        const int r = ur % 16;
        const auto &ae = active[static_cast<size_t>(u)];
        const int cnt = static_cast<int>(ae.tok.size());
        std::vector<const int16_t *> xq_ptrs(cnt);
        std::vector<const float *> xs_ptrs(cnt), xsum_ptrs(cnt);
        for (int j = 0; j < cnt; ++j) {
            const int tm = ae.tok[j];
            xq_ptrs[j] = XQ.data() + static_cast<size_t>(tm) * kHidden;
            xs_ptrs[j] = XS.data() + static_cast<size_t>(tm) * 64;
            xsum_ptrs[j] = XSUM.data() + static_cast<size_t>(tm) * 64;
        }
        std::vector<float> g_out(static_cast<size_t>(cnt) * 32), u_out(static_cast<size_t>(cnt) * 32);
        q4k_eval_rb_multi_vnni(gate_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4ExpBytes, r, 8,
                               xq_ptrs.data(), xs_ptrs.data(), xsum_ptrs.data(), cnt, g_out.data());
        q4k_eval_rb_multi_vnni(up_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4ExpBytes, r, 8,
                               xq_ptrs.data(), xs_ptrs.data(), xsum_ptrs.data(), cnt, u_out.data());
        for (int j = 0; j < cnt; ++j) {
            float *dst = h_buf.data() + static_cast<size_t>(u_offsets[u] + j) * kMoeInter + r * 32;
            const float *gp = g_out.data() + static_cast<size_t>(j) * 32;
            const float *up = u_out.data() + static_cast<size_t>(j) * 32;
            for (int i = 0; i < 32; ++i) dst[i] = silu_f(gp[i]) * up[i];
        }
    }

    // Quantize h_buf once for Step B VNNI down projection (kc = 2 -> 16 groups/pair)
    std::vector<int16_t> HQ(static_cast<size_t>(total_pairs) * kMoeInter);
    std::vector<float> HS(static_cast<size_t>(total_pairs) * 16);
    std::vector<float> HSUM(static_cast<size_t>(total_pairs) * 16);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int p = 0; p < total_pairs; ++p) {
        quantize_x_i16_sum(h_buf.data() + static_cast<size_t>(p) * kMoeInter, 2,
                           HQ.data() + static_cast<size_t>(p) * kMoeInter,
                           HS.data() + static_cast<size_t>(p) * 16,
                           HSUM.data() + static_cast<size_t>(p) * 16);
    }

    // Step B: Down projection + weighted scatter-add across all 64 row-blocks (zero atomics!)
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < 64; ++r) {
        std::vector<float> acc_tok(static_cast<size_t>(M) * 32, 0.0f);
        std::vector<const int16_t *> hq_ptrs;
        std::vector<const float *> hs_ptrs, hsum_ptrs;
        std::vector<float> d_out;
        for (int u = 0; u < n_unique; ++u) {
            const auto &ae = active[static_cast<size_t>(u)];
            const int cnt = static_cast<int>(ae.tok.size());
            hq_ptrs.resize(cnt);
            hs_ptrs.resize(cnt);
            hsum_ptrs.resize(cnt);
            d_out.resize(static_cast<size_t>(cnt) * 32);
            const int base_p = u_offsets[u];
            for (int j = 0; j < cnt; ++j) {
                hq_ptrs[j] = HQ.data() + static_cast<size_t>(base_p + j) * kMoeInter;
                hs_ptrs[j] = HS.data() + static_cast<size_t>(base_p + j) * 16;
                hsum_ptrs[j] = HSUM.data() + static_cast<size_t>(base_p + j) * 16;
            }
            q4k_eval_rb_multi_vnni(down_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4DownBytes, r, 2,
                                   hq_ptrs.data(), hs_ptrs.data(), hsum_ptrs.data(), cnt, d_out.data());
            for (int j = 0; j < cnt; ++j) {
                float *dst = acc_tok.data() + static_cast<size_t>(ae.tok[j]) * 32;
                const float *dp = d_out.data() + static_cast<size_t>(j) * 32;
                const float w = ae.w[j];
                for (int i = 0; i < 32; ++i) dst[i] += w * dp[i];
            }
        }
        for (int m = 0; m < M; ++m) {
            std::memcpy(Y_flat + static_cast<size_t>(m) * kHidden + r * 32,
                        acc_tok.data() + static_cast<size_t>(m) * 32, 32 * sizeof(float));
        }
    }
#else
    // Fallback FP32 path for non-VNNI CPUs
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(12)
#endif
    for (int ur = 0; ur < n_unique * 16; ++ur) {
        const int u = ur / 16;
        const int r = ur % 16;
        const auto &ae = active[static_cast<size_t>(u)];
        const int cnt = static_cast<int>(ae.tok.size());
        std::vector<const float *> x_ptrs(cnt);
        for (int j = 0; j < cnt; ++j) x_ptrs[j] = X_flat + static_cast<size_t>(ae.tok[j]) * kHidden;
        std::vector<float> g_out(static_cast<size_t>(cnt) * 32), u_out(static_cast<size_t>(cnt) * 32);
        for (int j = 0; j < cnt; ++j) {
            q4k_eval_rb_1(gate_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4ExpBytes, r, 8, x_ptrs[j], g_out.data() + static_cast<size_t>(j) * 32);
            q4k_eval_rb_1(up_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4ExpBytes, r, 8, x_ptrs[j], u_out.data() + static_cast<size_t>(j) * 32);
            float *dst = h_buf.data() + static_cast<size_t>(u_offsets[u] + j) * kMoeInter + r * 32;
            for (int i = 0; i < 32; ++i) dst[i] = silu_f(g_out[static_cast<size_t>(j) * 32 + i]) * u_out[static_cast<size_t>(j) * 32 + i];
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < 64; ++r) {
        std::vector<float> acc_tok(static_cast<size_t>(M) * 32, 0.0f);
        float d32[32];
        for (int u = 0; u < n_unique; ++u) {
            const auto &ae = active[static_cast<size_t>(u)];
            const int cnt = static_cast<int>(ae.tok.size());
            for (int j = 0; j < cnt; ++j) {
                q4k_eval_rb_1(down_exps_ptr + static_cast<size_t>(ae.exp_id) * kQ4DownBytes, r, 2,
                              h_buf.data() + static_cast<size_t>(u_offsets[u] + j) * kMoeInter, d32);
                float *dst = acc_tok.data() + static_cast<size_t>(ae.tok[j]) * 32;
                const float w = ae.w[j];
                for (int i = 0; i < 32; ++i) dst[i] += w * d32[i];
            }
        }
        for (int m = 0; m < M; ++m) {
            std::memcpy(Y_flat + static_cast<size_t>(m) * kHidden + r * 32,
                        acc_tok.data() + static_cast<size_t>(m) * 32, 32 * sizeof(float));
        }
    }
#endif
}

// Minimal safetensors header parser (handles standard flat JSON header of safetensors).
struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_start = 0;
    size_t data_end = 0;
};

struct JsonCursor {
    const std::string &s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    char peek() {
        skip_ws();
        return i < s.size() ? s[i] : '\0';
    }
    void expect(char c) {
        skip_ws();
        if (i >= s.size() || s[i] != c) {
            throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
        }
        ++i;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        expect('"');
        return out;
    }
    uint64_t parse_u64() {
        skip_ws();
        size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        return std::stoull(s.substr(start, i - start));
    }
    void skip_value() {
        char c = peek();
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            expect('{');
            if (peek() != '}') {
                while (true) {
                    parse_string();
                    expect(':');
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (peek() != ']') {
                while (true) {
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect(']');
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
        }
    }
};

class MmapSafetensors {
public:
    ~MmapSafetensors() { close_file(); }

    void open_file(const std::string &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open safetensors: " + path);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            close_file();
            throw std::runtime_error("fstat failed: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void *p = ::mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            close_file();
            throw std::runtime_error("mmap failed: " + path);
        }
        base_ = static_cast<const uint8_t *>(p);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, 8);
        data_base_ = 8 + static_cast<size_t>(hdr_len);
        std::string hdr(reinterpret_cast<const char *>(base_ + 8), static_cast<size_t>(hdr_len));
        parse_header(hdr);
    }

    void close_file() {
        if (base_) {
            ::munmap(const_cast<uint8_t *>(base_), file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void release_pages() const {
        // Drop this process's read-only mappings after the VRAM upload. The
        // file remains mapped for embeddings and batched prompt processing.
        if (base_) ::madvise(const_cast<uint8_t *>(base_), file_size_, MADV_DONTNEED);
    }

    const TensorMeta &meta(const std::string &name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Missing tensor in model.q4nx: " + name);
        return it->second;
    }

    const uint8_t *data_ptr(const std::string &name) const {
        const auto &m = meta(name);
        return base_ + data_base_ + m.data_start;
    }

    std::vector<float> load_f32(const std::string &name) const {
        const auto &m = meta(name);
        const uint8_t *p = base_ + data_base_ + m.data_start;
        size_t n = 1;
        for (auto d : m.shape) n *= static_cast<size_t>(d);
        std::vector<float> out(n);
        if (m.dtype == "F32") {
            std::memcpy(out.data(), p, n * sizeof(float));
        } else if (m.dtype == "BF16") {
            const auto *u = reinterpret_cast<const uint16_t *>(p);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(u[i]);
        } else {
            throw std::runtime_error("Unsupported dtype " + m.dtype + " for load_f32 on " + name);
        }
        return out;
    }

    std::vector<float> load_f32_transposed_2d(const std::string &name) const {
        const auto &m = meta(name);
        if (m.shape.size() != 2) throw std::runtime_error("Expected 2D tensor for transpose: " + name);
        auto src = load_f32(name);
        const int64_t R = m.shape[0];
        const int64_t C = m.shape[1];
        std::vector<float> dst(static_cast<size_t>(R * C));
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t c = 0; c < C; ++c) {
                dst[static_cast<size_t>(c * R + r)] = src[static_cast<size_t>(r * C + c)];
            }
        }
        return dst;
    }

    std::vector<float> dequant_q8nx(const std::string &name) const {
        const auto &m = meta(name);
        if (m.shape.size() != 3 || m.shape[2] != static_cast<int64_t>(kQ8nxChunkBytes)) {
            throw std::runtime_error("Expected Q8NX tensor for dequant: " + name);
        }
        const int64_t rb = m.shape[0];
        const int64_t kc = m.shape[1];
        const uint8_t *raw = base_ + data_base_ + m.data_start;
        const int64_t out_rows = rb * 32;
        const int64_t out_cols = kc * 256;
        std::vector<float> out(static_cast<size_t>(out_rows * out_cols), 0.0f);
        for (int64_t r = 0; r < rb; ++r) {
            for (int64_t k = 0; k < kc; ++k) {
                const uint8_t *blk = raw + static_cast<size_t>(r * kc + k) * kQ8nxChunkBytes;
                const auto *scales = reinterpret_cast<const uint16_t *>(blk);
                const auto *quants = reinterpret_cast<const int8_t *>(blk + 512);
                for (int g = 0; g < 8; ++g) {
                    float s_g[32];
                    for (int rr = 0; rr < 32; ++rr) s_g[rr] = bf16_to_f32(scales[g * 32 + rr]);
                    for (int c = 0; c < 32; ++c) {
                        const int col_in = g * 32 + c;
                        const int8_t *qcol = quants + col_in * 32;
                        for (int rr = 0; rr < 32; ++rr) {
                            out[static_cast<size_t>((r * 32 + rr) * out_cols + (k * 256 + col_in))] =
                                static_cast<float>(qcol[rr]) * s_g[rr];
                        }
                    }
                }
            }
        }
        return out;
    }

    std::vector<uint16_t> dequant_q8nx_bf16(const std::string &name) const {
        auto f = dequant_q8nx(name);
        std::vector<uint16_t> out(f.size());
        f32_to_bf16_vec(f.data(), out.data(), static_cast<int>(f.size()));
        return out;
    }

private:
    void parse_header(const std::string &hdr) {
        JsonCursor cur{hdr, 0};
        cur.expect('{');
        while (cur.peek() != '}') {
            std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "__metadata__") {
                cur.skip_value();
            } else {
                TensorMeta tm;
                cur.expect('{');
                while (cur.peek() != '}') {
                    std::string f = cur.parse_string();
                    cur.expect(':');
                    if (f == "dtype") {
                        tm.dtype = cur.parse_string();
                    } else if (f == "shape") {
                        cur.expect('[');
                        while (cur.peek() != ']') {
                            tm.shape.push_back(static_cast<int64_t>(cur.parse_u64()));
                            if (cur.peek() == ',') cur.expect(',');
                        }
                        cur.expect(']');
                    } else if (f == "data_offsets") {
                        cur.expect('[');
                        tm.data_start = static_cast<size_t>(cur.parse_u64());
                        cur.expect(',');
                        tm.data_end = static_cast<size_t>(cur.parse_u64());
                        cur.expect(']');
                    } else {
                        cur.skip_value();
                    }
                    if (cur.peek() == ',') cur.expect(',');
                }
                cur.expect('}');
                tensors_[std::move(key)] = std::move(tm);
            }
            if (cur.peek() == ',') cur.expect(',');
        }
    }

    int fd_ = -1;
    size_t file_size_ = 0;
    size_t data_base_ = 0;
    const uint8_t *base_ = nullptr;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

class PleSidecar {
public:
    ~PleSidecar() {
        if (fd_ >= 0) ::close(fd_);
    }

    bool open_if_present(const std::string &model_dir) {
        const std::string ple_path = model_dir + "/ple_table.safetensors";
        const std::string cfg_path = model_dir + "/ple_config.json";
        fd_ = ::open(ple_path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        uint64_t hdr_len = 0;
        if (::pread(fd_, &hdr_len, 8, 0) != 8) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        if (::pread(fd_, hdr.data(), static_cast<size_t>(hdr_len), 8) != static_cast<ssize_t>(hdr_len)) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        // Data starts at 8 + hdr_len (single tensor at offset 0).
        data_start_ = 8 + static_cast<size_t>(hdr_len);

        // Parse ple_config.json for exact multipliers, head_offsets, head_vocab_sizes, eos_token_id.
        std::ifstream cf(cfg_path);
        if (!cf) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        std::stringstream ss;
        ss << cf.rdbuf();
        std::string j = ss.str();
        JsonCursor cur{j, 0};
        cur.expect('{');
        while (cur.peek() != '}') {
            std::string k = cur.parse_string();
            cur.expect(':');
            if (k == "layer_multipliers" || k == "head_offsets" || k == "head_vocab_sizes") {
                std::vector<uint64_t> vals;
                cur.expect('[');
                while (cur.peek() != ']') {
                    vals.push_back(cur.parse_u64());
                    if (cur.peek() == ',') cur.expect(',');
                }
                cur.expect(']');
                if (k == "layer_multipliers") multipliers_ = std::move(vals);
                else if (k == "head_offsets") head_offsets_ = std::move(vals);
                else head_vocab_sizes_ = std::move(vals);
            } else if (k == "eos_token_id") {
                eos_token_id_ = static_cast<int64_t>(cur.parse_u64());
            } else if (k == "heads_per_ngram") {
                heads_per_ngram_ = static_cast<int>(cur.parse_u64());
            } else if (k == "ngram_size") {
                ngram_size_ = static_cast<int>(cur.parse_u64());
            } else {
                cur.skip_value();
            }
            if (cur.peek() == ',') cur.expect(',');
        }
        enabled_ = (head_offsets_.size() == 16 && head_vocab_sizes_.size() == 16 && multipliers_.size() >= 3);
        return enabled_;
    }

    bool enabled() const { return enabled_; }

    void gather_2048(const std::vector<int32_t> &history, float *out_2048) const {
        gather_2048_span(history.data(), history.size(), out_2048);
    }

    void gather_2048_span(const int32_t *hist_data, size_t hist_len, float *out_2048) const {
        int64_t ctx[3] = {eos_token_id_, eos_token_id_, eos_token_id_};
        if (hist_len > 0) {
            ctx[0] = hist_data[hist_len - 1];
            bool cut = false;
            for (int s = 1; s < ngram_size_; ++s) {
                const int idx = static_cast<int>(hist_len) - 1 - s;
                int64_t t = (cut || idx < 0) ? -1 : hist_data[static_cast<size_t>(idx)];
                cut = cut || (t < 0) || (t == eos_token_id_);
                ctx[s] = cut ? eos_token_id_ : t;
            }
        }
        uint64_t row_idxs[16];
        int out_h = 0;
        for (int n = 2; n <= ngram_size_; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * multipliers_[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * multipliers_[static_cast<size_t>(j)];
            }
            const int base = (n - 2) * heads_per_ngram_;
            for (int g = 0; g < heads_per_ngram_; ++g) {
                const int hi = base + g;
                row_idxs[out_h++] = (mixed % head_vocab_sizes_[static_cast<size_t>(hi)]) + head_offsets_[static_cast<size_t>(hi)];
            }
        }

        uint8_t raw[72];
        for (int h = 0; h < 16; ++h) {
            const off_t off = static_cast<off_t>(data_start_ + row_idxs[h] * 72ULL);
            if (::pread(fd_, raw, 72, off) != 72) {
                std::memset(out_2048 + h * 128, 0, 128 * sizeof(float));
                continue;
            }
            float *dst = out_2048 + h * 128;
            for (int b = 0; b < 4; ++b) {
                const uint8_t *blk = raw + b * 18;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float scale = fp16_to_f32(d16);
                const uint8_t *qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j] = kIq4nlTable[qs[j] & 0x0Fu] * scale;
                    dst[b * 32 + 16 + j] = kIq4nlTable[qs[j] >> 4] * scale;
                }
            }
        }
    }

private:
    int fd_ = -1;
    size_t data_start_ = 0;
    bool enabled_ = false;
    int64_t eos_token_id_ = 248044;
    int ngram_size_ = 3;
    int heads_per_ngram_ = 8;
    std::vector<uint64_t> multipliers_;
    std::vector<uint64_t> head_offsets_;
    std::vector<uint64_t> head_vocab_sizes_;
};

struct LayerWeights {
    bool is_full_attn = false;
    bool is_ple = false;

    // Pre-cached small FP32 norms + zero-copy BF16 HC matmul weights (2x less memory traffic!)
    std::vector<float> hc_attn_norm;                  // 8192
    const uint16_t *hc_attn_down_inject = nullptr;    // 260 x 8192 BF16 mmap
    std::vector<uint16_t> hc_attn_up;                 // 8192 x 256 BF16 (dequantized from Q8NX once)
    std::vector<float> hc_ffn_norm;                   // 8192
    const uint16_t *hc_ffn_down_inject = nullptr;     // 260 x 8192 BF16 mmap
    const uint16_t *hc_ffn_up = nullptr;              // 8192 x 256 BF16 mmap

    std::vector<float> moe_router_t;         // 256 x 2048 (transposed for fast dot)
    std::vector<float> shared_expert_gate;   // 2048

    // Zero-copy mmap pointers into model.q4nx for NPU kernels
    const uint8_t *gate_exps_ptr = nullptr;
    const uint8_t *up_exps_ptr = nullptr;
    const uint8_t *down_exps_ptr = nullptr;
    const uint8_t *share_gate_ptr = nullptr;
    const uint8_t *share_up_ptr = nullptr;
    const uint8_t *share_down_ptr = nullptr;

    // DeltaNet (l % 4 != 3)
    const uint8_t *qkv_proj_ptr = nullptr;   // [256, 8, 8704]
    const uint8_t *gate_proj_ptr = nullptr;  // [128, 8, 8704]
    const uint8_t *ssm_out_full_ptr = nullptr; // [64, 16, 8704] zero-copy mmap for M=1
    std::vector<uint8_t> ssm_out_k0;         // [64, 8, 8704] contiguous half 0 (4.46 MB)
    std::vector<uint8_t> ssm_out_k1;         // [64, 8, 8704] contiguous half 1 (4.46 MB)
    std::vector<float> ssm_conv1d;           // 4 x 8192
    std::vector<float> ssm_a;                // 32
    std::vector<float> ssm_dt_bias;          // 32
    std::vector<float> ssm_alpha_t;          // 32 x 2048
    std::vector<float> ssm_beta_t;           // 32 x 2048
    std::vector<float> ssm_norm;             // 128

    // Full GQA + Indexer (l % 4 == 3)
    const uint8_t *q_proj_ptr = nullptr;     // [256, 8, 8704]
    const uint8_t *k_proj_ptr = nullptr;     // [16, 8, 8704]
    const uint8_t *v_proj_ptr = nullptr;     // [16, 8, 8704]
    const uint8_t *o_proj_full_ptr = nullptr; // [64, 16, 8704] zero-copy mmap for M=1
    std::vector<uint8_t> o_proj_k0;          // [64, 8, 8704] contiguous half 0
    std::vector<uint8_t> o_proj_k1;          // [64, 8, 8704] contiguous half 1
    std::vector<float> q_norm;               // 256
    std::vector<float> k_norm;               // 256
    std::vector<float> idx_q_proj;           // 512 x 2048
    std::vector<float> idx_k_proj;           // 128 x 2048
    std::vector<float> idx_q_norm;           // 128
    std::vector<float> idx_k_norm;           // 128

    // Layer 1 PLE
    const uint8_t *ple_key_ptr = nullptr;    // [256, 8, 8704] -> 4 tiles of q8nx_2048_32core
    const uint8_t *ple_val_ptr = nullptr;    // [64, 8, 8704]  -> 1 tile of q8nx_2048_32core
    std::vector<float> ple_norm_key;         // 8192
    std::vector<float> ple_norm_query;       // 8192
    std::vector<float> ple_norm_conv;        // 8192
    std::vector<float> ple_conv1d_t;         // 4 x 8192

    // Milestone 8+: Zero-copy pre-staged NPU weight tile BOs (staged ONCE at open, 0 memcpy/token!)
    hearth_npu_weight_bo *wbo_qkv_gate = nullptr;
    hearth_npu_weight_bo *wbo_q_proj = nullptr;
    hearth_npu_weight_bo *wbo_out_k0 = nullptr;
    hearth_npu_weight_bo *wbo_share_gu = nullptr;
};

struct DeltaNetState {
    std::vector<float> conv_state;  // 4 x 8192
    std::vector<float> ssm_state;   // 32 x 128 x 128
    void reset() {
        conv_state.assign(4 * 8192, 0.0f);
        ssm_state.assign(32 * 128 * 128, 0.0f);
    }
};

struct KvCache {
    std::vector<std::array<float, 512>> k;       // (T, 2*256)
    std::vector<std::array<float, 512>> v;       // (T, 2*256)
    std::vector<std::array<float, 128>> idx_k;   // (T, 128)
    void reset() {
        k.clear();
        v.clear();
        idx_k.clear();
    }
};

#ifdef HEARTH_NPU_HAS_VULKAN
#include "qwen4_gpu.h"
#endif

void split_k4096_halves(const uint8_t *src, std::vector<uint8_t> &k0, std::vector<uint8_t> &k1) {
    // src shape: [64, 16, 8704] -> k0=[64, 8, 8704], k1=[64, 8, 8704]
    constexpr size_t half_row = 8 * kQ8nxChunkBytes;
    constexpr size_t full_row = 16 * kQ8nxChunkBytes;
    k0.resize(64 * half_row);
    k1.resize(64 * half_row);
    for (int r = 0; r < 64; ++r) {
        std::memcpy(k0.data() + r * half_row, src + r * full_row, half_row);
        std::memcpy(k1.data() + r * half_row, src + r * full_row + half_row, half_row);
    }
}

void apply_partial_rope_inplace(float *x, int n_heads, int head_dim, int pos) {
    constexpr int half = kRopeDim / 2;
    float cos_v[half], sin_v[half];
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / std::pow(kRopeTheta, static_cast<float>(2 * i) / static_cast<float>(kRopeDim));
        float ang = static_cast<float>(pos) * freq;
        cos_v[i] = std::cos(ang);
        sin_v[i] = std::sin(ang);
    }
    for (int h = 0; h < n_heads; ++h) {
        float *xh = x + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float x0 = xh[i];
            float x1 = xh[i + half];
            xh[i] = x0 * cos_v[i] - x1 * sin_v[i];
            xh[i + half] = x0 * sin_v[i] + x1 * cos_v[i];
        }
    }
}

inline bool claim_back_rb(std::atomic<uint64_t> &range, uint32_t max_step, uint32_t &out_lo, uint32_t &out_hi) {
    uint64_t cur = range.load(std::memory_order_relaxed);
    while (true) {
        const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(cur >> 32);
        if (hi <= lo) return false;
        const uint32_t take = std::min(max_step, hi - lo);
        const uint32_t new_hi = hi - take;
        const uint64_t next = (static_cast<uint64_t>(new_hi) << 32) | static_cast<uint64_t>(lo);
        if (range.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            out_lo = new_hi;
            out_hi = hi;
            return true;
        }
    }
}

struct PersistentNpuWorker {
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::function<void()> fn;
    bool has_job = false;
    bool stop = false;
    std::thread thr;

    PersistentNpuWorker() {
        thr = std::thread([this]() {
            while (true) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_start.wait(lk, [this]() { return has_job || stop; });
                    if (stop && !has_job) return;
                    job = std::move(fn);
                }
                job();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    has_job = false;
                }
                cv_done.notify_one();
            }
        });
    }

    ~PersistentNpuWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_start.notify_one();
        if (thr.joinable()) thr.join();
    }

    void start(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(job);
            has_job = true;
        }
        cv_start.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this]() { return !has_job; });
    }
};

}  // namespace

constexpr int kMaxPrefixSlots = 8;

struct PrefixSnapshot {
    bool valid = false;
    std::array<DeltaNetState, kNumLayers> dn_states;
    std::array<KvCache, kNumLayers> kv_caches;
    std::vector<float> ple_conv_hist;
    std::vector<int32_t> token_history;
};

struct hearth_qwen4_ctx {
    hearth_npu_pool *pool = nullptr;  // borrowed, owned by caller
    MmapSafetensors sf;
    PleSidecar ple;
    PersistentNpuWorker npu_worker;

    const uint16_t *embed_tokens_bf16 = nullptr;
    int64_t vocab_rows = kVocabSize;
    const uint8_t *lm_head_ptr = nullptr;

    std::vector<float> output_hc_norm;
    const uint16_t *output_hc_down = nullptr;
    const uint16_t *output_hc_up = nullptr;

    std::array<LayerWeights, kNumLayers> layers;
    std::array<DeltaNetState, kNumLayers> dn_states;
    std::array<KvCache, kNumLayers> kv_caches;
    std::vector<float> ple_conv_hist;  // 10 x 8192
    std::vector<int32_t> token_history;
    std::array<PrefixSnapshot, kMaxPrefixSlots> prefix_slots;
    PrefixSnapshot spec_snap;  // dedicated speculative-decoding rollback snapshot (isolated from prefix cache)
    std::atomic<int> cancel_flag{0};

    // Reusable NPU output scratch buffers (zero heap allocations in hot loop)
    std::vector<uint16_t> npu_bf16_m1;   // up to 242 * 1024 (lm_head)
    std::vector<uint16_t> npu_bf16_m16;  // up to 8 * 16 * 1024 (qkv_proj)
    hearth_npu_weight_bo *wbo_lm_head = nullptr;
#ifdef HEARTH_NPU_HAS_VULKAN
    hearth_vk_ctx *vk = nullptr;
    std::unique_ptr<Qwen4Gpu> gpu;
    bool resident_experts = false;
    std::unordered_map<const uint8_t *, hearth_vk_weight_view *> vk_weights;
    std::array<hearth_vk_deltanet_state *, kNumLayers> vk_dn_states{};
    std::array<bool, kNumLayers> vk_dn_dirty{};
    bool vk_dn_synced = false;
    std::mutex vk_weights_mu;
    PersistentNpuWorker igpu_worker;
    double step_igpu_ms = 0.0;
    uint32_t step_igpu_dispatches = 0;

    hearth_vk_weight_view *get_vk_weight_view_bytes(const uint8_t *w_ptr, size_t bytes) {
        if (!vk || gpu || !w_ptr || bytes == 0) return nullptr;
        std::lock_guard<std::mutex> lk(vk_weights_mu);
        auto it = vk_weights.find(w_ptr);
        if (it != vk_weights.end()) return it->second;
        char err[128]{};
        hearth_vk_weight_view *v = hearth_vk_import_weights(vk, w_ptr, bytes, err, sizeof(err));
        if (!v && err[0]) {
            std::fprintf(stderr, "[hearth-npu] Vulkan weight import (%zu bytes) failed: %s\n", bytes, err);
        }
        vk_weights.emplace(w_ptr, v);
        return v;
    }

    hearth_vk_weight_view *get_vk_weight_view(const uint8_t *w_ptr, uint32_t total_rb, uint32_t kc) {
        const size_t bytes = static_cast<size_t>(total_rb) * kc * kQ8nxChunkBytes;
        return get_vk_weight_view_bytes(w_ptr, bytes);
    }
#endif
    bool has_q4k_fast = false;
    bool use_npu_q4k_moe = true;
    int hetero_cpu_threads = 11;

    ~hearth_qwen4_ctx() {
#ifdef HEARTH_NPU_HAS_VULKAN
        gpu.reset();
        if (vk) {
            for (int l = 0; l < kNumLayers; ++l) {
                if (vk_dn_states[l]) {
                    hearth_vk_deltanet_destroy(vk, vk_dn_states[l]);
                    vk_dn_states[l] = nullptr;
                }
            }
            for (auto &kv : vk_weights) {
                hearth_vk_destroy_weights(vk, kv.second);
            }
            vk_weights.clear();
            hearth_vk_destroy(vk);
            vk = nullptr;
        }
#endif
        hearth_npu_weight_bo_destroy(wbo_lm_head);
        for (auto &lw : layers) {
            hearth_npu_weight_bo_destroy(lw.wbo_qkv_gate);
            hearth_npu_weight_bo_destroy(lw.wbo_q_proj);
            hearth_npu_weight_bo_destroy(lw.wbo_out_k0);
            hearth_npu_weight_bo_destroy(lw.wbo_share_gu);
        }
    }

    void sync_host() {
#ifdef HEARTH_NPU_HAS_VULKAN
        if (gpu) gpu->sync(true, token_history.size(), dn_states, kv_caches, ple_conv_hist);
        for (int i=0; i<kNumLayers; ++i) {
            if (!vk_dn_dirty[i]) continue;
            hearth_vk_deltanet_sync_to_host(vk, vk_dn_states[i],
                                           dn_states[i].conv_state.data(), dn_states[i].ssm_state.data());
            vk_dn_dirty[i] = false;
        }
#endif
    }

    void host_replaced() {
#ifdef HEARTH_NPU_HAS_VULKAN
        if (gpu) gpu->invalidate();
        vk_dn_dirty.fill(false);
        vk_dn_synced = false;
#endif
    }

    void reset_state() {
        host_replaced();
        for (int l = 0; l < kNumLayers; ++l) {
            if ((l % 4) == 3) kv_caches[l].reset();
            else dn_states[l].reset();
        }
        ple_conv_hist.assign(10 * 8192, 0.0f);
        token_history.clear();
    }

    void hc_mix_run(const float *res_hc,
                    const float *norm_w,
                    const uint16_t *down_inject_w,
                    const uint16_t *up_w,
                    const uint16_t *down_w,
                    float *out_cur_2048,
                    float *out_inject_4) const {
        float xn[kHcDim];
        for (int s = 0; s < kHcMult; ++s) {
            rms_norm_vec(res_hc + s * kHidden, norm_w + s * kHidden, xn + s * kHidden, kHidden);
        }
        float lo[kHcLowRank];
        if (down_inject_w) {
            float lo_inj[kHcLowRank + kHcMult];
            matvec_bf16(down_inject_w, xn, lo_inj, kHcLowRank + kHcMult, kHcDim);
            for (int i = 0; i < kHcLowRank; ++i) lo[i] = silu_f(lo_inj[i] * 0.25f);
            for (int i = 0; i < kHcMult; ++i) out_inject_4[i] = lo_inj[kHcLowRank + i] * 0.25f;
        } else {
            float lo_raw[kHcLowRank];
            matvec_bf16(down_w, xn, lo_raw, kHcLowRank, kHcDim);
            for (int i = 0; i < kHcLowRank; ++i) lo[i] = silu_f(lo_raw[i] * 0.25f);
        }
        float gate[kHcDim];
        matvec_bf16(up_w, lo, gate, kHcDim, kHcLowRank);
        std::memset(out_cur_2048, 0, kHidden * sizeof(float));
        for (int s = 0; s < kHcMult; ++s) {
            for (int i = 0; i < kHidden; ++i) {
                int idx = s * kHidden + i;
                out_cur_2048[i] += xn[idx] * sigmoid_f(gate[idx]);
            }
        }
        for (int i = 0; i < kHidden; ++i) out_cur_2048[i] *= 0.25f;
    }

    // Milestone 8+: Batched Hyper-Connection mix across arbitrary M (up to 256!) tokens!
    void hc_mix_batch(const float *res_hc_flat,
                      int M,
                      const float *norm_w,
                      const uint16_t *down_inject_w,
                      const uint16_t *up_w,
                      float *out_cur_flat,
                      float *out_inject_flat) const {
        std::vector<float> xn(static_cast<size_t>(M) * kHcDim);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
        for (int m = 0; m < M; ++m) {
            const float *rm = res_hc_flat + static_cast<size_t>(m) * kHcDim;
            float *xm = xn.data() + static_cast<size_t>(m) * kHcDim;
            for (int s = 0; s < kHcMult; ++s) {
                rms_norm_vec(rm + s * kHidden, norm_w + s * kHidden, xm + s * kHidden, kHidden);
            }
        }
        std::vector<float> lo_inj(static_cast<size_t>(M) * (kHcLowRank + kHcMult));
        gemm_bf16_batch(down_inject_w, xn.data(), lo_inj.data(), M, kHcLowRank + kHcMult, kHcDim);
        std::vector<float> lo(static_cast<size_t>(M) * kHcLowRank);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 16)
#endif
        for (int m = 0; m < M; ++m) {
            const float *src = lo_inj.data() + static_cast<size_t>(m) * (kHcLowRank + kHcMult);
            float *lo_m = lo.data() + static_cast<size_t>(m) * kHcLowRank;
            float *inj_m = out_inject_flat + static_cast<size_t>(m) * kHcMult;
            for (int i = 0; i < kHcLowRank; ++i) lo_m[i] = silu_f(src[i] * 0.25f);
            for (int i = 0; i < kHcMult; ++i) inj_m[i] = src[kHcLowRank + i] * 0.25f;
        }
        std::vector<float> gate(static_cast<size_t>(M) * kHcDim);
        gemm_bf16_batch(up_w, lo.data(), gate.data(), M, kHcDim, kHcLowRank);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
        for (int m = 0; m < M; ++m) {
            float *cm = out_cur_flat + static_cast<size_t>(m) * kHidden;
            const float *xm = xn.data() + static_cast<size_t>(m) * kHcDim;
            const float *gm = gate.data() + static_cast<size_t>(m) * kHcDim;
            std::memset(cm, 0, kHidden * sizeof(float));
            for (int s = 0; s < kHcMult; ++s) {
                const float *xms = xm + s * kHidden;
                const float *gms = gm + s * kHidden;
                for (int i = 0; i < kHidden; ++i) cm[i] += xms[i] * sigmoid_f(gms[i]);
            }
            for (int i = 0; i < kHidden; ++i) cm[i] *= 0.25f;
        }
    }

    void hc_combine_run(float *res_hc, const float *block_out_2048, const float *inject_4) const {
        for (int s = 0; s < kHcMult; ++s) {
            const float w = 2.0f * sigmoid_f(inject_4[s]);
            float *dst = res_hc + s * kHidden;
            for (int i = 0; i < kHidden; ++i) dst[i] += w * block_out_2048[i];
        }
    }

    // Milestone 7: Self-balancing heterogeneous M=1 Q8NX projection!
    // 32-core AIE2P NPU (`q8nx_1024_m7`) steals 1024-row tiles from front WHILE 11 Zen 5 AVX-512 cores
    // concurrently steal 4-row-block chunks from back until they meet in the middle!
    int q8nx_hetero_m1(const float *x_f32,
                       const uint8_t *x_packed_4352,
                       const uint8_t *w_ptr,
                       uint32_t total_rb,
                       float *y_out_f32,
                       double &npu_k_us,
                       double &npu_t_us,
                       uint32_t &dispatches,
                       char *err_buf,
                       size_t err_buf_len,
                       const hearth_npu_weight_bo *wbo = nullptr) {
        // Avoid NPU single-tile tail stall on small M=1 matrices (< 8 tiles = 17.8 MB) where
        // 12 Zen 5 AVX-512 cores finish faster (~135-270 us) than 1 NPU launch (~480 us).
        if (total_rb < 256) {
            q8nx_matvec_cpu(w_ptr, static_cast<int>(total_rb), 8, x_f32, y_out_f32);
            return 0;
        }
        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(total_rb) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);

        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        npu_worker.start([&]() {
            if (wbo) {
                worker_rc = hearth_npu_pool_exec_steal_front_wbo(
                    pool, "q8nx_1024_m7", x_packed_4352, wbo,
                    npu_bf16_m1.data(), 1024 * 2, 32, &range_u64, &tiles_claimed,
                    &npu_st, worker_err, sizeof(worker_err));
            } else {
                worker_rc = hearth_npu_pool_exec_steal_front(
                    pool, "q8nx_1024_m7", x_packed_4352, w_ptr, kQ8Tile1024Bytes,
                    npu_bf16_m1.data(), 1024 * 2, 32, &range_u64, &tiles_claimed,
                    &npu_st, worker_err, sizeof(worker_err));
            }
        });

#ifdef HEARTH_NPU_HAS_VULKAN
        hearth_vk_weight_view *vk_wv = (vk && total_rb >= 64) ? get_vk_weight_view(w_ptr, total_rb, 8) : nullptr;
        if (vk_wv) {
            // Single large dispatch per projection to eliminate repeated vkQueueSubmit/vkWaitForFences stalls
            const uint32_t vk_chunk = (total_rb >= 1024) ? 3072u : (total_rb / 2u);
            igpu_worker.start([&]() {
                uint32_t r0 = 0, r1 = 0;
                char vk_err[128]{};
                if (claim_back_rb(*range_atom, vk_chunk, r0, r1)) {
                    double gm = 0.0;
                    if (hearth_vk_q8nx_gemm(vk, vk_wv, r0, r1 - r0, 8, 1u,
                                            x_f32, static_cast<uint32_t>(kHidden),
                                            y_out_f32, total_rb * 32u,
                                            r0 * 32u, &gm, vk_err, sizeof(vk_err)) == 0) {
                        step_igpu_ms += gm;
                        step_igpu_dispatches += 1;
                    }
                }
            });
        }
#endif

        // Zen 5 AVX-512 VNNI physical cores run concurrently (1 core dedicated to NPU DMA/worker!)
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        alignas(64) int16_t xq[kHidden];
        alignas(64) float xs[64];
        quantize_x_i16_sum(x_f32, 8, xq, xs, nullptr);
#endif
#ifdef _OPENMP
#pragma omp parallel num_threads(hetero_cpu_threads)
#endif
        {
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    q8nx_rb_eval_vnni(w_ptr, static_cast<int>(r), 8, xq, xs, y_out_f32 + r * 32);
#else
                    q8nx_rb_eval_cpu(w_ptr, static_cast<int>(r), 8, x_f32, y_out_f32 + r * 32);
#endif
                }
            }
        }

        npu_worker.wait();
#ifdef HEARTH_NPU_HAS_VULKAN
        if (vk_wv) igpu_worker.wait();
#endif
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU hetero M1 worker failed");
            return worker_rc;
        }
        if (tiles_claimed > 0) {
            bf16_to_f32_vec(npu_bf16_m1.data(), y_out_f32, static_cast<int>(tiles_claimed * 1024));
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += tiles_claimed;
        }
        return 0;
    }

    // Milestone 8: Fused two-matrix heterogeneous M=1 Q8NX projection sharing `x_packed_4352`
    // (e.g., DeltaNet `qkv_proj` [256 rb] + `gate_proj` [128 rb] = 12 full NPU tiles in ONE pass!).
    int q8nx_hetero_m1_pair(const float *x_f32,
                            const uint8_t *x_packed_4352,
                            const uint8_t *w_a,
                            uint32_t rb_a,
                            float *y_a,
                            const uint8_t *w_b,
                            uint32_t rb_b,
                            float *y_b,
                            double &npu_k_us,
                            double &npu_t_us,
                            uint32_t &dispatches,
                            char *err_buf,
                            size_t err_buf_len,
                            const hearth_npu_weight_bo *wbo = nullptr) {
        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        const uint32_t tiles_a = rb_a / 32;
        const uint32_t tiles_b = rb_b / 32;
        const uint32_t total_tiles = tiles_a + tiles_b;
        const uint32_t total_rb = rb_a + rb_b;

        std::vector<const void *> w_ptrs;
        std::vector<void *> out_ptrs;
        if (!wbo) {
            w_ptrs.resize(total_tiles);
            out_ptrs.resize(total_tiles);
            for (uint32_t t = 0; t < tiles_a; ++t) {
                w_ptrs[t] = w_a + static_cast<size_t>(t) * kQ8Tile1024Bytes;
                out_ptrs[t] = npu_bf16_m1.data() + static_cast<size_t>(t) * 1024;
            }
            for (uint32_t t = 0; t < tiles_b; ++t) {
                w_ptrs[tiles_a + t] = w_b + static_cast<size_t>(t) * kQ8Tile1024Bytes;
                out_ptrs[tiles_a + t] = npu_bf16_m1.data() + static_cast<size_t>(tiles_a + t) * 1024;
            }
        }

        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(total_rb) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);

        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        npu_worker.start([&]() {
            if (wbo) {
                worker_rc = hearth_npu_pool_exec_steal_front_wbo(
                    pool, "q8nx_1024_m7", x_packed_4352, wbo,
                    npu_bf16_m1.data(), 1024 * 2, 32,
                    &range_u64, &tiles_claimed, &npu_st, worker_err, sizeof(worker_err));
            } else {
                worker_rc = hearth_npu_pool_exec_steal_front_grouped(
                    pool, "q8nx_1024_m7", x_packed_4352,
                    w_ptrs.data(), kQ8Tile1024Bytes, 1,
                    out_ptrs.data(), 1024 * 2, 32,
                    &range_u64, &tiles_claimed, &npu_st, worker_err, sizeof(worker_err));
            }
        });

#ifdef HEARTH_NPU_HAS_VULKAN
        hearth_vk_weight_view *vk_wb = (vk && rb_b >= 64) ? get_vk_weight_view(w_b, rb_b, 8) : nullptr;
        uint32_t vk_r0 = 0, vk_r1 = 0;
        const bool vk_claimed = (vk_wb && claim_back_rb(*range_atom, rb_b, vk_r0, vk_r1) && vk_r0 == rb_a);
        if (vk_claimed) {
            // Single full-matrix dispatch of w_b (gate_proj = 128 rb) on iGPU while NPU+CPU run w_a (qkv_proj)
            igpu_worker.start([&]() {
                char vk_err[128]{};
                double gm = 0.0;
                if (hearth_vk_q8nx_gemm(vk, vk_wb, 0u, vk_r1 - vk_r0, 8, 1u,
                                        x_f32, static_cast<uint32_t>(kHidden),
                                        y_b, rb_b * 32u, 0u,
                                        &gm, vk_err, sizeof(vk_err)) == 0) {
                    step_igpu_ms += gm;
                    step_igpu_dispatches += 1;
                }
            });
        }
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        alignas(64) int16_t xq[kHidden];
        alignas(64) float xs[64];
        quantize_x_i16_sum(x_f32, 8, xq, xs, nullptr);
#endif
#ifdef _OPENMP
#pragma omp parallel num_threads(hetero_cpu_threads)
#endif
        {
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
                    if (r < rb_a) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        q8nx_rb_eval_vnni(w_a, static_cast<int>(r), 8, xq, xs, y_a + r * 32);
#else
                        q8nx_rb_eval_cpu(w_a, static_cast<int>(r), 8, x_f32, y_a + r * 32);
#endif
                    } else {
                        const uint32_t rb_local = r - rb_a;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        q8nx_rb_eval_vnni(w_b, static_cast<int>(rb_local), 8, xq, xs, y_b + rb_local * 32);
#else
                        q8nx_rb_eval_cpu(w_b, static_cast<int>(rb_local), 8, x_f32, y_b + rb_local * 32);
#endif
                    }
                }
            }
        }

        npu_worker.wait();
#ifdef HEARTH_NPU_HAS_VULKAN
        if (vk_claimed) igpu_worker.wait();
#endif
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU hetero pair worker failed");
            return worker_rc;
        }
        if (tiles_claimed > 0) {
            const uint32_t from_a = std::min(tiles_claimed, tiles_a);
            if (from_a > 0) {
                bf16_to_f32_vec(npu_bf16_m1.data(), y_a, static_cast<int>(from_a * 1024));
            }
            if (tiles_claimed > tiles_a) {
                const uint32_t from_b = tiles_claimed - tiles_a;
                bf16_to_f32_vec(npu_bf16_m1.data() + static_cast<size_t>(tiles_a) * 1024, y_b,
                                static_cast<int>(from_b * 1024));
            }
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += tiles_claimed;
        }
        return 0;
    }

    // Milestone 8: Lock-free work-stealing NPU + Zen 5 VNNI split for 2048x4096 output projections
    // (`ssm_out_proj` and `o_proj`): NPU steals 32-rb tiles from `k0` (same `q8nx_1024_m7` xclbin, 0 switches!)
    // WHILE Zen 5 cores compute `k1 @ x[2048:4096]` and then steal any unclaimed `k0` row-blocks from back!
    int q8nx_hetero_m1_k4096_split(const float *x_4096,
                                   const uint8_t *w_k0,
                                   const uint8_t *w_k1,
                                   float *y_out_2048,
                                   double &npu_k_us,
                                   double &npu_t_us,
                                   uint32_t &dispatches,
                                   char *err_buf,
                                   size_t err_buf_len,
                                   const hearth_npu_weight_bo *wbo_k0 = nullptr) {
        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        alignas(64) uint8_t x0_q16[4352];
        pack_x_q8nx_m7_i16(x_4096, x0_q16);

        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(64) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);

        alignas(64) uint16_t y0_bf16[kHidden];
        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        npu_worker.start([&]() {
            if (wbo_k0) {
                worker_rc = hearth_npu_pool_exec_steal_front_wbo(
                    pool, "q8nx_1024_m7", x0_q16, wbo_k0,
                    y0_bf16, 1024 * 2, 32, &range_u64, &tiles_claimed,
                    &npu_st, worker_err, sizeof(worker_err));
            } else {
                worker_rc = hearth_npu_pool_exec_steal_front(
                    pool, "q8nx_1024_m7", x0_q16, w_k0, kQ8Tile1024Bytes,
                    y0_bf16, 1024 * 2, 32, &range_u64, &tiles_claimed,
                    &npu_st, worker_err, sizeof(worker_err));
            }
        });

        const float *x1 = x_4096 + kHidden;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        alignas(64) int16_t x0q[kHidden], x1q[kHidden];
        alignas(64) float x0s[64], x1s[64];
        quantize_x_i16_sum(x_4096, 8, x0q, x0s, nullptr);
        quantize_x_i16_sum(x1, 8, x1q, x1s, nullptr);
#endif
#ifdef _OPENMP
#pragma omp parallel num_threads(hetero_cpu_threads)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int r = 0; r < 64; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                q8nx_rb_eval_vnni(w_k1, r, 8, x1q, x1s, y_out_2048 + r * 32);
#else
                q8nx_rb_eval_cpu(w_k1, r, 8, x1, y_out_2048 + r * 32);
#endif
            }
            // Steal any unclaimed `k0` row-blocks from back so CPU never stalls waiting on NPU!
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
                    alignas(64) float tmp0[32];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    q8nx_rb_eval_vnni(w_k0, static_cast<int>(r), 8, x0q, x0s, tmp0);
#else
                    q8nx_rb_eval_cpu(w_k0, static_cast<int>(r), 8, x_4096, tmp0);
#endif
                    float *dst = y_out_2048 + r * 32;
                    for (int i = 0; i < 32; ++i) dst[i] += tmp0[i];
                }
            }
        }

        npu_worker.wait();
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU k4096 steal worker failed");
            return worker_rc;
        }
        if (tiles_claimed > 0) {
            alignas(64) float y0_f32[kHidden];
            const int n_elems = static_cast<int>(tiles_claimed * 1024);
            bf16_to_f32_vec(y0_bf16, y0_f32, n_elems);
            for (int i = 0; i < n_elems; ++i) y_out_2048[i] += y0_f32[i];
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += tiles_claimed;
        }
        return 0;
    }

    // Milestone 8: Heterogeneous 32-core NPU (`q4k_1024_fast`) + Zen 5 MoE gate/up + shared expert!
    // NPU steals `(gate[e], up[e])` expert pairs from front (`0..7`) WHILE Zen 5 cores compute
    // the Q8NX shared expert AND steal remaining routed expert pairs from back (`7..0`)!
    int q4k_moe_hetero_gate_up_and_shared(const uint8_t *const *gate_ptrs,
                                          const uint8_t *const *up_ptrs,
                                          const LayerWeights &lw,
                                          const float *cur,
                                          float h_f32[kTopKExperts][kMoeInter],
                                          float sd_f32[kHidden],
                                          double &npu_k_us,
                                          double &npu_t_us,
                                          uint32_t &dispatches,
                                          char *err_buf,
                                          size_t err_buf_len) {
        if (!has_q4k_fast || !use_npu_q4k_moe) {
            // Milestone 8+ (zero-copy, zero-switch NPU overlap!):
            // 32-core NPU (`q8nx_1024_m7`, pre-staged WBO = 0 memcpy, 0 fabric switches!) computes
            // `share_gate` (16 rb) + `share_up` (16 rb) = 1 exact 1024x2048 tile CONCURRENTLY
            // while 11 Zen 5 AVX-512 VNNI cores compute all 8 routed Q4_K experts' gate+up!
            constexpr size_t kShareHalfBytes = 16 * 8 * kQ8nxChunkBytes;
            alignas(64) uint8_t cur_q16[4352];
            pack_x_q8nx_m7_i16(cur, cur_q16);
            alignas(64) uint16_t share_bf16[2 * kMoeInter];
            uint16_t *sg_bf16 = share_bf16;
            uint16_t *su_bf16 = share_bf16 + kMoeInter;
            const void *share_w[2] = {lw.share_gate_ptr, lw.share_up_ptr};
            void *share_out[2] = {sg_bf16, su_bf16};
            hearth_npu_run_stats npu_st{};
            int worker_rc = 0;
            char worker_err[256] = {0};
            alignas(64) uint64_t one_tile_range = static_cast<uint64_t>(32) << 32;
            uint32_t one_claimed = 0;

            npu_worker.start([&]() {
                if (lw.wbo_share_gu) {
                    worker_rc = hearth_npu_pool_exec_steal_front_wbo(
                        pool, "q8nx_1024_m7", cur_q16, lw.wbo_share_gu,
                        share_bf16, 1024 * 2, 32,
                        &one_tile_range, &one_claimed, &npu_st, worker_err, sizeof(worker_err));
                } else {
                    worker_rc = hearth_npu_pool_exec_grouped_ptrs(
                        pool, "q8nx_1024_m7", cur_q16,
                        share_w, kShareHalfBytes, 2,
                        share_out, kMoeInter * 2, 1,
                        &npu_st, worker_err, sizeof(worker_err));
                }
            });

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            alignas(64) int16_t xq[kHidden];
            alignas(64) float xs[64], xsum[64];
            quantize_x_i16_sum(cur, 8, xq, xs, xsum);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(hetero_cpu_threads)
#endif
            for (int er = 0; er < kTopKExperts * 16; ++er) {
                const int e = er / 16;
                const int r = er % 16;
                alignas(64) float g32[32], u32[32];
                q4k_eval_rb_vnni(gate_ptrs[e], r, 8, xq, xs, xsum, g32);
                q4k_eval_rb_vnni(up_ptrs[e], r, 8, xq, xs, xsum, u32);
                float *dst = h_f32[e] + r * 32;
                for (int i = 0; i < 32; ++i) dst[i] = silu_f(g32[i]) * u32[i];
            }
#else
            q4k_moe_gate_up_8exp_cpu(gate_ptrs, up_ptrs, cur, h_f32);
#endif
            npu_worker.wait();
            if (worker_rc != 0) {
                write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU shared expert worker failed");
                return worker_rc;
            }
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += 1;

            alignas(64) float sg_f32[kMoeInter], su_f32[kMoeInter], sh_f32[kMoeInter];
            bf16_to_f32_vec(sg_bf16, sg_f32, kMoeInter);
            bf16_to_f32_vec(su_bf16, su_f32, kMoeInter);
            for (int i = 0; i < kMoeInter; ++i) sh_f32[i] = silu_f(sg_f32[i]) * su_f32[i];
            q8nx_matvec_cpu(lw.share_down_ptr, 64, 2, sh_f32, sd_f32);
            return 0;
        }

        alignas(64) uint16_t cur_bf16[kHidden];
        f32_to_bf16_vec(cur, cur_bf16, kHidden);

        alignas(64) uint16_t npu_gate_bf16[kTopKExperts][kMoeInter];
        alignas(64) uint16_t npu_up_bf16[kTopKExperts][kMoeInter];
        const void *w_sub_ptrs[kTopKExperts * 2];
        void *out_sub_ptrs[kTopKExperts * 2];
        for (int e = 0; e < kTopKExperts; ++e) {
            w_sub_ptrs[e * 2 + 0] = gate_ptrs[e];
            w_sub_ptrs[e * 2 + 1] = up_ptrs[e];
            out_sub_ptrs[e * 2 + 0] = npu_gate_bf16[e];
            out_sub_ptrs[e * 2 + 1] = npu_up_bf16[e];
        }

        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(kTopKExperts) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);

        uint32_t experts_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        constexpr size_t kQ4ExpBytes = 16 * 8 * kQ4kChunkBytes;
        npu_worker.start([&]() {
            worker_rc = hearth_npu_pool_exec_steal_front_grouped(
                pool, "q4k_1024_fast", cur_bf16,
                w_sub_ptrs, kQ4ExpBytes, 2,
                out_sub_ptrs, kMoeInter * 2, 1,
                &range_u64, &experts_claimed, &npu_st, worker_err, sizeof(worker_err));
        });

        // Concurrently on Zen 5: compute Q8NX shared expert FIRST (fully hidden behind NPU!),
        // then steal remaining routed expert pairs from back (`e = 7, 6, ...`) until meeting NPU!
        alignas(64) float sg_f32[kMoeInter], su_f32[kMoeInter], sh_f32[kMoeInter];
#ifdef _OPENMP
#pragma omp parallel num_threads(hetero_cpu_threads)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int r = 0; r < 16; ++r) {
                q8nx_rb_eval_cpu(lw.share_gate_ptr, r, 8, cur, sg_f32 + r * 32);
                q8nx_rb_eval_cpu(lw.share_up_ptr, r, 8, cur, su_f32 + r * 32);
            }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
            {
                for (int i = 0; i < kMoeInter; ++i) sh_f32[i] = silu_f(sg_f32[i]) * su_f32[i];
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int r = 0; r < 64; ++r) {
                q8nx_rb_eval_cpu(lw.share_down_ptr, r, 2, sh_f32, sd_f32 + r * 32);
            }

            // Steal remaining whole experts from back while NPU steals from front!
            uint32_t e0 = 0, e1 = 0;
            while (claim_back_rb(*range_atom, 1, e0, e1)) {
                const uint32_t e = e0;
                for (int r = 0; r < 16; ++r) {
                    alignas(64) float g32[32], u32[32];
                    q4k_eval_rb_1(gate_ptrs[e], r, 8, cur, g32);
                    q4k_eval_rb_1(up_ptrs[e], r, 8, cur, u32);
                    float *dst = h_f32[e] + r * 32;
                    for (int i = 0; i < 32; ++i) dst[i] = silu_f(g32[i]) * u32[i];
                }
            }
        }

        npu_worker.wait();
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU Q4_K MoE worker failed");
            return worker_rc;
        }
        if (experts_claimed > 0) {
            for (uint32_t e = 0; e < experts_claimed; ++e) {
                alignas(64) float gf[kMoeInter], uf[kMoeInter];
                bf16_to_f32_vec(npu_gate_bf16[e], gf, kMoeInter);
                bf16_to_f32_vec(npu_up_bf16[e], uf, kMoeInter);
                for (int i = 0; i < kMoeInter; ++i) h_f32[e][i] = silu_f(gf[i]) * uf[i];
            }
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += experts_claimed;
        }
        return 0;
    }

    // Milestone 7: Self-balancing heterogeneous M<=16 Q8NX GEMM prefill!
    // 32-core AIE2P NPU (`q8nx_gemm_m16_m7` mmul<8,8,8> 512 MACs/cycle!) steals 1024-row tiles from front
    // WHILE 11 Zen 5 AVX-512 cores concurrently steal 4-row-block chunks from back!
    int q8nx_hetero_m16(const float *X_flat,
                        const uint8_t *x_packed_36864,
                        int cur_m,
                        const uint8_t *w_ptr,
                        uint32_t total_rb,
                        float *y_tokens_flat,
                        int out_dim,
                        double &npu_k_us,
                        double &npu_t_us,
                        uint32_t &dispatches,
                        char *err_buf,
                        size_t err_buf_len) {
        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(total_rb) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);

        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        // Pre-quantize X once for CPU AVX-512 VNNI workers
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        std::vector<int16_t> XQ(static_cast<size_t>(cur_m) * kHidden);
        std::vector<float> XS(static_cast<size_t>(cur_m) * 64);
        for (int m = 0; m < cur_m; ++m) {
            quantize_x_i16_sum(X_flat + static_cast<size_t>(m) * kHidden, 8,
                               XQ.data() + static_cast<size_t>(m) * kHidden,
                               XS.data() + static_cast<size_t>(m) * 64, nullptr);
        }
#endif
        npu_worker.start([&]() {
            worker_rc = hearth_npu_pool_exec_steal_front(
                pool, "q8nx_gemm_m16_m7", x_packed_36864, w_ptr, kQ8Tile1024Bytes,
                npu_bf16_m16.data(), 16 * 1024 * 2, 32, &range_u64, &tiles_claimed,
                &npu_st, worker_err, sizeof(worker_err));
        });

#ifdef HEARTH_NPU_HAS_VULKAN
        hearth_vk_weight_view *vk_wv = (vk && total_rb >= 64) ? get_vk_weight_view(w_ptr, total_rb, 8) : nullptr;
        if (vk_wv) {
            igpu_worker.start([&]() {
                uint32_t r0 = 0, r1 = 0;
                char vk_err[128]{};
                while (claim_back_rb(*range_atom, 32, r0, r1)) {
                    double gm = 0.0;
                    if (hearth_vk_q8nx_gemm(vk, vk_wv, r0, r1 - r0, 8, static_cast<uint32_t>(cur_m),
                                            X_flat, static_cast<uint32_t>(kHidden),
                                            y_tokens_flat, static_cast<uint32_t>(out_dim),
                                            r0 * 32u, &gm, vk_err, sizeof(vk_err)) == 0) {
                        step_igpu_ms += gm;
                        step_igpu_dispatches += 1;
                    }
                }
            });
        }
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(11)
#endif
        {
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    q8nx_gemm_rb_vnni(w_ptr, static_cast<int>(r), 8, XQ.data(), kHidden, XS.data(), 64,
                                      cur_m, y_tokens_flat, out_dim);
#else
                    q8nx_gemm_rb_cpu(w_ptr, static_cast<int>(r), 8, X_flat, kHidden, cur_m, y_tokens_flat, out_dim);
#endif
                }
            }
        }

        npu_worker.wait();
#ifdef HEARTH_NPU_HAS_VULKAN
        if (vk_wv) igpu_worker.wait();
#endif
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU hetero M16 worker failed");
            return worker_rc;
        }
        if (tiles_claimed > 0) {
            for (uint32_t t = 0; t < tiles_claimed; ++t) {
                for (int rb = 0; rb < 32; ++rb) {
                    const int row_base = static_cast<int>(t) * 1024 + rb * 32;
                    const uint16_t *src_rb = npu_bf16_m16.data() + (static_cast<size_t>(t) * 32 + rb) * 16 * 32;
                    for (int m = 0; m < cur_m; ++m) {
                        bf16_to_f32_vec(src_rb + m * 32,
                                        y_tokens_flat + static_cast<size_t>(m) * out_dim + row_base,
                                        32);
                    }
                }
            }
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += tiles_claimed;
        }
        return 0;
    }

    // Weight-stationary heterogeneous NPU (`q8nx_gemm_m16_m7`) + 11-core Zen 5 AVX-512 VNNI prefill!
    // Supports arbitrary M (up to 256 tokens): each claimed 32-rb weight tile (2.2 MB) is synced
    // ONCE to the NPU and reused across all ceil(M/16) sub-batches with 2-in-flight pipelining,
    // while 11 Zen 5 VNNI cores steal 4-rb chunks from the back simultaneously!
    int q8nx_prefill_proj(const float *X_flat,
                          const uint8_t *x_packed_36864,
                          int cur_m,
                          const uint8_t *w_ptr,
                          uint32_t total_rb,
                          float *y_tokens_flat,
                          int out_dim,
                          double &npu_k_us,
                          double &npu_t_us,
                          uint32_t &dispatches,
                          char *err_buf,
                          size_t err_buf_len) {
        if (cur_m <= 16 && x_packed_36864 != nullptr) {
            return q8nx_hetero_m16(X_flat, x_packed_36864, cur_m, w_ptr, total_rb,
                                   y_tokens_flat, out_dim, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len);
        }
        if (pool == nullptr || total_rb < 64 || (total_rb % 32) != 0) {
            q8nx_gemm_cpu_batch(w_ptr, static_cast<int>(total_rb), 8, X_flat, kHidden, cur_m, y_tokens_flat, out_dim);
            return 0;
        }

        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        const uint32_t num_subs = static_cast<uint32_t>((cur_m + 15) / 16);
        const uint32_t max_tiles = total_rb / 32;

        // Pack all M16 input sub-batches + CPU VNNI int16 quantization once in parallel
        std::vector<uint8_t> in0_subs(static_cast<size_t>(num_subs) * 36864u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (num_subs >= 2)
#endif
        for (uint32_t s = 0; s < num_subs; ++s) {
            const int m0 = static_cast<int>(s * 16);
            const int sub_m = std::min(16, cur_m - m0);
            pack_x_q8nx_m16_i8(X_flat + static_cast<size_t>(m0) * kHidden, sub_m,
                               in0_subs.data() + static_cast<size_t>(s) * 36864u);
        }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        std::vector<int16_t> XQ(static_cast<size_t>(cur_m) * kHidden);
        std::vector<float> XS(static_cast<size_t>(cur_m) * 64);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (cur_m >= 8)
#endif
        for (int m = 0; m < cur_m; ++m) {
            quantize_x_i16_sum(X_flat + static_cast<size_t>(m) * kHidden, 8,
                               XQ.data() + static_cast<size_t>(m) * kHidden,
                               XS.data() + static_cast<size_t>(m) * 64, nullptr);
        }
#endif

        // NPU output buffer: [max_tiles][num_subs][32_rb][16_m][32_r] BF16
        const size_t sub_out_elems = 16u * 1024u;
        const size_t tile_out_elems = static_cast<size_t>(num_subs) * sub_out_elems;
        std::vector<uint16_t> npu_bf16_all(static_cast<size_t>(max_tiles) * tile_out_elems);

        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(total_rb) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);
        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        npu_worker.start([&]() {
            worker_rc = hearth_npu_pool_exec_steal_front_multi_in0(
                pool, "q8nx_gemm_m16_m7",
                in0_subs.data(), num_subs,
                w_ptr, kQ8Tile1024Bytes,
                npu_bf16_all.data(),
                sub_out_elems * sizeof(uint16_t),
                tile_out_elems * sizeof(uint16_t),
                32, &range_u64, &tiles_claimed, &npu_st, worker_err, sizeof(worker_err));
        });

#ifdef HEARTH_NPU_HAS_VULKAN
        hearth_vk_weight_view *vk_wv = (vk && total_rb >= 64) ? get_vk_weight_view(w_ptr, total_rb, 8) : nullptr;
        if (vk_wv) {
            igpu_worker.start([&]() {
                uint32_t r0 = 0, r1 = 0;
                char vk_err[128]{};
                while (claim_back_rb(*range_atom, 32, r0, r1)) {
                    double gm = 0.0;
                    if (hearth_vk_q8nx_gemm(vk, vk_wv, r0, r1 - r0, 8, static_cast<uint32_t>(cur_m),
                                            X_flat, static_cast<uint32_t>(kHidden),
                                            y_tokens_flat, static_cast<uint32_t>(out_dim),
                                            r0 * 32u, &gm, vk_err, sizeof(vk_err)) == 0) {
                        step_igpu_ms += gm;
                        step_igpu_dispatches += 1;
                    }
                }
            });
        }
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(hetero_cpu_threads)
#endif
        {
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    q8nx_gemm_rb_vnni(w_ptr, static_cast<int>(r), 8, XQ.data(), kHidden, XS.data(), 64,
                                      cur_m, y_tokens_flat, out_dim);
#else
                    q8nx_gemm_rb_cpu(w_ptr, static_cast<int>(r), 8, X_flat, kHidden, cur_m, y_tokens_flat, out_dim);
#endif
                }
            }
        }

        npu_worker.wait();
#ifdef HEARTH_NPU_HAS_VULKAN
        if (vk_wv) igpu_worker.wait();
#endif
        if (worker_rc != 0) {
            write_err_q4(err_buf, err_buf_len, worker_err[0] ? worker_err : "NPU hetero multi-in0 worker failed");
            return worker_rc;
        }
        if (tiles_claimed > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (tiles_claimed * num_subs >= 8)
#endif
            for (uint32_t ts = 0; ts < tiles_claimed * num_subs; ++ts) {
                const uint32_t t = ts / num_subs;
                const uint32_t s = ts % num_subs;
                const int m0 = static_cast<int>(s * 16);
                const int sub_m = std::min(16, cur_m - m0);
                const uint16_t *sub_ptr = npu_bf16_all.data()
                    + static_cast<size_t>(t) * tile_out_elems
                    + static_cast<size_t>(s) * sub_out_elems;
                for (int rb = 0; rb < 32; ++rb) {
                    const int row_base = static_cast<int>(t) * 1024 + rb * 32;
                    const uint16_t *src_rb = sub_ptr + static_cast<size_t>(rb) * 16 * 32;
                    for (int m = 0; m < sub_m; ++m) {
                        bf16_to_f32_vec(src_rb + m * 32,
                                        y_tokens_flat + static_cast<size_t>(m0 + m) * out_dim + row_base,
                                        32);
                    }
                }
            }
            npu_k_us += npu_st.kernel_us;
            npu_t_us += npu_st.total_us;
            dispatches += tiles_claimed * num_subs;
        }
        return 0;
    }
};

extern "C" {

hearth_qwen4_ctx *hearth_qwen4_open(hearth_npu_pool *pool,
                                    const char *model_dir,
                                    const char *kernels_root,
                                    char *err_buf,
                                    size_t err_buf_len) {
    return hearth_qwen4_open_with_context(pool, model_dir, kernels_root, 65536, err_buf, err_buf_len);
}

hearth_qwen4_ctx *hearth_qwen4_open_with_context(hearth_npu_pool *pool,
                                                 const char *model_dir,
                                                 const char *kernels_root,
                                                 [[maybe_unused]] uint32_t context_length,
                                                 char *err_buf,
                                                 size_t err_buf_len) {
    try {
        if (!pool || !model_dir || !kernels_root) {
            throw std::invalid_argument("pool, model_dir, and kernels_root are required");
        }
        auto ctx = std::make_unique<hearth_qwen4_ctx>();
        ctx->pool = pool;
#ifdef HEARTH_NPU_HAS_VULKAN
        {
            char vk_err[256]{};
            ctx->vk = hearth_vk_create(HEARTH_VK_SHADER_PATH, vk_err, sizeof(vk_err));
            if (ctx->vk) {
                std::fprintf(stderr, "[hearth-npu] Vulkan %s GPU: %s\n",
                             hearth_vk_is_discrete(ctx->vk) ? "discrete" : "integrated",
                             hearth_vk_device_name(ctx->vk));
            } else {
                std::fprintf(stderr, "[hearth-npu] Vulkan disabled: %s\n", vk_err);
            }
        }
#endif
        ctx->npu_bf16_m1.resize(242 * 1024);
        ctx->npu_bf16_m16.resize(8 * 16 * 1024);

        const std::string kroot(kernels_root);
        struct SlotSpec {
            const char *name;
            std::string dir;
            size_t b0, b1, b2;
            uint32_t wu;
        };
        const std::vector<SlotSpec> slots = {
            {"q8nx_1024_m7",     kroot + "/kernels_q8nx_1024_m7",     4352,  32 * 8 * kQ8nxChunkBytes, 1024 * 2,      1024},
            {"q8nx_gemm_m16_m7", kroot + "/kernels_q8nx_gemm_m16_m7", 36864, 32 * 8 * kQ8nxChunkBytes, 16 * 1024 * 2, 16384},
        };
        for (const auto &s : slots) {
            int rc = hearth_npu_pool_register_slot(
                pool,
                s.name,
                (s.dir + "/aie.xclbin").c_str(),
                (s.dir + "/insts_main_sequence.bin").c_str(),
                s.b0, s.b1, s.b2, s.wu, err_buf, err_buf_len);
            if (rc != 0) return nullptr;
        }

        // Opt-in `q4k_1024_fast` MoE slot: switching between two 8-col .xclbins (`q8nx_1024_m7` <->
        // `q4k_1024_fast`) 80x/token forces ~2.3 ms AIE2P fabric reconfigurations per switch on amdxdna.
        // Keep `q8nx_1024_m7` locked resident (0 fabric switches!) across all decode projections by default.
        const char *env_q4k_moe = std::getenv("HEARTH_NPU_USE_Q4K_MOE");
        ctx->use_npu_q4k_moe = (env_q4k_moe && env_q4k_moe[0] == '1');
        if (const char *env_thr = std::getenv("HEARTH_NPU_CPU_THREADS")) {
            const int parsed = std::atoi(env_thr);
            if (parsed >= 1 && parsed <= 24) ctx->hetero_cpu_threads = parsed;
        }
        const std::string q4k_fast_dir = kroot + "/kernels_q4k_1024_fast";
        const std::string q4k_xclbin = q4k_fast_dir + "/aie.xclbin";
        const std::string q4k_insts = q4k_fast_dir + "/insts_main_sequence.bin";
        if (ctx->use_npu_q4k_moe && std::ifstream(q4k_xclbin).good() && std::ifstream(q4k_insts).good()) {
            char q4k_err[256] = {0};
            if (hearth_npu_pool_register_slot(
                    pool, "q4k_1024_fast", q4k_xclbin.c_str(), q4k_insts.c_str(),
                    kHidden * 2, 32 * 8 * kQ4kChunkBytes, 1024 * 2, 1024,
                    q4k_err, sizeof(q4k_err)) == 0) {
                ctx->has_q4k_fast = true;
            }
        }

        const std::string mdir(model_dir);
        ctx->sf.open_file(mdir + "/model.q4nx");
        ctx->ple.open_if_present(mdir);

        const auto &emb_meta = ctx->sf.meta("model.embed_tokens.weight");
        ctx->vocab_rows = emb_meta.shape[0];
        ctx->embed_tokens_bf16 = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr("model.embed_tokens.weight"));
        ctx->lm_head_ptr = ctx->sf.data_ptr("lm_head.weight");

        ctx->output_hc_norm = ctx->sf.load_f32("model.qwen4_hc.output_hc_norm.weight");
        ctx->output_hc_down = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr("model.qwen4_hc.output_hc_down.weight"));
        ctx->output_hc_up = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr("model.qwen4_hc.output_hc_up.weight"));

        for (int l = 0; l < kNumLayers; ++l) {
            auto &lw = ctx->layers[l];
            const std::string p = "model.layer." + std::to_string(l) + ".";
            lw.is_full_attn = ((l % 4) == 3);
            lw.is_ple = (l == 1) && ctx->ple.enabled();

            lw.hc_attn_norm = ctx->sf.load_f32(p + "qwen4_hc.hc_attn_norm.weight");
            lw.hc_attn_down_inject = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr(p + "qwen4_hc.hc_attn_down_inject.weight"));
            lw.hc_attn_up = ctx->sf.dequant_q8nx_bf16(p + "qwen4_hc.hc_attn_up.weight");
            lw.hc_ffn_norm = ctx->sf.load_f32(p + "qwen4_hc.hc_ffn_norm.weight");
            lw.hc_ffn_down_inject = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr(p + "qwen4_hc.hc_ffn_down_inject.weight"));
            lw.hc_ffn_up = reinterpret_cast<const uint16_t *>(ctx->sf.data_ptr(p + "qwen4_hc.hc_ffn_up.weight"));

            lw.moe_router_t = ctx->sf.load_f32_transposed_2d(p + "moe_router.weight");
            lw.shared_expert_gate = ctx->sf.load_f32(p + "shared_expert_gate.weight");

            lw.gate_exps_ptr = ctx->sf.data_ptr(p + "mlp.gate_exps_proj.weight");
            lw.up_exps_ptr = ctx->sf.data_ptr(p + "mlp.up_exps_proj.weight");
            lw.down_exps_ptr = ctx->sf.data_ptr(p + "mlp.down_exps_proj.weight");
            lw.share_gate_ptr = ctx->sf.data_ptr(p + "mlp.share_gate_exps_proj.weight");
            lw.share_up_ptr = ctx->sf.data_ptr(p + "mlp.share_up_exps_proj.weight");
            lw.share_down_ptr = ctx->sf.data_ptr(p + "mlp.share_down_exps_proj.weight");

            if (lw.is_full_attn) {
                lw.q_proj_ptr = ctx->sf.data_ptr(p + "self_attn.q_proj.weight");
                lw.k_proj_ptr = ctx->sf.data_ptr(p + "self_attn.k_proj.weight");
                lw.v_proj_ptr = ctx->sf.data_ptr(p + "self_attn.v_proj.weight");
                lw.o_proj_full_ptr = ctx->sf.data_ptr(p + "self_attn.o_proj.weight");
                split_k4096_halves(lw.o_proj_full_ptr, lw.o_proj_k0, lw.o_proj_k1);
                lw.q_norm = ctx->sf.load_f32(p + "self_attn.q_norm.weight");
                lw.k_norm = ctx->sf.load_f32(p + "self_attn.k_norm.weight");
                lw.idx_q_proj = ctx->sf.load_f32(p + "qwen4_indexer.q_proj.weight");
                lw.idx_k_proj = ctx->sf.load_f32(p + "qwen4_indexer.k_proj.weight");
                lw.idx_q_norm = ctx->sf.load_f32(p + "qwen4_indexer.q_norm.weight");
                lw.idx_k_norm = ctx->sf.load_f32(p + "qwen4_indexer.k_norm.weight");
            } else {
                lw.qkv_proj_ptr = ctx->sf.data_ptr(p + "linear_attn.qkv_proj.weight");
                lw.gate_proj_ptr = ctx->sf.data_ptr(p + "self_attn.gate_proj.weight");
                lw.ssm_out_full_ptr = ctx->sf.data_ptr(p + "linear_attn.ssm_out_proj.weight");
                split_k4096_halves(lw.ssm_out_full_ptr, lw.ssm_out_k0, lw.ssm_out_k1);
                lw.ssm_conv1d = ctx->sf.load_f32(p + "linear_attn.ssm_conv1d.weight");
                lw.ssm_a = ctx->sf.load_f32(p + "linear_attn.ssm_a");
                lw.ssm_dt_bias = ctx->sf.load_f32(p + "linear_attn.ssm_dt_bias");
                lw.ssm_alpha_t = ctx->sf.load_f32_transposed_2d(p + "linear_attn.ssm_alpha_proj.weight");
                lw.ssm_beta_t = ctx->sf.load_f32_transposed_2d(p + "linear_attn.ssm_beta_proj.weight");
                lw.ssm_norm = ctx->sf.load_f32(p + "linear_attn.ssm_norm.weight");
            }

            if (lw.is_ple) {
                lw.ple_key_ptr = ctx->sf.data_ptr(p + "qwen4_ple.ple_key.weight");
                lw.ple_val_ptr = ctx->sf.data_ptr(p + "qwen4_ple.ple_value.weight");
                lw.ple_norm_key = ctx->sf.load_f32(p + "qwen4_ple.ple_norm_key.weight");
                lw.ple_norm_query = ctx->sf.load_f32(p + "qwen4_ple.ple_norm_query.weight");
                lw.ple_norm_conv = ctx->sf.load_f32(p + "qwen4_ple.ple_norm_conv.weight");
                lw.ple_conv1d_t = ctx->sf.load_f32_transposed_2d(p + "qwen4_ple.ple_conv1d.weight");
            }
        }

        bool gpu_decode = false;
#ifdef HEARTH_NPU_HAS_VULKAN
        const char *gpu_env = std::getenv("HEARTH_NPU_GPU_DECODE");
        if (hearth_vk_is_discrete(ctx->vk) && (!gpu_env || gpu_env[0] != '0')) {
            try {
                auto graph = std::make_unique<Qwen4Gpu>(hearth_vk_decode_device(ctx->vk));
                graph->build(ctx->layers, ctx->output_hc_norm, ctx->output_hc_down,
                             ctx->output_hc_up, ctx->lm_head_ptr, context_length ? context_length : 65536);
                std::fprintf(stderr, "[hearth-npu] Qwen4 GPU decode: %s, %.2f GiB local, %u tokens, one submission/token\n",
                             hearth_vk_device_name(ctx->vk), graph->bytes()/double(1ull<<30), graph->capacity);
                ctx->gpu = std::move(graph);
                ctx->sf.release_pages();
                gpu_decode = true;
            } catch (const std::exception &ex) {
                std::fprintf(stderr, "[hearth-npu] Qwen4 GPU decode unavailable, using hybrid: %s\n", ex.what());
            }
        } else if (hearth_vk_is_discrete(ctx->vk)) {
            // Hybrid mode may keep all expert tables only on a large local heap.
            // Smaller cards can still run the ordinary tiled hybrid path.
            try {
                DecodeCommands probe(hearth_vk_decode_device(ctx->vk));
                ctx->resident_experts = probe.available_vram() >= Qwen4Gpu::min_vram;
            } catch (const std::exception &ex) {
                std::fprintf(stderr, "[hearth-npu] Skipping expert preload: %s\n", ex.what());
            }
        }
#endif
        // Pre-stage zero-copy persistent NPU weight tile BOs ONCE at load time (~748 MB total):
        // eliminates 100% of per-token `memcpy` + `bo_in1.sync()` (3x -> 1x DDR5 traffic) and
        // enables back-to-back double-queued hardware execution on all 32 AIE2P cores!
        const char *env_wbo = std::getenv("HEARTH_NPU_PRE_STAGE_WBO");
        const bool want_wbo = !gpu_decode && (!env_wbo || env_wbo[0] != '0');
        constexpr size_t kQ8TileBytes = 32 * 8 * kQ8nxChunkBytes;
        constexpr size_t kShareHalfBytes = 16 * 8 * kQ8nxChunkBytes;
        auto stage_contiguous_wbo = [&](const uint8_t *base_ptr, uint32_t n_tiles) -> hearth_npu_weight_bo * {
            if (!want_wbo || !base_ptr || n_tiles == 0) return nullptr;
            std::vector<const void *> ptrs(n_tiles);
            for (uint32_t t = 0; t < n_tiles; ++t) ptrs[t] = base_ptr + static_cast<size_t>(t) * kQ8TileBytes;
            char wbo_err[256] = {0};
            return hearth_npu_pool_create_weight_bo(
                pool, "q8nx_1024_m7", ptrs.data(), kQ8TileBytes, 1, n_tiles, wbo_err, sizeof(wbo_err));
        };
        if (want_wbo) {
            ctx->wbo_lm_head = stage_contiguous_wbo(ctx->lm_head_ptr, 128);
            for (int l = 0; l < kNumLayers; ++l) {
                auto &lw = ctx->layers[l];
                if (lw.is_full_attn) {
                    lw.wbo_q_proj = stage_contiguous_wbo(lw.q_proj_ptr, 6);
                    lw.wbo_out_k0 = stage_contiguous_wbo(lw.o_proj_k0.data(), 2);
                } else {
                    lw.wbo_qkv_gate = stage_contiguous_wbo(lw.qkv_proj_ptr, 8);
                    lw.wbo_out_k0 = stage_contiguous_wbo(lw.ssm_out_k0.data(), 2);
                }
                const void *share_ptrs[2] = {lw.share_gate_ptr, lw.share_up_ptr};
                char wbo_err[256] = {0};
                lw.wbo_share_gu = hearth_npu_pool_create_weight_bo(
                    pool, "q8nx_1024_m7", share_ptrs, kShareHalfBytes, 2, 1, wbo_err, sizeof(wbo_err));
            }
        }

#ifdef HEARTH_NPU_HAS_VULKAN
        if (ctx->vk && !gpu_decode) {
            ctx->get_vk_weight_view(ctx->lm_head_ptr, 7760, 8);
            constexpr size_t kQ4ExpBytesLocal = 16u * 8u * kQ4kChunkBytes;
            const size_t exp_table_bytes = static_cast<size_t>(kNumExperts) * kQ4ExpBytesLocal;
            for (int l = 0; l < kNumLayers; ++l) {
                const auto &lw = ctx->layers[l];
                if (lw.is_full_attn) {
                    if (lw.q_proj_ptr) ctx->get_vk_weight_view(lw.q_proj_ptr, 256, 8);
                } else {
                    if (lw.qkv_proj_ptr) ctx->get_vk_weight_view(lw.qkv_proj_ptr, 256, 8);
                    if (lw.gate_proj_ptr) ctx->get_vk_weight_view(lw.gate_proj_ptr, 128, 8);
                    if (!lw.ssm_out_k0.empty()) ctx->get_vk_weight_view(lw.ssm_out_k0.data(), 64, 8);
                    if (!lw.ssm_out_k1.empty()) ctx->get_vk_weight_view(lw.ssm_out_k1.data(), 64, 8);
                    char dn_err[128]{};
                    ctx->vk_dn_states[l] = hearth_vk_deltanet_create(ctx->vk, lw.ssm_conv1d.data(), dn_err, sizeof(dn_err));
                }
                if (ctx->resident_experts) {
                    if (lw.gate_exps_ptr) ctx->get_vk_weight_view_bytes(lw.gate_exps_ptr, exp_table_bytes);
                    if (lw.up_exps_ptr) ctx->get_vk_weight_view_bytes(lw.up_exps_ptr, exp_table_bytes);
                    if (lw.down_exps_ptr) ctx->get_vk_weight_view_bytes(lw.down_exps_ptr, exp_table_bytes);
                }
            }
        }
#endif

        ctx->reset_state();
        return ctx.release();
    } catch (const std::exception &ex) {
        write_err_q4(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void hearth_qwen4_reset(hearth_qwen4_ctx *ctx) {
    if (ctx) ctx->reset_state();
}

int hearth_qwen4_gpu_decode(const hearth_qwen4_ctx *ctx) {
#ifdef HEARTH_NPU_HAS_VULKAN
    return ctx && ctx->gpu && ctx->token_history.size() < ctx->gpu->capacity;
#else
    (void)ctx;
    return 0;
#endif
}

int hearth_qwen4_forward_token(hearth_qwen4_ctx *ctx,
                               int32_t token_id,
                               int32_t pos,
                               int compute_logits,
                               float *out_logits_248320,
                               hearth_qwen4_step_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len) {
    try {
        if (!ctx) throw std::invalid_argument("Null hearth_qwen4_ctx");
        if (compute_logits && !out_logits_248320) {
            throw std::invalid_argument("out_logits_248320 required when compute_logits != 0");
        }
        using clock = std::chrono::steady_clock;
        const auto t_wall0 = clock::now();

#ifdef HEARTH_NPU_HAS_VULKAN
        if (ctx->gpu) {
            if (hearth_qwen4_gpu_decode(ctx)) {
                ctx->gpu->sync(false, ctx->token_history.size(), ctx->dn_states, ctx->kv_caches, ctx->ple_conv_hist);
            } else {
                // Retain the existing sparse host path beyond the device KV capacity.
                ctx->sync_host();
            }
        }
#endif
        const int32_t tid = static_cast<int32_t>(
            ((static_cast<int64_t>(token_id) % ctx->vocab_rows) + ctx->vocab_rows) % ctx->vocab_rows);
        ctx->token_history.push_back(tid);

        // Initialize 4-stream residual state [4, 2048]
        alignas(64) float res_hc[kHcDim];
        const uint16_t *emb_row = ctx->embed_tokens_bf16 + static_cast<size_t>(tid) * kHidden;
        for (int i = 0; i < kHidden; ++i) {
            float v = bf16_to_f32(emb_row[i]);
            res_hc[i] = v;
            res_hc[kHidden + i] = v;
            res_hc[2 * kHidden + i] = v;
            res_hc[3 * kHidden + i] = v;
        }

#ifdef HEARTH_NPU_HAS_VULKAN
        if (ctx->gpu && ctx->token_history.size() <= ctx->gpu->capacity) {
            const double gpu_ms = ctx->gpu->step(res_hc, ctx->ple, ctx->token_history, pos,
                                                 compute_logits ? out_logits_248320 : nullptr);
            if (out_stats) {
                *out_stats = {};
                out_stats->wall_ms = std::chrono::duration<double, std::milli>(clock::now()-t_wall0).count();
                out_stats->igpu_ms = gpu_ms;
                out_stats->igpu_dispatches = ctx->gpu->dispatches(compute_logits);
                out_stats->cpu_ops_ms = out_stats->wall_ms - gpu_ms;
            }
            return 0;
        }
#endif
        double npu_k_us = 0.0;
        double npu_t_us = 0.0;
        uint32_t dispatches = 0;
        double lm_head_ms = 0.0;
        const uint32_t evicts_before = hearth_npu_pool_evict_count(ctx->pool);

        constexpr size_t kQ4ExpBytes = 16 * 8 * kQ4kChunkBytes;        // 606,208 B
        constexpr size_t kQ4DownBytes = 64 * 2 * kQ4kChunkBytes;       // 606,208 B

        alignas(64) float cur[kHidden];
        alignas(64) uint8_t cur_q16[4352];
        alignas(64) float inject[kHcMult];

        for (int l = 0; l < kNumLayers; ++l) {
            const auto &lw = ctx->layers[l];

            // --- Optional Layer 1 PLE Injection ---
            if (lw.is_ple) {
                alignas(64) float emb_f32[kHidden];
                alignas(64) uint8_t emb_q16[4352];
                ctx->ple.gather_2048(ctx->token_history, emb_f32);
                pack_x_q8nx_m7_i16(emb_f32, emb_q16);

                alignas(64) float key_f32[8192], val_f32[2048];
                if (int rc = ctx->q8nx_hetero_m1(
                        emb_f32, emb_q16, lw.ple_key_ptr, 256, key_f32,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                if (int rc = ctx->q8nx_hetero_m1(
                        emb_f32, emb_q16, lw.ple_val_ptr, 64, val_f32,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;

                float gated[8192], normed[8192];
                for (int s = 0; s < kHcMult; ++s) {
                    float kn[kHidden], qn[kHidden];
                    rms_norm_vec(key_f32 + s * kHidden, lw.ple_norm_key.data() + s * kHidden, kn, kHidden);
                    rms_norm_vec(res_hc + s * kHidden, lw.ple_norm_query.data() + s * kHidden, qn, kHidden);
                    float dot = 0.0f;
                    for (int i = 0; i < kHidden; ++i) dot += kn[i] * qn[i];
                    float sv = dot / std::sqrt(static_cast<float>(kHidden));
                    float g = sigmoid_f((sv >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::abs(sv), 1e-6f)));
                    for (int i = 0; i < kHidden; ++i) gated[s * kHidden + i] = val_f32[i] * g;
                    rms_norm_vec(gated + s * kHidden, lw.ple_norm_conv.data() + s * kHidden, normed + s * kHidden, kHidden);
                }

                // Shift dilated conv history (10 x 8192) and apply taps at 0, 3, 6, 9
                std::memmove(ctx->ple_conv_hist.data(), ctx->ple_conv_hist.data() + 8192, 9 * 8192 * sizeof(float));
                std::memcpy(ctx->ple_conv_hist.data() + 9 * 8192, normed, 8192 * sizeof(float));
                const int tap_idx[4] = {0, 3, 6, 9};
                for (int i = 0; i < 8192; ++i) {
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        acc += ctx->ple_conv_hist[tap_idx[k] * 8192 + i] * lw.ple_conv1d_t[k * 8192 + i];
                    }
                    res_hc[i] += gated[i] + silu_f(acc);
                }
            }

            // --- 1) Hyper-Connection Attn Mix ---
            ctx->hc_mix_run(res_hc, lw.hc_attn_norm.data(), lw.hc_attn_down_inject,
                            lw.hc_attn_up.data(), nullptr, cur, inject);
            pack_x_q8nx_m7_i16(cur, cur_q16);

            alignas(64) float y_attn[kHidden];

            if (!lw.is_full_attn) {
#ifdef HEARTH_NPU_HAS_VULKAN
                hearth_vk_weight_view *vk_qkv = ctx->vk ? ctx->get_vk_weight_view(lw.qkv_proj_ptr, 256, 8) : nullptr;
                hearth_vk_weight_view *vk_gate = ctx->vk ? ctx->get_vk_weight_view(lw.gate_proj_ptr, 128, 8) : nullptr;
                hearth_vk_weight_view *vk_o0 = ctx->vk ? ctx->get_vk_weight_view(lw.ssm_out_k0.data(), 64, 8) : nullptr;
                hearth_vk_weight_view *vk_o1 = ctx->vk ? ctx->get_vk_weight_view(lw.ssm_out_k1.data(), 64, 8) : nullptr;
                if (ctx->vk && ctx->vk_dn_states[l] && vk_qkv && vk_gate && vk_o0 && vk_o1) {
                    if (!ctx->vk_dn_synced) {
                        for (int dl = 0; dl < kNumLayers; ++dl) {
                            if (!ctx->layers[dl].is_full_attn && ctx->vk_dn_states[dl]) {
                                hearth_vk_deltanet_sync_from_host(
                                    ctx->vk, ctx->vk_dn_states[dl],
                                    ctx->dn_states[dl].conv_state.data(),
                                    ctx->dn_states[dl].ssm_state.data());
                            }
                        }
                        ctx->vk_dn_synced = true;
                    }
                    alignas(64) float dn_params[256];
                    matvec_f32(lw.ssm_alpha_t.data(), cur, dn_params, 32, kHidden);
                    matvec_f32(lw.ssm_beta_t.data(), cur, dn_params + 32, 32, kHidden);
                    std::memcpy(dn_params + 64, lw.ssm_dt_bias.data(), 32 * sizeof(float));
                    std::memcpy(dn_params + 96, lw.ssm_a.data(), 32 * sizeof(float));
                    std::memcpy(dn_params + 128, lw.ssm_norm.data(), 128 * sizeof(float));
                    double gm = 0.0;
                    char vk_err[128]{};
                    if (hearth_vk_deltanet_step(ctx->vk, ctx->vk_dn_states[l],
                                                vk_qkv, vk_gate, vk_o0, vk_o1,
                                                cur, dn_params, y_attn, &gm,
                                                vk_err, sizeof(vk_err)) == 0) {
                        ctx->vk_dn_dirty[l] = true;
                        ctx->step_igpu_ms += gm;
                        ctx->step_igpu_dispatches += 1;
                    } else {
                        write_err_q4(err_buf, err_buf_len, vk_err);
                        return -1;
                    }
                } else
#endif
                {
                // --- Gated DeltaNet SSM (Milestone 8: Fused qkv_proj + gate_proj = 12 NPU tiles in ONE pass!) ---
                alignas(64) float qkv_f32[8192], z_f32[4096];
                if (int rc = ctx->q8nx_hetero_m1_pair(
                        cur, cur_q16,
                        lw.qkv_proj_ptr, 256, qkv_f32,
                        lw.gate_proj_ptr, 128, z_f32,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, lw.wbo_qkv_gate)) return rc;

                auto &dn = ctx->dn_states[l];
                std::memmove(dn.conv_state.data(), dn.conv_state.data() + 8192, 3 * 8192 * sizeof(float));
                std::memcpy(dn.conv_state.data() + 3 * 8192, qkv_f32, 8192 * sizeof(float));

                alignas(64) float conv_out[8192];
                for (int i = 0; i < 8192; ++i) {
                    float s = dn.conv_state[i] * lw.ssm_conv1d[i]
                            + dn.conv_state[8192 + i] * lw.ssm_conv1d[8192 + i]
                            + dn.conv_state[16384 + i] * lw.ssm_conv1d[16384 + i]
                            + dn.conv_state[24576 + i] * lw.ssm_conv1d[24576 + i];
                    conv_out[i] = silu_f(s);
                }

                float alpha_v[32], beta_v[32];
                matvec_f32(lw.ssm_alpha_t.data(), cur, alpha_v, 32, kHidden);
                matvec_f32(lw.ssm_beta_t.data(), cur, beta_v, 32, kHidden);

                alignas(64) float q_n[16 * 128], k_n[16 * 128];
                constexpr float kInvSqrt128 = 0.08838834764831845f;
                for (int h = 0; h < 16; ++h) {
                    const float *qr = conv_out + h * 128;
                    const float *kr = conv_out + 2048 + h * 128;
                    float qss = 0.0f, kss = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        qss += qr[d] * qr[d];
                        kss += kr[d] * kr[d];
                    }
                    float qi = kInvSqrt128 / std::sqrt(qss + kRmsEps);
                    float ki = 1.0f / std::sqrt(kss + kRmsEps);
                    for (int d = 0; d < 128; ++d) {
                        q_n[h * 128 + d] = qr[d] * qi;
                        k_n[h * 128 + d] = kr[d] * ki;
                    }
                }

                alignas(64) float o_gated_f32[4096];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads(12)
#endif
                for (int h = 0; h < 32; ++h) {
                    const int g_idx = h / 2;  // converter rearranged (q=2,g=16) -> (g=16,q=2)
                    const float *qh = q_n + g_idx * 128;
                    const float *kh = k_n + g_idx * 128;
                    const float *vh = conv_out + 4096 + h * 128;

                    float g_log = softplus_f(alpha_v[h] + lw.ssm_dt_bias[h]) * lw.ssm_a[h];
                    g_log = std::max(-50.0f, std::min(0.0f, g_log));
                    const float decay = std::exp(g_log);
                    const float beta = sigmoid_f(beta_v[h]);

                    float *S = dn.ssm_state.data() + static_cast<size_t>(h) * 128 * 128;
                    alignas(64) float o_h[128];
                    deltanet_update_head_128(S, qh, kh, vh, decay, beta, o_h);
                    float o_norm[128];
                    rms_norm_vec(o_h, lw.ssm_norm.data(), o_norm, 128);
                    for (int d = 0; d < 128; ++d) {
                        o_gated_f32[h * 128 + d] = o_norm[d] * sigmoid_f(z_f32[h * 128 + d]);
                    }
                }

                if (int rc = ctx->q8nx_hetero_m1_k4096_split(
                        o_gated_f32, lw.ssm_out_k0.data(), lw.ssm_out_k1.data(), y_attn,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, lw.wbo_out_k0)) return rc;
                }
            } else {
                // --- Full GQA Attention + Partial RoPE (64) + Sparse Indexer ---
                alignas(64) float q_full_f32[8192];
                bool q_proj_done_vk = false;
#ifdef HEARTH_NPU_HAS_VULKAN
                if (ctx->vk && hearth_vk_is_discrete(ctx->vk)) {
                    if (const hearth_vk_weight_view *vk_q = ctx->get_vk_weight_view(lw.q_proj_ptr, 256, 8)) {
                        double gm = 0.0;
                        char vk_err[128]{};
                        if (hearth_vk_q8nx_gemm(ctx->vk, vk_q, 0, 256, 8, 1, cur, kHidden,
                                                q_full_f32, 8192, 0, &gm, vk_err, sizeof(vk_err)) == 0) {
                            ctx->step_igpu_ms += gm;
                            ctx->step_igpu_dispatches += 1;
                            q_proj_done_vk = true;
                        }
                    }
                }
#endif
                if (!q_proj_done_vk) {
                    if (int rc = ctx->q8nx_hetero_m1(
                            cur, cur_q16, lw.q_proj_ptr, 256, q_full_f32,
                            npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, lw.wbo_q_proj)) return rc;
                }

                std::array<float, 512> k_arr{}, v_arr{};
                q8nx_matvec_cpu(lw.k_proj_ptr, 16, 8, cur, k_arr.data());
                q8nx_matvec_cpu(lw.v_proj_ptr, 16, 8, cur, v_arr.data());

                float *q_f = q_full_f32;
                const float *q_gate = q_full_f32 + 4096;
                for (int h = 0; h < 16; ++h) {
                    rms_norm_vec(q_f + h * 256, lw.q_norm.data(), q_f + h * 256, 256);
                }
                apply_partial_rope_inplace(q_f, 16, 256, pos);

                rms_norm_vec(k_arr.data(), lw.k_norm.data(), k_arr.data(), 256);
                rms_norm_vec(k_arr.data() + 256, lw.k_norm.data(), k_arr.data() + 256, 256);
                apply_partial_rope_inplace(k_arr.data(), 2, 256, pos);

                std::array<float, 128> idx_k_arr{};
                matvec_f32(lw.idx_k_proj.data(), cur, idx_k_arr.data(), 128, kHidden);
                // Pre-normalize idx_k once at push time so Sparse Indexer never recomputes RMSNorm O(T^2).
                rms_norm_vec(idx_k_arr.data(), lw.idx_k_norm.data(), idx_k_arr.data(), 128);

                auto &kv = ctx->kv_caches[l];
                kv.k.push_back(k_arr);
                kv.v.push_back(v_arr);
                kv.idx_k.push_back(idx_k_arr);

                const size_t T = kv.k.size();
                std::vector<size_t> active_pos(T);
                std::iota(active_pos.begin(), active_pos.end(), 0);
                if (T > 2048) {
                    float idx_q[512];
                    matvec_f32(lw.idx_q_proj.data(), cur, idx_q, 512, kHidden);
                    for (int h = 0; h < 4; ++h) rms_norm_vec(idx_q + h * 128, lw.idx_q_norm.data(), idx_q + h * 128, 128);
                    apply_partial_rope_inplace(idx_q, 4, 128, pos);
                    std::vector<std::pair<float, size_t>> scored(T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
                    for (size_t t = 0; t < T; ++t) {
                        const float *kn = kv.idx_k[t].data();
                        float sc = 0.0f;
                        for (int h = 0; h < 4; ++h) {
                            const float dot = dot128_f32(kn, idx_q + h * 128);
                            if (dot > 0.0f) sc += dot;
                        }
                        scored[t] = {sc, t};
                    }
                    std::nth_element(scored.begin(), scored.begin() + 2048, scored.end(),
                                     [](const auto &a, const auto &b) { return a.first > b.first; });
                    active_pos.resize(2048);
                    for (size_t i = 0; i < 2048; ++i) active_pos[i] = scored[i].second;
                }

                alignas(64) float attn_gated_f32[4096];
                constexpr float kKqScale = 1.0f / 16.0f;  // 1/sqrt(256)
                const size_t n_act = active_pos.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
                for (int h = 0; h < 16; ++h) {
                    const int kv_h = h / 8;
                    const float *qh = q_f + h * 256;
                    std::vector<float> scores(n_act);
                    float max_s = -1e30f;
                    for (size_t i = 0; i < n_act; ++i) {
                        const float *kh = kv.k[active_pos[i]].data() + kv_h * 256;
                        const float s = dot256_f32(qh, kh) * kKqScale;
                        scores[i] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (size_t i = 0; i < n_act; ++i) {
                        scores[i] = std::exp(scores[i] - max_s);
                        sum_e += scores[i];
                    }
                    const float inv_e = 1.0f / sum_e;
                    alignas(64) float ctx_h[256] = {0.0f};
                    for (size_t i = 0; i < n_act; ++i) {
                        const float p = scores[i] * inv_e;
                        const float *vh = kv.v[active_pos[i]].data() + kv_h * 256;
                        axpy256_f32(p, vh, ctx_h);
                    }
                    for (int d = 0; d < 256; ++d) {
                        attn_gated_f32[h * 256 + d] = ctx_h[d] * sigmoid_f(q_gate[h * 256 + d]);
                    }
                }

                if (int rc = ctx->q8nx_hetero_m1_k4096_split(
                        attn_gated_f32, lw.o_proj_k0.data(), lw.o_proj_k1.data(), y_attn,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, lw.wbo_out_k0)) return rc;
            }

            ctx->hc_combine_run(res_hc, y_attn, inject);

            // --- 2) Hyper-Connection FFN Mix + 256x8 MoE + Shared Expert ---
            ctx->hc_mix_run(res_hc, lw.hc_ffn_norm.data(), lw.hc_ffn_down_inject,
                            lw.hc_ffn_up, nullptr, cur, inject);

            // Router logits -> top-8 softmax
            float r_logits[kNumExperts];
            matvec_f32(lw.moe_router_t.data(), cur, r_logits, kNumExperts, kHidden);
            std::array<int, kNumExperts> order{};
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopKExperts, order.end(),
                              [&](int a, int b) { return r_logits[a] > r_logits[b]; });
            float top_w[kTopKExperts];
            float max_l = r_logits[order[0]];
            float sum_l = 0.0f;
            for (int e = 0; e < kTopKExperts; ++e) {
                top_w[e] = std::exp(r_logits[order[e]] - max_l);
                sum_l += top_w[e];
            }
            for (int e = 0; e < kTopKExperts; ++e) top_w[e] /= sum_l;

            // Milestone 8: Verified Q4K MoE on Radeon 890M iGPU + concurrent CPU shared expert!
            alignas(64) float y_ffn[kHidden];
            alignas(64) float sd_f32[kHidden];
            const uint8_t *gate_ptrs[kTopKExperts], *up_ptrs[kTopKExperts], *down_ptrs[kTopKExperts];
            for (int e = 0; e < kTopKExperts; ++e) {
                const size_t idx = static_cast<size_t>(order[e]);
                gate_ptrs[e] = lw.gate_exps_ptr + idx * kQ4ExpBytes;
                up_ptrs[e] = lw.up_exps_ptr + idx * kQ4ExpBytes;
                down_ptrs[e] = lw.down_exps_ptr + idx * kQ4DownBytes;
            }
#ifdef HEARTH_NPU_HAS_VULKAN
            static const bool kIgpuMoeOptIn = []() {
                const char *e = std::getenv("HEARTH_NPU_IGPU_MOE");
                return e && e[0] == '1';
            }();
            const bool use_vk_moe = ctx->vk && !ctx->gpu && (ctx->resident_experts || kIgpuMoeOptIn);
            if (use_vk_moe) {
                const size_t exp_table_bytes = static_cast<size_t>(kNumExperts) * kQ4ExpBytes;
                auto resident = [&](const uint8_t *w) {
                    return ctx->resident_experts ? ctx->get_vk_weight_view_bytes(w, exp_table_bytes) : nullptr;
                };
                const auto *gv = resident(lw.gate_exps_ptr);
                const auto *uv = resident(lw.up_exps_ptr);
                const auto *dv = resident(lw.down_exps_ptr);
                uint32_t exp_ids_u32[8];
                for (int e = 0; e < kTopKExperts; ++e) exp_ids_u32[e] = static_cast<uint32_t>(order[e]);
                int vk_moe_rc = 0;
                double vk_moe_ms = 0.0;
                char vk_moe_err[128]{};
                ctx->igpu_worker.start([&]() {
                    if (gv && uv && dv) {
                        vk_moe_rc = hearth_vk_q4k_moe_8exp(
                            ctx->vk, gv, uv, dv, exp_ids_u32,
                            top_w, cur, y_ffn,
                            16u, 8u, 64u, 2u, static_cast<uint32_t>(kQ4ExpBytes),
                            &vk_moe_ms, vk_moe_err, sizeof(vk_moe_err));
                    } else {
                        vk_moe_rc = hearth_vk_q4k_moe_8exp_ptrs(
                            ctx->vk, gate_ptrs, up_ptrs, down_ptrs,
                            top_w, cur, y_ffn,
                            16u, 8u, 64u, 2u, static_cast<uint32_t>(kQ4ExpBytes),
                            &vk_moe_ms, vk_moe_err, sizeof(vk_moe_err));
                    }
                });

                alignas(64) float sg_f32[kMoeInter], su_f32[kMoeInter], sh_f32[kMoeInter];
                q8nx_matvec_cpu(lw.share_gate_ptr, 16, 8, cur, sg_f32);
                q8nx_matvec_cpu(lw.share_up_ptr, 16, 8, cur, su_f32);
                for (int i = 0; i < kMoeInter; ++i) sh_f32[i] = silu_f(sg_f32[i]) * su_f32[i];
                q8nx_matvec_cpu(lw.share_down_ptr, 64, 2, sh_f32, sd_f32);

                ctx->igpu_worker.wait();
                if (vk_moe_rc == 0) {
                    ctx->step_igpu_ms += vk_moe_ms;
                    ctx->step_igpu_dispatches += 1;
                } else {
                    alignas(64) float h_f32[kTopKExperts][kMoeInter];
                    q4k_moe_gate_up_8exp_cpu(gate_ptrs, up_ptrs, cur, h_f32);
                    q4k_moe_down_8exp_cpu(down_ptrs, h_f32, top_w, y_ffn);
                }
            } else
#endif
            {
                alignas(64) float h_f32[kTopKExperts][kMoeInter];
                if (int rc = ctx->q4k_moe_hetero_gate_up_and_shared(
                        gate_ptrs, up_ptrs, lw, cur, h_f32, sd_f32,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                q4k_moe_down_8exp_cpu(down_ptrs, h_f32, top_w, y_ffn);
            }

            float sg_dot = 0.0f;
            for (int i = 0; i < kHidden; ++i) sg_dot += lw.shared_expert_gate[i] * cur[i];
            const float g_share = sigmoid_f(sg_dot);
            for (int i = 0; i < kHidden; ++i) y_ffn[i] += g_share * sd_f32[i];

            ctx->hc_combine_run(res_hc, y_ffn, inject);
        }

        // --- Final Head (`output_hc_*` + Heterogeneous 32-core NPU + 11-core Zen 5 `lm_head`) ---
        if (compute_logits) {
            const auto t_lm0 = clock::now();
            alignas(64) float head_cur[kHidden];
            alignas(64) uint8_t head_q16[4352];
            ctx->hc_mix_run(res_hc, ctx->output_hc_norm.data(), nullptr,
                            ctx->output_hc_up, ctx->output_hc_down, head_cur, nullptr);
            pack_x_q8nx_m7_i16(head_cur, head_q16);

            // lm_head is [7760, 8, 8704] (540 MB): run on R9700 VRAM when discrete GPU is present!
            bool lm_done_vk = false;
#ifdef HEARTH_NPU_HAS_VULKAN
            if (ctx->vk && hearth_vk_is_discrete(ctx->vk)) {
                if (const hearth_vk_weight_view *vk_lm = ctx->get_vk_weight_view(ctx->lm_head_ptr, 7760, 8)) {
                    double gm = 0.0;
                    char vk_err[128]{};
                    if (hearth_vk_q8nx_gemm(ctx->vk, vk_lm, 0, 7760, 8, 1, head_cur, kHidden,
                                            out_logits_248320, 248320u, 0, &gm, vk_err, sizeof(vk_err)) == 0) {
                        ctx->step_igpu_ms += gm;
                        ctx->step_igpu_dispatches += 1;
                        lm_done_vk = true;
                    }
                }
            }
#endif
            if (!lm_done_vk) {
                if (int rc = ctx->q8nx_hetero_m1(
                        head_cur, head_q16, ctx->lm_head_ptr, 7760, out_logits_248320,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, ctx->wbo_lm_head)) return rc;
            }
            lm_head_ms = std::chrono::duration<double, std::milli>(clock::now() - t_lm0).count();
        }

        const double wall_ms = std::chrono::duration<double, std::milli>(clock::now() - t_wall0).count();
        if (out_stats) {
            out_stats->wall_ms = wall_ms;
            out_stats->npu_kernel_ms = npu_k_us / 1000.0;
            out_stats->npu_total_ms = npu_t_us / 1000.0;
            out_stats->cpu_ops_ms = std::max(0.0, wall_ms - (npu_t_us / 1000.0));
            out_stats->lm_head_ms = lm_head_ms;
#ifdef HEARTH_NPU_HAS_VULKAN
            out_stats->igpu_ms = ctx->step_igpu_ms;
            out_stats->igpu_dispatches = ctx->step_igpu_dispatches;
            ctx->step_igpu_ms = 0.0;
            ctx->step_igpu_dispatches = 0;
#else
            out_stats->igpu_ms = 0.0;
            out_stats->igpu_dispatches = 0;
#endif
            out_stats->npu_dispatches = dispatches;
            out_stats->npu_evicts = hearth_npu_pool_evict_count(ctx->pool) - evicts_before;
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err_q4(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

int hearth_qwen4_save_prefix(hearth_qwen4_ctx *ctx, int slot) {
    if (!ctx || slot < 0 || slot >= kMaxPrefixSlots) return -1;
    ctx->sync_host();
    auto &snap = ctx->prefix_slots[slot];
    for (int l = 0; l < kNumLayers; ++l) {
        if ((l % 4) == 3) {
            snap.kv_caches[l] = ctx->kv_caches[l];
        } else {
            snap.dn_states[l] = ctx->dn_states[l];
        }
    }
    snap.ple_conv_hist = ctx->ple_conv_hist;
    snap.token_history = ctx->token_history;
    snap.valid = true;
    return static_cast<int>(snap.token_history.size());
}

int hearth_qwen4_restore_prefix(hearth_qwen4_ctx *ctx, int slot) {
    if (!ctx || slot < 0 || slot >= kMaxPrefixSlots) return -1;
    const auto &snap = ctx->prefix_slots[slot];
    if (!snap.valid) return -1;
    for (int l = 0; l < kNumLayers; ++l) {
        if ((l % 4) == 3) {
            ctx->kv_caches[l] = snap.kv_caches[l];
        } else {
            ctx->dn_states[l] = snap.dn_states[l];
        }
    }
    ctx->ple_conv_hist = snap.ple_conv_hist;
    ctx->token_history = snap.token_history;
    ctx->host_replaced();
    return static_cast<int>(ctx->token_history.size());
}

int hearth_qwen4_save_spec(hearth_qwen4_ctx *ctx) {
    if (!ctx) return -1;
    ctx->sync_host();
    auto &snap = ctx->spec_snap;
    for (int l = 0; l < kNumLayers; ++l) {
        if ((l % 4) == 3) snap.kv_caches[l] = ctx->kv_caches[l];
        else snap.dn_states[l] = ctx->dn_states[l];
    }
    snap.ple_conv_hist = ctx->ple_conv_hist;
    snap.token_history = ctx->token_history;
    snap.valid = true;
    return static_cast<int>(snap.token_history.size());
}

int hearth_qwen4_restore_spec(hearth_qwen4_ctx *ctx) {
    if (!ctx || !ctx->spec_snap.valid) return -1;
    const auto &snap = ctx->spec_snap;
    for (int l = 0; l < kNumLayers; ++l) {
        if ((l % 4) == 3) ctx->kv_caches[l] = snap.kv_caches[l];
        else ctx->dn_states[l] = snap.dn_states[l];
    }
    ctx->ple_conv_hist = snap.ple_conv_hist;
    ctx->token_history = snap.token_history;
    ctx->host_replaced();
    return static_cast<int>(ctx->token_history.size());
}

int hearth_qwen4_save_prefix_file(hearth_qwen4_ctx *ctx, const char *path) {
    if (!ctx || !path || !*path) return -1;
    const std::string tmp_path = std::string(path) + ".tmp";
    try {
        ctx->sync_host();
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return -1;
        const char magic[8] = {'H', 'N', 'P', 'U', 'P', 'F', 'X', '2'};
        const uint32_t num_layers = static_cast<uint32_t>(kNumLayers);
        const uint32_t tok_count = static_cast<uint32_t>(ctx->token_history.size());
        const uint32_t ple_floats = static_cast<uint32_t>(ctx->ple_conv_hist.size());
        out.write(magic, 8);
        out.write(reinterpret_cast<const char *>(&num_layers), sizeof(num_layers));
        out.write(reinterpret_cast<const char *>(&tok_count), sizeof(tok_count));
        out.write(reinterpret_cast<const char *>(&ple_floats), sizeof(ple_floats));
        if (tok_count > 0) {
            out.write(reinterpret_cast<const char *>(ctx->token_history.data()),
                      static_cast<std::streamsize>(tok_count) * sizeof(int32_t));
        }
        if (ple_floats > 0) {
            out.write(reinterpret_cast<const char *>(ctx->ple_conv_hist.data()),
                      static_cast<std::streamsize>(ple_floats) * sizeof(float));
        }
        for (int l = 0; l < kNumLayers; ++l) {
            if ((l % 4) == 3) {
                const auto &kv = ctx->kv_caches[l];
                const uint32_t kv_len = static_cast<uint32_t>(kv.k.size());
                out.write(reinterpret_cast<const char *>(&kv_len), sizeof(kv_len));
                if (kv_len > 0) {
                    out.write(reinterpret_cast<const char *>(kv.k.data()),
                              static_cast<std::streamsize>(kv_len) * 512 * sizeof(float));
                    out.write(reinterpret_cast<const char *>(kv.v.data()),
                              static_cast<std::streamsize>(kv_len) * 512 * sizeof(float));
                    out.write(reinterpret_cast<const char *>(kv.idx_k.data()),
                              static_cast<std::streamsize>(kv_len) * 128 * sizeof(float));
                }
            } else {
                const auto &dn = ctx->dn_states[l];
                const uint32_t conv_n = static_cast<uint32_t>(dn.conv_state.size());
                const uint32_t ssm_n = static_cast<uint32_t>(dn.ssm_state.size());
                out.write(reinterpret_cast<const char *>(&conv_n), sizeof(conv_n));
                out.write(reinterpret_cast<const char *>(&ssm_n), sizeof(ssm_n));
                if (conv_n > 0) {
                    out.write(reinterpret_cast<const char *>(dn.conv_state.data()),
                              static_cast<std::streamsize>(conv_n) * sizeof(float));
                }
                if (ssm_n > 0) {
                    out.write(reinterpret_cast<const char *>(dn.ssm_state.data()),
                              static_cast<std::streamsize>(ssm_n) * sizeof(float));
                }
            }
        }
        out.flush();
        if (!out.good()) {
            out.close();
            std::remove(tmp_path.c_str());
            return -1;
        }
        out.close();
        if (std::rename(tmp_path.c_str(), path) != 0) {
            std::remove(tmp_path.c_str());
            return -1;
        }
        return static_cast<int>(tok_count);
    } catch (...) {
        std::remove(tmp_path.c_str());
        return -1;
    }
}

int hearth_qwen4_load_prefix_file(hearth_qwen4_ctx *ctx, const char *path) {
    if (!ctx || !path || !*path) return -1;
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) return -1;
        char magic[8] = {};
        uint32_t num_layers = 0, tok_count = 0, ple_floats = 0;
        in.read(magic, 8);
        in.read(reinterpret_cast<char *>(&num_layers), sizeof(num_layers));
        in.read(reinterpret_cast<char *>(&tok_count), sizeof(tok_count));
        in.read(reinterpret_cast<char *>(&ple_floats), sizeof(ple_floats));
        if (!in.good() || std::memcmp(magic, "HNPUPFX2", 8) != 0 ||
            num_layers != static_cast<uint32_t>(kNumLayers) || ple_floats != 10u * 8192u) {
            return -1;
        }
        std::vector<int32_t> tok_hist(tok_count);
        std::vector<float> ple_hist(ple_floats);
        if (tok_count > 0) {
            in.read(reinterpret_cast<char *>(tok_hist.data()),
                    static_cast<std::streamsize>(tok_count) * sizeof(int32_t));
        }
        in.read(reinterpret_cast<char *>(ple_hist.data()),
                static_cast<std::streamsize>(ple_floats) * sizeof(float));
        std::array<DeltaNetState, kNumLayers> new_dn;
        std::array<KvCache, kNumLayers> new_kv;
        for (int l = 0; l < kNumLayers; ++l) {
            if ((l % 4) == 3) {
                uint32_t kv_len = 0;
                in.read(reinterpret_cast<char *>(&kv_len), sizeof(kv_len));
                if (!in.good() || kv_len != tok_count) return -1;
                new_kv[l].k.resize(kv_len);
                new_kv[l].v.resize(kv_len);
                new_kv[l].idx_k.resize(kv_len);
                if (kv_len > 0) {
                    in.read(reinterpret_cast<char *>(new_kv[l].k.data()),
                            static_cast<std::streamsize>(kv_len) * 512 * sizeof(float));
                    in.read(reinterpret_cast<char *>(new_kv[l].v.data()),
                            static_cast<std::streamsize>(kv_len) * 512 * sizeof(float));
                    in.read(reinterpret_cast<char *>(new_kv[l].idx_k.data()),
                            static_cast<std::streamsize>(kv_len) * 128 * sizeof(float));
                }
            } else {
                uint32_t conv_n = 0, ssm_n = 0;
                in.read(reinterpret_cast<char *>(&conv_n), sizeof(conv_n));
                in.read(reinterpret_cast<char *>(&ssm_n), sizeof(ssm_n));
                if (!in.good() || conv_n != 4u * 8192u || ssm_n != 32u * 128u * 128u) return -1;
                new_dn[l].conv_state.resize(conv_n);
                new_dn[l].ssm_state.resize(ssm_n);
                in.read(reinterpret_cast<char *>(new_dn[l].conv_state.data()),
                        static_cast<std::streamsize>(conv_n) * sizeof(float));
                in.read(reinterpret_cast<char *>(new_dn[l].ssm_state.data()),
                        static_cast<std::streamsize>(ssm_n) * sizeof(float));
            }
            if (!in.good()) return -1;
        }
        ctx->token_history = std::move(tok_hist);
        ctx->host_replaced();
        ctx->ple_conv_hist = std::move(ple_hist);
        for (int l = 0; l < kNumLayers; ++l) {
            if ((l % 4) == 3) ctx->kv_caches[l] = std::move(new_kv[l]);
            else ctx->dn_states[l] = std::move(new_dn[l]);
        }
        return static_cast<int>(ctx->token_history.size());
    } catch (...) {
        return -1;
    }
}

void hearth_qwen4_set_cancel(hearth_qwen4_ctx *ctx, int cancelled) {
    if (ctx) {
        ctx->cancel_flag.store(cancelled ? 1 : 0, std::memory_order_relaxed);
    }
}

static int qwen4_prefill_core(hearth_qwen4_ctx *ctx,
                              const int32_t *token_ids,
                              int32_t num_tokens,
                              int32_t start_pos,
                              float *out_logits_248320,
                              float *out_per_pos_logits,
                              hearth_qwen4_step_stats *out_stats,
                              char *err_buf,
                              size_t err_buf_len) {
    try {
        if (!ctx || !token_ids || num_tokens <= 0) {
            throw std::invalid_argument("Invalid arguments to hearth_qwen4_prefill_tokens");
        }
        using clock = std::chrono::steady_clock;
        const auto t_wall0 = clock::now();

        double npu_k_us = 0.0;
        double npu_t_us = 0.0;
        uint32_t dispatches = 0;
        double lm_head_ms = 0.0;
        const uint32_t evicts_before = hearth_npu_pool_evict_count(ctx->pool);

        constexpr int kMaxPrefillBatch = 256;
        double serial_gpu_ms = 0.0;
        int32_t offset = 0;
        // Retain batched prefill (and its numeric behavior) for prompts, with
        // the routed experts evaluated from the device tables when available.
        if (num_tokens >= 4) {
            ctx->sync_host();
            ctx->host_replaced();
        }
        while (offset + 4 <= num_tokens) {
            if (ctx->cancel_flag.load(std::memory_order_relaxed)) {
                return 2;
            }
            // Milestone 8+: Process up to 256 prompt tokens in parallel using:
            //   - Batched BF16 HC GEMM (`_mm512_dpbf16_ps`, up to 256x weight reuse)
            //   - Weight-stationary AVX-512 VNNI (`vpdpwssd`) Q8NX + expert-grouped Q4_K MoE
            //   - Head-outer L1/L2-resident DeltaNet SSM recurrence (1 barrier/layer)
            //   - Token-parallel causal Sparse Indexer + Full GQA attention
            const int cur_m = std::min(kMaxPrefillBatch, num_tokens - offset);
            const bool is_final_chunk = (offset + cur_m == num_tokens);
            const size_t hist_base = ctx->token_history.size();

            std::vector<float> res_hc(static_cast<size_t>(cur_m) * kHcDim);
            for (int m = 0; m < cur_m; ++m) {
                const int32_t tid = static_cast<int32_t>(
                    ((static_cast<int64_t>(token_ids[offset + m]) % ctx->vocab_rows) + ctx->vocab_rows) % ctx->vocab_rows);
                ctx->token_history.push_back(tid);
                const uint16_t *emb_row = ctx->embed_tokens_bf16 + static_cast<size_t>(tid) * kHidden;
                float *rm = res_hc.data() + static_cast<size_t>(m) * kHcDim;
                for (int i = 0; i < kHidden; ++i) {
                    const float v = bf16_to_f32(emb_row[i]);
                    rm[i] = v;
                    rm[kHidden + i] = v;
                    rm[2 * kHidden + i] = v;
                    rm[3 * kHidden + i] = v;
                }
            }

            std::vector<float> cur(static_cast<size_t>(cur_m) * kHidden);
            std::vector<float> inject(static_cast<size_t>(cur_m) * kHcMult);
            alignas(64) uint8_t x_packed_m16[36864];
            std::vector<float> y_attn(static_cast<size_t>(cur_m) * kHidden);
            std::vector<float> y_ffn(static_cast<size_t>(cur_m) * kHidden);

            for (int l = 0; l < kNumLayers; ++l) {
                const auto &lw = ctx->layers[l];

                // Layer 1 PLE (zero-copy history span + batched key/value!)
                if (lw.is_ple) {
                    std::vector<float> emb_f32(static_cast<size_t>(cur_m) * kHidden);
                    for (int m = 0; m < cur_m; ++m) {
                        ctx->ple.gather_2048_span(ctx->token_history.data(), hist_base + static_cast<size_t>(m) + 1,
                                                  emb_f32.data() + static_cast<size_t>(m) * kHidden);
                    }
                    const uint8_t *ple_xp = nullptr;
                    if (cur_m <= 16) {
                        pack_x_q8nx_m16_i8(emb_f32.data(), cur_m, x_packed_m16);
                        ple_xp = x_packed_m16;
                    }
                    std::vector<float> key_all(static_cast<size_t>(cur_m) * 8192);
                    std::vector<float> val_all(static_cast<size_t>(cur_m) * 2048);
                    if (int rc = ctx->q8nx_prefill_proj(
                            emb_f32.data(), ple_xp, cur_m, lw.ple_key_ptr, 256,
                            key_all.data(), 8192, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    if (int rc = ctx->q8nx_prefill_proj(
                            emb_f32.data(), ple_xp, cur_m, lw.ple_val_ptr, 64,
                            val_all.data(), 2048, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;

                    for (int m = 0; m < cur_m; ++m) {
                        float *rm = res_hc.data() + static_cast<size_t>(m) * kHcDim;
                        const float *key_f32 = key_all.data() + static_cast<size_t>(m) * 8192;
                        const float *val_f32 = val_all.data() + static_cast<size_t>(m) * 2048;
                        float gated[8192], normed[8192];
                        for (int s = 0; s < kHcMult; ++s) {
                            float kn[kHidden], qn[kHidden];
                            rms_norm_vec(key_f32 + s * kHidden, lw.ple_norm_key.data() + s * kHidden, kn, kHidden);
                            rms_norm_vec(rm + s * kHidden, lw.ple_norm_query.data() + s * kHidden, qn, kHidden);
                            float dot = 0.0f;
                            for (int i = 0; i < kHidden; ++i) dot += kn[i] * qn[i];
                            float sv = dot / std::sqrt(static_cast<float>(kHidden));
                            float g = sigmoid_f((sv >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::abs(sv), 1e-6f)));
                            for (int i = 0; i < kHidden; ++i) gated[s * kHidden + i] = val_f32[i] * g;
                            rms_norm_vec(gated + s * kHidden, lw.ple_norm_conv.data() + s * kHidden, normed + s * kHidden, kHidden);
                        }
                        std::memmove(ctx->ple_conv_hist.data(), ctx->ple_conv_hist.data() + 8192, 9 * 8192 * sizeof(float));
                        std::memcpy(ctx->ple_conv_hist.data() + 9 * 8192, normed, 8192 * sizeof(float));
                        const int tap_idx[4] = {0, 3, 6, 9};
                        for (int i = 0; i < 8192; ++i) {
                            float acc = 0.0f;
                            for (int k = 0; k < 4; ++k) acc += ctx->ple_conv_hist[tap_idx[k] * 8192 + i] * lw.ple_conv1d_t[k * 8192 + i];
                            rm[i] += gated[i] + silu_f(acc);
                        }
                    }
                }

                // 1) Batched HC Attn Mix (loads BF16 HC weights ONCE for all cur_m tokens!)
                ctx->hc_mix_batch(res_hc.data(), cur_m, lw.hc_attn_norm.data(), lw.hc_attn_down_inject,
                                  lw.hc_attn_up.data(), cur.data(), inject.data());
                const uint8_t *cur_xp = nullptr;
                if (cur_m <= 16) {
                    pack_x_q8nx_m16_i8(cur.data(), cur_m, x_packed_m16);
                    cur_xp = x_packed_m16;
                }

                if (!lw.is_full_attn) {
                    std::vector<float> qkv_all(static_cast<size_t>(cur_m) * 8192);
                    std::vector<float> z_all(static_cast<size_t>(cur_m) * 4096);
                    if (int rc = ctx->q8nx_prefill_proj(
                            cur.data(), cur_xp, cur_m, lw.qkv_proj_ptr, 256,
                            qkv_all.data(), 8192, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    if (int rc = ctx->q8nx_prefill_proj(
                            cur.data(), cur_xp, cur_m, lw.gate_proj_ptr, 128,
                            z_all.data(), 4096, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;

                    std::vector<float> alpha_all(static_cast<size_t>(cur_m) * 32);
                    std::vector<float> beta_all(static_cast<size_t>(cur_m) * 32);
                    matvec_f32_batch(lw.ssm_alpha_t.data(), cur.data(), alpha_all.data(), cur_m, 32, kHidden);
                    matvec_f32_batch(lw.ssm_beta_t.data(), cur.data(), beta_all.data(), cur_m, 32, kHidden);

                    auto &dn = ctx->dn_states[l];
                    // Stage 1: Depthwise causal conv1d + Q/K L2 normalization across cur_m tokens
                    std::vector<float> q_n_all(static_cast<size_t>(cur_m) * 16 * 128);
                    std::vector<float> k_n_all(static_cast<size_t>(cur_m) * 16 * 128);
                    std::vector<float> v_all(static_cast<size_t>(cur_m) * 32 * 128);
                    constexpr float kInvSqrt128 = 0.08838834764831845f;
                    for (int m = 0; m < cur_m; ++m) {
                        std::memmove(dn.conv_state.data(), dn.conv_state.data() + 8192, 3 * 8192 * sizeof(float));
                        std::memcpy(dn.conv_state.data() + 3 * 8192, qkv_all.data() + static_cast<size_t>(m) * 8192, 8192 * sizeof(float));
                        alignas(64) float conv_out[8192];
                        for (int i = 0; i < 8192; ++i) {
                            const float s = dn.conv_state[i] * lw.ssm_conv1d[i]
                                          + dn.conv_state[8192 + i] * lw.ssm_conv1d[8192 + i]
                                          + dn.conv_state[16384 + i] * lw.ssm_conv1d[16384 + i]
                                          + dn.conv_state[24576 + i] * lw.ssm_conv1d[24576 + i];
                            conv_out[i] = silu_f(s);
                        }
                        float *qn_m = q_n_all.data() + static_cast<size_t>(m) * 2048;
                        float *kn_m = k_n_all.data() + static_cast<size_t>(m) * 2048;
                        for (int h = 0; h < 16; ++h) {
                            const float *qr = conv_out + h * 128, *kr = conv_out + 2048 + h * 128;
                            const float qss = dot128_f32(qr, qr), kss = dot128_f32(kr, kr);
                            const float qi = kInvSqrt128 / std::sqrt(qss + kRmsEps);
                            const float ki = 1.0f / std::sqrt(kss + kRmsEps);
                            for (int d = 0; d < 128; ++d) {
                                qn_m[h * 128 + d] = qr[d] * qi;
                                kn_m[h * 128 + d] = kr[d] * ki;
                            }
                        }
                        std::memcpy(v_all.data() + static_cast<size_t>(m) * 4096, conv_out + 4096, 4096 * sizeof(float));
                    }

                    // Stage 2: Head-outer L1/L2-resident DeltaNet recurrence (1 barrier/layer, S stays hot in L2!)
                    std::vector<float> o_k0(static_cast<size_t>(cur_m) * kHidden);
                    std::vector<float> o_k1(static_cast<size_t>(cur_m) * kHidden);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
                    for (int h = 0; h < 32; ++h) {
                        const int g_idx = h / 2;
                        float *S = dn.ssm_state.data() + static_cast<size_t>(h) * 128 * 128;
                        const float dt_bias_h = lw.ssm_dt_bias[h];
                        const float a_h = lw.ssm_a[h];
                        alignas(64) float o_h[128], o_norm[128];
                        for (int m = 0; m < cur_m; ++m) {
                            const float *qh = q_n_all.data() + static_cast<size_t>(m) * 2048 + g_idx * 128;
                            const float *kh = k_n_all.data() + static_cast<size_t>(m) * 2048 + g_idx * 128;
                            const float *vh = v_all.data() + static_cast<size_t>(m) * 4096 + h * 128;
                            const float g_log = std::max(-50.0f, std::min(0.0f, softplus_f(alpha_all[static_cast<size_t>(m) * 32 + h] + dt_bias_h) * a_h));
                            const float decay = std::exp(g_log);
                            const float beta = sigmoid_f(beta_all[static_cast<size_t>(m) * 32 + h]);
                            deltanet_update_head_128(S, qh, kh, vh, decay, beta, o_h);
                            rms_norm_vec(o_h, lw.ssm_norm.data(), o_norm, 128);
                            const float *zm = z_all.data() + static_cast<size_t>(m) * 4096 + h * 128;
                            float *dst_o = (h < 16)
                                ? (o_k0.data() + static_cast<size_t>(m) * kHidden + h * 128)
                                : (o_k1.data() + static_cast<size_t>(m) * kHidden + (h - 16) * 128);
                            for (int d = 0; d < 128; ++d) dst_o[d] = o_norm[d] * sigmoid_f(zm[d]);
                        }
                    }

                    std::vector<float> y0_all(static_cast<size_t>(cur_m) * 2048);
                    std::vector<float> y1_all(static_cast<size_t>(cur_m) * 2048);
                    const uint8_t *o0_xp = nullptr, *o1_xp = nullptr;
                    if (cur_m <= 16) {
                        pack_x_q8nx_m16_i8(o_k0.data(), cur_m, x_packed_m16);
                        o0_xp = x_packed_m16;
                    }
                    if (int rc = ctx->q8nx_prefill_proj(
                            o_k0.data(), o0_xp, cur_m, lw.ssm_out_k0.data(), 64,
                            y0_all.data(), 2048, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    if (cur_m <= 16) {
                        pack_x_q8nx_m16_i8(o_k1.data(), cur_m, x_packed_m16);
                        o1_xp = x_packed_m16;
                    }
                    if (int rc = ctx->q8nx_prefill_proj(
                            o_k1.data(), o1_xp, cur_m, lw.ssm_out_k1.data(), 64,
                            y1_all.data(), 2048, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    for (size_t i = 0; i < static_cast<size_t>(cur_m) * kHidden; ++i) {
                        y_attn[i] = y0_all[i] + y1_all[i];
                    }
                } else {
                    std::vector<float> q_all(static_cast<size_t>(cur_m) * 8192);
                    if (int rc = ctx->q8nx_prefill_proj(
                            cur.data(), cur_xp, cur_m, lw.q_proj_ptr, 256,
                            q_all.data(), 8192, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;

                    std::vector<float> k_batch(static_cast<size_t>(cur_m) * 512);
                    std::vector<float> v_batch(static_cast<size_t>(cur_m) * 512);
                    std::vector<float> idx_k_batch(static_cast<size_t>(cur_m) * 128);
                    q8nx_gemm_cpu_batch(lw.k_proj_ptr, 16, 8, cur.data(), kHidden, cur_m, k_batch.data(), 512);
                    q8nx_gemm_cpu_batch(lw.v_proj_ptr, 16, 8, cur.data(), kHidden, cur_m, v_batch.data(), 512);
                    matvec_f32_batch(lw.idx_k_proj.data(), cur.data(), idx_k_batch.data(), cur_m, 128, kHidden);

                    auto &kv = ctx->kv_caches[l];
                    const size_t kv_base = kv.k.size();
                    kv.k.resize(kv_base + static_cast<size_t>(cur_m));
                    kv.v.resize(kv_base + static_cast<size_t>(cur_m));
                    kv.idx_k.resize(kv_base + static_cast<size_t>(cur_m));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (cur_m >= 8)
#endif
                    for (int m = 0; m < cur_m; ++m) {
                        const int pos_m = start_pos + offset + m;
                        auto &k_arr = kv.k[kv_base + static_cast<size_t>(m)];
                        auto &v_arr = kv.v[kv_base + static_cast<size_t>(m)];
                        auto &idx_k_arr = kv.idx_k[kv_base + static_cast<size_t>(m)];
                        std::memcpy(k_arr.data(), k_batch.data() + static_cast<size_t>(m) * 512, 512 * sizeof(float));
                        std::memcpy(v_arr.data(), v_batch.data() + static_cast<size_t>(m) * 512, 512 * sizeof(float));
                        std::memcpy(idx_k_arr.data(), idx_k_batch.data() + static_cast<size_t>(m) * 128, 128 * sizeof(float));
                        rms_norm_vec(idx_k_arr.data(), lw.idx_k_norm.data(), idx_k_arr.data(), 128);
                        float *q_f = q_all.data() + static_cast<size_t>(m) * 8192;
                        for (int h = 0; h < 16; ++h) rms_norm_vec(q_f + h * 256, lw.q_norm.data(), q_f + h * 256, 256);
                        apply_partial_rope_inplace(q_f, 16, 256, pos_m);
                        rms_norm_vec(k_arr.data(), lw.k_norm.data(), k_arr.data(), 256);
                        rms_norm_vec(k_arr.data() + 256, lw.k_norm.data(), k_arr.data() + 256, 256);
                        apply_partial_rope_inplace(k_arr.data(), 2, 256, pos_m);
                    }

                    // Batch idx_q once if any token in this chunk needs Sparse Indexer (T > 2048)
                    const size_t T_end = kv_base + static_cast<size_t>(cur_m);
                    std::vector<float> idx_q_all;
                    if (T_end > 2048) {
                        idx_q_all.resize(static_cast<size_t>(cur_m) * 512);
                        matvec_f32_batch(lw.idx_q_proj.data(), cur.data(), idx_q_all.data(), cur_m, 512, kHidden);
                    }

                    std::vector<float> a_k0(static_cast<size_t>(cur_m) * kHidden);
                    std::vector<float> a_k1(static_cast<size_t>(cur_m) * kHidden);
                    constexpr float kKqScale = 1.0f / 16.0f;

                    auto eval_gqa_token = [&](int m, bool inner_omp) {
                        const int pos_m = start_pos + offset + m;
                        const size_t T = kv_base + static_cast<size_t>(m) + 1;
                        const float *q_f = q_all.data() + static_cast<size_t>(m) * 8192;
                        const float *q_gate = q_f + 4096;
                        std::vector<size_t> active_pos(T);
                        std::iota(active_pos.begin(), active_pos.end(), 0);
                        if (T > 2048) {
                            float idx_q[512];
                            std::memcpy(idx_q, idx_q_all.data() + static_cast<size_t>(m) * 512, 512 * sizeof(float));
                            for (int h = 0; h < 4; ++h) rms_norm_vec(idx_q + h * 128, lw.idx_q_norm.data(), idx_q + h * 128, 128);
                            apply_partial_rope_inplace(idx_q, 4, 128, pos_m);
                            std::vector<std::pair<float, size_t>> scored(T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (inner_omp)
#endif
                            for (size_t t = 0; t < T; ++t) {
                                const float *kn = kv.idx_k[t].data();
                                float sc = 0.0f;
                                for (int h = 0; h < 4; ++h) {
                                    const float dot = dot128_f32(kn, idx_q + h * 128);
                                    if (dot > 0.0f) sc += dot;
                                }
                                scored[t] = {sc, t};
                            }
                            std::nth_element(scored.begin(), scored.begin() + 2048, scored.end(),
                                             [](const auto &a, const auto &b) { return a.first > b.first; });
                            active_pos.resize(2048);
                            for (size_t i = 0; i < 2048; ++i) active_pos[i] = scored[i].second;
                        }
                        alignas(64) float ag[4096];
                        const size_t n_act = active_pos.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (inner_omp)
#endif
                        for (int h = 0; h < 16; ++h) {
                            const int kv_h = h / 8;
                            const float *qh = q_f + h * 256;
                            std::vector<float> scores(n_act);
                            float max_s = -1e30f;
                            for (size_t i = 0; i < n_act; ++i) {
                                const float *kh = kv.k[active_pos[i]].data() + kv_h * 256;
                                const float s = dot256_f32(qh, kh) * kKqScale;
                                scores[i] = s;
                                if (s > max_s) max_s = s;
                            }
                            float sum_e = 0.0f;
                            for (size_t i = 0; i < n_act; ++i) { scores[i] = std::exp(scores[i] - max_s); sum_e += scores[i]; }
                            const float inv_e = 1.0f / sum_e;
                            alignas(64) float ctx_h[256] = {0.0f};
                            for (size_t i = 0; i < n_act; ++i) {
                                const float p = scores[i] * inv_e;
                                const float *vh = kv.v[active_pos[i]].data() + kv_h * 256;
                                axpy256_f32(p, vh, ctx_h);
                            }
                            for (int d = 0; d < 256; ++d) ag[h * 256 + d] = ctx_h[d] * sigmoid_f(q_gate[h * 256 + d]);
                        }
                        std::memcpy(a_k0.data() + static_cast<size_t>(m) * kHidden, ag, kHidden * sizeof(float));
                        std::memcpy(a_k1.data() + static_cast<size_t>(m) * kHidden, ag + kHidden, kHidden * sizeof(float));
                    };

                    if (cur_m >= 12) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads(12)
#endif
                        for (int m = 0; m < cur_m; ++m) eval_gqa_token(m, false);
                    } else {
                        for (int m = 0; m < cur_m; ++m) eval_gqa_token(m, true);
                    }

                    std::vector<float> y0_all(static_cast<size_t>(cur_m) * 2048);
                    std::vector<float> y1_all(static_cast<size_t>(cur_m) * 2048);
                    const uint8_t *a0_xp = nullptr, *a1_xp = nullptr;
                    if (cur_m <= 16) {
                        pack_x_q8nx_m16_i8(a_k0.data(), cur_m, x_packed_m16);
                        a0_xp = x_packed_m16;
                    }
                    if (int rc = ctx->q8nx_prefill_proj(
                            a_k0.data(), a0_xp, cur_m, lw.o_proj_k0.data(), 64,
                            y0_all.data(), 2048, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    if (cur_m <= 16) {
                        pack_x_q8nx_m16_i8(a_k1.data(), cur_m, x_packed_m16);
                        a1_xp = x_packed_m16;
                    }
                    if (int rc = ctx->q8nx_prefill_proj(
                            a_k1.data(), a1_xp, cur_m, lw.o_proj_k1.data(), 64,
                            y1_all.data(), 2048, npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len)) return rc;
                    for (size_t i = 0; i < static_cast<size_t>(cur_m) * kHidden; ++i) {
                        y_attn[i] = y0_all[i] + y1_all[i];
                    }
                }

                for (int m = 0; m < cur_m; ++m) {
                    ctx->hc_combine_run(res_hc.data() + static_cast<size_t>(m) * kHcDim,
                                        y_attn.data() + static_cast<size_t>(m) * kHidden,
                                        inject.data() + static_cast<size_t>(m) * kHcMult);
                }

                // 2) Batched HC FFN Mix + Batched Router + Expert-Grouped VNNI MoE + Batched Shared Expert!
                ctx->hc_mix_batch(res_hc.data(), cur_m, lw.hc_ffn_norm.data(), lw.hc_ffn_down_inject,
                                  lw.hc_ffn_up, cur.data(), inject.data());

                std::vector<float> r_logits(static_cast<size_t>(cur_m) * kNumExperts);
                matvec_f32_batch(lw.moe_router_t.data(), cur.data(), r_logits.data(), cur_m, kNumExperts, kHidden);

                std::vector<int> top_ids(static_cast<size_t>(cur_m) * kTopKExperts);
                std::vector<float> top_ws(static_cast<size_t>(cur_m) * kTopKExperts);
                for (int m = 0; m < cur_m; ++m) {
                    const float *rl = r_logits.data() + static_cast<size_t>(m) * kNumExperts;
                    std::array<int, kNumExperts> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + kTopKExperts, order.end(),
                                      [&](int a, int b) { return rl[a] > rl[b]; });
                    const float max_l = rl[order[0]];
                    float sum_l = 0.0f;
                    int *tid_m = top_ids.data() + static_cast<size_t>(m) * kTopKExperts;
                    float *tw_m = top_ws.data() + static_cast<size_t>(m) * kTopKExperts;
                    for (int e = 0; e < kTopKExperts; ++e) {
                        tid_m[e] = order[e];
                        tw_m[e] = std::exp(rl[order[e]] - max_l);
                        sum_l += tw_m[e];
                    }
                    for (int e = 0; e < kTopKExperts; ++e) tw_m[e] /= sum_l;
                }

#ifdef HEARTH_NPU_HAS_VULKAN
                if (ctx->gpu) {
                    const auto start = clock::now();
                    ctx->gpu->prompt_experts(l, cur_m, cur.data(), top_ids.data(), top_ws.data(), y_ffn.data());
                    const double elapsed = std::chrono::duration<double, std::milli>(clock::now()-start).count();
                    serial_gpu_ms += elapsed;
                    ctx->step_igpu_ms += elapsed;
                    ctx->step_igpu_dispatches += 5;
                } else
#endif
                {
                    q4k_moe_batch_grouped_cpu(lw.gate_exps_ptr, lw.up_exps_ptr, lw.down_exps_ptr,
                                              cur.data(), cur_m, top_ids.data(), top_ws.data(), y_ffn.data());
                }

                // Batched Shared Expert (loads Q8NX weights ONCE for all cur_m tokens via VNNI!)
                std::vector<float> sg_all(static_cast<size_t>(cur_m) * kMoeInter);
                std::vector<float> su_all(static_cast<size_t>(cur_m) * kMoeInter);
                std::vector<float> sh_all(static_cast<size_t>(cur_m) * kMoeInter);
                std::vector<float> sd_all(static_cast<size_t>(cur_m) * kHidden);
                q8nx_gemm_cpu_batch(lw.share_gate_ptr, 16, 8, cur.data(), kHidden, cur_m, sg_all.data(), kMoeInter);
                q8nx_gemm_cpu_batch(lw.share_up_ptr, 16, 8, cur.data(), kHidden, cur_m, su_all.data(), kMoeInter);
                for (size_t i = 0; i < static_cast<size_t>(cur_m) * kMoeInter; ++i) {
                    sh_all[i] = silu_f(sg_all[i]) * su_all[i];
                }
                q8nx_gemm_cpu_batch(lw.share_down_ptr, 64, 2, sh_all.data(), kMoeInter, cur_m, sd_all.data(), kHidden);

                for (int m = 0; m < cur_m; ++m) {
                    const float *cm = cur.data() + static_cast<size_t>(m) * kHidden;
                    float *yf = y_ffn.data() + static_cast<size_t>(m) * kHidden;
                    const float *sd = sd_all.data() + static_cast<size_t>(m) * kHidden;
                    float sg_dot = 0.0f;
                    for (int i = 0; i < kHidden; ++i) sg_dot += lw.shared_expert_gate[i] * cm[i];
                    const float g_share = sigmoid_f(sg_dot);
                    for (int i = 0; i < kHidden; ++i) yf[i] += g_share * sd[i];
                    ctx->hc_combine_run(res_hc.data() + static_cast<size_t>(m) * kHcDim,
                                        yf, inject.data() + static_cast<size_t>(m) * kHcMult);
                }
            }

            if (out_per_pos_logits != nullptr) {
                // Speculative verify: apply the final head to EVERY position in this chunk,
                // emitting logits at (offset + m) so each draft token can be checked.
                const auto t_lm0 = clock::now();
                for (int m = 0; m < cur_m; ++m) {
                    alignas(64) float head_cur[kHidden];
                    alignas(64) uint8_t head_q16[4352];
                    ctx->hc_mix_run(res_hc.data() + static_cast<size_t>(m) * kHcDim,
                                    ctx->output_hc_norm.data(), nullptr,
                                    ctx->output_hc_up, ctx->output_hc_down, head_cur, nullptr);
                    pack_x_q8nx_m7_i16(head_cur, head_q16);
                    if (int rc = ctx->q8nx_hetero_m1(
                            head_cur, head_q16, ctx->lm_head_ptr, 7760,
                            out_per_pos_logits + static_cast<size_t>(offset + m) * 248320,
                            npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, ctx->wbo_lm_head)) return rc;
                }
                lm_head_ms += std::chrono::duration<double, std::milli>(clock::now() - t_lm0).count();
            }
            if (is_final_chunk && out_logits_248320 != nullptr) {
                const auto t_lm0 = clock::now();
                alignas(64) float head_cur[kHidden];
                alignas(64) uint8_t head_q16[4352];
                ctx->hc_mix_run(res_hc.data() + static_cast<size_t>(cur_m - 1) * kHcDim,
                                ctx->output_hc_norm.data(), nullptr,
                                ctx->output_hc_up, ctx->output_hc_down, head_cur, nullptr);
                pack_x_q8nx_m7_i16(head_cur, head_q16);
                if (int rc = ctx->q8nx_hetero_m1(
                        head_cur, head_q16, ctx->lm_head_ptr, 7760, out_logits_248320,
                        npu_k_us, npu_t_us, dispatches, err_buf, err_buf_len, ctx->wbo_lm_head)) return rc;
                lm_head_ms = std::chrono::duration<double, std::milli>(clock::now() - t_lm0).count();
            }
            offset += cur_m;
        }

        // Process the last 1..3 positions through the single-token runner.
        for (; offset < num_tokens; ++offset) {
            if (ctx->cancel_flag.load(std::memory_order_relaxed)) {
                return 2;
            }
            float *dst = nullptr;
            if (out_per_pos_logits != nullptr) {
                dst = out_per_pos_logits + static_cast<size_t>(offset) * 248320;
            } else if (offset == num_tokens - 1 && out_logits_248320 != nullptr) {
                dst = out_logits_248320;
            }
            hearth_qwen4_step_stats st{};
            const bool graph_step = hearth_qwen4_gpu_decode(ctx);
            int rc = hearth_qwen4_forward_token(
                ctx, token_ids[offset], start_pos + offset, dst ? 1 : 0,
                dst, &st, err_buf, err_buf_len);
            if (rc != 0) return rc;
            npu_k_us += st.npu_kernel_ms * 1000.0;
            npu_t_us += st.npu_total_ms * 1000.0;
            dispatches += st.npu_dispatches;
            lm_head_ms += st.lm_head_ms;
            if (graph_step) serial_gpu_ms += st.igpu_ms;
#ifdef HEARTH_NPU_HAS_VULKAN
            ctx->step_igpu_ms += st.igpu_ms;
            ctx->step_igpu_dispatches += st.igpu_dispatches;
#endif
        }

        const double wall_ms = std::chrono::duration<double, std::milli>(clock::now() - t_wall0).count();
        if (out_stats) {
            out_stats->wall_ms = wall_ms;
            out_stats->npu_kernel_ms = npu_k_us / 1000.0;
            out_stats->npu_total_ms = npu_t_us / 1000.0;
            out_stats->cpu_ops_ms = std::max(0.0, wall_ms - (npu_t_us / 1000.0) - serial_gpu_ms);
            out_stats->lm_head_ms = lm_head_ms;
#ifdef HEARTH_NPU_HAS_VULKAN
            out_stats->igpu_ms = ctx->step_igpu_ms;
            out_stats->igpu_dispatches = ctx->step_igpu_dispatches;
            ctx->step_igpu_ms = 0.0;
            ctx->step_igpu_dispatches = 0;
#else
            out_stats->igpu_ms = 0.0;
            out_stats->igpu_dispatches = 0;
#endif
            out_stats->npu_dispatches = dispatches;
            out_stats->npu_evicts = hearth_npu_pool_evict_count(ctx->pool) - evicts_before;
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err_q4(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

int hearth_qwen4_prefill_tokens(hearth_qwen4_ctx *ctx,
                                const int32_t *token_ids,
                                int32_t num_tokens,
                                int32_t start_pos,
                                float *out_logits_248320,
                                hearth_qwen4_step_stats *out_stats,
                                char *err_buf,
                                size_t err_buf_len) {
    return qwen4_prefill_core(ctx, token_ids, num_tokens, start_pos,
                              out_logits_248320, nullptr, out_stats, err_buf, err_buf_len);
}

// Speculative-decoding verification: batched forward of `num_tokens` draft tokens that
// advances KV/DeltaNet/PLE state AND returns logits for EVERY position. `out_per_pos_logits`
// must hold num_tokens * 248320 floats. The caller snapshots state with hearth_qwen4_save_spec
// beforehand, then on partial acceptance restores the snapshot and re-commits the accepted
// tokens (plus the bonus token) via hearth_qwen4_prefill_tokens.
int hearth_qwen4_verify_tokens(hearth_qwen4_ctx *ctx,
                               const int32_t *token_ids,
                               int32_t num_tokens,
                               int32_t start_pos,
                               float *out_per_pos_logits,
                               hearth_qwen4_step_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len) {
    if (!out_per_pos_logits) {
        write_err_q4(err_buf, err_buf_len, "hearth_qwen4_verify_tokens requires out_per_pos_logits");
        return -1;
    }
    return qwen4_prefill_core(ctx, token_ids, num_tokens, start_pos,
                              nullptr, out_per_pos_logits, out_stats, err_buf, err_buf_len);
}

void hearth_qwen4_close(hearth_qwen4_ctx *ctx) {
    delete ctx;
}

int hearth_q8nx_gemm_f32(const uint8_t *w_q8nx,
                         int rb,
                         int kc,
                         const float *x_flat,
                         int in_dim,
                         int M,
                         float *y_flat,
                         int out_dim) {
    if (!w_q8nx || !x_flat || !y_flat || rb <= 0 || kc <= 0 || M <= 0 || in_dim < kc * 256 || out_dim < rb * 32) {
        return -1;
    }
    try {
        if (M == 1 && kc <= 64 && out_dim == rb * 32) {
            q8nx_matvec_cpu(w_q8nx, rb, kc, x_flat, y_flat);
        } else {
            q8nx_gemm_cpu_batch(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int hearth_nvfp4_gemm_f32(const uint8_t *w_nvfp4,
                          int out_dim,
                          int in_dim,
                          const float *x_flat,
                          int M,
                          float tensor_scale,
                          float *y_flat) {
    if (!w_nvfp4 || !x_flat || !y_flat || out_dim <= 0 || in_dim <= 0 || (in_dim % 64) != 0 || M <= 0) {
        return -1;
    }
    static constexpr float kFp4[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
    };
    static const float *kUe4m3 = []() {
        static float lut[256];
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) {
                lut[x] = 0.0f;
            } else {
                const int exp = (x >> 3) & 0xF;
                const int man = x & 0x7;
                const float raw = (exp == 0)
                    ? std::ldexp(static_cast<float>(man), -9)
                    : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
                lut[x] = raw * 0.5f;
            }
        }
        return lut;
    }();
    const int nb_row = in_dim / 64;
    const size_t row_bytes = static_cast<size_t>(nb_row) * 36u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (int r = 0; r < out_dim; ++r) {
        const uint8_t *row_ptr = w_nvfp4 + static_cast<size_t>(r) * row_bytes;
        for (int m = 0; m < M; ++m) {
            const float *xm = x_flat + static_cast<size_t>(m) * in_dim;
            float acc = 0.0f;
            for (int b = 0; b < nb_row; ++b) {
                const uint8_t *blk = row_ptr + static_cast<size_t>(b) * 36u;
                const uint8_t *qs = blk + 4;
                const float *xb = xm + b * 64;
                for (int s = 0; s < 4; ++s) {
                    const float d = kUe4m3[blk[s]];
                    if (d == 0.0f) continue;
                    const uint8_t *qsub = qs + s * 8;
                    const float *xs = xb + s * 16;
                    float sub_acc = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t byte = qsub[j];
                        sub_acc += kFp4[byte & 0x0F] * xs[j] + kFp4[byte >> 4] * xs[j + 8];
                    }
                    acc += sub_acc * d;
                }
            }
            y_flat[static_cast<size_t>(m) * out_dim + r] = acc * tensor_scale;
        }
    }
    return 0;
}

int hearth_q8nx_gemm_hetero_f32(hearth_npu_pool *pool,
                                const uint8_t *w_q8nx,
                                int rb,
                                int kc,
                                const float *x_flat,
                                int in_dim,
                                int M,
                                float *y_flat,
                                int out_dim,
                                hearth_npu_run_stats *out_npu_stats) {
    if (out_npu_stats) {
        out_npu_stats->kernel_us = 0.0;
        out_npu_stats->total_us = 0.0;
        out_npu_stats->tiles = 0;
        out_npu_stats->kernel_state = 0;
    }
    if (!w_q8nx || !x_flat || !y_flat || rb <= 0 || kc <= 0 || M <= 0 || in_dim < kc * 256 || out_dim < rb * 32) {
        return -1;
    }
    // Use heterogeneous 32-core AIE2P NPU + 11-core Zen 5 VNNI whenever K >= 2048 (`kc >= 8`):
    //   - M == 1 decode: `q8nx_1024_m7` for rb >= 128 (4+ tiles, e.g. qkv/ffn_gate/ffn_up/lm_head)
    //   - M >= 4 prefill: weight-stationary `q8nx_gemm_m16_m7` for rb >= 64 (2+ tiles)
    // For `kc == 8` (K=2048), tiles are contiguous and use the direct zero-gather steal path.
    // For `kc > 8` (e.g. Ornith-9B K=4096/12288, Muse-30B K=6656/19968), non-contiguous gather
    // + clflushopt DMA contends with Zen 5 VNNI on unified DDR5 (-35% vs 12-core VNNI), so
    // wide-K NPU tiling is opt-in via HEARTH_NPU_WIDE_K_NPU=1.
    static const bool kWideKNpu = []() {
        const char *env = std::getenv("HEARTH_NPU_WIDE_K_NPU");
        return env != nullptr && env[0] == '1';
    }();
    const bool kc_ok = (kc == 8 && in_dim == kHidden && (rb % 32) == 0) || (kWideKNpu && kc > 8);
    const bool use_m1_npu = (pool != nullptr && kc_ok && M == 1 && rb >= 128 && out_dim == rb * 32);
    const bool use_m16_npu = (pool != nullptr && kc_ok && M >= 4 && rb >= 64);
    if (!use_m1_npu && !use_m16_npu) {
        return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
    }

    // Fast arbitrary-kc heterogeneous path (`kc > 8` or `rb % 32 != 0`)
    if (kc > 8 || (rb % 32) != 0) {
        try {
            static PersistentNpuWorker g_generic_npu_worker_wide;
            const int n_k_slices = kc / 8;
            const int rem_kc = kc % 8;
            const int full_k_dim = kc * 256;
            const int xs_stride = kc * 8;
            constexpr size_t kSubWBytes = 8 * kQ8nxChunkBytes;  // 8 K-chunks = 2048 cols for 1 row-block

            alignas(64) uint64_t range_u64 = static_cast<uint64_t>(static_cast<uint32_t>(rb)) << 32;
            auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);
            auto claim_front_32 = [&](uint32_t &out_tile_idx) -> bool {
                uint64_t cur = range_atom->load(std::memory_order_relaxed);
                while (true) {
                    const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
                    const uint32_t hi = static_cast<uint32_t>(cur >> 32);
                    if (hi < lo + 32u) return false;
                    const uint64_t next = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo + 32u);
                    if (range_atom->compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        out_tile_idx = lo / 32u;
                        return true;
                    }
                }
            };

            uint32_t tiles_claimed = 0;
            hearth_npu_run_stats npu_st_acc{};
            int worker_rc = 0;
            char worker_err[256] = {0};

            if (use_m1_npu) {
                std::vector<uint8_t> x_q16_slices(static_cast<size_t>(n_k_slices) * 4352u);
                for (int ks = 0; ks < n_k_slices; ++ks) {
                    pack_x_q8nx_m7_i16(x_flat + static_cast<size_t>(ks) * kHidden,
                                       x_q16_slices.data() + static_cast<size_t>(ks) * 4352u);
                }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                std::vector<int16_t> xq(static_cast<size_t>(full_k_dim));
                std::vector<float> xs(static_cast<size_t>(xs_stride));
                quantize_x_i16_sum(x_flat, kc, xq.data(), xs.data(), nullptr);
#endif
                g_generic_npu_worker_wide.start([&]() {
                    const void *w_ptrs[32];
                    uint16_t tile_out_bf16[1024];
                    void *out_ptrs[32];
                    for (uint32_t rbi = 0; rbi < 32u; ++rbi) out_ptrs[rbi] = tile_out_bf16 + rbi * 32u;
                    float tile_acc[1024];
                    uint32_t t = 0;
                    while (claim_front_32(t)) {
                        const uint32_t r_base = t * 32u;
                        std::memset(tile_acc, 0, sizeof(tile_acc));
                        for (int ks = 0; ks < n_k_slices; ++ks) {
                            for (uint32_t rbi = 0; rbi < 32u; ++rbi) {
                                w_ptrs[rbi] = w_q8nx + (static_cast<size_t>(r_base + rbi) * kc + static_cast<size_t>(ks) * 8u) * kQ8nxChunkBytes;
                            }
                            hearth_npu_run_stats st{};
                            int rc = hearth_npu_pool_exec_grouped_ptrs(
                                pool, "q8nx_1024_m7",
                                x_q16_slices.data() + static_cast<size_t>(ks) * 4352u,
                                w_ptrs, kSubWBytes, 32,
                                out_ptrs, 32u * sizeof(uint16_t), 1,
                                &st, worker_err, sizeof(worker_err));
                            if (rc != 0) { worker_rc = rc; return; }
                            npu_st_acc.kernel_us += st.kernel_us;
                            npu_st_acc.total_us += st.total_us;
                            npu_st_acc.tiles += st.tiles;
                            float slice_f32[1024];
                            bf16_to_f32_vec(tile_out_bf16, slice_f32, 1024);
                            for (int i = 0; i < 1024; ++i) tile_acc[i] += slice_f32[i];
                        }
                        std::memcpy(y_flat + static_cast<size_t>(r_base) * 32u, tile_acc, sizeof(tile_acc));
                        ++tiles_claimed;
                    }
                });

#ifdef _OPENMP
#pragma omp parallel num_threads(11)
#endif
                {
                    uint32_t r0 = 0, r1 = 0;
                    while (claim_back_rb(*range_atom, 4, r0, r1)) {
                        for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            q8nx_rb_eval_vnni(w_q8nx, static_cast<int>(r), kc, xq.data(), xs.data(), y_flat + r * 32);
#else
                            q8nx_rb_eval_cpu(w_q8nx, static_cast<int>(r), kc, x_flat, y_flat + r * 32);
#endif
                        }
                    }
                }
                g_generic_npu_worker_wide.wait();
                if (worker_rc != 0) {
                    return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
                }
                if (tiles_claimed > 0) {
                    if (rem_kc > 0) {
                        const uint32_t npu_rbs = tiles_claimed * 32u;
                        const int k_rem_off = kc - rem_kc;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (npu_rbs >= 32)
#endif
                        for (uint32_t r = 0; r < npu_rbs; ++r) {
                            const uint8_t *w_rem = w_q8nx + (static_cast<size_t>(r) * kc + k_rem_off) * kQ8nxChunkBytes;
                            alignas(64) float rem32[32];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            q8nx_rb_eval_vnni(w_rem, 0, rem_kc, xq.data() + k_rem_off * 256, xs.data() + k_rem_off * 8, rem32);
#else
                            q8nx_rb_eval_cpu(w_rem, 0, rem_kc, x_flat + k_rem_off * 256, rem32);
#endif
                            float *dst = y_flat + static_cast<size_t>(r) * 32u;
                            for (int i = 0; i < 32; ++i) dst[i] += rem32[i];
                        }
                    }
                    if (out_npu_stats) *out_npu_stats = npu_st_acc;
                }
                return 0;
            }

            // Batched M >= 4 arbitrary-kc NPU (`q8nx_gemm_m16_m7`) + 11-core Zen 5 VNNI!
            const uint32_t num_subs = static_cast<uint32_t>((M + 15) / 16);
            std::vector<uint8_t> in0_slices(static_cast<size_t>(n_k_slices) * num_subs * 36864u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (static_cast<uint32_t>(n_k_slices) * num_subs >= 2)
#endif
            for (uint32_t kss = 0; kss < static_cast<uint32_t>(n_k_slices) * num_subs; ++kss) {
                const int ks = static_cast<int>(kss / num_subs);
                const uint32_t s = kss % num_subs;
                const int m0 = static_cast<int>(s * 16);
                const int sub_m = std::min(16, M - m0);
                std::vector<float> x_sub(static_cast<size_t>(sub_m) * kHidden);
                for (int m = 0; m < sub_m; ++m) {
                    std::memcpy(x_sub.data() + static_cast<size_t>(m) * kHidden,
                                x_flat + static_cast<size_t>(m0 + m) * in_dim + static_cast<size_t>(ks) * kHidden,
                                kHidden * sizeof(float));
                }
                pack_x_q8nx_m16_i8(x_sub.data(), sub_m,
                                   in0_slices.data() + static_cast<size_t>(kss) * 36864u);
            }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            std::vector<int16_t> XQ(static_cast<size_t>(M) * full_k_dim);
            std::vector<float> XS(static_cast<size_t>(M) * xs_stride);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
            for (int m = 0; m < M; ++m) {
                quantize_x_i16_sum(x_flat + static_cast<size_t>(m) * in_dim, kc,
                                   XQ.data() + static_cast<size_t>(m) * full_k_dim,
                                   XS.data() + static_cast<size_t>(m) * xs_stride, nullptr);
            }
#endif
            g_generic_npu_worker_wide.start([&]() {
                const void *w_ptrs[32];
                std::vector<uint16_t> sub_bf16(16u * 1024u);
                void *out_ptrs[32];
                for (uint32_t rbi = 0; rbi < 32u; ++rbi) out_ptrs[rbi] = sub_bf16.data() + static_cast<size_t>(rbi) * 16u * 32u;
                std::vector<float> tile_acc(static_cast<size_t>(M) * 1024u);
                uint32_t t = 0;
                while (claim_front_32(t)) {
                    const uint32_t r_base = t * 32u;
                    std::fill(tile_acc.begin(), tile_acc.end(), 0.0f);
                    for (int ks = 0; ks < n_k_slices; ++ks) {
                        for (uint32_t rbi = 0; rbi < 32u; ++rbi) {
                            w_ptrs[rbi] = w_q8nx + (static_cast<size_t>(r_base + rbi) * kc + static_cast<size_t>(ks) * 8u) * kQ8nxChunkBytes;
                        }
                        for (uint32_t s = 0; s < num_subs; ++s) {
                            const int m0 = static_cast<int>(s * 16);
                            const int sub_m = std::min(16, M - m0);
                            const uint8_t *in0_ptr = in0_slices.data() + (static_cast<size_t>(ks) * num_subs + s) * 36864u;
                            hearth_npu_run_stats st{};
                            int rc = hearth_npu_pool_exec_grouped_ptrs(
                                pool, "q8nx_gemm_m16_m7", in0_ptr,
                                w_ptrs, kSubWBytes, 32,
                                out_ptrs, 16u * 32u * sizeof(uint16_t), 1,
                                &st, worker_err, sizeof(worker_err));
                            if (rc != 0) { worker_rc = rc; return; }
                            npu_st_acc.kernel_us += st.kernel_us;
                            npu_st_acc.total_us += st.total_us;
                            npu_st_acc.tiles += st.tiles;
                            for (int rbi = 0; rbi < 32; ++rbi) {
                                const uint16_t *src_rb = sub_bf16.data() + static_cast<size_t>(rbi) * 16u * 32u;
                                for (int m = 0; m < sub_m; ++m) {
                                    alignas(64) float tmp32[32];
                                    bf16_to_f32_vec(src_rb + m * 32, tmp32, 32);
                                    float *dst = tile_acc.data() + static_cast<size_t>(m0 + m) * 1024u + rbi * 32;
                                    for (int i = 0; i < 32; ++i) dst[i] += tmp32[i];
                                }
                            }
                        }
                    }
                    const int row_base = static_cast<int>(r_base) * 32;
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(y_flat + static_cast<size_t>(m) * out_dim + row_base,
                                    tile_acc.data() + static_cast<size_t>(m) * 1024u,
                                    1024u * sizeof(float));
                    }
                    ++tiles_claimed;
                }
            });

#ifdef _OPENMP
#pragma omp parallel num_threads(11)
#endif
            {
                uint32_t r0 = 0, r1 = 0;
                while (claim_back_rb(*range_atom, 4, r0, r1)) {
                    for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        q8nx_gemm_rb_vnni(w_q8nx, static_cast<int>(r), kc, XQ.data(), full_k_dim, XS.data(), xs_stride,
                                          M, y_flat, out_dim);
#else
                        q8nx_gemm_rb_cpu(w_q8nx, static_cast<int>(r), kc, x_flat, in_dim, M, y_flat, out_dim);
#endif
                    }
                }
            }
            g_generic_npu_worker_wide.wait();
            if (worker_rc != 0) {
                return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
            }
            if (tiles_claimed > 0) {
                if (rem_kc > 0) {
                    const uint32_t npu_rbs = tiles_claimed * 32u;
                    const int k_rem_off = kc - rem_kc;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (npu_rbs >= 32)
#endif
                    for (uint32_t r = 0; r < npu_rbs; ++r) {
                        const uint8_t *w_rem = w_q8nx + (static_cast<size_t>(r) * kc + k_rem_off) * kQ8nxChunkBytes;
                        std::vector<float> rem_y(static_cast<size_t>(M) * 32u);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        q8nx_gemm_rb_vnni(w_rem, 0, rem_kc, XQ.data() + k_rem_off * 256, full_k_dim,
                                          XS.data() + k_rem_off * 8, xs_stride, M, rem_y.data(), 32);
#else
                        q8nx_gemm_rb_cpu(w_rem, 0, rem_kc, x_flat + k_rem_off * 256, in_dim, M, rem_y.data(), 32);
#endif
                        for (int m = 0; m < M; ++m) {
                            float *dst = y_flat + static_cast<size_t>(m) * out_dim + static_cast<size_t>(r) * 32u;
                            const float *src = rem_y.data() + static_cast<size_t>(m) * 32u;
                            for (int i = 0; i < 32; ++i) dst[i] += src[i];
                        }
                    }
                }
                if (out_npu_stats) *out_npu_stats = npu_st_acc;
            }
            return 0;
        } catch (...) {
            return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
        }
    }

    try {
        static PersistentNpuWorker g_generic_npu_worker;
        constexpr size_t kQ8Tile1024Bytes = 32 * 8 * kQ8nxChunkBytes;
        alignas(64) uint64_t range_u64 = static_cast<uint64_t>(static_cast<uint32_t>(rb)) << 32;
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(&range_u64);
        uint32_t tiles_claimed = 0;
        hearth_npu_run_stats npu_st{};
        int worker_rc = 0;
        char worker_err[256] = {0};

        if (use_m1_npu) {
            alignas(64) uint8_t x_q16[4352];
            pack_x_q8nx_m7_i16(x_flat, x_q16);
            std::vector<uint16_t> npu_bf16(static_cast<size_t>(rb) * 32u);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            alignas(64) int16_t xq[kHidden];
            alignas(64) float xs[64];
            quantize_x_i16_sum(x_flat, 8, xq, xs, nullptr);
#endif
            g_generic_npu_worker.start([&]() {
                worker_rc = hearth_npu_pool_exec_steal_front(
                    pool, "q8nx_1024_m7", x_q16, w_q8nx, kQ8Tile1024Bytes,
                    npu_bf16.data(), 1024 * 2, 32, &range_u64, &tiles_claimed,
                    &npu_st, worker_err, sizeof(worker_err));
            });

#ifdef _OPENMP
#pragma omp parallel num_threads(11)
#endif
            {
                uint32_t r0 = 0, r1 = 0;
                while (claim_back_rb(*range_atom, 4, r0, r1)) {
                    for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        q8nx_rb_eval_vnni(w_q8nx, static_cast<int>(r), 8, xq, xs, y_flat + r * 32);
#else
                        q8nx_rb_eval_cpu(w_q8nx, static_cast<int>(r), 8, x_flat, y_flat + r * 32);
#endif
                    }
                }
            }
            g_generic_npu_worker.wait();
            if (worker_rc != 0) {
                return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
            }
            if (tiles_claimed > 0) {
                bf16_to_f32_vec(npu_bf16.data(), y_flat, static_cast<int>(tiles_claimed * 1024));
                if (out_npu_stats) *out_npu_stats = npu_st;
            }
            return 0;
        }

        // Batched M >= 4 weight-stationary NPU (`q8nx_gemm_m16_m7`) + 11-core Zen 5 VNNI!
        const uint32_t num_subs = static_cast<uint32_t>((M + 15) / 16);
        const uint32_t max_tiles = static_cast<uint32_t>(rb / 32);
        std::vector<uint8_t> in0_subs(static_cast<size_t>(num_subs) * 36864u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (num_subs >= 2)
#endif
        for (uint32_t s = 0; s < num_subs; ++s) {
            const int m0 = static_cast<int>(s * 16);
            const int sub_m = std::min(16, M - m0);
            pack_x_q8nx_m16_i8(x_flat + static_cast<size_t>(m0) * in_dim, sub_m,
                               in0_subs.data() + static_cast<size_t>(s) * 36864u);
        }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        std::vector<int16_t> XQ(static_cast<size_t>(M) * kHidden);
        std::vector<float> XS(static_cast<size_t>(M) * 64);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (M >= 8)
#endif
        for (int m = 0; m < M; ++m) {
            quantize_x_i16_sum(x_flat + static_cast<size_t>(m) * in_dim, 8,
                               XQ.data() + static_cast<size_t>(m) * kHidden,
                               XS.data() + static_cast<size_t>(m) * 64, nullptr);
        }
#endif

        const size_t sub_out_elems = 16u * 1024u;
        const size_t tile_out_elems = static_cast<size_t>(num_subs) * sub_out_elems;
        std::vector<uint16_t> npu_bf16_all(static_cast<size_t>(max_tiles) * tile_out_elems);

        g_generic_npu_worker.start([&]() {
            worker_rc = hearth_npu_pool_exec_steal_front_multi_in0(
                pool, "q8nx_gemm_m16_m7",
                in0_subs.data(), num_subs,
                w_q8nx, kQ8Tile1024Bytes,
                npu_bf16_all.data(),
                sub_out_elems * sizeof(uint16_t),
                tile_out_elems * sizeof(uint16_t),
                32, &range_u64, &tiles_claimed, &npu_st, worker_err, sizeof(worker_err));
        });

#ifdef _OPENMP
#pragma omp parallel num_threads(11)
#endif
        {
            uint32_t r0 = 0, r1 = 0;
            while (claim_back_rb(*range_atom, 4, r0, r1)) {
                for (uint32_t r = r0; r < r1; ++r) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    q8nx_gemm_rb_vnni(w_q8nx, static_cast<int>(r), 8, XQ.data(), kHidden, XS.data(), 64,
                                      M, y_flat, out_dim);
#else
                    q8nx_gemm_rb_cpu(w_q8nx, static_cast<int>(r), 8, x_flat, in_dim, M, y_flat, out_dim);
#endif
                }
            }
        }
        g_generic_npu_worker.wait();
        if (worker_rc != 0) {
            return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
        }
        if (tiles_claimed > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12) if (tiles_claimed * num_subs >= 8)
#endif
            for (uint32_t ts = 0; ts < tiles_claimed * num_subs; ++ts) {
                const uint32_t t = ts / num_subs;
                const uint32_t s = ts % num_subs;
                const int m0 = static_cast<int>(s * 16);
                const int sub_m = std::min(16, M - m0);
                const uint16_t *sub_ptr = npu_bf16_all.data()
                    + static_cast<size_t>(t) * tile_out_elems
                    + static_cast<size_t>(s) * sub_out_elems;
                for (int rbi = 0; rbi < 32; ++rbi) {
                    const int row_base = static_cast<int>(t) * 1024 + rbi * 32;
                    const uint16_t *src_rb = sub_ptr + static_cast<size_t>(rbi) * 16 * 32;
                    for (int m = 0; m < sub_m; ++m) {
                        bf16_to_f32_vec(src_rb + m * 32,
                                        y_flat + static_cast<size_t>(m0 + m) * out_dim + row_base,
                                        32);
                    }
                }
            }
            if (out_npu_stats) *out_npu_stats = npu_st;
        }
        return 0;
    } catch (...) {
        return hearth_q8nx_gemm_f32(w_q8nx, rb, kc, x_flat, in_dim, M, y_flat, out_dim);
    }
}

int hearth_deltanet_batch_f32(float *S_flat,
                              const float *q_flat,
                              const float *k_flat,
                              const float *v_flat,
                              const float *decay_flat,
                              const float *beta_flat,
                              float *y_out_flat,
                              int M,
                              int n_vh,
                              int k_dim,
                              int v_dim) {
    if (!S_flat || !q_flat || !k_flat || !v_flat || !decay_flat || !beta_flat || !y_out_flat ||
        M <= 0 || n_vh <= 0 || k_dim <= 0 || v_dim <= 0) {
        return -1;
    }
    try {
        const size_t s_head_stride = static_cast<size_t>(k_dim) * static_cast<size_t>(v_dim);
        const size_t qk_m_stride = static_cast<size_t>(n_vh) * static_cast<size_t>(k_dim);
        const size_t vy_m_stride = static_cast<size_t>(n_vh) * static_cast<size_t>(v_dim);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
        for (int h = 0; h < n_vh; ++h) {
            float *S = S_flat + static_cast<size_t>(h) * s_head_stride;
            if (k_dim == 128 && v_dim == 128) {
                for (int m = 0; m < M; ++m) {
                    const float *qh = q_flat + static_cast<size_t>(m) * qk_m_stride + static_cast<size_t>(h) * 128;
                    const float *kh = k_flat + static_cast<size_t>(m) * qk_m_stride + static_cast<size_t>(h) * 128;
                    const float *vh = v_flat + static_cast<size_t>(m) * vy_m_stride + static_cast<size_t>(h) * 128;
                    float *yh = y_out_flat + static_cast<size_t>(m) * vy_m_stride + static_cast<size_t>(h) * 128;
                    const float decay = decay_flat[static_cast<size_t>(m) * n_vh + h];
                    const float beta = beta_flat[static_cast<size_t>(m) * n_vh + h];
                    deltanet_update_head_128(S, qh, kh, vh, decay, beta, yh);
                }
            } else {
                std::vector<float> v_pred(static_cast<size_t>(v_dim));
                for (int m = 0; m < M; ++m) {
                    const float *qh = q_flat + static_cast<size_t>(m) * qk_m_stride + static_cast<size_t>(h) * k_dim;
                    const float *kh = k_flat + static_cast<size_t>(m) * qk_m_stride + static_cast<size_t>(h) * k_dim;
                    const float *vh = v_flat + static_cast<size_t>(m) * vy_m_stride + static_cast<size_t>(h) * v_dim;
                    float *yh = y_out_flat + static_cast<size_t>(m) * vy_m_stride + static_cast<size_t>(h) * v_dim;
                    const float decay = decay_flat[static_cast<size_t>(m) * n_vh + h];
                    const float beta = beta_flat[static_cast<size_t>(m) * n_vh + h];
                    std::fill(v_pred.begin(), v_pred.end(), 0.0f);
                    for (int r = 0; r < k_dim; ++r) {
                        float *sr = S + static_cast<size_t>(r) * v_dim;
                        const float kr = kh[r];
                        for (int c = 0; c < v_dim; ++c) {
                            const float sv = sr[c] * decay;
                            sr[c] = sv;
                            v_pred[c] += sv * kr;
                        }
                    }
                    std::fill(yh, yh + v_dim, 0.0f);
                    for (int r = 0; r < k_dim; ++r) {
                        float *sr = S + static_cast<size_t>(r) * v_dim;
                        const float kr = kh[r];
                        const float qr = qh[r];
                        for (int c = 0; c < v_dim; ++c) {
                            const float sv = sr[c] + kr * ((vh[c] - v_pred[c]) * beta);
                            sr[c] = sv;
                            yh[c] += sv * qr;
                        }
                    }
                }
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
    static constexpr float kFp4[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
    };
    static const float *kUe4m3 = []() {
        static float lut[256];
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) {
                lut[x] = 0.0f;
            } else {
                const int exp = (x >> 3) & 0xF;
                const int man = x & 0x7;
                const float raw = (exp == 0)
                    ? std::ldexp(static_cast<float>(man), -9)
                    : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
                lut[x] = raw * 0.5f;
            }
        }
        return lut;
    }();
}  // extern "C"
