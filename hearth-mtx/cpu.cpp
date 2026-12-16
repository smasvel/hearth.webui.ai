#include "packed.h"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#endif

#if defined(__aarch64__) && defined(__clang__)
#include "neon.h"
#endif

template <int K, int Size, int Groups>
void product(BYTES w, const float *x, float *out, int rows, int cols,
             int batch) {
  const int blocks = cols / (32 * Groups);
#ifdef __APPLE__
  // Decompress each tile once across all prompt positions.
  if (batch > 2) {
    constexpr int tile = 256;
    std::vector<float> scratch(size_t(tile) * cols);
    float *data = scratch.data();
    for (int base = 0; base < rows; base += tile) {
      int count = std::min(tile, rows - base);
      dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t row) {
        BYTES p = w + (base + row) * blocks * Size;
        float *dst = data + row * cols;
#if defined(__aarch64__) && defined(__clang__)
        if constexpr (K == 12 || K == 13 || K == 14) {
          neon_row<K, Size, 0>(p, nullptr, blocks, dst, 0);
          return;
        }
#endif
        for (int i = 0; i < blocks; ++i, p += Size)
          for (int g = 0; g < Groups; ++g)
            for (int j = 0; j < 32; ++j)
              *dst++ = weight<K>(p, g, j);
      });
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, batch, count, cols,
                  1, x, cols, data, cols, 0, out + base, rows);
    }
    return;
  }
#else
  if (batch > 2) {
    for (int t = 0; t < batch; ++t)
      product<K, Size, Groups>(w, x + size_t(t) * cols, out + size_t(t) * rows,
                               rows, cols, 1);
    return;
  }
#endif
#if defined(__ARM_FEATURE_DOTPROD) && defined(__clang__) && defined(__APPLE__)
  std::vector<Activations> digits;
  if (batch == 1 && (K == 12 || K == 13 || K == 14)) {
    digits.resize(blocks);
    for (int i = 0; i < blocks; ++i)
      split_input(x + 256 * i, digits[i]);
  }
  auto input = digits.data();
#endif
  auto run = [=](int row) {
    BYTES p = w + size_t(row) * blocks * Size;
#if defined(__aarch64__) && defined(__clang__)
    if constexpr (K == 12 || K == 13 || K == 14) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__)
      if (batch == 1)
        neon_row<K, Size, 1>(p, x, blocks, out + row, rows, input);
#else
      if (batch == 1)
        neon_row<K, Size, 1>(p, x, blocks, out + row, rows);
#endif
      else
        neon_row<K, Size, 2>(p, x, blocks, out + row, rows);
      return;
    }
#endif
    float a = 0, b = 0;
    for (int i = 0; i < blocks; ++i, p += Size) {
      for (int g = 0; g < Groups; ++g) {
        const float *v = x + (i * Groups + g) * 32;
        for (int j = 0; j < 32; ++j) {
          float value = weight<K>(p, g, j);
          a += value * v[j];
          if (batch == 2)
            b += value * v[cols + j];
        }
      }
    }
    out[row] = a;
    if (batch == 2)
      out[rows + row] = b;
  };
#ifdef __APPLE__
  dispatch_apply((rows + 31) / 32, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
    for (int i = chunk * 32; i < rows && i < int(chunk + 1) * 32; ++i)
      run(i);
  });
#else
#pragma omp parallel for
  for (int i = 0; i < rows; ++i)
    run(i);
#endif
}

extern "C" int cpu_dot(int kind, BYTES w, const float *x, float *out, int rows,
                       int cols, int batch) {
#define CALL(K, S, G)                                                          \
  case K:                                                                      \
    product<K, S, G>(w, x, out, rows, cols, batch);                            \
    return 0;
  switch (kind) { MTX_FORMATS(CALL) default : return -1; }
}

// Process independent heads in parallel, keeping each state hot across time.
extern "C" void cpu_delta(float *state, const float *q, const float *k,
                          const float *v, const float *beta, const float *decay,
                          float *out, int steps, int heads, int dim,
                          int width) {
  auto step = [=](int h) {
    float *__restrict s = state + size_t(h) * dim * width;
    for (int t = 0; t < steps; ++t) {
      int n = t * heads + h;
      float *__restrict y = out + n * width;
      std::memset(y, 0, width * sizeof(float));
      for (int i = 0; i < dim; ++i)
        for (int j = 0; j < width; ++j)
          y[j] += k[n * dim + i] * s[i * width + j];
      // Compute the correction in small stripes before overwriting y.
      for (int j = 0; j < width; j += 32) {
        float correction[32];
        int count = width - j < 32 ? width - j : 32;
        for (int l = 0; l < count; ++l) {
          correction[l] =
              beta[n] * (v[n * width + j + l] - decay[n] * y[j + l]);
          y[j + l] = 0;
        }
        for (int i = 0; i < dim; ++i) {
          float *row = s + i * width + j;
          for (int l = 0; l < count; ++l) {
            row[l] = decay[n] * row[l] + k[n * dim + i] * correction[l];
            y[j + l] += q[n * dim + i] * row[l];
          }
        }
      }
    }
  };
#ifdef __APPLE__
  dispatch_apply(heads, DISPATCH_APPLY_AUTO, ^(size_t h) {
    step(h);
  });
#else
#pragma omp parallel for
  for (int h = 0; h < heads; ++h)
    step(h);
#endif
}
