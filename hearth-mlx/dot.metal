// The host prepends packed.h before runtime compilation.
#define KERNEL(K,S,G) \
kernel void dot_##K(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], \
                    device float *out [[buffer(2)]], constant uint3 &dims [[buffer(3)]], \
                    uint row [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) { \
    uint blocks = dims.y / (32*G); \
    device const uchar *p = w + size_t(row)*blocks*S; \
    float2 sum = 0; \
    for (uint i = 0; i < blocks; ++i, p += S) { \
        for (int g = 0; g < G; ++g) { \
            uint col = (i*G+g)*32+j; \
            float v = weight<K>(p,g,j); \
            sum.x += v*x[col]; \
            if (dims.z == 2) sum.y += v*x[dims.y+col]; \
        } \
    } \
    sum = simd_sum(sum); \
    if (j == 0) { out[row] = sum.x; if (dims.z == 2) out[row+dims.x] = sum.y; } \
}
MLX_FORMATS(KERNEL)
