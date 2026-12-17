// Optimized Metal decode kernels for Apple Silicon (dense Qwen3.5).
// The host prepends packed.h and dot.metal before runtime compilation.
struct Step { uint pos, width, param, stride; };
#define ARGS constant Step &s [[buffer(0)]], uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]
#define IN(n,v) device const float *v [[buffer(n)]]
#define OUT(n,v) device float *v [[buffer(n)]]
inline float logistic(float v) { return 1.f / (1.f + exp(-v)); }

inline float sum8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    return sum8(v);
}

// --- Low-register quantized matrix-vector kernels (16 lanes/row, 4 lanes/block, 64-bit loads) ---

inline void q4k_block(device const uchar *ptr, device const float4 *xp, uint j, thread float &acc) {
    uint4 hdr = *(device const uint4 *)ptr;
    half2 dm = as_type<half2>(hdr.x);
    uint u4 = hdr.y, z4 = hdr.z, c4 = hdr.w;
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint2 qq = *(device const uint2 *)(ptr + 16 + k * 32 + j);
        uchar4 qa = as_type<uchar4>(qq.x), qb = as_type<uchar4>(qq.y);
        uint sc0, bi0, sc1, bi1;
        if (k < 2) {
            uint sh = k * 16;
            sc0 = (u4 >> sh) & 63;       bi0 = (z4 >> sh) & 63;
            sc1 = (u4 >> (sh + 8)) & 63; bi1 = (z4 >> (sh + 8)) & 63;
        } else {
            uint sh = (k - 2) * 16;
            sc0 = ((c4 >> sh) & 15)       | (((u4 >> (sh + 6)) & 3) << 4);
            bi0 = ((c4 >> (sh + 4)) & 15) | (((z4 >> (sh + 6)) & 3) << 4);
            sc1 = ((c4 >> (sh + 8)) & 15) | (((u4 >> (sh + 14)) & 3) << 4);
            bi1 = ((c4 >> (sh + 12)) & 15) | (((z4 >> (sh + 14)) & 3) << 4);
        }
        {
            float4 va = xp[k * 16 + 0], vb = xp[k * 16 + 1];
            float4 vs = va + vb;
            a = fma(float(sc0), dot(va, float4(qa & 15)) + dot(vb, float4(qb & 15)), a);
            b = fma(float(bi0), vs.x + vs.y + vs.z + vs.w, b);
        }
        {
            float4 va = xp[k * 16 + 8], vb = xp[k * 16 + 9];
            float4 vs = va + vb;
            a = fma(float(sc1), dot(va, float4(qa >> 4)) + dot(vb, float4(qb >> 4)), a);
            b = fma(float(bi1), vs.x + vs.y + vs.z + vs.w, b);
        }
    }
    acc = fma(float(dm.x), a, fma(-float(dm.y), b, acc));
}

kernel void proj12(constant Step &s [[buffer(0)]],
                   device const uchar *w [[buffer(1)]], IN(2, x), OUT(3, y),
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]],
                   uint l [[thread_index_in_simdgroup]]) {
    uint half_id = l >> 4, hl = l & 15;
    uint row = (tg * nsg + sg) * 2 + half_id;
    if (row >= s.param) return;
    uint count = s.width / 256;
    uint bi0 = hl >> 2, j = (hl & 3) << 3;
    float sum = 0.f;
    for (uint i = bi0; i < count; i += 4) {
        q4k_block(w + size_t(row * count + i) * 144, (device const float4 *)(x + i * 256 + j), j, sum);
    }
    sum = sum16(sum);
    if (hl == 0) y[s.stride ? size_t(s.pos) * s.stride + row : row] = sum;
}

// Fused FFN gate + up + SwiGLU on row-interleaved Q4_K weights [gate_r, up_r], low-register sequential pass.
kernel void proj12_pair(constant Step &s [[buffer(0)]],
                        device const uchar *w [[buffer(1)]],
                        IN(2, x), OUT(3, y),
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]],
                        uint l [[thread_index_in_simdgroup]]) {
    uint half_id = l >> 4, hl = l & 15;
    uint row = (tg * nsg + sg) * 2 + half_id;
    if (row >= s.param) return;
    uint count = s.width / 256;
    uint bi0 = hl >> 2, j = (hl & 3) << 3;
    size_t row_bytes = size_t(count) * 144;
    float sumg = 0.f, sumu = 0.f;
    for (uint i = bi0; i < count; i += 4) {
        device const float4 *xp = (device const float4 *)(x + i * 256 + j);
        device const uchar *pg = w + size_t((row * 2) * count + i) * 144;
        q4k_block(pg, xp, j, sumg);
        q4k_block(pg + row_bytes, xp, j, sumu);
    }
    sumg = sum16(sumg);
    sumu = sum16(sumu);
    if (hl == 0) y[row] = sumg * logistic(sumg) * sumu;
}

kernel void proj13(constant Step &s [[buffer(0)]],
                   device const uchar *w [[buffer(1)]], IN(2, x), OUT(3, y),
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]],
                   uint l [[thread_index_in_simdgroup]]) {
    uint half_id = l >> 4, hl = l & 15;
    uint row = (tg * nsg + sg) * 2 + half_id;
    if (row >= s.param) return;
    uint count = s.width / 256;
    uint bi0 = hl >> 2, j = (hl & 3) << 3;
    float sum = 0.f;
    for (uint i = bi0; i < count; i += 4) {
        device const float4 *xp = (device const float4 *)(x + i * 256 + j);
        device const uchar *ptr = w + size_t(row * count + i) * 176;
        uint4 hdr = *(device const uint4 *)ptr;
        half2 dm = as_type<half2>(hdr.x);
        uint u4 = hdr.y, z4 = hdr.z, c4 = hdr.w;
        uint2 qh = *(device const uint2 *)(ptr + 16 + j);
        uchar4 qha = as_type<uchar4>(qh.x), qhb = as_type<uchar4>(qh.y);
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint2 qq = *(device const uint2 *)(ptr + 48 + k * 32 + j);
            uchar4 qa = as_type<uchar4>(qq.x), qb = as_type<uchar4>(qq.y);
            uint sc0, bi0, sc1, bi1;
            if (k < 2) {
                uint sh = k * 16;
                sc0 = (u4 >> sh) & 63;       bi0 = (z4 >> sh) & 63;
                sc1 = (u4 >> (sh + 8)) & 63; bi1 = (z4 >> (sh + 8)) & 63;
            } else {
                uint sh = (k - 2) * 16;
                sc0 = ((c4 >> sh) & 15)       | (((u4 >> (sh + 6)) & 3) << 4);
                bi0 = ((c4 >> (sh + 4)) & 15) | (((z4 >> (sh + 6)) & 3) << 4);
                sc1 = ((c4 >> (sh + 8)) & 15) | (((u4 >> (sh + 14)) & 3) << 4);
                bi1 = ((c4 >> (sh + 12)) & 15) | (((z4 >> (sh + 14)) & 3) << 4);
            }
            int g0 = 2 * k, g1 = 2 * k + 1;
            {
                float4 va = xp[k * 16 + 0], vb = xp[k * 16 + 1];
                float4 vs = va + vb;
                uchar4 la = (qa & 15) | (((qha >> g0) & 1) << 4);
                uchar4 lb = (qb & 15) | (((qhb >> g0) & 1) << 4);
                a = fma(float(sc0), dot(va, float4(la)) + dot(vb, float4(lb)), a);
                b = fma(float(bi0), vs.x + vs.y + vs.z + vs.w, b);
            }
            {
                float4 va = xp[k * 16 + 8], vb = xp[k * 16 + 9];
                float4 vs = va + vb;
                uchar4 la = (qa >> 4) | (((qha >> g1) & 1) << 4);
                uchar4 lb = (qb >> 4) | (((qhb >> g1) & 1) << 4);
                a = fma(float(sc1), dot(va, float4(la)) + dot(vb, float4(lb)), a);
                b = fma(float(bi1), vs.x + vs.y + vs.z + vs.w, b);
            }
        }
        sum = fma(float(dm.x), a, fma(-float(dm.y), b, sum));
    }
    sum = sum16(sum);
    if (hl == 0) y[s.stride ? size_t(s.pos) * s.stride + row : row] = sum;
}

// Low-register Q6_K helper: loads x pairs on demand instead of holding 8 float4 live.
inline float q6k_half(device const uchar *ptr, device const float4 *xp, uint j, uint sc_off, int h) {
    ushort4 sc_raw = ushort4(*(device const packed_ushort4 *)(ptr + 192 + h * 8));
    char4 sc_a = as_type<char4>(sc_raw.xy), sc_b = as_type<char4>(sc_raw.zw);
    ushort4 l0 = ushort4(*(device const packed_ushort4 *)(ptr + h * 64 + j));
    ushort4 l1 = ushort4(*(device const packed_ushort4 *)(ptr + h * 64 + 32 + j));
    ushort4 hi = ushort4(*(device const packed_ushort4 *)(ptr + 128 + h * 32 + j));
    uchar4 l0a = as_type<uchar4>(l0.xy), l0b = as_type<uchar4>(l0.zw);
    uchar4 l1a = as_type<uchar4>(l1.xy), l1b = as_type<uchar4>(l1.zw);
    uchar4 hia = as_type<uchar4>(hi.xy), hib = as_type<uchar4>(hi.zw);
    int base = h * 32;
    float a = 0.f;
    {
        float4 va = xp[base + 0], vb = xp[base + 1];
        float4 sv = va + vb;
        a = fma(float(sc_off ? sc_a.y : sc_a.x),
                dot(va, float4((l0a & 15) | ((hia & 3) << 4))) +
                dot(vb, float4((l0b & 15) | ((hib & 3) << 4))) - (sv.x + sv.y + sv.z + sv.w) * 32.f, a);
    }
    {
        float4 va = xp[base + 8], vb = xp[base + 9];
        float4 sv = va + vb;
        a = fma(float(sc_off ? sc_a.w : sc_a.z),
                dot(va, float4((l1a & 15) | ((hia & 12) << 2))) +
                dot(vb, float4((l1b & 15) | ((hib & 12) << 2))) - (sv.x + sv.y + sv.z + sv.w) * 32.f, a);
    }
    {
        float4 va = xp[base + 16], vb = xp[base + 17];
        float4 sv = va + vb;
        a = fma(float(sc_off ? sc_b.y : sc_b.x),
                dot(va, float4((l0a >> 4) | (hia & 48))) +
                dot(vb, float4((l0b >> 4) | (hib & 48))) - (sv.x + sv.y + sv.z + sv.w) * 32.f, a);
    }
    {
        float4 va = xp[base + 24], vb = xp[base + 25];
        float4 sv = va + vb;
        a = fma(float(sc_off ? sc_b.w : sc_b.z),
                dot(va, float4((l1a >> 4) | ((hia & 192) >> 2))) +
                dot(vb, float4((l1b >> 4) | ((hib & 192) >> 2))) - (sv.x + sv.y + sv.z + sv.w) * 32.f, a);
    }
    return a;
}

kernel void proj14(constant Step &s [[buffer(0)]],
                   device const uchar *w [[buffer(1)]], IN(2, x), OUT(3, y),
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]],
                   uint l [[thread_index_in_simdgroup]]) {
    uint half_id = l >> 4, hl = l & 15;
    uint row = (tg * nsg + sg) * 2 + half_id;
    if (row >= s.param) return;
    uint count = s.width / 256;
    uint bi0 = hl >> 2, j = (hl & 3) << 3;
    uint sc_off = j >> 4;
    float sum = 0.f;
    for (uint i = bi0; i < count; i += 4) {
        device const float4 *xp = (device const float4 *)(x + i * 256 + j);
        device const uchar *ptr = w + size_t(row * count + i) * 210;
        float d = float(*(device const half *)(ptr + 208));
        float a = q6k_half(ptr, xp, j, sc_off, 0) + q6k_half(ptr, xp, j, sc_off, 1);
        sum = fma(d, a, sum);
    }
    sum = sum16(sum);
    if (hl == 0) y[s.stride ? size_t(s.pos) * s.stride + row : row] = sum;
}

// Fused Q6_K output projection + threadgroup argmax (4 rows/SIMD, 8 lanes/row, low registers!).
kernel void proj14_argmax(constant Step &s [[buffer(0)]],
                          device const uchar *w [[buffer(1)]], IN(2, x),
                          device float *out_val [[buffer(3)]], device uint *out_idx [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]],
                          uint l [[thread_index_in_simdgroup]]) {
    uint sub = l >> 3, sl = l & 7;
    uint row = (tg * nsg + sg) * 4 + sub;
    float sum = 0.f;
    bool valid = row < s.param;
    if (valid) {
        uint count = s.width / 256;
        uint bi0 = sl >> 1, j = (sl & 1) << 4;
        uint sc_off = sl & 1;
        for (uint i = bi0; i < count; i += 4) {
            device const uchar *ptr = w + size_t(row * count + i) * 210;
            float d = float(*(device const half *)(ptr + 208));
            float a = 0.f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                ushort4 sc_raw = ushort4(*(device const packed_ushort4 *)(ptr + 192 + h * 8));
                char4 sc_a = as_type<char4>(sc_raw.xy), sc_b = as_type<char4>(sc_raw.zw);
                int base = h * 32;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                float4 s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    uint jj = j + c * 8;
                    device const float4 *xp = (device const float4 *)(x + i * 256 + jj);
                    ushort4 l0 = ushort4(*(device const packed_ushort4 *)(ptr + h * 64 + jj));
                    ushort4 l1 = ushort4(*(device const packed_ushort4 *)(ptr + h * 64 + 32 + jj));
                    ushort4 hi = ushort4(*(device const packed_ushort4 *)(ptr + 128 + h * 32 + jj));
                    uchar4 l0a = as_type<uchar4>(l0.xy), l0b = as_type<uchar4>(l0.zw);
                    uchar4 l1a = as_type<uchar4>(l1.xy), l1b = as_type<uchar4>(l1.zw);
                    uchar4 hia = as_type<uchar4>(hi.xy), hib = as_type<uchar4>(hi.zw);
                    {
                        float4 va = xp[base + 0], vb = xp[base + 1];
                        s0 += va + vb;
                        d0 += dot(va, float4((l0a & 15) | ((hia & 3) << 4))) + dot(vb, float4((l0b & 15) | ((hib & 3) << 4)));
                    }
                    {
                        float4 va = xp[base + 8], vb = xp[base + 9];
                        s1 += va + vb;
                        d1 += dot(va, float4((l1a & 15) | ((hia & 12) << 2))) + dot(vb, float4((l1b & 15) | ((hib & 12) << 2)));
                    }
                    {
                        float4 va = xp[base + 16], vb = xp[base + 17];
                        s2 += va + vb;
                        d2 += dot(va, float4((l0a >> 4) | (hia & 48))) + dot(vb, float4((l0b >> 4) | (hib & 48)));
                    }
                    {
                        float4 va = xp[base + 24], vb = xp[base + 25];
                        s3 += va + vb;
                        d3 += dot(va, float4((l1a >> 4) | ((hia & 192) >> 2))) + dot(vb, float4((l1b >> 4) | ((hib & 192) >> 2)));
                    }
                }
                a = fma(float(sc_off ? sc_a.y : sc_a.x), d0 - 32.f * (s0.x + s0.y + s0.z + s0.w), a);
                a = fma(float(sc_off ? sc_a.w : sc_a.z), d1 - 32.f * (s1.x + s1.y + s1.z + s1.w), a);
                a = fma(float(sc_off ? sc_b.y : sc_b.x), d2 - 32.f * (s2.x + s2.y + s2.z + s2.w), a);
                a = fma(float(sc_off ? sc_b.w : sc_b.z), d3 - 32.f * (s3.x + s3.y + s3.z + s3.w), a);
            }
            sum = fma(d, a, sum);
        }
    }
    sum = sum8(sum);
    float cand_v = (sl == 0 && valid) ? sum : -INFINITY;
    uint cand_i = (sl == 0 && valid) ? row : 0xFFFFFFFFu;
    float mv = simd_max(cand_v);
    uint mi = simd_min(cand_v == mv ? cand_i : 0xFFFFFFFFu);
    threadgroup float sh_v[8];
    threadgroup uint sh_i[8];
    if (l == 0) { sh_v[sg] = mv; sh_i[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tv = l < nsg ? sh_v[l] : -INFINITY;
        uint ti = l < nsg ? sh_i[l] : 0xFFFFFFFFu;
        float gmv = simd_max(tv);
        uint gmi = simd_min(tv == gmv ? ti : 0xFFFFFFFFu);
        if (l == 0) { out_val[tg] = gmv; out_idx[tg] = gmi; }
    }
}

// Final 1-threadgroup vectorized argmax over (val, idx) pairs.
kernel void argmax_final(constant Step &s [[buffer(0)]],
                         IN(1, vals), device const uint *idxs [[buffer(2)]],
                         device uint *out_token [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    uint n4 = s.width >> 2;
    device const float4 *v4 = (device const float4 *)vals;
    device const uint4 *i4 = (device const uint4 *)idxs;
    for (uint k = tid; k < n4; k += tpg) {
        float4 vv = v4[k];
        uint4 ii = i4[k];
        if (vv.x > best_v || (vv.x == best_v && ii.x < best_i)) { best_v = vv.x; best_i = ii.x; }
        if (vv.y > best_v || (vv.y == best_v && ii.y < best_i)) { best_v = vv.y; best_i = ii.y; }
        if (vv.z > best_v || (vv.z == best_v && ii.z < best_i)) { best_v = vv.z; best_i = ii.z; }
        if (vv.w > best_v || (vv.w == best_v && ii.w < best_i)) { best_v = vv.w; best_i = ii.w; }
    }
    uint rem = n4 << 2;
    if (rem + tid < s.width) {
        float v = vals[rem + tid];
        uint idx = idxs[rem + tid];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    float mv = simd_max(best_v);
    uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
    threadgroup float sh_v[8];
    threadgroup uint sh_i[8];
    if (lane == 0) { sh_v[sg] = mv; sh_i[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tv = lane < nsg ? sh_v[lane] : -INFINITY;
        uint ti = lane < nsg ? sh_i[lane] : 0xFFFFFFFFu;
        float gmv = simd_max(tv);
        uint gmi = simd_min(tv == gmv ? ti : 0xFFFFFFFFu);
        if (lane == 0) out_token[0] = gmi;
    }
}

// Generic 1-threadgroup argmax over dense logits vector (fallback for non-Q6_K output heads).
kernel void argmax_vec(constant Step &s [[buffer(0)]],
                       IN(1, logits), device uint *out_token [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint tpg [[threads_per_threadgroup]]) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < s.width; i += tpg) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    float mv = simd_max(best_v);
    uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
    threadgroup float sh_v[8];
    threadgroup uint sh_i[8];
    if (lane == 0) { sh_v[sg] = mv; sh_i[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tv = lane < nsg ? sh_v[lane] : -INFINITY;
        uint ti = lane < nsg ? sh_i[lane] : 0xFFFFFFFFu;
        float gmv = simd_max(tv);
        uint gmi = simd_min(tv == gmv ? ti : 0xFFFFFFFFu);
        if (lane == 0) out_token[0] = gmi;
    }
}

// --- Fused GPU embedding dequantization + layer-0 RMS norm ---

template<int K, int Size>
inline void embed_rms_impl(device const uchar *w, device const float *nw,
                           device float *res, device float *norm,
                           threadgroup float *sh,
                           uint width, uint token,
                           uint tid, uint sg, uint nsg, uint lane, uint tpg) {
    uint count = width / 256;
    float sum = 0.f;
    for (uint col = tid; col < width; col += tpg) {
        uint b = col >> 8;
        uint rem = col & 255;
        float v = weight<K>(w + size_t(token * count + b) * Size, int(rem >> 5), int(rem & 31));
        res[col] = v;
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) sh[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < nsg ? sh[lane] : 0.f);
        if (lane == 0) sh[0] = rsqrt(tot / float(width) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f = sh[0];
    for (uint col = tid; col < width; col += tpg) {
        norm[col] = res[col] * nw[col] * f;
    }
}

#define DEF_EMBED_RMS(K, S) \
kernel void embed_rms_##K(constant Step &s [[buffer(0)]], \
    device const uchar *w [[buffer(1)]], IN(2, nw), OUT(3, res), OUT(4, norm), \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint tpg [[threads_per_threadgroup]]) { \
    threadgroup float sh[8]; \
    embed_rms_impl<K, S>(w, nw, res, norm, sh, s.width, s.stride, tid, sg, nsg, lane, tpg); \
}
DEF_EMBED_RMS(12, 144)
DEF_EMBED_RMS(13, 176)
DEF_EMBED_RMS(14, 210)

// --- Vectorized register-cached norms & activations ---

kernel void rms(constant Step &s [[buffer(0)]],
                IN(1, x), IN(2, w), OUT(3, y),
                uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint nsg [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]],
                uint tpg [[threads_per_threadgroup]]) {
    uint n4 = s.width >> 2;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *w4 = (device const float4 *)w;
    device float4 *y4 = (device float4 *)y;
    threadgroup float sh[8];
    if (n4 <= tpg) {
        float4 v = tid < n4 ? x4[tid] : float4(0.f);
        float sum = simd_sum(dot(v, v));
        if (lane == 0) sh[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum(lane < nsg ? sh[lane] : 0.f);
            if (lane == 0) sh[0] = rsqrt(tot / float(s.width) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n4) y4[tid] = v * w4[tid] * sh[0];
        return;
    }
    float sum = 0.f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 v = x4[i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) sh[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < nsg ? sh[lane] : 0.f);
        if (lane == 0) sh[0] = rsqrt(tot / float(s.width) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f = sh[0];
    for (uint i = tid; i < n4; i += tpg) y4[i] = x4[i] * w4[i] * f;
}

kernel void residual_norm(constant Step &s [[buffer(0)]],
                          OUT(1, x), IN(2, w), OUT(3, y), IN(4, update),
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint tpg [[threads_per_threadgroup]]) {
    uint n4 = s.width >> 2;
    device float4 *x4 = (device float4 *)x;
    device const float4 *w4 = (device const float4 *)w;
    device float4 *y4 = (device float4 *)y;
    device const float4 *u4 = (device const float4 *)update;
    threadgroup float sh[8];
    if (n4 <= tpg) {
        float4 v = float4(0.f);
        if (tid < n4) {
            v = x4[tid] + u4[tid];
            x4[tid] = v;
        }
        float sum = simd_sum(dot(v, v));
        if (lane == 0) sh[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum(lane < nsg ? sh[lane] : 0.f);
            if (lane == 0) sh[0] = rsqrt(tot / float(s.width) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n4) y4[tid] = v * w4[tid] * sh[0];
        return;
    }
    float sum = 0.f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 v = x4[i] + u4[i];
        x4[i] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) sh[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < nsg ? sh[lane] : 0.f);
        if (lane == 0) sh[0] = rsqrt(tot / float(s.width) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f = sh[0];
    for (uint i = tid; i < n4; i += tpg) y4[i] = x4[i] * w4[i] * f;
}

kernel void swiglu(ARGS, OUT(1, x), IN(2, y)) {
    uint i = 32 * r + l;
    device float4 *x4 = (device float4 *)x;
    device const float4 *y4 = (device const float4 *)y;
    if (i < (s.width >> 2)) {
        float4 v = x4[i];
        x4[i] = (v / (1.f + exp(-v))) * y4[i];
    }
}

// --- Fused SSM kernels ---

kernel void delta_params(ARGS, IN(1, x), IN(2, alpha), IN(3, beta), IN(4, bias), IN(5, a), OUT(6, y)) {
    uint n4 = s.width >> 2;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *a4 = (device const float4 *)(alpha + size_t(r) * s.width);
    device const float4 *b4 = (device const float4 *)(beta + size_t(r) * s.width);
    float u = 0.f, v = 0.f;
    for (uint i = l; i < n4; i += 32) {
        float4 xv = x4[i];
        u += dot(xv, a4[i]);
        v += dot(xv, b4[i]);
    }
    u = simd_sum(u) + bias[r];
    v = simd_sum(v);
    if (!l) {
        y[2 * r] = exp(a[r] * (max(u, 0.f) + log(1.f + exp(-abs(u)))));
        y[2 * r + 1] = logistic(v);
    }
}

// 6-in-1 fused SSM kernel: conv1d + SiLU + L2-norm(Q,K) + delta recurrence + RMS norm + SwiGLU!
// Dispatch `heads` threadgroups of 256 threads (8 SIMD groups); zero DRAM roundtrip for Q, K, V, or delta output.
kernel void ssm_step(constant Step &s [[buffer(0)]],
                     IN(1, x), IN(2, cw), OUT(3, h), IN(4, p),
                     OUT(5, state), IN(6, wnorm), OUT(7, gate),
                     uint head [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]],
                     uint l [[thread_index_in_simdgroup]]) {
    uint inner = s.width;
    threadgroup float sh_q[128], sh_k[128], sh_v[128], outs[128];
    threadgroup float sh_sq[8];

    // Stage 1: conv1d + SiLU for Q, K, V in parallel across all 256 threads (0..127 -> Q+V, 128..255 -> K).
    if (tid < 128) {
        uint cq = head * 128 + tid;
        float4 aq = ((device float4 *)h)[cq];
        aq = float4(aq.yzw, x[cq]);
        ((device float4 *)h)[cq] = aq;
        float vq = dot(aq, ((device const float4 *)cw)[cq]);
        vq *= logistic(vq);
        sh_q[tid] = vq;
        float sq_q = simd_sum(vq * vq);
        if (l == 0) sh_sq[sg] = sq_q;

        uint cv = 2 * inner + cq;
        float4 av = ((device float4 *)h)[cv];
        av = float4(av.yzw, x[cv]);
        ((device float4 *)h)[cv] = av;
        float vv = dot(av, ((device const float4 *)cw)[cv]);
        sh_v[tid] = vv * logistic(vv);
    } else {
        uint cl = tid - 128;
        uint ck = inner + head * 128 + cl;
        float4 ak = ((device float4 *)h)[ck];
        ak = float4(ak.yzw, x[ck]);
        ((device float4 *)h)[ck] = ak;
        float vk = dot(ak, ((device const float4 *)cw)[ck]);
        vk *= logistic(vk);
        sh_k[cl] = vk;
        float sq_k = simd_sum(vk * vk);
        if (l == 0) sh_sq[sg] = sq_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: L2-normalize Q (with 1/sqrt(128)) and K in threadgroup memory.
    if (tid < 128) {
        float tot_q = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3];
        sh_q[tid] *= rsqrt(tot_q + 1e-6f) * rsqrt(128.f);
    } else {
        float tot_k = sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
        sh_k[tid - 128] *= rsqrt(tot_k + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: Delta state update across all 8 SIMD groups reading Q, K, V from threadgroup memory.
    float4 q = *(threadgroup float4 *)(sh_q + l * 4);
    float4 k = *(threadgroup float4 *)(sh_k + l * 4);
    float decay = p[2 * head];
    float beta = p[2 * head + 1];

    for (uint col = sg; col < 128; col += nsg) {
        uint row = head * 128 + col;
        device float4 *ptr = (device float4 *)(state + size_t(128) * row) + l;
        float4 v = (*ptr) * decay;
        float err = sh_v[col] - simd_sum(dot(v, k));
        v = fma(k, beta * err, v);
        *ptr = v;
        float z = simd_sum(dot(v, q));
        if (l == 0) outs[col] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 4: Per-head 128-dim RMS norm + SwiGLU directly into gate buffer.
    if (sg == 0) {
        float4 o = *(threadgroup float4 *)(outs + l * 4);
        float inv = rsqrt(simd_sum(dot(o, o)) / 128.f + 1e-6f);
        float4 wn = *(device const float4 *)(wnorm + l * 4);
        device float4 *gp = (device float4 *)(gate + head * 128 + l * 4);
        float4 g = *gp;
        *gp = (g / (1.f + exp(-g))) * (o * wn * inv);
    }
}

// --- Full attention kernels (RoPE + zero-barrier 1-SIMD Flash-Decoding short & split-K) ---

kernel void rope_step(ARGS, IN(1, x), IN(2, w), IN(3, freq), OUT(4, y)) {
    uint base = r * (s.param ? 512 : 256);
    size_t dest = size_t(r) * 256 + (s.param ? 0 : size_t(s.pos) * s.stride);
    device const float4 *x4 = (device const float4 *)(x + base);
    float a = dot(x4[l], x4[l]) + dot(x4[l + 32], x4[l + 32]);
    float f = rsqrt(simd_sum(a) / 256.f + 1e-6f);
    float u = x[base + l] * w[l] * f;
    float v = x[base + l + 32] * w[l + 32] * f;
    float angle = freq[l] * float(s.pos);
    float cs, sn = sincos(angle, cs);
    y[dest + l] = u * cs - v * sn;
    y[dest + l + 32] = u * sn + v * cs;
    for (uint i = l + 64; i < 256; i += 32) y[dest + i] = x[base + i] * w[i] * f;
}

// Zero-barrier 1-SIMD-per-head Flash-Decoding (pos < 32): 8 TGs x 32 threads, 8 dims/lane!
kernel void flash_attend(ARGS, IN(1, q), IN(2, k), IN(3, v), IN(4, g), OUT(5, y)) {
    uint h = r;
    uint j4 = l * 2;
    uint kv_base = (h / s.param) * 64 + j4;
    uint stride4 = s.stride >> 2;
    device const float4 *q4 = (device const float4 *)(q + h * 256);
    float4 q0 = q4[j4] * 0.0625f;
    float4 q1 = q4[j4 + 1] * 0.0625f;
    device const float4 *k4 = (device const float4 *)k;
    device const float4 *v4 = (device const float4 *)v;
    float m = -INFINITY, denom = 0.f;
    float4 acc0 = 0.f, acc1 = 0.f;
    uint n = s.pos + 1;
    for (uint t = 0; t < n; ++t) {
        size_t o = size_t(t) * stride4 + kv_base;
        float score = simd_sum(dot(q0, k4[o]) + dot(q1, k4[o + 1]));
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta = exp(score - m_new);
        denom = denom * alpha + beta;
        acc0 = fma(beta, v4[o], acc0 * alpha);
        acc1 = fma(beta, v4[o + 1], acc1 * alpha);
        m = m_new;
    }
    float inv = 1.f / denom;
    device const float4 *g4 = (device const float4 *)(g + h * 512 + 256);
    device float4 *y4 = (device float4 *)(y + h * 256);
    y4[j4] = (acc0 * inv) * (1.f / (1.f + exp(-g4[j4])));
    y4[j4 + 1] = (acc1 * inv) * (1.f / (1.f + exp(-g4[j4 + 1])));
}

// Zero-barrier 1-SIMD Split-K Flash-Decoding (pos >= 32): 8*h TGs x 32 threads.
static constant uint FLASH_SPLITS = 8;

kernel void flash_attend_split(ARGS, IN(1, q), IN(2, k), IN(3, v), OUT(4, part_o), OUT(5, part_ml)) {
    uint h = r / FLASH_SPLITS, sp = r % FLASH_SPLITS;
    uint n = s.pos + 1;
    uint chunk = (n + FLASH_SPLITS - 1) / FLASH_SPLITS;
    uint t0 = sp * chunk;
    uint t1 = min(t0 + chunk, n);
    uint j4 = l * 2;
    uint kv_base = (h / s.param) * 64 + j4;
    uint stride4 = s.stride >> 2;
    device const float4 *q4 = (device const float4 *)(q + h * 256);
    float4 q0 = q4[j4] * 0.0625f;
    float4 q1 = q4[j4 + 1] * 0.0625f;
    device const float4 *k4 = (device const float4 *)k;
    device const float4 *v4 = (device const float4 *)v;
    float m = -INFINITY, denom = 0.f;
    float4 acc0 = 0.f, acc1 = 0.f;
    for (uint t = t0; t < t1; ++t) {
        size_t o = size_t(t) * stride4 + kv_base;
        float score = simd_sum(dot(q0, k4[o]) + dot(q1, k4[o + 1]));
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta = exp(score - m_new);
        denom = denom * alpha + beta;
        acc0 = fma(beta, v4[o], acc0 * alpha);
        acc1 = fma(beta, v4[o + 1], acc1 * alpha);
        m = m_new;
    }
    device float4 *po4 = (device float4 *)(part_o + r * 256);
    po4[j4] = acc0;
    po4[j4 + 1] = acc1;
    if (l == 0) {
        part_ml[r * 2 + 0] = m;
        part_ml[r * 2 + 1] = denom;
    }
}

kernel void flash_attend_merge(ARGS, IN(1, part_o), IN(2, part_ml), IN(3, g), OUT(4, y)) {
    uint h = r;
    uint base = h * FLASH_SPLITS;
    uint j4 = l * 2;
    float m_max = -INFINITY;
    #pragma unroll
    for (uint sp = 0; sp < FLASH_SPLITS; ++sp) {
        m_max = max(m_max, part_ml[(base + sp) * 2 + 0]);
    }
    float4 acc0 = 0.f, acc1 = 0.f;
    float denom = 0.f;
    #pragma unroll
    for (uint sp = 0; sp < FLASH_SPLITS; ++sp) {
        float m = part_ml[(base + sp) * 2 + 0];
        float d = part_ml[(base + sp) * 2 + 1];
        if (d > 0.f) {
            float w = exp(m - m_max);
            denom = fma(w, d, denom);
            device const float4 *po4 = (device const float4 *)(part_o + (base + sp) * 256);
            acc0 = fma(w, po4[j4], acc0);
            acc1 = fma(w, po4[j4 + 1], acc1);
        }
    }
    float inv = 1.f / denom;
    device const float4 *g4 = (device const float4 *)(g + h * 512 + 256);
    device float4 *y4 = (device float4 *)(y + h * 256);
    y4[j4] = (acc0 * inv) * (1.f / (1.f + exp(-g4[j4])));
    y4[j4 + 1] = (acc1 * inv) * (1.f / (1.f + exp(-g4[j4 + 1])));
}
