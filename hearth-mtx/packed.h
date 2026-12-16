// One lane reads one value in each 32-element group. Shared by C++ and Metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define BYTES device const uchar *
inline float scale16(BYTES p) { return float(as_type<half>(ushort(p[0] | (p[1] << 8)))); }
#else
#include <cstdint>
#include <cstring>
#define BYTES const uint8_t *
inline float scale16(BYTES p) {
    _Float16 value;
    std::memcpy(&value, p, 2);
    return float(value);
}
#endif

template<int K>
inline float weight(BYTES p, int g, int j) {
    if (K == 1) return scale16(p + 2*j);
    if (K == 30) {
        unsigned bits = (unsigned(p[2*j]) << 16) | (unsigned(p[2*j+1]) << 24);
#ifdef __METAL_VERSION__
        return as_type<float>(bits);
#else
        float result;
        std::memcpy(&result, &bits, 4);
        return result;
#endif
    }
    if (K == 8) return scale16(p) * (int(p[j + 2] ^ 128) - 128);
    if (K == 10 || K == 11) {
        int group = 2*g + j/16;
        int packed = p[(K == 10 ? 16 : 32) + (g/4)*32 + j];
        int level = (packed >> (2*(g&3))) & 3;
        if (K == 10) {
            int f = p[group];
            return scale16(p+80)*(f&15)*level - scale16(p+82)*(f>>4);
        }
        int lo = (p[96 + (group&7)] >> ((group/8)*4)) & 15;
        int hi = (p[104 + (group&3)] >> ((group/4)*2)) & 3;
        if (!(p[j] & (1<<g))) level -= 4;
        return scale16(p+108)*((lo | (hi<<4))-32)*level;
    }
    if (K == 14) {
        int half_block = g >> 2;
        int low = p[half_block * 64 + (g & 1) * 32 + j];
        int high = p[128 + half_block * 32 + j];
        int level = ((low >> ((g & 2) * 2)) & 15) | (((high >> (2 * (g & 3))) & 3) << 4);
        int scale = int(p[192 + 2*g + j/16] ^ 128) - 128;
        return scale16(p + 208) * scale * (level - 32);
    }
    if (K == 12 || K == 13) {
        int a = p[4 + (g & 3)], b = p[8 + (g & 3)], c = p[12 + (g & 3)];
        int scale = g < 4 ? a & 63 : (c & 15) | ((a >> 6) << 4);
        int bias = g < 4 ? b & 63 : (c >> 4) | ((b >> 6) << 4);
        int q = p[(K == 12 ? 16 : 48) + (g/2)*32 + j];
        int level = (q >> (4 * (g & 1))) & 15;
        if (K == 13) level |= ((p[16+j] >> g) & 1) << 4;
        return scale16(p)*scale*level - scale16(p+2)*bias;
    }
    const int offset = (K == 3 || K == 7) ? 4 : 2;
    const bool five = K == 6 || K == 7;
    int q = p[offset + (five ? 4 : 0) + (j & 15)];
    int level = (q >> (4 * (j/16))) & 15;
    if (five) level |= ((p[offset + j/8] >> (j & 7)) & 1) << 4;
    if (offset == 4) return scale16(p)*level + scale16(p + 2);
    return scale16(p)*(level - (five ? 16 : 8));
}

#define MTX_FORMATS(F) F(1,64,1) F(30,64,1) F(2,18,1) F(3,20,1) F(6,22,1) F(7,24,1) F(8,34,1) F(10,84,8) F(11,110,8) F(12,144,8) F(13,176,8) F(14,210,8)
