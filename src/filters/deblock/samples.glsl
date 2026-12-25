// The samples of Deblock, DeblockQED and DCTFilter: eight neighbours in a row are read and
// written at once, as single samples cost several times as much. Strides are multiples of
// 32 bytes, so eight are aligned, and they fit in the line where the picture ends inside a
// block.

#if defined(IO_U8) || defined(IO_U16)
#define WHOLE // numbers
#endif

#if defined(IO_F32)
#define PAIR   vec2 // two neighbours in a row
#define EIGHT  mat4x2
#define STORED EIGHT
#else
#define PAIR  uint
#define EIGHT uvec4
#if defined(IO_U8)
#define STORED uvec2
#else
#define STORED EIGHT
#endif
#endif

layout(std430, binding = 0) restrict readonly buffer SrcBuf { STORED src[]; };
layout(std430, binding = 1) restrict writeonly buffer DstBuf { STORED dst[]; };

#if defined(IO_U8)
EIGHT eight_at(int i) {
    const uvec4 two = uvec4(src[i] & 0xFFFFu, src[i] >> 16).xzyw;
    return (two | two << 8) & 0x00FF00FFu;
}
PAIR pair_at(int row, int x) { return eight_at((row + x) >> 3)[x >> 1 & 3]; }
void store_eight(int i, EIGHT v) {
    const uvec4 two = (v | v >> 8) & 0xFFFFu;
    dst[i] = two.xz | two.yw << 16;
}
#else
EIGHT eight_at(int i) { return src[i]; }
PAIR pair_at(int row, int x) { return src[(row + x) >> 3][x >> 1 & 3]; }
void store_eight(int i, EIGHT v) { dst[i] = v; }
#endif

// Whole samples stay whole numbers in a float, which is exact and no slower than
// integers. From 2^23 on a float counts in ones, so an addition rounds and its low
// bits are the integer: conversions are slow on NVIDIA.
#if defined(WHOLE)
uint pack(vec2 v) {
    precise const vec2 r = v + 12582912.0;
    const uvec2 bits = floatBitsToUint(r);
    return bits.x & 0xFFFFu | bits.y << 16;
}
vec2 unpack(uint w) {
    precise const vec2 v = uintBitsToFloat(uvec2(w & 0xFFFFu, w >> 16) | 0x4B000000u) - 8388608.0;
    return v;
}
vec2 unpack_signed(uint w) {
    const ivec2 i = ivec2(bitfieldExtract(int(w), 0, 16), int(w) >> 16);
    precise const vec2 v = intBitsToFloat(i + 0x4B400000) - 12582912.0;
    return v;
}
float whole(float v) {
    precise const float r = (v + 12582912.0) - 12582912.0;
    return r;
}
#elif defined(IO_F16)
uint pack(vec2 v) {
    // To the nearest half, ties to even: some drivers truncate.
    const uvec2 u = floatBitsToUint(v);
    return packHalf2x16(uintBitsToFloat((u + 0xFFFu + (u >> 13 & 1u)) & ~0x1FFFu));
}
vec2 unpack(uint w) { return unpackHalf2x16(w); }
#define unpack_signed unpack
#else
vec2 pack(vec2 v) { return v; }
vec2 unpack(vec2 v) { return v; }
#define unpack_signed unpack
#endif
