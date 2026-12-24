// What the reference stores between the axes and at the end. Integers round half
// away from zero, which is not the round-to-nearest-even the other filters use.
#if defined(IO_U16)
#define STORED(v) uint16_t(uint(v))
vec4 quantize(vec4 v) {
    return clamp(floor(v + 0.5f), 0.0f, 65535.0f);
}
#elif defined(IO_F16)
#define STORED(v) float16_t(v)
// Rounds to the nearest half, ties to even. Drivers may drop a conversion to
// half and back, so this drops the 13 extra mantissa bits by hand; below the
// smallest normal half the step is fixed.
vec4 quantize(vec4 v) {
    const uvec4 u = floatBitsToUint(v);
    return mix(uintBitsToFloat((u + 0xfffu + ((u >> 13) & 1u)) & ~0x1fffu),
               roundEven(v * 16777216.0f) / 16777216.0f,
               lessThan(abs(v), vec4(6.103515625e-5f)));
}
#else
#define STORED(v) (v)
vec4 quantize(vec4 v) {
    return v;
}
#endif
