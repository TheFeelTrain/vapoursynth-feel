// The last pass of BasedAA, see basedaa.comp. bilateral_fast.comp includes this in
// place of its buffers: the clip it filters is made here, pixel by pixel, and the clip
// that gives its weights is the source. STRIDE is WIDTH.

layout(constant_id = 20) const int POSTFILTER = 1;

#ifndef SUPERSAMPLE
#define SUPERSAMPLE 1
#endif

layout(std430, binding = 0) restrict readonly buffer SrcBuf { IO_TYPE src[]; };
layout(std430, binding = 1) restrict writeonly buffer DstBuf { IO_TYPE dst[]; };
layout(std430, binding = 2) restrict readonly buffer PictureBuf { IO_TYPE pictures[]; };
layout(std430, binding = 3) restrict readonly buffer WordBuf { uint words[]; };
layout(std430, binding = 4) restrict readonly buffer MaskBuf { IO_TYPE mask[]; };

#include "../basedaa/push.glsl"
#include "../box/stored.glsl"

// The original stores a picture after every step.
float stored(float v) { return quantize(vec4(v)).x; }

shared uint changes;

float source_at(ivec2 p) { return TO_FLOAT(src[p.y * pc.src_stride + p.x]); }

float mask_at(ivec2 p) {
    const float v = TO_FLOAT(mask[pc.mask_base + p.y * pc.mask_stride + p.x]);
#if defined(IO_U16)
    return v;
#else
    // A given mask may go beyond 0 and 1, but the merge does not follow it there.
    return clamp(v, 0.0f, 1.0f);
#endif
}

float average(float a, float b) { return stored((a + b) * 0.5f); }

#if SUPERSAMPLE
// The words of both 2x columns of a pixel.
uvec2 turned_words(ivec2 p) {
    const int n = (2 * HEIGHT + 31) / 32, at = pc.found_h + p.x * n + (p.y >> 4);
    return uvec2(words[at], words[at + WIDTH * n]);
}

// Did EEDI3 change one of a pixel's four?
bool changed(ivec2 p) {
    const int n = (2 * WIDTH + 31) / 32, at = pc.found_v + p.y * n + (p.x >> 4);
    const uint v = words[at] | words[at + HEIGHT * n];
    const uvec2 h = turned_words(p);
    return (((v >> (2 * p.x & 31)) | ((h.x | h.y) >> (2 * p.y & 31))) & 3u) != 0u;
}

// What EEDI3 made of the pixel, without the error that enlarging and averaging makes.
float smoothed(ivec2 p) {
    const float here = source_at(p);
    if (!changed(p)) {
        return here;
    }
    const uvec2 h = turned_words(p);
    vec4 before, after;
    [[unroll]] for (int k = 0; k < 4; ++k) {
        const ivec2 at = 2 * p + ivec2(k >> 1, k & 1);
        before[k] = TO_FLOAT(pictures[pc.big_base + at.y * 2 * WIDTH + at.x]);
        const int turned = at.x * 2 * HEIGHT + at.y;
        if (((h[k >> 1] >> (at.y & 31)) & 1u) != 0u) {
            after[k] = TO_FLOAT(pictures[pc.out_base + turned]);
        } else {
            after[k] = average(TO_FLOAT(pictures[pc.turned_base + turned]), before[k]);
        }
    }
    // Box averages each column first.
    const float x = average(average(after.x, after.y), average(after.z, after.w));
    const float y = average(average(before.x, before.y), average(before.z, before.w));
    precise const float v = (here - y) + x;
    return stored(v);
}
#else
bool vertical_changed(ivec2 p) {
    const int n = (WIDTH + 31) / 32;
    const int at = pc.found_v + ((p.y & 1) * (HEIGHT / 2) + (p.y >> 1)) * n + (p.x >> 5);
    return ((words[at] >> (p.x & 31)) & 1u) != 0u;
}

bool horizontal_changed(ivec2 p) {
    const int n = (HEIGHT + 31) / 32;
    const int at = pc.found_h + ((p.x & 1) * (WIDTH / 2) + (p.x >> 1)) * n + (p.y >> 5);
    return ((words[at] >> (p.y & 31)) & 1u) != 0u;
}

bool changed(ivec2 p) { return vertical_changed(p) || horizontal_changed(p); }

// What EEDI3 made of the pixel; there is no enlarged picture to average down.
float smoothed(ivec2 p) {
    const float here = source_at(p);
    if (!changed(p)) {
        return here;
    }
    if (horizontal_changed(p)) {
        return TO_FLOAT(pictures[pc.out_base + p.x * HEIGHT + p.y]);
    }
    return average(TO_FLOAT(pictures[pc.turned_base + p.x * HEIGHT + p.y]), here);
}
#endif

float src_at(int i) { return smoothed(ivec2(i % WIDTH, i / WIDTH)); }
float ref_at(int i) { return source_at(ivec2(i % WIDTH, i / WIDTH)); }

// `v` is the pixel after the bilateral filter.
void store_pixel(ivec2 p, float v) {
    const float here = source_at(p), much = mask_at(p);
    float result = here;
    if (much != 0.0f && changed(p)) {
        const float aa = smoothed(p);
        result = aa;
        if (POSTFILTER == 1) {
            result = max(min(aa, here), min(max(aa, here), stored(v)));
        }
#if defined(IO_U16)
        const uint m = uint(much);
        result = float((uint(here) * (65535u - m) + uint(result) * m + 32767u) / 65535u);
#else
        result = here + (result - here) * much;
#endif
    }
#if defined(IO_U16)
    dst[p.y * pc.dst_stride + p.x] = uint16_t(uint(result));
#else
    dst[p.y * pc.dst_stride + p.x] = IO_TYPE(result);
#endif
}

void store_value(int i, float v) { store_pixel(ivec2(i % WIDTH, i / WIDTH), v); }

// Most groups have nothing that changed and copy the source.
bool done_without(ivec2 first, int cols, int step_) {
    if (POSTFILTER == 1) {
        if (gl_LocalInvocationIndex == 0) {
            changes = 0u;
        }
        barrier();
        bool some = false;
        for (int c = 0; c < cols; ++c) {
            const ivec2 p = first + ivec2(c * step_, 0);
            if (p.x < WIDTH && p.y < HEIGHT) {
                some = some || (mask_at(p) != 0.0f && changed(p));
            }
        }
        if (some) {
            atomicOr(changes, 1u);
        }
        barrier();
        if (changes != 0u) {
            return false;
        }
    }
    for (int c = 0; c < cols; ++c) {
        const ivec2 p = first + ivec2(c * step_, 0);
        if (p.x < WIDTH && p.y < HEIGHT) {
            store_pixel(p, 0.0f);
        }
    }
    return true;
}
