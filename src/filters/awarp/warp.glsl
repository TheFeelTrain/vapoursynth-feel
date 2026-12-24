// AWarp's arithmetic, for awarp.comp, which has its licence, and for EdgeCleaner. The
// includer defines PAIR (a sample and the one below it), WHOLE for whole numbers, and
// ROUNDED and NUMBER for what a step stores and the frame holds. WIDTH and HEIGHT are
// the plane's, and `src` has ZOOM samples a row and column for each of its samples.

// How far a sample comes from, in 1/128 pixel, by the slope of the mask. A float's is
// cut to a code of 8 bits.
PAIR warp_shift(PAIR slope, float depth) {
#if !defined(WHOLE)
    precise const PAIR code = slope * 255.0 + 0.5;
    slope = trunc(code);
#endif
    return floor(slope * depth);
}

// Keeps a shift down inside the frame. The last row takes a bit of the one above it.
PAIR warp_limit(PAIR shift, PAIR rows) {
    return clamp(shift, -128.0 * rows, 128.0 * (float(HEIGHT) - rows) - 129.0);
}

// From a to b, `f` in 1/128. For floats in AWarp's order, bit for bit: a mode of
// Repair that looks for the nearest sample can have a tie.
PAIR between(PAIR a, PAIR b, PAIR f) {
#if defined(WHOLE)
    return ROUNDED(a + f / 128.0 * (b - a));
#else
    precise const PAIR v = (a * (128.0 - f) + b * f) / 128.0;
    return v;
#endif
}

// The samples that the shifts `h` and `v` lead to, for the one at `at` and the one below.
PAIR warp_read(ivec2 at, PAIR h, PAIR v) {
    const int unit = ZOOM == 1 ? 7 : 5; // log2 of a source sample in 1/128 pixel
    const ivec2 dx = ivec2(h) >> unit, dy = ivec2(v) >> unit;
    PAIR fh = PAIR((ivec2(h) << (7 - unit)) & 127);
    const PAIR fv = PAIR((ivec2(v) << (7 - unit)) & 127);
    const int last = (WIDTH - 1) * ZOOM;
    PAIR a, b, c, d; // across: a to b and c to d, then down
    [[unroll]] for (int k = 0; k < 2; ++k) {
        // The clamps keep every read inside the frame, whatever the shift.
        const int x = at.x * ZOOM + dx[k];
        if (x < 0 || x >= last) fh[k] = 0.0;
        const int from = clamp(x, 0, last), to = min(from + 1, last);
        const int row = clamp((at.y + k) * ZOOM + dy[k], 0, HEIGHT * ZOOM - 2) * SRC_STRIDE;
        a[k] = NUMBER(src[row + from]);
        b[k] = NUMBER(src[row + to]);
        c[k] = NUMBER(src[row + SRC_STRIDE + from]);
        d[k] = NUMBER(src[row + SRC_STRIDE + to]);
    }
    return between(between(a, b, fh), between(c, d, fh), fv);
}
