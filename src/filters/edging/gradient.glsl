// EdgeMasks' Prewitt and Sobel in a tile, for EdgeCleaner, whose kernel has the licence,
// and for AWarpSharp. Goes after tile.glsl. The includer defines BITS, and WHOLE and
// ROUNDED for whole numbers.

// EdgeMasks' length of a gradient. Its CPU code does not round the second square, and up
// to 13 bits adds whole numbers. (Below 13 the sums that count fit in a float anyway.)
// A GPU's root may be the float beside the right one: `high` has 12 bits of it, so
// its square and what that leaves of the sum are exact. A float needs that only for
// a limit it can fall on.
float gradient(float x, float y, const bool limit) {
    precise float sum = fma(y, y, x * x);
#if defined(WHOLE)
    if (BITS == 13) {
        sum = float(int(x) * int(x) + int(y) * int(y));
    }
#endif
    precise float root = sqrt(sum);
#if defined(WHOLE)
    if (BITS <= 10) {
        return ROUNDED(root);
    }
#else
    if (!limit) {
        return root;
    }
#endif
    const float high = uintBitsToFloat(floatBitsToUint(root) & 0xFFFFF000);
    precise const float rest = sum - high * high;
    root = high + rest / max(root + high, 1e-30);
#if defined(WHOLE)
    root = floor(root + 0.5);
#endif
    return root;
}

// The three samples of a row across, all rows of the tile, for the gradients.
struct Rows {
    float left[ROWS], own[ROWS], right[ROWS];
};

void load_rows(inout Rows r, int i, ivec2 sides) {
    const PAIR left = across(i, sides.x), right = across(i, sides.y);
    r.left[i] = left.x;
    r.left[i + 1] = left.y;
    r.right[i] = right.x;
    r.right[i + 1] = right.y;
}

#define PICK(v, i, up) (up ? v[i + 1] : v[i - 1])

// The gradients of Prewitt (x, y) and Sobel (z, w) at row `i` of the tile, summed in
// EdgeMasks' order: floats that were 8 bits once fall exactly on LOW and HIGH.
vec4 slopes(Rows r, int i, bool first, bool last) {
    precise const float a = PICK(r.left, i, first) - PICK(r.right, i, !last);
    precise const float b = PICK(r.right, i, first) - PICK(r.left, i, !last);
    precise const float h = r.left[i] - r.right[i];
    precise const float v = PICK(r.own, i, first) - PICK(r.own, i, !last);
    precise const vec2 sum = vec2(a - b, a + b);
    precise const vec4 g = vec4(sum + vec2(h, v), sum + 2.0 * vec2(h, v));
    return g;
}
