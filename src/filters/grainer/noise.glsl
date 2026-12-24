// The grain of one sample of the grain layer, as its difference from neutral grey. In
// the scale of the clip, whole numbers for whole samples.
//
// GAUSS, PERLIN, SIMPLEX and FBM are vs-noise's, bit for bit: the table has the noise it
// draws, the permutations it shuffles, and the coordinates divided by the size. What is
// left are sums and products, which round the same everywhere if they are `precise`.
// POISSON has its distribution, from an alias table. PLACEBO is libplacebo's.
// grainer.comp names the projects and their licences.

const int SOURCE = -2; // no grain: the clip itself
const int GAUSS = 0, PERLIN = 1, SIMPLEX = 2, FBM = 3, POISSON = 4, PLACEBO = 5;

#include "../deband/random.glsl"

float table_float(int i) {
    return uintBitsToFloat(table[i]);
}

// a / b, correctly rounded. A plain division may be off in its last bits. The remainder
// is exact, as the products of the halves are.
float quotient(float a, float b) {
    precise const float q = a * (1.0 / b);
    const float high = uintBitsToFloat(floatBitsToUint(q) & 0xFFFFF000u);
    const float b_high = uintBitsToFloat(floatBitsToUint(b) & 0xFFFFF000u);
    precise const float low = q - high, b_low = b - b_high;
    precise const float rest =
        (((a - high * b_high) - high * b_low) - low * b_high) - low * b_low;
    precise const float exact = q + rest * (1.0 / b);
    return exact;
}

// To the nearest, halves away from zero, as C does.
int nearest(float v) {
    const float whole = trunc(v);
    return int(whole) + (abs(v - whole) >= 0.5 ? (v < 0.0 ? -1 : 1) : 0);
}

int permuted(int start, int i) {
    return int(table[start + ((i & 255) >> 2)] >> (8 * (i & 3)) & 255u);
}

// One of the eight directions x, -x, y, -y, x + y, y - x, x - y and -x - y. The bits of
// each number say for which of them the sample counts and where it is negative.
float gradient(int hash, float x, float y) {
    const uint h = uint(hash) & 7u;
    const uint a = floatBitsToUint((0xF3u >> h & 1u) != 0 ? x : 0.0) ^ (0xA2u >> h & 1u) << 31;
    const uint b = floatBitsToUint((0xFCu >> h & 1u) != 0 ? y : 0.0) ^ (0xC8u >> h & 1u) << 31;
    precise const float v = uintBitsToFloat(a) + uintBitsToFloat(b);
    return v;
}

float mixed(float a, float b, float t) {
    precise const float v = a + t * (b - a);
    return v;
}

float faded(float t) {
    precise const float v = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    return v;
}

float perlin(float x, float y, int p) {
    const int ix = int(x), iy = int(y);
    precise const float fx = x - float(ix), fy = y - float(iy);
    precise const float gx = fx - 1.0, gy = fy - 1.0;
    const float u = faded(fx);
    const int above = ix + permuted(p, iy), below = ix + permuted(p, iy + 1);
    return mixed(mixed(gradient(permuted(p, above), fx, fy),
                       gradient(permuted(p, above + 1), gx, fy), u),
                 mixed(gradient(permuted(p, below), fx, gy),
                       gradient(permuted(p, below + 1), gx, gy), u),
                 faded(fy));
}

float corner(int hash, float x, float y) {
    precise const float inside = 0.5 - x * x - y * y;
    precise float t = max(inside, 0.0);
    t *= t;
    precise const float v = t * t * gradient(hash, x, y);
    return v;
}

float simplex(float x, float y, int p) {
    const float F = 0.366025403, G = 0.211324865;
    precise const float s = (x + y) * F, xs = x + s, ys = y + s;
    const int i = int(xs), j = int(ys);
    precise const float t = float(i + j) * G;
    precise const float x0 = x - (float(i) - t), y0 = y - (float(j) - t);
    const int right = x0 > y0 ? 1 : 0;
    precise const float x1 = x0 - float(right) + G, y1 = y0 - float(1 - right) + G;
    precise const float x2 = x0 - 1.0 + 2.0 * G, y2 = y0 - 1.0 + 2.0 * G;
    precise const float sum =
        corner(permuted(p, i + permuted(p, j)), x0, y0) +
        corner(permuted(p, i + right + permuted(p, j + 1 - right)), x1, y1) +
        corner(permuted(p, i + 1 + permuted(p, j + 1)), x2, y2);
    precise const float v = 45.23065 * sum;
    return v;
}

float fbm(float x, float y, int p) {
    precise float sum = 0.0;
    float size = 1.0, share = 1.0;
    [[unroll]] for (int octave = 0; octave < 5; ++octave) {
        sum += share * simplex(x * size, y * size, p);
        size *= 2.0;
        share *= 0.5;
    }
    return quotient(sum, 1.9375);
}

#if defined(WHOLE)
// What a sample can hold: vs-noise writes it on a clip of neutral grey.
int held(int v) {
    return clamp(v, -NEUTRAL, PEAK - NEUTRAL);
}
#endif

// `frame` counts from the first one that `temporal` looks at.
NUM grain(ivec2 at, int frame) {
    const int turn = STATIC ? 0 : frame / EVERY;
    const int seed = turn % SEEDS;
    if (TYPE == GAUSS) {
        const int i = int(table[SEED_AT + seed]) + at.y * STRIDE + at.x;
#if defined(WHOLE)
        return held(WIDE ? bitfieldExtract(int(table[DATA_AT + (i >> 1)]), 16 * (i & 1), 16)
                         : bitfieldExtract(int(table[DATA_AT + (i >> 2)]), 8 * (i & 3), 8)
                               << (BITS - 8));
#else
        return table_float(DATA_AT + i);
#endif
    }
    if (TYPE == POISSON) {
        // One of COUNT columns, all as likely, and its own value or its alias's.
        uint column, rest;
        umulExtended(pcg3d(uvec3(at, turn) + uvec3(KEY_X, KEY_Y, KEY_Z)).x, uint(COUNT), column,
                     rest);
        const int i = DATA_AT + 3 * int(column);
        const uint v = table[rest < table[i] ? i + 1 : i + 2];
#if defined(WHOLE)
        return int(v);
#else
        return uintBitsToFloat(v);
#endif
    }
    if (TYPE == PLACEBO) {
        // The first numbers go to a round of debanding, which a flat picture does not change.
        uvec3 state = uvec3(at, uint(turn * PLANES + RANK) & 0xFFu);
        sh_rand(state);
        const float r = sh_rand(state).x - 0.5;
#if defined(WHOLE)
        const float v = clamp(fma(STRENGTH, r, float(NEUTRAL) / float(PEAK)), 0.0, 1.0);
        return int(roundEven(v * float(PEAK))) - NEUTRAL;
#else
        return STRENGTH * r;
#endif
    }
    if (TYPE == PERLIN || TYPE == SIMPLEX || TYPE == FBM) {
        const float x = table_float(X_AT + at.x), y = table_float(Y_AT + at.y);
        const int p = SEED_AT + 64 * seed;
        precise const float v =
            (TYPE == PERLIN ? perlin(x, y, p) : TYPE == SIMPLEX ? simplex(x, y, p) : fbm(x, y, p)) *
            STRENGTH;
#if defined(WHOLE)
        return held(bitfieldExtract(nearest(v), 0, BITS == 8 ? 8 : 16));
#else
        return v;
#endif
    }
    return NUM(0);
}
