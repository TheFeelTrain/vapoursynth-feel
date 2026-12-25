// Deblock's filter for the edge between two 4x4 blocks, for deblock.comp, which has its
// licence, and deblock_strips.comp. Goes after samples.glsl. The includer defines STEP, the
// 8 bit step, and PEAK, the highest whole sample.

layout(push_constant) uniform PushConstants {
    int width, height; // with FIELD the doubled one
    int src_stride, dst_stride;
    int edge_width, edge_height; // edges beyond these stay as they are
} pc;

struct Strength {
    float alpha, beta, limit;
};

// NVIDIA's drivers from 595 on merge the two additions of whole() into the next one
// if that is not precise. A step of 1536 then counts as 1535.9, below the threshold.
bool near(float a, float b, float most) {
    precise const float d = a - b;
    return abs(d) < most;
}

bool blocky(bool on, float p1, float p0, float q0, float q1, Strength s) {
    return on && near(p0, q0, s.alpha) && near(p1, p0, s.beta) && near(q0, q1, s.beta);
}

// The new q1, or with the sides swapped the new p1. Neither needs the other p2.
float outer(bool on, float p0, float q0, float q1, float q2, Strength s) {
    const float l = on && near(q2, q0, s.beta) ? s.limit : 0.0;
#if defined(WHOLE)
    // floor((q2 + floor((p0 + q0 + 1) / 2)) / 2 - q1): one floor does for both,
    // and it is a rounding of 3/8 less.
    precise const float d = q2 * 0.5 - q1 + (p0 + q0) * 0.25 - 0.125;
    return whole(q1 + clamp(d, -l, l));
#else
    precise const float d = (q2 + (p0 + q0) * 0.5 - q1 * 2.0) * 0.5;
    return q1 + clamp(d, -l, l);
#endif
}

float new_q1(bool on, float p1, float p0, float q0, float q1, float q2, Strength s) {
    return outer(blocky(on, p1, p0, q0, q1, s), p0, q0, q1, q2, s);
}

void edge(bool on, float p2, inout float p1, inout float p0, inout float q0, inout float q1, float q2, Strength s) {
    const bool m = blocky(on, p1, p0, q0, q1, s);
    const float a = outer(m, q0, p0, p1, p2, s);
    const float b = outer(m, p0, q0, q1, q2, s);
    precise const float most = s.limit + (near(p2, p0, s.beta) ? STEP : 0.0) + (near(q2, q0, s.beta) ? STEP : 0.0);
    const float c = m ? most : 0.0;
#if defined(WHOLE)
    // floor(((q0 - p0) * 4 + p1 - q1 + 4) / 8), a rounding of 7/16 less.
    precise const float d = (q0 - p0) * 0.5 + (p1 - q1) * 0.125 + 0.0625;
    const float change = whole(clamp(d, -c, c));
    precise const float up = p0 + change, down = q0 - change;
    p0 = clamp(up, 0.0, PEAK);
    q0 = clamp(down, 0.0, PEAK);
#else
    precise const float d = ((q0 - p0) * 4.0 + p1 - q1) * 0.125;
    const float change = clamp(d, -c, c);
    p0 += change;
    q0 -= change;
#endif
    p1 = a;
    q1 = b;
}

int mirror(int i, int n) {
    return clamp(i < n ? i : 2 * n - 1 - i, 0, n - 1);
}
