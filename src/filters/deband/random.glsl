// libplacebo's sh_prng: pcg3d, then the top bits scaled to [0, 1).
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// A float constant, not a double expression: `vec3 * double` would compile to
// an fp64 multiply this plugin must not require.
const float INV_U32 = 1.0 / 4294967296.0;

vec3 sh_rand(inout uvec3 s) {
    s = pcg3d(s);
    return vec3(s) * INV_U32;
}
