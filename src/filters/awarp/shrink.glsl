// AWarp's resize.Bilinear of the luma's mask to the size of the chroma, which it
// takes to sit at the left: first down, then across, both rounded. Up and down it sits
// in the middle of its rows in a whole frame, but not in a field (PHASE). For a clip of
// 8 bits zimg rounds to 1/256, which only 4:1:0 needs, and then once, half to even.
//
// The whole entry point, for awarp.comp and EdgeCleaner. The includer defines LUMA(x, y)
// to read the mask of WIDTH x HEIGHT, SMALL(i) for the result, mirror, and what
// warp.glsl needs.
layout(local_size_x = 16, local_size_y = 8) in;

layout(push_constant) uniform Push {
    float PHASE; // from vsfeel_chroma_phase
};

void main() {
    const ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    const int width = WIDTH / SHRINK_H, height = HEIGHT / SHRINK_V;
    if (id.x >= width || id.y >= height) {
        return;
    }
    const ivec2 size = ivec2(SHRINK_H, SHRINK_V);
    const vec2 centre = vec2(id * size) + vec2(0.0, PHASE * float(SHRINK_V - 1));
    const ivec2 first = id * size - ivec2(SHRINK_H, SHRINK_V - 1);
    float across = 0.0;
    for (int i = 0; i <= 2 * SHRINK_H; ++i) {
        float down = 0.0;
        for (int j = 0; j < 3 * SHRINK_V - 2; ++j) {
            const int y = first.y + j;
            const float weight = max(1.0 - abs(float(y) - centre.y) / float(SHRINK_V), 0.0);
            down += weight * LUMA(mirror(first.x + i, WIDTH), mirror(y, HEIGHT));
        }
        down /= float(SHRINK_V);
        const float weight = max(1.0 - abs(float(first.x + i) - centre.x) / float(SHRINK_H), 0.0);
        across += weight * (BITS == 8 ? down : ROUNDED(down));
    }
    across /= float(SHRINK_H);
#if defined(WHOLE)
    across = BITS == 8 ? roundEven(floor(across * 256.0 + 0.5) / 256.0) : floor(across + 0.5);
#endif
    SMALL(id.y * width + id.x) = across;
}
