// 3x3 windows of a tile, for Repair and its like. Goes after tile.glsl and
// repair_modes.glsl.

// Which of two rows are the frame's first and last.
struct Border {
    bvec2 top, bottom;
};

Border border(int y, const bool inner) {
    Border b = Border(bvec2(false), bvec2(false));
    if (!inner) {
        b.top = bvec2(turns(y, -1, HEIGHT), turns(y + 1, -1, HEIGHT));
        b.bottom = bvec2(turns(y, 1, HEIGHT), turns(y + 1, 1, HEIGHT));
    }
    return b;
}

Window window(float own[ROWS], int i, ivec2 sides, Border at) {
    Window w;
    [[unroll]] for (int k = 0; k < 3; ++k) {
        PAIR a = PAIR(own[i - 2], own[i - 1]), b = PAIR(own[i], own[i + 1]);
        PAIR c = PAIR(own[i + 2], own[i + 3]);
        if (k != 1) {
            const int dx = k == 0 ? sides.x : sides.y;
            a = across(i - 2, dx);
            b = across(i, dx);
            c = across(i + 2, dx);
        }
        a = PAIR(a.y, b.x);
        c = PAIR(b.y, c.x);
        w.above[k] = mix(a, c, at.top);
        w.here[k] = b;
        w.below[k] = mix(c, a, at.bottom);
    }
    return w;
}
