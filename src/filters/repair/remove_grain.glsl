// The modes of zsmooth's RemoveGrain, ported from its src/remove_grain.zig. repair.comp has
// the licence, and its main does modes 1 to 4. Goes after repair_modes.glsl.
//
//   5-9, 18      the sample clamped to the opposite pair that costs least, with the costs
//                of Repair's modes 5-9 and 18.
//   10           the nearest of the eight neighbours.
//   11, 12, 19, 20  averages.
//   13-16        every other row from the rows around it, along the pair that is closest:
//                its average, or a wider average clamped to it.
//   17, 21, 22   clamped to what the pairs have in common, or to their averages.
//   23, 24       moved towards the pairs, by no more than their ranges.

#if defined(INTEGERS)
#define WIDE uvec2
PAIR mean(WIDE sum, uint count) {
    return PAIR((sum + count / 2u) / count);
}
#else
#define WIDE vec2
PAIR mean(WIDE sum, uint count) {
    return ROUND(sum / float(count));
}
#endif

// How far `c` is beyond the pair on one side, if the pair's range allows it.
PAIR beyond(PAIR change, PAIR range) {
#if defined(INTEGERS)
    return min(change, MODE == 23 ? range : range - min(change, range));
#else
    return min(change, MODE == 23 ? range : ROUND(range - change));
#endif
}

// `a` and `b` are the opposite pairs as in pair_bounds, `c` is the sample itself.
PAIR remove_grain(PAIR a[4], PAIR b[4], PAIR c) {
    PAIR best = MOST, least = c, most = c;
    if (MODE == 10) {
        try_sample(a[3], c, best, least);
        try_sample(b[3], c, best, least);
        try_sample(a[0], c, best, least);
        try_sample(a[1], c, best, least);
        try_sample(a[2], c, best, least);
        try_sample(b[1], c, best, least);
        try_sample(b[0], c, best, least);
        try_sample(b[2], c, best, least);
        return least;
    }
    const WIDE corners = WIDE(a[0]) + WIDE(a[1]) + WIDE(b[1]) + WIDE(b[0]);
    const WIDE middles = WIDE(a[2]) + WIDE(b[2]), sides = WIDE(a[3]) + WIDE(b[3]);
    if (MODE == 11 || MODE == 12) {
        return mean(4 * WIDE(c) + 2 * (middles + sides) + corners, 16);
    }
    if (MODE == 19) return mean(corners + middles + sides, 8);
    if (MODE == 20) return mean(corners + middles + sides + WIDE(c), 9);
    if (MODE >= 13 && MODE <= 16) {
        [[unroll]] for (int j = 0; j < 3; ++j) {
            try_pair(9, a[j], b[j], a[j], c, best, least, most);
        }
        if (MODE < 15) return mean(WIDE(least) + WIDE(most), 2);
        return min(max(mean(2 * middles + corners, 8), least), most);
    }
    if (MODE == 17 || MODE == 21 || MODE == 22) {
        PAIR lows[4], highs[4];
        [[unroll]] for (int j = 0; j < 4; ++j) {
            const WIDE sum = WIDE(a[j]) + WIDE(b[j]);
            highs[j] = MODE == 17 ? max(a[j], b[j]) : mean(sum, 2);
            lows[j] = MODE == 17 ? min(a[j], b[j]) : highs[j];
#if defined(INTEGERS)
            if (MODE == 21) lows[j] = PAIR(sum / 2u); // rounded down
#endif
        }
        if (MODE == 17) {
            const PAIR l = max(max(lows[0], lows[1]), max(lows[2], lows[3]));
            const PAIR u = min(min(highs[0], highs[1]), min(highs[2], highs[3]));
            least = min(l, u);
            most = max(l, u);
        } else {
            least = min(min(lows[0], lows[1]), min(lows[2], lows[3]));
            most = max(max(highs[0], highs[1]), max(highs[2], highs[3]));
        }
        return min(max(c, least), most);
    }
    if (MODE >= 23) {
        PAIR down = PAIR(0), up = PAIR(0);
        [[unroll]] for (int j = 0; j < 4; ++j) {
            const PAIR lo = min(a[j], b[j]), hi = max(a[j], b[j]);
            const PAIR range = ROUND(hi - lo);
            down = max(down, beyond(ROUND(max(c, hi) - hi), range));
            up = max(up, beyond(ROUND(lo - min(c, lo)), range));
        }
        return ROUND(ROUND(c - down) + up);
    }
    [[unroll]] for (int j = 0; j < 4; ++j) {
        try_pair(MODE, a[j], b[j], a[j], c, best, least, most);
    }
    return min(max(c, least), most);
}
