// The modes of zsmooth's Repair, for any kernel. repair.comp has the licence and what
// each mode does. The includer defines the samples: PAIR (and INTEGERS if they have
// 16 bits), their range BOTTOM to TOP (only TOP with INTEGERS), MOST for a cost that
// none reaches, DIST, and ROUND for the result of a sum.

PAIR lowest(PAIR a, PAIR b, PAIR c) {
    return min(min(a, b), c);
}
PAIR highest(PAIR a, PAIR b, PAIR c) {
    return max(max(a, b), c);
}
PAIR middle(PAIR a, PAIR b, PAIR c) {
    return max(min(a, b), min(max(a, b), c));
}

// The lowest of a window after `rank` lower ones: `l` and `m` hold the lowest and
// the middle sample of its three columns, `h0` is the smallest of their highest.
PAIR rank_low(int rank, PAIR l[3], PAIR m[3], PAIR h0) {
    if (rank == 0) return lowest(l[0], l[1], l[2]);
    const PAIR l1 = middle(l[0], l[1], l[2]);
    const PAIR m0 = lowest(m[0], m[1], m[2]);
    if (rank == 1) return min(l1, m0);
    const PAIR l2 = highest(l[0], l[1], l[2]);
    if (rank == 2) return min(max(l1, m0), min(l2, h0));
    return min(min(max(l2, m0), max(l1, h0)), middle(m[0], m[1], m[2]));
}
// The same upside down.
PAIR rank_high(int rank, PAIR h[3], PAIR m[3], PAIR l2) {
    if (rank == 0) return highest(h[0], h[1], h[2]);
    const PAIR h1 = middle(h[0], h[1], h[2]);
    const PAIR m2 = highest(m[0], m[1], m[2]);
    if (rank == 1) return max(h1, m2);
    const PAIR h0 = lowest(h[0], h[1], h[2]);
    if (rank == 2) return max(min(h1, m2), max(h0, l2));
    return max(max(min(h0, m2), min(h1, l2)), middle(m[0], m[1], m[2]));
}

// add and sub stop at the ends of the sample range, like the reference's.
// pair_cost weighs what clamping `q` to a pair changes against the pair's range.
#if defined(INTEGERS)
PAIR add(PAIR a, PAIR b) {
    return a + min(b, TOP - a);
}
PAIR sub(PAIR a, PAIR b) {
    return a - min(a, b);
}
PAIR pair_cost(int mode, PAIR q, PAIR lo, PAIR hi) {
    const PAIR range = hi - lo;
    const PAIR both = max(hi, q) - min(lo, q); // change + range
    if (mode == 9) return range;
    if (mode == 7) return both;
    if (mode == 8) return add(both, range);
    const PAIR change = both - range;
    return mode == 6 || mode == 16 ? add(both, change) : change;
}
#else
PAIR add(PAIR a, PAIR b) {
    return clamp(ROUND(a + b), BOTTOM, TOP);
}
PAIR sub(PAIR a, PAIR b) {
    return clamp(ROUND(a - b), BOTTOM, TOP);
}
PAIR pair_cost(int mode, PAIR q, PAIR lo, PAIR hi) {
    const PAIR range = ROUND(hi - lo);
    const PAIR change = ROUND(max(max(lo - q, q - hi), 0.0));
    if (mode == 9) return range;
    if (mode == 7) return ROUND(change + range);
    if (mode == 8) return min(ROUND(change + 2.0 * range), TOP);
    return mode == 6 || mode == 16 ? min(ROUND(2.0 * change + range), TOP)
                                   : change;
}
#endif

// Keeps the opposite pair `a`, `b` if it costs no more than the ones before it.
// `q` is the sample the pair is judged for, `c` the centre.
void try_pair(int mode, PAIR a, PAIR b, PAIR c, PAIR q, inout PAIR best, inout PAIR least,
              inout PAIR most) {
    PAIR lo = min(a, b), hi = max(a, b);
    if (mode < 10) {
        lo = min(lo, c);
        hi = max(hi, c);
    }
    const PAIR cost = mode == 18 ? ROUND(max(DIST(q, a), DIST(q, b)))
                                 : pair_cost(mode, q, lo, hi);
    const bvec2 take = lessThanEqual(cost, best);
    best = min(best, cost);
    least = mix(least, lo, take);
    most = mix(most, hi, take);
}

void try_sample(PAIR a, PAIR q, inout PAIR best, inout PAIR nearest) {
    const PAIR cost = ROUND(DIST(q, a));
    nearest = mix(nearest, a, lessThanEqual(cost, best));
    best = min(best, cost);
}

// The bounds of modes 5-10 and 15-24. `a` and `b` are the opposite pairs, the
// one that wins a tie last: two diagonals, vertical, horizontal.
void pair_bounds(int mode, PAIR a[4], PAIR b[4], PAIR c, PAIR q, out PAIR least,
                 out PAIR most) {
    PAIR best = MOST;
    least = c;
    most = c;
    if (mode == 10) {
        try_sample(a[3], q, best, least);
        try_sample(c, q, best, least);
        try_sample(b[3], q, best, least);
        try_sample(a[0], q, best, least);
        try_sample(a[1], q, best, least);
        try_sample(a[2], q, best, least);
        try_sample(b[1], q, best, least);
        try_sample(b[0], q, best, least);
        try_sample(b[2], q, best, least);
        most = least;
    } else if (mode == 17) {
        const PAIR l = max(max(min(a[0], b[0]), min(a[1], b[1])),
                           max(min(a[2], b[2]), min(a[3], b[3])));
        const PAIR u = min(min(max(a[0], b[0]), max(a[1], b[1])),
                           min(max(a[2], b[2]), max(a[3], b[3])));
        least = min(l, u);
        most = max(l, u);
    } else if (mode < 19) {
        try_pair(mode, a[0], b[0], c, q, best, least, most);
        try_pair(mode, a[1], b[1], c, q, best, least, most);
        try_pair(mode, a[2], b[2], c, q, best, least, most);
        try_pair(mode, a[3], b[3], c, q, best, least, most);
    } else {
        // The nearer and the farther sample of each pair.
        PAIR n[4], f[4];
        [[unroll]] for (int j = 0; j < 4; ++j) {
            const PAIR da = DIST(q, a[j]), db = DIST(q, b[j]);
            n[j] = min(da, db);
            f[j] = max(da, db);
        }
        const PAIR n01 = min(n[0], n[1]), n23 = min(n[2], n[3]);
        PAIR d = min(n01, n23);
        const PAIR far = min(min(f[0], f[1]), min(f[2], f[3]));
        if (mode % 3 == 2) { // 20, 23: the second nearest of the eight
            d = min(min(max(n01, n23), far),
                    min(max(n[0], n[1]), max(n[2], n[3])));
        }
        if (mode % 3 == 0) d = min(far, TOP); // 21, 24
        d = ROUND(d);
        least = sub(q, d);
        most = add(q, d);
    }
    if (mode > 14 && mode < 19) {
        least = min(least, c);
        most = max(most, c);
    }
}

// The bounds of modes 26-28, which vs-jetpack adds: like 17, for the pairs of
// neighbours around the ring, and from 27 on for the opposite ones too. One pair of 28
// is odd in vs-jetpack.
void ring_bounds(int mode, PAIR ring[8], PAIR c, out PAIR least, out PAIR most) {
    PAIR low = min(ring[0], ring[1]), high = max(ring[0], ring[1]);
    [[unroll]] for (int k = 0; k < 8; ++k) {
        const PAIR a = ring[k], b = ring[k < 7 ? k + 1 : 0];
        const PAIR other = mode == 28 && k == 7 ? ring[3] : a;
        low = max(low, min(other, b));
        high = min(high, max(other, b));
        if (mode > 26 && k < 4) {
            low = max(low, min(a, ring[k + 4]));
            high = min(high, max(a, ring[k + 4]));
        }
    }
    least = min(c, min(low, high));
    most = max(c, max(low, high));
}

// A sample and its neighbours, for a kernel that has them at hand.
struct Window {
    PAIR above[3], here[3], below[3];
};

// `v` clamped to what a mode makes of the window.
PAIR repaired(int mode, Window w, PAIR v) {
    const PAIR c = w.here[1];
    PAIR least = c, most = c;
    if (mode == 0) return v;
    if (mode <= 4 || (mode >= 11 && mode <= 14)) {
        const int rank = (mode - 1) % 10;
        PAIR lo[3], hi[3], low[3], med[3], top[3];
        [[unroll]] for (int k = 0; k < 3; ++k) {
            lo[k] = min(w.above[k], w.below[k]);
            hi[k] = max(w.above[k], w.below[k]);
            low[k] = min(lo[k], w.here[k]);
            med[k] = max(lo[k], min(hi[k], w.here[k]));
            top[k] = max(hi[k], w.here[k]);
        }
        if (mode <= 4) {
            least = rank_low(rank, low, med, lowest(top[0], top[1], top[2]));
            most = rank_high(rank, top, med, highest(low[0], low[1], low[2]));
        } else {
            // The middle column without its centre, see repair.comp.
            least = min(c, rank_low(rank, PAIR[3](low[0], lo[1], low[2]),
                                    PAIR[3](med[0], hi[1], med[2]), min(top[0], top[2])));
            most = max(c, rank_high(rank, PAIR[3](top[0], hi[1], top[2]),
                                    PAIR[3](med[0], lo[1], med[2]), max(low[0], low[2])));
        }
    } else if (mode > 25) {
        ring_bounds(mode, PAIR[8](w.above[0], w.above[1], w.above[2], w.here[2],
                                  w.below[2], w.below[1], w.below[0], w.here[0]),
                    c, least, most);
    } else {
        const PAIR a[4] = PAIR[4](w.above[0], w.above[2], w.above[1], w.here[0]);
        const PAIR b[4] = PAIR[4](w.below[2], w.below[0], w.below[1], w.here[2]);
        pair_bounds(mode, a, b, c, mode < 11 || mode >= 22 ? v : c, least, most);
        if (mode >= 22) v = c;
    }
    return min(max(v, least), most);
}
