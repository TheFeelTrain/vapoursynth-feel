// What HQDering and ContraDehalo share of vsrgtools.contrasharpening_dehalo: a blur loses
// what a median over 5x5 takes away and Repair does not bring back, and that is put back.
// PAIR has a sample and the one below it. Goes after repair_modes.glsl.

#define SORT(a, b) { const float low = min(v[a], v[b]); v[b] = max(v[a], v[b]); v[a] = low; }
#define LOW(a, b) v[a] = min(v[a], v[b]);
#define HIGH(a, b) v[b] = max(v[a], v[b]);

void sort(inout PAIR a, inout PAIR b) {
    const PAIR low = min(a, b);
    b = max(a, b);
    a = low;
}

// Four rows of a column, given as two and two, in order.
void in_order(PAIR a, PAIR b, out PAIR low, out PAIR high) {
    sort(a, b);
    const float c = max(a.x, a.y), d = min(b.x, b.y);
    low = PAIR(min(a.x, a.y), min(c, d));
    high = PAIR(max(c, d), max(b.x, b.y));
}

// The medians of the 5x5 around two samples, one above the other. They share four
// rows, `low` and `high` have those of each column in order. `rest` has the row that
// only the upper sample sees, and the one that only the lower sample sees.
PAIR medians(PAIR low[5], PAIR high[5], PAIR rest[5]) {
    // Only the middle six of the 20 can be the median of 25. The network finds them,
    // in order. It was pruned as long as it gave the right answer for every set of
    // zeros and ones.
    float v[20];
    [[unroll]] for (int i = 0; i < 5; ++i) {
        v[4 * i] = low[i].x;
        v[4 * i + 1] = low[i].y;
        v[4 * i + 2] = high[i].x;
        v[4 * i + 3] = high[i].y;
    }
    SORT(0, 4) SORT(12, 16) SORT(8, 16) SORT(8, 12) SORT(4, 16) HIGH(0, 12)
    SORT(4, 12) HIGH(4, 8) SORT(1, 17) SORT(5, 13) SORT(1, 9) SORT(9, 17)
    HIGH(1, 5) SORT(9, 13) SORT(5, 17) SORT(5, 9) SORT(13, 17) SORT(2, 6)
    SORT(14, 18) SORT(10, 18) SORT(10, 14) LOW(6, 18) SORT(2, 14) SORT(2, 10)
    SORT(6, 14) SORT(6, 10) SORT(3, 15) SORT(7, 19) SORT(3, 11) SORT(7, 15)
    SORT(3, 7) LOW(11, 19) SORT(7, 11) LOW(11, 15) SORT(3, 10) LOW(7, 14)
    LOW(13, 11) LOW(10, 17) HIGH(5, 2) HIGH(8, 3) SORT(6, 12) SORT(7, 16)
    SORT(2, 7) SORT(3, 13) HIGH(2, 6) SORT(3, 9) SORT(12, 7) SORT(10, 13)
    SORT(6, 9) SORT(12, 10) SORT(7, 13) SORT(3, 12) SORT(9, 7) SORT(10, 16)
    HIGH(3, 6) SORT(9, 12) SORT(10, 7) LOW(13, 16)

    PAIR r[5] = rest;
    sort(r[0], r[1]);
    sort(r[3], r[4]);
    sort(r[2], r[4]);
    sort(r[2], r[3]);
    sort(r[1], r[4]);
    sort(r[0], r[3]);
    sort(r[0], r[2]);
    sort(r[1], r[3]);
    sort(r[1], r[2]);
    // The sixth of the eleven left.
    return min(min(min(max(PAIR(v[6]), r[4]), max(PAIR(v[9]), r[3])),
                   min(max(PAIR(v[12]), r[2]), max(PAIR(v[10]), r[1]))),
               min(max(PAIR(v[7]), r[0]), PAIR(v[13])));
}

// Adds what the blur has lost, or what the source has more if that is less. Nothing where
// the two go different ways. The result is not rounded.
PAIR put_back(PAIR filtered, PAIR source, PAIR blur, PAIR kept, float gain) {
    precise const PAIR sharp = (blur - kept) * gain;
    precise const PAIR room = source - filtered;
    const PAIR change = mix(room, sharp, lessThan(abs(sharp), abs(room)));
    const bvec2 agree = equal(greaterThan(sharp, PAIR(0.0)), greaterThan(room, PAIR(0.0)));
    precise const PAIR sum = filtered + mix(PAIR(0.0), change, agree);
    return sum;
}
