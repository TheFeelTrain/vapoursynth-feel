// The tile of a kernel whose lanes work on a column of ROWS rows each, and what a lane
// shares with its neighbours. The includer defines LANES, ROWS, PAIR (a sample and the
// one below it) and mirror.

const int PAD = 1; // the outer lanes read beyond the tile
shared PAIR tile[ROWS / 2 * LANES + 2 * PAD];

int lane = int(gl_LocalInvocationIndex);

// Whether the sample before (step -1) or after `i` is `i` itself, mirrored. The
// steps that do not repeat the edge sample take the one on the other side.
bool turns(int i, int step, int n) {
    return mirror(i, n) == mirror(i + step, n);
}

// Rows `first` to `last` of the lane's column, an even number.
void share(float v[ROWS], int first, int last) {
    barrier();
    [[unroll]] for (int i = first; i < last; i += 2) {
        tile[PAD + (i >> 1) * LANES + lane] = PAIR(v[i], v[i + 1]);
    }
    barrier();
}

PAIR across(int row, int dx) {
    return tile[PAD + (row >> 1) * LANES + lane + dx];
}
