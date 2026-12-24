// Hysteresis for any kernel: of the marks, the pieces that a seed belongs to. Marks
// that touch, also at a corner, are one piece. hysteresis.comp says where it is from.
//
// A mark is a bit, 32 rows of a column in a word. The first pass calls find_pieces for
// tiles of 32 rows and TILE columns, one lane for a column. It joins the marks of a
// tile to pieces, and knows which ones a seed of the tile belongs to. The others stay
// open. The second pass calls join_tiles for every word, which joins them across the
// borders of the tiles. After that kept_marks has the answer.
//
// The pieces are a forest in `roots`: every run of marks in a word points to another
// run of its piece with a smaller number, or to itself, or to 0 once a seed is found.
// A pointer only ever gets smaller, so every search ends, and the number of passes
// does not depend on the picture.
//
// The includer defines WIDTH, TILE, and ENTRY_JOIN for the second pass. For the first
// it defines FIND_PIECES, LANES, `lane` and a shared `marks` with a word per lane.

// Per word: all marks, and those that a seed of the same tile reaches.
layout(std430, binding = 2) restrict buffer WordBuf { uvec2 words[]; };
layout(std430, binding = 3) restrict buffer RootBuf { uint roots[]; };

const int RUNS = 16; // at most in a word, as each starts at another even bit

// The lowest run of set bits.
uint lowest_run(uint w) {
    return w & ~(w + (w & (~w + 1)));
}

// The run around bit `b`, which is set.
uint run_around(uint w, int b) {
    const int start = findMSB(~w & ((1u << b) - 1u)) + 1;
    return lowest_run(w & (~0u << start));
}

uint piece(int x, int row, uint run) {
    return 1 + (row * WIDTH + x) * RUNS + (findLSB(run) >> 1);
}

const int FAR = 1 << 28; // no search is this long

// The second pass reads while other lanes change what it reads.
#if defined(ENTRY_JOIN)
#define ROOT(id) atomicLoad(roots[id], gl_ScopeDevice, gl_StorageSemanticsNone, gl_SemanticsRelaxed)
#else
#define ROOT(id) roots[id]
#endif

uint root_of(uint id) {
    for (int i = 0; i < FAR; ++i) {
        const uint next = ROOT(id);
        if (id == 0 || next == id) {
            break;
        }
        id = next;
    }
    return id;
}

#if defined(ENTRY_JOIN)

void join(uint a, uint b) {
    for (int i = 0; i < FAR; ++i) {
        a = root_of(a);
        b = root_of(b);
        if (a == b) {
            break;
        }
        const uint high = max(a, b);
        const uint low = min(a, b);
        const uint old = atomicMin(roots[high], low);
        if (old == high) {
            break;
        }
        // Another lane was first: what it wrote belongs to this piece too.
        a = old;
        b = low;
    }
}

uint piece_or_seed(int x, int row, uvec2 word, uint run) {
    return (word.y & run) != 0 ? 0 : piece(x, row, run);
}

// The marks in the first row of a word or, `last`, in its last one: bit 0 the mark in
// column `x`, bits 1 and 2 those to its left and right.
uint three_marks(int x, int row, bool last) {
    const int i = row * WIDTH + x, b = last ? 31 : 0;
    const uint left = x > 0 ? words[i - 1].x : 0, right = x < WIDTH - 1 ? words[i + 1].x : 0;
    return (words[i].x >> b & 1u) | (left >> b & 1u) << 1 | (right >> b & 1u) << 2;
}

void join_up(int x, int row, uint own, int other) {
    const uvec2 above = words[(row - 1) * WIDTH + other];
    join(own, piece_or_seed(other, row - 1, above, run_around(above.x, 31)));
}

void join_tiles(int x, int row) {
    const uvec2 word = words[row * WIDTH + x];
    if (word.x == 0) {
        return;
    }
    if (row > 0 && (word.x & 1u) != 0) {
        // Marks beside each other are one piece, or become one at the side of a tile. So
        // one join is enough for a line of them: the leftmost takes the marks straight
        // above, and one at the end of the line a mark that touches only its corner.
        const uint here = three_marks(x, row, false), above = three_marks(x, row - 1, true);
        const uint own = piece_or_seed(x, row, word, lowest_run(word.x));
        if ((above & 1u) != 0) {
            if ((here & above & 2u) == 0) {
                join_up(x, row, own, x);
            }
        } else {
            if ((above & ~here & 2u) != 0) {
                join_up(x, row, own, x - 1);
            }
            if ((above & ~here & 4u) != 0) {
                join_up(x, row, own, x + 1);
            }
        }
    }
    if (x > 0 && x % TILE == 0) {
        const uvec2 left = words[row * WIDTH + x - 1];
        uint rest = word.x;
        for (int i = 0; i < RUNS && rest != 0; ++i) {
            const uint run = lowest_run(rest);
            rest ^= run;
            const uint own = piece_or_seed(x, row, word, run);
            uint touched = (run | run << 1 | run >> 1) & left.x;
            for (int k = 0; k < RUNS && touched != 0; ++k) {
                const uint other = run_around(left.x, findLSB(touched));
                touched &= ~other;
                join(own, piece_or_seed(x - 1, row, left, other));
            }
        }
    }
}

#elif defined(FIND_PIECES)

shared uint parent[1 + LANES * RUNS]; // the first are the seeds

uint local_root(uint id) {
    for (int i = 0; i < LANES * RUNS; ++i) {
        // Atomic, as other lanes join meanwhile.
        const uint next = atomicLoad(parent[id], gl_ScopeWorkgroup, gl_StorageSemanticsNone,
                                     gl_SemanticsRelaxed);
        if (next == id) {
            break;
        }
        id = next;
    }
    return id;
}

void local_join(uint a, uint b) {
    for (int i = 0; i < LANES * RUNS; ++i) {
        a = local_root(a);
        b = local_root(b);
        if (a == b) {
            break;
        }
        const uint high = max(a, b);
        const uint low = min(a, b);
        const uint old = atomicMin(parent[high], low);
        if (old == high) {
            break;
        }
        a = old;
        b = low;
    }
}

uint local_piece(int l, uint run) {
    return 1 + l * RUNS + (findLSB(run) >> 1);
}

// `word` has the lane's marks, in column `x` of the plane, and `seeds` those that are
// one. A lane that is not `inside` the tile has none.
void find_pieces(int x, int row, uint word, uint seeds, bool inside) {
    barrier();
    marks[lane] = word;
    if (lane == 0) {
        parent[0] = 0;
    }
    uint rest = word;
    for (int i = 0; i < RUNS && rest != 0; ++i) {
        const uint run = lowest_run(rest);
        rest ^= run;
        const uint id = local_piece(lane, run);
        parent[id] = (run & seeds) != 0 ? 0 : id;
    }
    barrier();
    const uint left = lane > 0 ? marks[lane - 1] : 0;
    rest = word & (left | left << 1 | left >> 1);
    for (int i = 0; i < RUNS && rest != 0; ++i) {
        const uint run = run_around(word, findLSB(rest));
        rest &= ~run;
        uint touched = (run | run << 1 | run >> 1) & left;
        for (int k = 0; k < RUNS && touched != 0; ++k) {
            const uint other = run_around(left, findLSB(touched));
            touched &= ~other;
            local_join(local_piece(lane, run), local_piece(lane - 1, other));
        }
    }
    barrier();
    uint kept = 0;
    rest = word;
    for (int i = 0; i < RUNS && rest != 0; ++i) {
        const uint run = lowest_run(rest);
        rest ^= run;
        const uint id = local_root(local_piece(lane, run));
        if (id == 0) {
            kept |= run;
        } else {
            roots[piece(x, row, run)] = id + (row * WIDTH + x - lane) * RUNS;
        }
    }
    if (inside) {
        words[row * WIDTH + x] = uvec2(word, kept);
    }
}

#else

uint kept_marks(int x, int row, uvec2 word) {
    uint kept = word.y;
    uint open = word.x & ~word.y;
    for (int i = 0; i < RUNS && open != 0; ++i) {
        const uint run = lowest_run(open);
        open ^= run;
        if (root_of(piece(x, row, run)) == 0) {
            kept |= run;
        }
    }
    return kept;
}

#endif
