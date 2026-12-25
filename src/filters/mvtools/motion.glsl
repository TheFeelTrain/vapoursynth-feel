// SPDX-License-Identifier: GPL-3.0-or-later

/*
 * What the motion search kernels share; see analyse.comp for how a search works.
 * Ported from MVUtensils (https://github.com/myrsloik/mvutensils, version 2 of the
 * GPL or later) by Fredrik Mellbin, which continues MVTools by Manao,
 * A.G. Balakhnin (Fizick), dubhater and others.
 *
 * A kernel says before the include what it needs:
 *   WITH_SAMPLES     reading samples and measuring candidates
 *   WITH_WINDOWS     measuring a step's candidates together (TOGETHER)
 *   WITH_SEARCH      the steps of a search and their candidates
 *   WITH_TURNS       a block's turn within a level: its starting points, its
 *                    bookkeeping, and handing on to the blocks that look at it
 *   ONE_BLOCK_EACH   every thread searches for a block of its own and keeps what
 *                    the level knows of it in `mine`
 */

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(constant_id = 0) const int BLK = 8;
layout(constant_id = 1) const int STEP_X = 4;
layout(constant_id = 2) const int STEP_Y = 4;
// Blocks overlap by half: four of them share every quarter, and the weights between two
// levels are whole 16ths.
const bool HALF = 4 * STEP_X * STEP_Y == BLK * BLK;
layout(constant_id = 3) const int PAD_X = 16;
layout(constant_id = 4) const int PAD_Y = 16;
layout(constant_id = 5) const int CHROMA = 1;
layout(constant_id = 6) const int SS_W = 1;
layout(constant_id = 7) const int SS_H = 1;
layout(constant_id = 8) const int SATD = 0;
layout(constant_id = 9) const int PNEW = 25; // 256ths of a SAD, as are the next two
layout(constant_id = 10) const int PZERO = 25;
layout(constant_id = 11) const int PGLOBAL = 0;
layout(constant_id = 12) const int MEANDER = 1; // odd rows are scanned from right to left
layout(constant_id = 13) const int SMOOTH = 1;
layout(constant_id = 14) const int ROWS = 2; // of threads in a block, SIDE in each
// Blocks remember what they measured: after their first turn, most candidates are
// ones they met before. Needs as many threads, so not for the smallest blocks.
layout(constant_id = 15) const int REMEMBER = 0;

// Which candidates are measured together, from rows they share.
#define NONE_TOGETHER 0
#define HALF_PEL 1 // the finest level's at pel 2: the hexagon, and the last ring
#define TWO_RINGS 2 // a coarser level's, with "searchparam" 2: both rings
#define STEP_BY_STEP 3 // analyse_small.comp: none, and a search takes next_step()'s steps
layout(constant_id = 16) const int TOGETHER = NONE_TOGETHER;
// "search": how one goes on from its best starting point on the finest level. Coarser ones
// go through rings (g.coarse), and so does the finest with EXHAUSTIVE.
#define EXHAUSTIVE 1
#define HEXAGONS 2
#define UNEVEN 3 // a cross and a grid of hexagons before that
layout(constant_id = 19) const int SEARCH = HEXAGONS;
#ifndef THREADS
#define THREADS 64
#endif
#if defined(ENTRY_ROWS) || defined(ENTRY_SETTLE)
// More for large blocks, which take long to measure.
layout(constant_id = 17) const int GROUP = THREADS;
layout(local_size_x_id = 17) in;
#else
#define GROUP THREADS
layout(local_size_x = THREADS) in;
#endif

#define SIDE (BLK / 4)
#ifdef ONE_BLOCK_EACH
#define LANES 1
#define HIGH 1
#define PORTIONS 1
#define BLOCKS 1
#define OF_BLOCK
#else
#define LANES (SIDE * ROWS)
// A thread's tiles, one below the other. Blocks of 128 have more than 4, which go in portions:
// that is what fits in registers, and floats hold the sums of 4 tiles exactly.
#define HIGH (SIDE / ROWS > MAX_HIGH ? MAX_HIGH : SIDE / ROWS)
#define PORTIONS (SIDE / ROWS / HIGH)
#define BLOCKS (THREADS / LANES)
#define OF_BLOCK shared // what a block's threads share
#endif
#define MAX_HIGH 4

// Super frames, by address: the centre, then every direction's reference.
layout(std430, binding = 0) readonly buffer Frames { uvec2 frame[]; };
// Vectors as mv_layout.h has them: x | y << 16, then the SAD.
layout(std430, binding = 1) readonly buffer Old { uvec2 old[]; };
layout(std430, binding = 2) coherent buffer Vectors { uvec2 vectors[]; };

// Blocks to work off: block + nbx * nby * direction.
struct Head {
    uint groups_x, groups_y, groups_z; // the indirect dispatch that does it
    uint count;
};
#define HEADS 1024
layout(std430, binding = 3) buffer Lists {
    Head head[HEADS];
    uint item[];
} list;

// What a level knows of a block between rounds.
struct Block {
    uvec2 predicted; // the coarser level's vector and SAD
    uvec2 fixed_best; // of the starting points that never change: zero, global, predicted
    uint fixed_cost;
    uint lambda;
    uvec2 start; // the vector and cost its last refinement began with
    uvec2 known[4]; // its neighbours' vectors, measured before
    uint found, cost; // the SAD without a wide search, and that result's cost
    uint stamp; // the last round it was listed for
    uint steps; // it has measured
    uvec4 used; // analyse_small.comp: the side, upper and last row's third vector
};
layout(std430, binding = 4) coherent buffer State { Block state[]; };
// Per direction the global vector. Then, for every level, how far ENTRY_FINISH got: the
// next place in the scan, and the very bad blocks so far.
layout(std430, binding = 5) buffer Motion { ivec2 global_vector[]; };
layout(std430, binding = 6) coherent buffer Bins { uint bins[]; };
// Per block the candidates of its last steps: vector, luma, chroma. NONE is a part
// it did not measure.
#define SEEN 32
layout(std430, binding = 7) buffer Seen { uvec4 seen[]; };

// A level, or a grid of Recalculate's.
layout(std140, binding = 8) uniform Grid {
    int nbx, nby;
    int vec_at, vec_pitch; // its vectors, in blocks
    int width, height; // its luma plane without the padding
    int reach_x, reach_y; // how far into the padding a vector may lead
    int pel_shift; // vectors count 1 / (1 << pel_shift) pixels
    int luma_at, luma_pitch, luma_rows; // MvPlane, in samples
    int chroma_at, chroma_pitch, chroma_rows;
    int lambda;
    int range; // of the hexagon, or the largest ring
    int thsad;
    int old_at, old_pitch, old_nbx, old_nby; // the grid it takes its vectors from
    int old_blk, old_step_x, old_step_y;
    int coarse; // rings instead of the hexagon
    int top; // the coarsest level
    int lsad;
    int badsad, badrange;
    int bins; // more than there are values of a component, a power of 2
} g;

layout(push_constant) uniform PushConstants {
    int directions;
    int round; // 0: all blocks
    int from, to; // list heads
    int from_at, to_at; // their first items
    int finish; // the head of this level's last step
    int per_group; // blocks a group of the next step takes, 0 if that has no list
    int turns; // a thread's in analyse_small.comp's rounds
    int progress, steps; // ENTRY_FINISH: its place in global_vector[], and its limit
    int blocks; // each of its groups starts with
    int rows, row_groups; // the head of ENTRY_ROWS' first round, and its groups
    int row_table; // where in list.item that has its table
    int stagger; // turns over which a group's blocks begin in ENTRY_SETTLE's first round
    uint samples; // of a super frame, padding and all levels
} pc;

ivec2 unpack_vector(uint v) { return ivec2(int(v << 16) >> 16, int(v) >> 16); }
uint pack_vector(ivec2 v) { return (uint(v.x) & 0xFFFFu) | (uint(v.y) << 16); }

#ifdef WITH_SAMPLES
// ---------------------------------------------------------------------------
// Samples
// ---------------------------------------------------------------------------

#if defined(IO_F32)
#define PER_WORD 1
#else
#define PER_WORD 2
#endif
#define GROUPS 2 // of 4 samples: 1 of luma, 1 or 2 of chroma

// A thread's part of a row, so that its samples share one address computation.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Row {
    uint w[4 * GROUPS / PER_WORD + 1];
};

uvec2 further(uvec2 address, uint bytes) {
    uint carry;
    const uint low = uaddCarry(address.x, bytes, carry);
    return uvec2(low, address.y + carry);
}

// Whether every block begins in the first half of a word.
const bool CENTRE_EVEN = ((PAD_X | STEP_X) & 1) == 0;

// The word that holds sample `at`. Rows from there on are cheaper to step to. No `at` lies
// outside the frame unless memory fails, which was probably seen once, and such a read resets
// the GPU. So a wrong start stays inside the frame. The rows after it are not checked.
uvec2 word_of(uvec2 base, int at) {
    const uint word = (uint(at) < pc.samples ? uint(at) : 0u) / PER_WORD;
    return further(uvec2(base.x, base.y + (word >> 30)), word << 2);
}

#if defined(IO_U16)
// The code as a float plus 2^23: one bit operation instead of a conversion, and
// the difference of two is exact.
#define FIRST(w) uintBitsToFloat(((w) & 0xFFFFu) | 0x4B000000u)
#define SECOND(w) uintBitsToFloat(((w) >> 16) | 0x4B000000u)
#elif defined(IO_F16)
#define FIRST(w) unpackHalf2x16(w).x
#define SECOND(w) unpackHalf2x16(w).y
#endif

// `rows` rows of `n` groups of 4 samples, the first sample at `at`. Pitches are
// even, so all rows start in the same half of a word: the first where `at` is known
// to be `even`, as chroma's always is.
void load(uvec2 base, int at, int pitch, int rows, int n, bool even,
          out vec4 v[4][GROUPS]) {
    uint w[4][4 * GROUPS / PER_WORD + 1];
    const uvec2 first = word_of(base, at);
    [[unroll]] for (int r = 0; r < 4; ++r) {
        [[unroll]] for (int i = 0; i < GROUPS; ++i) {
            v[r][i] = vec4(0.0);
        }
        if (r < rows) {
            Row row = Row(further(first, uint(r * pitch) * (4 / PER_WORD)));
            [[unroll]] for (int i = 0; i < 4 * GROUPS / PER_WORD + 1; ++i) {
                if (i < 4 * n / PER_WORD + (even ? 0 : PER_WORD - 1)) {
                    w[r][i] = row.w[i];
                }
            }
        }
    }
#if defined(IO_F32)
    [[unroll]] for (int r = 0; r < rows; ++r) {
        [[unroll]] for (int i = 0; i < n; ++i) {
            v[r][i] = uintBitsToFloat(uvec4(w[r][4 * i], w[r][4 * i + 1],
                                            w[r][4 * i + 2], w[r][4 * i + 3]));
        }
    }
#else
    if (even || (at & 1) == 0) {
        [[unroll]] for (int r = 0; r < rows; ++r) {
            [[unroll]] for (int i = 0; i < n; ++i) {
                const uint a = w[r][2 * i], b = w[r][2 * i + 1];
                v[r][i] = vec4(FIRST(a), SECOND(a), FIRST(b), SECOND(b));
            }
        }
    } else {
        [[unroll]] for (int r = 0; r < rows; ++r) {
            [[unroll]] for (int i = 0; i < n; ++i) {
                const uint a = w[r][2 * i], b = w[r][2 * i + 1];
                v[r][i] = vec4(SECOND(a), FIRST(b), SECOND(b), FIRST(w[r][2 * i + 2]));
            }
        }
    }
#endif
}

void load(uvec2 base, int at, int pitch, int rows, int n, out vec4 v[4][GROUPS]) {
    load(base, at, pitch, rows, n, false, v);
}

// ---------------------------------------------------------------------------
// The metric
// ---------------------------------------------------------------------------

// d holds differences of two samples with load()'s 2^23, so nothing may be added
// before they are taken; see across().
vec4 hadamard(vec4 d) {
    precise const vec4 s = vec4(d.x + d.y, d.x - d.y, d.z + d.w, d.z - d.w);
    return vec4(s.xy + s.zw, s.xy - s.zw);
}

// Half the sum of a 4x4 tile's absolute coefficients. The last step pairs up as
// |a + b| + |a - b| = 2 * max(|a|, |b|).
float satd(vec4 a, vec4 b, vec4 c, vec4 d) {
    a = hadamard(a);
    b = hadamard(b);
    c = hadamard(c);
    d = hadamard(d);
    const vec4 m = max(abs(a + b), abs(c + d)) + max(abs(a - b), abs(c - d));
    return m.x + m.y + m.z + m.w;
}

float sum4(vec4 v) { return v.x + v.y + v.z + v.w; }

#define CHROMA_GROUPS (2 >> SS_W)
#define CHROMA_ROWS_PER_TILE (4 >> SS_H)

struct Place {
    int luma, chroma; // this thread's first samples at vector 0, full-pel plane
};

Place place(ivec2 b, int lane) {
    const ivec2 p = b * ivec2(STEP_X, STEP_Y) +
                    ivec2(lane % SIDE * 4, lane / SIDE * 4 * HIGH * PORTIONS);
    Place o;
    o.luma = g.luma_at + (PAD_Y + p.y) * g.luma_pitch + PAD_X + p.x;
    o.chroma = g.chroma_at + ((PAD_Y + p.y) >> SS_H) * g.chroma_pitch +
               2 * ((PAD_X + p.x) >> SS_W);
    return o;
}

// The place of a thread's n-th portion.
Place portion(Place p, int n) {
    p.luma += n * 4 * HIGH * g.luma_pitch;
    p.chroma += n * (4 * HIGH >> SS_H) * g.chroma_pitch;
    return p;
}

// What a vector adds to a place: whole samples, and a step to its half-pel plane.
int shifted(ivec2 v, int pitch, int rows, int per_pixel) {
    const ivec2 whole = v >> g.pel_shift;
    const ivec2 half_pel = v & g.pel_shift;
    return (whole.y + (half_pel.x + 2 * half_pel.y) * rows) * pitch +
           whole.x * per_pixel;
}

int luma_at(Place p, ivec2 v) {
    return p.luma + shifted(v, g.luma_pitch, g.luma_rows, 1);
}

// Subsampled chroma moves half as far, rounded towards zero.
int chroma_at(Place p, ivec2 v) {
    v = (v + (ivec2(uvec2(v) >> 31) & ivec2(SS_W, SS_H))) >> ivec2(SS_W, SS_H);
    return p.chroma + shifted(v, g.chroma_pitch, g.chroma_rows, 2);
}

float tile_sad(vec4 a, vec4 b, vec4 c, vec4 d) {
    return SATD != 0 ? satd(a, b, c, d)
                     : sum4(abs(a) + abs(b) + abs(c) + abs(d));
}

// 4 samples of a row, transformed. Samples carry the 2^23 of load(). It goes here,
// where two are added: past 2^24 floats skip the odd numbers. Both steps have to be
// precise, or some drivers add first.
vec4 across(vec4 v) {
    if (SATD == 0) {
        return v;
    }
#if defined(IO_U16)
    precise const vec2 less = v.xz - 16777216.0;
#else
    precise const vec2 less = v.xz;
#endif
    precise const vec2 sums = less + v.yw;
    const vec2 differences = v.xz - v.yw;
    return vec4(sums.x + sums.y, differences.x + differences.y, sums.x - sums.y,
                differences.x - differences.y);
}

#ifdef WITH_WINDOWS
// Neighbouring candidates mostly read the same rows. Here each is read, and has the
// horizontal half of the transform done, once for all of them.

// The SAD of a tile from its transformed rows.
float down(vec4 a, vec4 b, vec4 c, vec4 d) {
    return SATD != 0 ? sum4(max(abs(a + b), abs(c + d)) + max(abs(a - b), abs(c - d)))
                     : sum4(abs(a) + abs(b) + abs(c) + abs(d));
}

#define WINDOW_ROWS 6
// `rows` rows from `at` on: the 4 samples there, and those `apart` to the right.
void load_window(uvec2 base, int at, int rows, int apart, out vec4 here[WINDOW_ROWS],
                 out vec4 beside[WINDOW_ROWS]) {
#if defined(IO_F32)
#define WINDOW_WORDS 6
#else
#define WINDOW_WORDS 4
#endif
    uint w[WINDOW_ROWS][WINDOW_WORDS];
    const uvec2 first = word_of(base, at);
    [[unroll]] for (int r = 0; r < WINDOW_ROWS; ++r) {
        [[unroll]] for (int i = 0; i < WINDOW_WORDS; ++i) {
            w[r][i] = 0u;
        }
        if (r < rows) {
            Row row = Row(further(first, uint(r * g.luma_pitch) * (4 / PER_WORD)));
            [[unroll]] for (int i = 0; i < WINDOW_WORDS; ++i) {
                if (i < (4 + apart + 2 * PER_WORD - 2) / PER_WORD) {
                    w[r][i] = row.w[i];
                }
            }
        }
    }
    vec3 near[WINDOW_ROWS], far[WINDOW_ROWS]; // 6 samples
#if defined(IO_F32)
    [[unroll]] for (int r = 0; r < WINDOW_ROWS; ++r) {
        near[r] = uintBitsToFloat(uvec3(w[r][0], w[r][1], w[r][2]));
        far[r] = uintBitsToFloat(uvec3(w[r][3], w[r][4], w[r][5]));
    }
#else
    if ((at & 1) == 0) {
        [[unroll]] for (int r = 0; r < WINDOW_ROWS; ++r) {
            near[r] = vec3(FIRST(w[r][0]), SECOND(w[r][0]), FIRST(w[r][1]));
            far[r] = vec3(SECOND(w[r][1]), FIRST(w[r][2]), SECOND(w[r][2]));
        }
    } else {
        [[unroll]] for (int r = 0; r < WINDOW_ROWS; ++r) {
            near[r] = vec3(SECOND(w[r][0]), FIRST(w[r][1]), SECOND(w[r][1]));
            far[r] = vec3(FIRST(w[r][2]), SECOND(w[r][2]), FIRST(w[r][3]));
        }
    }
#endif
    [[unroll]] for (int r = 0; r < WINDOW_ROWS; ++r) {
        here[r] = across(vec4(near[r], far[r].x));
        beside[r] = apart == 1 ? across(vec4(near[r].yz, far[r].xy))
                               : across(vec4(near[r].z, far[r]));
    }
}

// Adds a tile's SADs with the rows of a window from the `from`-th on.
#define ADD(sum, rows, from)                                                      \
    sum += down(c[0] - rows[from], c[1] - rows[from + 1], c[2] - rows[from + 2],  \
                c[3] - rows[from + 3])

void load_centre(Place p, int tile, out vec4 c[4]) {
    vec4 v[4][GROUPS];
    load(frame[0], p.luma + tile * 4 * g.luma_pitch, g.luma_pitch, 4, 1,
         CENTRE_EVEN, v);
    [[unroll]] for (int r = 0; r < 4; ++r) {
        c[r] = across(v[r][0]);
    }
}

// The luma of the 8 candidates around v, at half a pixel's distance: they lie in
// three planes. In the order of ring().
void luma_around(uvec2 base, Place p, ivec2 v, out float sums[8]) {
    const int diagonal = luma_at(p, v - 1), vertical = luma_at(p, v - ivec2(0, 1)),
              horizontal = luma_at(p, v - ivec2(1, 0));
    [[unroll]] for (int i = 0; i < 8; ++i) {
        sums[i] = 0.0;
    }
    [[dont_unroll]] for (int n = 0; n < HIGH; ++n) {
        const int below = n * 4 * g.luma_pitch;
        vec4 c[4], a[WINDOW_ROWS], b[WINDOW_ROWS];
        load_centre(p, n, c);
        load_window(base, diagonal + below, 5, 1, a, b);
        ADD(sums[4], a, 0);
        ADD(sums[5], a, 1);
        ADD(sums[6], b, 0);
        ADD(sums[7], b, 1);
        load_window(base, vertical + below, 5, 0, a, b);
        ADD(sums[0], a, 0);
        ADD(sums[1], a, 1);
        load_window(base, horizontal + below, 4, 1, a, b);
        ADD(sums[2], a, 0);
        ADD(sums[3], b, 0);
    }
}

// The same for the 6 of HEX, in two planes.
void luma_hexagon(uvec2 base, Place p, ivec2 v, out float sums[8]) {
    const int whole = luma_at(p, v - ivec2(2, 0)), between = luma_at(p, v - ivec2(1, 2));
    [[unroll]] for (int i = 0; i < 8; ++i) {
        sums[i] = 0.0;
    }
    [[dont_unroll]] for (int n = 0; n < HIGH; ++n) {
        const int below = n * 4 * g.luma_pitch;
        vec4 c[4], a[WINDOW_ROWS], b[WINDOW_ROWS];
        load_centre(p, n, c);
        load_window(base, between + below, 6, 1, a, b);
        ADD(sums[5], a, 0);
        ADD(sums[1], a, 2);
        ADD(sums[4], b, 0);
        ADD(sums[2], b, 2);
        load_window(base, whole + below, 4, 2, a, b);
        ADD(sums[0], a, 0);
        ADD(sums[3], b, 0);
    }
}

// 4 rows, transformed.
void load_rows(uvec2 base, int at, out vec4 rows[4]) {
    vec4 v[4][GROUPS];
    load(base, at, g.luma_pitch, 4, 1, v);
    [[unroll]] for (int r = 0; r < 4; ++r) {
        rows[r] = across(v[r][0]);
    }
}

// The luma of the 5 candidates at v and below it, a pixel apart. Each tile's lower
// rows are the next one's upper ones.
#define SIDE_BY_SIDE 5
void luma_column(uvec2 base, Place p, ivec2 v, out float sums[SIDE_BY_SIDE]) {
    const int at = luma_at(p, v);
    vec4 rows[8], more[4];
    load_rows(base, at, more);
    [[unroll]] for (int y = 0; y < SIDE_BY_SIDE; ++y) {
        sums[y] = 0.0;
    }
    [[dont_unroll]] for (int n = 0; n < HIGH; ++n) {
        vec4 c[4];
        [[unroll]] for (int r = 0; r < 4; ++r) {
            rows[r] = more[r];
        }
        load_centre(p, n, c);
        load_rows(base, at + (n + 1) * 4 * g.luma_pitch, more);
        [[unroll]] for (int r = 0; r < 4; ++r) {
            rows[4 + r] = more[r];
        }
        [[unroll]] for (int y = 0; y < SIDE_BY_SIDE; ++y) {
            ADD(sums[y], rows, y);
        }
    }
}
#endif

// A 4x4 tile at `at`.
float compare(vec4 centre[4][GROUPS], uvec2 base, int at) {
    vec4 v[4][GROUPS];
    load(base, at, g.luma_pitch, 4, 1, v);
    return tile_sad(centre[0][0] - v[0][0], centre[1][0] - v[1][0],
                    centre[2][0] - v[2][0], centre[3][0] - v[3][0]);
}

void load_luma(Place p, int tile, out vec4 v[4][GROUPS]) {
    load(frame[0], p.luma + tile * 4 * g.luma_pitch, g.luma_pitch, 4, 1,
         CENTRE_EVEN, v);
}

// This thread's chroma, rows of a tile by rows of a tile.
void load_chroma(uvec2 base, int at, out vec4 v[MAX_HIGH][4][GROUPS]) {
    [[unroll]] for (int n = 0; n < HIGH; ++n) {
        load(base, at + n * CHROMA_ROWS_PER_TILE * g.chroma_pitch, g.chroma_pitch,
             CHROMA_ROWS_PER_TILE, CHROMA_GROUPS, true, v[n]);
    }
}

float chroma_sad(vec4 a[MAX_HIGH][4][GROUPS], vec4 b[MAX_HIGH][4][GROUPS]) {
    float sum = 0.0;
    [[unroll]] for (int n = 0; n < HIGH; ++n) {
        [[unroll]] for (int r = 0; r < CHROMA_ROWS_PER_TILE; ++r) {
            [[unroll]] for (int i = 0; i < CHROMA_GROUPS; ++i) {
                sum += sum4(abs(a[n][r][i] - b[n][r][i]));
            }
        }
    }
    return sum;
}

#if defined(IO_U16)
#define PACK(v) uint(v)
#define UNPACK(v) (v)
#define SUM_T uint
uint to_sad(uint v) { return v; }
#else
#define PACK(v) floatBitsToUint(v)
#define UNPACK(v) uintBitsToFloat(v)
#define SUM_T float
// The 16-bit scale, as MVUtensils has it for float clips. Luma and chroma of a block have no
// more than that each, unless samples are beyond 0 to 1.
uint to_sad(float v) {
    v *= 65535.0;
    return v > 0.0 ? uint(min(v, BLK > 64 ? 2147450880.0 : 1073676288.0) + 0.5) : 0u;
}
#endif

#define NONE 0xFFFFFFFFu
#define NOTHING 0x80008000u // a vector no block can have

// What a thread's n-th portion adds to its part of a sum.
uint add_portion(int n, uint so_far, float more) {
    return PACK(n == 0 ? SUM_T(more) : UNPACK(so_far) + SUM_T(more));
}

// The sum of two costs. Those of blocks of 128 can pass 32 bits, and then they are NONE,
// which in MVUtensils still differ. That takes SADs near the largest there are.
uint plus(uint a, uint b) { return BLK > 64 ? a + min(b, NONE - a) : a + b; }

// floor(share * sad / 256) without leaving 32 bits.
uint penalty(uint share, uint v) {
    return share * (v >> 8) + ((share * (v & 255u)) >> 8);
}

// 8 candidates per block of the group: the vector, the SAD, and the cost so far,
// NONE for one that is out. Then their luma and chroma, NONE while unknown.
OF_BLOCK uint cand[8 * BLOCKS];
OF_BLOCK uint sad[8 * BLOCKS];
OF_BLOCK uint cost[8 * BLOCKS];
#ifndef ONE_BLOCK_EACH
shared uint luma_of[8 * BLOCKS];
shared uint chroma_of[8 * BLOCKS];
shared uint part[8 * THREADS]; // block, candidate, thread
#endif

void sync() {
    memoryBarrierShared();
    barrier();
}

#ifndef ONE_BLOCK_EACH
// Adds a candidate's luma or chroma to its SAD, and with `share` 256ths on top to
// its cost.
void account(int c, uint v, uint share) {
    sad[c] += v;
    cost[c] = plus(cost[c], plus(v, penalty(share, v)));
}

// Whether a pass measures candidate c. Chroma only counts where luma can still win.
bool wanted(int c, bool chroma, uint limit) {
    return cost[c] < limit && (chroma ? chroma_of[c] : luma_of[c]) == NONE;
}

// The first half of adding up the threads' parts of 8 candidates: afterwards each
// has no more than 8 left. The next step has to wait before it writes new ones.
void gather(int block, int lane) {
    sync();
    if (LANES > 8) {
        const int first = block * 8 * LANES;
        SUM_T s = SUM_T(0);
        [[unroll]] for (int i = 0; i < 8; ++i) {
            s += UNPACK(part[first + lane * 8 + i]);
        }
        sync();
        part[first + lane] = PACK(s);
        sync();
    }
}

uint gathered(int block, int i) {
    const int left = LANES > 8 ? LANES / 8 : LANES;
    SUM_T s = SUM_T(0);
    [[unroll]] for (int k = 0; k < 8; ++k) {
        if (k < left) {
            s += UNPACK(part[block * 8 * LANES + i * left + k]);
        }
    }
    return to_sad(s);
}

// Adds up every candidate a pass has measured. Candidate i is thread i % LANES's.
void add_up(int block, int lane, bool chroma, uint limit, uint share) {
    gather(block, lane);
    [[unroll]] for (int i = lane; i < 8; i += LANES) {
        const int c = block * 8 + i;
        if (wanted(c, chroma, limit)) {
            const uint v = gathered(block, i);
            if (chroma) {
                chroma_of[c] = v;
            } else {
                luma_of[c] = v;
            }
            account(c, v, share);
        }
    }
    sync();
}

#ifdef WITH_WINDOWS
// The luma of the candidates up to 2 pixels around where a coarse level's rings are.
shared uint near_centre[SIDE_BY_SIDE * SIDE_BY_SIDE * BLOCKS];

int near_place(int block, ivec2 v, ivec2 centre) {
    const ivec2 d = v - centre + SIDE_BY_SIDE / 2;
    return (block * SIDE_BY_SIDE + d.x) * SIDE_BY_SIDE + d.y;
}
#endif

// What a step's candidates are, the same for all blocks of a group.
#define ANY 0
#define RING 1 // the 8 nearest, at half a pixel's distance
#define HEXAGON_AROUND 2
#define FIRST_RING 3 // of a coarse level's two
#define SECOND_RING 4

// Completes the SADs and costs of a block's candidates below `limit`. `memory` is
// the one this thread holds of the block's seen[], NONE in x for nothing. `whole`
// means that all of the pattern around `middle` is within bounds.
void measure(uvec2 base, Place all_of, int block, int lane, uint limit, uint share,
             uvec4 memory, int pattern, bool whole, ivec2 middle) {
    const int first = block * 8;
    const bool rings = TOGETHER == TWO_RINGS && pattern >= FIRST_RING;
#ifdef WITH_WINDOWS
    if (rings && pattern == FIRST_RING) {
        // Every block goes through the loop: the whole group has to meet at each of
        // its barriers.
        [[dont_unroll]] for (int x = 0; x < SIDE_BY_SIDE; ++x) {
            const ivec2 v = middle + ivec2(x, 0) - SIDE_BY_SIDE / 2;
            for (int m = 0; m < PORTIONS; ++m) {
                float sums[SIDE_BY_SIDE];
                [[unroll]] for (int y = 0; y < SIDE_BY_SIDE; ++y) {
                    sums[y] = 0.0;
                }
                if (whole) {
                    luma_column(base, portion(all_of, m), v, sums);
                }
                [[unroll]] for (int y = 0; y < 8; ++y) {
                    const int i = (first + y) * LANES + lane;
                    part[i] = add_portion(
                        m, part[i], y < SIDE_BY_SIDE ? sums[min(y, SIDE_BY_SIDE - 1)] : 0.0);
                }
            }
            gather(block, lane);
            [[unroll]] for (int y = lane; y < SIDE_BY_SIDE; y += LANES) {
                near_centre[near_place(block, v + ivec2(0, y), middle)] =
                    gathered(block, y);
            }
            sync();
        }
    }
#endif
    [[unroll]] for (int c = lane; c < 8; c += LANES) {
        luma_of[first + c] = NONE;
#ifdef WITH_WINDOWS
        if (rings && whole && cost[first + c] != NONE) {
            const ivec2 v = unpack_vector(cand[first + c]);
            luma_of[first + c] = near_centre[near_place(block, v, middle)];
        }
#endif
        chroma_of[first + c] = NONE;
    }
    sync();
    if (REMEMBER != 0 || rings) {
        if (memory.x != NOTHING) {
            [[unroll]] for (int c = block * 8; c < block * 8 + 8; ++c) {
                if (cost[c] != NONE && cand[c] == memory.x) {
                    atomicMin(luma_of[c], memory.y);
                    atomicMin(chroma_of[c], memory.z);
                }
            }
        }
        sync();
        [[unroll]] for (int i = lane; i < 8; i += LANES) {
            const int c = block * 8 + i;
            if (luma_of[c] != NONE) {
                account(c, luma_of[c], share);
            }
            if (chroma_of[c] != NONE) {
                account(c, chroma_of[c], share);
            }
        }
        sync();
    }
    for (int m = 0; m < PORTIONS; ++m) {
        const Place p = portion(all_of, m);
        float sums[8];
        int left = 0;
        [[unroll]] for (int c = 0; c < 8; ++c) {
            sums[c] = 0.0;
            left += int(wanted(first + c, false, limit));
        }
#ifdef WITH_WINDOWS
        if (TOGETHER == HALF_PEL && whole && left > 3 && pattern == RING) {
            luma_around(base, p, middle, sums);
            left = 0;
        } else if (TOGETHER == HALF_PEL && whole && left > 3 &&
                   pattern == HEXAGON_AROUND) {
            luma_hexagon(base, p, middle, sums);
            left = 0;
        }
#endif
        [[dont_unroll]] for (int n = 0; n < HIGH && left > 0; ++n) {
            vec4 centre[4][GROUPS];
            load_luma(p, n, centre);
            [[dont_unroll]] for (int c = 0; c < 8; ++c) {
                if (wanted(first + c, false, limit)) {
                    const ivec2 v = unpack_vector(cand[first + c]);
                    const float more =
                        compare(centre, base, luma_at(p, v) + n * 4 * g.luma_pitch);
                    [[unroll]] for (int k = 0; k < 8; ++k) {
                        sums[k] += k == c ? more : 0.0;
                    }
                }
            }
        }
        [[unroll]] for (int c = 0; c < 8; ++c) {
            const int i = (first + c) * LANES + lane;
            part[i] = add_portion(m, part[i], sums[c]);
        }
    }
    add_up(block, lane, false, limit, share);
    if (CHROMA != 0) {
        bool any_wanted = false;
        [[unroll]] for (int c = 0; c < 8; ++c) {
            any_wanted = any_wanted || wanted(first + c, true, limit);
            part[(first + c) * LANES + lane] = PACK(0.0);
        }
        if (any_wanted) {
            for (int m = 0; m < PORTIONS; ++m) {
                const Place p = portion(all_of, m);
                vec4 centre[MAX_HIGH][4][GROUPS];
                load_chroma(frame[0], p.chroma, centre);
                [[dont_unroll]] for (int c = 0; c < 8; ++c) {
                    if (wanted(first + c, true, limit)) {
                        const ivec2 v = unpack_vector(cand[first + c]);
                        vec4 other[MAX_HIGH][4][GROUPS];
                        load_chroma(base, chroma_at(p, v), other);
                        const int i = (first + c) * LANES + lane;
                        part[i] = add_portion(m, part[i], chroma_sad(centre, other));
                    }
                }
            }
        }
        add_up(block, lane, true, limit, share);
    }
}

#endif

// Not clamp(): on the smallest levels lo can be above hi - 1, and hi - 1 wins.
ivec2 inside(ivec2 v, ivec2 lo, ivec2 hi) { return min(max(v, lo), hi - 1); }

// A block's vectors stay within lo <= v < hi.
void bounds(ivec2 b, out ivec2 lo, out ivec2 hi) {
    const ivec2 p = b * ivec2(STEP_X, STEP_Y);
    const ivec2 reach = ivec2(g.reach_x, g.reach_y);
    lo = -((p + reach) << g.pel_shift);
    hi = (ivec2(g.width, g.height) - p - BLK + reach) << g.pel_shift;
}

// The at-th block on the list, or -1. Checked for the same reason as in word_of(): a wrong
// number would choose a frame that does not exist.
int listed(uint at) {
    const uint id =
        at < list.head[pc.from].count ? list.item[uint(pc.from_at) + at] : NONE;
    return id < uint(g.nbx * g.nby * pc.directions) ? int(id) : -1;
}

// Puts up to three blocks on the list of the next step, those that are not -1.
void enlist(ivec3 id) {
    const uvec3 on = uvec3(greaterThanEqual(id, ivec3(0)));
    const uint n = on.x + on.y + on.z;
    if (n == 0u) {
        return;
    }
    const uint at = atomicAdd(list.head[pc.to].count, n);
    if (on.x != 0u) {
        list.item[uint(pc.to_at) + at] = uint(id.x);
    }
    if (on.y != 0u) {
        list.item[uint(pc.to_at) + at + on.x] = uint(id.y);
    }
    if (on.z != 0u) {
        list.item[uint(pc.to_at) + at + on.x + on.y] = uint(id.z);
    }
    // A group more for every per_group-th block.
    const uint per_group = uint(pc.per_group);
    const uint groups =
        (at + n + per_group - 1u) / per_group - (at + per_group - 1u) / per_group;
    if (groups > 0u) {
        atomicAdd(list.head[pc.to].groups_x, groups);
    }
}
#endif

// ---------------------------------------------------------------------------
// Searching
// ---------------------------------------------------------------------------

#ifdef WITH_SEARCH
struct Best {
    ivec2 v;
    uint sad, cost;
};

struct Search {
    uvec2 reference; // the frame
    Place place;
    int at;          // the block's first candidate
    int block, lane; // of the group, of the block
    ivec2 lo, hi;
    ivec2 predictor;
    uint lambda;
};

// A search's steps, 8 candidates at most each.
#define DONE 0
#define START 8 // measures the starting points; Recalculate has only one
#define RINGS 1 // rings 1 to range around where it began
#define HEXAGON 2 // around the best
#define TURN 3 // the hexagon moved on, range / 2 - 1 times: its three new corners
#define LAST_RING 4 // around the best
#define CROSS 5 // the wide search around no motion, or UNEVEN: a cross,
#define GRID 6 // hexagons of 16 with a growing radius, then like HEXAGON
#define AGAIN 7 // and at pel 2 one more ring
struct Step {
    int kind;
    int i, first;
    int range;
    bool wide;
};

#ifdef ENTRY_FINISH
const bool WITH_CROSS = true;
#else
const bool WITH_CROSS = SEARCH == UNEVEN;
#endif

// The first step behind the starting points, if there is one, on a level of `rings` or not.
Step first_step(bool any, bool rings) {
    const bool uneven = SEARCH == UNEVEN && !rings;
    return Step(!any          ? DONE
                : rings       ? RINGS
                : uneven      ? CROSS
                : g.range > 1 ? HEXAGON
                              : LAST_RING,
                uneven ? 0 : 1, 0, g.range, false);
}

Step next_step(Step s) {
    if (s.kind == RINGS) {
        s.first += 8;
        if (s.first == 8 * s.i) {
            s.first = 0;
            ++s.i;
        }
        s.kind = s.i > s.range ? DONE : RINGS;
    } else if (s.kind == HEXAGON || s.kind == TURN) {
        s.i = s.kind == HEXAGON ? 1 : s.i + 1;
        s.kind = s.i < s.range / 2 ? TURN : LAST_RING;
#ifdef ENTRY_FINISH
    } else if (s.kind == LAST_RING && s.wide && g.pel_shift > 0) {
        s.kind = AGAIN;
#endif
    } else if (WITH_CROSS && s.kind == CROSS) {
        s.first += 8;
        if (s.first >= s.range) {
            s.first = 0;
            ++s.i;
        }
        if (s.i == 2) {
            s = Step(GRID, 1, 0, s.range, SEARCH != UNEVEN || s.wide);
        }
    } else if (WITH_CROSS && s.kind == GRID) {
        s.i += s.first / 8;
        s.first = 8 - s.first;
        if (s.i > max(s.range / 4, 1)) {
            s.kind = s.range > 1 ? HEXAGON : LAST_RING;
        }
    } else {
        s.kind = DONE;
    }
    return s;
}

const ivec2 HEX[6] = ivec2[](ivec2(-2, 0), ivec2(-1, 2), ivec2(1, 2), ivec2(2, 0),
                             ivec2(1, -2), ivec2(-1, -2));
const ivec2 HEX16[16] = ivec2[](
    ivec2(-4, 2), ivec2(-4, 1), ivec2(-4, 0), ivec2(-4, -1), ivec2(-4, -2),
    ivec2(4, -2), ivec2(4, -1), ivec2(4, 0), ivec2(4, 1), ivec2(4, 2), ivec2(2, 3),
    ivec2(0, 4), ivec2(-2, 3), ivec2(-2, -3), ivec2(0, -4), ivec2(2, -3));

// The k-th of the 8 * r positions at distance r, in MVUtensils' order: the sides,
// then the corners.
ivec2 ring(int r, int k) {
    const int side = 4 * r - 2;
    const int far = (k & 1) == 0 ? -r : r;
    if (k < side) {
        return ivec2(k / 2 - r + 1, far);
    }
    if (k < 2 * side) {
        return ivec2(far, (k - side) / 2 - r + 1);
    }
    return ivec2(k < 2 * side + 2 ? -r : r, far);
}

// Candidate c of a step. False when the step has fewer.
bool candidate(Step s, int c, int way, ivec2 centre, ivec2 best, out ivec2 v) {
    if (s.kind == RINGS) {
        v = centre + ring(s.i, s.first + c);
        return true;
    }
    if (s.kind == HEXAGON) {
        v = best + HEX[min(c, 5)];
        return c < 6;
    }
    if (s.kind == TURN) {
        v = best + HEX[(way + 5 + c) % 6];
        return way >= 0 && c < 3;
    }
    const ivec2 middle = SEARCH == UNEVEN && !s.wide ? centre : ivec2(0);
    if (WITH_CROSS && s.kind == CROSS) {
        const int d = 1 + s.first + (c & 6);
        const int e = (c & 1) == 0 ? -d : d;
        v = middle + (s.i == 0 ? ivec2(e, 0) : ivec2(0, e));
        return d < s.range;
    }
    if (WITH_CROSS && s.kind == GRID) {
        v = middle + s.i * HEX16[s.first + c];
        return true;
    }
    v = best + ring(1, c);
    return true;
}

// Which of the hexagon's sides a step's winner is on, -1 without one.
int way_of(Step s, int way, int winner) {
    return winner < 0 ? -1 : s.kind == TURN ? (way + 5 + winner) % 6 : winner;
}

// What distance from the predictor costs. Past 31 bits it stays there: no block
// has a SAD that large, so such a candidate loses either way.
uint distance_cost(uint lambda, ivec2 from, ivec2 to) {
    const ivec2 d = from - to;
    uint hi, lo;
    umulExtended(lambda, uint(d.x * d.x + d.y * d.y), hi, lo);
    const uint most = BLK > 64 ? NONE : 0x7FFFFFFFu;
    return hi > most >> 24 ? most : (hi << 24) | (lo >> 8);
}

#ifndef ONE_BLOCK_EACH
// A step's candidates that can still beat the best.
void propose(Search s, Step step, bool live, int way, ivec2 centre, Best best) {
    [[unroll]] for (int c = s.lane; c < 8; c += LANES) {
        ivec2 v;
        const bool there = candidate(step, c, way, centre, best.v, v);
        const uint far = distance_cost(s.lambda, s.predictor, v);
        const bool on = live && there && all(greaterThanEqual(v, s.lo)) &&
                        all(lessThan(v, s.hi)) && far < best.cost;
        cand[s.at + c] = pack_vector(v);
        sad[s.at + c] = 0u;
        cost[s.at + c] = on ? far : NONE;
    }
    sync();
}

int pattern_of(Step step) {
#ifdef WITH_WINDOWS
    if (TOGETHER == TWO_RINGS && step.kind == RINGS) {
        return step.i == 1 ? FIRST_RING : SECOND_RING;
    }
    if (TOGETHER == HALF_PEL && step.kind == HEXAGON) {
        return HEXAGON_AROUND;
    }
    if (TOGETHER == HALF_PEL && step.kind == LAST_RING) {
        return RING;
    }
#endif
    return ANY;
}

// Whether all of a pattern around v is within bounds.
bool is_whole(Search s, int pattern, ivec2 v) {
    const int reach = pattern == RING ? 1 : 2;
    return pattern != ANY && all(greaterThanEqual(v - reach, s.lo)) &&
           all(lessThan(v + reach, s.hi));
}

// Keeps the cheapest, the first of equals. Returns its place, -1 if none was better.
int pick(Search s, inout Best best) {
    int winner = -1;
    [[dont_unroll]] for (int c = 0; c < 8; ++c) {
        const uint of_this = cost[s.at + c];
        if (of_this < best.cost) {
            best.cost = of_this;
            winner = c;
        }
    }
    if (winner >= 0) {
        best.v = unpack_vector(cand[s.at + winner]);
        best.sad = sad[s.at + winner];
    }
    sync();
    return winner;
}
#endif
#endif

// ---------------------------------------------------------------------------
// A block's turn
// ---------------------------------------------------------------------------

#if defined(WITH_TURNS) || defined(ENTRY_PREDICT)
// floor(a * b / d) and the remainder, for a quotient of 32 bits. Only blocks of 128 have
// a d of 2^31 or more.
uint multiply_divide(uint a, uint b, uint d, out uint rest) {
    uint hi, lo;
    umulExtended(a, b, hi, lo);
    for (int i = 0; i < 32; ++i) {
        const bool carry = BLK > 64 && hi >> 31 != 0u;
        hi = (hi << 1) | (lo >> 31);
        lo <<= 1;
        if (carry || hi >= d) {
            hi -= d;
            lo |= 1u;
        }
    }
    rest = hi;
    return lo;
}

// g.lambda * (g.lsad / (g.lsad + sad / 2))^2, rounded down: a bad prediction binds less.
uint relaxed_lambda(int row, uint sad) {
    if (row == 0) {
        return 0u;
    }
    const uint l = uint(g.lsad), d = max(l + (sad >> 1), 1u);
    uint rest, unused;
    const uint once = multiply_divide(uint(g.lambda), l, d, rest);
    const uint more = multiply_divide(rest, l, d, unused);
    // (once * l + more) / d
    const uint twice = multiply_divide(once, l, d, rest);
    return twice + uint(rest + more >= d);
}
#endif

#ifdef WITH_TURNS
int scan_direction(int row) { return MEANDER != 0 && (row & 1) != 0 ? -1 : 1; }

// The serial scan clips the global vector to each block's bounds and hands the
// clipped one on, so what a block gets depends on the blocks before it.
ivec2 global_at(int direction, ivec2 b, ivec2 lo, ivec2 hi) {
    const ivec2 all_over = global_vector[direction] << g.pel_shift;
    const ivec2 low = -(ivec2(g.reach_x, g.reach_y) << g.pel_shift);
    const int last =
        ((g.width - (g.nbx - 1) * STEP_X - BLK + g.reach_x) << g.pel_shift) - 1;
    const ivec2 v = max(all_over, low);
    const int before = min(v.x, last);
    const int x = b.y == 0                    ? v.x
                  : scan_direction(b.y) < 0 ? max(before, lo.x)
                                            : max(before, low.x);
    return min(ivec2(x, v.y), hi - 1);
}

int median(int a, int b, int c) { return max(min(a, b), min(max(a, b), c)); }

// Marks the blocks that are not -1 for the next round, and lists them, once each.
void hand_on(ivec3 id) {
    const uint next = uint(pc.round + 1);
#ifdef ENTRY_FINISH
    [[unroll]] for (int i = 0; i < 3; ++i) {
        if (id[i] >= 0) {
            state[id[i]].stamp = next;
        }
    }
#else
    // Together, so that they wait for memory once.
    uvec3 before = uvec3(next);
    if (id.x >= 0) {
        before.x = atomicExchange(state[id.x].stamp, next);
    }
    if (id.y >= 0) {
        before.y = atomicExchange(state[id.y].stamp, next);
    }
    if (id.z >= 0) {
        before.z = atomicExchange(state[id.z].stamp, next);
    }
    id = mix(id, ivec3(-1), equal(before, uvec3(next)));
    if (pc.per_group > 0) {
        enlist(id);
    } else if (any(greaterThanEqual(id, ivec3(0)))) {
        atomicMax(list.head[pc.to].groups_x, uint(pc.directions));
    }
#endif
}

struct Turn {
    int id; // block + nbx * nby * direction
    ivec2 b;
    int record;
    bool live;
};

Turn turn(int id, bool live) {
    const ivec2 b = ivec2(id % g.nbx, id / g.nbx % g.nby);
    return Turn(id, b, g.vec_at + id / g.nbx * g.vec_pitch + b.x, live);
}

// What a block's first thread tells the others about its search.
struct Note {
    uint predictor, lambda;
    uint fresh; // a bit per starting point that is not one of those before it
    uint v, sad, cost; // where the refinement starts
    bool moved; // it did not start there last time
};
OF_BLOCK Note note[BLOCKS];

// What the block's first thread read when its turn began: trips to memory are what
// a turn waits for, so everything it needs comes at once.
Block mine;
uvec2 last;

#ifndef ONE_BLOCK_EACH
// Each of the first SEEN threads holds one of the vectors the block has measured.
uvec4 recall(Turn t, int lane, out uint steps) {
    steps = 0u;
    uvec4 memory = uvec4(NOTHING, NONE, NONE, 0u);
    if (REMEMBER != 0) {
        steps = state[t.id].steps;
        if (lane < SEEN) {
            const uvec4 m = seen[t.id * SEEN + lane];
            memory = t.live && uint(lane) < 8u * steps ? m : memory;
        }
    }
    return memory;
}

// Keeps what a step measured. The first four steps fill all places; later ones
// only take those they need.
void remember(Turn t, Search s, uint steps, bool measured) {
    if (REMEMBER != 0 && t.live && s.lane < 8) {
        const int c = s.at + s.lane;
        const bool new_one = measured && cost[c] != NONE && luma_of[c] != NONE;
        if (new_one || steps < uint(SEEN / 8)) {
            seen[t.id * SEEN + int(steps % uint(SEEN / 8)) * 8 + s.lane] =
                new_one ? uvec4(cand[c], luma_of[c], chroma_of[c], 0u)
                        : uvec4(NOTHING, NONE, NONE, 0u);
        }
        if (s.lane == 0) {
            state[t.id].steps = steps + 1u;
        }
    }
}

#endif

// Which neighbours a block has: the one before it in the scan, above it, and the
// lower diagonal one, where the scan is not yet; in the last row the upper one.
struct Around {
    int way; // the scan's
    bool before, above, below, beyond;
};

Around around(ivec2 b) {
    Around a;
    a.way = scan_direction(b.y);
    a.before = a.way > 0 ? b.x > 0 : b.x < g.nbx - 1;
    a.above = b.y > 0;
    const bool after = a.way > 0 ? b.x < g.nbx - 1 : b.x > 0;
    a.below = after && b.y < g.nby - 1;
    a.beyond = after && b.y == g.nby - 1 && a.above;
    return a;
}

// The starting points, in the serial order: zero, the global vector, the
// predictor, then the median, the block before, the one above and the diagonal one,
// those with a zero vector where there is none. None is measured twice, nor one that
// was before.
void starting_points(Turn t, Search s, bool first, uvec2 side, uvec2 above, uvec2 ahead) {
    ivec2 v[7];
    v[0] = ivec2(0);
    v[1] = global_at(t.id / (g.nbx * g.nby), t.b, s.lo, s.hi);
    v[4] = inside(unpack_vector(side.x), s.lo, s.hi);
    v[5] = inside(unpack_vector(above.x), s.lo, s.hi);
    v[6] = inside(unpack_vector(ahead.x), s.lo, s.hi);
    v[3] = t.b.y == 0 ? v[4]
                      : ivec2(median(v[4].x, v[5].x, v[6].x),
                              median(v[4].y, v[5].y, v[6].y));
    uint lambda;
    if (g.top != 0) {
        const uint worst =
            t.b.y == 0 ? side.y : max(side.y, max(above.y, ahead.y));
        v[2] = v[3];
        lambda = relaxed_lambda(t.b.y, worst);
    } else {
        v[2] = inside(unpack_vector(mine.predicted.x), s.lo, s.hi);
        lambda = mine.lambda;
    }

    const bool all_new = first || g.top != 0;
    uint fresh_ones = 0u;
    [[unroll]] for (int i = 0; i < 8; ++i) {
        const ivec2 u = v[min(i, 6)];
        bool fresh = i < 7;
        [[unroll]] for (int j = 0; j < min(i, 7); ++j) {
            fresh = fresh && v[j] != u;
        }
        uint before_sad = 0u;
        bool on = t.live && fresh && (i > 2 || all_new);
        if (i > 2 && on && !all_new) {
            [[unroll]] for (int j = 0; j < 4; ++j) {
                const uvec2 k = mine.known[j];
                if (k.x == pack_vector(u)) {
                    before_sad = k.y;
                    on = false;
                }
            }
        }
        cand[s.at + i] = pack_vector(u);
        sad[s.at + i] = before_sad;
        cost[s.at + i] = on ? 0u : NONE;
        fresh_ones |= uint(fresh) << i;
    }
    note[s.block] = Note(pack_vector(v[2]), lambda, fresh_ones, 0u, 0u, NONE, false);
}

#ifndef ONE_BLOCK_EACH
// Reads them. One thread does, as neighbours can change meanwhile and a block's
// threads have to agree.
void read_starting_points(Turn t, Search s, bool first) {
    const Around a = around(t.b);
    mine = state[t.id];
    last = vectors[t.record];
    const uvec2 side = vectors[t.record - (a.before ? a.way : 0)];
    const uvec2 above = vectors[t.record - (a.above ? g.vec_pitch : 0)];
    const uvec2 below = state[t.id + (a.below ? g.nbx + a.way : 0)].predicted;
    const uvec2 beyond = vectors[t.record - (a.beyond ? g.vec_pitch - a.way : 0)];
    starting_points(t, s, first, a.before ? side : uvec2(0u), a.above ? above : uvec2(0u),
                    a.below ? below : a.beyond ? beyond : uvec2(0u));
}
#endif

// Where the refinement starts: the cheapest starting point. The same one at the
// same cost as last time leads to the same result, so that one stands.
void choose_start(Turn t, Search s, bool first) {
    const uint fresh = note[s.block].fresh;
    const bool all_new = first || g.top != 0;
    Best best;
    if (all_new) {
        best = Best(ivec2(0), sad[s.at], plus(sad[s.at], penalty(PZERO, sad[s.at])));
        const uint of_global = (fresh & 2u) != 0u ? sad[s.at + 1] : sad[s.at];
        const uint global_cost = plus(of_global, penalty(PGLOBAL, of_global));
        if (global_cost < best.cost) {
            best = Best(unpack_vector(cand[s.at + 1]), of_global, global_cost);
        }
        const uint of_predictor = (fresh & 4u) != 0u            ? sad[s.at + 2]
                                  : cand[s.at + 2] == cand[s.at] ? sad[s.at]
                                                             : of_global;
        if (of_predictor < best.cost) {
            best = Best(unpack_vector(cand[s.at + 2]), of_predictor, of_predictor);
        }
        state[t.id].fixed_best = uvec2(pack_vector(best.v), best.sad);
        state[t.id].fixed_cost = best.cost;
    } else {
        best = Best(unpack_vector(mine.fixed_best.x), mine.fixed_best.y,
                    mine.fixed_cost);
    }
    const ivec2 predictor = unpack_vector(note[s.block].predictor);
    [[unroll]] for (int i = 0; i < 4; ++i) {
        const bool counts = (fresh & (8u << i)) != 0u;
        const uint v = cand[s.at + 3 + i], this_sad = sad[s.at + 3 + i];
        const uint this_cost =
            plus(distance_cost(note[s.block].lambda, predictor, unpack_vector(v)), this_sad);
        if (counts && this_cost < best.cost) {
            best = Best(unpack_vector(v), this_sad, this_cost);
        }
        if (counts || first) {
            state[t.id].known[i] =
                counts ? uvec2(v, this_sad) : uvec2(NOTHING, 0u);
        }
    }
    const uvec2 start = uvec2(pack_vector(best.v), best.cost);
    note[s.block].moved = all_new || start != mine.start;
    note[s.block].v = start.x;
    note[s.block].sad = best.sad;
    note[s.block].cost = start.y;
    state[t.id].start = start;
}

#ifndef ONE_BLOCK_EACH
// Stores a result, and passes the turn to the blocks that look at it.
void store(Turn t, Best best) {
    const uvec2 result = uvec2(pack_vector(best.v), best.sad);
    vectors[t.record] = result;
    if (result.x == last.x && (g.top == 0 || result.y == last.y)) {
        return;
    }
    const int row = t.id - t.b.x;
    const int side = t.b.x + scan_direction(t.b.y);
    // The last row's diagonal neighbour is above it.
    const int below = t.b.x - scan_direction(g.nby - 1);
    const bool diagonal = t.b.y == g.nby - 2 && below >= 0 && below < g.nbx;
    hand_on(ivec3(side >= 0 && side < g.nbx ? row + side : -1,
                  t.b.y < g.nby - 1 ? t.id + g.nbx : -1,
                  diagonal ? row + g.nbx + below : -1));
}

#ifndef ENTRY_FINISH
// The end of a block's turn.
void conclude(Turn t, Best best) {
    state[t.id].found = best.sad;
    state[t.id].cost = best.cost;
    if (best.sad > uint(g.badsad) && t.id % (g.nbx * g.nby) > 1) {
        atomicMax(list.head[pc.finish].groups_x, uint(pc.directions));
    }
    store(t, best);
}
#endif
#endif
#endif
