// BoxBlur over 5x5, several times: ACROSS passes across, then DOWN passes down, each
// rounded. Goes after tile.glsl. The includer defines ACROSS and DOWN, BLURS for the
// highest they can be, and HALO, the rows and columns around what is needed: two more
// than all the blurs reach. LANES is 128.
//
// Ported from BoxBlur (https://github.com/dnjulek/vapoursynth-zip, Copyright (c) 2024
// Julek), which has the MIT licence, whose text is the same as in this repository's
// LICENSE-MIT.

// Takes all rows but the first and the last.
void blur(inout float v[ROWS]) {
    const int pairs = ROWS / 2 - 1;
    // Across, the tile is turned: a lane takes 15 columns of two rows, as running
    // sums need fewer reads and additions than each sample's own. The tile's first
    // column stays out: a gradient there has no left neighbour, so it can be
    // anything, and a huge value takes the digits of all that follow in the sum.
    const int parts = 8, columns = 15, reach = 2 * BLURS;
    const int turned = PAD + lane / parts * LANES + 1 + lane % parts * columns;
    const bool busy = lane < parts * pairs;
    if (ACROSS > 0) {
        PAIR line[columns + 2 * reach];
        barrier();
        [[unroll]] for (int i = 0; i < pairs; ++i) {
            tile[PAD + i * LANES + lane] = PAIR(v[2 * i + 1], v[2 * i + 2]);
        }
        barrier();
        if (busy) {
            [[unroll]] for (int k = 0; k < columns + 2 * reach; ++k) {
                line[k] = tile[turned + k];
            }
        }
        barrier();
        if (busy) {
            [[unroll]] for (int n = 0; n < BLURS; ++n) {
                if (n >= ACROSS) break;
                PAIR sum = line[0] + line[1] + line[2] + line[3];
                [[unroll]] for (int k = 0; k < columns + 2 * reach - 4 - 4 * n; ++k) {
                    const PAIR first = line[k];
                    sum += line[k + 4];
                    line[k] = ROUNDED(sum * 0.2);
                    sum -= first;
                }
            }
            [[unroll]] for (int k = 0; k < columns; ++k) {
                tile[turned + reach + k] = line[k + reach - 2 * ACROSS];
            }
        }
        barrier();
        [[unroll]] for (int i = 0; i < pairs; ++i) {
            const PAIR p = tile[PAD + i * LANES + lane];
            v[2 * i + 1] = p.x;
            v[2 * i + 2] = p.y;
        }
    }
    [[unroll]] for (int n = 0; n < BLURS; ++n) {
        if (n >= DOWN) break;
        float sum = v[1] + v[2] + v[3] + v[4];
        [[unroll]] for (int k = 1; k < ROWS - 5 - 4 * n; ++k) {
            const float first = v[k];
            sum += v[k + 4];
            v[k] = ROUNDED(sum * 0.2);
            sum -= first;
        }
    }
    [[unroll]] for (int k = ROWS - HALO; k >= HALO - 1; --k) {
        v[k] = v[k - 2 * DOWN];
    }
}
