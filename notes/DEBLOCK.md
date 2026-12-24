# Deblock — notes

**Shipped.** `core.vsfeel.DeblockQED(clip, quant, alpha, beta, chroma_mode, interlaced,
planes)` is `vsdenoise.deblock_qed` in one dispatch per plane, for
`vsfeel.feel_deblock`: two strengths of Deblock, the borders of the 8x8 blocks from the
normal one, and on their insides a lowpass of what the strong one changed on the
borders. u16, f16 or f32. The borders are the reference's bit for bit, the insides are
within 1 code at u16 and 1.5e-7 at f32.

| YUV420P16 in VRAM, 16 requests, fps | 1080p, chain of GPU filters | 1080p | 2160p, chain | 2160p |
|---|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 1712 | 12426 | 544 | 2540 |
| RTX 5070 Ti (620) | 3931 | 21489 | 1886 | 8607 |
| RTX 5070 (615) | 3551 | 11846 | 1554 | 5936 |
| RTX 3060 (580) | 1914 | 3628 | 799 | 2510 |
| RTX 2080 Ti (595) | 2427 | 3446 | 1340 | 3777 |

Medians of 7 (Radeon) or 9 rounds. The chain is the one this replaced, see Historical.
At 1080p the hosts of the RTX cards set the limit: `std.SetFrameProps` alone gets
25801, 13606, 4317 and 4176. The CPU reference runs at 707 on a Ryzen AI Max+ 395.

## Implementation

`src/filters/deblock/deblock.cpp` and `deblock.comp`. The kernel's source is ported from
Deblock, so both files are GPL-2.0-or-later.

- **A lane filters one 8x8 cell that starts 2 samples before a block**, rows and columns
  -2 to 5: a corner of four blocks with the edges at 0 and 4 in both directions. The
  outer ring of a group's 16x16 cells only helps the others.
- **Deblock's order is serial, its dependencies are not.** It walks the 4x4 blocks in
  raster order, horizontal edge first, then vertical. But the new `q1` of an edge never
  depends on its `p2`, so a chain ends after one step. Each lane does the vertical edges
  of rows -2, -1, 2 and 3, then `q1` of the horizontal ones, then the vertical ones of
  that row, and so on: three exchanges with a neighbour per strength.
- **The DCT step is four sums.** The first two coefficients per direction are the mean and
  the first cosine, and all inputs but the 28 border samples are 0. The reference mirrors
  a block that the picture ends in, up to 6 samples into the one before.
- **u16 is computed in float**, which holds every value exactly. Two nested shifts are one
  floor, and a floor is a rounding of a little less, done by an addition: see `whole()`.
- **A field is a picture with every row twice** (`FIELD`): the reference scales it up with
  Point and back with Box, so the kernel reads row `y >> 1` and stores means of two.
- **`edge_width` and `edge_height`** are the whole 4x4 blocks of the frame padded to 8, on
  that plane. Deblock leaves edges beyond them alone.
- **A sum that uses a rounded value is `precise`**, or drivers 595 to 620 merge it with
  the two additions of the rounding. A step equal to the threshold then counted as below
  it, which 8 bit material is full of: up to 1984 off in 21 of the 55 tests on an RTX
  2080 Ti, 5070 and 5070 Ti. Pictures of random 16 bit samples do not show it.
- An exact half rounds up, like the reference: `sum.x` gets 1/8192 for that. The float
  FFTs miss it by more in 0.15% of the inner samples, this kernel in 0.013%, counted
  against a double precision DCT on real 1080p frames.
- **Half float keeps its intermediates in half**, so a sample can fall on the other side
  of a threshold than at 32 bits: in up to 0.008% of the samples, against 0.05% with the
  GPU mode of Deblock and DCTFilter.

### Tests

`tests/test_deblock.py`, against `deblock_qed` on the CPU: sizes, strengths, chroma modes
and fields.

## Performance

µs of GPU time per 1080p YUV420P16 frame, one at a time:

| | Radeon 8060S | RTX 3060 | RTX 2080 Ti |
|---|---:|---:|---:|
| shipped, u16 | 93 | 131 | 88 |
| shipped, f32 | 142 | 143 | 112 |
| u16 without the loads | 79 of 99 | 113 of 139 | — |
| u16 without the second strength | 82 of 99 | 101 of 139 | — |
| u16 without the DCT sums | 93 of 99 | 127 of 139 | 76 of 80 |

The "of" rows are cuts of an earlier version, against its total.

- **16 byte loads and stores.** With single 16-bit stores the 3060 took 192 µs, and 134
  without any store.
- **More passes would cost more than the ring of helper cells**, 23% of the work: every
  pass over the planes adds about 35 µs of loads and stores on the Radeon. One pass of the
  Deblock plugin alone takes 70 there.

## Historical

- **2026-12-24 — one pass replaces 6 filter nodes** (Deblock twice, DCTFilter, two
  expressions and a mask). GPU time on the Radeon, 1080p, by the kernel's count: 574 to
  81 µs, 1090 to 125 for fields. Peak VRAM with 16 requests at 2160p: 2.5 to 1.2 GiB on
  the 5070 Ti, 2.0 to 1.0 on the Radeon.

## Open work

- None planned. In a script the filter is as fast as the host can hand out frames.

## Do not retry

- **Unrolling the loop for blocks that the picture ends in**: 94 to 134 µs on the Radeon,
  94 to 105 on the 2080 Ti.
- **Integers for u16**: a wash, for a second set of types. Radeon 95 to 92 µs, 2080 Ti 86
  to 79, 3060 130 to 132, 5070 Ti 23.6 to 24.4, 5070 48.9 to 51.8.
- **Both strengths at once** instead of in turn: 103 against 104 µs on the Radeon, 187
  against 191 on the 3060, 110 against 107 on the 2080 Ti, in an earlier version.

## Debug env vars

None of its own.
