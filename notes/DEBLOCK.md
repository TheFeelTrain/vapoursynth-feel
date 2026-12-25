# Deblock — notes

**Shipped.** `core.vsfeel.DeblockQED(clip, quant, alpha, beta, chroma_mode, interlaced,
planes)` is `vsdenoise.deblock_qed` in one dispatch per plane: two strengths of Deblock,
the borders of the 8x8 blocks from the normal one, and on their insides a lowpass of what
the strong one changed on the borders. u16, f16 or f32. The borders are the reference's bit for bit, the insides are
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
25801, 13606, 4317 and 4176, on 18 of 20, 6 of 32, 10 of 64 and 16 of 36 CPU threads.

`Deblock(clip, quant, aoffset, boffset, planes)` and `DCTFilter(clip, factors, planes)`
are HolyWu's plugins, on 8 to 16 bits, f16 and f32. Deblock is the original's bit for bit,
DCTFilter within 1 code, or 6e-7 at f32. At f16 rounding moves a few samples over Deblock's
thresholds, fewer than in the original, and DCTFilter is within 5e-4 of the exact result. How
many times as fast as the originals' GPU modes:

| 4:2:0 in VRAM | Deblock, 8 bit | 16 bit | f16 | f32 | DCTFilter, 8 bit | 16 bit | f16 | f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 1.01 | 1.09 | 1.26 | 1.06 | 1.00 | 1.10 | 1.15 | 1.16 |
| RTX 5090 (615) | 1.18 | 1.50 | 1.49 | 1.15 | 1.04 | 1.01 | 1.05 | 1.02 |
| RTX 5070 Ti (620) | 1.14 | 1.43 | 1.47 | 1.09 | 1.03 | 1.02 | 1.05 | 1.01 |
| RTX 5070 (615) | 1.07 | 1.20 | 1.25 | 1.02 | 1.05 | 1.02 | 1.04 | 1.01 |
| RTX 3060 (580) | 1.07 | 1.31 | 1.96 | 1.04 | 0.95 | 1.00 | 1.09 | 1.16 |
| RTX 2080 Ti (595) | 1.14 | 1.02 | 1.48 | 0.99 | 1.04 | 1.01 | 1.03 | 1.06 |

The Radeon's GPU time at 1080p, the RTX cards' fps at 2160p, the 3060's at 4320p (f32 2880p),
as its host scatters by 20% with smaller pictures. One YUV420P16 frame of 1080p takes 64 and
60 µs on the Radeon, one of 2160p 40 and 39 on the 5090. The speeds of a single 1080p plane
are on the docs' performance page.

## Implementation

`src/filters/deblock/deblock.cpp` has the host code of all three. DeblockQED is
`deblock.comp`, ported from Deblock, so both files are GPL-2.0-or-later. `samples.glsl` and
`edges.glsl` have what the kernels share.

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
- **Deblock is that kernel with `PLAIN`**, one strength that is stored unmixed, except on
  NVIDIA.
- **`deblock_strips.comp` is Deblock on NVIDIA** (`deblock_strips` in `vsfeel_devices.h`). A
  thread has 8 columns and walks down 8 rows of 4x4 blocks, or 4 where the picture is small
  for the GPU, with one exchange per row and the rest in registers. A column depends on 14 to its left and 11 to its right, hence two
  helping threads on either side, and a strip starts two rows of blocks early. A thread
  reads one row of blocks ahead, so that the work on a row hides the wait for the next.
- **DCTFilter is a matrix product per direction** (`dctfilter.comp`), two 4x4 matrices on the
  sum and the difference of a row and its mirror image. A thread has such a pair of rows and
  shares it with the block's three others. With 8 bits a thread has all four pairs. The
  matrices are symmetric, so their upper triangles fit in the 128 bytes of push constants
  that every device has.
- **Without an effect the clip itself comes out**: factors that are all 1, or a strength
  below which no step lies.
- **DCTFilter repeats the last column and row** where the picture ends inside a block, as
  HolyWu's does. zsmooth's, which `deblock_qed` calls, mirrors there, and so does DeblockQED.

### Tests

`tests/test_deblock.py`: DeblockQED against `deblock_qed` on the CPU, with sizes, strengths,
chroma modes and fields. Deblock with both kernels and DCTFilter against HolyWu's on the CPU
in seven formats, DCTFilter also against double precision.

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

### Deblock and DCTFilter

- **A bare copy of the frame is the limit, and the originals are close to it.** Radeon 8060S,
  1080p u16: 69 to 72 µs for a copy with a thread per 8x8 block, 70 for the original
  Deblock, 66 for the original DCTFilter. At 2160p 254, 251 and 245.
- **The copy itself depends on the pattern.** With one or two rows of 8 samples per thread it
  takes 59 to 63 µs. DCTFilter's pairs of rows take 60, against 66 with a block per thread.
- **With 8 bits the shared memory costs more than the pattern saves**, on the 2080 Ti:
  0.52x the original's speed with a row per thread, 0.84x with a pair, 1.03x with a block.
  The Radeon would be 5% faster with pairs.
- **A pair's number has to be a constant there.** NVIDIA's compiler does not see that the
  thread divided by 128 is 0, and kept a matrix product per pair: 0.89x the original's speed
  on the 3060 at 4320p, 0.95x to 0.99x without it.
- **How the picture's edge reads its samples changes the speed of all of them on NVIDIA**,
  though few threads get there. At f32 `pair_at()`, a single pair from the buffer, instead of
  all eight gives DeblockQED 1.04x on the 2080 Ti and 0.83x on the 3060, and the strips 0.83x
  on the 5070 Ti and 5090 in 1080p. So the strips read all eight.
- **Strips against blocks**, sizes as in the table on top. On the Radeon they lose 11% at 1080p, 73 against
  65 µs, and nothing at 2160p.

  | | 8 bit | 16 bit | f16 | f32 |
  |---|---:|---:|---:|---:|
  | RTX 5090 | 1.00 | 1.26 | 1.05 | 0.90 |
  | RTX 5070 Ti | 1.06 | 1.34 | 1.10 | 0.93 |
  | RTX 5070 | 1.17 | 1.41 | 1.14 | 0.96 |
  | RTX 3060 | 1.28 | 1.29 | 1.31 | 1.05 |
  | RTX 2080 Ti | 1.21 | 1.08 | 1.05 | 1.18 |

- **Reading one row ahead** gives 1.15x on the 5070, 1.16x on the 5070 Ti, 1.13x on the 5090
  and 1.16x on the 3060 at 2160p to 2880p u16. The 2080 Ti loses 2% to 5% with it, and
  at f32 no card gains.
- **The strips' length depends on the picture and the GPU's cores.** Long ones do less twice.
  But a strip is a chain of reads, and a small picture has too few of them for a large GPU:
  68 of 8 rows in 1080p, for the 170 cores of a 5090. So they get 4 rows if 8 would make
  fewer than 4 strips per core at 8 bits, 2 at 16 bits, 1 at f32. Times the original's
  speed, one plane of 1080p, 4 rows / 8 rows, the choice in bold:

  | | cores | 8 bit | 16 bit | f32 |
  |---|---:|---:|---:|---:|
  | RTX 5090 | 170 | **1.13** / 0.98 | **1.15** / 0.99 | **1.17** / 1.03 |
  | RTX 5070 Ti | 70 | **1.14** / 1.01 | **1.22** / 1.13 | **1.14** / 1.28 |
  | RTX 2080 Ti | 68 | **1.01** / 0.78 | **1.21** / 0.99 | 0.93 / **0.95** |
  | RTX 5070 | 50 | **1.06** / 0.96 | **1.11** / 1.02 | **1.06** / 1.03 |
  | RTX 3060 | 28 | **0.96** / 1.01 | 1.10 / **1.16** | 1.03 / **1.01** |

- **Large pictures** lose with 4 rows on the old cards: 12% on the 3060 in 2880p at 16 bits, 13%
  on the 2080 Ti in 8192x8192 at 8 bits. In 2160p both are within 1% at 16 bits.

## Historical

- **2026-12-24 — one pass replaces 6 filter nodes** (Deblock twice, DCTFilter, two
  expressions and a mask). GPU time on the Radeon, 1080p, by the kernel's count: 574 to
  81 µs, 1090 to 125 for fields. Peak VRAM with 16 requests at 2160p: 2.5 to 1.2 GiB on
  the 5070 Ti, 2.0 to 1.0 on the Radeon.

## Open work

- **DeblockQED at f32 with all eight samples read at the picture's edge**: 1.2x on the 3060,
  0.96x on the 2080 Ti, not measured on the 50 series.

## Do not retry

- **DeblockQED in strips**, like Deblock on NVIDIA. A prototype for u16 gains 6% to 8% at 1080p
  4:2:0, and only with 8 rows of blocks on the 5070 and 2080 Ti but 4 on the 5090. Larger
  pictures gain 1.2x (2160p on the 5070 Ti, 4320p on the 5070 and 2080 Ti), but not on the 5090.
- **Unrolling the loop for blocks that the picture ends in**: 94 to 134 µs on the Radeon,
  94 to 105 on the 2080 Ti.
- **Integers for u16**: a wash, for a second set of types. Radeon 95 to 92 µs, 2080 Ti 86
  to 79, 3060 130 to 132, 5070 Ti 23.6 to 24.4, 5070 48.9 to 51.8.
- **Both strengths at once** instead of in turn: 103 against 104 µs on the Radeon, 187
  against 191 on the 3060, 110 against 107 on the 2080 Ti, in an earlier version.
- **Strips with all rows loaded first**, to shorten the chain of waits on the Radeon: 74 to
  86 µs against 73.
- **DCTFilter with a single row per thread.** Every thread reads all eight rows for one of its
  own, twice the reads of a pair: no faster at 16 bits and up, and half the speed at 8.
- **Indexing a push constant matrix by the thread's own row.** Not allowed: RADV takes the
  first thread's index for all. DCTFilter multiplies by a unit vector instead.

## Debug env vars

None of its own.
