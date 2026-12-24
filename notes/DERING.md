# Dering — notes

**Shipped.** `core.vsfeel.HQDering` is `vsdehalo.hq_dering` with the same arguments, in
one submission of three passes, for 8 to 16-bit integer, f16 or f32. Integer clips are
identical to the reference, f32 is within 1e-6. Where the reference takes a prefilter,
this takes the finished clip.

| GPU µs per frame, one at a time | 1080p u16 | 1080p f32 | 2160p u16, upscaled |
|---|---:|---:|---:|
| Radeon 8060S (RADV) | 152 | 171 | 409 |
| RTX 2080 Ti (595) | 146 | 158 | 227 |
| RTX 3060 (580) | 219 | 226 | 342 |

## Implementation

`src/filters/dering/dering.comp` has the passes in its header, `dering.cpp` scales
their constants.

- **After Prewitt's threshold the mask is bits**, 32 rows of a column in a word. A
  median above 0 is "5 of 9 are marked", so the seeds, the dilation, the inflation's
  counts and the erosion are all additions and comparisons on whole words.
- **Hysteresis joins pieces instead of growing them.** MASK joins the runs of marks
  within a tile in shared memory, JOIN joins them across the tiles' borders, and
  FILTER looks up which of them hang together with a seed. It is the same three
  passes for every picture.
- **Every search ends.** A run points to one with a smaller number or to itself, the
  only writes are `atomicMin`, and 0 is the seed. So a path gets strictly smaller. `FAR`
  is only there because a loop has to have a limit. While others join, a lane reads with
  relaxed atomic loads: an older pointer only makes its path longer.
- **The threshold is compared with the square of the gradient**, `least_square` on the host.
  EdgeMasks' AVX2 and AVX-512 code contracts `x * x + y * y` to `fma(y, y, x * x)`, and
  `marked` decides as that sum does, without a fused operation. Rounding both squares moves
  no 16-bit sample at the default `mthr`, but 14 pairs of gradients at 156 (40000) and 2%
  of the floats that lie on the threshold. The order of the sums counts for floats too: a
  step of 20 codes in a clip that was 8-bit is exactly 60 of 255. On a CPU without AVX2 the
  reference itself differs.
- **FILTER is a stream.** A lane is a column. It takes two rows at a time, and each step
  works a pair or two behind the one before it, so a step keeps three pairs in
  registers. Lanes hear what their neighbours told in the turn before.
- **Rows without a ring are copied.** `next_row` finds stretches of rows that have one;
  gaps of less than 16 rows are filtered along.
- **Two medians of 5x5 share 20 of their 25 samples.** A pruned network finds the middle
  six of the 20 in 102 comparisons, and each median needs 5 more samples: 166 for two
  instead of 396.
- **Whole numbers stay in floats** in FILTER, and are read out of a float near 2^23
  instead of converted. Conversions are slow on NVIDIA.

What the reference does and the kernel copies:

- zsmooth and EdgeMasks mirror at the edge of the frame without the edge sample, the
  core's filters repeat it.
- One Repair mode above 24, and vs-jetpack runs an expression for every plane instead of
  zsmooth (`EXPRESSION`). That repeats the edge sample as well, and the costs of the modes
  6, 8 and 16 do not stop at the end of the range.
- A gray `ringmask` counts for all planes and its last frame is repeated, as in
  `std.MaskedMerge`. That filter also fits it to the chroma, on the CPU, because its GPU
  version rounds up to one code differently at 4:2:0.
- Expr multiplies the 2.49 of `contrasharpening_dehalo` with the level first, in f32.
- LimitFilter scales its thresholds by 256 per 8-bit step in limited range and by 257 in
  full range, and rounds them to whole codes above 8 bits only. It does so in f32, factor
  first: 25.5 at 12 bits is 409 in full range, not 410. RGB is full range only without a
  `_Range`. The reference looks at the first frame's range, the filter at each frame's own.
- `msmooth` is a radius. `std.Inflate` rounds a half up at 1, Expr to even above.
- LimitFilter divides. A division in Vulkan may be 2.5 steps off, and RADV makes a product
  and a sum of `fma`, so `divided` corrects a first guess with exact partial
  products. A plain division moved 216 of 3 million samples by a code at the defaults.

What differs on purpose:

- **Several planes: each comes out as if it was filtered alone.** Hysteresis 1.3.0 keeps its
  list of visited samples for all planes, so a later plane loses what an earlier one
  had at the same place. `core.hysteresis.Hysteresis(white, white)` of three white
  planes returns one white plane and two black ones.
- `planes` is the luma if it is left out, and there is no `None` for all.
- If only the luma is processed, `smooth` and `ref` can be gray or have the format of `clip`.
  The reference takes a gray `ref` only, and no `smooth` at all next to a YUV clip.
- RGB takes selected planes, for which the reference raises.
- zsmooth misreads frames up to 35 pixels wide in its vector code: 31 pixels differ at
  32x33, 2 at 35x63.

### Tests

`tests/test_dering.py` compares with the reference. Its tolerance is 0 for integers.
`test_hysteresis_reaches_every_mark` has pictures that footage does not: one line of
marks winding through all tiles with a single seed at its end, and the same without
one. The two tests of gradients on the threshold go wrong with another order of the sums
or another rounding. The one for Repair modes above 24 needs its noise to reach the end of
the range. `test_limits_round_like_the_reference` needs all 65536 values: 1 to 24 of them
were wrong with a plain division.

## Performance

- **FILTER is most of it.** At 1080p u16 MASK, JOIN and FILTER take 30, 6 and 115 µs on the
  Radeon 8060S, 40, 7 and 172 on the RTX 3060. The rows with a ring decide: at `mthr=5`,
  where nearly all have one, the whole filter takes 218 and 343 µs.
- **Contrasharpening is a third of the time**, most of it the 5x5 median: 74 instead of
  115 µs for FILTER at `contra=0` on the Radeon 8060S.
- **The exact threshold costs 8 µs on the RTX 3060**, 6 on the RTX 2080 Ti and nothing on the
  Radeon. The atomic loads cost nothing on any of them.
- **The worst picture is a single line of marks** through the whole frame, as every
  search is long then. With 2.7 million marks at 2160p a spiral takes 2.1 ms on the Radeon
  8060S and 2.7 on the RTX 3060, a line in horizontal turns 2.5 and 4.0. Strong grain
  takes 1.6 ms on the Radeon.

## Historical

- **2026-12-24 — first version.** The first exact kernel had FILTER in tiles of 46 rows with
  every step in registers at once. It took all 256 registers on the Radeon 8060S, spilled
  62 more, and 225 µs at 1080p. The stream takes 115.

## Open work

- Reading the source twice and writing the result once is about 55 of the Radeon's 153 µs
  at 1080p u16. The rest is calculation, most of it in FILTER.

## Do not retry

- **Hysteresis in rounds**, each tile growing its marks until nothing changes: simulated on
  the CPU only. Footage needs up to 26 rounds, and a spiral visits a tile up to 334 times,
  so it needs a second method behind a limit.
- **16-bit pairs in shared memory**: 4% faster on the Radeon, 4% to 10% slower on four NVIDIA
  cards with 16 requests. As `u16vec2` in registers too: 1.6x slower on an RTX 3060.
- **32-bit integers in FILTER**: 14% slower on an RTX 3060 than floats, 8% faster on the
  Radeon.
- **Four turns written out instead of two**: 11% to 18% slower on an RTX 3060 and 2080 Ti,
  the code gets too long.
- **One copy of what the lanes tell each other, with a second barrier**: 7% to 9% slower
  on the same two.
- **Skipping steps where a subgroup has no ring**: 23% slower on the Radeon, nothing on
  NVIDIA. 32 lanes per subgroup on the Radeon: 8% slower.
- **Groups of 32, 96 or 128 rows** instead of 64: slower over three cards taken together.

## Debug env vars

None of its own.
