# FineSharp, ContraSharp and ContraDehalo — notes

**Shipped.** `core.vsfeel.FineSharp` is `vsrgtools.fine_sharp`, `core.vsfeel.ContraSharp`
is `contrasharpening`, each in one dispatch per plane, 8 to 16-bit integer, f16 or f32.
Integer clips are identical to the reference. `ContraSharp(fine=1)` is
`contrasharpening(sharp=fine_sharp)` in one dispatch. `ContraDehalo` is
`contrasharpening_dehalo`, under the same rules.

| 1080p u16, 16 requests, frames stay on the GPU, fps | FineSharp | `fine_sharp` | ContraSharp | the original | with `fine=1` | the original |
|---|---:|---:|---:|---:|---:|---:|
| Radeon 8060S (RADV 26.2.4) | 15 541 | - | 13 735 | - | 11 915 | - |
| RTX 5090 (615) | 25 344 | 519 | 23 274 | 598 | 23 547 | 374 |
| RTX 5070 Ti (620) | 18 744 | 429 | 18 544 | 490 | 18 418 | 289 |
| RTX 5070 (615) | 12 865 | - | 11 366 | - | 10 097 | - |
| RTX 3060 (580) | 5 720 | - | 4 849 | - | 5 546 | - |
| RTX 2080 Ti (595) | 4 298 | - | 3 728 | - | 3 687 | - |

The originals run on the CPU and vary by half and more: 22 of 24 threads of a Core Ultra 9
285K, 18 of 20 of a Core Ultra 7 265KF. The other machines gave half of theirs or less, so
their numbers are left out. At 1080p the script limits the NVIDIA cards. At 2160p, FineSharp /
ContraSharp / with `fine=1` take 53 / 46 / 67 µs per frame on an RTX 5090, 101 / 95 / 133 on an
RTX 5070 Ti, 367 / 307 / 512 on an RTX 3060, 233 / 223 / 332 on an RTX 2080 Ti and 276 / 257 /
335 on the Radeon.

## Implementation

`src/filters/sharp/sharp.comp` has the steps in its header, `sharp.cpp` scales their
constants. The tile is `src/filters/repair/tile.glsl`, shared with EdgeCleaner: a lane is
a column, two rows to a shared value. FINE reads 4 samples around each, CONTRA 2, DEHALO 5.

- **The curve is a table.** It depends on `source - blurred` only, a whole number, so the
  host fills in every difference. A second table has `diff * cstr + neutral`, rounded. In
  floats the shader computes both.
- **The table repeats akarin.Expr's steps**, not the formula: sse_mathfun's logarithm and
  exponential with fused operations, in the order LLVM gives them, read from the code it
  generates. It
  divides with the CPU's `rcpps` and one step of Newton, so the reference's last bit
  depends on the CPU, and `curve_at` uses the same instruction. Plain division changes 7483
  of 65536 entries but only about 1 sample in 10 million.
- **LLVM changes the curve for some settings**: a power becomes a product if `1 / pstr` is
  whole, and a fraction cancels for `ldmp=0` or `hdmp=0`. `curve_at` does the same; without
  that up to 3% of the samples were off. What it leaves out is that LLVM then also fuses
  the last sum. So in 16 bits up to 1 sample in 2500 is one step off, before `xstr`
  multiplies that, with `pstr` 1/2, 1/3, 1/4, or with `hdmp=0` and either `ldmp=0` or
  `pstr=1`. All other settings are exact: 4032 were compared, a million samples each.
- **`9.9 * (x - mean) + x` needs 64-bit care.** The reference fuses it and rounds to a
  float, then to a whole number. `overshot` does it in integers: 9.9f is 10380902 / 2^20,
  and where the float would be exactly a half, the even number wins.
- **One pass for both filters is worth it**: 1.09x to 1.32x at 2160p on NVIDIA and 1.66x on
  the Radeon against FineSharp and then ContraSharp. With clips from RAM it is 1.26x to
  1.47x, mostly because `flt` is uploaded once instead of twice.
- **ContraDehalo shares the 5x5 median and the last step with HQDering**, in
  `src/filters/dering/contra.glsl`. HQDering streams through the rows to skip those without
  a line. Here every sample counts, so it is the tile of the other two.
- **Its input is mirrored without the edge sample**, as the median and both Repairs do it.
  All of those are symmetric, so they need no code for the edge. The blur repeats the edge
  sample, so there the first and last row and column stand in for their neighbours.
- **`cstr` left out** is scipy's cubic spline through ten points, whose coefficients are in
  `default_equalize`. The two pieces that touch at 0.5 and at 8 are one polynomial.

What the reference does and the filters do not:

- `fine_sharp(planes=...)` changes the other planes, as its MergeDiff ignores `planes`:
  neutral grey is taken off and the blur of the source added. FineSharp copies them.
- Its strength follows the range of the first frame, here of each frame.
- zsmooth 0.20's Median writes past the end of planes narrower than one CPU vector and
  crashes. The tests put NumPy in its place for small frames.

`mode` counts per plane, and the last one given for the planes after it. One selected plane
with a mode above 24 makes vs-jetpack use expressions for all of them. Those repeat the edge
sample, and their costs do not stop at the end of the range (EXPRESSION).

- zsmooth 0.20's Median over 5x5 is wrong in 8-bit planes 64 to 66 samples wide, by up to 63
  samples at 64x21. ContraDehalo matches a model of the steps in NumPy there.

Floats are within 5e-6. A mode of Repair that looks for the cheapest pair can have a tie,
and then a sample is off by more: 1 to 3 per frame, in mode 7.

### Tests

`tests/test_sharp.py` compares with the reference, with a tolerance of 0 for integers.

## Performance

- **The height of the tile matters on NVIDIA only**, most with `fine=1`: 24 rows of output
  are 1.2x to 1.3x slower than 16 on an RTX 5090, 5070 Ti and 5070, 32 rows 1.2x to 1.4x.
  They take more registers, so fewer groups run at once. 12 rows are level with 16. On a
  Radeon 8060S all four are level.
- **ContraDehalo's tile on the Radeon 8060S:** 24 rows are level with 16 in u16 and f16 and 5%
  slower in f32, 32 rows 11% to 13% slower. At 2160p it takes 280 µs per frame in u16 and 473 µs
  in f32. Nearly all of that is min and max, in 32 bits also for u16. Pairs of 16 bits, as in
  Repair, would halve them there, but need the tile's functions in a second type.
- The last two loops are not marked `[[unroll]]`. The drivers unroll them, with the same
  speed, and the plugin is 2.5 MB smaller.

## Historical

- **2026-11 to 2026-12-24 — `feel_sharp` and `feel_contrasharp`.** Python functions over
  core filters and Repair, a frame between every two steps. The core's 3x3 mean is one pass
  and its median repeats the edge, so they were up to 2 codes off and differed in a ring of
  2 pixels.

## Open work

- `radius` above 1 needs a median over 5x5 or 7x7, which is another kernel.

## Do not retry

- **`const float last[ROWS] = next;` and then writing to `next` while reading `last`.** RADV
  (Mesa 26.2.4) drops the copy, so the loop reads what it has just written: Repair took the
  finished sample above instead of the old one. lavapipe is right with the same module.

## Debug env vars

None of its own.
