# Retinex — notes

**Shipped.** `core.vsfeel.Retinex(clip, sigma, lower_thr, upper_thr)` is
`vsmasktools.retinex(fast=True)` on the GPU: the luma of a Gray or YUV clip in,
Gray out, u16, f16 or f32. On real 1080p footage it is within 1 code of the
reference at u16 and 6e-7 at f32. It is what `vsfeel.feel_deband_mask` needs that
no core filter can do: `std.Expr` cannot read a plane's minimum or percentile.

| 1080p, sigma 50/200/350, GPU µs per frame, one at a time | u16 | u16, flat frame | f32 |
|---|---:|---:|---:|
| Radeon 8060S (RADV) | 110 | 102 | 146 |
| RTX 2080 Ti (595) | 116 | — | — |
| RTX 3060 (580) | 184 | — | — |

## Implementation

`src/filters/retinex/retinex.cpp` and `retinex.comp`, whose header has the formula
and the list of passes. All in one submission.

- **Resampling follows zimg, tap for tap.** The host runs its `compute_filter` in
  double precision and uploads the weights: bilinear down to `size / sigma`, a
  Gaussian of sigma 0.9 up, taps beyond an edge mirrored. An axis whose small size
  equals the plane's is copied, because zimg skips it.
- **The plane is read once for its range, its sum and the downscale's rows.** Each
  64x64 tile adds its part to the few output rows it touches, and FOLD adds the
  tiles up. The range is not known yet, so the sums are over the distance to the
  frame's first sample, which keeps a nearly flat frame exact.
- **The log image is never stored.** COARSE, FINE and APPLY each compute it from
  the source and the small images.
- **No 65536-bin histogram.** The reference's percentile is the bin of one ranked
  sample. COARSE finds that sample's coarse bin, FINE the reference's bin inside
  it, both in shared memory. The header of the shader has the bound that makes this
  exact for every frame.
- **FINE skips a tile whose range has neither percentile**, which is most of them.
- **The percentile rule is vszip.PlaneMinMax's**: skip `trunc(samples * thr)` with
  `thr` as a 32-bit float (0.005 of 230400 is 1151, not 1152), take the next one.

- **An interlaced frame is an error.** The reference resizes each field on its own.

What cannot match:

- A percentile on a rounding tie lands one bin (1/65535) to either side, which
  stretches that frame by up to 2 codes more. Seen in 2 of 33 test cases.
- A black frame with one bright dot underflows in the reference's expression and
  comes out flat grey. Here it stays black.
- A frame whose percentiles are one bin apart (white with one black dot) is
  rounding noise stretched to the full range, in both.

### `feel_deband_mask`

`vsfeel/deband_mask.py`: Retinex, then only core filters and EdgeMasks, 21 nodes.

- **The blur is a convolution, not GaussBlur.** At 1:1 zimg has the taps 1 - r to r,
  so it leans to one side. A symmetric blur is up to 284 codes off and moves 0.35%
  of the mask of a grainy clip, always towards darker.
- **Integer weights with a searched sum are as exact as zimg's own** (4.5e-5 at
  sigma 1, zimg's 14 bits have 3.1e-5) and round between the passes as it does.
- **A closing of a 0/255 mask is two saturating convolutions**, 1.5x to 1.7x faster than
  the 3x3 steps on an RTX 5070 Ti, RTX 2080 Ti and Radeon 8060S.
- **RemoveGrain is a table.** A 0/1 mask has 512 different 3x3 neighbourhoods, so
  the reference runs once on all of them and `std.Lut2` does the rest. Its second
  clip says which edge a sample is on, where the reference mirrors.
- **The default thresholds hide the retinex:** the edges cover nearly all of the
  detail it finds. Test with the edge threshold at 1.0, or a wrong blur passes.

### Tests

`tests/test_retinex.py` and `tests/test_deband_mask.py`, both against vs-jetpack.

## Performance

- **Reading the plane is most of what is left.** On the RTX 3060, 34 of APPLY's 55 µs
  remain without any blur; the logarithm and the divisions cost nothing.
- **Flat frames are not slower**: runs of equal samples count once, and FINE has
  nothing to do.

## Historical

- **2026-12-24 — first version, 947 to 110 µs on a Radeon 8060S in four steps.**
  The downscale's columns first, in long serial loops of scattered reads, took
  half of the time; rows first and then the single read of the plane took it to
  the cost of reading alone. Weights loaded once per 16 rows and FINE's skipping
  halved the rest.

## Open work

- One kernel for the steps of `feel_deband_mask` after Retinex. They take about 90% of
  its time, most of it in small passes over the whole plane.

## Do not retry

- **Two columns per lane**, to share the small images' samples: 184 to 181 µs on an RTX
  3060 and nothing on an RTX 2080 Ti, for more code. The plane's traffic decides.
- **The tile in shared memory for the downscale**: 19 KB per group left too few
  groups in flight, 77 µs instead of 36 on a Radeon 8060S.

## Debug env vars

None of its own.
