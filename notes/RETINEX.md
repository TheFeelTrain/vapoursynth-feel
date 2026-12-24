# Retinex — notes

**Shipped.** `core.vsfeel.Retinex(clip, sigma, lower_thr, upper_thr)` is
`vsmasktools.retinex(fast=True)` on the GPU: the luma of a Gray or YUV clip in,
Gray out, u16, f16 or f32. On real 1080p footage it is within 1 code of the
reference at u16 and 6e-7 at f32. `core.vsfeel.DebandMask` is
`vsdeband.deband_detail_mask` around the same passes, for `vsfeel.feel_deband_mask`,
which computes its weights and its table.

| 1080p, sigma 50/200/350, GPU µs per frame, one at a time | Retinex u16 | flat frame | f32 | DebandMask u16: EDGES, retinex, DETAIL, CLEAN |
|---|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 110 | 102 | 146 | 188: 58, 87, 32, 12 |
| RTX 2080 Ti (595) | 116 | — | — | 228: 56, 112, 46, 13 |
| RTX 3060 (580) | 184 | — | — | 332: 71, 174, 71, 17 |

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

### DebandMask

EDGES before Retinex's passes, DETAIL and CLEAN after them, in the same submission.

- **A lane works on 32 rows of one column**, so every step along the column stays in
  registers. Only steps across go through shared memory, and at up to 16 bits with
  two rows per word: its traffic is what limits EDGES and DETAIL on NVIDIA.
- **Outside the frame the tiles compute what is inside, from mirrored input.** Most
  steps mirror with the edge sample repeated, and these need no edge code at all.
  zimg's kernel leans to one side, so there it runs the other way. Tiles inside the
  frame take a copy of the code without any of this.
- **The marks are bits**, 32 rows per word, so CLEAN closes them with shifts.
- **RemoveGrain is a table of the reference's own results**, for all 512
  neighbourhoods and both line parities (modes 13 to 16 do every other line). Two
  float masks add up to 2, which most modes tell from 1: for these the table has
  2^18 entries.
- **The blur weights are whole numbers from a searched sum** where zimg rounds
  between its passes (9 to 16 bits), as exact as zimg's own (4.5e-5 at sigma 1,
  zimg's 14 bits have 3.1e-5). They lean like zimg's at every sigma. The filters
  that this kernel replaced had a symmetric GaussBlur above sigma 4: at sigma 6, brz
  (0.038, 1), they were 539 and 601 of 230,400 pixels off the reference in two frames
  of the test clip, the kernel is 22 and 2 off (Radeon 8060S).
- **An intermediate is rounded by an addition whose bits are read back**, never by a
  conversion: see `rounded()`. Conversions are slow on NVIDIA (DETAIL 97 to 84 µs on
  an RTX 3060 without them), and Mesa removes a round trip through 16 bits. A
  `precise` `(v + k) - k` is no way out: drivers 595, 615 and 620 merge it into a
  following sum that is not `precise`, if k is not a constant.
- **The default thresholds hide the retinex:** the edges cover nearly all of the
  detail it finds. Test with the edge threshold at 1.0, or a wrong blur passes.

### Tests

`tests/test_retinex.py` and `tests/test_deband_mask.py`, both against vs-jetpack. The
mask is also compared with `tests/composed_deband_mask.py`, the same steps in core
filters around `core.vsfeel.Retinex`, where 9 to 16 bits have to match exactly.

## Performance

- **Reading the plane is most of what is left.** On the RTX 3060, 34 of APPLY's 55 µs
  remain without any blur; the logarithm and the divisions cost nothing.
- **RADV does not unroll a loop whose bounds depend on an outer unrolled loop.** The
  nine row sum in DETAIL then read its registers by index: 102 µs instead of 29.
- **Flat frames are not slower**: runs of equal samples count once, and FINE has
  nothing to do.

## Historical

- **2026-12-24 — first version, 947 to 110 µs on a Radeon 8060S in four steps.**
  The downscale's columns first, in long serial loops of scattered reads, took
  half of the time; rows first and then the single read of the plane took it to
  the cost of reading alone. Weights loaded once per 16 rows and FINE's skipping
  halved the rest.
- **2026-12-24 — DebandMask replaces 21 core filter nodes**, at 1080p u16 6.1x as fast
  on a Radeon 8060S, 5.0x on an RTX 5070 Ti, 4.0x on an RTX 3060 and 3.9x on an RTX
  2080 Ti. With 16 requests at 2160p the peak VRAM fell from 4.5 to 1.1 GiB (RTX 5070
  Ti). The closings were saturating convolutions and RemoveGrain a `std.Lut2`. The
  kernel's first version, with one row per word and conversions between all steps,
  took 411 µs on a Radeon 8060S and 483 on an RTX 3060.

## Open work

- EDGES could take over STAT's sums, which now read its output again. The float sums
  would add up in another order, so Retinex needs the same order first.

## Do not retry

- **Two columns per lane**, to share the small images' samples: 184 to 181 µs on an RTX
  3060 and nothing on an RTX 2080 Ti, for more code. The plane's traffic decides.
- **The tile in shared memory for the downscale**: 19 KB per group left too few
  groups in flight, 77 µs instead of 36 on a Radeon 8060S.
- **DETAIL computing the retinex itself**, without APPLY storing it: 365 instead of
  358 µs on an RTX 3060, 240 instead of 228 on an RTX 2080 Ti, 301 instead of 282 on a
  Radeon 8060S. It needs each sample 1.7 times.

## Debug env vars

None of its own.
