# AWarp and AWarpSharp — notes

**Shipped.** `core.vsfeel.AWarp(clip, mask, depth_h, depth_v, mask_first_plane, planes)` is
`awarp.AWarp`, and `core.vsfeel.AWarpSharp(clip, mask, thresh, blur, ...)` is
`vsrgtools.awarpsharp`, whose mask comes from the clip: Sobel, a limit, box blurs. Both take
one dispatch per plane, 8 to 16-bit integer, f16 or f32. Integer clips are identical to the
references, also with a clip of four times the mask's size.

fps at 1080p u16 with 16 requests, frames kept in video memory. The originals run on the CPU of
that machine: 22 of 24 threads of a Core Ultra 9 285K, 18 of 20 of a Core Ultra 7 265KF. The
others gave half of theirs or less, so their numbers are left out:

| | AWarp | original | AWarpSharp | original |
|---|---:|---:|---:|---:|
| Radeon 8060S | 12,844 | - | 12,627 | - |
| RTX 5090 | 25,053 | 1,633 | 25,919 | 852 |
| RTX 5070 Ti | 19,219 | 1,273 | 19,566 | 750 |
| RTX 5070 | 11,350 | - | 12,515 | - |
| RTX 3060 | 5,687 | - | 6,133 | - |
| RTX 2080 Ti | 3,766 | - | 3,982 | - |

## Implementation

`src/filters/awarp/awarp.comp` has the steps in its header. In AWarp a lane makes a sample
and the one below it, from 8 reads of the mask and 8 of the source. In AWarpSharp a lane
works on a column of a tile of 112x14 in 128x30, and the mask never leaves the tile.

`awarp.cpp` makes a list of passes: the luma, or its mask alone, the shrink for subsampled
chroma, the chroma. More than three blurs take more passes, all blurs across first, as
BoxBlur does. They write to two places in the scratch in turns.

- **Shared with EdgeCleaner**: `warp.glsl` (how a slope becomes a shift, the bilinear read
  with its clamps), `shrink.glsl` (the mask for subsampled chroma), `edging/gradient.glsl`,
  and the tile and its blur in `repair/`.
- **A tile's first column has no gradient**, as its left neighbour is no part of the tile.
  The blur across must not read it: without a limit it can be any number, and a huge one
  takes the digits of all that follow in the running sum. Only f32 with `thresh=0` showed it,
  in 6% of the samples on a Radeon.
- **`%` of a negative number is undefined in Vulkan.** AMD and lavapipe give what the
  mirror of the tile needs, NVIDIA does not, and no validation says so.
- **Whole numbers stay in floats**: slope times depth fits in 24 bits, so dividing by 512
  and rounding down is exact.
- **The mask's luma counts for subsampled chroma** unless `mask_first_plane=0`. A second
  small dispatch shrinks it, as `resize.Bilinear` does for chroma at the left. In 4:4:4
  the reference uses each plane of the mask whatever `mask_first_plane` says, and so does
  this.
- **The last row takes 1/128 of the row above it**, whatever the depth, as in the
  reference.
- In floats the reference multiplies the sample after a row's end by 0, which may be NaN or
  infinite there. Its picture then changes from run to run: the last column with padded
  rows, a few samples in the last row without. Nothing outside the frame is read here.

What `awarpsharp` does and the filter copies:

- **4:4:4 chroma stays as it is** with `mask_first_plane=1`: only the luma has a mask, and
  AWarp takes each plane's own. A given mask is not blurred for that chroma.
- `thresh` is no limit for a given mask, and 0, or what rounds to 0, is no limit at all.

It does not copy these:

- For a single blur of 32-bit float BoxBlur has other code, which mirrors without the edge
  sample, and the last but one row and column wrongly. Three rows and columns differ.
- BoxBlur's running sums of floats go over a whole row. What that rounds off moves up to
  8e-5 of the samples by a step of the mask's 8-bit code, 1.5/128 pixel at depth 3.
- `planes` with RGB is an error there, as the mask gets another format than the clip.

A field has its chroma nearer to its own side of the frame, so the shrink gets its offset
with every frame: 0.25, 0.5 or 0.75 of the way down the rows of luma, by the clip's `_Field`.
An interlaced frame is an error if the mask has to shrink vertically, since the reference
resizes each field on its own. With a larger clip every plane has to be processed: the
reference leaves the others uninitialised.

### Tests

`tests/test_awarp.py` compares with the references. Its tolerance is 0 for integers.

## Performance

- **AWarp: one column per lane, in groups of 128.** Two, four or eight columns share reads of the
  mask, but are 1.4x, 1.4x and 1.6x slower on a Radeon 8060S. On NVIDIA four are level with
  this, and groups of 64 cost 14%.

## Historical

- **2026-12-24 — first version** of both, out of EdgeCleaner's kernel.

## Open work

- Four blurs take three passes and three times as long as three. A second tile with more
  samples around could do up to five in one, if anybody uses that many.

## Do not retry

- **More columns per lane**, see Performance.

## Debug env vars

None of its own.
