# BasedAA — notes

**Shipped.** `core.vsfeel.BasedAA` is `vsaa.based_aa` with NNEDI3 as the supersampler and its
other defaults, for the luma of 16-bit integer, f16 or f32 clips. It is one submission after
NNEDI3's two. u16 is identical to the chain of vsfeel's own filters, f32 within 2.4e-7 on the
test clip. Next to it, `vsfeel.feel_aa` stays for other upscalers.

| µs per frame, 1080p u16, 16 requests | mask 8%: feel_aa | BasedAA | mask 21%: feel_aa | BasedAA |
|---|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 6088 | 3553 | 7194 | 5170 |
| RTX 5090 (615) | 1632 | 824 | 1862 | 1132 |
| RTX 5070 Ti (620) | 2710 | 1611 | 3280 | 2268 |
| RTX 3060 (580) | 7337 | 4494 | 8902 | 6292 |
| RTX 2080 Ti (595) | 6198 | 3504 | 7497 | 4810 |

## Implementation

`src/filters/basedaa/basedaa.comp` has the passes in its header. The filter calls `NNEDI3`
at creation, twice with a transpose between, and reads its picture turned.

- **`supersampler=False`** is the same passes at the input size: no NNEDI3, no half-pixel
  shift, the mask is the mclip directly, and the last pass does not average down.
- **Only pixels with a direction are stored.** EEDI3 gets the 2x picture as `sclip`, which a
  pixel without a direction falls back to. There the averages of both pictures are the same
  and cancel out, and the source remains exactly. So EEDI3's kernels run in a form
  (`FOUND_ONLY`) that writes a value, a direction and a bit for the 1% to 13% that have one,
  and the last pass computes the others from the source alone.
- **Both fields next to each other**, and the vertical pass puts its changes straight into the
  turned picture that the horizontal one reads. The field that is 1 comes first in the
  reference's average, which counts for the rounding.
- **The 2x picture is made only where it is read** (`is_near`): 60 pixels along a line from
  what is searched, and 5 beside it. That is 40% to 50% of the tiles at a mask of 8%.
- **The last pass is the fast Bilateral kernel** with other ends: `last.glsl` computes the
  clip it filters pixel by pixel, takes the median and merges by the mask.
- **Batches** are EEDI3's (`FrameBatches`): the search waits for its longest rows, however many
  frames share them. They stay full, unlike EEDI3's: NNEDI3 needs their many requests.
- **Submissions** stay below 0.2 s: full mask, a Radeon 860M, 4 frames of 1080p 175 ms, one of
  2160p 145 ms. A Radeon 8060S takes 79 and 42 ms.

What the reference does and the kernels copy:

- The edge detector mirrors at the frame's edge without the edge sample, for half floats it
  repeats it. The blur of the mask repeats it, for floats it mirrors without it.
- zimg shifts by half a pixel along first and then across, with (-1, 9, 9, -1) / 16, and
  enlarges the mask across first. A separated field (`_Field`) moves the enlarged mask by an
  eighth of a pixel. Not the picture: NNEDI3 takes that property off.
- Box averages the columns first and rounds half up. Every step rounds to the clip's format,
  which half floats show (`stored`).

- For a half clip the length of a gradient is a half float before it is compared. One halfway
  between two goes to the even one, and below 1.0 (`mask_thr=255`) they are twice as close.
- The merge clamps the mask to 0 to 1. The search takes a given mask as it is.

`feel_aa` takes its Prewitt mask from here. Its other detectors from `core.std` differ up to 3 pixels
from the border: `core.std` repeats the outermost row, vsmasktools' plugin mirrors around it.
In half floats a Sobel mask can differ on Turing, as VapourSynth's Sobel rounds down there.

Known differences to `based_aa` with vs-jetpack's plugins (nnedi3vk or znedi3, vszip's EEDI3,
the exact Bilateral), 3 frames in 16 bit and f32: 79% to 92% of the masked pixels are equal, 99.1%
within 16 codes, and there is no shift. They come from the rounding of NNEDI3, the choice between
directions that cost the same, and the fast Bilateral.

The largest differences are above one step of 8-bit video (257 of 65535). They are rare, so few
frames miss them. Luma in 16 bit, all pixels, frames from all over two public clips,
`NNEDI3(gpu=True)`:

| `based_aa`'s postfilter | Clip | Largest | Above one step | Mean |
|---|---|---:|---:|---:|
| the exact Bilateral | 360p, 100 frames | 1056 | 0.0003% | 0.31 |
| | 1080p, 12 frames | 320 | 0.00002% | 0.07 |
| its own, vszip's BilateralRecursive | 360p, 120 frames | 1135 | 0.0082% | 2.14 |
| | 1080p, 24 frames | 684 | 0.0038% | 0.48 |

znedi3 instead of nnedi3vk changes the largest value by 1.

### Tests

`tests/test_basedaa.py` compares with `based_aa` made of vsfeel's filters, with the shift on
the CPU as in the original. `test_nothing_is_left_out_beside_the_mask` fails with a reach of
one word less than `is_near` has.

## Performance

µs per frame on an RTX 5070 Ti at a mask of 8%, before the shift skipped anything: NNEDI3 208,
edges and shift 200, search bits 64, vertical search 510, check 70, horizontal search 472,
check 53, last pass 46. Two thirds of a search are its cost windows, see `EEDI3.md`.

- **2160p against `feel_aa`** (the same clip enlarged, 8 requests): 3255 against 8693 µs on an
  RTX 5070 Ti, 1619 against 4485 on an RTX 5090. An enlarged picture has fewer edges, and more
  of it is skipped.
- **GPU memory in use, BasedAA / `feel_aa` in GiB**: 1080p with 8 requests 3.3 / 4.0 (RTX 5070 Ti)
  and 4.3 / 6.3 (RTX 5090), with 16 requests 4.3 / 4.1 and 6.8-8.1 / 6.8, 2160p with 8 requests
  5.0 / 8.1 and 7.3 / 12.6. A frame's own buffers take 163 MiB at 1080p, half of it EEDI3's
  table. At most 8 frames in a submission instead of 16 saves 4% on the RTX 5090 and costs 2%.

## Historical

- **2026-12-24 — first version.** One frame per submission was slower than `feel_aa` on an RTX
  5090 (0.8x), because every barrier waits for the submissions before it.

## Open work

- **The search** is two thirds of the time and the same as in `feel_aa`.

## Do not retry

- **Skipping parts of NNEDI3's picture**: on five frames all pixels that need its network lie where
  EEDI3 reads. Only its fixed cost outside could be saved, about 5% at a mask of 8%.
- **Staging NNEDI3's picture in shared memory for the shift**: level on six cards.
- **Leaving out the arithmetic of the search bits where a tile has no mask**: 1-2% on a
  Radeon 860M.

- **Leaving groups of rows without a mask at once**: a wrong picture in f32 and f16 on an RTX 3060
  (see `EEDI3.md`), and worth nothing at a mask of 8%.

## Debug env vars

- `VSFEEL_BASEDAA_BATCH=<n>` — frames in a submission, 1 to 16 (default: what a twelfth of the VRAM
  limit holds).
