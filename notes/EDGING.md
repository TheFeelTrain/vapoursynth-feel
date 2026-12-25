# EdgeCleaner — notes

**Shipped.** `core.vsfeel.EdgeCleaner` is all of `vsdehalo.edge_cleaner` in one dispatch
per plane, 8 to 16-bit integer, f16 or f32. Integer clips are identical to the reference.

| 1080p u16, 16 requests, frames stay on the GPU, fps | `edge_cleaner` | from GPU filters | EdgeCleaner |
|---|---:|---:|---:|
| Radeon 8060S (RADV 26.2.4) | - | - | 16 346 |
| RTX 5090 (615) | 912 | 1275 | 26 065 |
| RTX 5070 Ti (620) | 456 | 1056 | 18 510 |
| RTX 5070 (615) | - | - | 11 939 |
| RTX 3060 (580) | - | - | 6 432 |
| RTX 2080 Ti (595) | - | - | 4 771 |

The first two columns depend on the CPU and vary by half and more: 22 of 24 threads of a Core
Ultra 9 285K, 18 of 20 of a Core Ultra 7 265KF. The other machines gave half of theirs or less,
so their numbers are left out. "From GPU filters" is the same chain from core filters, EdgeMasks
and Repair, with AWarp on the CPU, as it had no GPU version. At 1080p the script limits the RTX
50 cards and the RTX 2080 Ti: at 2160p the kernel takes 57 µs per frame on an RTX 5090, 110 on
an RTX 5070 Ti, 432 on an RTX 3060, 268 on an RTX 2080 Ti.

## Implementation

`src/filters/edging/edging.comp` has the steps in its header, `edging.cpp` scales their
constants as vs-jetpack does.

- **The whole chain is a function of the source around a sample.** Nothing after the
  warp looks at a neighbour of the warped picture. The mask of the warp reaches 6
  pixels, everything else 3.
- **The warp stays within a pixel at the default strength.** Its mask is blurred over
  5x5 twice, so two samples 2 apart differ by at most 9/25 of its limit. That is 0.98
  pixel at strength 5, 1.8 with `smode`, 25 at 127. Below a pixel (`NEAR`) the four
  samples come from the 3x3 window that Repair needs anyway. Else they are read from the
  frame, and clamped to it as AWarp does.
- **A lane is a column of 28 rows, for 16 rows of output.** Only steps across use shared
  memory.
- **The blur across turns the tile.** A lane takes 15 columns of two rows and has
  running sums for both passes in registers: 23 reads instead of 8 for every sample.
- **Whole numbers stay in floats.** All of them fit, and no step has to convert. Only the
  final merge needs 32-bit integers.
- **The root is corrected to the nearest float** (`gradient`): with `h` its upper 12
  bits, `h + (v - h * h) / (root + h)`. Without it 1 in 1e5 samples is off, as a wrong
  code of the mask can move a sample by 1/128 pixel. A shorter correction with `fma`
  fails: each form of it is split by RADV 26.2 or by NVIDIA's 580 and 595.
- **The gradients are summed in EdgeMasks' order**, opposite samples first. That and the
  exact root matter for floats too: those that were 8 bits once have many gradients of
  exactly 4 or 32 of 255. Summed by row, 1 in 500 samples of such a clip was off.
  It costs 4% to 11% in f32 on NVIDIA. The warp's mask has no limit to fall on, so in f32
  its root stays as it comes.
- **EdgeMasks' AVX2 code contracts `x * x + y * y` to `fma(y, y, x * x)`**, so the
  kernel does. Up to 13 bits EdgeMasks adds whole numbers instead: 7 in a million samples
  of 13-bit noise show it. On a CPU without AVX2 the reference itself differs in 6e-5 of the
  samples of a gradient.
- **`edgemask` is a finished clip.** Only what `edge_cleaner` does after its detector
  happens here: the upper limit and the blur. The lower limit is part of the detector's
  call there, and a clamp may follow it. The detail mask of `smode` stays Prewitt.
- **`smode`'s levels depend on the range**, so each frame's `_Range` picks one of two
  tables. vs-jetpack takes the first frame's.
- **The warp's arithmetic and the shrink of the mask are AWarp's**, in
  `src/filters/awarp/warp.glsl` and `shrink.glsl`.
- **Repair's modes are shared** with `core.vsfeel.Repair`, in `repair_modes.glsl`. The
  tile, its blur and `gradient.glsl` are shared with AWarpSharp, see `AWARP.md`.

What the reference does and the kernel copies:

- The last row takes 1/128 of the row above it, whatever the strength.
- Subsampled chroma is warped by the luma's mask, shrunk by `resize.Bilinear` as if the
  chroma sat at the left, whatever the frame says. In 4:4:4 vs-jetpack passes an empty
  mask for the chroma, so that is not warped at all.
- vszip's 3x3 blur mirrors without the edge sample for floats, with it for integers. The
  modes from 26 on, which akarin runs, repeat the edge sample, the others do not.

What cannot match, for floats only: vszip's 5x5 blur is a running sum over the whole
row, and AWarp cuts its slope to 8 bits. Up to 5e-5 of the samples of footage land on
the other side and move by strength/256 pixel, 0.02 at the default. In small frames of
noise at strength 127 it was up to 4e-4, and a sample changed by 0.27.

AWarp also reads the sample after a row's end and multiplies it by 0, which may be a NaN
or infinite. So the reference's own picture changes from run to run: the last column if a
row is padded, else up to 13 samples in the bottom right corner at strength 127. The tests
leave out the two it was at strength 40.

An interlaced frame is an error if vertically subsampled chroma is processed. The
reference shrinks the mask of each field on its own.

### Tests

`tests/test_edging.py` compares with the reference. Its tolerance is 0 for integers.
`test_costs_stop_at_8_bits` needs its bright dots: footage never reaches that limit.

## Performance

- **Registers decide the height of the tile.** 32 rows of output overlap less, but take
  255 registers on NVIDIA against 156, so fewer groups run at once: 1.13x to 1.30x
  slower on four cards. 12 rows are slower again.
- **A second copy of the code for tiles inside the frame** is worth 9% on the Radeon and
  20% on an RTX 5070 Ti.

## Historical

- **2026-12-24 — first version.** One pass from the start. From the first exact kernel to
  this one, 2160p u16: 138 to 110 µs on an RTX 5070 Ti, 530 to 432 on an RTX 3060, 340 to
  268 on an RTX 2080 Ti, 305 to between 221 and 271 on a busy Radeon 8060S.

## Open work

- Against Repair, one 3x3 step, 2160p takes 1.2 to 2.5 times as long in u16. In f32 it is
  1.1 times on the Radeon and 1.1 to 2 on five NVIDIA cards. That is what the arithmetic
  could still give; the traffic is the same.

## Do not retry

- **16-bit integers packed in pairs**, in shared memory: 17% to 23% slower on four cards.
  Unpacking costs more than the smaller tile saves. In registers: 20% on the Radeon.
- **256 columns per group**: 1.4x to 1.9x slower on four cards.
- **Two passes with the warp's mask in a plane between them** (calculated, not tried).
  That adds as much traffic as the filter has, 160 µs at 2160p on the Radeon.
- **The last window read from the frame** instead of shared again: level on the Radeon, 7%
  slower on an RTX 5070 Ti.
- **32 lanes per subgroup on the Radeon**: 11% slower.

## Debug env vars

None of its own.
