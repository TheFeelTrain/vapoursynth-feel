# Repair — notes

**Shipped.** `core.vsfeel.Repair(clip, repair, mode)` clamps a clip between two
bounds taken from the reference's 3x3 neighbourhood, with all 24 of zsmooth's
modes. One dispatch per processed plane, 16 bytes per thread, Gray/YUV/RGB at
u16, f16 or f32. Every mode is bit-exact against `zsmooth.Repair` 0.20 at every
depth, the frame edge included.

| 1080p Gray, 16 requests, thousand fps | RTX u16 | RTX f16 | RTX f32 | Radeon u16 | Radeon f16 | Radeon f32 |
|---|---:|---:|---:|---:|---:|---:|
| 1-4, 11-14 (ranks) | 35.2 | 38.1 | 16.1 | 22.9 | 23.5 | 11.0 |
| 5, 9, 10, 15, 17, 18 | 31.8 | 32.4 | 16.0 | 22.5 | 22.8 | 10.8 |
| 6, 7, 8, 16 | 29.4 | 23.4 | 16.1 | 23.1 | 21.9 | 11.1 |
| 19-24 | 32.5 | 36.0 | 16.0 | 23.0 | 23.2 | 11.0 |

RTX 5070 Ti Laptop (615.78.08) and Radeon 8060S (RADV 26.2.4), median of the
modes in each row.

The ranks alone, 1080p, RTX 5070 Ti Laptop, against the kernels before. The two were
timed in alternation, and the last column is the median of those paired ratios,
not of the fps beside it; u16 is the middle of three such runs:

| | before, fps | now, fps | median paired ratio |
|---|---:|---:|---:|
| u16, mode 1 | 23 161 | 29 004 | 1.29 |
| u16, mode 3 | 21 414 | 29 363 | 1.31 |
| f32, mode 3 | 15 849 | 16 024 | 1.00 |

On a Radeon 8060S (RADV 26.2.4) the GPU time per u16 frame drops by 4-7%; f32 is
unchanged within the noise.

| RX 7900 XTX, 1080p16, kernels before 2026-12-23 | vsfeel | zsmooth | ratio |
|---|---:|---:|---:|
| Repair, mode 3 (default) | 43.0k | 1408 | 30.5x |
| Repair, mode 1 | 45.9k | 1404 | 32.7x |
| Repair, mode 11 | 45.9k | 1411 | 32.5x |

The harness hands both arms device-resident frames — the chain Repair actually
runs in (its clip comes from another GPU filter, so a CPU filter in the same
graph pays the download; ratios are kernel-vs-CPU, not a tuning target).
`--adaptive-cache` reads 10.8x, a chain a GPU graph never gives it. The reference
clip is the input shifted by one frame, so the two reads hit different buffers
(passing `Repair(clip, clip)` aliased one buffer and inflated every absolute).

| 1080p, 10-frame loop (200 outputs), single vspipe window | vsfeel | reference | ratio |
|---|---:|---:|---:|
| `feel_contrasharp(sharp=fine_sharp)`, u16 YUV420P16 | 1554 | 162 | 9.6x |
| `feel_contrasharp` (default mode 3), u16 YUV420P16 | 1610 | 275 | 5.9x |

Those two predate the border/tree kernel rounds in Historical, so their vsfeel
side is conservative; three single-window runs, not graded medians.

## Implementation

`src/filters/repair/repair.cpp` and `src/filters/repair/repair.comp`. A thread
filters a group of 16 bytes, 8 samples or 4 of f32: one load per row, plus the
sample on either side. The mode is a specialization constant of one module per
element type, and the header of the shader lists what each mode does.

- **Ranks (1-4, 11-14): each column is sorted once** and serves the three windows it lies in: the
  outer two samples first, which is also the middle column without its centre,
  then all three.
- **Few of the sorted samples can hold the rank asked for.** The 2nd lowest is the
  lowest median or the middle minimum; ranks 3 and 4 need two and three more
  comparisons. The networks are min/max only, so checking all 0/1 inputs proves
  them (512 with the centre, 256 without, every rank).
- **Opposite pairs (5-9, 15, 16, 18):** each pair gets a cost, and the last of the
  cheapest wins, so they are tried from the lowest priority to the highest: two
  diagonals, vertical, horizontal. Mode 10 does the same with the nine samples.
- **Distances (19-24):** 20 and 23 take the second nearest of the eight neighbours,
  which is what zsmooth's chain of clamps works out to. 21 and 24 take the pair
  whose farther sample is nearest: the same as zsmooth's larger of
  `max - c` and `c - min`.
- **Limits:** integers saturate at 0 and 65535 where the reference does. Float stops
  at 0 and 1, or at -0.5 and 0.5 in the chroma of a YUV clip (`CHROMA`).
- **u16 works in 16-bit pairs**, two samples per instruction where the GPU has it;
  half and f32 are worked on as float.
- **zsmooth computes half in half**, so the kernel rounds after every step that is not
  exact (`ROUND`); without that, mode 7 picks another pair in 2% of the samples of a
  noise clip. The rounding is done on the bits: `packHalf2x16` truncates on RADV,
  and lavapipe drops a conversion to half and back.
- zsmooth is built with fast-math, but strict arithmetic gives its exact output in
  every mode and format, with its AVX2 and its Zen 4 build.
- Width and height are specialization constants too, so equal planes share a
  pipeline.

`mode` is a per-plane list like every other vsfeel array argument: only the
planes the clip has are read, so a longer list is accepted and its extra entries
are inert (zsmooth rejects those; vsfeel does not copy that stricter validation).

The border is zsmooth's single-fold mirror (`step_lo`/`step_hi`: `-i` past the
low edge, `2*(n-1)-i` past the high one). A width that is not a whole number of
groups gets its mirrored sample patched into the last one; other widths compile
that out. `std.Convolution`, and the
`std.Minimum`/`std.Maximum` shortcut `feel_dehalo` uses for mode 1, replicate
there instead. A one-sample plane is where vsfeel leaves the reference:
zsmooth's `initFromCenterMirrored` reflects in an unsigned type and reads past
the plane, while the selects clamp to its only sample. Deliberate; do not copy.

No output staging: stores are already coalesced, and `gpu_out_stage_commit` adds
a full plane copy that lost 7% on coalesced stores. No input staging either
(`VSFEEL_REPAIR_STAGE` forces it): the copy costs 36% on the XTX (1080p u16 mode
3, cache-resident: 43.2k → 27.4k) and half the speed on an RTX 5090 (57.7k →
31.8k).

## Performance

**Memory-bound with these kernels.** 1080p u16 moves 12.4 MB per frame and f32
24.9. A plain copy of the plane runs at 474 and 382 GB/s on an RTX 5070 Ti Laptop,
which puts the floor at 26 and 65 us; f32 is there already, before and after. The
one-sample kernel took 56 min/max and ten loads per sample for mode 3, about 48 us.

On the RTX, u16 and f16 are arithmetic-bound in modes 6, 7, 8 and 16 (0.8x and 0.6x
of mode 3). u16 takes the change a pair makes plus its range as
`max(hi, q) - min(lo, q)`, which fits 16 bits and gave those modes 4-10%. f16 pays
for two or three roundings per pair.

## Historical

- **2026-12-24 — the other sixteen modes**, and one module per element type instead of
  two. RADV compiles modes 1-4 and 11-14 to the same code as before.
- **2026-12-23 — groups of samples instead of one.** Replaces the 28-comparator
  Batcher sort of each window and its ten loads per sample.
- **2026-11-28 — the Python rank emulation.** Before the kernel, the contra
  helpers built the order statistics from eight `std.Convolution` shifts plus
  one `std.Expr` (a closed-form min-of-max over 84 triples): exact away from
  the edge and resident, but nine dispatches put it at zsmooth's CPU speed and
  it could not mirror at the border. Replaced by the kernel: one dispatch,
  exact there.
- **2026-12-04 — the border fold and the mode-1 tree.** The general mirror was
  28 of 132 instructions and every interior sample paid it; the two-select ±1
  form removed ~22. Mode 1 ran the full sort for its extremes; the min/max tree
  fixed that. Absolutes were taken with the then-aliased reference clip (void);
  deltas are same-harness and valid.

## Open work

- Native half arithmetic would save f16 its roundings (`ROUND`). It needs
  `shaderFloat16`, which is optional, so it means a second kernel.
- 8-bit and 10/12-bit input is refused, like every other vsfeel filter. The
  selection is depth-agnostic, so this is a variant-table question.
- `std.Median` replicates at the edge where zsmooth's median mirrors, so the
  contrasharpening chains differ inside a 1-2 px ring. A median kernel would
  remove that ring; this kernel cannot — different operator.
- The `|limit| < |diff|` switch in `contrasharpening` turns a one-code
  difference in a pre-sharpened clip into a visible one at tied pixels, which is
  why `feel_sharp` is within two codes rather than exact: one-pass 3x3 mean
  against vszip's two-pass box blur.

## Debug env vars

- `VSFEEL_REPAIR_STAGE=0|1` — force the per-frame input copy (default: 0).
- `VSFEEL_DEBUG=1` — prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane (geometry and mode).
