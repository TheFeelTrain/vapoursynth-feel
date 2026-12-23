# Repair — notes

**Shipped.** `core.vsfeel.Repair(clip, repair, mode)` clamps a clip between two
order statistics of the reference's 3x3 neighbourhood, for zsmooth's square
modes (1-4 and 11-14). One dispatch per processed plane, 16 bytes per thread,
Gray/YUV/RGB at u16, f16 or f32. Every ported mode is bit-exact against
`zsmooth.Repair` at every depth on the fixture, the frame edge included.

1080p, RTX 5070 Ti Laptop (615.78.08), against the kernels before. The two were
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
sample on either side.

- **Each column is sorted once** and serves the three windows it lies in: the
  outer two samples first, which is also the middle column without its centre,
  then all three.
- **Few of the sorted samples can hold the rank asked for.** The 2nd lowest is the
  lowest median or the middle minimum; ranks 3 and 4 need two and three more
  comparisons. The networks are min/max only, so checking all 0/1 inputs proves
  them (512 with the centre, 256 without, every rank).
- **u16 works in 16-bit pairs**, two samples per instruction where the GPU has it;
  half and f32 compare as float.
- The output is always one of the input samples, so no store can round. Two
  modules per element type (`-DINCLUDE_CENTER` and not); rank, width and height
  are specialization constants, so equal planes share a pipeline.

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
a full plane copy that lost 7% on coalesced stores. Inputs are staged per frame
by default where the row asks (`VSFEEL_REPAIR_STAGE`, `vsfeel_stage_default`),
because a core frame plane is allocated host-visible-preferred and reading one
in place measured 1.2x-5.7x slower there across seven filters. The copy costs
36% here (1080p u16 mode 3, cache-resident: 43.2k → 27.4k on the XTX), so the
default follows the row; Repair's own NVIDIA number is unmeasured.

## Performance

**Memory-bound with these kernels.** 1080p u16 moves 12.4 MB per frame and f32
24.9. A plain copy of the plane runs at 474 and 382 GB/s on an RTX 5070 Ti Laptop,
which puts the floor at 26 and 65 us; f32 is there already, before and after. The
one-sample kernel took 56 min/max and ten loads per sample for mode 3, about 48 us.

## Historical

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

- zsmooth's four-pair clipping modes (5-9, 15-24) and closest-pixel mode (10)
  are not ported; `Repair` refuses them at creation. They need the opposite-pair
  orderings and tie-break chain, not the sort.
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

- `VSFEEL_REPAIR_STAGE=0|1` — force the per-frame input copy (default: the
  per GPU, `vsfeel_stage_default`).
- `VSFEEL_DEBUG=1` — prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane (geometry, centre flag, rank).
