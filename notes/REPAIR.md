# Repair — notes

**Shipped.** `core.vsfeel.Repair(clip, repair, mode)` clamps a clip between two
bounds taken from the reference's 3x3 neighbourhood, with all 24 of zsmooth's
modes and the three vs-jetpack's `repair` adds, 26 to 28. One dispatch per processed plane, 16 bytes per thread, Gray/YUV/RGB at
u16, f16 or f32. Every mode is bit-exact against `zsmooth.Repair` 0.20 at every
depth, the frame edge included, and against `vsrgtools.repair` for 26 to 28.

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
- **Rings (26-28):** like 17, for the eight pairs of adjacent neighbours, and 27 and 28 for
  the opposite ones as well. 28 pairs the top left sample with the right one where 27 takes
  the left one. Only minimum and maximum, so exact at any depth.
  `ring_bounds` is shared with the filters that have a Repair inside. vs-jetpack runs these
  modes as expressions, which repeat the edge sample. One such mode makes it do so on every
  plane, whatever their modes. Here a plane's edge depends on its own mode only.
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
that out. `std.Convolution`, `std.Minimum` and `std.Maximum` replicate there
instead. A one-sample plane is where vsfeel leaves the reference:
zsmooth's `initFromCenterMirrored` reflects in an unsigned type and reads past
the plane, while the selects clamp to its only sample. Deliberate; do not copy.

No output staging: stores are already coalesced, and `gpu_out_stage_commit` adds
a full plane copy that lost 7% on coalesced stores. No input staging either
(`VSFEEL_REPAIR_STAGE` forces it): the copy costs 36% on the XTX (1080p u16 mode
3, cache-resident: 43.2k → 27.4k) and half the speed on an RTX 5090 (57.7k →
31.8k).

### RemoveGrain

`core.vsfeel.RemoveGrain(clip, mode)` is zsmooth's RemoveGrain with modes 0 to 24: Repair of a
clip with itself, in the same kernel with `REMOVE_GRAIN`, so that Repair's own SPIR-V stays the
same. `remove_grain.glsl` has the modes. Also for 8 to 15 bits, where 9 to 15 are the 16-bit
kernel: zsmooth saturates at the end of the type as well, not of the depth.

- **1-4** are Repair's networks for the ranks of the eight neighbours, without the centre.
- **5-9 and 18** are `try_pair` with a sample of the pair in place of the centre, which takes the
  centre out of the pair and keeps the order in which ties win.
- **Averages of floats (11, 12, 15, 16, 19, 20)** are the only ones that are not bit for bit. zsmooth's
  fast-math sums in an order of the compiler's choice: 2.4e-7 apart at f32. At f16 it also rounds
  after every addition, up to three steps of half away. Here half is rounded once.
- **13-16** make the first and the last row in any case, as zsmooth does. The original copied them.

### Median

`core.vsfeel.Median(clip, radius)` is zsmooth's Median, bit for bit in every format. A radius of
1 is RemoveGrain's mode 4. 2 and 3 have `median.comp`, a network of min and max:

- **Sharing:** a thread makes 4x2 samples. Each column is sorted once for all windows it lies in, and
  pairs of columns are merged once. 87 and 204 min/max per window are left, for two rows at a time.
- **Merges are macros, not loops.** They write out whole Batcher merges, and the compiler drops what
  no result needs. A list shorter than its half of a merge sits where the halves meet, and the
  comparisons with what is missing are left out.
- **Proof:** a network that is right for all 0/1 inputs is right for all. With sorted columns there
  are 6^5 and 8^7 of them per window. All were checked.
- **Half in 16-bit integers:** its bits in the order of the numbers, so two fit in a register.
- `std.Median` is the same as a radius of 1 but for the border, where it doesn't mirror as zsmooth does.
- A plane must be larger than the radius both ways, so that a mirrored sample exists.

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

- **2026-12-25 — modes 26 to 28.** RADV compiles all other modes to the same code as before.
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

## Do not retry

- **Median's merges as loops** over constant places, with `[[unroll]]`: RADV took 14 to 23 s for a
  kernel of 16-bit samples and made 240 000 instructions of it instead of 1300. With f32 it kept
  the loops and moved the samples through scratch memory.

## Debug env vars

- `VSFEEL_REPAIR_STAGE=0|1` — force the per-frame input copy (default: 0).
- `VSFEEL_DEBUG=1` — prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane (geometry and mode).
