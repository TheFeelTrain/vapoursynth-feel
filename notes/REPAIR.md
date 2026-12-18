# Repair — notes

**Shipped.** `core.vsfeel.Repair(clip, repair, mode)` clamps a clip between two
order statistics of the reference's 3x3 neighbourhood, for zsmooth's square
modes (1-4 and 11-14). One dispatch per processed plane, one sample per thread,
Gray/YUV/RGB at u16, f16 or f32. Every ported mode is bit-exact against
`zsmooth.Repair` at every depth on the fixture, the frame edge included.

| 1080p16, cached-frame harness, 3x5 s windows | vsfeel | zsmooth | ratio |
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

`src/filters/repair/repair.cpp` and `src/filters/repair/repair.comp` (header
comment there carries the mode shapes). The kernel loads the reference's 3x3
neighbourhood into registers and clamps the clip's own sample between the rank
pair: modes 1 and 11 need only the extremes, so they compile to a min/max tree
(the reference's own form), and the other six ranks sort with Batcher's odd-even
merge network (28 compare-exchanges with the centre cell, 19 without). The
output is always one of the input samples, so no store can round and the same
code serves every integer depth. Two modules per element type
(`-DINCLUDE_CENTER` and not); rank is a specialization constant, so the four
order statistics each shape serves need no extra module and a per-plane mode
list costs at most three pipelines.

`mode` is a per-plane list like every other vsfeel array argument: only the
planes the clip has are read, so a longer list is accepted and its extra entries
are inert (zsmooth rejects those; vsfeel does not copy that stricter validation).

The border is zsmooth's single-fold mirror (`step_lo`/`step_hi`: `-i` past the
low edge, `2*(n-1)-i` past the high one), applied as two selects per axis — what
makes the comparison exact at the frame edge. `std.Convolution`, and the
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

Mixed, not bandwidth-bound. At 1080p u16 mode 3 the kernel is 110 ISA
instructions at 43.0k fps (23.3 µs/frame incl. the harness's ~5.5 µs floor; its
own ~17.8 µs cover 12.44 MB logical traffic, ~700 GB/s, ~42% of peak issue).
Both levers move it, depending on the arm: the min/max tree (86 vs 110 instr.)
bought 12.7% with aliased clips, ~6% with a distinct reference frame (45.9k vs
43.0k). The arm is cache-resident, so it grades instruction throughput more
than memory: do not tune memory behaviour (staging, prefetch, block shape) on
it, and grade kernel work with `--repeat` medians or a chained-node slope
(N = 1/2/4 over one cached frame, which cancels the floor). Workgroup is the
32x8 floor shape; only the rank is specialized.

## Historical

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
- Two pixels per thread: adjacent samples share six of nine reference loads
  (-33% loads, -50% load-address arithmetic); f16 could sort in `f16vec2`. It
  doubles registers and complicates the right-edge fold, so it wants its own A/B.
- An interior fast path (branch on the four edge tests, fold only in the branch)
  was worth trying while the fold was 28 instructions; at two selects per axis
  there is much less left to remove.
- A selection network producing only the two needed order statistics should be
  smaller than the 28-comparator sort for some ranks. Prove it by exhaustive
  0/1 evaluation first; the tree-vs-sort gap (24 instructions, ~6%) bounds it.

## Debug env vars

- `VSFEEL_REPAIR_STAGE=0|1` — force the per-frame input copy (default: the
  device row, `vsfeel_stage_default`).
- `VSFEEL_DEBUG=1` — prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane (geometry, centre flag, rank).
