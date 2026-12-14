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

The harness hands both arms device-resident frames, which is the chain Repair
actually runs in: its clip comes from another GPU filter, so a CPU filter in the
same graph pays the download and the ratios are a kernel-versus-CPU statement,
not a tuning target. (`--adaptive-cache` leaves the CPU arm in its own host chain
instead and reads 10.8x, a chain a GPU graph never gives it.) The reference clip
is the input shifted by one frame, so the two reads hit different buffers: while
the benchmark passed `Repair(clip, clip)` both reads aliased one buffer and every
absolute number was inflated.

| 1080p, 10-frame loop (200 outputs), single vspipe window | vsfeel | reference | ratio |
|---|---:|---:|---:|
| `feel_contrasharp(sharp=fine_sharp)`, u16 YUV420P16 | 1554 | 162 | 9.6x |
| `feel_contrasharp` (default mode 3), u16 YUV420P16 | 1610 | 275 | 5.9x |

Those two are `vsfeel.feel_contrasharp` against `vsrgtools.contrasharpening`,
measured before the kernel rounds in `## Historical`, so their vsfeel side is
conservative; three single-window runs, not graded medians.

## Implementation

`src/filters/repair/repair.cpp` and `src/filters/repair/repair.comp`. The kernel loads the reference's 3x3
neighbourhood into registers and clamps the clip's own sample between the rank
pair: modes 1 and 11 need only the two extremes, so they compile to a min/max
tree (the reference's own form), and the other six ranks sort with Batcher's
odd-even merge network (28 compare-exchanges with the centre cell, 19 without).
The output is always one of the input samples, so no store can round and the
same code serves every integer depth.

Two modules per element type (`-DINCLUDE_CENTER` and not); the rank is a
specialization constant, so the four order statistics each shape serves need no
extra module and a per-plane mode list costs at most three pipelines.

`mode` is a per-plane list like every other vsfeel array argument: only the
planes the clip has are read, so a longer list is accepted and its extra entries
are inert. zsmooth rejects those, a stricter validation vsfeel does not copy.

The border is zsmooth's single-fold mirror (`-i` past the low edge,
`2*(n-1)-i` past the high one), applied by `step_lo`/`step_hi` as two selects per
axis. That is what makes the comparison exact at the frame edge:
`std.Convolution`, and the `std.Minimum`/`std.Maximum` shortcut that
`feel_dehalo` uses for mode 1, replicate there instead. A one-sample plane is
where vsfeel leaves the reference: `initFromCenterMirrored`
(`reference/zsmooth/src/common/grid.zig:73`) reflects in an unsigned type and
reads past the plane, while the selects clamp to its only sample. Deliberate, do
not copy.

No output staging: the stores are already coalesced into the destination plane,
and `gpu_out_stage_commit` adds a full plane copy that lost 7% on coalesced
stores. The inputs are staged per frame by default where the row asks
(`VSFEEL_REPAIR_STAGE`, see `vsfeel_stage_default`), because a core frame plane
is allocated host-visible-preferred and reading one in place measured 1.2x-5.7x
slower there across seven filters. The copy costs 36% here (1080p u16, mode 3,
cache-resident inputs: 43.2k → 27.4k fps on the RX 7900 XTX), so the default
follows the row; Repair's own NVIDIA number is unmeasured, and the switch
exists so it can be graded on an NVIDIA box.

## Performance

Mixed, not bandwidth-bound. At 1080p u16 mode 3 the kernel is 110 ISA
instructions and runs at 43.0k fps, i.e. 23.3 µs/frame including the harness's
~5.5 µs per-frame floor (measured separately on a filter-free GPU chain). Its
own ~17.8 µs cover 12.44 MB of logical traffic (read clip, read reference,
write), about 700 GB/s, and 2.07M samples x 110 instructions is ~12.8 T
lane-ops/s, about 42% of the 30.7 T/s this part can issue.

Both levers move it, and a win depends on the arm that measured it: the min/max
tree is 86 instructions against 110 and bought 12.7% while the benchmark's two
clips aliased one buffer, but about 6% once the reference clip became a distinct
frame (45.9k vs 43.0k). The arm is cache-resident, so it grades instruction
throughput more than memory: do not tune memory behaviour (staging, prefetch,
block shape) on it, and grade kernel work with `--repeat` medians or a
chained-node slope (N = 1/2/4 over one cached frame, which cancels the floor).
The workgroup is the 32x8 floor shape and only the rank is specialized.

## Historical

- **2026-11-28 — the Python rank emulation.** Before the kernel, the contra helpers built
  the order statistics from eight single-tap `std.Convolution` shifts plus one
  `std.Expr`: an order statistic is a lattice polynomial, so the rank was a
  closed-form min-of-max over 84 triples. It was exact away from the edge and
  fully resident, but nine dispatches put the node at about zsmooth's CPU speed
  and it could not mirror at the border. Replaced by the kernel above: one
  dispatch, 3.6x, exact there.
- **2026-12-04 — the border fold and the mode-1 tree.** The general mirror was 28
  of the kernel's 132 instructions and every interior sample paid it; the
  two-select ±1 form removed ~22 and moved mode 3 from 40.8k to 44.4k fps. Mode 1
  ran the full 28-comparator sort to get its two extremes; the min/max tree took
  it from 46.9k to 50.4k. Config: 1080p u16, 3x5 s windows, the harness's
  then-aliased reference clip, so those absolute fps are void; the deltas are
  same-harness and valid.

## Open work

- zsmooth's four-pair clipping modes (5-9, 15-24) and its closest-pixel mode
  (10) are not ported; `Repair` refuses them at creation. They need the
  opposite-pair orderings and their tie-break chain, not the sort.
- 8-bit and 10/12-bit input is refused, like every other vsfeel filter. The
  selection itself is depth-agnostic, so this is a variant-table question, not a
  kernel one.
- `std.Median` replicates at the edge where zsmooth's median mirrors, so the
  contrasharpening chains differ inside a 1-2 px ring. A median kernel would
  remove that ring; this kernel cannot, it is a different operator.
- The `|limit| < |diff|` switch in `contrasharpening` turns a one-code
  difference in a pre-sharpened clip into a visible one at tied pixels, which is
  why `feel_sharp`'s output is within two codes of the reference rather
  than exact: it is this one-pass 3x3 mean against vszip's two-pass box blur.
- Two pixels per thread: adjacent samples share six of their nine reference
  loads (-33% loads, -50% of the load-address arithmetic), and f16 could sort in
  `f16vec2`. It doubles the register footprint and complicates the right-edge
  fold, so it wants its own A/B before anything lands.
- An interior fast path (branch on the four edge tests, fold only in the branch)
  was worth trying while the fold was 28 instructions; at two selects per axis
  there is much less left to remove.
- A selection network that produces only the two needed order statistics should
  be smaller than the 28-comparator sort for some ranks. It must be proved by
  exhaustive 0/1 evaluation first, and the tree-vs-sort gap (24 instructions,
  about 6%) bounds what it can win.

## Debug env vars

- `VSFEEL_DEBUG=1` prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane with its geometry, centre flag and rank.
- `VSFEEL_REPAIR_STAGE=0|1` forces the per-frame input copy (default: the
  device row, see `vsfeel_stage_default`).
