# Repair — notes

**Shipped.** `core.vsfeel.Repair(clip, repair, mode)` clamps a clip between two
order statistics of the reference's 3x3 neighbourhood, for zsmooth's square
modes (1-4 and 11-14). One dispatch per processed plane, one sample per thread,
Gray/YUV/RGB at u16, f16 or f32. Every ported mode is bit-exact against
`zsmooth.Repair` at every depth on the fixture, the frame edge included.

| 1080p, 10-frame loop (200 outputs), single vspipe window | vsfeel | reference | ratio |
|---|---:|---:|---:|
| Repair alone (mode 3), u16 | 2657 | 747 | 3.6x |
| `feel_contrasharp(sharp=fine_sharp)`, u16 YUV420P16 | 1554 | 162 | 9.6x |
| `feel_contrasharp` (default mode 3), u16 YUV420P16 | 1610 | 275 | 5.9x |

The last two are `vsfeel.feel_contrasharp` against
`vsrgtools.contrasharpening`; the GPU arm amortises one upload over the looped
frames, which is the chain a GPU filter actually runs in. Three runs of one
window each, not graded medians: read the ratios.

## Implementation

`src/repair.cpp` and `src/repair.comp`. The kernel loads the reference's 3x3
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
`2*(n-1)-i` past the high one). That is what makes the comparison exact at the
frame edge: `std.Convolution`, and the `std.Minimum`/`std.Maximum` shortcut that
`feel_dehalo` uses for mode 1, replicate there instead.

No output staging: the stores are already coalesced into the destination plane,
and `gpu_out_stage_commit` adds a full plane copy that lost 7% on coalesced
stores. The inputs are staged per frame by default on NVIDIA
(`VSFEEL_REPAIR_STAGE`, see `vsfeel_stage_default`), because a core frame plane
is allocated host-visible-preferred and reading one in place measured 1.2x-5.7x
slower there across seven filters. The copy costs 28% here (1080p u16, mode 3,
cache-resident inputs: 45.1k → 32.3k fps on the RX 7900 XTX), so the default
follows the vendor; Repair's own NVIDIA number is unmeasured, and the switch
exists so it can be graded before that default moves.

## Performance

For the six mid ranks the sort is the whole kernel: 3x3 L1-resident loads, 28
branch-free compare-exchanges in registers, one store. Modes 1 and 11 are the
16-instruction min/max tree instead, and that is the whole difference between
50.4k and 44.8k fps (1080p u16, 3x5s windows). The workgroup is the 32x8 floor
shape and only the rank is specialized.

## Historical

- **2026-11-28 — the Python rank emulation.** Before the kernel, the contra helpers built
  the order statistics from eight single-tap `std.Convolution` shifts plus one
  `std.Expr`: an order statistic is a lattice polynomial, so the rank was a
  closed-form min-of-max over 84 triples. It was exact away from the edge and
  fully resident, but nine dispatches put the node at about zsmooth's CPU speed
  and it could not mirror at the border. Replaced by the kernel above: one
  dispatch, 3.6x, exact there.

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

## Debug env vars

- `VSFEEL_DEBUG=1` prints `[repair] depth=... planes=... kernels=...` and one
  line per processed plane with its geometry, centre flag and rank.
- `VSFEEL_REPAIR_STAGE=0|1` forces the per-frame input copy (default: on for
  NVIDIA, see `vsfeel_stage_default`).
