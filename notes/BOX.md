# Box — notes

**Shipped.** `core.vsfeel.Box(clip, width, height)` is a separable box scale
that runs on the device: each output pixel averages the source pixels inside its
box with equal weight when shrinking, and takes the single source sample the box
covers when growing (zimg's box stays one source pixel wide there). It handles
every plane of Gray/YUV/RGB, u16, f16 or f32, and any scale ratio in either
direction.

The reference is `vskernels.Box` (resize2's `Box` kernel), which `vsfeel.Box` is
written to match. Measured on the 640x360 fixture, every depth, every plane:

- bit-exact on u16 at every downscale ratio whose tap counts are all powers of
  two and at the fractional ratios that pair only one or two source pixels (2,
  4, 8, 1.5, 1.25, 1.75, 1.1, 4/3 all measure 0);
- ≤ 2 codes of 65535 on u16 where resize2's own float32 `1/count` is inexact,
  i.e. the tap counts 3, 5, 6, 7 (ratios 3, 2.5, 3.5, 5, 6);
- ≤ 2.4e-7 of the peak on f32 everywhere, and exactly 0 at most ratios;
- bit-exact on f16 at the power-of-two and one/two-pixel fractional ratios other
  than 8 (2, 4, 1.5, 1.25, 1.75, 1.1, 4/3), and one half step (4.88e-4 at the
  unit peak) otherwise. Two mechanisms: our f32 divide is allowed 2.5 ULP on the
  device, so a sum landing exactly on a half tie can narrow to the wrong
  neighbour (3, 2.5, 3.5, 5); and resize2's own AVX2 f16 vertical pass splits its
  window into two 8-tap blocks and round-trips the accumulator through half
  between them (6, 8).
- bit-exact at every depth and every plane on every upscale measured (2x, 4x,
  8x, 1.5x, 1.25x, 1.75x, 4/3x, 2.5x, 3.5x): the growing axis is a single-tap
  weight-1.0 gather, so no rounding happens, and a mixed up/down pair is exact
  because that gather commutes with the rounded downscale pass.

| 1080p GRAY16 source → half size, 1000 f, medians of 3 | 1080p→540p | 4K→1080p |
|---|---:|---:|
| resize2 (CPU), CPU frames both sides | 5522 | 1471 |
| **vsfeel.Box, device frames both sides** | **8143** | **2099** |
| vsfeel.Box, CPU frames both sides | 3408 | 874 |
| control: the same graph with no filter | 10811 | 2434 |

This table predates the wall-clock harness (`--frames` was removed; every arm is
now a `--seconds` window), so use the ratios, not the absolute fps.

Box is the fastest option only in the middle row. Standalone it loses to the CPU
resizer, because an upload and a download cost more than the resize does; it is
worth reaching for when its input and output are already on the device, which is
what `vsfeel.vsaa.feel_aa` does (see `notes/EEDI3AA.md`).

## Implementation

`src/filters/box/box.cpp` and `src/filters/box/box.comp`. Which passes run is per plane: both scales
both axes (vertical into a transient per-frame scratch from `gpu_frame_buffer`,
in the frame's own sample type, then horizontal out of it into the output
plane, with a barrier between), only the vertical when the width is unchanged
(it writes the output plane directly: same pitch, and `store_mid`/`store_dst`
are the same rounding), only the horizontal when the height is unchanged (it
reads the source), and the vertical alone as the copy for an identity plane.
The scratch is a buffer, not a frame, pitched at the source plane's stride, so
the horizontal pass reads contiguous taps.

The *rounded* intermediate is not an optimisation choice. resize2 quantises the
vertical result to the sample type before the horizontal pass; a single-pass
float accumulate differs from it by 1 code on ~0.2% of pixels. `store_mid`
therefore rounds half away from zero for u16, which is what resize2's integer
output does rather than the `roundEven` the other filters use, and narrows a
half with `OpFConvert`'s round-to-nearest-even for f16 (declared in
`tools/spirv_rte_half.py`). The scratch is the
frame's own sample type at every depth: the f16 path loads half, keeps every
accumulator f32, and narrows once per pass, so it is the f32 arithmetic with the
reference's own storage rounding.

**The tap window is a host-computed table, not a formula.** resize2's box is not
an area average: it averages the source pixels whose *centres* fall inside the
output pixel's box, so at a fractional downscale the tap count alternates and
some output pixels decimate outright (120→80 is 1,2,1,2…). `box_taps()`
reproduces zimg's `compute_filter` coordinate loop expression for expression
(the same `pos = (i + 0.5) / scale`, `round_halfup`, half-integer sample
positions and `(xpos - pos) * step` box test) and stores the resulting
contiguous run as `(first tap, count)`; the shader runs an exact integer loop
over it. A closed-form "cell boundaries" formula disagrees with zimg whenever a
boundary lands exactly on a sample centre (measured: 613→306 and 613→612),
which is why the loop is mirrored rather than simplified.

Growing an axis falls out of the same loop: zimg clamps `step` to 1, so the box
stays one source pixel wide and exactly one sample centre lands inside it. The
table entry is then a single tap, i.e. a nearest-neighbour gather with zimg's
tie rule, and the shader's `acc / count` is a division by 1. Each plane has its
own x/y tables (one pair per plane in the tap buffer): a subsampled plane's
dimensions are its own, and the ratio equality that would let chroma read the
luma table is an accident of the format's divisibility rule, not something the
kernel should depend on.

An output width/height that a subsampled format cannot store (odd width on
4:2:0/4:2:2, odd height on 4:2:0) is rejected at creation. The output-stride
probe frame is allocated at the requested size, and the core treats an illegal
subsampled size as a fatal error, so this cannot be left to the probe.

Smaller things worth knowing: the pass flags are `run_vert`/`run_horiz` per
plane, so an identity plane runs the vertical as its copy, a width-unchanged
plane writes the destination directly, and a height-unchanged plane reads the
source. Both strides are read off scratch frames at creation, because a GPU
frame's stride is the CPU frame's; the per-plane tables are concatenated into
one host visible buffer like GaussBlur's weights; the io variant (u16/f16/f32)
is one compile-time `-D` selected from the input format (half is `stFloat` +
16 bits), so Box ships six SPIR-V variants, two passes times three depths.

### Tests
`tests/test_box.py` — reference comparison per downscale ratio × depth and per
color family at every depth, the same sweep for upscales (bit-exact), mixed
up/down axes, boundary ratios on cropped/odd sources (613→306, 613→612,
613→614), the subsampled-dimension validation (a subprocess, because the
pre-fix path aborted the interpreter), width-only/height-only, tiny legal
targets, parallel load, residency, identity, determinism, frame properties,
validation. `tests/test_vsaa.py` covers the chain that uses it, including a Box
supersampler that now stays resident.

## Performance

The kernel is two dispatches, one load per tap, no shared memory: the vertical
pass runs `SRC_W × DST_H` outputs and the horizontal pass `DST_W × DST_H`.
Subtracting the no-filter control above, Box's own work is **~30 µs/frame at
1080p→540p and ~65 µs at 4K→1080p**; total-to-total (device frames both sides,
which is what the table's fps implies) it is ~123/476 µs against ~181/680 µs for
the CPU resizer. The marginal figure is not comparable to the resizer's total
frame time.

An upscale is the same two gathers with a 1-tap table, so it is not the cost:
1080p→4K u16 measured **16 279 fps against resize2's 1 215** (harness defaults,
medians of 3, a device-resident vsfeel arm and a downloaded reference arm). The
margin is far larger than any downscale row because the CPU resizer is
interpolating 4K output while the device only gathers it.

Everything else in the standalone row is the round trip: at 1080p a u16 upload or
download is ~100 µs, so CPU frames on both sides cost ~200 µs more than the
resize itself. With device frames on both sides there are no transfers at all,
and that is the entire win — 1.5x the CPU resizer at 1080p and 1.4x at 4K, plus
the transfer saving it contributes to the `feel_aa` chain. That chain's headline
is driver-dependent (see `notes/EEDI3AA.md`): the same saving that is +11.9%
under the default RADV queue behaviour is +1.5% with
`RADV_EXPERIMENTAL=transfer_queue`, because a real transfer queue hides the
copies this filter removes.

## Historical

- **2026-11-24 — Box grew upscales, and `feel_aa`'s Box supersampler stayed
  resident.** The kernel already reproduced zimg's loop, so allowing `dst > src`
  turned every growing axis into a single-tap table: bit-exact at every depth,
  and a mixed up/down scale is exact too because the gather commutes with the
  rounded pass. Tap tables became per plane, and the host `resize2.Custom`
  fallback `feel_aa` used for a Box supersampler was removed, so that step
  inserts no transfer.

- **2026-11-10 — one-axis downscales stopped materialising the scratch.** A
  plane whose width is unchanged ran a full horizontal pass over a 1-tap table,
  i.e. a write+read of the two-pass scratch to copy a column. The vertical pass
  now writes the output plane directly (same pitch, identical rounding), so the
  scratch, the second dispatch and its barrier are gone; an identity plane runs
  that same pass as its copy, which is why the pass flags are `run_vert`/
  `run_horiz` rather than skips. Measured against the previous binary at
  1080p u16, ABBA n=12: height-only 41 557 -> 46 740 fps (**+12.5%**); at
  2160p, u16 17 883 -> 25 284 (**+41.4%**) and f32 10 628 -> 14 696
  (**+38.3%**). The both-axes and width-only paths are unchanged (45 380 vs
  45 699 and 46 651 vs 46 530 fps). The benchmark's `--box-args "axis=..."` is
  new: it is what makes those one-axis paths measurable at all.

- **2026-11-10 — the workgroup shape was swept: 64x4 ships, 32x8 is noise.** Both
  passes were 16x8, so a warp spanned two output rows and only half a 64-byte
  sector per u16 row. A same-session A/B with a shape knob (ABBA, n=12, 3 s,
  medians) puts **64x4** at +2.1% (1080p->540p u16), +1.3% (4K->1080p u16) and
  +1.9% (4K->1080p f32), and flat at 1080p->540p f32 (-0.1%); **32x8** is noise
  across the same four cases (+1.1%, -0.4%, +0.6%, +0.0%). Device's shape is now
  chosen at creation: 64x4 when `maxComputeWorkGroupInvocations >= 256` and a
  64-wide workgroup, else 16x8 (the 128-invocation floor shape). The pixels do
  not move: the local size is the only difference, and a sha1 comparison across
  the shapes is in `tests/test_device_limits.py`.

- **2026-10-12 — the Merge composition.** The first version reproduced resize2's
  rounded 2x2 mean from shipped filters only: `std.Merge(0.5)` of a plane and a
  one-pixel-shifted `Point` copy, bit-exact on u16 and within 1e-6 on f32, with
  no new filter to maintain. It lost on cost — 5–6 full-size passes per
  downscale, twice per `feel_aa` frame, leaving that chain at 135.0 fps against
  143.0 for the native kernel (default driver; both arms measured under it, so
  the +6% is the same-session result, the absolutes are not — see Performance).
- **Fractional ratios were going to be refused.** The first design supported only
  integer tap counts, on the theory that a shader-side `ceil(i*s - 0.5)` at a
  fractional ratio is a float32 tie waiting to move a tap. Computing the window
  in `double` on the host removes that risk, so the general case came back for
  free.
- **A `std.Convolution` composition was rejected**: the core refuses even kernels
  ("matrix must contain exactly 9, 25, 49…"), and this build's `std.Expr` has no
  relative pixel access.
- **2026-10-18 — f16 shipped without full f32.** The scratch stays the frame's
  sample type, so a half clip rounds the intermediate to half like resize2; the
  residuals are under the banner's f16 bullet. A host-computed reciprocal was
  tried to remove the fdiv ties: ACO contracts the multiply into the half store's
  `v_fma_mixlo_f16` and re-rounds the tie once, with or without a `precise`
  qualifier (`NoContraction` survives into the SPIR-V and is ignored), so it
  changed nothing and was reverted.

## Open work

- **A fused both-axis upscale is unmeasured.** Growing both axes runs two exact
  gathers through the scratch; one dispatch could read the source directly. It
  wins only if the second gather is a visible share of the chain, so measure
  before adding a variant.
- **A fused single-pass downscale is not worth building.** At ratio 2 the
  plain fused gather reads each source sample twice (once per output column),
  which is exactly the scratch round-trip it removes, and across lanes it reads
  every other column, so it also doubles the lines touched; an LDS-staged source
  tile would fix the coalescing and is the only form that could win, at a
  rewrite of both passes. The ordering-only alternative measured exactly neutral
  (one barrier for every plane instead of one per plane: 45 704.8 vs 45 705.0
  fps), so the barrier count is not the limiter either.
- **The u16 residual is zimg's coefficient quantization, not a float divide**
  (see Historical). Making it exact needs zimg's error-diffused 14-bit
  coefficient table and an int32 MAC; until then the bound is content-dependent:
  the fixture stays within 2 codes, a full-range plane reaches 4 at ratio 7
  (`tests/test_box.py`'s `HIGH_CONTRAST_BOUNDS`).
- Do not re-introduce the Merge composition "because it needs no new filter": it
  is bit-exact and ~8 fps slower on the chain that uses this one.
- Do not chase the f16 half-step residue at ratios 3/2.5/3.5/5 with a host
  reciprocal: mechanism under Historical. Ratios 6 and 8 are resize2's own f16
  tap blocking and are not ours to match.

### Do not retry

- **Staged input.** On an RTX 5060 a private copy measured **-9.45%** (4358 ->
  3946 fps, ABBA n=20): Box reads coalesced and single-pass, so the copy is
  pure overhead.
- **Staged output.** **-2% on an RTX 5060**: the stores are already coalesced,
  so the bulk copy is added work.
- **Block 16 or 64.** Block 16 measured **0.43x on an RTX 5060**; the default
  already picks 64 where it fits, and 16 leaves too few lanes per row.

## Debug env vars

- `VSFEEL_BOX_BLK_X=16|64` — forces the workgroup width (`64` is 64x4, `16` is
  16x8); creation refuses a shape the device cannot launch. `VSFEEL_DEBUG=1`
  prints the chosen one as `[box] shape=`.
