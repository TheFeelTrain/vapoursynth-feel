# Box — notes

**Shipped.** `core.vsfeel.Box(clip, width, height)` is a separable box scale on
the device: each output pixel averages the source pixels inside its box with
equal weight when shrinking, and takes the single source sample the box covers
when growing (zimg's box stays one source pixel wide there). Every plane of
Gray/YUV/RGB, u16/f16/f32, any scale ratio either direction. Written to match
`vskernels.Box` (resize2). Measured on the 640x360 fixture, every depth/plane:

- bit-exact on u16 at every downscale whose tap counts are all powers of two and
  at the fractional ratios pairing one or two pixels (2, 4, 8, 1.5, 1.25, 1.75,
  1.1, 4/3 all 0); ≤2 codes where resize2's float32 `1/count` is inexact (tap
  counts 3, 5, 6, 7 — ratios 3, 2.5, 3.5, 5, 6); ≤2.4e-7 of peak on f32
  everywhere (exactly 0 at most ratios);
- bit-exact on f16 at the power-of-two and one/two-pixel ratios other than 8,
  one half step (4.88e-4) otherwise. Two mechanisms: our f32 divide is allowed
  2.5 ULP on device, so a sum on a half tie can narrow to the wrong neighbour
  (3, 2.5, 3.5, 5); resize2's AVX2 f16 vertical splits its window into two 8-tap
  blocks and round-trips the accumulator through half between them (6, 8);
- bit-exact at every depth/plane on every upscale measured (2x..3.5x): the
  growing axis is a single-tap weight-1.0 gather, so no rounding happens, and a
  mixed up/down pair is exact because that gather commutes with the rounded
  downscale pass.

| 1080p GRAY16 source → half size, 1000 f, medians of 3 | 1080p→540p | 4K→1080p |
|---|---:|---:|
| resize2 (CPU), CPU frames both sides | 5522 | 1471 |
| **vsfeel.Box, device frames both sides** | **8143** | **2099** |
| vsfeel.Box, CPU frames both sides | 3408 | 874 |
| control: the same graph with no filter | 10811 | 2434 |

This table predates the wall-clock harness (ratios only). Box is fastest only in
the middle row: standalone it loses to the CPU resizer (upload+download cost
more than the resize); it pays when input/output are already on device, which
is what `feel_aa` does (see `notes/EEDI3AA.md`).

## Implementation

`src/filters/box/box.cpp` + `box.comp`. Per plane: both scales both axes
(vertical into a transient per-frame scratch in the frame's own sample type,
then horizontal into the output plane, barrier between), vertical only when
width is unchanged (writes the output directly: same pitch, `store_mid`/
`store_dst` round identically), horizontal only when height is unchanged (reads
the source), vertical alone as the copy for an identity plane. The scratch is a
buffer pitched at the source plane's stride, so the horizontal pass reads
contiguous taps.

The *rounded* intermediate is not an optimisation choice: resize2 quantises the
vertical result to the sample type before the horizontal pass (a single-pass
float accumulate differs by 1 code on ~0.2% of pixels). `store_mid` rounds half
away from zero for u16 (resize2's integer output, not the `roundEven` other
filters use) and narrows half with round-to-nearest-even (`tools/spirv_rte_half.py`);
the f16 path loads half, keeps accumulators f32, narrows once per pass — f32
arithmetic with the reference's own storage rounding at every depth.

**The tap window is a host-computed table, not a formula** (`box_taps()` in
`box.cpp`, whose comment carries the full derivation): resize2's box averages
the source pixels whose *centres* fall inside the output pixel's box, so at a
fractional downscale the tap count alternates and some outputs decimate
outright. The loop mirrors zimg's `compute_filter` expression for expression
and stores `(first tap, count)`; the shader runs an exact integer loop. A
closed-form "cell boundaries" formula disagrees whenever a boundary lands
exactly on a sample centre (613→306, 613→612 measured). Growing falls out of
the same loop (`step` clamped to 1: single tap, nearest-neighbour with zimg's
tie rule, division by 1). Each plane has its own x/y tables — subsampled
planes have their own dimensions, and ratio equality with luma is an accident
of the format, not something the kernel should depend on.

**Subsampled chroma follows `_ChromaLocation`.** zimg keeps a chroma sample at
the same place in its luma group on both sides of the scale, so the window
moves by `s - s / scale`, `s = 0.5 - 0.5 / 2^subsampling` for left and top (0.25
in 4:2:0, 0.375 in 4:1:1), `-s` for bottom, 0 for centre. A missing or negative
property is left, above 5 is a frame error, both as resize2. The property is per
frame, so a subsampled axis gets one table per siting at creation and the frame
picks its table offset (a push constant). At large enough ratios (3x down in
4:2:0) a shifted window crosses one edge; zimg mirrors it, so edge samples count
twice. The table keeps those taps out of range and the shader mirrors them behind the
`MIRROR` specialization constant, which is 0 (compiled out) for every pass where
no window crosses. At exactly 2x every siting picks the same samples as centre.

An output size a subsampled format cannot store is rejected at creation (the
stride-probe frame is allocated at the requested size and the core treats an
illegal subsampled size as fatal). Pass flags are `run_vert`/`run_horiz` per
plane; strides are read off scratch frames at creation; six SPIR-V variants (two
passes × three depths, half is `stFloat`+16).

### Tests
`tests/test_box.py` — reference comparison per downscale ratio × depth and per
colour family, the same sweep for upscales (bit-exact), every chroma siting
(per frame, on four subsamplings; the fixtures themselves are centre-sited, which
hides a missing shift), mixed up/down axes,
boundary ratios on cropped/odd sources (613→306/612/614), subsampled-dimension
validation (subprocess: the pre-fix path aborted the interpreter), width-only/
height-only, tiny legal targets, parallel load, residency, identity,
determinism, frame properties, validation. `tests/test_vsaa.py` covers the
chain that uses it, including a Box supersampler that stays resident.

## Performance

Two dispatches, one load per tap, no shared memory. Subtracting the no-filter
control, Box's own work is ~30 µs/frame at 1080p→540p, ~65 µs at 4K→1080p;
total-to-total it is 1.5x the CPU resizer at 1080p and 1.4x at 4K with device
frames both sides. An upscale is the same gathers with a 1-tap table (1080p→4K
u16 16 279 vs resize2 1 215 fps: the CPU interpolates 4K output, the device only
gathers it). Everything else standalone is the round trip (~100 µs per u16
1080p transfer). The device-frame win is driver-dependent exactly as
`feel_aa`'s is (`notes/EEDI3AA.md`).

## Historical

- **2026-11-24 — Box grew upscales, and `feel_aa`'s Box supersampler stayed
  resident.** The kernel already reproduced zimg's loop, so `dst > src` became
  a single-tap table (bit-exact; mixed up/down exact because the gather commutes
  with the rounded pass). Tap tables became per plane and the host
  `resize2.Custom` fallback `feel_aa` used was removed.
- **2026-11-10 — one-axis downscales stopped materialising the scratch.** A
  width-unchanged plane ran a full horizontal 1-tap pass (a write+read of the
  scratch to copy a column); the vertical pass now writes the output directly,
  and an identity plane runs that pass as its copy — hence `run_vert`/
  `run_horiz` flags. Height-only +12.5% at 1080p, +41% at 2160p (same-harness
  deltas; both-axes/width-only unchanged).
- **2026-11-10 — workgroup shape swept: 64x4 ships, 32x8 is noise.** 16x8 left
  half a 64-byte sector per u16 row; 64x4 is +1-2%, chosen at creation when the
  device allows 256 invocations and a 64-wide group (else 16x8). Pixels do not
  move (local size only; sha1 across shapes in `tests/test_device_limits.py`).
- **2026-10-12 — the Merge composition.** The first version reproduced
  resize2's rounded 2x2 mean from shipped filters (`Merge(0.5)` of a plane and
  a shifted `Point` copy): bit-exact, no new filter, but 5-6 full-size passes
  lost to the native kernel on the chain that uses it. Superseded; do not
  re-introduce (Open work).
- **Fractional ratios were going to be refused** (integer tap counts only, on
  theory a shader `ceil` tie could move a tap). Computing the window in host
  `double` removes that risk, so the general case came back free.
- **A `std.Convolution` composition was rejected**: the core refuses even
  kernels, and this `std.Expr` has no relative pixel access.
- **2026-10-18 — f16 shipped without full f32** (scratch stays the sample type,
  so half rounds the intermediate like resize2). A host reciprocal to remove
  the fdiv ties changed nothing: ACO contracts it into the half store's
  `v_fma_mixlo_f16` and re-rounds the tie once, `precise` or not. Reverted.

## Open work

- **A fused both-axis upscale is unmeasured.** Growing both axes runs two exact
  gathers through scratch; one dispatch could read the source directly. Measure
  before adding a variant.
- **A fused single-pass downscale is not worth building.** At ratio 2 the fused
  gather reads each source sample twice — exactly the scratch round-trip it
  removes — and touches every other column across lanes. Only an LDS-staged tile
  could win, at a rewrite of both passes. (Barrier count is not the limiter:
  one barrier per plane instead of per plane measured exactly neutral.)
- **The u16 residual is zimg's coefficient quantization, not a float divide.**
  Exactness needs zimg's error-diffused 14-bit table and int32 MAC; until then
  the bound is content-dependent (fixture ≤2 codes; full-range reaches 4 at
  ratio 7, `HIGH_CONTRAST_BOUNDS` in `tests/test_box.py`).
- Do not re-introduce the Merge composition; do not chase the f16 half-step
  residue at 3/2.5/3.5/5 with a host reciprocal (Historical). Ratios 6 and 8
  are resize2's own f16 tap blocking, not ours to match.

## Do not retry

- **Staged input** (-9.45% on an RTX 5060) and **staged output** (-2%): Box
  reads/writes are already coalesced single-pass, so both copies are pure
  overhead.
- **Block 16 or 64 as such**: 16 measured 0.43x (too few lanes per row); 64 is
  already the default where it fits.

## Debug env vars

- `VSFEEL_BOX_BLK_X=16|64` — forces the workgroup width (64x4 vs 16x8); creation
  refuses a shape the device cannot launch. `VSFEEL_DEBUG=1` prints `[box] shape=`.
