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

`src/filters/box/box.cpp` + `box.comp`. One dispatch per plane: a thread
averages the rows of its box for each column, rounds that to the sample type,
then averages the columns. An axis that keeps its size or grows is the same loop
with one tap. A shrinking plane reads each source sample about once, since a box
window rarely overlaps its neighbour's. When one axis grows and the other
shrinks, neighbouring outputs average the same rows again: 1920x1080 to 3840x270
loads each sample twice.

From a reduction of 2, a row is read in groups of four samples, and those outside
the window are dropped before the sum. Below 2, where a window has one or two
columns, single loads are 10-20% faster. A thread loads up to four rows and four
groups of each row together (`ROWS` and `FOURS`, from the plane's reduction). Both
matter where the output is small. The loads do not depend on each other, but a loop
issues the next round only after the last, so few threads with many rounds wait on
memory. And the groups of a row share a cache line: one group per pass over the
rows fetches each line again for the next group, which ran at 0.43x of the two-pass
kernels at 1/16 in f32 on an RTX 2080 Ti. Loaded together it is 1.29x. The order of
the additions is the same either way.

The workgroup is 64x2, on every device. The shape hardly matters on most cards, but
16x8 ran 1920x1080 to 3840x2160 in f32 at 0.74x of the two-pass kernels on an RTX
5090 and 64x2 at 1.06x. The GPU was waiting there, at half its usual power.

An axis that keeps its size does not read its tap table (`SAME_X`, `SAME_Y`). The
two-pass kernels ran such a scale as a single pass too, so there is no scratch to
save, and the extra table load made 1920x1080 to 960x1080 0.67x to 0.93x.

The *rounded* column average is not an optimisation choice: resize2 quantises
the vertical result to the sample type before the horizontal pass (a plain float
accumulate differs by 1 code on ~0.2% of pixels). `quantize` rounds half away
from zero for u16 (resize2's integer output, not the `roundEven` other filters
use) and to the nearest half, ties to even, for f16. **The half rounding is
integer arithmetic on the float's bits**: lavapipe drops a conversion to half and
back, which left 2-8% of f16 samples a step off. Accumulators are f32 at every
depth.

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
`MIRROR_X` and `MIRROR_Y` specialization constants, which are 0 (compiled out) for
an axis where no window crosses. At exactly 2x every siting picks the same samples as centre.

An output size a subsampled format cannot store is rejected at creation (the
stride-probe frame is allocated at the requested size and the core treats an
illegal subsampled size as fatal). Strides are read off scratch frames at
creation; the tables are uploaded to VRAM; one SPIR-V module per depth.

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

One dispatch, no shared memory. 1080p u16 to half size moves 5.2 MB; two passes
moved 9.3. Speed over the two-pass kernels, 1920x1080 source, u16 / f32: GPU time,
and fps at 16 requests on the RTX 5090 (2026-12-24):

| to | RTX 5060 (580.126.09) | RTX 3060 (580.126.09) | RTX 2080 Ti (595.112.07) | RTX 5070 Ti Laptop (615.78.08) | RTX 5090 (620.85.02), fps |
|---|---|---|---|---|---|
| 3840x2160 | 1.28 / 1.61 | 1.56 / 1.60 | 1.66 / 1.65 | 1.15 / 1.37 | 1.00 / 1.06 |
| 1280x720 | 1.81 / 1.69 | 2.33 / 2.05 | 2.27 / 2.12 | 1.74 / 1.72 | 1.17 / 1.16 |
| 960x540 | 2.06 / 2.09 | 2.48 / 1.87 | 2.46 / 1.94 | 2.61 / 1.75 | 1.21 / 1.16 |
| 480x270 | 1.90 / 1.57 | 1.75 / 1.42 | 1.70 / 1.45 | 2.79 / 1.30 | 1.17 / 1.11 |
| 240x135 | 1.32 / 1.19 | 1.41 / 1.31 | 1.47 / 1.35 | 1.54 / 1.07 | 1.07 / 1.05 |
| 120x68 | 1.29 / 1.28 | 1.32 / 1.28 | 1.49 / 1.30 | 1.74 / 1.39 | 1.03 / 1.02 |
| 80x45 | 0.64 / 1.15 | 0.91 / 1.12 | 0.91 / 0.87 | 0.50 / 0.81 | 0.81 / 0.65 |
| 1920x540 | 1.04 / 1.01 | 1.37 / 1.07 | 1.37 / 1.15 | 1.04 / 1.02 | 0.99 / 1.00 |
| 960x1080 | 1.08 / 1.25 | 1.01 / 1.02 | 0.96 / 1.02 | 1.03 / 1.09 | 0.99 / 1.01 |
| 3840x270 | 0.88 / 1.01 | 1.56 / 1.36 | 1.41 / 1.66 | 0.98 / 0.98 | – |

On the RTX 5090 2160p to 1080p in 4:2:0 u16 is 2.06x. A Radeon
8060S (RADV 26.2.4), fps at 8 requests: 1.5x / 1.6x at 1/2 and 1.3x / 1.4x at 1/4.

Slower:

- 1/24 per axis on most cards, up to 11 us a frame, since 3,600 threads do 12 rounds
  of loads each.
- 1/8 and 1/16 on the Radeon, 0.88x to 0.93x in fps, though one frame's GPU time is
  not longer. Between two blurs it is level. Four rows and four groups at once is the
  best of the combinations measured there, and 16x8 is at most 3% faster.
- Growing one axis while the other shrinks a lot (3840x270) on the RTX 5060 in u16,
  since neighbours average the same rows again.
- On the RTX 5090 in f32, 1920x1080 to 3840x1080 and 1280x720 to 3840x2160, 0.94x.

fps, 8 requests, RTX 5060 / RTX 5070 Ti Laptop: 1.6x / 2.0x at 1/2 in u16, 1.5x /
1.6x in f32, 1.1x to 1.2x at 1/8 and 1/16. Between two GaussBlurs 1.3x at 1/2, 1.2x
at 1/4 and 1.1x at 1/8.

The rest of this section is from the two-pass kernels. Subtracting the no-filter
control, Box's own work was ~30 µs/frame at 1080p→540p, ~65 µs at 4K→1080p. An
upscale is the same gathers with a 1-tap table (1080p→4K u16 16 279 vs resize2
1 215 fps: the CPU interpolates 4K output, the device only gathers it).
Everything else standalone is the round trip (~100 µs per u16 1080p transfer).
The device-frame win is driver-dependent exactly as `feel_aa`'s is
(`notes/EEDI3AA.md`).

## Historical

- **2026-12-24 — one pass instead of two.** The scratch between the passes was
  almost half of the traffic. An earlier note held that one pass reads each sample
  twice; that is true of a thread that averages a whole row, not of one that
  averages its own box.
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
- **2026-11-10 — workgroup shape swept: 64x4 shipped until 2026-12-24, 32x8 is
  noise.** 16x8 left half a 64-byte sector per u16 row; 64x4 is +1-2%, chosen at creation when the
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
- **Another workgroup shape.** 128x1 is level with 64x2, but 0.97x of the two-pass
  kernels at 1/16 in u16 on an RTX 5090. 64x4 needs 256 threads and is no faster.
  16x8 loses on large f32 upscales there. 8x4 won at tiny outputs only while a thread
  read one group at a time.
- **Eight groups of a row together** instead of four: the same down to 1/16. At
  1/24 u16 still loses (0.79x on an RTX 5060, 0.55x on an RTX 5070 Ti Laptop).

## Debug env vars

- None of its own. `VSFEEL_DEBUG=1|2` and `VSFEEL_TRACE=1|2` are the shared trail.
