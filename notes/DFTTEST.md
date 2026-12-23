# DFTTest — notes

Status: **shipped on the R80 GPU API** (verified on RTX 5090 / Radeon 8060S, Mesa 26.2 RADV).
Core owns every transfer; one submission per output frame into one exec pool.
u16/f16/f32 IO; half stages native `float16_t` in the pad and widens for f32
work (storage width, not precision — Implementation). Per frame/plane: `pad`
writes the slices the padded-source ring does not hold yet (one per frame when
frames come in order), then `fused` → barrier → `col2im` into the output plane,
in stripes when a frame of patches does not fit the cache. Runs on RADV
need `RADV_EXPERIMENTAL=transfer_queue` (`notes/BILATERAL.md`).

@TABLE@

Scoreboard before the 2026-12-23 kernels — jpbd 1080p GRAY16, medians of 3
(pre-wall-clock; ratios only):

| mode | vsfeel | vszipcl | ratio |
|---|---|---|---|
| `--cpu-cache --download` | 1984.9 | 887.4 | 2.24x |
| `--download` | 2013.6 | 851.1 | 2.37x |
| `--synthetic` | 2001.8 | 895.0 | 2.24x |

Modes agree within 1.5% (transfers ride the transfer queue). IO depth (same
session): u16 1984.9, f16 1997.6 (no vszipcl f16 path — graded vs f32 widened),
f32 1948.6 vs vszipcl 587.2. Temporal radius: tbsize 1/3/5/7 = 2566/1985/1329/
911 fps (vszipcl keeps 75%/34% where we keep 67%/46% of its tbsize-3 number).

## Implementation

Frame path (`dfttest.cpp`): `arInitial` requests `2*radius+1` frames; per frame
one recording: per processed plane `pad` → barrier → per stripe `fused` → barrier → `col2im` (no barrier after the last stripe),
declare reads/writes, submit. Depth is the core's exec ring.

**One set of scratch per instance.** All frames in flight share the block ring
(and the padded window when no source ring holds it), made by the first frame.
Nothing is lost by that: a barrier waits for the whole queue, so frames never
overlapped on the GPU, and eight private copies meant every frame started on
memory that had left the cache. `pad` needs no barrier in front: what it
overwrites was last read by a `fused`, and each `fused` has a barrier behind it,
in this frame or an earlier one.

Padded-source ring: up to `tw+4` padded slices per plane (`tw+1` at least; the
spares absorb frames recorded out of order), keyed by frame; only a miss reads
the source plane (through a private copy where the device table stages) and pads
it. Tags publish only after a good submit, under a record-through-submit mutex
(the WNNM protocol). Off with `VSFEEL_DFT_STAGECACHE=0`; dropped on `vram/8`
overflow or an uncovered `vsfeel_cache_claim`; polled at frame boundaries.
Retiring waits for the last submission before it frees the slots: a recording
that takes them over frees them at once when it fails, under the frames still
reading.

Block ring (`dft_plan_spatial`): the handoff holds patches, not blocks. A
workgroup transforms 4x2 neighbouring blocks, adds them up and stores the sums,
which takes a 1080p frame from 136 to 37 MB at step 4. A frame over the budget
runs in stripes, in a ring of `stripe rows + lookback` patch rows: the fewest
equal stripes that fit, then the smallest ring that holds them. The budget is 24
MiB on every part (`kSpatialRowBudget`), min'd with VRAM/16 and
`maxStorageBufferRange`; `VSFEEL_DFTTEST_L2_TARGET` overrides. Patch rows
that lie wholly in the padding are not computed.

Kernels (`dfttest.comp`), 18 blobs: pad and col2im per depth, fused per
radius×depth.

- `ENTRY_PAD` stores a slice in strips 4 samples wide (`strip * rows + y`), so
  im2col loads a block row in 4 wide reads with the lanes on adjacent memory and
  needs no transpose.
- `ENTRY_FUSED`: lane = block row. Each slice's 9 columns queue in shared
  memory; every 16 queued columns run one column transform per lane, so 7 lanes
  no longer idle in each slice (4 rounds instead of 7 at tbsize 7). The spectrum
  (9 x-bins × tw per lane, lane = y-bin) stays in registers. Only the center
  slice comes back (`center_slice()`), then `idft16` on 9 lanes and `irdft16`.
  The windowed rows go to shared memory, and after the one workgroup barrier the
  128 lanes sum the patch, 4 samples each. Tables are laid out with the lane
  index innermost, so a group loads adjacent entries.
- The zero-mean subtraction is skipped outside slice 0 when every slice has the
  same window (`ONE_WINDOW`, the default `twin=7`): the window's response there
  is 0, about 1e-17 in the table.
- `ENTRY_COL2IM` adds up the patches that cover a sample (2-6 at step 4), 4
  samples per invocation; steps that are a multiple of 4 read whole vec4s.
- `transform_slice`, `transform_time` and `filter_column` are called with literal
  indices. RADV does not unroll a loop that large and puts the arrays in scratch
  memory; check `Scratch size` in its statistics after touching them.

**Rounding is the compiler's, except for the window.** Which product of a sum
gets fused changes with the surrounding code, so restructuring moves last bits.
Against 1.5.1 on an RTX 5090 that is at most 1 code in u16 and about 1e-6 in
f32, relative above 1; on RADV a rare block also flips in `ftype=1`, by up to 12
codes. The windowed input is the exception: its `precise` keeps it out of the
transform's first sums. Without it `ftype=3` was up to 36 codes off vszipcl on
the test clip and `f0beta=0.25` nine times further from an exact reference.
Writing `fma()` in the codelets changed nothing: glslc does not decorate it,
`precise` or not, and Mesa then splits it and fuses again what suits it.

**Uniformity invariants (do not break):** the subgroup size in use must be a
multiple of 16 (16-lane tiles cross `subgroupBarrier()`, scope one subgroup;
creation enforces it, accepting a driver default only if multiple of 16), and
every tile runs the same barriers (a tile past the block grid computes an
in-range block and adds nothing). Filter formulas and the reflect rule
are the ported reference's.

### f16 IO
Pad stages native half (half the padded bytes); fused widens exactly, `*255`
scale exact in f32, `spatial` stays f32, so the only added rounding is the
col2im RNE store. Graded vs f32 on the widened clip: worst 0.95 half ulp
relative, ≥99.99% bit-identical to f32-rounded (`tests/test_dfttest.py`); the
last-bit residue is the widening contracted into a mixed fma (same as
`notes/GAUSSBLUR.md`). Variant keys on `half`, not `bits` (both 16).

What the port deleted: slot/timeline machinery, ReBAR upload, staging/download
buffers, `FramePool`, per-resource fences, pad CB ring, `FUSED_DIRECT`, pad
probes (listed in git history).

## Performance

- **Measure under load, and find the floor first** (RTX 5090): an empty fused
  shader costs 59 us per 1080p frame at 2 blocks per group, because launching a
  workgroup costs 1-2 clocks whatever its size. Ablations of the real kernel
  looked flat until that was known.
- **Shared memory per warp limits occupancy on NVIDIA**: padding the allocation
  from 7 to 21 KB per warp, unused, slowed tbsize 3 by 68%. Holding the whole
  spectrum there cost 40% at tbsize 7 against the queue plus registers.
- **The block handoff is the largest traffic.** Storing summed patches instead
  of blocks gave 7-24% on the 5090 at `sosize=12` (single runs) and closed most
  of the gap to vszip on a Radeon 8060S, whose 32 MiB cache the blocks did not
  fit. It also made the stripe budget nearly irrelevant: 24, 32 and 40 MiB are
  within 2% on the 5090, 40 costs 3-5% on a 5070 Ti Laptop (48 MiB cache) and
  11-25% on the 8060S. Shorter sums are also more exact: at `sosize=15` the
  largest f32 error against an exact reference falls from 7.7e-7 to 3.2e-7.
- Folding reflection into fused was 4% *slower* (XTX, old kernel). The padded
  plane is lossless for u16/f16; f32 stores the pre-scaled value.
- **Table loads**: vectorizing them returned nothing on the XTX; on the RTX 5090
  putting the lane index innermost (1-2 cache lines per load instead of 9) gave
  4% at tbsize 3.
- **Cube spread fixed radius 2/3** (6.2x/6.7x): 32*TW floats/lane spilled; 9
  bins/lane do not.
- **Half spatial staging rejected on accuracy** (+4.6% speed, breaks both
  oracles); the ring captured the same mechanism. **Full-fp16 arithmetic
  rejected** (5.6% slower, oracle collapsed): scalar half ops cost a load slot,
  VOPD packing collapsed 562 → 15. Half pays only as storage width (+0.6% over
  u16: padded plane halves).
- Transfers are free (ReBAR memcpy ahead, SDMA back); `--download` +1.4%,
  chained instances +4%. Staged copies were never a wall here (~12 µs, overlapped
  — frame is 5.2 ms at tbsize 7), hence the ring's single-digit win (Historical).

## Historical

- **2026-12-23 — kernels and frame path rebuilt around measured RTX 5090 costs.**
  What the steps gave there, 1080p: shared scratch +4%, 4-wide strips without the
  first and last transposes and vec4 col2im +20% (tbsize 1), sigma choice as a
  constant and lane-innermost tables +4%, columns queued across slices +38%
  (tbsize 7), 4x2 groups +11% (tbsize 3), padded ring +4-5%, staging off +5-22%,
  summed patches (Performance). It replaced the staged-source ring, 9 of the 27
  blobs and the two col2im pipelines below.
- **2026-11-29 — temporal window becomes a persistent ring** (+8.9% tbsize 7
  RTX 5060; copies overlapped kernels, 68 µs saved is nearly all of it; XTX
  unchanged, staging off by default). `tw+1` slots cover two frames in flight,
  not the pool's 8 (Open work).
- **2026-11-16 — temporal sources staged per frame (+133%).** In-place pad
  reads were the whole filter on an RTX 5060 (second identical dispatch 32 µs
  vs first interval 3.2 ms); per-frame device-local copies fixed it. NVIDIA-only
  by default (see `notes/BILATERAL.md`).
- **2026-11-15 — `f0beta=0` rejected at creation**: gain `pow(0,0)` is
  undefined in GLSL (NVIDIA returns NaN, spread by the shift; vszipcl's NVIDIA
  build does the same, so no valid oracle). Suite keeps 0.25/2/4.
- **2026-11-10 — col2im divides gone where they pay** (spec-constant
  `BLOCK_STEP` turns divides into shifts at steps 8..16, +5.9…+13.0%; everywhere
  cost 3.5% at step 4, so col2im compiles twice; trailing barrier conditional
  on another stripe, +2.45%).
- **2026-11-07 — stripe budget sized from the part's cache** (`vsfeel_gpu_llc_bytes`
  PCI table: tuned 64 MiB capped by LLC, floored 32, then VRAM/16 and
  `maxStorageBufferRange`; 128 MiB on the 96 MiB part is -46%; output
  bit-identical across targets — the plan only partitions dispatch). Ladder that
  measured the floor (1080p): 64/32/24/16/8 MiB → 2068/1832/1484/1481/1412 fps —
  stripe count dominates below 32 MiB; no ROCm dependency (Vulkan reports no
  cache size; sysfs/DXGI expose none), hence the PCI table.
- **Pre-R80 rounds (mechanisms kept, totals void where noted):** fused block
  loop made workgroup-uniform (per-tile bounds skipped `subgroupBarrier()`s —
  now from the group's first block; Implementation); negative
  `sigma`/`sigma2`/`f0beta`/`pmax` and duplicate `slocation`s rejected at
  creation (each signs-inverts, NaNs, or divides by zero — code comments pin
  them); dead push constants/members removed; creation-failure leak fixed via
  `DftFree` (shared `createVideoFilterEx2` mechanism, see `notes/BILATERAL.md`);
  `env_flag` now rejects `"false"` (pinned by `test_dfttest_env_flag_false_is_disabled`); dead stride probe replaced by per-frame
  `dft_offsets_fit`; slot-direct cache + timeline-semaphore protocol, ReBAR
  upload, fused IM2COL branchless variant — all deleted by the port (the
  second-compute-queue attempts were neutral: same engine; only SDMA helps);
  subgroup size now enforced at creation (lavapipe hid the race — software
  barriers are workgroup-scoped there); non-finite window rejected (mode-4
  Bessel overflows to inf/inf at `|beta| ≳ 4e11`; NaN made every Shewchuk test
  true, writing up to 704 doubles past `partials[64]`); `yuv_passthrough` was a
  300-vs-24-frame test bug, fixed via `source_clip()`. Dead ends that stay
  dead: `SUB_BLOCKS=16`, LDS-slice fused restructure (2x slower, LDS-bound),
  host-side cache with mutex/cv ordered-submission waits (starves the worker pool).
  Backend warnings from that round: RADV lowers subgroup barriers to wave-level
  ones (what masked the uniformity bug on the primary GPU), and llvmpipe-at-HEAD
  no longer matches gfx1100 numerics (0.92 max at 360p defaults).
- **2026-10-22 — block handoff through L2** (+24%; half staging and pad removal
  rejected after measuring). **2026-10-23 — cube spread over 16 lanes**
  (Performance).

## Open work

- Input staging is off on the RTX 5090 and 5070 Ti Laptop, where the copy only
  cost time, also for frames fresh from an upload. It stays on for the other
  NVIDIA parts until one is measured with this kernel: a plane is now read once,
  but on the RTX 5060 it was the first read that was slow. Compare `pad` in
  `VSFEEL_DFTTEST_GPUTRACE=20` under `VSFEEL_DFT_STAGE=0` and `1`.
- An integer accumulator like vszip's would remove the handoff and `col2im`, but
  changes the rounding of every sample.
- Transforming the real input over time first saves spatial transforms at tbsize
  3 and up. Not measured; the column queue should already take most of the gain.

## Do not retry

RTX 5090, 2026-12-23:

- **Columns packed across a whole workgroup**, one lane per column from forward to
  inverse (tbsize 1/3): half the shared-memory traffic, 11-15% slower (more
  registers, workgroup barriers, idle warps still occupying slots).
- **Several block rounds per invocation** to save launches: total unchanged at 2-4
  rounds, 20% slower at 8.
- **Other patch shapes** than 4x2: 4x4 gains 2% at tbsize 1 and lost 14% at
  tbsize 3 (measured before the patches); 4x1 loses 7% and 2x2 5% at tbsize 1,
  4x1 3-4% at tbsize 3 and up.
- **Tables in host-visible or device-local memory**: no difference with ReBAR.
- **Shared-memory-only barrier semantics, 2D dispatch grids**: no difference.

Earlier:

- **One stripe over the whole plane** (-21% RTX 5060: spills past L2).
- **Output staging** (0.93x: coalesced stores, copy is pure work).
- **Per-buffer barriers** (1.005x correct narrowing; no-barrier ablation
  removed the dependency, not the fence).
- **Pad-kernel bandwidth rewrite**: the in-place source read was the cost
  (32 µs second dispatch vs 3.2 ms first interval), not index math.
- **`L2_TARGET=64 MiB` on a 32 MiB part** (-12.1%, before the patches).
- **Per-frame allocation zero-fill / fixed per-dispatch cost**: `createGPUBuffer`
  suballocates same-size from a free list; the 1941 µs 1x1 dispatch was the
  submission's first interval. Dispatch count is secondary to traffic.
- **Half arithmetic** (Performance) and **in-filter download alternatives**
  (compute-family queue — same engine, neutral; core direct-read streaming —
  fast at 1080p, collapses past ~8 MB; host-cached planes — much worse;
  size-gated streaming — helps DFTTest but does not generalize, do not ship as
  a global knob; the fix was SDMA).

## Debug env vars

- `VSFEEL_DFTTEST_GPUTRACE=<frame>` — warm GPU timings (pad + first stripe;
  `total` covers those only; default frame 100; needs timestamp bits).
- `VSFEEL_DFTTEST_TIMING=1` — host stage averages. `VSFEEL_DFT_STAGE=1|0` —
  stage temporal sources or read in place (device row default; `VSFEEL_STAGE` global).
  `VSFEEL_DFT_STAGECACHE=1|0` — persistent ring vs per-frame copies.
- `VSFEEL_DFTTEST_TRACE=1` — per-frame line + creation ring/stripe plan.
  `VSFEEL_DFTTEST_L2_TARGET=<bytes>` — ring budget override.
  `VSFEEL_DFTTEST_VRAM=1` — per-frame scratch banner.
- `VSFEEL_DFTTEST_SGSIZE=N` / `VSFEEL_DFTTEST_SGSIZE_INVALID` — force/break subgroup
  size (bypasses the multiple-of-16 rule on purpose; unsupported sizes still rejected).
- `VSFEEL_DEBUG`/`VSFEEL_TRACE` global switches. `RADV_DEBUG=asm|shaderstats` — ACO ISA / VGPR/LDS/occupancy.
