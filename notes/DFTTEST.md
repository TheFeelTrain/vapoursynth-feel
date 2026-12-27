# DFTTest — notes

Status: **shipped on the R80 GPU API** (verified on RTX 5090 / Radeon 8060S, Mesa 26.2 RADV).
Core owns every transfer; one submission per output frame into one exec pool.
u16/f16/f32 IO; half is a storage width, widened to f32 on load. Per frame/plane:
`fused` reads the source planes in place, transforms, filters and stores summed
patches → barrier → `col2im` adds the patches up into the output plane, in stripes
when a frame of patches does not fit the cache. Runs on RADV need
`RADV_EXPERIMENTAL=transfer_queue` (`notes/BILATERAL.md`).

Frames/s at 1080p GRAY16, sosize 12, GPU to GPU, 2026-12-24: before the shared rows →
now (vszip 25). The laptop shared its power budget, so compare within a row only.

| GPU, driver | tbsize 1 | 3 | 5 | 7 |
|---|---|---|---|---|
| Radeon 8060S, RADV 26.2 | 2487 → 3947 (2234) | 1277 → 2609 (1401) | 829 → 1938 (959) | 618 → 1344 (661) |
| RTX 5070 Ti, 620.73 | 5163 → 10159 (5820) | 3374 → 6205 (3326) | 2336 → 3345 (2478) | 1854 → 2524 (1546) |
| RTX 5070 Ti Laptop, 615.78 | 1803 → 3641 (2084) | 1375 → 3046 (1365) | 991 → 1703 (1046) | 818 → 1159 (692) |
| RTX 3060, 580.126 | 1121 → 1776 (1327) | 810 → 1319 (844) | 534 → 983 (643) | 463 → 708 (396) |
| RTX 2080 Ti, 595.112 | 1758 → 3759 (2209) | 1152 → 2206 (1231) | 841 → 1404 (886) | 636 → 1018 (517) |

At sosize 8, tbsize 1 / 3, it is 1.5x / 1.6x on the 8060S and 1.2-1.5x on the NVIDIA
cards; 4:2:0 at tbsize 3 is 1.8-2.1x.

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
one recording: per processed plane and stripe, barrier → `fused` → barrier →
`col2im`, then declare reads/writes, submit. Depth is the core's exec ring. The slices are bound
from the center one on (n, n+1, ..., n-1), see the phases below. The source
slices are bound twice, as scalars and as vec4s, on separate bindings because
MoltenVK rejects two descriptor arrays on one binding.

**One block ring per instance**, shared by all frames in flight: a barrier waits
for the whole queue, so frames never overlapped on the GPU, and a ring per frame
meant every frame started on memory that had left the cache. Only its creation
takes a lock.

Block ring (`dft_plan_spatial`): the handoff holds patches, not blocks. A
workgroup transforms neighbouring blocks (`BlockPatch`: 4x4 up to step 4, 2x7 at
step 8, else 4x2), adds them up and stores the sums: 26 MB for a 1080p frame at
step 4 instead of 136. A frame over the budget runs in stripes, in a ring of
`stripe rows + lookback` patch rows: the fewest equal stripes that fit, then the
smallest ring that holds them. The budget is 24 MiB on every part
(`kSpatialRowBudget`), min'd with VRAM/16 and `maxStorageBufferRange`;
`VSFEEL_DFTTEST_L2_TARGET` overrides. Patch rows that lie wholly in the padding
are not computed.

Kernels (`dfttest.comp`), 15 blobs: col2im per depth, fused per radius×depth.
`ENTRY_FUSED`, 128 lanes that act as row lanes and as column lanes in turn:

- **Rows are shared.** The window is a product of one factor per axis, so a row is
  windowed and transformed once per block column, not once per block (7 rows per
  block at step 4 instead of 16). On the way back the column results of the blocks
  above each other are added up as row spectra, before the one inverse row
  transform.
- **Time first.** The real transform over the window leaves one real slice and
  `radius` complex ones. A lane takes their columns one after the other and adds
  each into the center slice's column, so shared memory (19 KB) does not grow
  with tbsize; only the loaded samples stay in registers.
- **8 columns per real slice.** Bins 0 and 8 are real and share one complex column
  (lane 0), so 16 blocks fill 128 lanes. In a complex slice, column k meets column
  16 - k in the center slice; bins 0 and 8 meet themselves, again in lane 0.
- **The center slice is slice 0.** The cyclic shift leaves every power and gain as
  it was and makes all phases of the center slice 1.
- **A local level stays out of the transforms.** One sample of the group is
  subtracted from all of them, and the few bins where the window responds to a
  constant get it back in the filter. Without it, bin 8 picks up rounding from the
  block mean it shares a column with.
- The zero-mean subtraction is skipped outside slice 0 when every slice has the
  same window (`ONE_WINDOW`, the default `twin=7`), and outside y-bins 0, 1 and 15
  where the window responds only there (`NARROW_RESPONSE`, the default `swin=0`):
  the response elsewhere is about 1e-17.
- 32 lanes hold 8 rows of 4 block columns, not 32 rows of one: they load from 8
  cache lines instead of 28. The strides in shared memory (37, 148, 17, 272) keep
  them free of bank conflicts in both directions at step 4, one spot excepted.
- The window's factors are a uniform block, which NVIDIA reads without a load: 1-8%
  at tbsize 1 to 7 on an RTX 5070 Ti and RTX 3060, 4-16% on an RTX 2080 Ti,
  nothing on RADV.
- Only workgroup barriers: no subgroup size is required, so it also runs on
  lavapipe.

`ENTRY_COL2IM` adds up the patches that cover a sample, 4 samples per invocation.
Steps that are a multiple of 4 load at most 2x2 patches, all at once. Strips of a
patch are never a power of two apart (`STRIP_ROWS`), and 32 lanes take 4 strips
of 8 rows, which is up to 6% on an RTX 5070 Ti and nothing on a Radeon 860M.

**Rounding is the compiler's.** Which product of a sum gets fused changes with the
surrounding code, so restructuring moves last bits. The windows are fused into the
transforms' first sums, 1-6% faster on an RTX 5070 Ti and no less exact now that
the level is out.
`FNMS` negates its constant on purpose: codelets need `c + ab` and `c - ab` in
pairs, and a product shared by both is fused into neither.

Filter formulas and the reflect rule are the ported reference's.

### f16 IO
The samples are widened exactly on load, so the only added rounding is the col2im
RNE store. Graded vs f32 on the widened clip: worst 0.95 half ulp relative, ≥99.99%
bit-identical to f32-rounded (`tests/test_dfttest.py`). Variant keys on `half`, not
`bits` (both 16).

## Performance

- **Instructions per block decide it.** On RADV the first shared-row kernel was
  1.34x / 1.25x / 1.03x shorter per block at tbsize 1 / 3 / 7 and 1.3x / 1.2x /
  1.0x faster. `RADV_DEBUG=asm,shaderstats` counts them on the GPU itself, with
  `VSFEEL_PIPELINE_CACHE=0 MESA_SHADER_CACHE_DISABLE=1`. For another chip, preload Mesa's
  `libamdgpu_noop_drm_shim.so` (built from source with `-Dtools=drm-shim`) and set
  `AMDGPU_GPU_ID=navi31`: that compiles and runs nothing. `RADV_FORCE_FAMILY` does nothing
  in Mesa 26.2.
- **Then shared memory and loads.** 26 KB per group instead of 17 cost 15% at
  tbsize 3 on a Radeon 8060S (one run). On an RTX 5070 Ti Laptop loading the samples twice,
  to hold fewer in registers, lost 17-33% at tbsize 5 and 7, and spreading a
  load over 28 cache lines instead of 8 lost 8-17% at tbsize 3.
- **The handoff is the largest traffic**, so a patch should cover many blocks for
  its area. Its strips must not lie a power of two apart: 1024 bytes made col2im
  70% slower on a Radeon 860M (sosize 8).
- Stripes are cheap: 10 instead of 2 per frame cost 19 of 226 us on the RTX 5070
  Ti Laptop (tbsize 1), so there is little to gain from overlapping the passes.
- **Reading the source in place** instead of a padded copy saved the pad pass
  (20 us of 327 at tbsize 1 on the RTX 5070 Ti Laptop) and made the ring of
  padded slices unnecessary. Without that ring no lock is held from record to
  submit, which raised the ceiling for tiny frames from 11.9k to 16.2k fps.
- **Accuracy**, against an exact float64 implementation on the test clip: the mean
  f32 error is below the previous kernel's in all settings compared but one
  (`ftype=3`, `zmean=0`: 8.4e-8, was 7.7e-8). In u16 the mean at the defaults is
  0.0018 codes, was 0.0013, never more than 1 code. Hard decisions (`ftype=1`,
  `ftype=3`) put about 7 times fewer samples past the limit, over 48 settings on
  three NVIDIA cards. It is still chance per bin: in one u16 setting per card a
  block flips that did not before, and one flipped bin can move a block by hundreds
  of codes, in either kernel.
- **Rounding halves to even in u16**: a bright f32 sum has 8 fraction bits left, so
  exact halves are common, and rounding them all up leaned the picture upwards.
- **Half spatial staging rejected on accuracy** (+4.6% speed, breaks both
  oracles). **Full-fp16 arithmetic rejected** (5.6% slower, oracle collapsed).
- Transfers are free (ReBAR memcpy ahead, SDMA back); `--download` +1.4%,
  chained instances +4%. Staged copies were never a wall here (~12 µs, overlapped
  — frame is 5.2 ms at tbsize 7), hence the ring's single-digit win (Historical).

## Historical

- **2026-12-24 — row transforms shared between blocks, transform over time first.**
  Replaced the padded-slice ring and its pad pass, the column queue, the 16-lane
  subgroup tiles and 4x2 patches of the round below.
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

- At step 9 to 16 half the column lanes idle.

## Do not retry

2026-12-24:

- **Spectra cached across output frames**: at sosize 12 a tbsize 3 frame would read
  450 MB of f32 spectra. Several output frames per dispatch avoid that but save
  only 12-15% of the arithmetic (estimates, not built).
- **Loading the samples once per temporal bin** to free registers: 5,743 against
  4,071 VALU slots on RADV at tbsize 7. In two halves: see Performance.
- **Forcing 32 or 64 lanes on RADV**: the driver's choice was as good.
- **Shared temporal transform per group**: neighbouring block columns load the same
  samples and transform them over time 2.3 times on average (step 4). Doing it once
  and handing each temporal bin over in shared memory takes 131 registers instead of
  173 on NVIDIA at tbsize 5, 146 instead of 205 at 7, and 5-6% fewer instructions.
  Worth a second path only if tbsize 5 and 7 matter more. Speed against the shipped
  kernel, 1080p u16, sosize 12:

  | tbsize | 1 | 3 | 5 | 7 |
  |---|---|---|---|---|
  | RTX 5070 Ti | 0.88 | 0.98 | 1.25 | 1.28 |
  | RTX 5070 Ti Laptop (±12-16%) | - | - | 1.15 | 1.21 |
  | RTX 3060 | 0.96 | 0.95 | 1.07 | 1.13 |
  | Radeon 8060S | - | 0.96 | 0.96 | 0.97 |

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

- `VSFEEL_DFTTEST_GPUTRACE=<frame>` — warm GPU timings (first stripe;
  `total` covers those only; default frame 100; needs timestamp bits).
- `VSFEEL_DFTTEST_TIMING=1` — host stage averages.
- `VSFEEL_DFTTEST_TRACE=1` — per-frame line + creation stripe plan.
  `VSFEEL_DFTTEST_L2_TARGET=<bytes>` — ring budget override.
  `VSFEEL_DFTTEST_VRAM=1` — per-frame scratch banner.
- `VSFEEL_DEBUG`/`VSFEEL_TRACE` global switches. `RADV_DEBUG=asm|shaderstats` — ACO ISA / VGPR/LDS/occupancy.
