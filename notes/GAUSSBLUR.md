# GaussBlur — notes

Status: **shipped on the R80 GPU API** (XTX/RADV/ReBAR verified). Core owns
transfers; filter owns pipelines, one weights buffer, one exec pool. Source
read in place or from a per-frame private copy per device row (NVIDIA except
Turing). u16/f16/f32 by format (half = storage width, f32 arithmetic; fused
bit-exact vs vszipcl f16, two-pass within one half ulp). Two paths: fused
(radius ≤ profile crossover — 3, or 2 on Turing) and two-pass V/H. Crossover
is measured (radius 3 +17% fused, 4 -15%, sigma 5 6.2x). Shapes: vertical
32x4/16-out, fused 64x2 `VRT=3`, horizontal 16x8/8-out with 16-byte stores
(`uvec4` u16/f16, 2×vec4 f32); NVIDIA horizontal stages its span in skewed LDS
(`HORIZ_LDS`). Output copy only for scattered stores. Spec constants from a
probe frame; scratch `createGPUBuffer` per frame (~7.9 MiB at 1080p σ16).
Unprocessed planes ride via `newVideoFrame2`; `num_streams`/`device_id` no-ops.
Runs need `RADV_EXPERIMENTAL=transfer_queue` (`notes/BILATERAL.md`).

Scoreboard — jpbd 1080p GRAY16 σ16 (95 taps; pre-wall-clock, ratios only):
CPU-cache 2973 vs 1580 (1.88x), `--download` 3978 vs 1648 (2.42x), default
19991 vs 1614 (12.39x). Fused default (σ0.5): 41165 vs 2251 (18.29x). Half vs
its f32 twin: transfer rows ~2x (bytes), compute-only +11% (half-width loads).
vszipcu is CUDA/NVIDIA-only; vszipcl is the reference here.

## Implementation

Frame path: output frame (shared unprocessed), exec context, one dispatch per
plane (large: V → barrier → H), submit; core planes bound directly. Creation
dedups pipelines/grids/`wt_base` for identical planes but **scratch is
deliberately not shared** (unordered dispatches in one CB would WAR-race).
Weights concatenated in one host-visible buffer + `_mm_sfence()` (may be BAR).
Workgroups per kernel at `gpu_create_pipeline` (64x2 / 32x4 / 16x8, 128 each;
`shader_limits.py` prints the table). Fused tile `vblur[VRT*BLK_Y][BLK_X+2*RAD]`
is 1680 B max — under Vulkan's 16 KiB guarantee (static_asserted); wider radii
take the LDS-free two-pass. Int32 guards on last element/scratch end.
**Three-phase rolling window** (ramp/steady/ramp-down, fixed-bound loops):
padding taps never emitted, no per-tap select; `accum()` only for window < R
(LDS fallback). This also bounds non-finite spread (Historical; shader comment
in `gaussblur.comp`). Nine variants (3 kernels × 3 depths); half needs only
`storageBuffer16BitAccess` (OpFConvert — no `shaderFloat16` query); `tmp` and
weights stay f32. References (READ-ONLY): vszipcu CUDA async streams, vszipcl
OpenCL pinned + `clFinish`; vszipcl f16 is `vload_half`/`vstore_half_rte` around
f32 math (~2 ulps of its f32 — vsfeel matches that split bit-exactly on fused).

## Performance

- **Two-pass is issue-bound, not byte-bound** (95 taps ×2 ≈ 394M FMA ≈ 14 µs at
  peak; per-tap instruction count is the limit). Vertical 32x4: warp reads one
  32-wide row (full cache line), strided loads amortized over 16 outputs.
- **Zero-weight skip was the real cost**: `accum()` guards emitted compare+select
  per tap (selects outnumbered FMAs 105:48). Structural three-phase form doubled
  the kernel; mirror path mattered most (+33% → +94% by fixing borders too:
  u16 9829 → 20039 fps σ16). Must be fixed-bound loops (variable bound: 10.5k
  vs 13.4k). Fused path unchanged (no padding taps at radius ≤ crossover ≤32
  historically; at radius 119 gains shrink as mirror grows).
- **Half pays only for half-width loads** (+11% compute-only: vertical strided
  rows return 2 B/lane; horizontal reads full sectors either way; fused ties).
  Half `tmp` lost 25% (scalar half load still costs a slot + convert per access).
  Half arithmetic lost for the scalar-`v_fma_f16` reason (see BILATERAL).
- f16 within one half ulp of vszipcl f16 (9/69 cases at exactly 4.88e-4; widening
  contracts into mixed fma); f32/u16 bit-exact; non-finite footprint exact.
- Per-pass shapes/outputs (+9.4-9.7%): vertical 16x8 splits loads across lines;
  horizontal 32x4 / 16-out spreads loads along the written row; 32-out vertical
  and 2/4-out horizontal lose to register pressure.
- GPUTRACE stage times are inflated (in-CB stamps interleave other frames:
  ~166 µs spanned vs 101 µs/frame) — attribution only, benchmark for verdicts.
- **Copy only pays for scattered stores**: core planes in large-BAR heap make
  8-element-stride stores per-sector PCIe writes; stride-1 (fused) and 16-byte
  groups (horizontal) fill sectors so plane ≈ private buffer. Taken only when
  scattered (`OSTAGE=1` forces); copy-on-both-arms store is +1.4%/tie — removed
  copy is the win. **Half 16-byte store is NVIDIA-only**: RADV lowers
  `packHalf2x16` toward zero (one step low on ~1/6 samples); u16/f32 exact.

Bench: `MANGOHUD=0 uv run tools/benchmark.py --filter gaussblur
[--gaussblur-args "sigma=X"] [--format u16|f16|f32] [--cpu-cache] [--download]`.

## Historical

- **2026-12-08 — Turing crossover 2, no output copy** (fused +22%/+11% at
  σ0.5/1.0, -9.8% at σ1.2; forced-copy direct won 27% — values in
  `vsfeel_devices.h`, AMD baseline 3 unchanged).
- **2026-11-29 — coalesced stores let the copy go** (+25.1% u16 RTX 5060;
  store shape alone neutral with copy on both arms; f16 scalar on RADV per
  pack rounding above).
- **2026-11-17 — staging copies are BAR-aperture bound** (~178/225 µs per
  4.15 MB copy RTX 5060; f32 doubles — platform tax, no XTX transfer).
- **2026-11-16 — horizontal pass was the frame**: tiled LDS read (+76% total)
  then staged write (961 → 1930 fps); both NVIDIA-only (tile -7-8%, copy -22.8%
  XTX). **Input staged per frame (+65%)** (in-place reads dominant RTX 5060;
  13.8% cost XTX, NVIDIA-only, `notes/BILATERAL.md`).
- **2026-11-10 — threshold was 8x too high** (32 unmeasured; crossover radius
  3-4: +42/+31/+17% fused below, -15% at 4, 6.2x at 5σ; σ≥1.33 was on the slow
  path, up to +528% end-to-end). Fused block 16x8 → 64x2 (halo 1.19x→1.09x;
  32x4 noise — cost is traffic, not arithmetic/conflicts).
- **u16 variants were invalid Vulkan** (SPIR-V 1.0 Uniform+BufferBlock 16-bit;
  fixed via `vulkan1.1`, now `vulkan1.4`; mechanism shared with Bilateral).
  Fused 48 KiB cap was dead (widest tile 1680 B). Over-wide planes refused, not
  truncated (2D grids cannot fold). Fused at radius 47 is 7x two-pass (halo
  6.9x columns) — crossover stays measured.
- **2026-12-08 — undecorated half conversion is driver-defined** (NVIDIA
  truncates; `tools/spirv_rte_half.py` stamps `RoundingModeRTE 16` on
  half-narrowing modules; only legal on `OpStore` objects).
- **2026-10-12 — per-pass shapes/outputs** (+9.4-9.7%; Performance).
  **R80 port**: deleted per-stream staging/buffers/CBs/descriptor pools (1443 →
  834 lines); perf figures void (pre-fix harness), correctness held bit-exact.
- **Pre-R80 (mechanisms):** GTT-only first structure (16-bit writes via dword `atomicOr` RMW + per-frame pre-clear), VRAM rework — both deleted.
  Durable facts: CPU reads from VRAM BAR ~1.3 GB/s NT / 0.1 GB/s memcpy (mapped
  staging dead for reads); plain memcpy beat NT on upload here (22.5 vs 11 GB/s)
  — opposite EEDI3/NNEDI3, so re-measure per path; `rocprofv3` cannot see RADV
  work; `num_streams` default knee superseded by exec ring. **Non-finite
  containment**: zero-weight taps skipped (`accum()`) so `fma(NaN,0,s)` cannot
  spread poison thread-aligned past the window (ACO sometimes folds it away —
  rectangle not square); int64 grid counts prevent near-INT32_MAX wrap.

## Open work

- f32 store half-fills sectors (2×vec4 at 32 B stride): skewed LDS transpose
  for fully contiguous warp stores is untried (the remaining f32-vs-u16 gap).
- Packed dword half load (2 halves/instruction): horizontal packs once window
  parity known (one scalar tap if odd); vertical needs 2 cols/thread + even stride.
- Sweep two-pass shapes at σ∈{4,40,80} (swept at radius 47 only); `VRT=3`
  unswept; f16 inherits shapes unexamined. Fused LDS weight staging is moot
  (crossover ≤3 ⇒ ≤9 taps). Crossover measured on 2 parts only — third-family
  σ1.0-1.4 sweep would confirm 3. Two-pass re-reads 8.3 MB intermediate ~13x:
  LDS-staged horizontal taps untried (price LDS traffic first).

### Do not retry

- **Two-column vertical** (+0.5/-1.0/+0.5%; ~49 µs of 471 µs frame, overlaps).
- **Half `tmp`** (-25%) and **half arithmetic** (scalar lowering; 1-10 ulps).
- **Branch inside rolling loop** (6671 vs 19477 fps: conditionals block load
  pipelining; three-phase form stands).
- `VSFEEL_GAUSS_GPU_BENCH` (deleted: idled device without stream locks).
- Host transfer path for CPU-sink row (port deleted it; loses resident chain).
- Fused at σ16 (0.55x split); raising crossover above measured 4 (halo grows
  (64+2R)/64: -15%/-33%/6.2x/7x at R=4/5/15/47).

## Debug env vars

- `VSFEEL_GAUSS_TIMING=1` — host stages at destruction (summed over concurrent
  frames: read as split, not absolute; record+submit ~23 µs).
- `VSFEEL_GAUSS_STAGE=1|0` (profile default; `VSFEEL_STAGE` global).
  `VSFEEL_GAUSS_OSTAGE=1|0` (NVIDIA, scattered stores only by default).
  `VSFEEL_GAUSS_HORIZ_LDS=1|0` (NVIDIA default).
- `VSFEEL_GAUSS_GPUTRACE=<n>` / `VSFEEL_GAUSS_GPUTRACE_RANGE=<n>` (default 100/40; in-CB stamps,
  printed at destruction; 0 disables so frame 0 unselectable; needs timestamp bits).
- `VSFEEL_GAUSS_THRESHOLD=<r>` — crossover override 0..64 (0=two-pass, 64=fused;
  unfit tile fails creation). CMake `VSFEEL_GAUSS_BLK_X`/`VSFEEL_GAUSS_BLK_Y`/`VSFEEL_GAUSS_VRT` (fused launch/tile, `variants.cmake`). `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` shared trail.
