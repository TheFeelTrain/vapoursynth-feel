# Bilateral — notes

Status: **shipped on the R80 GPU API.** `clip`/`ref` are `vnode:gpu`, output
`ffGPUOutput`; the filter owns only its pipelines and one exec pool. Output is
the core's own plane written in place; only uncoalesced tiers (one-column/plain,
or an unalignable pair) can publish through a per-frame private copy
(`gpu_out_stage_*`). Source and guide are read in place. Both copies are off by
default (`gpu_stage_plane`, Historical).

Design:
- Three tiers per plane, chosen at creation: two-column shared (`-DCOLS2`,
  default), one-column shared, plain. Two columns per thread off one tile read
  per tap (windows overlap in 2R of 2R+1 columns) halves LDS reads, worth ~16%.
  A plane drops a tier only when its tile does not fit device LDS; the shared
  tier first searches the block shape down to 4x8 (host logic + comments in
  `bilateral.cpp`). Border mode follows the *reference*, not the tier: a plane
  vszipcl filters shared runs clamped, one it filters plain runs the
  `-DCLIP_BORDERS` build (2.1x at R=50-52). `use_shared_memory=0` selects plain.
- `fast=1` runs `bilateral_fast.comp`: the samples and weights of vszip's
  `BilateralDirect`, 173 of the 361 at R=9 (see Performance). It clamps at the
  borders in every tier, as vszip does. That rule reads everything at R <= 2, and at
  R > 128 unless the spatial weight has fallen below 2^-24 by then. A plane keeps
  the exact kernel there if that clamps too; otherwise the fast one reads the
  whole window.
- u16/f16/f32 selected by format (half = `stFloat`+16): a storage width — the
  f16 path runs the f32 tile/arithmetic, widens exactly on load, narrows once
  (round-to-nearest-even), so output is the f32 result rounded once.
- Three whole-buffer bindings (src, dst, guide); without a guide the source
  stands in on binding 2 and `HAS_REF=0` means it is never read. Guide (`ref`)
  is optional, same format/dims/frames, positional before `block_x`/`block_y`.
  Native 16-bit SSBOs, no push constants; geometry/weights are spec constants.
  `STRIDE` is read off a scratch frame at creation (GPU frames use identical math).
- Auto block `32x8` (max radius ≤12) / `32x16` above; explicit `block_x`/
  `block_y` must be positive (error otherwise), clamped to device limits, larger
  axis halved until the invocation budget fits. Two-column workgroups cover
  `2*block_x` columns. Unprocessed planes (`sigma < FLT_EPSILON`) ride through
  `newVideoFrame2`; nothing submits when all are unprocessed.
- **`RADV_EXPERIMENTAL=transfer_queue` is required for the numbers below**
  (Performance); `benchmark.py` forces it. Pre-R80 numbers are void.

Scoreboard — 1080p jpbd, sigma 3.0/0.02 (R=9), medians of 3 (pre-wall-clock
5000-frame runs; ratios only). u16 unless noted:

| mode | vsfeel u16 | vszipcl | ratio | vsfeel f16 | vsfeel f32 |
|---|---|---|---|---|---|
| `--cpu-cache --download` | 2658.3 | 572.4 | 4.64x | 2660.5 | 1480.9 |
| `--download` | 2684.8 | 710.7 | 3.78x | 2677.2 | 1938.9 |
| default | 2689.6 | 709.2 | 3.79x | 2692.7 | 2662.0 |

Compute-only the depths tie (`exp2`-bound, f32 tile/arithmetic); only the
downloaded f32 row pays twice the transfer bytes.

Against vszip's `BilateralDirect`, same settings, 1080p u16, no transfers (the other
formats are within 5%):

| card | vszip | default | `fast=1` | `fast=1` with `ref` |
|---|---|---|---|---|
| RTX 5070 Ti | 3962 fps | 0.85x | 1.73x | 1.61x |
| RTX 3060 | 1110 fps | 0.80x | 1.73x | 2.06x |
| RTX 2080 Ti | 1716 fps | 0.87x | 2.31x | 2.02x |
| Radeon 8060S (±10%) | 1597 fps | 0.71x | 1.50x | 1.44x |

## Implementation

`bilateral.cpp` + `bilateral_shared.comp` / `bilateral_plain.comp` /
`bilateral_fast.comp` (tiled or not by a spec constant). Per-plane
`BilateralPlaneConfig` (identical configs share a pipeline). Frame path binds
core planes via push descriptors, dispatches per plane (disjoint buffers, no
barrier), submits via the exec pool. Tier/border selection, pair-store gating
and the output-copy decision are host logic in `bilateral.cpp` (comments there
carry the vszipcl `min(48 KiB, LDS)` budget rule and the RADV
`OpPackHalf2x16`-toward-zero half restriction — do not re-derive here). Guards:
32-bit element-offset, `round(sigma_spatial*3)` clamped to 1e6, NaN/inf sigma
rejection, radius ≤32767 (`kMaxRadius`). u16 rounding `uint(v*PEAK+0.5)&0xFFFF`;
f16 `float16_t(v)` (RNE, no saturation).

## Performance

### `fast=1`

- **It is not visibly different, but not exact.** Error against the exact filter in
  float64, 1080p u16, in 8-bit steps:

  | sigma_spatial / sigma_color | mean | 99.9% below | largest | PSNR |
  |---|---|---|---|---|
  | 3 / 0.02 (defaults) | 0.018 | 0.19 | 1.16 | 79.5 dB |
  | 1 / 0.02 | 0.004 | 0.02 | 0.07 | 93 dB |
  | 5 / 0.02 | 0.014 | 0.14 | 0.84 | 82 dB |
  | 3 / 0.005 | 0.013 | 0.09 | 0.25 | 82 dB |
  | 3 / 0.1 | 0.034 | 0.29 | 1.31 | 75 dB |
  | 5 / 0.1 | 0.027 | 0.16 | 1.22 | 77 dB |

  The default path stays within 0.004 (one u16 code) in all six. The largest errors
  sit at edges, where few neighbours count.
- **vszip's output within one u16 code.** The float outputs are up to 3e-6 apart at
  sigma 6: vszip is 2.5e-6 off the same filter in float64, vsfeel 3e-7, because it
  sums differences from the centre.
- **One quarter of the pattern serves all of it.** A quarter turn maps the pattern
  onto itself, so four samples share a spatial weight: 5 operations per sample.
- **Unrolled up to R=12, a loop over the rings above.** At R=9 unrolling gives 1.2x
  on NVIDIA. At R=15 the loop is 1.1x faster on an RTX 3060 and an RTX 2080 Ti,
  equal elsewhere, and compiles in 10 ms instead of up to a second (RADV, R=36).
  R=12 is as much as the instruction cache of those two holds: with one more
  operation per sample it dropped from 1.8x to 1.4x of vszip there.
- **`ref`: guide and source side by side in the tile.** One 64-bit read instead of
  two reads per sample: 1.3x on Blackwell, 1.04x on Turing.
- **No tile for a group below 16x16.** The exact path shrinks its group down to 4x8
  to match vszipcl's borders. With that, `fast=1` at sigma 17-20 was 0.36-0.98x of
  vszip; without a tile it is 1.15-1.5x. A tile that fits is 1.3-2x faster than none.
- **Two columns 32 apart, not adjacent.** A subgroup then reads consecutive words
  and no two threads hit one bank: 1.2x on Turing, neutral elsewhere. Adjacent
  columns cannot share the reads of the thinned rings anyway.

### Default path

- **Two columns per thread: +16%, and the win was a predicate.** Sharing the
  tile read is ~2.75%; putting the second-column test inside the tap loop as a
  select cost 13 points (two `v_cndmask_b32` per tap, body spilled to 430
  instructions). At the store alone: 381 instructions, 2319 → 2694 fps. One
  select per tap in an unrolled body is never free (`notes/GAUSSBLUR.md`).
  Rolled row loop (not full unroll) is what frees registers: VGPR 48 / 28
  subgroups vs one-column 192 / 8. Gain tracks radius (R=3 +9.7%, R=9 +17.1%,
  R=24 +1.1%); the auto block rule was tuned on the one-column kernel.
- **The one-column kernel is `exp2`-bound** (44% of frame; ablation: deleting
  `exp2` 2324 → 4174 fps). 361 SFU calls/pixel at R=9 is the algorithm floor;
  headroom is hiding other work behind it.
- **The exposed download was a graphics-engine copy; the fix is a driver opt-in.**
  RADV gates its SDMA transfer family behind `RADV_EXPERIMENTAL=transfer_queue`
  (Mesa 26.3 ignores the `RADV_PERFTEST` spelling the 26.0 notes use):
  Bilateral 1590 → 2079 fps (+31%), DFTTest +22%, EEDI3 +16%, output identical.
  `GPUDownload` is the only asymmetric leg (upload is a free ReBAR memcpy;
  download must stage VRAM → cached host slot). A bare upload→download is
  264 µs vs the filter's 372 µs — the filter, not the transfer, is the frame.
  Host split is nowhere near the wall (acquire 19 / record 6 / submit 59 µs).
- **Half costs one store rounding, not precision.** f16 = f32 + one `OpFConvert`
  per load/store; compute-only ties (2693 vs 2662). Residual is exactly one half
  step (4.88e-4) from ACO contraction shifting by one instruction.
- **Both full-half prototypes lost** (half LDS tile −3.6%; half tile+arithmetic
  −2.6% and up to 19 half steps off): scalar half ops still take a load slot,
  every tap adds a widening convert, ACO never packs `v_pk_*`
  (`notes/GAUSSBLUR.md`).
- **The pair store lets the output copy go**: one dword/`vec2` per lane writes
  whole sectors, so a plane write costs what a private-buffer write costs.
  Neutral isolated on the XTX; +26-39% on an RTX 5060 end to end because there
  the copy was being paid (Historical).

Benchmark: `MANGOHUD=0 uv run tools/benchmark.py --filter bilateral
[vsfeel vszipcl] [--cpu-cache] [--download] [--format u16|f16|f32]`.

## Historical

- **2026-12-08 — Turing does not need the input copy (+1.9% without it)**, same
  sign as GaussBlur/NLMeans, so the Turing row stages no input.
- **2026-11-29 — a coalesced pair store lets the output copy go** (+25.9% u16,
  RTX 5060; neutral on the XTX where staging was already off). Half keeps the
  element store off NVIDIA (RADV `OpPackHalf2x16` rounds toward zero).
- **2026-11-16 — the output plane is published through a copy (+43%)**, NVIDIA
  only: the two-column kernel's 4-byte lane stride is uncoalesced; a private
  buffer + bulk copy wins there and loses 2-7% where stores are coalesced.
- **2026-11-16 — the input plane is staged per frame (+197%, RTX 5060).**
  In-place reads cost more than the kernel there (mechanism unnamed); a
  per-frame device-local copy fixed it. Costs 4.5% on the XTX, so the default
  follows the vendor. Staging sits outside the creation VRAM plan — the
  `VSFEEL_BILAT_STAGE=0` switch is the fallback.
- **2026-11-05 — shared-tier border parity on small-LDS devices.** Creation
  searches defaulted axes down to 4x8 so a plane vszipcl filters shared never
  silently runs plain (clipped vs clamped edges differed, 9.3e-2 at R=24
  forced 16 KiB); a pinned axis is never resized.
- **2026-10-12 — the R80 port's scoreboard is void** (pre-fix harness); the
  same-session delta (−0.1%, port changed nothing) stands.
- **2026-09-30 — u16 SSBOs need the StorageBuffer class** (SPIR-V 1.0 emitted
  invalid Uniform+BufferBlock 16-bit access; fixed by the `vulkan1.1` target,
  now subsumed by `vulkan1.4`; mechanism in `notes/GAUSSBLUR.md`).
- **Creation-failure leak fixed**: `createVideoFilterEx2` returns null without
  the free callback, so the `nullptr` arm releases via `BilateralFree`
  (same as `notes/DFTTEST.md`).
- **2026-09-21 — R80 port.** The old kernel's stores *were* the download (they
  overlapped compute for free); under the API the download is a separate pass.
  Pre-R80 numbers in older rounds are void. The port did not move machine code
  (3101 vs 3102 instructions, 192 VGPRs both).
- **The gap was a driver opt-in, not a second queue**: second compute-family
  queues are the same engine as compute and measured neutral twice; only
  RADV's SDMA transfer family (opt-in, Performance) moves the copy off it.
- **Pre-R80 host path (deleted)**: host-direct upload (+34% alone) and
  kernel-direct download are now the core's job; the queue cap is meaningless
  (core sizes the exec pool). Regime variance ±15-40% at ns=2 is why only
  same-session interleaved pairs are fair comparisons.
- **Kernel findings that still ship:** shared-vs-plain is worth 3.2-3.8x and
  the border mode follows the reference's budget, not our tier (Implementation);
  R=24's loss was LDS occupancy (whole-tile reserve doubled LDS), not VOPD;
  over-wide planes are refused, not truncated (2D grid cannot fold into Y);
  `radius` ≤32767 bounds the int32 tile math. Dead ends: ISA counts are not
  comparable across unroll structures; `wave32` lost 1.6-4%; `#pragma unroll`
  is a glslc no-op; halo reuse through LDS is essential (3.5x at R=24);
  `vec4` gathers do not help (loads are not the limiter; bank-conflict-free
  `TILE_AT` interleaving also lost, see Do not retry). Test bounds now match
  the measured agreement (`REF_TOL` 1e-6 f32 / 2 codes u16, replacing the old
  `BORDER_TOL` 655-code bound), with the auto-LDS-gate and per-plane
  copy-through paths pinned in `tests/test_bilateral.py` /
  `tests/test_device_limits.py` (all three tiers by banner `lds=`).

## Open work

- Kernel is ~372 µs/frame against a ~211 µs `exp2` floor: hide ALU/LDS behind
  the SFU. The two-column shape was swept at R=9 only; the wide-radius auto
  rule (`32x16` above 12; basis: R=24 16x16 345 ≫ 16x8 228, R=12 32x16 ≈ 32x8)
  was tuned for one-column and not re-swept.
- At sigma 3/0.02 little is left while every sample gets its own weight. Without
  any weight function the frame time falls by 24% (RTX 5070 Ti Laptop) and 25-30%
  (Radeon 8060S); that is the most a cheaper `exp2` could give.
- Five operations per tap instead of seven (tile pre-scaled by the root of the
  range factor, differences from the centre pixel summed, the row part of the
  spatial weight applied to row sums) keep the output within 1 code and return
  flat areas exactly. Speed: 0.96-1.05x on the RTX 5070 Ti Laptop, 1.05-1.09x on
  the Radeon 8060S. Not shipped.
- A packed two-pixels-per-lane f16 kernel cannot halve the frame (`exp2` is
  per-tap, unpackable) and is unlikely to clear the 30% bar.
- One-column/plain tiers still publish through a copy on NVIDIA (coalesced
  single-element stores): unmeasured, needs a scratch A/B (no tier knob).

## Do not retry

- **`fast=1`, unrolled over the tile** (each sample read once for both columns):
  0.65-0.73x of vszip on an RTX 5070 Ti, 0.55x on Turing; only RADV likes it.
- **`fast=1`, a quarter loop that tests every point for its ring**: 0.7x of the
  unrolled form on Blackwell. It keeps visiting points that are left out.
- **`fast=1`, the spatial weight applied to the sum of four samples**: -2% on
  Blackwell, -8% on RADV. **wave32** there: -10%.
- **A vector of specialization constants in `bilateral_fast.comp`**: the validation
  layer folds it in front of a constant it uses and reports invalid SPIR-V.
- **Denormal stalls as a wide-radius theory**: minimum weight ~3e-14 is nowhere
  near subnormal; the wide-radius gap was ALU throughput. Do not re-chase it.
- **One-column `restrict` on binding 1**: tried, screen noisy (16-35% spread at
  sigma_spatial=20, 6.5 fps arms) — already tried and unmeasurable; the shader
  comment inviting it is in `bilateral_shared.comp`.
- **Naming the core-plane read tax by memory type/producer**: planes are
  `DEVICE_LOCAL` host-visible-preferred on any ReBAR device; the plugin cannot
  see or choose a plane's memory type, and a producer pair says only who wrote.
- **COLS3 (three columns/thread)**: lost at every radius on an RTX 5060
  (tile growth drops occupancy; at R=20 still -33% — register pressure).
  Needs a wide-radius sweep + register explanation first.
- **32x4 at R=12** (260 vs 492 fps): auto rule stays.
- **Bank-conflict-free tile layouts** (-6.3% at R=9): extra index arithmetic
  costs more than the stride-2 conflicts.
- **Factoring the weight** `A(cy)·B(k)·C(range)` (-4.9%): two MUFUs per tap cost
  more than the integer chain saved; f32 broke its bound.
- **Range-weight table by code difference** (2.66x slower): random 4-byte loads
  across ~32 sectors per wave vs the SFU's 2 cycles; table does not fit LDS.
- **Hoisting the spatial term** (flat/-1.3%, moves output 1.8e-7): compiler
  cannot split it exactly and hand-splitting does not pay.
- **Pre-scaling the tile** (+6.8% speed, wrong answer): the rounding of the scaled
  samples reaches the output (1.7e-6/3.8e-6 vs a <1e-6 bound). Summing differences
  from the centre pixel cures that, see Open work.
- **`exp2` from a table in shared memory**: 1.43x slower on the Radeon 8060S and
  1.5x on the RTX 5070 Ti Laptop, with the nearest of 1024 entries, which is also
  too coarse (2 codes).
- **`exp2` as a polynomial** (12 operations, same output): 2.1x and 1.9x slower.
- **Two or four rows per thread, or one column**: every shape within 5% of two
  columns on both cards. Loads are not the limit.
- **One weight for both samples of a pair**: it needs a store and a load of shared
  memory per pair, or a margin that costs what the shared `exp2` saves (counted,
  not built).
- **A predicate inside the tap loop**: cost 13 of 16 points (Performance).
- **Half LDS / half arithmetic**: −3.6% / −2.6% + error (Performance).
- **EEDI3-style batching**: this dispatch already saturates (8100 workgroups,
  93-97% busy single-node); nothing idle to fill.
- Do not re-introduce a host transfer path to "win back" the CPU sink — that is
  what the port deleted and what lost the resident-chain case.

## Debug env vars

- `VSFEEL_BILAT_TIMING=1` — host stage averages at destruction.
- `VSFEEL_BILAT_STAGE=1|0` — stage source/guide per frame or read in place
  (default: in place; `VSFEEL_STAGE` global).
- `VSFEEL_BILAT_OSTAGE=1|0` — force output through a private copy or never
  (default: NVIDIA, uncoalesced planes only; see `pair_store`).
- `VSFEEL_BILAT_PAIR_STORE=1|0` — take/refuse the pair store (refusing also
  restores the output copy; default on except half off NVIDIA).
- `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` — shared trace/trail.
