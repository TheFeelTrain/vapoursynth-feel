# DFTTest — notes

Status: **shipped on the R80 GPU API** (RX 7900 XTX / Mesa 26.2 RADV verified).
Core owns every transfer; one submission per output frame into one exec pool.
Temporal sources read in place, or from a persistent frame-keyed ring on
NVIDIA (one copy per slice, not per frame; Historical). u16/f16/f32 IO; half
stages native `float16_t` in the pad and widens for f32 work (storage width,
not precision — Implementation). Per frame/plane: one `pad` dispatch writes
every temporal slice, then per stripe `fused` → barrier → `col2im` into the
output plane; the stripe ring keeps the block handoff in L2. Runs need
`RADV_EXPERIMENTAL=transfer_queue` (`notes/BILATERAL.md`).

Scoreboard — jpbd 1080p GRAY16, medians of 3 (pre-wall-clock; ratios only):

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
one recording per processed plane (`pad` → barrier → per stripe `fused` →
barrier → `col2im`; no barrier after the last stripe), declare reads/writes,
submit. Scratch is two `createGPUBuffer`s (padded window + block ring, 63 MB at
1080p), sized for the largest plane and **shared by every plane** — a
`gpu_barrier` at each later plane's start orders the previous `col2im` reads
against the new `pad` writes (comment in `dfttest.cpp`). That sharing is the
whole win (139.9 → 72.7 MiB in flight) at no frame cost. Depth is the core's
exec ring.

Staged source ring: `min(tw+1, numFrames)` slots keyed by frame; only a miss
copies (windows overlap by `tw-1` slices). Byte copy, so pitch still addresses
it; a producer whose `bufferSize` differs takes a per-frame copy. Tags publish
only after a good submit (record-through-submit mutex, leading queue barrier —
the WNNM protocol). Off with `VSFEEL_DFT_STAGECACHE=0`; dropped on probe
failure, `vram/8` overflow, or uncovered `vsfeel_cache_claim`; polled at frame
boundaries. Retiring waits for the last submission before it frees the slots: a
recording that takes them over frees them at once when it fails.

Block-row ring (`dft_plan_spatial`): a full-frame block buffer is 136 MB at
1080p (streams through VRAM past the 96 MB Infinity Cache — largest single
cost, +32% when aliased to 1 MB). Stripes keep the handoff in a
`spatial_rows` ring (power of two fitting the budget, ≥ `lookback+1`): tuned
64 MiB capped by the part's LLC (`vsfeel_gpu_llc_bytes` PCI table), floored
32 MiB, then min'd with VRAM/16 and `maxStorageBufferRange`;
`VSFEEL_DFTTEST_L2_TARGET` overrides. Per stripe `col2im` emits rows whose
support is complete (leftovers still resident); last stripe emits through
`y_last`. `vn <= stripe_rows` is one stripe (no extra dispatches/barriers).

Kernels (`dfttest.comp`): `ENTRY_PAD` folds (x,y) once
(`n-1-abs(n-1-abs(v))`), tw loads/stores by compile-time slice index.
`ENTRY_FUSED` = im2col+window+3D DFT+filter+inverse, centre slice only, window
via `vec4` transposed copy, window_freq via `vec2` pairs. Cube 9×16×tw spread
over all 16 lanes (9 bins/lane, `18*tw` floats, slot `y*9+x` no division;
surplus y-bins pooled per slice, 2 LDS trips). `ENTRY_COL2IM` overlap-adds
(scalar window table — offsets per-pixel, nothing vectorizes). `RADIUS` is a
`-D` (temporal unroll, `td[]` in registers); `FILTER_TYPE`/`ZMEAN` are spec
constants; wave32 requested. `SUB_BLOCKS=8`, 288-float transpose (9248 B LDS)
are sweep winners. 27 blobs: pad/fused per radius×depth, col2im per depth.

**Uniformity invariants (do not break):** the subgroup size in use must be a
multiple of 16 (16-lane tiles cross `subgroupBarrier()`, scope one subgroup;
creation enforces it, accepting a driver default only if multiple of 16), and
every tile runs the same fused-iteration count from the group's *first* block
(a tile past `block_end` computes it and drops only its store) — comments in
`dfttest.comp`. FFTW codelets/filter formulas/reflect rule are the ported
reference's; only buffers changed.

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

- **L2 handoff is the win** (+24% over full-frame; ladder: 1 MB +32%, 63 MB ring
  +27.6%, 32 MB +29%; shipped 63 MB / 3 stripes +18.5% — 5 stripes' extra
  dispatches/barriers ate 7 points).
- **One pad dispatch (+3.35%)** via descriptor array; folding reflection into
  fused was 4% *slower*. Padded plane is lossless for u16/f16; f32 stores the
  pre-scaled value.
- **Table loads are not the cost (0.73%)**: vectorizing them (144 → 60 loads)
  returned nothing — per-bin arithmetic is.
- **Cube spread fixed radius 2/3** (6.2x/6.7x): 32*TW floats/lane spilled
  (734-1026 scratch ops); 9 bins/lane → 191 VGPRs, zero scratch, plus filling
  the 7 idle temporal lanes (+6.8% at tbsize 3).
- **Half spatial staging rejected on accuracy** (+4.6% speed, breaks both
  oracles); the ring captured the same mechanism. **Full-fp16 arithmetic
  rejected** (5.6% slower, oracle collapsed): scalar half ops cost a load slot,
  VOPD packing collapsed 562 → 15. Half pays only as storage width (+0.6% over
  u16: padded plane halves). `SUB_BLOCKS=8` re-swept and stands.
- Transfers are free (ReBAR memcpy ahead, SDMA back); `--download` +1.4%,
  chained instances +4%. Staged copies were never a wall here (~12 µs, overlapped
  — frame is 5.2 ms at tbsize 7), hence the ring's single-digit win (Historical).

## Historical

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

- Source ring sized for two frames in flight (`tw+1` slots vs pool's 8):
  reshaping to `tw+clamp(threads,2,8)-1` measured only +0.50% on the XTX
  (copies not the wall there); NVIDIA (WNNM's +4.5%) needs a measure plus a
  shrinking `vram/8` cap before shipping.
- Fused codegen residue deliberately left: IM2COL/window ALU and pointer-walk
  strength reduction remain; col2im already runs ~2x the references (no headroom).
- Radius 2/3 retention is occupancy (191 VGPRs, 7 vs 10 waves): closing it
  needs the cube over 32 lanes/block — a lane-remapping rewrite, not tuning.
- Sigma-array reads (non-scalar `ssystem` only): stride-9 reads would go
  contiguous under a `[x][t][y]` transpose + vec4. Not the default path.
- Stripe floor: 6 dispatches/barriers per plane between the 32 MB ceiling
  (+29%) and shipped +18.5%; a column-direction stripe is the untried shape.
- `pad`/`col2im` at 32x8 (256 invocations) rest on Vulkan 1.4's guarantee;
  neither uses subgroups, so neither requests wave32.

## Do not retry

- **One stripe over the whole plane** (-21% RTX 5060: spills past L2).
- **Output staging** (0.93x: coalesced stores, copy is pure work).
- **Per-buffer barriers** (1.005x correct narrowing; no-barrier ablation
  removed the dependency, not the fence).
- **Pad-kernel bandwidth rewrite**: the in-place source read was the cost
  (32 µs second dispatch vs 3.2 ms first interval), not index math.
- **`L2_TARGET=64 MiB` on a 32 MiB part** (-12.1%; floor is right).
- **Per-frame allocation zero-fill / fixed per-dispatch cost**: `createGPUBuffer`
  suballocates same-size from a free list; the 1941 µs 1x1 dispatch was the
  submission's first interval. Dispatch count is secondary to traffic.
- **LLC row for RTX 5060**: its 32 MiB L2 equals the floor already.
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
  `VSFEEL_DFTTEST_L2_TARGET=<bytes>` — ring budget override (plan prints derivation).
  `VSFEEL_DFTTEST_VRAM=1` — per-frame scratch banner.
- `VSFEEL_DFTTEST_SGSIZE=N` / `VSFEEL_DFTTEST_SGSIZE_INVALID` — force/break subgroup
  size (bypasses the multiple-of-16 rule on purpose; unsupported sizes still rejected).
- `VSFEEL_DEBUG`/`VSFEEL_TRACE` global switches. `RADV_DEBUG=asm|shaderstats` — ACO ISA / VGPR/LDS/occupancy.
