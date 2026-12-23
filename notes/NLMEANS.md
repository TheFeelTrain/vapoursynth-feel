# NLMeans — notes

Status: **shipped on the R80 GPU API.** One submission per output frame; no
slot pool/frame cache/host staging/fences (window planes read in place or from
per-frame private copies on NVIDIA; Historical). Per frame: request `2d+1`
clamped sources, build a tiny address table, **compose** once into one
zero-padded device-local window, barrier, interleaved weight/acc sweep rounds.
Padded-tile 32-bit offsets (direct per-layer reads cost 64-bit addressing, ~10%
on chroma). `wq`/`aq` tables, f32 weight ring, `first`-flag init and
finish-in-last-round unchanged from pre-R80; budgeted at VRAM/32 (cap 64 MiB),
one round's live set ≤ VRAM/8. u16/f16/f32 by format (half = storage width:
window holds 2-byte samples, weights/accumulators/LDS stay f32, finish narrows
once RNE). 16-bit UV packs into one 32-bit pair tile (`VSFEEL_NLMEANS_PAIR=0`
for scalar). Accuracy vs vszipcl: ≤1 LSB u16 (≤2 joint YUV444), ≤4.4e-6 f32,
≤1 half step f16, whole surface. `num_streams`/`device_id` are no-ops.

Scoreboard — jpbd 1080p YUV420P16, `d=2 a=2 s=4 h=0.2`, medians of 3:
UV 1270.7 vs vszipcl 456.8 / knlmvk 599.6 (2.78x/2.12x); Y 329.7 vs 175.1/239.5
(1.88x/1.38x — luma pays a whole weight plane per channel, chroma buys two).
Transfer modes agree within 1% (sweep-bound). IO: f16 +3.0% over u16, f32
-10.4% (window bytes only; same kernel shapes).

## Implementation

Frame path (`nlmeans.cpp`): `arInitial` requests `clamp(n-d+l)` layers;
compose (ring misses only) → barrier → rounds → submit. Window is a persistent
frame-slot ring (`win_slots` pow2 ≥ `2d+1` + exec depth; slot `(n-d+l)&mask`,
tags published after good submit, record-to-submit lock + buffer barrier —
DFTTest/WNNM protocol; clamped layers get own slots, no shader clamp).
`VSFEEL_NLMEANS_WINCACHE=0` = full compose (A/B arm and fallback). Address
table may land in the write-combining BAR: `store_fence()` before submit
(same at creation for sweep tables; comments in `nlmeans.cpp`). Geometry
`PAD=a`, `PSTRIDE=(width+2a+7)&~7` (zero border = reference's, no bounds
checks). Element counts past 2^31 or buffers past `maxStorageBufferRange`
fail cleanly at creation. Kernels: `ENTRY_COMPOSE` (margins 0, interior copy),
`ENTRY_WEIGHT` (BX=32, BY=8, VRT_RESULT=6, exact per-instance LDS), `ENTRY_ACC`
(`+q/-q`, first-flag, finish in last round). **u16 load is one `precise`
multiply by 1/65535** — without it the batched path folds the scale into the
difference and a pixel's weight depends on its tile (shader comment in
`nlmeans.comp`; ≤0.5% cost). Spec constants carry geometry; io type is `-D`
(three variants/entry). `--target-env=vulkan1.4`: buffer references accept
`float16_t` under `StorageBuffer16BitAccess` without the explicit-arithmetic
extension (one more reason full-fp16 is not free).

Tests (`test_nlmeans.py`): u16/f32 surface mirrored for f16 vs vszipcl+knlmvk
(UV/joint/rclip/stride, determinism, parallel, request order, `wref=0`
finiteness + bit-exact centre fallback), half-vs-f32-narrowed oracle, plus
`test_geometry.py` cropped-width and `test_validation.py` `NLMeans_f16` rows.

## Performance

- **Round sizing is cache residency.** Round live set sized to 96 MiB (Infinity
  Cache): batch 3 luma / 19 chroma at 1080p (old 128 MiB gave 8/2 rounds and
  re-read 133 MiB weights from DRAM): Y 249 → 330, UV 1042 → 1271 fps. Target
  derived per part via `vsfeel_llc_budget` (capped by cache table, tuned plan
  on miss — the 32 MiB floor is superseded), `VSFEEL_NLMEANS_RING_TARGET` + VRAM/16 on top.
- **Weight tile 32x48 (`VRT_RESULT=6`)**: halo overfetch falls (ladder 294 →
  322 fps at 6; 7+ loses occupancy). `s>=2` horizontal box sum shares four
  outputs' taps (+5.6-7.7%, bit-identical, straight-line middles; looped form
  lost 4.4%).
- **Half io**: only the window halves (f16 +3.5% over u16, +12.2% over f32).
  Residual vs vszipcl is one half step (4.88e-4); vs same-input f32 narrowed,
  half a step. RGB joint measures one step in [1,2) (Bicubic overshoot to 1.11
  doubles the ulp; bound 2e-3). `wref=0` has no usable oracle (reference
  degenerates: 0 total weight, denormal divisions) — pinned by finiteness +
  bit-exact fallback at `h<=0.1`/wmode 1-3. knlmvk is spatial-only second
  oracle (bit-exact f32, ≤1 LSB u16 at d=0). `d=16,a=64` stays out of the
  sweep (hard-recovers a shared GPU; Do not retry).
- **Compose exists for codegen**: direct buffer-reference reads cost 64-bit
  addressing per guide load (+44% instructions, -10% chroma); one composed
  window restores 32-bit offsets. Copy is ~2% of frame; ratio independent of d.
- Window ring: full compose costs 1.7-7.8% (ablated); ring captures ~a third
  (+1.0-3.1% default) plus 2.5x smaller steady-state window and saved NVIDIA
  staging copies. Transfers at parity with SDMA (`notes/BILATERAL.md`).

## Historical

- **2026-11-18 — full-fp16 internals are a dead end (+10.4%)**: scalar half ops
  still take a load slot, every tap adds a widening convert, ACO never packs
  `v_pk_*` (mechanism shared with `notes/BILATERAL.md`/`notes/GAUSSBLUR.md`);
  2^-11 ring also fails accuracy. f16 ships mixed precision.
- **2026-10-02 — weight ring went f32** (accuracy, −7.2% under old budget):
  2^-11 quantisation drifted averages ~2e-3 f32 / ~180 codes u16 at `a=64`;
  f32 holds ≤1 LSB / ≤4.4e-6, absorbed by round sizing.
- **2026-11-18 — two pixels per thread in ACC (+5.5% UV, +7.9% Y)** (RTX 5060
  Laptop; +4.1%/+2.7% XTX, not NVIDIA-specific): vec2 loads, packed stores,
  unchanged tap order; host-gated on even lattice/pitch/stride;
  `VSFEEL_NLMEANS_PAIR_X2=0` restores scalar. Bit-identity pinned by `test_nlmeans_two_thread_path_matches_the_scalar_path`.
- **2026-11-18 — vertical box-sum preload (+10-13% NVIDIA, −18-21% XTX)**:
  consecutive-row threads preload 14 `hsum` values once instead of reloading
  54/output (bit-identical). NVIDIA-gated (`VSFEEL_NLMEANS_WEIGHT_PRELOAD`); RDNA3 keeps reload (pinned bit-identical by `test_nlmeans_weight_preload_matches_the_scalar_reload`).
- **2026-11-18 — 32 MiB floor planned batch 1 on small-cache parts** (no
  solution at 32 MiB — batch-1 live set is ~62 MiB): unknown parts now plan the
  tuned 96 MiB round; known parts capped as before (+15.5% Y, +2.0% UV).
- **2026-11-17 — UV pair tiles (+8.7%)**: packed {U,V} halves loads, bit-identical;
  +0.4% XTX, ships everywhere.
- **2026-11-16 — window planes staged per frame (+135%)**: in-place reads
  dominated on the RTX 5060; per-frame device-local copies fixed it (1.7% cost
  XTX, NVIDIA-only default, `notes/BILATERAL.md`).
- **2026-11-07 — live set and sweep tables bounded at creation** (round ≤
  VRAM/8 fails naming components; tables ≤ VRAM/32 cap 64 MiB; banner names
  every buffer). Round target follows part cache via `vsfeel_llc_budget`
  (32 MiB part planned 96 MiB and streamed — the failure sizing exists to fix).
- **2026-11-07 — 24-row tile measured and rejected** (extra halo outweighs
  occupancy; design floor is now 32 KiB; its A/B surfaced the `precise` fix).
- **Pre-R80 (mechanisms kept):** round sizing past Infinity Cache (Implementation);
  R80 scoreboard void (pre-fix harness), deltas stand; slot pool/host compose/
  ReBAR staging deleted by the port. **Speculative OOB loads**: `?:`-selected
  indices if-converted to unconditional loads, and buffer references get no
  robust clamp — nondeterministic garbage/device recovery at `a=64,d=16`;
  fixed by clamping, then compose's zero margin removed the class. Address
  table `store_fence()` (Implementation). Kernel levers still shipped: exact
  LDS sizing (+13%), native u16 io (+14%), interior/border split (+32%).
  fp16 ring ×4096 superseded by f32 ring; `finish_sample` centre fallback on
  zero weight stays. GPU-trace labels once consumed 2 of 3 stamps per round (labels rotated; counts 1.5×) — now consumes 3 and reports the gap. Validation: `h` finite >0 (`+Inf` silently became box
  mean); `PACK` clamped so dispatch Z fits `maxComputeWorkGroupCount[2]`
  (host comment in `nlmeans.cpp`).

## Open work

- Packed two-pixels-per-lane `half2` sweep (only untried f16 form): needs
  accumulator/ring scaling + u2/u5 repack; a rewrite, not a tweak.
- Subgroup-shuffle box sums trade LDS for LDS on AMD (`ds_bpermute`); vectorising
  `s=0/1` (union head/tail overlap) and incremental window cache (large-`d`
  only) remain niche. Residual gap vs vszipcl: WMMA box sums + launch structure.

## Do not retry

- **Output staging** (1.00x: coalesced finish stores).
- **64-wide weight tile** (−6.5% UV, −7.0% Y: 30,464 B drops resident groups
  4 → 2, costing more than the 5.5% cells saved; wider needs fewer rows too).
- **Boundary-only compose** (flat/-2.3%: saved copy < extra dispatch).
- **Full-half internals** (Historical). **Buffer-reference sweep reads** (−10%).
- **`-DNLM_S=4`, wave32 pNext, manual distance unroll**: all within noise.
- **Ranked-intermediate cut**: no top-k here. **All-weights-first grouping broke
  correctness** (ring reused per batch; interleaved W→A order is load-bearing).
- **Run-merging**: neutral (warm kernel is ALU/LDS/barrier-bound).
- **Narrower ring (unorm16 +2%)**: accumulation is per-entry-pixel bound, not
  ring bytes; accuracy cost not worth it. **Bigger-than-cache round** re-reads
  from DRAM (batch 5/6/8 lose to 3-4); unknown-part fallback stays 96 (plateau
  128-224 inside spread).
- **Input staging off for f16 widen** (340.8 vs 334.2, inside ±9% spread).
- **`a=64,d=16` beside another GPU client**: hard-recovers the GPU (trigger is
  a co-scheduled sweep, not OOB/timeout); `-n 8 --dist loadfile` keeps it serial.

## Debug env vars

Flags are `VSFEEL_NLMEANS_<FLAG>`.

- `VSFEEL_NLMEANS_TIMING=1` — host stage split. `VSFEEL_NLMEANS_GPUTRACE=<frame>` —
  per-batch GPU timestamps (default 100).
- `VSFEEL_NLMEANS_PACK=N` — entries per round (default largest fitting target;
  clamped 1..16384 and device Z). `VSFEEL_NLMEANS_VRAM=1` — creation banner (all buffers).
  `VSFEEL_NLMEANS_RING_TARGET=<MiB>` — round target override (tuned 96 capped by cache table).
- `VSFEEL_NLMEANS_STAGE=1|0` — stage window planes or read in place (default per GPU).
  `..._WINCACHE=1|0` — ring misses only vs full compose (A/B + fallback).
  `..._PAIR=1|0` — UV pair tiles vs scalar. `VSFEEL_NLMEANS_PAIR_X2=1|0` — two pixels/thread.
  `VSFEEL_NLMEANS_WEIGHT_PRELOAD=1|0` — register preload vs reload (default NVIDIA).
- `VSFEEL_DEBUG`/`VSFEEL_TRACE`, `RADV_DEBUG=asm|shaderstats` as elsewhere.
