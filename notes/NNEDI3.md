# NNEDI3 — notes

*vsfeel's Vulkan port of nnedi3vk (refs `VapourSynth-nnedi3vk` / `vapoursynth-zipcu` / CPU `znedi3`).*

Status: **shipped on the R80 GPU API.** Core owns transfers; filter owns
pipelines, three weight buffers, one exec pool. `num_streams`/`device_id` are
registered no-ops. Kernels read the source at its pitch (in place, or a
per-frame private copy on NVIDIA; Historical), field row `f` → `DH ? f :
2f+parity`, interpolated row `r` → `2r + (1-parity)` (output plane, or a
per-frame private copy on NVIDIA). `ENTRY_KEEP` copies kept rows. `DH` is spec
constant 9 (11 total); `dh=True` requires every plane processed (subset is a
creation error). Staged NVIDIA copies hold only the field's rows
(`FIELD_STAGED` id 10). Per frame: one transient scratch (`width*rows*4` list
+ 16 B indirect/plane), six push words; creation caps it by
`maxStorageBufferRange` then VRAM/8 and rejects an unholdable doubled plane.
Weights ≈1.2 MB worst config, pure device-local (`vsfeel_upload_table`).
u16/f16/f32 by format. **f16 has two modes:** with `shaderFloat16` the predictor
GEMV runs packed half (nnedi3vk's arithmetic, bit-exact with it); without the
feature or `PRED16=0`, f32 arithmetic within one half step. Benchmarks force
`RADV_EXPERIMENTAL=transfer_queue` (`notes/BILATERAL.md`).

Scoreboard — jpbd 1080p, bench defaults, medians of 3 (pre-wall-clock; ratios
only): CPU-cache u16/f16/f32 3117/3138/1666 vs nnedi3vk 2778/2757/1612;
resident 3340/3441 vs 2276/2246; default (no download) 4679/4839/3929.
Packed beats mixed +26.9% default, +40% predict at `pscrn=0` (gather latency
dominates sparse). The output download is the last transfer (~85 µs of 299 µs
frame; bare transfer alone 264 µs, mostly hidden) — nothing in-filter removes
it; do not chase it. Pre-port CPU-sink delta was the deleted transfer path
(forcing one core download into the old build: -29%), not the filter; absolutes
void, deltas stand. Kernels at parity (pre 76 / pred 192 µs GPUTRACE). Host
split record 7.5 / submit 58.9 µs (acquire ~1000 µs is the ring sleeping).
Agreement: nnedi3vk vs vszipcu bit-exact; vs znedi3 maxdiff 5 (~1% px) —
**`coopvec=0` plain f32 is ground truth** (NV coopvec is NVIDIA-only, 52 codes
off; tests pin `coopvec=0`). u16 ≤1 LSB (isolated 1-code flips from the
serial-vs-butterfly reduction order — mechanism cited by `tests/test_nnedi3.py`),
f32 ~3e-8. Packed f16 tracks nnedi3vk to 1-5 half ulp (bit-exact RADV, not
NVIDIA — lowering differs, source unproven; comparisons carry `F16_PACKED_MAX`);
storage-only within 4.5e-4 of f32 path. Weights blob `nnedi3_weights.bin`
(13,574,928 B, md5 `5c97e25c4a7277d06d3e3851373f1065`).

## Implementation

Frame path: output frame (always fresh under `dh` — keep expands it) → parity
from `_Field`/`_FieldBased`/`field` → indirect fills behind one barrier →
per plane keep → prescreen → barrier → predict → submit → props. Prescreen grid (`ind_elem`/groupsX/atomicMax in code) covers tails —
`ceil(rows*ceil(width/P)/128)` (per-ROW grouping covers tails; P=1 at pscrn=1
else 4); indirect count via prescreen `atomicMax` (no count kernel); direct
grid `ceil(width*rows/(4*PXP))`; keep grid linearized (4/thread) under the
65535x limit. Pipelines deduped by `{width,rows,pscrn,xdim,ydim,nns,qual}`;
predict module resolved once at creation by the shader's rule (PXP=8 when
`ceil(nns/32)<=2 && fs<=128`, small-tile PXP=4 at `fs<=64`, else PXP=4; packed
half always PX=4), named in the banner. `VSFEEL_NNEDI3_TILE`/`VSFEEL_NNEDI3_PXP` force a variant and reject
unworkable pairs (PXP is the module's shared stride). Tiles: `4*SHSTRIDE`
vec4 rows (pxp8 16 KiB, n4 18 KiB, n4m 12 KiB, n4s 4 KiB; n4m only where 18 KiB
does not fit and window ≤192; FS=96 n4m bit-identical to n4). Packed half tile
is `4*SHSTRIDE` **f16vec4** (9 KiB at 288), one module for every network.
Forcing past a window/tile mismatch is a creation error, not an OOB read.
Weights parsed at creation (mean-subtraction projected out), uploaded once.
`-DPRED16=1` ships predictor *and* prescreen pair (`ppg=4*PX` must match);
packed layout/GEMV details are in `nnedi3.comp` header (centered window, f32
row-sum correction). `field` registered **required** (pinned by `test_nnedi3_requires_field`; `:opt`+null error killed
the process); `field>1` doubling guarded by `numFrames > 0` (`-1` sentinel,
code comment). `vsfeel/vsaa.py` `NNEDI3` overrides only `_deinterlacer_function`
(mapping from base class cannot drift); lazy re-export alongside EEDI3.

## Historical

- **2026-12-08 — Turing inverts the output copy** (direct +3.5%): Turing row
  publishes straight into the core plane.
- **2026-11-23 — staged input is a compact field on NVIDIA** (copy -32%,
  bit-exact; RDNA3 loses 1.456x — per-row regions; defaults NVIDIA,
  `VSFEEL_NNEDI3_STAGE_FIELD`).
- **2026-11-23 — static tables uploaded pure device-local** (no perf change;
  BAR-window placement was neutral at all list densities — see Do not retry).
- **2026-11-16 — output published through a copy (+76%)** (scattered predict
  stores; NVIDIA default, `OSTAGE=0` direct). **Source staged per frame (+34%)**
  (gather pays for in-place reads; 2.3% cost XTX, NVIDIA default). Predictor
  network itself is 2.5x off nnedi3vk at fp32-peak-bound count (Open work).
- **2026-11-10 — tile rule named/device-checked, scratch capped VRAM/8** (no
  perf change; forced tiles bit-identical, banner-pinned).
- **2026-10-17 — f16 packed-half predictor** (+26.9% default, +40% predict
  pscrn=0; bit-exact with nnedi3vk f16; storage-only behind `PRED16=0`).
  First attempt measured input rounding (2.8e-2), not arithmetic (Open work).
- **2026-10-12 — R80 scoreboard void** (pre-fix harness; deltas stand).
  **2026-10-02 — `field_gt1` failure was a harness bug** (untrimmed 300-frame
  source; now via `source_clip()`).
- **Grids folded into Y** (65535 cap; truncated dispatch silently unwrote
  pixels; bit-identical under `VSFEEL_LIMIT_GRID_X=4`).
  **Coop subgroup requirements checked** (ballot only with list prescreen;
  32-lane request resolved against device). **18 KiB tile smaller variant**:
  `n4m` covers all but 48x6; every pipeline measured against device limits
  (`shader_limits.py` table; `VSFEEL_LIMIT_SHARED_MEMORY`/`VSFEEL_LIMIT_VRAM_BUDGET`/
  `VSFEEL_LIMIT_SUBGROUP_STAGES` knobs in `tests/test_device_limits.py` make the
  paths testable; 256-invocation floor needs no fallback).
- **2026-09-23 — R80 port**: deleted ReBAR pack, slot pool, `FramePool`,
  descriptor pool, fence waits, queue knobs (mechanisms in git history);
  `loadPad`/`storeDst` direct, `ENTRY_KEEP` added. MVP-first method localized
  the delta to the core download. Port also deleted the legacy shared layer
  (`FramePool` stays for BM3D).
- **Output-frame batching measured flat, reverted** (one predict grid already
  saturates; wall is downstream download; host fell 66 → 23 µs with no fps gain).
- **Pre-R80 (void fps, mechanisms kept):** download pool split, dead
  pad/assemble path (audit what a dispatch touches), structure assembled one
  measurement at a time (list+indirect ships; fused prescreen, count kernel,
  over-launch all refuted — see dead ends).
- **Creation hardening:** pipelines owned from first create (staging-array leak
  named at `vkDestroyDevice`); `dh` geometry validated (core sizes subsampled
  as `(2h)>>s` vs writers' `2*(h>>s)` — last chroma row unwritten; rejected);
  `dh` height past `INT32_MAX/2` refused before doubling; `mstd2` is PRED16
  correlation state (non-PRED16 uses local `m2`).
- **Dead ends:** predict over-launch (exiting subgroups still gather); PXP=16
  (stride-32 overflowed `shTile[4*288]` — re-derive footprint ≤1152 vec4,
  `SHSTRIDE` always a `-D`); producer→consumer pairs need explicit barriers
  (prescreen→predict write→read+indirect; fill transfer→compute — helpers in
  `nnedi3.cpp`); YUV push-layout changes must be atomic (pinned by `test_nnedi3_yuv_matches_reference`) (4→5-word mismatch
  passed GRAY, corrupted chroma); scalar-GEMV stash (ISA 1674 → 47357, wrong
  PPL>1 — never patch, re-derive from vec4); isolated copy microbenchmark
  proposed the wrong writer (in-situ A/B decides); pscrn=0 at parity (sparse
  path was the old gap); XTX has no DMA family (old "transfer queue" was a
  second compute queue).
- **Still shipped:** `field` required (test pins it); prescreen grid exact form
  (tail unwritten otherwise — geometry test); full-subgroup flag only on coop
  kernels; `numFrames>0` guard; `has_subgroup_size` now reads
  `requiredSubgroupSizeStages` (NNEDI3/EEDI3 need exactly 32; others fall back).

## Open work

- Prescreen ~2.8x claim is pre-port: re-measure before quoting.
- Packed predictor is not FMA-bound (~6% peak at pscrn=0): cost is weight stream
  + gather/moments/blend. Untried: packed PX=8 (PPL≤2, FS≤192; bench default
  nns=4 cannot use it), FP16 weight storage + f32 accumulate for u16/f32
  (predict is 53-61% of grain frame; needs ≤1 LSB contract call), hand-unrolled
  k2 (PPL=8 ILP already high), tile/register A/B on grain.
- Prescreen sectors 25% (74 µs, 3%): paired-u32 written/reverted unmeasured —
  do not re-attempt without a quiet box. Prescreen-in-half rejected (threshold
  verdict; reference keeps f32).
- Settle copy-cost regime (3x swing in-session, mechanism unnamed) before
  trading predictor time for copy bytes; pinned `--gpu-cache-mb` A/B decides.
- Comparing half vs f32-rounded-to-half is not an accuracy test (input rounding
  amplified ~10x by normalization): widen f32 from half instead.

### Do not retry

- **Dense pscrn=0 predictor** (51 vs ~413 fps: weight-stream floor; sparse list
  is the speed).
- **Clamp peel** (+1% bit-exact, below floor; unchanged).
- **Direct publish** (direct publish `VSFEEL_NNEDI3_OSTAGE=0`: 169 vs 646 fps — scattered stores into core
  plane; Turing inverts). **In-place source read** (`VSFEEL_NNEDI3_STAGE=0`: 135.9 vs 595.3).
- **Weight memory type**: BAR placement measured neutral at 0/59/100% density
  (192 KiB stays L2-resident per subgroup) and +0.04%/+0.5% XTX. Not a lever.
- **PXP=8 at nns=4**: flat (accumulator traffic offsets halved weights; the
  packed-f16 PX=8 is a different, untried module). Counting-harness pair void.
- **Grading <100 µs changes on an RTX 5060**: one binary swung 198-331 fps
  while nnedi3vk stayed ±1.5%; grade on GPU stamps + bit-exactness.

## Debug env vars

Knobs in `nnedi3.cpp`; `VSFEEL_DEBUG`/`VSFEEL_TRACE` global.

- `VSFEEL_NNEDI3_GPUTRACE=<frame>` — stamps (pre/pred/publish…; default 100;
  gated on `timestampValidBits`; `VSFEEL_NNEDI3_TSTAMP` alias works).
  `VSFEEL_NNEDI3_TIMING=1` — host split.
- `VSFEEL_NNEDI3_PRED16=0` — storage-only f16. `VSFEEL_NNEDI3_TILE=<auto|packed|pxp8|n4|n4m|n4s>`
  / `VSFEEL_NNEDI3_PXP=<4|8>` — force module (mismatch = creation error; banner names choice).
- `VSFEEL_NNEDI3_STAGE=1|0` (device row), `VSFEEL_NNEDI3_STAGE_FIELD=1|0` (compact field;
  needs STAGE), `VSFEEL_NNEDI3_OSTAGE=1|0` (private publish copy; device row).
- `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` — banner/trail.
`BENCH`/`COUNT`/`SKIPIL`/`QUEUES` were deleted with pre-R80 machinery (stamp probe became `GPUTRACE`, `BENCH` renamed `TIMING`).
