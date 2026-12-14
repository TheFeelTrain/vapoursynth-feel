# NNEDI3 — notes

*vsfeel's Vulkan port of nnedi3vk (refs `VapourSynth-nnedi3vk` / `vapoursynth-zipcu` / CPU `znedi3`).*

Status: **shipped on the R80 GPU API.** Design (current):

- `clip:vnode:gpu` in, `ffGPUOutput` out: the core owns every transfer
  (`std.GPUUpload`/`std.GPUDownload`); the filter owns its pipelines, three
  weight buffers and one exec pool — no per-stream staging, download-slot pool,
  descriptor pool, fences, queue cap or queue choice.
  `num_streams` and `device_id` are registered no-ops (never read), and the
  device is chosen by `core.set_vulkan_device`.
- The kernels read the source plane (in place, or from a per-frame private
  device-local copy on NVIDIA; see Historical) at the plane's own pitch, field
  row `f` → source row `DH ? f : 2f+parity`, and write interpolated row `r`
  into the output plane, or into a per-frame private copy on NVIDIA, at
  `2r + (1-parity)`. `ENTRY_KEEP` copies the kept rows. `DH` is a spec constant
  (id 9; 11 spec entries total), and `dh=True` requires every plane to be
  processed (a subset is a creation error, as in EEDI3). On NVIDIA the staged
  copy holds only the field's rows, and `FIELD_STAGED` (id 10) addresses field
  row `f` at row `f` instead.
- Per frame: one transient device-local scratch (`width*rows*4 B` list +
  16 B indirect struct per plane) handed to the recording context; six push
  words `{a_base, src_stride, dst_stride, parity, d_base, max_grid_x}` (the
  keep pass fills five and a trailing zero). Creation holds it to
  `maxStorageBufferRange` first, then to an eighth of `vsfeel_vram_limit` (the
  pool keeps several recordings in flight), and rejects a doubled output plane
  no buffer can hold, so a too-large clip fails on the constructor rather than
  on every `get_frame`.
- Persistent VRAM: the three weight buffers (worst config qual2/nsize3/nns4 ≈
  1.2 MB, pure device-local; see Historical) plus pipelines; transient
  4.2 MB scratch per in-flight frame (1080p GRAY16 `field=3`), bounded by the
  exec ring; src/output frames are core-owned.
- Three io variants — u16, f16, f32 — picked from the input format (half is
  `stFloat` + 16 bits). f16 has two internal modes: with the optional
  `shaderFloat16` feature the predictor GEMV runs **packed half** (nnedi3vk's
  own f16 arithmetic, `v_pk_fmac_f16`), which makes the output **bit-exact
  with nnedi3vk f16**; without the feature, or with
  `VSFEEL_NNEDI3_PRED16=0`, the f16 kernels keep the f32 arithmetic and stay
  within one half step of the f32 path. u16 and f32 are unchanged.
- Benchmark runs force `RADV_EXPERIMENTAL=transfer_queue` for the core's
  transfer queue; the filter itself creates no queue (mechanism:
  `notes/BILATERAL.md`).

Scoreboard — jpbd 1080p, bench defaults (`field=3 dh=0 nsize=0 nns=4 qual=2
etype=0 pscrn=4`), 5000 frames, medians of 3 through `tools/benchmark.py`:

| mode | vsfeel u16 | vsfeel f16 | vsfeel f32 | nnedi3vk |
|---|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 3117 | 3138 | 1666 | 2778 / 2757 / 1612 |
| `--download` (resident GPU clip) | 3340 | 3441 | - | 2276 / 2246 / - |
| default (resident GPU clip, no download) | 4679 | 4839 | 3929 | - |

These 5000-frame runs predate the wall-clock harness (`--frames` was removed);
use the ratios, not the absolute fps.

- f16 is the fastest io type now, and the packed predictor is why: same-session
  interleaved A/B, pre-wall-clock 5000 frames ×3, default (resident GPU input, no
  download): **packed 4862 vs mixed 3830 fps (+26.9%)**, CPU cache 3157 vs 2981
  (**+5.9%**). At `pscrn=0` (every pixel predicted,
  `VSFEEL_NNEDI3_GPUTRACE=100`)
  predict is 3483 µs packed vs 4887 mixed (**+40%**): the sparse `pscrn=4` list
  scatters the windows and the gather's latency, which half storage does not
  remove, takes a bigger share there.
- The resident rows win by more than the CPU-sink row because the reference
  pays a real download there while vsfeel consumes the core's plane.
- **The output download is the last transfer in the chain.** Removing it takes
  vsfeel 3340 → 4679 fps (299 → 214 µs/frame): the filter's own compute is
  214 µs, and the download adds ~85 µs on top of it. A bare core
  `GPUUpload→GPUDownload` graph of one 1080p GRAY16 plane (same cached
  real-clip vpy, no filter, pinned caches, 3000 frames) runs 3786 fps with the
  download and 710712 fps without, i.e. that transfer alone is 264 µs — the
  filter hides most of it, and the `vnode:gpu` contract leaves the rest in the
  chain. Nothing in-filter can remove it; do not chase it here.
- Mechanism of the pre-port CPU-sink delta (same as `notes/GAUSSBLUR.md` and
  `notes/BM3D.md`): the pre-R80 kernel stores *were* the download (D2H of the
  interpolated half only) and the NT ReBAR pack *was* the upload, so the old
  build moved one full-frame DMA less than the core's round trip and never ran
  `GPUDownload` at all. Forcing **one** core download into the old build's own
  chain dropped it 3034 → 2156 fps (−29%): the delta was the deleted transfer
  path, not the filter. The relative result stands; its absolute numbers are
  void (Historical).
- Kernels at parity: `VSFEEL_NNEDI3_GPUTRACE=100` (GRAY16, warm frame) gives
  pre 76 / pred 192 / total 268 µs — pred against the pre-port uncontended
  195–200, and the pre-port segment includes keep + indirect fills where the
  old stamp was prescreen alone. The old inline copy stamp (89 µs D2H on the
  compute queue) is gone from compute entirely. Host split
  (`VSFEEL_NNEDI3_TIMING=1`, 5000 f): record 7.5 / submit 58.9 µs per frame —
  acquire's ~1000 µs mean is the exec ring wait, a sleep, not host work.
- Agreement: nnedi3vk vs vszipcu **BIT-EXACT** (maxdiff 0, frames 0/5/11, all
  planes, noise_24f → YUV420P8 field=1); vs CPU znedi3 maxdiff 5, ~1 % px
  (CPU float ordering) — **nnedi3vk's plain f32 kernel (`coopvec=0`) is ground
  truth**. Its NV cooperative-vector default exists only on NVIDIA, where it is
  an fp16 matrix path measured 52 codes off the f32 kernel on GRAY16; RADV has
  no such extension, so the tests pin `coopvec=0` (a no-op here).
- Accuracy (unchanged by the port, `tests/test_nnedi3.py` green under
  `cpu_node`): u16 within **1 LSB** (isolated 1-code flips from
  serial-vs-butterfly reduction order), GRAYS within **~3e-8** (bound 1e-6).
  Sweeps field 0/1/2/3, dh, planes subsets, nsize 0..6, nns 0..4, qual 1/2,
  etype 0/1, pscrn 0..4 across GRAY16/YUV420P16/GRAYS, plus determinism,
  1-vs-4 streams, parallel load, geometry tails and props. Full suite: 800
  green via `tools/test.sh` (one unrelated NLMeans `a=64,d=16` contention
  flake, passes serially — see `notes/NLMEANS.md`).
- f16 accuracy (same noise clip, f32 clip widened from the half one so both
  see identical input values): the packed predictor tracks nnedi3vk's f16
  output to **1-5 half ulp** (up to 1.95e-3 on GRAYH, 2.44e-3 on RGBH) and
  vsfeel's own f32 path to **2.5e-3**, the reference's f16 error. It is
  bit-exact on RADV but not on NVIDIA, whose half FMA and reduction lowering is
  not identical to the reference's (the instruction-level source is unproven),
  so the f16 comparisons carry `F16_PACKED_MAX` and u16/f32 (bit-exact with
  `coopvec=0`) remain the oracles. The storage-only path is within **4.5e-4**
  (one half step) of the f32 path.
- Weights `src/filters/nnedi3/nnedi3_weights.bin`, 13,574,928 B, md5
  `5c97e25c4a7277d06d3e3851373f1065`.

## Implementation

`src/filters/nnedi3/nnedi3.cpp` + `src/filters/nnedi3/nnedi3.comp`.

- Frame path (`Nnedi3GetFrame`): source frame → output frame
  (`newGPUVideoFrame`, or `newVideoFrame2` sharing unprocessed planes —
  **always fresh under `dh`**, since the keep kernel expands them there) →
  parity from `_Field`/`_FieldBased`/`field` (double-rate flips on odd `n`) →
  acquire, transient scratch (list mode only), batch every plane's indirect
  fill `{0,1,1,0}` behind one transfer→compute barrier, record per plane:
  keep → prescreen → compute→(compute|indirect) barrier → indirect predict →
  declare reads/writes → submit → props (`_FieldBased=0`, `_Field` deleted,
  `field>1` halves duration). Plane regions are disjoint, so nothing else is
  ordered. `dh=True` requires every plane to be processed; a subset is a
  creation error, so there is no zero-filled skipped plane.
- Grids: prescreen `ceil(rows*ceil(width/P)/128)` (P=1 at pscrn=1 else 4 —
  grouping is per ROW, so this exact form is what covers non-divisible row
  tails); predict indirect off the prescreen count (prescreen keeps `groupsX`
  via `atomicMax` off its `atomicAdd` — no count kernel); direct grid
  `ceil(width*rows/(4*PXP))` for pscrn=0; keep grid linearized over x and y
  (`ID.y * groups.x * 1024 + ID.x`), with four samples per thread, so a 4K
  double-rate plane stays under the 65535-group x limit.
- Pipelines deduplicated per `{width, rows, pscrn, xdim, ydim, nns, qual}`.
  The predict module is resolved once at creation -- the window and the io
  depth are clip-wide -- by the shader's own rule (PXP=8 when
  `ceil(nns/32)<=2 && fs<=128`, PXP=4 small-tile `SHSTRIDE=64` when `fs<=64`,
  PXP=4 otherwise; the packed half module is always PX=4) and named in the
  banner (`tile=`, `lds=`). `VSFEEL_NNEDI3_TILE`/`VSFEEL_NNEDI3_PXP` force a
  variant for a sweep and reject a pair that cannot work, since PXP is the
  module's shared stride. Prescreen/predict ask 32-lane full subgroups; the
  keep writer takes the driver's default.
- The predict module's tile is `4 * SHSTRIDE` vec4 rows: 16 KiB for PXP=8
  (256), 18 KiB for `n4` (288, every PXP=4 window), 12 KiB for `n4m` (192) and
  4 KiB for `n4s` (64). `n4m` takes over from `n4` only where the device cannot
  hold 18 KiB and the window is at most 192 rows, so the measured module still
  runs wherever it fits. The FS=96 `n4m` arm is bit-identical to `n4`
  (`tests/test_device_limits.py`, sha1 of the plane), and every forced tile is
  bit-identical to the default (`tests/test_nnedi3.py`). The packed half tile is
  `4 * SHSTRIDE` **f16vec4** rows (9 KiB at 288) and covers every network, so
  the packed path ships one predict module. Forcing a tile wider than its
  window (`n4s` above 64 pixels), `pxp8` on a wide network, or a tile/PXP pair
  that disagrees is a creation error naming the window or the module, not a
  read past the tile.
- Weights: blob parsed at creation (prescreener mean/scale, model
  mean-subtraction projected out), packed into three vec4/vec2-layout blobs
  and uploaded once into pure device-local memory (`vsfeel_upload_table`).
- f16 io adds `-DIO_F16` variants of all three kernels plus `-DPRED16=1` for
  the packed predictor **and its prescreen** (the compaction's `ppg = 4*PX`
  must equal the predictor's pixels per subgroup, so the pair ships together).
  `shaderFloat16` is read from the 1.2 feature block; without it the
  storage-only f16 modules reuse the f32 PXP/stride table.
- Packed half layout (nnedi3vk's f16 predict, adapted to the in-place reads):
  weights are `f16vec4(sm[2k], sm[2k+1], el[2k], el[2k+1])` per `[q][k/2][p]`
  (`float_to_half`, RNE), and the bias buffer carries a per-neuron f32 weight
  row sum per qual after the biases. The kernel stages `(x - mean) * m2`
  (centered, so the half accumulation never carries a large constant offset),
  accumulates two elements x two pixels per f16vec4 FMA, and adds
  `rowSum * mean*m2 + bias` back in f32. Every other stage (gather, window
  moments, wae5 blend, store) is the f32 code.
- `field` is registered **required** (the `:opt` + null-error-pointer history
  killed the process); u16, f16 and f32 input; `field>1`
  doubles `vi_out` with the unknown-length (`numFrames == -1`) guard.
- `vsfeel/vsaa.py`: `NNEDI3(vsaa.deinterlacers.NNEDI3)` overrides only
  `_deinterlacer_function` to return `core.vsfeel.NNEDI3` (field/dh and the
  `nsize`/`nns`/`qual`/`etype`/`pscrn` mapping come from the base class, so
  they cannot drift); `vsfeel.NNEDI3` is a PEP-562 lazy re-export alongside
  `EEDI3`, so `import vsfeel` never needs vsaa.

## Historical

- **2026-12-08 — Turing inverts the output copy: direct is 3.5% faster.** 2080 Ti
  (TU102, 1080p u16, `field=3` defaults, 3 s ABBA x3, `VSFEEL_NNEDI3_STAGE=0` in
  both arms): the direct write measured 2054.2 against 1984.7 fps, rounds
  +3.55/+3.49/+3.48% and per-run spread ≤0.9%, so the Turing row publishes
  straight into the core plane.
- **2026-11-23 — the staged input is a compact field on NVIDIA (copy 32% cheaper,
  bit-exact).** A one-field read touches every second source row, so the copy
  stages only those rows into a `rows`-row buffer and `FIELD_STAGED` (spec
  constant 10) addresses field row f at row f, in `loadPad` and `ENTRY_KEEP`.
  RTX 5060, 1080p `pscrn=4`, GPU stamps, three interleaved rounds: input copy
  **270-280 -> 182-191 us**, staged footprint halved, output bit-exact (97 tests,
  three whole 1080p frames maxdiff 0). No wall-clock claim there: that box's own
  NNEDI3 samples span 198-331 fps on one binary. RDNA3 loses on it: splitting the
  copy into one region per row measures stage **18 -> 228 us** on the RX 7900 XTX,
  and a same-session A/B with staging forced gives **4500 vs 3091 fps** (1.456x),
  so the compact field defaults to NVIDIA (`VSFEEL_NNEDI3_STAGE_FIELD`).
- **2026-11-23 — static tables are uploaded into pure device-local memory, no perf
  change.** The weight buffers asked for host-visible + device-local-preferred,
  which on the RTX 5060 landed them in `memoryTypes[4]` (the BAR window, `0x7`);
  `vsfeel_upload_table` creates the destination in VRAM, fills it through one
  staging copy on the filter's exec pool and waits that submission out at
  creation. Neutral on the RTX 5060 at 0/59/100% list density and on the RX
  7900 XTX (see Do not retry); kept because a static table has no reason to
  share the planes' BAR window.
- **2026-11-16 — the output plane is published through a copy (+76%, 1080p16).**
  Keep and predict store straight into the output plane, and predict's stores
  are one per listed pixel, so they are scattered. Writing into a filter-owned
  buffer and publishing it with one `vkCmdCopyBuffer2` measured **390.7 ->
  686.1 fps** (ABBA n=12); the copy is byte-for-byte the plane, so output is
  unchanged. `VSFEEL_NNEDI3_OSTAGE=0` restores the direct write; the default is
  NVIDIA only.
- **2026-11-16 — the source plane is staged per frame (+34%, 1080p16).** Keep,
  prescreen and predict all read the field in place, and the same read of a
  private copy measured several times faster on an RTX 5060 (mechanism unnamed);
  the predictor's gather is what pays for it. One `vkCmdCopyBuffer2` per plane
  per frame into filter-owned device-local memory (one COPY->COMPUTE barrier)
  fixed it: same-session ABBA, `--repeat 3`, n=12, `--filter nnedi3`:
  **303.2 -> 407.2 fps**. The copy costs 2.3% on the RX 7900 XTX, so staging is
  NVIDIA-only by default (see `notes/BILATERAL.md`). `VSFEEL_NNEDI3_STAGE=0`
  restores the in-place read. The remaining gap to
  `nnedi3vk` is not transport: its f32 arm measured **1027.5 fps** and its
  cooperative-vector default **1933.3 fps** here, so the predictor network itself
  is 2.5x off at an fp32-peak-bound instruction count (see Open work).
- **2026-11-10 — the predictor tile and the scratch budget are named and
  device-checked.** The tile rule was the reference's measured one but was
  applied inline per plane and never named, so no test could pin it and no sweep
  could reach it: it is now resolved once, printed (`tile=`, `lds=`) and forced
  by `VSFEEL_NNEDI3_TILE`/`VSFEEL_NNEDI3_PXP`, with a window or a tile/PXP pair
  the module cannot serve rejected at creation. The list scratch is held to an
  eighth of the VRAM allowance after the range check, and a doubled output plane
  over `maxStorageBufferRange` fails on the constructor. No perf change: the
  default rule is untouched, every forced tile is bit-identical to it
  (`tests/test_nnedi3.py`), and a previous-binary A/B measures 4604.3 vs 4597.8
  fps (ABBA, n=12).
- **2026-10-17 — f16 io, predictor GEMV in packed half.** Half was a storage
  width; the packed predictor now runs nnedi3vk's own f16 arithmetic
  (f16vec4 weights, two elements x two pixels per FMA, centered window with
  the f32 row-sum correction) and is bit-exact with it. Same-session
  interleaved A/B, 5000 frames x3: default 4862 packed vs 3830 mixed fps
  (**+26.9%**), CPU cache 3157 vs 2981 (+5.9%), `pscrn=0` predict 3483 vs
  4887 µs (+40%). Under the 30% bar, but the packed output is
  the fp16 reference's output, so the default trades nothing: the
  storage-only path (f32 arithmetic, one half step from the f32 path) stays
  behind `VSFEEL_NNEDI3_PRED16=0`. First f16 attempt measured the *input*
  rounding (2.8e-2) instead of the arithmetic; see Open work.
- **2026-10-12 — the R80 port's scoreboard is void.** It read 3034 → 2695
  (CPU cache, −11.2%) and 2156 → 2739 (`--download`, +27.0%) fps against the
  pre-fix benchmark harness (`notes/METHOD.md`), and its reference pairs
  (2652/2908, 2740/2031) with it. The same-session *deltas* stand — the port
  lost on the CPU sink and won on the resident chain — and the banner's table
  replaces the absolute numbers.
- **2026-10-02 — `field_gt1_matches_reference` was a harness bug.** The
  comparison subprocess built the untrimmed 300-frame source, so `field>1`
  produced 600 frames where the test expects 48; the shared reference script now
  trims to `CLIP_FRAMES` (`source_clip()` / the `nframes` spec field). No filter
  change.

Pre-R80 rounds below were measured on the deleted transfer path — their fps
figures are void as current-filter numbers (same marker as
`notes/BILATERAL.md`); mechanisms are kept.

- **The dispatch grids folded into Y** — every dimension is capped at 65535
  workgroups (this box's Y limit; X only looks unlimited here), and a 3840x2160
  `pscrn=0` plane needs >=259200 of them (518400 without PXP=8), so the grid
  would have been dispatched truncated -- pixels silently never written. Both
  kernels now index `ID.y * NumWorkGroups.x + ID.x`, the host folds the direct
  grids and the compaction publishes the folded Y for the indirect predictor.
  Verified
  bit-identical with `VSFEEL_LIMIT_GRID_X=4` (`tests/test_device_limits.py`).
- **Weight-buffer locality is reported, not fixed** — the three weight buffers
  ask for host-visible + device-local-preferred, which lands them in VRAM on a
  ReBAR window, and the predictor streams the matrix per subgroup. On a device
  whose host-visible memory is not device-local they end up read over the bus,
  so creation now says so under `VSFEEL_DEBUG=1`; a one-time upload into a
  device-local copy is the fix to benchmark on such a device.
- **The coop kernels' subgroup requirements are checked, not assumed** — prescreen
  and predict reduce across lanes with subgroup arithmetic and count lanes with
  ballot, and only BASIC is mandatory in Vulkan. Both are required at creation
  (ballot only when `use_list` builds a prescreen), and the 32-lane request is
  resolved against the device instead of being passed through unconditionally.
- **The 18 KiB predict tile had no smaller variant for a 16 KiB device** — `n4`
  is `4 * 288` vec4, more than a device may report, so `n4m` (`SHSTRIDE=192`,
  12 KiB) now covers every window but the 48x6 network and FS=288 reports
  `18432` against the limit instead of failing inside the driver. Every pipeline
  is measured against the device the same way (`gpu_create_pipeline`);
  `tools/shader_limits.py` prints the per-variant numbers those checks are built
  from, and `VSFEEL_LIMIT_SHARED_MEMORY` / `VSFEEL_LIMIT_VRAM_BUDGET` clamp the
  reported limits down so the paths are testable on a GPU that fits everything
  (`tests/test_device_limits.py`). The invocation floor is not one of them: a
  Vulkan 1.4 device guarantees 256 per workgroup, so the 256-thread kept-row
  writer needs no fallback.

### 2026-09-23 — R80 GPU API port

- Ripped: ReBAR upload staging + `copy_stream_rows` pack, the kept-line host
  memcpy (pre-`take` overlap), the download-slot pool and host interp
  scatter, two pre-recorded parity CBs + the per-frame D2H copy CB,
  `FramePool<Nnedi3Resource>`, the descriptor pool/sets, `upload_weights`
  staging H2D, `resolve_queue_cap`/queue assignment, `submit_with_fence` waits,
  and the `BENCH`/`COUNT`/`SKIPIL`/`QUEUES` knobs. Shader side: `loadPad`
  indexes the source plane directly (was: packed upload staging), `storeDst`
  writes the pitched output plane (was: packed device dst), `ENTRY_KEEP` added.
- Method: MVP first (one frame per submission, 57/57 reference tests green on
  the first build), then the interleaved A/B above; the `--download` row and
  the bare-transfer control are what localized the delta to the core's
  `GPUDownload` rather than the filter.
- The port also deleted the legacy shared layer from `src/core/vsfeel.h`/
  `src/core/vsfeel.cpp` with NNEDI3 as its last user: `VK_Device`/`get_device`,
  `volkInitialize`, the legacy pipeline-cache path, `allocate_memory`,
  `copy_*`/`mapped_range` helpers, `retire_instance`, `submit_with_fence`,
  `submit_timeline`, `destroy_common`, `rebar_available`,
  `require_vulkan_1_3` and the `VK_EXT_device_fault` dump (the core's device
  has no extensions). `FramePool`/`ticket_semaphore` stay for BM3D.

### 2026-09-23 — output-frame batching measured flat, reverted

EEDI3's fix for the single-queue world (one submission carrying a batch of
frames, phase-recorded, claim/publish cache) was ported and swept
`VSFEEL_NNEDI3_BATCH` 1/2/4/8/auto at 3000 f ×3: **2689 / 2684 / 2682 / 2667 /
2654 — flat, B=1 nominally fastest.** Mechanism of the miss: unlike EEDI3's
latency-bound row kernel, one predict grid already saturates the compute
queue, and the wall is downstream (the core's `GPUDownload`, see the banner),
so submission structure cannot move it — confirmed by gpu_busy 81 % idle
pattern matching a download-bound pipeline, not a starved queue. Host
record+submit did fall ~66 → ~23 µs/frame, but with no fps gain the
machinery (claims, cache, multi-frame requests) was reverted as unneeded;
re-test before reintroducing it, together with whatever changed the transfer
floor.

### 2026-09-20 — download slot pool split (pre-R80, +7.7 % at ns=1)

The slot pool was separated from the streams so a stream returned at its
fence while the host scatter still read the slot: 1473 → 1587 fps ns=1
(5000-frame medians); neutral at ns≥4. Superseded — both pools are deleted.

### 2026-09-20 — dead pad/assemble/count path deleted (pre-R80)

`pad_buf`/`asm_buf`, three undispatched pipelines and their SPIR-V outputs
removed: `mem_info_vram_used` 60.1 → 34.9 MB around a 4-stream 1080p GRAY16
instance (24.1 MB freed). Mechanism kept: audit what a dispatch actually
touches, not what once existed — same rule that later killed `BENCH`/`COUNT`.

### 2026-09-05/06 — the pre-R80 structure was assembled one measurement at a time

Mechanisms still live in the shipped design: prescreen **list + indirect
launch** (fused kernel tried and reverted: pred 464 vs 178 µs — verdict on the
full grid loses); `atomicMax` folded the count kernel away; pad folded into
the window reads (`loadPad` clamps the field directly); exact indirect grid
kept (over-launch refuted below); `REQUIRE_FULL_SUBGROUPS` on the cooperative
kernels only; one-shot ReBAR upload (`NT stores + sfence`) — now the core's
upload; host kept-lines pre-`take` — now `ENTRY_KEEP`.

### Creation-time hardening — correctness pass, no perf change

- **Pipelines are owned from the first create.** Each handle lands in
  `d->planes` the moment it is created; the local `pre/pred/keep` arrays are
  only the key→handle dedup table. A device that cannot hold the 48x6
  predictor's 18 KiB (a forced 12 KiB) failed *after* the prescreen pipeline
  was built, and that handle lived in a staging array the destructor never
  walked — validation named the leak at `vkDestroyDevice`.
- **`dh` plane geometry is validated.** The keep and predict writers cover
  exactly `2*(height >> subSamplingH)` rows, but the core sizes a subsampled
  plane as `(2*height) >> subSamplingH` — one row taller when the input height
  is not a multiple of `2^subSamplingH`, leaving the last chroma row unwritten.
  That height is rejected now; the `!dh` mod-2 check is the same loop. No core
  source can declare one (BlankClip/Crop/AddBorders and fmtc all validate, and
  R81's `create_video_frame` refuses unaligned dimensions), so the guard only
  fires for an out-of-spec third-party source.
- **`dh` refuses a height past `INT32_MAX/2`** before doubling `vi_out.height`
  (an `int`); the later geometry check would otherwise fire only after the
  signed overflow.
- **`mstd2` is PRED16 state.** The non-PRED16 tile is normalized through the
  local `m2`; the packed predictor keeps `mstd2[4]` for its correlation. The
  old "written, never read" note described only the non-PRED16 path.

### Measured dead ends (mechanisms)

- **Predict over-launch REFUTED.** Full-grid direct with early exit: pred 268
  vs 223 µs, 1892 vs 2055 fps at 2 streams — exiting subgroups still pay the
  window gather; the exact indirect grid ships.
- **PXP=16 restructure REVERTED.** Per-pixel shared stride 32 overflowed
  `shTile[4*288]` for warp≥1 → OOB shared writes, fresh-instance nondeterminism
  (maxdiff ~3000). Rule: re-derive the shared footprint (≤1152 vec4) for any
  PXP/stride change; `SHSTRIDE` is always a `-D` so array and addressing cannot
  drift apart.
- **Every producer→consumer dispatch pair needs an explicit barrier** —
  back-to-back dispatches order nothing. Prescreen→predict needs
  SHADER_WRITE → SHADER_READ *and* INDIRECT_COMMAND_READ; the indirect-struct
  fill needs TRANSFER → COMPUTE (both ship as the two `VkMemoryBarrier2`
  helpers in `src/filters/nnedi3/nnedi3.cpp`).
- **YUV multi-plane: shader and host push layouts must change atomically.**
  Chroma corrupted when the host's per-plane `ind_elem` outgrew the shader's
  globals — a 4→5-word mismatch compiled and passed GRAY (single plane →
  offset 0), so only a YUV run catches it (`test_nnedi3_yuv_matches_reference`).
- **Scalar-GEMV stash: rejected.** Per-pixel accumulation + broadcast exploded
  predict ISA to 47357 (from 1674) and was wrong for PPL>1; re-derive from the
  committed vec4 form, never patch the stash.
- **An isolated copy microbenchmark proposed the wrong pack writer** (heap said
  memcpy 41 vs NT 65 µs; both real mappings said the opposite) — judge copy
  paths on `benchmark.py`. The pack itself is deleted with the port; the rule
  stands (AGENTS "microbenchmark proposes, in-situ A/B decides").
- **pscrn=0 is at parity** (177 vs ref 191 fps 1-stream pre-port, pred ~4.7 ms
  both over the full grid): the math is fine; the sparse path was where the
  old gap lived. **7900XTX has no dedicated DMA family** — the old "transfer
  queue" was a second compute queue, worth ~75 fps, net negative (deleted);
  today `RADV_EXPERIMENTAL=transfer_queue` exposes the real transfer family the
  core downloads on.

### Cross-cutting hardening (pre-R80 fixes, still shipped)

- `field` registered required — `:opt` with a null error pointer took
  `VS_FATAL_ERROR` → `std::terminate`; test `test_nnedi3_requires_field`.
- Prescreen grid under-coverage: host must compute
  `ceil(rows*ceil(width/P)/128)` (per-row grouping), never
  `ceil(width*rows/(P*128))` — the tail of every non-divisible row was left
  unwritten and uninitialized VRAM reached the output (YUV420P16 1924x1080:
  182 garbage chroma px/frame). Covered by the `test_geometry.py` nnedi3 rows.
- Validation layer: `REQUIRE_FULL_SUBGROUPS_BIT` only on the cooperative
  kernels (prescreen/predict) — `gpu_create_pipeline` takes the flag
  explicitly; covered by `tests/test_validation.py`.
- `numFrames == -1` is the unknown-length sentinel: `field>1` doubling is
  guarded (`numFrames > 0`), same fix as EEDI3.
- Pipeline teardown is deduped across all per-plane roles; the old fixed
  six-entry set leaked a pipeline once a `dh` planes subset added a skipped
  plane's keep (`dh` now requires every plane, so that case is gone).
- `has_subgroup_size` read the size bounds but not
  `requiredSubgroupSizeStages`, so a device whose mask omits COMPUTE was handed
  an invalid `requiredSubgroupSize`. It is refused now: DFTTest/NLMeans/BM3D
  fall back to the driver's width, while NNEDI3 and EEDI3, which need exactly
  32 lanes, report that instead. `VSFEEL_LIMIT_SUBGROUP_STAGES` clamps the mask
  for `tests/test_device_limits.py`.

## Open work

- **Prescreen vs reference ~2.8x claim is pre-port** (40 µs gap on old
  stamps): re-measure against nnedi3vk's kernels on the current binary before
  quoting it.
- **The packed predictor is not FMA-issue-bound.** Halving its FMA
  instructions *and* weight bytes bought 25% on predict, and at pscrn=0 the
  kernel runs at ~6% of FMA issue peak, so the remaining cost is the weight
  stream plus the per-pixel gather/moments/blend. Next lever, untried:
- **Packed PX=8** for `PPL<=2 && FS<=192` (4 banks, 12 KiB tile) halves the
  weight bytes per pixel again. Not measured, and the bench default
  (`nns=4` → PPL=8) cannot use it, so it would need its own config.
- **FP16 weight storage with FP32 accumulation for `u16`/`f32` input.** Predict
  is 53-61% of a 1080p grain frame on an RTX 5060 (1.2-1.5 ms of 2.2 ms), and its
  cost is the 192 KiB per-subgroup weight stream, not FMA issue; halving the
  subgroup count was flat (`pxp8`), so the bytes are the lever. `f16` already
  halves them (`PRED16`); `u16` has no equivalent and needs a call on the
  ≤1 LSB accuracy contract before a kernel.
- **Hand-unrolled k2 with hoisted weight loads** (METHOD's "unroll N wide"):
  PPL=8 already gives 32 independent FMA chains, so ILP is high and this was
  not tried.
- **Predictor register count and a tile A/B on grain** (`VSFEEL_NNEDI3_TILE=n4s`
  vs `pxp8`). Worth measuring now that the kernel is 1.2-1.5 ms rather than the
  gradient clip's 4 us; do not ship a register-pressure change blind.
- **Prescreen sector efficiency.** One `uint16_t` per tap with adjacent lanes
  8 B apart is 25% sectors, but the prescreen is 74 us, 3% of the grain frame.
  A paired-`u32` load was written and reverted unmeasured (the box cannot grade
  3% of a frame); do not re-attempt without a quiet box.
- **Prescreen in half** was rejected: its verdict is a threshold and the
  reference keeps its prescreen f32 too.
- **Settle the copy-cost regime before trading predictor time for copy bytes.**
  The input and publish copies swing 3x within one session on an RTX 5060
  (4.15 MB in 100-673 us, 41.7 GB/s at the fast end) with the mechanism
  unnamed; the same A/B at a pinned `--gpu-cache-mb` (1024 vs 4096) with clocks
  sampled decides whether that is a benchmark artifact.
- **Comparing a half clip with an f32 one *rounded* to half is not an
  accuracy test** — the input rounding is amplified by the window
  normalization (~2.8e-2 on the noise clip, 10x the arithmetic's own error).
  Widen the f32 clip from the half one instead (`tests/test_nnedi3.py`).

### Do not retry

- **Dense `pscrn=0` predictor.** On an RTX 5060 51 fps against ~413 for the
  sparse list: the predictor is at its weight-stream floor, and ~9x fewer
  predicted pixels is where its speed comes from, not codegen.
- **The clamp peel.** +1% bit-exact on an RTX 5060 over two sessions, below
  the noise floor; the shader is unchanged.
- **Publishing straight into the core output plane** (`VSFEEL_NNEDI3_OSTAGE=0`).
  **169 against 646 fps** on an RTX 5060 (1080p, `--filter nnedi3` defaults):
  the predictor's scattered stores into a core plane are far more expensive than
  a private buffer plus one bulk copy, so the staged output stays. Turing
  inverts it (direct +3.5%, Historical), so its row turns the copy off.
- **Reading the source plane in place** (`VSFEEL_NNEDI3_STAGE=0`). **135.9 against
  595.3 fps** on an RTX 5060: a per-frame shader read of a core plane is several
  times slower than a filter-owned copy, and the predictor's gather is what pays
  for it.
- **The weight buffers' memory type.** The premise was real, the three buffers
  did land in `memoryTypes[4]` (the BAR window, `0x7`), but moving them to pure
  device-local was neutral at 0%, 59% and 100% predictor list density on an
  RTX 5060, because 192 KiB read by every subgroup stays in L2. Re-measured on
  the RX 7900 XTX: +0.04% at defaults, +0.5% at `pscrn=0`. Placement is not a
  lever on either box.
- **`PXP=8` (the `pxp8` module) at `nns=4`.** Bit-exact and flat on an RTX
  5060: 294.1 against 268.0 fps at a fixed frame count, inside the ±30% sample
  spread. (An earlier counting-harness pair is void and not a second sample:
  that harness re-counted one frame, reading 2.3M "fps".) With `PPL=8` the
  accumulator traffic (8 `vec4` pairs x 4 arrays) offsets the halved weight
  stream. The packed-`f16` PX=8 variant is a different module and still untried.
- **Grading an NNEDI3 change under ~100 us on an RTX 5060.** One identical binary
  swung 198-331 fps across samples on 1080p grain while `nnedi3vk` stayed inside
  ±1.5%, so a change that moves a few percent of 2.2 ms cannot be resolved
  there. Grade on the GPU stamps (`VSFEEL_NNEDI3_GPUTRACE`) plus bit-exactness,
  and quote wall ratios only with their spread.

## Debug env vars

The filter knobs are in `src/filters/nnedi3/nnedi3.cpp`; `VSFEEL_DEBUG`/`VSFEEL_TRACE` are
the global switches in `src/core/vsfeel.h`.

| env | what it does |
|---|---|
| `VSFEEL_NNEDI3_GPUTRACE=<frame>` | one-shot GPU stamps for that frame: top / staged input / keep / prescreen / predict / publish (default 100; gated on the queue family's `timestampValidBits`; the former `_TSTAMP` spelling still works) |
| `VSFEEL_NNEDI3_TIMING=1` | per-frame host stage averages (acquire/record/submit/total) printed at teardown |
| `VSFEEL_NNEDI3_PRED16=0` | force the storage-only f16 kernels instead of the packed half predictor (default on where the device has `shaderFloat16`) |
| `VSFEEL_NNEDI3_TILE=<auto\|packed\|pxp8\|n4\|n4m\|n4s>` | force the predictor module for a sweep; the banner's `tile=`/`lds=` is what it chose. A window or a tile/PXP pair that disagrees is a creation error |
| `VSFEEL_NNEDI3_PXP=<4\|8>` | force the tile-internal pixel block; it is baked into the module's shared stride, so `8` excludes the `n4*` modules and `4` excludes `pxp8` |
| `VSFEEL_NNEDI3_STAGE=1\|0` | stage the source plane per frame, or read it in place (default: the device row; `VSFEEL_STAGE` sets it for every filter) |
| `VSFEEL_NNEDI3_STAGE_FIELD=1\|0` | stage only the field's rows (compact), or the whole plane (default: the device row; needs `STAGE`) |
| `VSFEEL_NNEDI3_OSTAGE=1\|0` | publish the output through a private copy, or write the plane directly (default: the device row) |
| `VSFEEL_DEBUG=1\|2` | device banner and full error trail; level 2 also enables the probe traces |
| `VSFEEL_TRACE=1\|2` | first 50 / every trace line (the banner is also printed) |

`BENCH`, `COUNT`, `SKIPIL` and `QUEUES` were deleted with the pre-R80
machinery; the stamp probe became `GPUTRACE` and `BENCH` was renamed `TIMING`.
