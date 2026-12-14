# DFTTest — notes

Status: **shipped on the R80 GPU API.** Verified against `src/filters/dfttest/dfttest.{cpp,comp}`.
Target GPU: RX 7900 XTX (RDNA3, gfx1100), Mesa 26.2 RADV.

- `clip:vnode:gpu` in, `ffGPUOutput` out: the core owns every transfer and the
  filter records one submission per output frame into one exec pool (no
  filter-owned host upload/download machinery, timelines, fences or descriptor
  sets). The temporal source planes are read in place, or from a persistent
  frame-keyed ring of device-local copies on NVIDIA (one copy per slice, not per
  frame; see Historical).
- u16 / f16 / f32 IO. The half path stages native `float16_t` in the padded
  plane and widens for the f32 work; half is a storage width, not a precision
  (Implementation).
- Per output frame and processed plane: one `pad` dispatch writes every temporal
  slice, then per stripe of block rows `fused` → barrier → `col2im` straight
  into the output plane. The stripe ring keeps the block handoff in L2
  (Performance). Scratch is two `createGPUBuffer` allocations per processed
  plane, handed to the context.
- **Runs need `RADV_EXPERIMENTAL=transfer_queue`** (mechanism:
  `notes/BILATERAL.md`), which `tools/benchmark.py` forces.

Scoreboard — jpbd 1080p GRAY16, 3000 frames, medians of 3 through
`tools/benchmark.py --filter dfttest` (pre-wall-clock: `--frames` was removed,
so use the ratios):

| mode | vsfeel | vszipcl | ratio |
|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 1984.9 | 887.4 | 2.24x |
| `--download` (resident GPU input) | 2013.6 | 851.1 | 2.37x |
| `--synthetic` BlankClip | 2001.8 | 895.0 | 2.24x |

IO depth, jpbd 1080p, 3000 frames, medians of 3, one session
(`--format u16|f16|f32`; the f16 clip carries the u16 clip's content):

| io | vsfeel | vszipcl |
|---|---|---|
| u16 | 1984.9 | 887.4 |
| f16 | 1997.6 | no f16 path |
| f32 | 1948.6 | 587.2 |

- Neither reference implements an f16 DFTTest, so the half path is graded
  against the f32 path on the losslessly widened clip, not against vszipcl.

- The three modes agree within 1.5%: the frame is the kernels, and with the
  transfer queue the transfers ride along instead of adding a stage.
- Temporal radius, same session and medians of 3: 2566.2 fps at tbsize 1,
  1984.9 at 3, 1328.6 at 5, 910.6 at 7. That is 67% and 46% of the tbsize-3
  number where vszipcl keeps 75% and 34% (Implementation has the cube layout
  that bought it).

## Implementation

### Frame path (`dft_gpu_frame`, `src/filters/dfttest/dfttest.cpp`)

- `arInitial` requests the `2*radius+1` source frames; `arAllFramesReady` takes
  them, makes the output frame (`newGPUVideoFrame` when every plane is
  processed, `newVideoFrame2` sharing the unprocessed planes from the centre
  frame otherwise) and acquires one exec context.
- One recording per output frame, per processed plane: `pad` (one dispatch,
  every temporal slice, reading the tw source frame planes through a descriptor
  array) → barrier → per stripe of block rows `fused` → barrier → `col2im`
  (straight into the output frame plane) → barrier, except after the last
  stripe, which has no next writer. Then `gpuExecReadsFrame`
  per distinct source, `gpuExecWritesPlane` per processed plane,
  `gpuExecSubmit`.
- Per-frame scratch is two `createGPUBuffer` allocations — the padded window
  (`tw*pw*ph*bytes`) and the block-buffer ring (`spatial_rows*hn*256*4`, 63 MB
  at 1080p) — handed to the context with `gpuExecUsesBuffer`. Both are sized for
  the largest processed plane and **shared by every plane**: the planes run back
  to back in one recording, so a `gpu_barrier` at the start of each plane after
  the first orders the previous plane's `col2im` reads against the new `pad`
  writes. That is the whole win, 139.9 → 72.7 MiB in flight at 1080p16/4:2:0
  tbsize 3, at no measurable frame cost (A/B, 6x5 s medians, 2006.9 vs 2008.1
  fps). Allocation is measurably free (aliasing the ring onto the padded window
  changes the frame time by <1%). Depth is the core's exec ring (2..8
  contexts), not `num_streams`.
- The staged source is a **persistent ring**, `min(tw+1, numFrames)` device-local
  slots per processed plane keyed by frame number: the window overlaps the
  previous frame's by `tw-1` slices, so a hit binds the slot and only a miss
  records one `vkCmdCopyBuffer2`. A slot is a plain byte copy of the core plane,
  so the frame's own pitch still addresses it; a producer whose `bufferSize`
  differs from the probed slot takes a per-frame copy instead. Correctness is
  the WNNM ring's: a leading `gpu_queue_barrier`, a record-through-submit mutex
  (record order is submission order), and tags published only after a good
  submit. Off with `VSFEEL_DFT_STAGECACHE=0`, and dropped (back to per-frame
  copies) when the stride probe fails, the ring does not fit `vram/8`, or the
  graph's shared cache capacity cannot cover its `vsfeel_cache_claim`. The claim
  is polled at a frame boundary, and under pressure the ring hands every slot to
  the recording being made (the pool destroys them with that submission) before
  the per-frame copies take over.
- Push descriptors with seven bindings: `wt` (scalar view), `padded`, `spatial`,
  `dst`, the tw source planes as one descriptor array (binding 4, pad only), and
  two vector views of `wt` (5 = vec2 for the window_freq pairs, 6 = vec4 for the
  transposed window). The layout declares 7 bindings / 13 descriptors; the pad
  update binds `4 + tw + 2` of them, and every radius's pipelines share the one
  layout.
- `num_streams` and `device_id` are registered no-ops (never read): depth is
  the core's call, device choice is `core.set_vulkan_device`.

### The block-row ring (`dft_plan_spatial`)

- A full-frame block buffer is `num_blocks*256*4` bytes, 136 MB at 1080p:
  `fused` writes it and `col2im` reads it back every frame, and it does not fit
  the 96 MB Infinity Cache, so it streams through VRAM. That traffic is the
  filter's largest single cost (aliasing the buffer to 1 MB: +32%).
- Block rows are processed in stripes and the handoff stays in a ring of
  `spatial_rows` rows indexed by `block row & (spatial_rows-1)`: the largest
  power of two whose bytes fit the budget and at least `lookback+1`. The
  budget starts at the tuned 64 MiB, capped by the part's last-level cache
  (`vsfeel_gpu_llc_bytes`, a PCI-ID table of published sizes), floored at
  32 MiB, then min'd with a sixteenth of the VRAM allowance and with
  `maxStorageBufferRange` (the ring is one buffer).
  `VSFEEL_DFTTEST_L2_TARGET=<bytes>` overrides it, clamped by the range.
- Per stripe: `fused` writes rows `[row_base, row_end)`, `col2im` emits the
  output rows whose block support is complete (padded `y < row_end*block_step`)
  and the rows left over by the previous stripe are still in the ring, then a
  trailing barrier protects the slots the next `fused` overwrites (the last
  stripe emits none).
  `spatial_rows = min(ring, vn)`; when `vn >= ring` this is exactly
  `stripe_rows + lookback`, while a frame smaller than one stripe does not
  satisfy the identity and is handled as a single stripe. The last stripe
  emits through `y_last` because `col2im` clamps `i2` to `vn-1`; without that
  the final padded rows are never written.
- `vn <= stripe_rows` is one stripe and behaves like a full-frame layout, so
  small frames pay neither the extra dispatches nor the barriers.

### Kernels (`src/filters/dfttest/dfttest.comp`)

- `ENTRY_PAD` writes every temporal slice of the padded plane in one dispatch:
  each invocation folds its (x, y) once with `n-1 - abs(n-1 - abs(v))` and
  issues tw loads/stores, slice t through `src_bufs[t]` with the compile-time
  index the unroll produces.
- `ENTRY_FUSED` is im2col + window + 3D DFT + frequency filter + inverse,
  writing the centre temporal slice of each block into the ring; it loads the
  window four j at a time from the transposed copy (`vec4`) and window_freq one
  `(re, im)` pair at a time (`vec2`).
- The transformed cube is 9 x-bins x 16 y-bins x tw slices, and every one of
  the 16 lanes holds 9 of the 144 bins: lanes 0..8 keep their own x-bin's
  y = 0..8 (`x = lane, y = k`), lanes 9..15 take one whole y-bin each
  (`y = lane, x = k`), so a lane's cube is `18*tw` floats and the bin's table
  slot is `y*9 + x` under a single select (no division). The y-bins the workers
  do not keep are pooled through the transpose buffer once per slice, which
  costs 2 LDS round trips per slice. See Performance for why 9 bins per lane
  instead of 16 per 9 lanes.
- `ENTRY_COL2IM` overlap-adds into the output plane with its stride, reading the
  window from the scalar table (its offsets are per pixel, so nothing
  vectorizes there).
- `RADIUS` (0..3) is a compile-time define so the temporal loops unroll and
  `td[]` stays in registers; `FILTER_TYPE` and `ZMEAN` are specialization
  constants (the dead filter branches and their divisions vanish); wave32 is
  requested. `SUB_BLOCKS=8` (128-thread workgroups) and the 288-float
  bank-conflict-free transpose window (9 248 B LDS) remain the sweep winners.
- Each 16-lane tile exchanges `trans` across `subgroupBarrier()`, whose scope is
  **one subgroup**, so the size in use has to be a multiple of 16 — wave32 is
  requested when the device offers it, and when it does not, the driver's default
  is accepted only if it is a multiple of 16. Otherwise creation fails with that
  reason instead of running tiles that span two subgroups.
- Every tile of a workgroup runs the same number of fused block iterations: the
  trip count comes from the group's first block, not each tile's own, and a tile
  whose block is past `block_end` computes that first block and drops only its
  store. Every `subgroupBarrier()` call in the body is therefore reached by the
  whole subgroup; a per-tile loop bound let part of a wave skip them.
- FFTW codelets, window/sigma table math, filter formulas and the reflect-pad
  rule are unchanged from the ported reference; only the buffers the data comes
  from and goes to changed.
- 27 SPIR-V blobs (`col2im` × 3 depths, `pad_r0..3` × 3, `fused_r0..3` × 3):
  pad and fused are per radius because pad's slice count and fused's temporal
  unroll are both compile-time.

### f16 IO (`IO_F16`, `src/filters/dfttest/dfttest.comp`)

- The pad plane stages native `float16_t` (2 bytes, half the padded bytes) and
  the fused kernel widens it. Widening a half is exact and the `*255` domain
  scale is exact in f32 too (an 11-bit mantissa shifted by 8), so the fused
  values are the f32 path's on the widened clip; `spatial` stays f32, so the
  only rounding the half path adds is the col2im store's round-to-nearest-even.
- Graded against the f32 path on the losslessly widened clip (Point GRAYH →
  GRAYS is a container change): worst 0.95 half ulp relative to the output
  magnitude over the whole parameter surface, and ≥ 99.99% of samples
  bit-identical to the f32 result rounded to half (`tests/test_dfttest.py`).
  The last-bit f32 difference between the two SPIR-V modules comes from the
  half → float widening being contracted into a mixed-precision fma, the same
  residue `notes/GAUSSBLUR.md` documents.
- The half path selects different blobs, so `DftCreate` keys the variant on
  `half` rather than `bits` (both are 16). `tests/test_dfttest.py` also adds a
  630-px cropped half case (1260-byte rows, 630-byte chroma rows) and
  `tests/test_validation.py` a `DFTTest_f16` validation run.

### What the port deleted

`SlotState`/`slot_lock`/`frame_gen`, the per-slot timeline semaphores, the
ReBAR host-direct upload buffer, staging + download buffers, the `FramePool` of
per-stream resources, per-resource fences, the pad command-buffer ring, the
`pad_slot`/`pad_direct` split, the `FUSED_DIRECT` pair, and the dump-pad /
force-pad / fail-pad probes.

## Performance

- **The L2-resident block handoff is the win.** At the handoff round it was
  +24% over the full-frame buffer (jpbd 1080p GRAY16, 3000 frames, medians of
  3, one session: 1515.9 → 1875.2 fps); the cube-spread round then took the
  same config to 1984.9 fps. Ladder: aliasing the block buffer to a 1 MB
  footprint +32%, a 128-row ring (63 MB) +27.6%, a 64-row ring (32 MB) +29%;
  shipped with the 63 MB ring and 3 stripes (+18.5%), because the 5-stripe
  version's extra dispatches and barriers ate 7 points of it.
- **One pad dispatch instead of 3–7 (+3.35%)**: the tw source planes are one
  descriptor array read with a compile-time slice index. Deleting the pad pass
  entirely and folding branchless reflection into fused was 4% *slower* — the
  reflection costs more than the pass it replaces — and the padded plane is a
  lossless copy for u16/f16 (native samples round-trip exactly), while f32
  stores the already-scaled working value so the fused kernel does not scale a
  second time, so there was nothing else to gain there.
- **The table loads are not the cost: 0.73%.** Ablating the window weights and
  window_freq reads measured 15.5% of the frame, but vectorizing them (144 → 60
  loads per thread through a transposed window copy and vec2/vec4 views of the
  table buffer) returned 0.7%: the cost is the per-bin arithmetic (window
  multiply, the zero-mean shift's two subtracts and two adds), not the loads.
- **Radius 2/3: the cube did not fit, and spreading it over all 16 lanes fixed
  it (6.2x at tbsize 5, 6.7x at 7, and +6.8% at 3).** The cube is live between the
  three transforms, so at 32*TW floats per lane (160/224) it went past the
  register budget: ACO gave the r2 module 216 VGPRs and spilled 640 B with 734
  scratch ops (r3: 256 and 896 B / 1026), which cost 3–6x — the AMD OpenCL
  reference compiles the same algorithm to 256 VGPRs with *no* private segment,
  and it keeps 75%/34% of its tbsize-3 fps. Holding 9 bins per lane instead of
  16 per 9 lanes (Implementation) drops the cube to 90/126 floats: r2/r3 now
  compile to **191 VGPRs with zero scratch** (4788/6912 instructions, down from
  6888/10215) and the whole frame lands at 1328.6/910.6 fps. The same change
  also fills the 7 idle lanes during the temporal phase, which is where the
  +6.8% at tbsize 3 comes from.
- **Half-precision spatial staging is rejected on accuracy, not speed.** It
  measured +4.6%, but it adds a half rounding before the overlap-add and breaks
  the u16 ≤1 LSB and f16/f32 oracles. The ring captured the same DRAM mechanism
  without it.
- **`SUB_BLOCKS` re-swept after the ring: 8 still wins.** 4 is 1.65% worse (u16)
  and 0.59% (f16), 16 is 1.15% and 0.55% worse.
- **Full-fp16 arithmetic is rejected: it measured 5.6% SLOWER, not 30%
  faster.** A throwaway `-DF16_MATH` build made `td[]`/`trans` half and the
  FFTW codelets compute in half: 1438.1 vs 1524.1 fps, and the parity oracle
  collapsed (66% exact on the default config, worst 7.8e-3). Mechanism: a half
  scalar op is not cheaper here (the f16 module's fused_r1 VALU 1710 → 2109,
  the extra count the f32 window/filter terms' converts) and dual-issue packing
  collapsed (VOPD 562 → 15); the LDS/scratch halving and 12 → 16 waves/SIMD at
  radius 0 did not pay for it. Half only wins as a storage width, which is what
  ships.
- **f16 is +0.6% over u16 and is a storage width, not a precision.** 1997.6 vs
  1984.9 fps on the same content (jpbd 1080p, 3000-frame medians): half halves
  the padded plane (26 → 13 MB at 1080p) and its pad stores, and the parity
  oracle holds. The f16 module's fused_r1 codegen is within a few percent of
  the f32 module's (VGPR 120, 12 waves/SIMD; VALU 1710 vs 1777).
- **CPU in / CPU out** is core-inserted upload+download (both free: ReBAR memcpy
  ahead, SDMA download). `--download` is +1.4% over the CPU-cache row
  (2013.6 vs 1984.9 fps; core planes read in place on this GPU), chained
  instances +4%, the residual being the pad dispatch and the ring barriers the
  chain still pays.
- **The staged copies were not a wall, which is why the ring is single digits.**
  A 4.15 MB device-local copy is ~12 µs on an RTX 5060 and overlaps the kernels:
  at tbsize 7 the frame is 5.2 ms with six of seven copies removed, at tbsize 3
  it is 2 ms with two of three. The +17-30% estimate came from WNNM, where each
  copy was a full f32 plane and the copies were a measured wall; here they never
  were, so the measured +8.9% / +3.5% is the honest size of it.
- **Fused codegen residue is deliberately left**: remaining IM2COL/window ALU
  and pointer-walk strength reduction; col2im already runs ~2x the references.

## Historical

- **2026-11-29 — the temporal window becomes a persistent ring (+8.9% at
  tbsize=7, RTX 5060).** Every frame copied all `tw` slices into fresh
  device-local buffers, and consecutive windows share `tw-1` of them. A
  frame-keyed ring of `tw+1` slots per plane now copies only the slice that
  entered the window: u16 175.7 -> 191.3 fps (tbsize 7), 491.6 -> 508.9 (tbsize
  3), f32 361.4 -> 384.8 (tbsize 3), same session, ABBA n=10, 5 s window. The
  copies overlapped the kernels, so the win is single digits: the 68 µs they
  saved at tbsize 7 is nearly all of it, and the record mutex costs the frame
  nothing there (the trade is tighter at tbsize 3). On the RX 7900 XTX staging
  is off by default, so the shipped path is unchanged (-0.22%, u16 1080p), and
  the ring forced on measures +1.46% at tbsize 7 / +0.06% at 3. Its `tw+1`
  slots cover only two frames in flight, not the exec pool's 8 (Open work).
- **2026-11-16 — the temporal source planes are staged per frame (+133%,
  1080p16).** The pad pass reads `tw` source planes in place and was the whole
  filter's cost on an RTX 5060: a second identical pad dispatch measured 32 us
  against the first interval's 3.2 ms, and reading a filter-owned buffer instead
  of the plane took the same kernel to 33 us (mechanism unnamed). Each slice is
  now copied once per frame into filter-owned device-local memory
  (`vkCmdCopyBuffer2`, one COPY->COMPUTE barrier). Same-session ABBA,
  `--repeat 3`, n=12, `--filter dfttest`: **188.3 -> 439.5 fps**, vszipcl 392.3
  in the same session (unaffected by the switch). The copy costs 3.5% on the RX
  7900 XTX, so staging is NVIDIA-only by default (see `notes/BILATERAL.md`).
  `VSFEEL_DFT_STAGE=0` restores the in-place read.
- **2026-11-15 — `f0beta=0` is rejected at creation.** At beta 0 the ftype=0
  gain is `pow(0, 0)` for every bin at or below sigma, which GLSL leaves
  undefined: NVIDIA returns NaN and the shift spreads it over the frame, and
  vszipcl's NVIDIA build produces the same NaN frame (its store writes 65535
  where ours wrote 0), so that config had no valid oracle. The suite drops 0.0
  from the parameter sweep and keeps 0.25/2/4 on the `pow` path.
  Correctness-only, no perf change.

- **2026-11-10 — col2im's divides are gone where they pay, and the last stripe
  lost its barrier.** `BLOCK_STEP` is a specialization constant (`constant_id`
  3, the reference bakes it in with `#define`), so col2im's four divides per
  output pixel become shifts. Specializing it *everywhere* cost 3.5% at
  block_step 4 (the ring traffic dominates there), so the filter now compiles
  col2im twice and picks the constant build only at block_step 8..16, where it
  measures +5.9% (8), +7.3% (9), +7.4% (11), +9.2% (13), +8.9% (15) and +13.0%
  (16); block_step 4 stays neutral (−0.2%) because it keeps the runtime build.
  `pad` and `fused` keep the push value too (they divide once per invocation,
  and specializing them measured inside that same loss). The trailing barrier
  after col2im is now conditional on there being another stripe: +2.45% (1080p
  u16, n=20) and +2.6% (f32), flat at 4K. Both measured against the previous
  binary, ABBA, medians of the full window.

- **2026-11-07 - the stripe ring's budget is sized from the part's cache.** The
  64 MiB constant was the 7900 XTX (96 MiB Infinity Cache) decision with no
  override. Vulkan reports no cache size; `amdsmi` does (this part's L3 is
  96 MiB, its L2 6 MiB), but a ROCm dependency is not something a Vulkan plugin
  can take, and the sysfs/DXGI paths expose no such attribute. The budget
  therefore comes from a table of published last-level cache sizes keyed by PCI
  IDs (`vsfeel_gpu_llc_bytes`: 92 IDs over 11 dies, AMD's Infinity Cache plus
  Nvidia's and Intel's L2), capped at the tuned 64 MiB and floored at 32: the
  measured target ladder on the 96 MiB part is 64/32/24/16/8 MiB ->
  2068/1832/1484/1481/1412 fps at 1080p, so the stripe count dominates below
  32 MiB whatever the cache does, and an unknown part (or one at or below the
  floor) gets 32. Two device bounds follow: a sixteenth of the VRAM allowance
  (a 256 MiB allowance plans 16 MiB/10 stripes) and `maxStorageBufferRange`,
  since the ring is one buffer -- the second turns a range below the tuned plan
  from a creation error into a 5-stripe plan (32 MiB range at 1080p, previously
  "reduce the frame size"). Output is bit-identical across every target tested
  (16/32/48/64 MiB and the derived defaults, frames 0/5): the plan only
  partitions the dispatch. Raising it is the tempting move for a bigger-cache
  card and the worst one here: 128 MiB on the 96 MiB part is -46%.

The pre-R80 design and every round that shaped it, kept for the mechanisms:

- **The fused block loop is workgroup-uniform** (correctness-only, no perf
  change). Its trip count followed each tile's own first block, so in every
  partial last workgroup some tiles skipped the body and the `subgroupBarrier()`
  calls in it — 7 of 8 tiles still run in the last workgroup at 1080p — and the
  port worked only because RADV lowers a subgroup barrier to a wave-level one.
  The bound now comes from the workgroup's first block alone, and a tile past
  `block_end` runs the body on that block and drops its store. Re-measured on
  llvmpipe with a forced 8-lane subgroup: bit-identical before and after, but
  llvmpipe at HEAD no longer matches gfx1100 there (0.92 max at the 360p
  defaults); the one-ulp lavapipe figure below predates the switch from
  workgroup barriers to `subgroupBarrier()`.

- **Negative scalar `sigma`/`sigma2` are rejected at creation** (correctness-only,
  no perf change). With `ftype=2` the gain is literally `sigma`, and `ftype=3`
  uses it as the gain inside `[pmin, pmax]`, so a negative value sign-inverted
  those bins and the frame came out near zero; vszipcl accepts it. The
  `slocation`/`ssx`/`ssy`/`sst` array forms already rejected negatives.

- **Dead push constants and creation-only members removed** (no output change).
  `spatial_base`, `dst_base` and `wt_base` were always zero, so their adds are
  gone from every shader address (including col2im's per-tap sum);
  `filter_type`/`sigma_is_scalar` are `DftCreate` locals rather than `DftData`
  members, and the per-radius `pad_pipeline[4]`/`fused_pipeline[4]` arrays are
  single handles since only the instance's radius is ever created.

- **Negative `f0beta`/`pmax` are rejected at creation** (correctness-only, no
  perf change). vszipcl accepts both and produces an all-NaN clip: negative
  `f0beta` is `pow(0, negative)` in the ftype=0 gain and negative `pmax` makes
  the ftype=4 gain `sqrt(negative)`. The suite now pins the rejection.

- **Negative `slocation` sigmas and duplicate locations are rejected at
  creation** (correctness-only). The reference sorts locations and evaluates a
  linear interpolation; duplicates make it divide by zero. `ssx/ssy/sst` and
  `slocation` sigmas are all checked now. No perf change.

- **The R80 port's scoreboard is void.** It read 1452.6/1376.0 → 1361.3/1360.3
  (CPU cache), 1182.3 → 1350.3 (`--download`) and 1376.2 → 1364.7
  (`--synthetic`) fps, and "1.57x vs vszipcl", all against the pre-fix
  benchmark harness (`notes/METHOD.md`). The banner's table replaces them; the
  mechanism it recorded (the port's gap was the transfer) still holds.

- **Creation-failure leak** (correctness-only, no perf change).
  `createVideoFilterEx2` returns `nullptr` without running the free callback when
  the node constructor throws (the defensive `isValidVideoInfo` path), so the
  instance released just before the call leaked its buffers, its exec pool and
  its node reference. The `nullptr` arm now releases through `DftFree`; BM3D and
  Bilateral have the same fix.
- **`env_flag` accepted `"false"`** (correctness-only, no perf change). Only
  `"0"` and the empty string disabled a flag, so
  `VSFEEL_DFTTEST_SGSIZE_INVALID=false` still forced the invalid subgroup size and
  failed creation (and every `env_flag`-gated ablation, e.g. BM3D's `NOSEARCH`,
  read as on). It now rejects `"false"` like the debug/trace parsers; pinned by
  `test_dfttest_env_flag_false_is_disabled`.
- **Dead creation-time stride probe removed** (correctness-only, no perf change).
  It allocated a full-size CPU frame at creation to bound the *output* pitch for
  32-bit addressing, while the frame path re-reads the pitch anyway and never
  bounded the *source* pitches at all. The probe frame is gone and the bound now
  runs per frame on the real output and source pitches (`dft_offsets_fit`), so it
  covers more than before. `any_process`/`any_plane` were dead too (`planes`
  cannot be an empty array without the `empty` marker).
- **Slot-direct frame cache** — each source frame reflect-padded once into a
  shared device-local slot, fused reading the slots in place via `slot_base[7]`,
  reclaim gated on a per-resource `frame_gen` and published on per-slot
  *timeline* semaphores. Worth +22% then; the port replaced it with the core's
  own GPU frame cache plus re-padding, which costs ~26 µs/instance.
- **Semaphore protocol** — the cache first used one binary semaphore per pad
  generation, which deadlocked at 3+ chained instances (an upstream frame
  processed twice left the second consumer waiting on a consumed signal); a
  timeline semaphore with one signal value per generation, non-destructive
  waits, fixed it. All of it is gone with the cache.
- **ReBAR host-direct upload** — plain `memcpy` into host-visible device-local
  memory, pad reading VRAM instead of GTT (+15%). The measured contradiction
  (`memcpy` 64 GB/s vs NT stores 31 GB/s here, the reverse in an earlier
  session) was never resolved; the port removed the question.
- **Fused `IM2COL` branch** — the `sb >= 0` slot/padded branch if-converted into
  doubled u16 loads and +143 `s_waitcnt`; the fix was a branchless
  `FUSED_DIRECT` variant plus a mixed one, host-picked per frame. The port has
  one addressing mode, so there is nothing to pick.
- **Second-queue transfer split** (pre-R80, neutral) and **a second
  compute-family queue for the R80 core's transfers** — both the minimal form
  (downloads on compute-family index 1, uploads left on compute) and the full
  one (uploads index 1, downloads index 2), built from `reference/vapoursynth`:
  measured **neutral**, 1192/1194 fps with and without on DFTTest and 1699 vs
  1707 on Bilateral. Both were neutral for the same reason: a second queue of
  the *compute* family is the same engine as the compute queue, so the copy
  still competed with the dispatches. Only the dedicated transfer family, which
  is what `RADV_EXPERIMENTAL=transfer_queue` exposes, moves it off. The patch
  trees were deleted and the stock core is what runs here.
- **ODR COMDAT hazard** — filters that instantiate the shared `FramePool<T>`
  with a filter-local struct of the same name but different size silently
  corrupt the pool. No `FramePool` here any more; the rule lives in `AGENTS.md`.
- **The subgroup size was assumed, not checked** — the fused kernel used to take
  whatever default the device reported. Measured on lavapipe (the one device here
  whose subgroups are 8 lanes wide, `VSFEEL_DFTTEST_SGSIZE=8` to reproduce the old
  selection) it still matched gfx1100 to 3.7e-9 (one ulp), because a software
  backend implements the subgroup-scoped barrier as a workgroup one; on hardware
  with real 8-lane subgroups the same selection is a race, so the requirement is
  now enforced at creation. `src/core/vsfeel.h` also gained the two checks the request
  was missing: size control actually enabled, and subgroups per workgroup within
  `maxComputeWorkgroupSubgroups`.
- **Non-finite window vs `fsum`** — mode 4 (`swin`/`twin` 4) overflows its
  Bessel series to `inf/inf = NaN` for `|beta| ≳ 4e11`, and NaN makes every
  `lo != 0.0` test in the Shewchuk sum true, so the expansion grew one slot per
  window value and wrote up to 704 doubles past `partials[64]`. Creation now
  rejects a non-finite window; `fsum` bails to NaN at the array bound. No perf
  change.
- Dead ends that stay dead: `SUB_BLOCKS=16` (worse), the LDS-slice fused
  restructure (2x slower, LDS-bound), a host-side cache with mutex/cv
  ordered-submission waits (starves the worker pool).
- **`yuv_passthrough_*` was a test bug, not a filter bug (2026-10-02).** The YUV
  clip was built from the untrimmed 300-frame source while the Gray fixture is 24
  frames, so frame 23 (the fixture's last) saw a different temporal window; both
  sides now come from `source_clip()`. No perf change.

- **2026-10-22 — the block handoff goes through L2 (+24%).** Both passes
  streamed a 136 MB block buffer through VRAM every frame (aliasing it to 1 MB
  measured +32%). Block rows now run through a 63 MB ring in 3 stripes
  (+18.5%), `pad` writes every slice in one dispatch (+3.35%) and the table
  loads are vectorized (+0.73%): 1515.9 → 1875.2 fps (jpbd 1080p GRAY16, 3000
  frames, medians of 3). Rejected after measuring: half-precision staging
  (+4.6%, accuracy), removing the pad pass (−4%, reflection costs more),
  `SUB_BLOCKS` 4/16 (both worse).

- **2026-10-23 — the cube spread over all 16 lanes (6.2x at tbsize 5).** The
  transformed cube (9 x-bins x 16 y-bins x tw slices) lived as 32*tw floats per
  lane in the 9 lanes that own an x-bin, which ACO could not keep in registers:
  r2 spilled 640 B with 734 scratch ops and r3 896 B with 1026, for 208/131 fps
  where the reference keeps 75%/34% of its tbsize-3 fps. Every lane now holds 9
  bins (18*tw floats) and the surplus y-bins are pooled through the transpose
  buffer once per slice; r2/r3 compile to 191 VGPRs with no scratch and land at
  1328.6/910.6 fps (same-session A/B: 6.2x and 6.7x), plus +6.8% at tbsize 3
  from the now-full 16 lanes (1984.9 fps; jpbd 1080p GRAY16, 3000 frames,
  medians of 3).

## Open work

- **The source ring is sized for two frames in flight.** It holds `tw+1` slots,
  the union of two consecutive windows, while the exec pool runs up to 8
  contexts: at depth 8 the union is `tw+7` and the tags evict, so a frame
  re-copies slices it had. Measuring `tw+clamp(threads,2,8)-1` on the RX 7900
  XTX with staging forced was only +0.50% at tbsize 7 (697.4 → 700.9 fps), i.e.
  the copies are not the wall there; on NVIDIA, where they are, the same
  reshaping is what `notes/WNNM.md` measured at +4.5%. Needs an NVIDIA measure
  before it ships, plus a `vram/8` cap that still only shrinks.
- **Radius 2/3 retention** (46–67% of the tbsize-3 fps against vszipcl's
  34–75%). The cube is now spill-free at 191 VGPRs, which is still 7 waves
  against 10 at tbsize 3: the remaining gap is occupancy, and closing it needs
  the cube spread over 32 lanes per block rather than 16 (18 bins per block
  over 16 lanes is 2*18*tw floats; over 32 lanes it would be 9*tw). That is a
  full lane-remapping rewrite of the transposes, not a tuning change.
- **Sigma-array reads** (non-scalar `ssystem` paths only): `sigma[(t*16+y)*9+x]`
  is read with stride 9, so a `[x][t][y]` transpose would make each thread's 144
  reads contiguous and take the same vec4 treatment the window got. Not the
  default path, hence not done with it.
- **The stripe floor.** 6 dispatches and 6 barriers per plane stand between the
  32 MB-ring ceiling (+29%) and the shipped +18.5%; a column-direction stripe
  would fit 2 stripes at 1080p (72 MB ring) if the reindexing is worth ~2-3%.
  The budget now follows the part's cache (see Historical), so a device with a
  different last level trades stripes for it without a rebuild.
- `pad`/`col2im` are 32x8 (256 invocations, one of the plugin's largest
  workgroups), which Vulkan 1.4 guarantees: `maxComputeWorkGroupInvocations` is
  256 for a 1.4 device, the 128 in core Vulkan's limit table included. Neither
  kernel uses a subgroup operation, so they no longer request wave32. The real
  1.4 gap is the 16 KiB workgroup-memory floor, and these two use none.

### Do not retry

- **One stripe over the whole plane.** 11 dispatches become 3, but one stripe
  needs the whole 63 MiB block plane at 1080p and spills; measured **-21%**
  on an RTX 5060 (149.7 vs 189.8 fps). The 32 MiB ring keeps the handoff in L2.
- **Output staging** on an RTX 5060: 0.93x; `col2im`'s stores are already
  coalesced, so the bulk copy is pure added work.
- **Per-buffer barriers.** A correct narrowing on an RTX 5060 measured 1.005x
  (428.5 vs 430.8 fps); the +9.8% no-barrier ablation removed the dependency,
  not the fence, so 0.5% does not pay for the surface.
- **A bandwidth rewrite of the pad kernel.** On an RTX 5060 the pad's in-place
  source read was the cost, not its index math: a second identical full dispatch
  measured 32 us against the first interval's 3.2 ms, and a filter-owned buffer
  took the same kernel to 33 us.
- **`L2_TARGET=64 MiB` on a 32 MiB part.** On an RTX 5060 16 MiB ≈ 32 MiB and
  64 MiB measured **-12.1%**; the 32 MiB floor is the default.
- **Per-frame allocation zero-fill.** `createGPUBuffer` suballocates same-size
  requests from a free list; the 1941 us 1x1 dispatch on an RTX 5060 was the
  submission's first interval, not an allocation.
- **A fixed per-dispatch cost.** On an RTX 5060 Box (0.25 ms/frame, 6
  dispatches) bounds any such constant at <=42 us; the col2im ablation also
  deleted ~155 MB of traffic, so dispatch count is secondary.
- **An LLC table row for the RTX 5060 (GB206).** Its L2 is 32 MiB, the same as
  the floor, so the missing row already resolves to the right budget.
- **Half arithmetic in the fused kernel.** 5.6% slower and less accurate, for
  the VALU/VOPD mechanism in Performance; half pays only as a storage width.
- **In-filter download alternatives.** A second *compute-family* queue for the
  copy (neutral: same engine), the core's host-visible direct-read path with
  streaming loads (fast at 1080p, collapses past ~8 MB), host-cached plane
  memory (much worse), and size-gated streaming (helps DFTTest, does not
  generalize) — all measured and rejected. The fix was the SDMA opt-in.

## Debug env vars

- `VSFEEL_DFTTEST_GPUTRACE=<frame>` — one-shot warm GPU timings for that frame
  (`pad`, then the *first stripe's* `fused`/`col2im`); the `total` covers pad +
  first stripe only. Defaults to frame 100 and requires the queue family to
  report timestamp bits.
- `VSFEEL_DFTTEST_TIMING=1` — per-frame host stage averages
  (`acquire`/`record`/`submit`).
- `VSFEEL_DFT_STAGE=1|0` — stage the temporal source planes, or read them in
  place (default: the device row; `VSFEEL_STAGE` sets it for every filter).
- `VSFEEL_DFT_STAGECACHE=1|0` — take (`1`) or refuse (`0`) the persistent
  staged-source ring; `0` is the per-frame copies the ring replaced.
- `VSFEEL_DFTTEST_TRACE=1` — one line per submitted frame, plus the ring/stripe
  plan of every processed plane at creation.
- `VSFEEL_DFTTEST_L2_TARGET=<bytes>` — override the stripe ring's byte budget
  (default: the part's cache size capped at 64 MiB and floored at 32 MiB); the
  plan line prints the derivation and the ring/stripe count.
- `VSFEEL_DFTTEST_VRAM=1` — per-in-flight-frame scratch banner.
- `VSFEEL_DFTTEST_SGSIZE=N`, `VSFEEL_DFTTEST_SGSIZE_INVALID` — force (or
  deliberately break) the requested subgroup size; both bypass the multiple-of-16
  requirement above on purpose, and an unsupported size is still rejected when the
  pipeline is created.
- `RADV_DEBUG=asm`, `RADV_DEBUG=shaderstats` — ACO ISA and VGPR/LDS/occupancy.
