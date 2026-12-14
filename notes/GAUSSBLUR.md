# GaussBlur — notes

Status: **shipped on the R80 GPU API.** Verified against `src/filters/gaussblur/gaussblur.{cpp,comp}`
and `tools/benchmark.py`. Target GPU: RX 7900 XTX (RDNA3, gfx1100), RADV, ReBAR.

Design (current):
- `clip:vnode:gpu` in, `ffGPUOutput` out: the core owns every transfer
  (`std.GPUUpload`/`GPUDownload`); the filter owns its pipelines, one constant
  weights buffer and one exec pool — no per-stream staging, fences, queues or
  queue cap. The source plane is read in place, or from a per-frame private
  device-local copy on the parts whose profile asks for it (NVIDIA, except
  Turing).
- Three io variants — u16, f16, f32 — selected by the input format (half is
  `stFloat` + 16 bits). Half is a storage width, not a precision: the f16 path
  runs the f32 arithmetic, matches vszipcl's f16 output bit-exactly on the fused
  path (one half step on the two-pass path) and sits within one half ulp of the
  f32 one.
- Two code paths, three kernels: fused small (radius ≤ the profile's crossover,
  3 or 2 on Turing) and two-pass vertical/horizontal (larger). The split is the
  measured crossover, not a guess: radius 3 (sigma 1.2) is 17% faster fused and
  radius 4 (sigma 1.4) 15% slower, and every larger radius is further behind
  (sigma 5 was 6.2x). Each pass carries its own workgroup shape and outputs per
  thread: the vertical pass is 32x4 with 16 outputs per thread (a warp then
  reads one row of 32 consecutive elements, one full cache line, and its
  strided row loads amortize over 16 outputs), the fused path is 64x2 with
  `VRT=3` (a warp covers half a row, so the ±RAD halo is 1.09x the tile at
  radius 3 instead of 1.19x, and both its LDS accesses are conflict-free), and
  the horizontal pass is 16x8 with 8 output columns per thread (a warp spanning
  two rows, where a wider per-lane stride splits each load across more lines).
  That pass' output is one 16-byte group per lane (uvec4 for u16/f16, two vec4
  for f32) instead of 8 element stores at an 8-element lane stride. On NVIDIA
  the horizontal pass also stages its input span in LDS (skewed, 1-way banks,
  `VSFEEL_GAUSS_HORIZ_LDS`); the output copy is taken only where a store is
  scattered (see Performance).
- Per-plane float scratch is one transient `createGPUBuffer` per frame (record
  stage: 10 µs/frame with it).
- `WIDTH/HEIGHT/STRIDE/KLEN/RAD` plus the horizontal LDS switch, tile size and
  vector-store switch are specialization constants read off a probe frame at
  creation; five push-descriptor bindings (`wt`, `src`, `dst`, `tmp`, `dst`
  16-byte view), only `tmp_elem`/`wt_base` push constants carry values.
- Unprocessed planes ride along via `newVideoFrame2`; `num_streams` and
  `device_id` are registered no-ops (never read).
- Runs need `RADV_EXPERIMENTAL=transfer_queue`, which `tools/benchmark.py`
  forces (mechanism: `notes/BILATERAL.md`).

Scoreboard — jpbd 1080p GRAY16, sigma=16 (95 taps, two-pass), pre-wall-clock
5000-frame runs (`--frames` was removed; ratios only), 3 repeats, same-session
medians through `tools/benchmark.py`.

The other arm, the fused path at the filter's default (`--gaussblur-args
"sigma=0.5"`, 1080p u16, 5 s, medians of 3): **vsfeel 41 164.7 fps vs vszipcl
2 250.8 (18.29x)**. The two-pass path at sigma 2-5 now runs 30-32k fps where the
old threshold put those sigmas on the fused path: 18 355 fps at sigma 2 and
5 146 at sigma 5 (same-session A/B, ABBA, n=12).

| mode | vsfeel | vszipcl | ratio |
|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 2973.4 | 1579.7 | 1.88x |
| `--download` (resident GPU input) | 3978.4 | 1647.5 | 2.42x |
| default (resident GPU input, no download) | 19990.7 | 1613.6 | 12.39x |

`README.md`'s table is a different session; the ~5% spread between the two is
session noise, not a regression.

The first two rows carry transfers: row 1 uploads the CPU cache per frame and
downloads the output, row 2 removes the input upload and still downloads; the
filter runs at ~50 µs/frame in all three. Repeat sessions land within ~2–4%.

Half input against its f32 twin (`--format f16` vs `--format f32`), same clip,
sigma, frames and repeats (3-repeat medians, one session):

| mode | vsfeel f16 | vsfeel f32 | vszipcl f16 | ratio |
|---|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 3001.7 | 1517.9 | 1587.8 | 1.89x |
| `--download` (resident GPU input) | 3978.8 | 1962.1 | 1640.9 | 2.43x |
| default (resident GPU input, no download) | 19497.3 | 17535.2 | 1630.5 | 11.96x |

- The f16 chain rows are ~2x their f32 twins because those modes move the
  frames; compute-only the gap is +11%, the half-width loads of the two-pass
  kernels (mechanism under Performance).
- vszipcu is CUDA and NVIDIA-only, so vszipcl is the reference on this AMD box.
- Bench: `MANGOHUD=0 uv run tools/benchmark.py --filter gaussblur
  [--gaussblur-args "sigma=X"] [--format u16|f16|f32] [--cpu-cache]
  [--download] [--scale N] vsfeel vszipcl`.

## Implementation

`src/filters/gaussblur/gaussblur.cpp` + `src/filters/gaussblur/gaussblur.comp`.

- Frame path (`gauss_gpu_frame`): take the source, make the output frame
  (`newGPUVideoFrame` when every plane is processed, `newVideoFrame2` sharing
  unprocessed ones), acquire one exec context, allocate the two-pass scratch
  when needed, record one dispatch per processed plane (large path: vertical →
  `gpu_barrier` → horizontal), declare `gpuExecReadsFrame`/`WritesPlane`,
  submit. `getGPUPlane` binds the core's own plane buffers — the filter moves
  no bytes itself.
- Creation: per-plane config keys deduped for identical planes (pipelines,
  grids, `wt_base` shared) — but the **scratch region is deliberately not
  shared**: identical planes' dispatches are unordered inside one command
  buffer, so a shared region would race (WAR between the reused plane's
  horizontal pass and this plane's vertical pass). Weights: all kernels
  concatenated in one host-visible/coherent, device-local-preferred buffer,
  one memcpy + `_mm_sfence()` (may land in the write-combined VRAM BAR).
- Each kernel's `GpuWorkgroup` is set at its `gpu_create_pipeline` call, so the
  passes can differ; `uv run python tools/shader_limits.py` prints the table
  (64x2 fused, 32x4 vertical, 16x8 horizontal, 128 invocations each).
- Scratch is ~7.9 MiB transient per in-flight frame at 1080p GRAY16 sigma=16;
  `gpu_frame_buffer` retires it with the submission.
- The fused small path covers `radius <= 3` and declares
  `vblur[VRT*BLK_Y][BLK_X + 2*RAD]` — 1 680 B at the widest radius, far under
  the 16 KiB of workgroup memory Vulkan guarantees, so no device limit can
  reject it (`gaussblur.cpp` static_asserts that bound). `BLK_X`/`BLK_Y`/`VRT`
  are single CMake values shared by the shader's `-D` values and the host launch
  and tile math.
  Wider kernels take the two-pass vertical + horizontal path, which declares no
  shared memory.
- int32 guards on the plane's last element and the scratch end (same 32-bit
  addressing bound as Bilateral).
- The two-pass rolling window runs in three phases per output — ramp-up
  (`j <= k` live), steady (all R live), ramp-down (`j > t` live) — each a
  fixed-bound unrolled loop, so the zero-weight padding taps are never emitted
  and no tap carries a select; `accum()` remains only for a window shorter than
  R (the LDS-limited fallback that can route a small radius to the two-pass
  path). Both the interior and the mirror loop use it. Numbers under
  Performance.
- 9 SPIR-V variants (gauss/vert/horiz × u16/f16/f32), selected by the input
  format. The half variants declare `float16_t` storage, which needs only
  `storageBuffer16BitAccess` (the core's baseline): the widening/narrowing is an
  `OpFConvert`, so no `shaderFloat16` query and no arithmetic capability. `tmp`
  and the weights stay f32 at every depth.
- What the port deleted: `GaussBlurResource`/`FramePool`, per-stream staging +
  VRAM src/dst buffers, the pre-recorded command buffer and its H2D/D2H
  copies, descriptor pool/sets, per-stream command pools/fences/queues,
  `retire_instance`, the host `copy_plane_out`/`copy_plane_read` loop and its
  flush/invalidate ranges, and the HD/KD/QUEUES/GPU_BENCH knobs: 1443 → 834
  lines.

### Reference structure (READ-ONLY; vszipcu is CUDA/NVIDIA-only)

- **vszipcu (CUDA):** device-local `d_src`/`d_dst` + float `d_tmp`; per plane
  async `memcpyHtoD` (copy stream) → kernels → async `memcpyDtoH`, then sync
  both.
- **vszipcl:** same shape with OpenCL pinned staging + `clFinish` per frame.
  Its f16 io is `vload_half`/`vstore_half_rte` around the same f32 math (its
  `tests/test_f16_parity.py` grades that at ~2 half ulps of its f32 path);
  vsfeel's half variant takes the same split and is bit-exact against it.

## Performance

- **The two-pass passes are issue-bound, not byte-bound.** 95 taps over two
  passes is ~394 M FMAs per 1080p frame (~14 µs at peak), so FMA *rate* is not
  the limit and neither is DRAM: what is, is the number of instructions each tap
  issues (a load, a weight insert, the window shift, the fma, and — before this
  round — a compare plus a select). Deleting two of those per tap doubled the
  kernel (next bullets) while halving the element size never did. The vertical
  pass' strided row loads are still the reason its block is 32x4: a warp load
  spans two half-used cache lines.
- **The rolling window's zero-weight skip was the kernel's real cost.**
  `accum()` guarded the padding taps (a weight index outside [0, KLEN)) with a
  compare + select per tap; in the vertical pass' 32x4 body the selects
  outnumber the fmas (105 vs 48 in the ACO dump). The shipped form keeps the
  exact skip but emits it *structurally*: the window is split into a ramp-up
  (`j <= k` live), a steady phase (every j live, one fma per tap) and a
  ramp-down (`j > t` live), each a fixed-bound unrolled loop, so the padding
  taps are never emitted and no tap carries a test. `accum()` survives only
  where the window is shorter than R. The three phases must be written as
  fixed-bound loops: a variable-bound `for (j = 0; j <= k; ++j)` measured
  10.5k fps against 13.4k for the same arithmetic (the compiler will not unroll
  it).
- **The mirror path mattered more than the interior one.** At radius 47 the
  border rows are ~10% of the work, but they took the per-tap mirror *and* the
  select; giving them the same three-phase window is what turned the interior's
  +33% into +94%. Same-session ABBA A/B against the previous build, jpbd 1080p
  sigma=16, 5000 frames, default (resident GPU input, no download), 3 rounds of
  3 repeats per arm: u16 9829 → 20039 fps, f32 9479 → 17569, f16 10048 → 19477
  (2.04x, 1.85x, 1.94x). Probe, f16: vertical 57.9 → 25.6 µs, horizontal 48.8 →
  25.0 µs. The fused path (radius ≤ 32, no rolling window, so no padding taps)
  is unchanged at 18.7k fps, and larger radii gain less as the mirror region
  grows (radius 119 leaves 122 of 360 rows interior): f16 sigma=40 2674 → 3646,
  sigma=80 1296 → 1799 fps.
- **Half storage pays only where a lane issues a half-width load.** The f16
  path is +11% over f32 compute-only (banner), which is the vertical pass'
  strided rows returning 2 bytes per lane instead of 4 for the same 32 lines;
  the horizontal pass reads full sectors either way and the fused path is a tie
  at sigma=2 (18.7k fps). Staging `tmp` in half applies the same rule to the
  intermediate and lost 25% end to end when it was measured (pre-three-phase
  kernel; the mechanism is structural): a scalar half load still costs a load
  slot and returns 2 bytes of a sector, and every access adds an `OpFConvert`.
- **Half arithmetic is not the win it looks like.** A prototype that did the
  accumulation, the weights and the scratch in half (packed f16x2 would be the
  point) measured *slower* than the storage-only path and 1-10 half ulps off the
  f32 result; ACO lowers this code shape to scalar `v_fma_f16`, never
  `v_pk_fma_f16`, so the FMA rate does not move while the half loads cost more
  than they save. Do not retry without a code shape that actually packs.
- **The f16 path sits within one half ulp of vszipcl, not on it.** The half ->
  float widening contracts into a mixed-precision fma, so an f16 kernel's f32
  sums can differ from the reference's in the last bits and the half store
  surfaces that as one ulp: measured 9 of the 69 f16 reference cases, each at
  exactly 4.88e-4 and none larger. The f32 and u16 paths stay bit-exact, and the
  non-finite footprint stays exact at every depth.
- **Per-pass block shape and outputs per thread**, worth +9.4% to +9.7% across
  three same-session A/Bs (shipped build 8949.8 → 9808.0 fps; 1080p sigma=16,
  5000 frames, default (resident GPU input, no download), 6 interleaved
  2-repeat runs per arm, spreads ≤ 2.7%). What lost, and why:
  - vertical pass at 16x8: a warp spans two rows, splitting every load across
    two half-used cache lines (~115 → 90 µs in the probe's stage split).
  - horizontal pass at 32x4 (83 → 106 µs) and at 16 outputs per thread
    (99 → 197 µs): it reads along the row it writes, so a wider per-lane stride
    spreads the warp's loads over more lines.
  - 32 outputs per thread for the vertical pass (~230 vs ~202 µs total) and 2
    or 4 for the horizontal (no better than 8): register pressure and the extra
    loads per output cancel the amortization.
- **The probe's absolute stage times are inflated.** `VSFEEL_GAUSS_GPUTRACE`
  stamps inside the recorded command buffer and drains the traced frame, but a
  deep pipeline still interleaves the other in-flight frames into a traced
  frame's span, so its numbers sit above the throughput the same binary reaches
  (~166 µs spanned vs 101 µs/frame). Use it for attribution within one run and
  the benchmark for a verdict.
- **The output copy only pays where the stores are scattered.** A core plane
  sits in a large-BAR heap here, so a store into it is a per-sector write over
  PCIe: 8 element stores at an 8-element lane stride leave most of each sector
  half-filled, which is the 9x that put the copy there. Stride-1 columns (the
  fused path) and 16-byte groups (the horizontal pass) fill whole sectors, so
  the plane costs what a private buffer costs and the copy is only a second pass
  over it. The copy is therefore taken only for a scattered store, and an
  explicit `VSFEEL_GAUSS_OSTAGE=1` still forces it. With the copy on in both
  arms the wide store is +1.4% (f32) and a tie (u16); the removed copy is the
  win (Historical). On an RX 7900 XTX the store shape alone is neutral (u16
  -0.0%, f32 +0.3%, 1080p sigma=56), and output staging already defaults off
  there.
- **Half's 16-byte store is NVIDIA-only.** `packHalf2x16` is specified to round
  to nearest even, but RADV lowers it to `v_cvt_pkrtz_f16_f32` (toward zero):
  measured against the scalar `OpFConvert` store it moves f16 output down by one
  half step on about a sixth of the samples (613- and 630-px widths). So the
  half horizontal pass keeps element stores off NVIDIA, where the two lowerings
  agree bit for bit. u16's packed store is the scalar expression and f32's is
  exact, so both take the vector form on every vendor.

## Historical

- **2026-12-08 — Turing's row is measured: crossover 2, and no output copy.**
  2080 Ti (TU102, 1080p u16, 3 s ABBA x3, each path forced with
  `VSFEEL_GAUSS_THRESHOLD`): fused won by 22.1% at sigma 0.5 and 11.2% at 1.0,
  and lost 9.8% at sigma 1.2 (radius 3), so the Turing profile carries 2 and
  sigma 1.2 stops taking the fused path there; the AMD baseline's 3 (radius 3
  +17%) is unchanged. The values live in `src/core/vsfeel_devices.h`. The fused path was
  also graded against a forced copy there (`VSFEEL_GAUSS_OSTAGE=1` vs 0, sigma
  1.0, same session): direct won by 27.0% (14 346.8 vs 18 216.8 fps, per-run
  spread ≤2.6%), so `ostage=false` is right for this part and no per-filter
  `gauss_ostage` gate earns its place.
- **2026-11-29 — coalesced output stores let the copy go (+25.1% u16, RTX 5060).**
  With output staging forced on in both arms the horizontal pass' new 16-byte
  groups were +1.4% (f32, 1080p sigma=56) and a u16 tie, but with the copy
  skipped the same build measured u16 1380.1 -> 1726.1 fps, f16 1364.5 ->
  1749.0, f32 914.4 -> 1042.7 (1080p sigma=56, default args, ABBA n=12, 5 s
  window, same-session medians), and the fused path +5.3% (sigma=0.5) to +13.5%
  (sigma=1.2). The copy is 19.2% of the frame when forced (u16, staged 1387.8 vs
  direct 1717.2 fps). On an RX 7900 XTX, where output staging was already off,
  the store shape alone is neutral (u16 0.0%, f32 +0.3%); f16 stays scalar there
  because RADV rounds `OpPackHalf2x16` toward zero (Performance). f16 output is
  byte-identical on the RTX 5060 and on RADV with the gate.

- **2026-11-17 — the staging copies are BAR-aperture bound.** On the RTX 5060
  `GPUTRACE` attributed ~178 us to the input copy and ~225 us to the publish
  copy (u16, 4.15 MB); f32 doubled both exactly. That is a platform tax, not a
  kernel cost, so these numbers do not transfer to the RX 7900 XTX.
- **2026-11-16 — the horizontal pass was the frame: a tiled read and a staged
  write (+10% then +76%, 1080p16).** `GPUTRACE` split sigma=16 into vertical
  48.6 us / horizontal 758.4 us. The horizontal gives each thread 8 consecutive
  columns, so a warp's tap load spans 32 sectors to use 4; staging each block's
  input span in LDS (skewed layout) took the pass to 646 us. The remaining cost
  was the store side: writing the same values into a filter-owned buffer
  measured 72 us, so the kernel now writes a staged plane and publishes it with
  one `vkCmdCopyBuffer2`. Frame 981 -> 302 us; **961 -> 1930 fps** (ABBA n=12).
  `VSFEEL_GAUSS_HORIZ_LDS=0` and `VSFEEL_GAUSS_OSTAGE=0` restore each half; both
  are NVIDIA-only by default because the tile lost 7-8% and the copy 22.8% on
  an RX 7900 XTX.
- **2026-11-16 — the input plane is staged per frame (+65%, 1080p16).** Both
  passes read the source plane in place, the same read of a private copy measured
  several times faster on an RTX 5060 (mechanism unnamed), so the reads, not the
  taps, were the cost. One `vkCmdCopyBuffer2` per plane per frame into
  filter-owned device-local memory (one COPY->COMPUTE barrier) fixed it:
  same-session ABBA, `--repeat 3`, n=12, `--filter gaussblur`: **582.9 -> 959.5
  fps**, vszipcl 858.1 in the same session (the reference is unaffected by the
  switch: 852.4 vs 858.1). The copy costs 13.8% on the RX 7900 XTX, so staging is
  NVIDIA-only by default (see `notes/BILATERAL.md`). `VSFEEL_GAUSS_STAGE=0`
  restores the in-place read.
- **2026-11-10 — the path threshold was 8x too high, and the fused block was
  7-25% short.** The threshold (32) had never been measured at the value it
  governed. A same-session A/B per sigma, forcing each path with a new
  `VSFEEL_GAUSS_THRESHOLD`, puts the crossover between **radius 3 and 4**:
  fused wins by 42% at sigma 0.5, 31% at 1.0 and 17% at 1.2 (radius 1/2/3), and
  loses by 15% at 1.4 and 1.6 (radius 4), 33% at 2.0 (radius 5) and **6.2x at
  5.0** (radius 15: 5 171 vs 32 247 fps), so every sigma above ~1.33 was on the
  slower path. End to end against the previous binary (ABBA, n=12, 3 s, 1080p
  u16): sigma 0.5 37 895 -> 40 873 (+7.9%), 1.2 26 341 -> 31 896 (+21.1%), 1.4
  21 845 -> 30 963 (+41.7%), 2.0 18 355 -> 30 499 (+66.2%), 5.0 5 146 -> 32 320
  (**+528.1%**), 20 unchanged (two-pass both). The fused block went 16x8 ->
  **64x2** (a warp covers half a row, halo 1.19x -> 1.09x at the threshold):
  +7.4% at sigma 0.5, +13.4% at 1.0, +21.9% at 1.2, +24.8% at 2.0 on the
  forced-fused A/B; 32x4 was measured and is noise (+0.4% to +1.0%), so the
  report's predicted 33%/50% arithmetic cut does not exist -- the fused cost is
  global traffic, not arithmetic or LDS conflicts.

Historical A/Bs below quote the pre-wall-clock `--frames` harness; the option
is gone, so only their ratios transfer.

- **The u16 variants were invalid Vulkan** (build/correctness only, no perf
  change). SPIR-V 1.0 emits `buffer` blocks as Uniform + BufferBlock, so a
  16-bit element needs `uniformAndStorageBuffer16BitAccess` — a feature the
  core's device baseline does not enable — and the validation layer flagged it.
  The u16 variants (all three entries) built with
  `--target-env=vulkan1.1` then (superseded: every variant now builds with
  `vulkan1.4`), which emits the StorageBuffer class covered by the baseline's
  `storageBuffer16BitAccess`; bit-exact vs vszipcl, f32 SPIR-V unchanged.
- **The fused path's 48 KiB tile cap was dead.** The widest small-path tile is
  1 680 B (7 680 B while the threshold was 32), so `min(48 KiB, device LDS)` was
  always decided by the device; the cap is gone and the static_assert keeps the
  tile under the guaranteed 16 KiB. No perf change.
- **An over-wide plane is refused, not truncated.** Both passes tile by
  (ID.x, ID.y), so the old clamped grids left everything past
  `maxComputeWorkGroupCount[0]` (1 048 560 px at BLK_X=16 on a 65 535-group
  device) unwritten. Creation now errors naming the failing pass and the limits.
- **The fused path at radius 47 is 7x the two-pass time** (probe, serialized:
  1 430 vs ~200 µs at 1080p sigma=16), so `LARGE_THRESHOLD` stays at 32. Its
  shared tile carries a ±RAD column halo, so the vertical phase covers
  `(BLK_X + 2*RAD)/BLK_X` = 6.9x the columns at that radius.

- **2026-12-08 — an undecorated half conversion is driver-defined, and
  NVIDIA truncates it.** Every f16 comparison missed by one half step on a
  2080 Ti (1 half ulp on ~50% of samples, all of them low) while the f32 arms
  were bit-identical, and the store's `OpFConvert` was the only difference.
  NVIDIA lowers it toward zero and RADV to nearest even, so the rounding is now
  declared instead of assumed: `tools/spirv_rte_half.py` stamps
  `OpExecutionMode RoundingModeRTE 16` on every module that narrows to half
  (the decoration is only legal on an `OpStore` object, which packed stores are
  not). It is valid only on a device that reports `shaderRoundingModeRTEFloat16`;
  every target part does. No shader arithmetic changes.

### 2026-10-12 — per-pass block shapes and outputs per thread

The vertical pass moved to 32x4 with 16 outputs per thread and the horizontal
stayed 16x8 with 8, each pass now carrying its own block and width. Same-session
A/B against the previous shape (banner config, default: resident GPU input, no
download): 8883.8 → 9716.7, 8951.1 → 9815.7 and 8949.8 → 9808.0 fps across
three runs of the pair, 6 interleaved 2-repeat runs each, spreads ≤ 2.7%.
Correctness unchanged: 72 tests, bit-exact against vszipcl.

### 2026-09-22 — R80 GPU API port

Everything the port deleted is listed under Implementation; correctness held
bit-exact against vszipcl on the whole existing sweep (58 tests) with no kernel
change. Its perf figures were taken against the pre-fix benchmark harness and
are void; the banner table replaces them.

Pre-R80 rounds, superseded by the port but kept for their mechanisms:

- **First structure (deleted before the port):** GTT staging only, kernels
  reading/writing sysmem over PCIe, 16-bit writes via dword `atomicOr` RMW with
  a per-frame `vkCmdFillBuffer` pre-clear, fully synchronous per frame, all 4
  compute queues at ns=4.
- **VRAM rework:** device-local `src`/`dst`/`tmp` + one H2D and one D2H
  `vkCmdCopyBuffer`. The port then deleted these copies too.
- **CPU reads from the VRAM BAR are ~1.3 GB/s NT / 0.1 GB/s memcpy** (64 MiB
  probe, memoryType 3) → mapped-VRAM staging is dead for the read path. Durable
  memory fact, independent of this filter.
- **Plain memcpy into the mapped VRAM window beats NT stores on upload**:
  22.5 vs 11 GB/s in the probe — the *opposite* of the EEDI3/NNEDI3 upload
  verdict. The path is buffer- and shape-dependent; re-measure rather than
  inherit.
- **`rocprofv3` does not see RADV/Vulkan work** — kernel times must come from
  in-command-buffer timestamps or fps.
- **Default `num_streams` 1 → 4**: the shipped default was the "cannot
  overlap" case; the knee was at 4. Superseded: in-flight depth is the core's
  exec ring now, the argument is registered and ignored.
- Validation hardening (correctness-only, no perf change): upload
  flush/download invalidate ranges through the shared `mapped_range` helper,
  unconditional `_mm_sfence()` before submit for the NT-staged upload, creation
  errors torn down by `~GaussData` via `FramePool::emplace()`, frame-path
  `set_error` frees `dst`. All but the sfence were deleted with the port.
- **Non-finite samples no longer spread past the kernel window.** The two-pass
  rolling window pads out-of-kernel taps with `wreg[j] == 0.0f`; that is an
  exact no-op only for finite operands, because `fma(NaN, 0, s)` is NaN. The
  poison is thread-aligned (up to `R-1` extra rows/cols) but ACO sometimes folds
  `fma(v, 0, s)` to `s`, so it showed up as a rectangle instead of a square and
  only in some pipelines. Each accumulation now skips zero-weight taps
  (`accum()`), matching vszipcl's per-index skip bit-for-bit; the unreachable
  `k + 1 < taps` else arms went with it (KLEN is always odd, so `taps` is even).
  Grid counts (`width + BLK_X - 1` and friends) are now computed in `int64_t`,
  so a near-`INT32_MAX` plane cannot wrap one before the quotient widens. No
  perf change: VGPR 48 / 32 subgroups/SIMD / 0 spills both ways.

## Open work

- **The f32 vector store still half-fills sectors.** Two `vec4` at a 32-byte
  lane stride put 16 bytes of one store and 16 of the next in each 32-byte
  sector, while u16/f16 fill a whole sector per lane: that gap is what is left
  of the f32-vs-u16 win (14.0% vs 25.1%, RTX 5060, Historical). A skewed LDS
  transpose that lets a warp store fully contiguous floats is the untried fix.
- **A packed dword load is the remaining f16 compute win.** A half load returns
  2 bytes per lane for a full load slot, so two halves per instruction would
  halve both the issue count and the L1 traffic. The horizontal pass' rolling
  window reads consecutive elements and packs cleanly once the window start's
  parity is known (start = `tmp_base + y*STRIDE + x0 - RAD`, and `RAD` is a spec
  constant, so an odd start needs one scalar tap first). The vertical pass would
  need two output columns per thread and an even `STRIDE`.
- **Sweep the two-pass shapes across sigma ∈ {4, 40, 80}** — that choice was
  swept at radius 47 only, so the vertical/horizontal blocks and `R` might have a
  different winner at radius 120/240. The fused path is done: 64x2 beats 16x8 by
  7-25% and 32x4 is noise, and `VRT=3` is still unswept. The f16 variants
  inherit those shapes unexamined.
- **The fused path's LDS weight staging is moot** (it was priced as worth it at
  KLEN 33-65): the crossover puts every radius above 3 (2 on Turing) on the
  two-pass path, so the fused kernel never sees more than 9 taps.
- **The crossover is measured on two parts only** (3 on the RX 7900 XTX, 2 on
  TU102); every other row carries 3, which is the AMD measurement, not a value
  those parts reported. A cheap sweep of sigma 1.0-1.4 on a third family would
  tell whether 3 is right for it.
- The two-pass path still re-reads its 8.3 MB float intermediate ~13x. Staging
  the horizontal pass' taps in shared memory is the untried structural cut
  (radius-sized tiles, so it needs a bounded variant plus a fallback); the
  first step is to price its LDS traffic against the current L1 hits.
- If a kernel-vs-copy split is ever needed again, `VSFEEL_GAUSS_GPUTRACE` is in
  the dfttest/nlmeans form; its caveat is under Performance.

### Do not retry

- **A two-column vertical pass (`VERT_PAIR`).** The vertical pass is only ~49 µs
  of a ~471 µs frame on an RTX 5060 (GPUTRACE), and repeated runs put the
  end-to-end delta at +0.5%, -1.0% and +0.5%: it overlaps other work and never
  reaches the wall clock. Do not retry without a profile showing the pass as a
  larger share.
- **A half `tmp`** (25% slower end to end, mechanism under Performance) — the
  f32 scratch is both faster and bit-exact.
- **Half arithmetic** (mechanism under Performance): ACO emits scalar
  `v_fma_f16` for this code shape and the tighter storage costs more than the
  arithmetic saves, for 1-10 ulps of accuracy.
- **A branch inside the rolling loop** for the padding taps. Guarding the two
  FMA batches with `if (k >= R - 1 && k < KLEN)` instead of splitting the loop
  measured 6671 fps against 19477 for the three-phase form (f16, 1080p
  sigma=16, compute only): the conditional blocks keep the scheduler from
  pipelining the loads.
- `VSFEEL_GAUSS_GPU_BENCH` (it idled the device from a frame callback without
  the other streams' queue locks) was deleted — do not resurrect it.
- Do not re-introduce a host transfer path to win the CPU-sink row — that
  is exactly what the port deletes, and it is what loses the resident chain
  (pre-R80: 1408 resident fps vs 2239).
- **The fused path at sigma=16.** 0.55x on an RTX 5060 against the split path:
  the fused halo grows with radius, and the threshold rule below covers it.
- Do not raise the crossover above the measured 4. The fused path's halo
  grows as `(64+2R)/64` and its global traffic with it: radius 4 is 15% slower
  than two-pass, radius 5 33%, radius 15 6.2x, and radius 47 7x (Historical).
  The old 32 was never measured at the switch.

## Debug env vars

- `VSFEEL_GAUSS_TIMING=1` — per-frame host stage `[gauss-timing]` averages
  (acquire/record/submit/total) at instance destruction. The stages are summed
  over concurrently recorded frames, so with the GPU saturated the total can
  exceed the frame time and `acquire` dominates; read it as the host/GPU split,
  not as an absolute per-frame cost. Record+submit is ~23 µs per call.
- `VSFEEL_GAUSS_STAGE=1|0` — stage the source plane per frame, or read it in
  place (default: the matched profile; `VSFEEL_STAGE` sets it for every filter).
- `VSFEEL_GAUSS_OSTAGE=1|0` — force the output through a private copy (`1`), or
  never take it (`0`). Default: NVIDIA, and then only where a store is scattered
  (the fused path and the 16-byte-group horizontal store write the plane
  directly).
- `VSFEEL_GAUSS_HORIZ_LDS=1|0` — tile the horizontal pass' input span in LDS,
  or use the untiled kernel (default: NVIDIA, where the tile fits).
- `VSFEEL_GAUSS_GPUTRACE=<first frame>` and `VSFEEL_GAUSS_GPUTRACE_RANGE=<n>`
  (default 100/40) — in-command-buffer GPU timestamps: per-plane per-dispatch
  p25/median/p75 over the traced window, printed at destruction. The window
  starts at the first traced frame (default 100, no skipped frames); `=0` turns
  the probe off, so frame 0 cannot be selected. The median is what to quote;
  gated on the queue family's timestamp bits.
- `VSFEEL_GAUSS_THRESHOLD=<radius>` — overrides the profile's crossover (3, or
  2 on Turing) for a sweep, clamped to 0..64; `=0` forces the two-pass path
  everywhere and `=64` the fused one. The fused tile is checked against the
  device's workgroup memory, so a value that cannot fit fails at creation.
- `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` — the shared error trace and trail
  (`acquire`/`record`/`submit` marks are recorded in the frame path).
