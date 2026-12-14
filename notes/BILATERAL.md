# Bilateral — notes

Status: **shipped on the R80 GPU API.** `clip`/`ref` are `vnode:gpu` and the
output carries `ffGPUOutput`, so the core's `GPUUpload`/`GPUDownload` cross the
bus and the filter owns only its pipelines and one exec pool. The output frame
is the core's own GPU plane and is written in place; only a tier whose stores
are not coalesced (the one-column and plain kernels, or a pair that cannot
align) publishes through a per-frame private copy, and only where the vendor
default asks for one (NVIDIA, `gpu_out_stage_*`). The source and guide are read
in place, or from a per-frame private device-local copy on NVIDIA
(`gpu_stage_plane`, see Historical). The old per-stream staging buffers, VRAM
src/dst buffers, queue cap and fence are gone.

Design (current):
- Three kernel tiers per plane, chosen at creation: the two-column
  `bilateral_shared.comp` (`-DCOLS2`, the default), its one-column form
  (`bilateral_shared_*_x1`) and `bilateral_plain.comp`. The two-column kernel
  runs two adjacent output columns per thread off one tile read per tap: their
  windows overlap in 2R of 2R+1 columns, so the LDS reads halve. It is worth
  ~16% over the one-column shared kernel. A plane only drops a tier when its
  own tile does not fit the device's LDS (28672 B vs 20480 B at R=24/32x16),
  and the shared tier first searches the block shape down to 4x8. The border
  mode follows the reference rather than the tier: a plane vszipcl filters
  shared runs the clamped kernel, and one it filters plain runs the
  `-DCLIP_BORDERS` build, whose border groups gather the reference's clipped
  window per pixel (the interiors already agree, and the predicate is
  workgroup-uniform so the barrier stays uniform). That is worth 2.1x at
  R=50-52, where the reference's budget had dragged every pixel onto the plain
  gather. `use_shared_memory=0` still selects the plain kernel.
- Three io variants — u16, f16, f32 — selected by the input format (half is
  `stFloat` + 16 bits). A half element is a storage width, not a precision: the
  f16 path runs the f32 tile and arithmetic, widens exactly on load and
  narrows once on store (OpFConvert, round to nearest even), so its output is
  the f32 output rounded once and within one half step of vszipcl's f16 output.
- Three whole-buffer bindings per dispatch (src, dst, guide); without a guide the
  source stands in on binding 2 and `HAS_REF=0` means the shader never reads it.
- Guide (`ref`): optional; same format, dimensions and frame count as `clip`.
  It may be CPU- or GPU-resident (only the transport differs), and it is read
  in place (or from the per-frame copy), never uploaded by the filter. `ref`
  sits in vszipcl's positional slot, before the optional `block_x`/`block_y`
  keywords.
- Native `uint16_t`/`float16_t`/`float` SSBOs at `#version 450`, no push
  constants; every geometry/weight parameter is a specialization constant
  (`WIDTH/HEIGHT/STRIDE/RADIUS/SIGMA_*/HAS_REF/TILE_*/BLOCK_*`).
- `STRIDE` is the core's plane pitch in elements, read off a scratch frame at
  creation (a GPU frame uses the identical stride math).
- Auto block shape (`32x8` for max radius ≤ 12, `32x16` above); explicit
  `block_x`/`block_y` must be positive (a non-positive value is an error, not a
  silent fallback), is clamped to each device limit, and then has its larger
  axis halved until the invocation budget fits. The block is the thread count,
  so with the two-column kernel a workgroup covers `2*block_x` columns and the
  tile is `2R + 2*block_x` wide. A shared plane may halve a defaulted axis
  further (to `block_y=8` and `block_x=4`) so its tile fits; a pinned axis
  always keeps the clamped shape.
- Unprocessed planes (`sigma < FLT_EPSILON`) ride along from the source through
  `newVideoFrame2`, keeping their own producer pairs; nothing is submitted when
  every plane is unprocessed.
- `num_streams` and `device_id` are registered no-ops (never read): depth is
  the core's call and device choice is `core.set_vulkan_device`.
- **`RADV_EXPERIMENTAL=transfer_queue` is required for the numbers below**
  (mechanism in Performance), and `tools/benchmark.py` now forces it for the
  core's transfer queue; the filter creates no queue itself. Pre-R80
  per-stream transfer-path numbers in this file are void -- do not quote them
  as the current filter.

Scoreboard — 1080p jpbd, sigma 3.0/0.02 (R=9), medians of 3 through
`tools/benchmark.py`; the 5000-frame runs predate the wall-clock harness
(`--frames` was removed), so use the ratios, not the frame count. u16 input
unless noted.

| mode | vsfeel u16 | vszipcl | ratio | vsfeel f16 | vsfeel f32 |
|---|---|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 2658.3 | 572.4 | 4.64x | 2660.5 | 1480.9 |
| `--download` (resident GPU input) | 2684.8 | 710.7 | 3.78x | 2677.2 | 1938.9 |
| default (resident GPU input, no download) | 2689.6 | 709.2 | 3.79x | 2692.7 | 2662.0 |

`README.md`'s table is a different session; the ~3% spread between the two is
session noise, not a regression.

- The two-column kernel lifted every compute-bound row by ~15–16% (u16 2343 →
  2690, f16 2346 → 2693, f32 2326 → 2662, compute-only). The reference rows are
  unchanged, so the ratios moved with it (u16 3.22x → 3.79x).
- Compute-only the three depths tie (the kernel is `exp2`-bound and the tile and
  arithmetic stay f32, so the io width buys nothing); only the downloaded f32
  row pays, on twice the transfer bytes.

## Implementation

`src/filters/bilateral/bilateral.cpp` + `src/filters/bilateral/bilateral_shared.comp` / `src/filters/bilateral/bilateral_plain.comp`.

- Per plane at creation: `BilateralPlaneConfig{width, height, block_x,
  block_y, cols, shared, pipeline, grid_x, grid_y}`; identical plane configs
  share one `VkPipeline`.
- The input format's `bits`/`half` select the SPIR-V pair: u16 →
  `bilateral_{shared,plain}_u16`, f16 → `..._f16`, f32 → `..._f32`. The LDS
  tile and the tap arithmetic are f32 at every depth; only the element type and
  the load/store conversions change.
- Frame path: `getGPUPlane` on src/guide/dst, bind pipeline, `gpu_push_buffers`
  (3 storage buffers via push descriptors, `VK_WHOLE_SIZE`), `vkCmdDispatch`,
  then `gpuExecReadsFrame`/`gpuExecWritesPlane`/`gpuExecSubmit`. No barrier is
  needed: the plane dispatches touch disjoint buffers.
- The tier is per plane; the *border mode* follows the reference. vszipcl
  filters a plane with its shared kernel while
  `(1 + has_ref) * (2R + 8) * (2R + 16) * 4` fits
  `min(48 KiB, maxComputeSharedMemorySize)`, and its shared kernel clamps the
  window at the frame edge where the plain one clips it. vsfeel searches the
  defaulted block axes down from the auto shape for a two-column then
  one-column tile within `maxComputeSharedMemorySize` (halving `block_y` to 8,
  `block_x` to 4) and takes `-DCLIP_BORDERS` when the reference is plain, so the
  tiles are only abandoned when they do not fit this device. A plane is plain
  when no shared shape fits or `use_shared_memory=0` forces it. `SHARED_FLOATS` is exactly what
  `buf[SHARED_FLOATS]` reserves (the output goes straight to `dst[]`), and the
  grid follows the chosen shape and column count.
- The two-column kernel indexes the tile from the workgroup's first plane column
  (`gx0 = group.x * 2*gl_WorkGroupSize.x`), so the load's `clamp` and the
  accumulation share one base. Per row it walks the `2R+2` columns spanning both
  windows once: the `k <= 2R` / `k >= 1` tests fold, so each tile value feeds
  both outputs and carries no per-tap predicate. The last column of an odd-width
  plane is skipped at the store only.
- The two-column kernel stores its pair as one dword (u16/f16) or one `vec2`
  (f32) through an aliased view of binding 1, halving the store instructions;
  `PAIR_STORE` is off where the pitch cannot align the pair (odd stride, or an
  odd width with no row slack) and for half off NVIDIA, where RADV's
  `OpPackHalf2x16` rounds toward zero instead of to nearest even. The host's
  `BilateralPlaneConfig::pair_store` folds the same tests and decides whether
  that plane still needs the output copy.
- The 32-bit element-offset guard rejects a plane whose last element
  `(h-1)*stride + w - 1` would not fit an int.
- `round(sigma_spatial*3)` is clamped to 1e6 before the float→int cast (the
  reference clamps identically); `sigma_spatial`/`sigma_color` reject NaN/inf.
- u16 rounding is `uint(v*PEAK + 0.5) & 0xFFFF`, matching the reference's
  round-half-away inside the 1-LSB test tolerance. f16 rounding is
  `float16_t(v)` — an OpFConvert, round to nearest even with no saturation,
  the reference's `vstore_half_rte` — and half->float widening is exact, so the
  f16 path adds no arithmetic precision loss of its own.

## Performance

- **Two output columns per thread: +16%, and the win was a predicate, not the
  LDS.** Sharing each tile read between the windows of columns x and x+1 is
  worth ~2.75% on its own. Putting the "is there a second column" test *inside*
  the innermost loop as a select cost the other 13 points: ACO emitted two
  `v_cndmask_b32` per tap (722 per thread) and, more importantly, could no
  longer keep the body in registers (430 instructions, VGPR 48). Moving the test
  to the store alone dropped the body to 381 instructions and measured
  2319 → 2694 fps (u16/f32 compute-only, pre-wall-clock 5000-frame run,
  3-repeat medians; +16.0%
  on an ABBA A/B, n=24 per arm). Same mechanism as
  `notes/GAUSSBLUR.md`'s skipped padding taps: one select per tap in an unrolled
  body is never free.
- **The two-column kernel rolls the row loop, and that is what freed the
  registers.** Full unrolling of 361 taps for two outputs does not fit: ACO
  keeps the inner 2R+2-tap loop unrolled and rolls the 19 rows instead, so the
  kernel runs at VGPR 48 / 28 subgroups per SIMD against the one-column
  kernel's 192 / 8, with no spills. The cost is that `cy*cy` is no longer a
  constant, so the spatial term is a per-row value rather than a literal; the
  LDS and occupancy gains still dominate.
- **The gain tracks the radius.** Same-session A/B against the previous build
  (u16, compute-only): R=3 +9.7%, R=9 +17.1%, R=12 +3.8%, R=24 +1.1%, R=36
  +8.6%. The tier choice stays right where the gain shrinks — at R=24 the
  two-column kernel is still +1.2% over the one-column one — but the auto block
  rule (`32x8` R≤12, `32x16` above) was tuned on the one-column kernel, so the
  R=12 dip is most likely a shape artifact rather than the kernel.
- **The one-column kernel is `exp2`-bound, and `exp2` is 44% of its frame.** An
  ablation ladder on the old kernel (f32, R=9, compute-only): deleting `exp2`
  alone 2324 → 4174 fps, deleting the whole exponent term (three ALU ops: the
  difference, its `sc` multiply and the fused `space*ss + range*sc`) 2324 →
  7855. So `exp2` ≈ 190 µs, the exponent math ≈ 113 µs, LDS + accumulate ≈
  127 µs of the 432 µs frame. `exp2` is one SFU op per tap (~6 cycles per
  wave32 instruction, near the SFU's throughput) and 361 calls/pixel is the
  algorithm's floor at R=9, so the remaining headroom is in hiding the rest
  behind it, not in the weight math.
- **The exposed download was a copy on the graphics engine; the fix is a driver
  opt-in, not a core change.** RADV gates its dedicated transfer-only SDMA
  family behind one (`radv_transfer_queue_enabled` in
  `radv_physical_device.c`); the Mesa 26.0 notes spell the switch
  `RADV_PERFTEST=transfer_queue`, but this machine's Mesa 26.3-devel honours
  only `RADV_EXPERIMENTAL=transfer_queue` and silently ignores the old name.
  With it the device reports family 3 = `TRANSFER|SPARSE_BINDING` ×2, the
  core's existing code points `transferPtr`/`downloadPtr` at it
  (`vsvulkan.cpp:893-901`), and the copy leaves the graphics engine: Bilateral
  **1590 → 2079 fps (+31%)** on interleaved pairs, DFTTest +22%, EEDI3 +16%,
  EEDI3AA +13%, BM3D +10% — each at 97–100% of its "download node deleted"
  ceiling, output byte-identical.
- **`GPUDownload` is the only asymmetric leg.** On ReBAR the upload is a plain
  memcpy into the mapped plane with no submission at all
  (`vsvulkanframe.cpp:304-326`), so it is free. The download cannot take its
  direct path — that requires `HOST_CACHED` plane memory
  (`vsvulkanframe.cpp:401-416`), and a discrete card's planes are
  `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` but not cached (reading the BAR runs
  at 0.02 GB/s) — so it stages `stride*height` bytes VRAM → a cached host
  readback slot by a GPU copy, then a host memcpy (4 slots, `vscore.cpp:1870`;
  slot memory at `vsvulkanframe.cpp:141-145`). At 1080p u16 that copy is 4.1 MB
  ≈ 0.10–0.16 ms: the measured pre-opt-in gap was 0.606 vs 0.507 ms.
- **The filter, not the transfer, is the frame.** A bare
  `GPUUpload→GPUDownload` of one 1080p plane is 264 µs (3786 fps) against
  Bilateral's 372, and the transfer-carrying modes land within ~1% of
  compute-only for u16/f16, so the transfers overlap the kernel; at f32 the
  download doubles and stops overlapping (1481 against 2662 compute-only).
- Host split (`VSFEEL_BILAT_TIMING=1`, 3000 frames): acquire 19.1 / record 5.8 /
  submit 59.0 µs per frame — the host is nowhere near the wall.
- The port wins exactly where a resident chain is involved: fed a GPU clip the
  old filter had to `GPUDownload` it first, the new one reads VRAM in place.

- **Half storage costs nothing on compute and one step on accuracy.** The f16
  kernel is the f32 one plus an `OpFConvert` on every tile load and on the store
  (the 361-tap sweep is the same shape at both depths), so compute-only is a
  tie: 2693 fps f16 vs 2662 f32 (1080p, sigma 3.0/0.02, pre-wall-clock
  5000-frame run, 3-repeat medians). Every f16 reference config measures
  exactly 4.88e-4 (one half step
  at |v| ∈ [0.5, 1)) on a few tens of samples per frame, and 125 of 2.07M
  samples differ from the *same-input* f32 run: the extra `OpFConvert` shifts
  ACO's contraction by one instruction, so the two variants' f32 sums differ in
  the last bits and the store rounds that to a step. That is the storage width's
  price, not the arithmetic's.
- **Both full-half prototypes lost, for the GAUSSBLUR mechanism.** Measured
  against the then-shipped one-column kernel: a half LDS tile measured 2250 fps
  (−3.6%): a scalar half load still takes a load slot and every tap adds a
  widening convert, so halving the bytes saves nothing. Half tile *and* half tap
  arithmetic (`float16_t` LDS, weights and accumulator) measured 2270 fps
  (−2.6%) while drifting up to 9.3e-3 (~19 half steps) off the f32 result. ACO
  emits scalar `v_fma_f16`/`v_exp_f16` for this shape, never a packed `v_pk_*`,
  so the FMA rate does not move and the converts cost more than the width saves
  (`notes/GAUSSBLUR.md` records the same result for its own shape).

Benchmark call: `MANGOHUD=0 uv run tools/benchmark.py --filter bilateral
[vsfeel vszipcl] [--cpu-cache] [--download] [--format u16|f16|f32]
[--bilateral-args "sigma_spatial=X, sigma_color=Y"]`.

- **The pair store is what lets the output copy go.** One dword/vec2 per lane
  writes whole 32-byte sectors, so a plane write costs what a private-buffer
  write costs and the copy only costs VRAM (mechanism: `notes/GAUSSBLUR.md`'s
  BAR note). Isolated on this GPU the pair alone is neutral at every depth (f16
  −0.13%, u16 −0.04%, f32 −0.02%; 1080p sigma 3.0/0.02, same binary,
  `VSFEEL_BILAT_PAIR_STORE`, ABBA n=12), and the one-column tier's lost
  `restrict` on binding 1 only got a noisy screen (sigma_spatial=20, 6.5 fps
  arms, spread 16-35%). On the RTX 5060 the pair is worth +25.9% u16, +26.8%
  f16 and +39.1% f32 end to end, because there the copy was being paid
  (Historical).

## Historical

- **2026-12-08 — Turing does not need the input copy (+1.9% without it).** 2080 Ti
  (TU102, 1080p u16, sigma 3.0/0.02, 3 s ABBA x3): the in-place read measured
  1324.9 against 1299.7 fps, rounds +1.7/+1.3/+1.8%. Below the 3% bar, but the
  same sign as GaussBlur and NLMeans, so the Turing row stages no input.
- **2026-11-29 — a coalesced pair store lets the output copy go (+25.9% u16,
  RTX 5060).** The pair was two element stores at a 4-byte lane stride, half
  filling every sector; one packed dword (u16/f16) or `vec2` (f32) per lane made
  the plane write cost what a private buffer costs, and the staged copy stopped
  paying. Same session, ABBA n=12, 5 s window, 1080p sigma 3.0/0.02: u16 771.8
  -> 972.0, f16 780.6 -> 989.4, f32 609.0 -> 846.9 fps; with the copy forced on
  in both arms the pair is neutral (773.5 against 771.8 u16), so the store is
  the enabler and the removed copy the win. On the RX 7900 XTX, where output
  staging was already off, the end-to-end change is neutral (u16 +0.15%, f32
  -0.04%, 1080p default args). Half keeps the element store off NVIDIA: RADV's
  `OpPackHalf2x16` rounds toward zero, which measured two half steps against
  vsfeel's own f32 path.

- **2026-11-16 — the output plane is published through a copy (+43%, 1080p16).**
  The kernel writes two columns per thread, a 4-byte lane stride into the output
  plane; writing into a filter-owned buffer and publishing it with one
  `vkCmdCopyBuffer2` measured **504.0 -> 723.3 fps** (ABBA n=12), output
  unchanged. `VSFEEL_BILAT_OSTAGE=0` restores the direct write. The same change
  loses 2-7% on filters whose stores are already fully coalesced, so it is per
  store pattern, not per filter, and it defaults on for NVIDIA only.
- **2026-11-16 — the input plane is staged per frame (+197%, 1080p16).** Reading
  the source (and guide) in place cost more than the kernel on an RTX 5060,
  where the same read of a private copy measured several times faster (mechanism
  unnamed). Each plane is now copied once per frame into filter-owned
  device-local memory (`vkCmdCopyBuffer2`, one COPY->COMPUTE barrier) and the
  kernel reads that. Same-session ABBA, `--repeat 3`, n=12,
  `tools/benchmark.py --filter bilateral`: **179.2 -> 531.3 fps**, vszipcl 375.0
  in the same session. The copy costs 4.5% on the RX 7900 XTX, which also
  exposes host-visible device-local memory, so the default follows the vendor,
  not the platform or the memory type: staged on NVIDIA, in place elsewhere.
  Staging adds one copy per plane per in-flight frame outside the creation-time
  VRAM plan, so a card already at its plan can fail the allocation and the
  switch below is the fallback. `VSFEEL_BILAT_STAGE=0` restores the in-place
  read.
- **2026-11-05 — shared-tier border parity on small-LDS devices.** The tier
  was fixed to one block shape, so a device that could hold the reference's
  16x8 tile but not the 32x16 one ran the plain gather while vszipcl stayed
  shared, and the clipped vs clamped window differed at the frame edge
  (640x360 GRAYS f32, R=24, forced 16 KiB: 9.3e-2 max; interior exact).
  Creation now searches the defaulted block axes down to 4x8 first, where the
  two-column tile is smaller than the reference's at every radius
  (2.98e-7 after, same config, one-column 16x16 tile). A pinned axis is never
  resized. No perf change on this 64 KiB device, where every shared plane
  already fit at the auto shape.

- **2026-10-12 — the R80 port's scoreboard is void.** It read 1982.1 → 1980.5
  (CPU cache) and 1975.3 → 1974.0 (`--download`) fps, measured against the
  pre-fix benchmark harness (`notes/METHOD.md`); the same-session result it
  carried (the port changed nothing, **−0.1%**) stands. The banner's table
  replaces the absolute numbers.
- **2026-09-30 — u16 SSBOs need the StorageBuffer class.**
  `bilateral_shared_u16`/`bilateral_plain_u16` carried the same invalid SPIR-V
  1.0 Uniform+BufferBlock 16-bit buffer access as GaussBlur (mechanism and
  feature names in `notes/GAUSSBLUR.md`); both were fixed by the move to
  `--target-env=vulkan1.1`, now subsumed by the global `vulkan1.4` target.
  Bit-exact vs vszipcl, f32 SPIR-V unchanged.

### 2026-09-30 — creation-failure leak

`createVideoFilterEx2` returns `nullptr` without running the free callback when
the node constructor throws, so the instance released just before the call would
leak its buffers and both node references. The `nullptr` arm now releases through
`BilateralFree`; same mechanism as `notes/DFTTEST.md`. No perf change.

### 2026-09-21 — R80 GPU API port

The whole pre-R80 transfer path was deleted: per-stream mapped staging, the
ReBAR host-direct upload (`VSFEEL_BILAT_HD`), the GTT kernel-direct download
(`VSFEEL_BILAT_KD`), the queue cap (`VSFEEL_BILAT_QUEUES`), and the A/B copy
probes (`NOCPU`/`NODL`/`NODISPATCH`). Mechanism of the cost, measured on the
BlankClip decomposition above: the old kernel's stores *were* the download, so
the copy overlapped compute for free; under the API the output plane is VRAM and
`GPUDownload` is a separate pass ordered after the kernel. That is the same
mechanism `notes/BM3D.md` records for its −4% port, with the difference that
Bilateral is light enough for the download to dominate. The pre-R80 numbers in
this file's older rounds are therefore void — do not quote them as the current
filter.

The port did not move the machine code: `RADV_DEBUG=shaderstats` (R=9, u16,
pipeline cache off) read 3101 instructions / 14 700 B code / 192 VGPR / 0 spill
against the pre-R80 kernel's 3102 / 14 708 / 192 / 0, and `glslc -O` emitted
315 SPIR-V lines against 321. Three whole-buffer bindings and no push constants
did not cost anything.

### 2026-09-21 — the gap was a driver opt-in, not a second queue

Two core-side attempts were built and measured before the real cause was found,
both neutral and both reverted: `downloadPool` on a second *compute-family*
queue (family 1 index 1) and the full form (uploads index 1, downloads index 2).
A second queue of the same family is the same engine as the compute queue, so
the copy still competed with the dispatches — the core-only `GPUUpload →
GPUDownload` + k BoxBlur(r=96) probe that read as +45% did not transfer to a
plugin's submission. RADV exposes a genuinely separate engine only through its
dedicated transfer-only SDMA family, and gates that behind an opt-in. With
`RADV_EXPERIMENTAL=transfer_queue` (the Mesa 26.0 notes call it
`RADV_PERFTEST=transfer_queue`; current Mesa ignores that name) the copy moves to
SDMA and the port reaches parity without any core change.

### Pre-R80 host path (deleted, mechanism kept)

- **Host-direct upload / kernel-direct download**: with both on, the per-frame
  GPU work was kernel only. HD alone was worth +34%, KD +3%. Both are now the
  core's job.
- **Queue cap 2**: one stream per queue left idle bubbles while a worker did
  post-fence host work; sharing a queue kept a next command buffer queued
  (ns=4: 2 queues 1986 vs 4 queues 1709 fps). Meaningless now: the core exposes
  one compute queue and sizes the exec pool itself.
- **Regime variance ±15–40% between invocations at ns=2** while vszipcl stayed
  ±1%: the queue cap fixed it. Same-session interleaved pairs remain the only
  fair comparison — the A/B table above uses 4 alternated reps for that reason.

### Kernel findings that still ship

- **Shared vs plain is worth ~3.2–3.8x, and the border mode is what the
  reference's budget decides, not the tier.** vszipcl picks its 16x8 tile when
  `(2R+8)(2R+16)*4 < min(48 KiB, deviceLDS)`; our tile still fits the device at
  R=50-52, so those planes run the shared kernel and take the reference's
  clipped window at border groups. Measured 50.3 against 23.9 fps at R=51
  (2.1x, ABBA n=12) and unchanged at R=24 and R=3 (the reference is shared
  there). Every shared-kernel cell in the radius × guide matrix still wins
  (1.00–2.65x); every plain-kernel cell loses.
- **The R=24 loss was LDS occupancy, not ACO VOPD packing.** Under the old
  48 KiB gate, reserving one whole tile instead of `(1 + has_ref)` doubled the
  LDS at every radius and pushed R∈[21,27] guide and R∈[28,43] no-guide over
  the cap; with the sizing fixed, R=24 no-guide went 345 → 407.8 fps (1.12x vs
  reference) because 40 960 → 20 480 B raised the fit from 1 to 3 workgroups/CU.
  The "ACO VOPD=0" theory is retired.
- **Default block shape is a real knob at wide radii**: R=3 32x8 (2449), R=9 32x8
  (1742) > 16x8 (1707) > 16x16 (1705), R=12 32x16 (1360) ≈ 32x8, R=24 16x16
  (345) ≫ 16x8 (228). The auto rule (`32x8` R≤12, `32x16` above) is unchanged by
  the port.
- **An over-wide plane is refused, not truncated.** The kernel addresses a tile
  as (ID.x, ID.y), so a width past `maxComputeWorkGroupCount[0]` has nowhere to
  fold: the grid used to be clamped and the tail silently unwritten (2 097 120 px
  at 32-wide blocks on a 65 535-group device). Creation now errors naming the
  grid and the device's limits.
- **`radius` is bounded at 32767** (correctness-only, no perf change). The tile
  math (`2*radius + block`) and the squared-distance term are signed 32-bit: the
  explicit branch reached `INT_MAX`, wrapping the tile so a shared kernel could
  be built whose LDS indices ran off the end (or a plain kernel that loops over
  the plane), and the sigma-derived branch reached 1e6. Both are now rejected at
  creation.
- **Dead ends, with mechanism.**
  - ISA instruction counts are not comparable: our fully-unrolled 361-tap shared
    loop is ~3100 instructions with VOPD=0, the reference's rolled LLVM body
    ~183 with heavy `v_dual_*`. End-to-end fps is the only valid comparison.
  - `wave32` shrank the instruction count (3126 → 2862) but lost 1.6–4%: it
    halves subgroups/SIMD and there are no subgroup ops to win back.
  - `#pragma unroll` is a no-op in glslc (byte-identical SPIR-V) and ACO would
    not unroll this body. Manual unscheduling is the lever, not the pragma.
  - Denormal stalls: the minimum weight is ~3e-14, nowhere near subnormal; the
    wide-radius gap was ALU throughput.
  - Reading the source per-pixel instead of through LDS (`use_shared_memory=0`)
    at R=24: 100 fps vs 345 — halo reuse is essential.
  - Vectorising the shared gather to `vec4` changed nothing at R=24 (loads are
    not the limiter).
- **Test bounds tightened to the measured agreement, gate covered** (test-only,
  no perf change). The wide-sigma cases were bounded by a `BORDER_TOL`
  (655 codes of u16) whose comment described a staging-tile/border mechanism
  that is not on the shipped path; the shared kernel agrees with the reference
  to 1 code / ≤5.6e-9 at every sigma, so the bound is now REF_TOL and 2 codes.
  Added coverage for the automatic LDS gate (a forced 12288-byte device must
  pick the plain kernel — radius 24's 20 480 B one-column tile no longer fits —
  and match the explicit plain run bit-for-bit) and for the per-plane share path
  (`sigma_spatial=[2.0, 0, 0]` must copy chroma through bit-identically). With
  three kernels, `test_device_limits.py` pins all three tiers from the creation
  banner's `lds=` (28672 / 20480 / 0) and the mixed per-plane case.

## Open work

- The kernel is at ~372 µs/frame against a ~211 µs `exp2` floor, so the lever
  left is hiding the ALU/LDS behind the SFU, not shortening the weight math. The
  two-column kernel's shape was swept at R=9 only (32x8 still wins there); the
  wide-radius auto rule (`32x16` above radius 12) was tuned for the one-column
  kernel and has not been re-swept for the two-column one.
- **The exponent math is provably minimal at three ALU ops.** `sc*d² + lit` needs
  the difference, a square (or an `sc`-scaled product) and the fused `+ lit`;
  `v_fmaak` only folds a *linear* literal term, so there is no two-op form that
  keeps the subtraction's cancellation.
- A packed two-pixels-per-lane f16 kernel is the only untried f16 form. It would
  halve the per-tap ALU, but `exp2` is emitted per tap (`v_exp_f32`, a
  quarter-rate SFU op) and cannot be packed, so it cannot halve the frame and is
  unlikely to clear the 30% bar that would justify the accuracy loss.
- **The one-column and plain tiers still publish through a copy.** Their stores
  are single elements at consecutive lane addresses, i.e. already coalesced, so
  the same argument applies and they still pay the copy on NVIDIA. Unmeasured:
  the benchmark has no tier knob (on a 64 KiB-LDS device `sigma_spatial=20`
  lands on the 8x8 one-column tier), so it needs a scratch A/B.

### Do not retry

- **Naming the core-plane read tax by memory type or producer.** A plane is
  `DEVICE_LOCAL` with host-visible preferred, so any ReBAR device, RADV
  included, reads it in place from host-visible device-local memory, the fast
  path (staging costs 2.9% here, 4.5% on the 7900 XTX). The plugin cannot see or
  choose a plane's memory type, usage or exportability, and a producer pair only
  says whether the host or the GPU wrote the bytes.
- **Three output columns per thread (`-DCOLS3`).** On an RTX 5060 it lost at
  every radius outside noise (default sigma 3.0 -0.85%, sigma 2.0 -1.96%,
  sigma 8.0 -32.8%; sigma 4.0 was noise): the tile grows from `2R+2*32` to
  `2R+3*32` floats (R=9: 8.5 -> 11.9 KB) and drops occupancy 5 -> 4 blocks/SM.
  At R=20 both shapes fit one block/SM and COLS3 still lost 33%, so register
  pressure from the three `num/den` pairs and centres is the remaining suspect.
  Do not retry without a wide-radius shape sweep and a register-count
  explanation.
- **A 32x4 block at R=12.** 260 fps against 492 for the 32x8 default
  (`sigma_spatial=4.0`) on an RTX 5060. The auto rule stays.
- **Bank-conflict-free tile layouts.** The two-column kernel reads tile columns
  `cx0 - RADIUS + k` with `cx0` advancing by two per lane, a stride-2 walk that
  hits every bank twice, so interleaving the even and odd columns into two
  halves (`TILE_AT`) should have made it stride-1. It measured **-6.3% at
  R=9** and -5.1% at R=24 (ABBA n=12): the extra index arithmetic in both the
  load and the read costs more than the conflicts, so the two-row pairing that
  BIL-07 proposed (the same conflict-free goal, with a new tile) is not worth
  building. An ablation that replaced the tile reads with constants gave 4.0x
  at R=9, but that also folds the whole weight chain into immediates, so it
  prices the tile *and* its dependent arithmetic, not the conflicts.
- **Factoring the weight into `A(cy)·B(k)·C(range)`.** It replaces one
  `exp2(space·SS + range·SC)` with two MUFUs per tap (a row factor and a tap
  factor); measured **-4.9%** on an RTX 5060 (u16 1080p, 737.2 vs 701.1 fps,
  ABBA n=20), and f32 broke the 1e-6 bound before the split was limited to
  u16/f16. The integer chain it saves is cheaper than the second MUFU.
- **A range-weight table indexed by the code difference (u16).** Correct to 1
  code but **2.66x slower** (u16 1080p, sigma 3.0/0.02, ABBA n=8: 2620.3 →
  983.5 fps). One row per column offset carried that column's spatial factor and
  the row factor was one `exp2` per row, so a tap was `d = |code - centre|`, one
  load, one fma. The load is a random 4-byte access, and 16-bit content spreads
  a window's differences over hundreds of codes (median 257, p90 4900), so a
  wave's 32 lanes touch ~32 sectors: ~10 cycles per wave-load against the SFU's
  2. The ceiling is real (deleting the chain and fixing the index: 14758 fps),
  but no per-tap index is uniform and the table (8730 entries per row) does not
  fit LDS beside the tile.
- **Hoisting the spatial term out of the tap loop.** `(cy*cy + k2)*ss` cannot be
  split by the compiler (it is not exact), and splitting it by hand measured
  -1.3% at R=9 and +1.3% at R=24 while moving the output by 1.8e-7; the extra
  add per tap offsets the saved I2F+FMUL. The current form stays.
- **Pre-scaling the tile to fold the exponent to two ops.** Scaling the tile by
  `k = sqrt(-SIGMA_COLOR_SCALED)` at load time makes the exponent
  `fma(-d, d, lit)` (two ops instead of three) and measured **+6.8%** — but it
  scales *before* the subtraction, so `fl(v*k) - fl(c*k)` loses the
  cancellation that makes `v - c` accurate when `v ≈ c`, i.e. exactly the taps
  whose range weight is near 1. Measured 1.7e-6 (default sigma) and 3.8e-6
  (sigma_color 0.15) against the reference where f32 asserts < 1e-6. The same
  mechanism rules out any pre-scaled tile, power-of-two scale included (the
  residual `sc/4^m` still needs its own multiply, which puts the op count back).
- **A predicate inside the tap loop.** The two-column kernel's `second` test
  cost 13 of its 16 points as two `v_cndmask_b32` per tap; moving it to the
  store is what the win actually was. Any per-tap select in an unrolled body
  needs its price measured before it ships.
- **Half LDS, and half LDS with half tap arithmetic** (measured, mechanism under
  Performance): −3.6% and −2.6% against the f32 tile, the second for up to 19
  half steps of error. Do not retry without a code shape ACO actually packs into
  `v_pk_*`.
- **EEDI3-style batching.** EEDI3 batched because one small latency-bound
  dispatch left the GPU under-occupied; Bilateral's R=9 dispatch is 60×135 =
  8100 workgroups of 256 threads at 93–97% busy with a single node, so there
  is no idle to fill (chained nodes scale linearly).
- Do not re-introduce a host transfer path to "win back" the CPU sink: the old
  one is exactly what the port deleted, and it lost the resident-chain case.
- The LDS/register tradeoffs and the second-compute-queue attempt under
  Historical.

## Debug env vars

- `VSFEEL_BILAT_TIMING=1` — per-frame host stage `[bilat-timing]` averages
  (acquire/record/submit/total) at instance destruction.
- `VSFEEL_BILAT_STAGE=1|0` — stage the source and guide planes per frame, or
  read them in place (default: the device row; `VSFEEL_STAGE` sets it for
  every filter). See Historical for the vendor gate.
- `VSFEEL_BILAT_OSTAGE=1|0` — force the output through a private copy (`1`), or
  never take it (`0`). Default: NVIDIA, and then only for a plane whose stores
  are not coalesced (see `pair_store`).
- `VSFEEL_BILAT_PAIR_STORE=1|0` — take (`1`) or refuse (`0`) the two-column
  pair store; refusing it also brings the output copy back. Default: on, except
  for half off NVIDIA (rounding).
- `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` — the shared error trace and trail
  (`acquire`/`record`/`submit` marks are recorded in the frame path).
