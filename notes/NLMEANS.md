# NLMeans — notes

Status: **shipped on the R80 GPU API.** Verified against
`src/filters/nlmeans/nlmeans.{cpp,comp}`, `CMakeLists.txt` and `tools/benchmark.py`.

- `clip:vnode:gpu` in, `ffGPUOutput` out: the core owns every transfer and the
  filter records one submission per output frame into one exec pool. No slot
  pool, frame cache, host upload/download, per-stream buffers, fences, command
  pools, descriptor pool or custom queue; the window's planes are read in place,
  or from per-frame private copies on NVIDIA (see Historical).
- Per output frame: request the `2d+1` (clamped) source frames, acquire a
  context, build a tiny address table of every `(clip, channel, layer)` plane
  address, **compose** those planes once into one zero-padded device-local
  window, barrier, then the interleaved weight/accumulation sweep rounds,
  submit. Scratch (window, f32 weight ring, u2, u5) is per-frame from
  `createGPUBuffer`, retired by the submission.
- The padded-tile indexing (`(y+PAD)*PSTRIDE`, `layer*TILE_ELEMS`) keeps 32-bit
  offsets into one storage buffer; reading per-layer planes directly costs
  64-bit addressing and ~10% on chroma (see Performance).
- The `wq`/`aq` tables (stride-8 rows, `batch` entries per round, variants by
  `m=min(d,n)`), f32 weight ring, `first`-flag init and finish-in-last-round are
  unchanged from the pre-R80 implementation. They hold every variant at once and
  are budgeted at a thirty-second of the VRAM allowance (capped 64 MiB); one
  weight+acc round's live set must fit an eighth, the per-frame rule.
- Three io variants — u16, f16, f32 — selected by the input format (half is
  `stFloat` + 16 bits). Half is a storage width, not a precision: the window
  holds the clip's 2-byte samples, every weight/accumulator/LDS tile stays f32
  as the reference's own u4a/u2/u5, and the finish narrows once with `OpFConvert`
  round-to-nearest-even (vszipcl's `vstore_half_rte`).
- On the 16-bit UV path the window packs U,V into one 32-bit pair tile, one load
  per side instead of two; `VSFEEL_NLMEANS_PAIR=0` selects the scalar tiles.
- u16 divides by 65535 on load and uses the reference's saturating RNE store.
- Accuracy: ≤1 LSB u16 (≤2 on the joint YUV444 path), ≤4.4e-6 f32 and ≤1 half
  step f16 against vszipcl across the whole parameter surface (spatial, temporal,
  joint, rclip, cropped, `a=64`, `d=16`).
- `num_streams` and `device_id` are registered no-ops (never read): depth is
  the core's exec ring, device choice is `core.set_vulkan_device`.

Scoreboard — jpbd 1080p YUV420P16, `d=2 a=2 s=4 h=0.2 wmode=0 wref=1`,
medians of 3 (5 s window) through `tools/benchmark.py`:

| `channels` | vsfeel | vszipcl | knlmvk | vs vszipcl | vs knlmvk |
|---|---|---|---|---|---|
| `UV` (chroma) | 1270.7 | 456.8 | 599.6 | 2.78x | 2.12x |
| `Y` (luma) | 329.7 | 175.1 | 239.5 | 1.88x | 1.38x |

Transfers, `channels=UV`:

| mode | vsfeel | vszipcl | knlmvk | vs knlmvk |
|---|---|---|---|---|
| `--cpu-cache --download` (CPU cache) | 1260.0 | 561.8 | 647.2 | 1.95x |
| `--download` (resident GPU input) | 1272.0 | 460.1 | 649.7 | 1.96x |

- The two transfer modes agree within 1%: the frame is the interleaved sweep rounds, and
  the transfers ride along on the transfer queue.
- Luma cannot reach the chroma ratio: one weight plane serves U and V jointly,
  so a chroma pixel buys two output channels' worth of weight, while a luma
  pixel pays a whole weight plane for one channel (see Performance).

io depth (default: resident GPU input, no download, same config, medians of 3):

| io | vsfeel | vs u16 | vszipcl |
|---|---:|---:|---:|
| u16 | 1273.5 | — | 461.0 |
| f16 | 1311.8 | +3.0% | 452.6 |
| f32 | 1141.6 | −10.4% | 488.3 |

- The half window is 2 bytes like u16's, and the sweep (not the transfers) is
  the frame, so f16 lands +3% over u16 and +15% over f32. The io width is
  the whole difference: the kernels are the same shape at every depth.

## Implementation

### Frame path (`nlmeans_gpu_frame`, `src/filters/nlmeans/nlmeans.cpp`)

- `arInitial` requests layers `clamp(n-d+l)` for `l` in `[0, 2d]`;
  `arAllFramesReady` re-requests them (the core dedups the clamped repeats),
  takes the output frame (`newGPUVideoFrame` when every plane is processed,
  `newVideoFrame2` sharing the unprocessed planes from the centre otherwise)
  and acquires one exec context.
- Per frame, in one command buffer: window-ring dependency (buffer barrier) →
  address table (binding 0) → compose (one dispatch, `z = clips*C*(2d+1)`
  tiles, of which the ring already holds all but the newly entered layers) →
  barrier → the weight/acc rounds → `gpuExecReadsFrame` per distinct source,
  `gpuExecWritesPlane` per processed plane → `gpuExecSubmit`.
- The window is a **persistent ring of frame slots** (`win_slots`, a power of
  two ≥ `2d+1` + the exec depth): tile `(clip*C + channel)*win_slots +
  (frame & mask)`, so layer `l` of frame `n` reads slot `(n-d+l) & mask` and
  consecutive frames reuse the `2d` layers they share. A frame composes only the
  layers whose slot tag (`[clip][slot] -> frame`, published after a good
  submit) is not already its frame; the record-to-submit lock plus a buffer
  barrier on the window are the DFTTest/WNNM ring protocol. Clamped boundary
  layers each still get their own slot, so the shader needs no clamp.
  `VSFEEL_NLMEANS_WINCACHE=0` composes everything every frame (A/B arm, and the
  fallback when the ring does not fit).
- The address table is a small host-visible buffer of `2*C*(2d+1)`
  `VkDeviceAddress` values, filled with `getGPUPlane` +
  `vkGetBufferDeviceAddress`. It may land in the write-combining VRAM BAR, so
  the fill is followed by `store_fence()` before submit; the sweep tables get
  the same fence at creation. The layout is `[source half][guide half]`; with no
  `rclip` the guide half repeats the source addresses and `GUIDE_OFF` is 0.
- Window geometry: `PAD = a`, `PSTRIDE = (width + 2a + 7) & ~7`,
  `PH = height + 2a`, one tile of `PSTRIDE*PH` elements per `(clip, channel,
  slot)` (a packed pair tile holds both channels in a 4-byte element, so its
  band is `channels*elem_bytes` per sample like the scalar layout). The `PAD`
  margin is the reference's zero border, so the sweep needs no bounds checks.
  The compose writes the whole tile (margins zeroed) and the interior is a
  straight copy of the core's plane at its own row stride. Slot reuse is a
  steady-state saving too: the pool used to hold one `2d+1`-tile window per
  frame in flight (40 tiles at 1080p `d=2`, depth 8) and the ring is 16.
- A window whose element counts pass 2^31, or whose buffers exceed
  `maxStorageBufferRange`, is a clean creation error, not an out-of-bounds
  access.
- `num_streams`/`device_id` stay registered so existing scripts load; both are
  never read (see the banner).

### Kernels (`src/filters/nlmeans/nlmeans.comp`)

- `ENTRY_COMPOSE`: one thread per padded tile element; `PAD`/`PSTRIDE` margins
  write 0, the interior loads the core's plane through the address table
  (buffer reference) and stores raw.
- `ENTRY_WEIGHT`: unchanged box-sum/weight transform; `BX=32`, `BY=8`,
  `VRT_RESULT=6`, the interior tile+halo fast path, and the exact per-instance
  LDS sizing (`dist[VRT*BY+2S][BX+2S]`, `hsum[...][BX]`) are the pre-R80 ones.
  The border path walks tile rows instead of a fixed chunk unroll, so the tile
  height is a free parameter (see Historical).
- The u16 load is one `precise` multiply by 1/65535. Without `precise` the
  batched interior path let the compiler fold the scale into the sample
  difference (`(a-b)*k` for `a*k - b*k`), so a pixel's weight depended on which
  tile computed it; every path is bit-identical now. Costs <=0.5% on the u16
  benchmark (three A/B pairs against the unfolded build: +0.05%, +0.47%,
  -0.45%), which is the run-to-run spread.
- `ENTRY_ACC`: unchanged per-pixel `+q/-q` accumulation with `first`-flag init
  and the finish folded into the last round (`pc3`).
- `VI_DIM`, `STRIDE`, `PSTRIDE`, `PH`, `PAD`, `NLM_S`, `NLM_D`, `NLM_REF`,
  `NLM_CHANNELS`, `WMODE`, `WREF`, `H2_INV_NORM` and `GUIDE_OFF` are
  specialization constants; the io type is a compile-time `-DIO_U16`/`-DIO_F16`/
  `-DIO_F32` (three SPIR-V variants per entry point, selected from the input
  format: half is `stFloat` + 16 bits). A half element widens exactly on load
  and narrows once on the finish store; the window is the only buffer whose
  element type follows the io depth.
- `--target-env=vulkan1.4` (SPIR-V 1.6): the compose pass names the core's
  planes through buffer references (`PhysicalStorageBuffer`). The half variant
  makes those references `float16_t`, which SPIR-V 1.6 accepts under
  `StorageBuffer16BitAccess` + `PhysicalStorageBufferAddresses` (validated; it
  needs no `PhysicalStorageBuffer16BitAccess`); the half LDS tiles a full-fp16
  build would need are the only thing that pulls in the explicit-arithmetic-types
  extension, one more reason that path is not free (see Open work).

### Tests

`tests/test_nlmeans.py` runs the u16/f32 parameter surface at every depth and
mirrors it for f16 (sweeps vs vszipcl and knlmvk, positive maxima, UV/joint/
rclip/stride paths, determinism, parallel load, frame-request order, wref=0
finiteness and the bit-exact centre fallback), plus the device-independent
oracle that the half output is the f32 pipeline narrowed once. The half path is
also in `tests/test_geometry.py`'s cropped-width matrix and in
`tests/test_validation.py`'s validation-layer smoke (`NLMeans_f16`).

## Performance

- **Round sizing is a cache-residency decision.** One weight+acc round's live
  set is the f32 ring, the accumulators and the window; it is sized to 96 MiB,
  the card's Infinity Cache, so the accumulation reads a round's weights from L2
  instead of DRAM. At 1080p that is batch 3 (21 rounds) for luma and batch 19
  (4 rounds) for chroma; the old fixed 128 MiB ring gave 8 and 2 rounds and made
  every round's 133 MiB of weights re-read from DRAM. Graded medians:
  `channels=Y` 249 → 330 fps, `UV` 1042 → 1271 fps. The trade is the extra
  rounds' accumulator traffic, which grows as 1/batch; batch 2/5/6/8 measured
  272/272/263/247 fps against 293 at 3-4 (400-frame screen, `VRT_RESULT=3`).
  The 96 MiB is the target card's cache exactly, so the target is derived per
  part now (capped by the cache table, or the tuned plan for an unknown part —
  the 32 MiB floor was superseded 2026-11-18),
  with `VSFEEL_NLMEANS_RING_TARGET` and the VRAM `/16` cap on top; see
  Historical.
- **The weight tile is 32x48 (`VRT_RESULT=6`).** A taller tile cuts the separable
  box sum's halo overfetch (40x32 dist cells per 32x24 outputs → 40x56 per
  32x48) and the hsum cells per output (1.33 → 1.17). 400-frame probe ladder:
  294 (3) → 314 (5) → 322 (6) → 296 (7) → 299 (8) fps; 7+ loses occupancy.
  LDS is 16 KiB at `s=4`, still 16 subgroups/SIMD. The scalar horizontal box
  sum was at ~80% of the LDS issue rate at `s=4`, i.e. the pipeline floor; the
  vec4 form below moved it.
- **The `s>=2` horizontal box sum shares four outputs' taps (+5.6-7.7%).** One
  thread emits four adjacent `hsum` cells from their 2S+4-tap union: the first
  vec4 is triangular, the full vec4s feed all four, and the last three taps are
  partial. Every cell still adds its taps in ascending x, so the output is
  bit-identical. The middles are straight-line so the spec-constant bounds fold
  (a looped form lost 4.4% at `s=4`). ACO forms `ds_read_b64` pairs (not the
  hoped-for b128) and one `ds_store_b128` for the four stores, at VGPR 24 / 16
  subgroups/SIMD unchanged (shader dump). Same-session ABBA, 5 s runs, 3x
  medians, 1080p jpbd UV16 d=2 a=2 h=0.2: `s=2` 1369.0 → 1445.2 fps; `s=4`
  1229.0 → 1316.1; `s=8` 956.6 → 1017.4; luma `s=4` 314.7 → 339.1. `s=0/1`
  keep the scalar loop.
- **The f32 weight ring is an accuracy purchase, not a free one** (mechanism in
  Historical): it holds the whole comparison surface at ≤1 LSB / ≤4.4e-6, and
  its 2x bytes are paid inside the cache-sized round above.

- **Where the half io win comes from.** Only the window halves (weights,
  accumulators and LDS are identical at every depth): compute-only f16 is +3.5%
  over u16 (its one 4-byte ring load per entry is unchanged) and +12.2% over
  f32, whose window loads it halves.
- **Half costs one store rounding, not a precision loss.** Over the 47-case f16
  comparison surface (640x360 fixture, frames 0/11/23) the residual vs vszipcl is
  one half step, 4.88e-4 at |v| in [0.5, 1), and against the same-input f32 run
  narrowed once it is half a step, 2.44e-4. The RGB joint path measures one step
  in the [1, 2) binade, 9.77e-4, because the RGB fixture's Bicubic matrix
  conversion overshoots the unit peak (max 1.11) and doubles the ulp there; the
  test bound is 2e-3 over the worst of the 47.
- **`wref=0` has no usable oracle on real content.** The reference degenerates
  there (0 total weight: 53983 non-finite samples on frame 0 at `h=1.2`, finite
  ones dividing by a denormal sum up to 0.8 off; knlmvk's same fallback is 0.14
  off). Pinned instead: finiteness, and the exact source bit-for-bit fallback
  at `h <= 0.1` / `wmode` 1-3.
- **knlmvk is a spatial-only second oracle**: bit-for-bit f32 and ≤1 LSB u16 at
  `d=0`; its temporal pairing differs at `d=2` (3.7e-2), as vszipcl's does.
- **`d=16` with `a=64` stays out of the comparison sweep**: it hard-recovers a
  shared GPU (see Do not retry); the neighbouring `a=64` entries are all within
  4.4e-6 on the f32 ring.
- **The compose pass exists for codegen, not correctness.** Reaching each
  `(channel, layer)` plane directly with buffer references cost 64-bit address
  arithmetic on every guide load: the UV weight kernel compiled to 1515 ACO
  instructions / VGPR 48 against the pre-R80 1055 / VGPR 24 (+44%, both at the
  16-subgroups/SIMD cap) and ran ~10% slower at 1080p `channels='UV'`. Copying
  the window once per frame into one device-local buffer restores the
  `buffer_load`/32-bit-offset form (1055 instructions) and the gap goes away;
  the copy is ~2% of the frame at `d=2` (10.0 MiB window at 1080p UV). Compose
  work scales with `(2d+1)` and the sweep with `(2d+1)(2a+1)^2`, so their ratio
  is independent of `d`, not shrinking with it. GRAY16 hid the same instruction
  increase behind its transfer cost, which is why the first A/B looked
  plane-count dependent.
- **Transfers** (mechanism: `notes/BILATERAL.md`): with the SDMA opt-in the
  CPU-fed chain (`--cpu-cache --download`) is at parity and `--download` is
  +1.6% (core planes in place on this GPU).
- **The window is a frame-slot ring; a full compose costs 1.7-7.8%.** Ablating
  the compose dispatch (frame 0 fills the window, later frames read it: the
  ring's steady state) is +3.12% at the benchmark default (`a=2`), +7.84% at
  `a=1`, +1.67% at `a=4` (1080p16 UV, 5 s medians): the compose scales with
  `2d+1` and the sweep with `(2d+1)(2a+1)^2`, so only `a` moves its share. The
  ring captures about a third here, **+1.0-3.1% at the default and +2.8% at
  `a=1`** (ABBA n=12, the saving less the per-frame ring barrier). It ships for
  the protocol DFTTest and WNNM already use, the 2.5x smaller steady-state
  window (40 in-flight tiles → 16 slots at `d=2`), and the per-layer staging
  copies it also removes on NVIDIA, which the ablation never paid.

## Historical

- **2026-11-18 — full-fp16 internals are a dead end (+10.4%).** A probe that
  narrowed the weight ring, accumulators and LDS tiles to half (output wrong by
  design) went 1053.7 → 1162.8 fps, and the ring alone 1056.2 → 1168.2; a scalar
  half access still takes a load slot, every tap adds a widening convert, and ACO
  emits scalar `v_fma_f16`, never a packed `v_pk_*`
  (`notes/BILATERAL.md`/`notes/GAUSSBLUR.md` share the mechanism). Its 2^-11
  relative ring also fails the accuracy bar, so f16 ships mixed precision.
- **2026-10-02 — the weight ring went f32 (accuracy, −7.2% under the old fixed
  128 MiB budget).** 2^-11 relative weight quantisation drifted the average by up
  to ~2e-3 f32 / ~180 codes u16 at `a=64`; f32 holds the whole comparison surface
  at ≤1 LSB / ≤4.4e-6; the round sizing in Performance absorbs its 2x bytes.
- **2026-11-18 — the accumulation kernel runs two pixels per thread
  (+5.5% UV, +7.9% Y, 1080p16 d=2 a=2, RTX 5060 Laptop / GB206).** `ENTRY_ACC`
  gained a paired form (x = 2*id): aligned vec2 weight loads, vector u2/u5
  accesses, packed dword stores of the u16 output, unchanged tap order/rounding.
  Host-gated on an even lattice, even pitch and even u4a layer stride;
  `VSFEEL_NLMEANS_PAIR_X2=0` restores the scalar kernel for one release.
  Bit-identity of both kernels on identical inputs is pinned by
  `tests/test_nlmeans.py::test_nlmeans_two_thread_path_matches_the_scalar_path`.
  ABBA `--repeat 3`, n=12: UV 428.5 → 452.2 fps, Y 131.1 → 141.4 fps
  (knlmvk flat at 228.2/77.2). On an RX 7900 XTX it is +4.1% UV and +2.7% Y
  (same-session ABBA, 1080p16 d=2), and +4.1% on f16 UV, so it is not
  NVIDIA-specific.
- **2026-11-18 — the vertical box-sum preloads its window in registers
  (+10.0-10.8% UV, +13.0-13.2% Y, 1080p16 d=2 a=2, RTX 5060 Laptop / GB206).**
  Phase 3 mapped a thread to strided rows and re-loaded the 9-tap window from
  `hsum` for every output (54 scalar LDS loads per thread per entry at s=4;
  -74% on the new mapping, 0% at s=0). Each thread now owns a consecutive run
  of 6 rows and preloads the 14 `hsum` values once; each output still adds its
  taps in ascending hsum row, so the result is bit-identical. Same-session
  ABBA, `--repeat 3`, n=12, knlmvk flat (0.999-1.017x): `channels=UV`
  387-391 → 428-433 fps, `channels=Y` 115.8 → 130.9-131.1 fps. Gated to NVIDIA:
  on an RX 7900 XTX the preload measured 1079 vs 1319 fps UV and 263 vs 333 fps
  Y (same-session ABBA, 1080p16 d=2, 18-21% slower), so RDNA3 keeps the scalar
  reload; `VSFEEL_NLMEANS_WEIGHT_PRELOAD=1` re-enables it. Both mappings are
  pinned bit-identical by `test_nlmeans_weight_preload_matches_the_scalar_reload`.
- **2026-11-18 — the 32 MiB floor planned batch 1 on small-cache parts
  (+15.5% Y, +2.0% UV, 1080p16 d=2).** The "fit the cache" rule has no solution
  at 32 MiB — even batch 1's live set (acc + window + ring) is ~62 MiB — so an
  unknown part degenerated to batch 1 (62 rounds at d=2, ~3x the accumulator
  re-traffic), which is also why 96 MiB "worked" there: the fallback was never
  a solution, only a smaller wrong answer. An unknown part (cache-table miss)
  now plans the tuned 96 MiB round instead, known-table parts are capped as
  before, and a plateau runs 128-224 MiB for tuning. Same-session ABBA
  `--repeat 3`, n=12, `--filter nlmeans --gpu-cache-mb 4096 --cache-frames 400`:
  `channels=Y` 100.25 → 115.83 fps, `channels=UV` 384.75 → 392.60 fps.
  Output scheduling changes only; the suite is bit-identical (210 passed).
  Supersedes the 32 MiB floor in the 2026-11-07 entry below.
- **2026-11-17 — UV pair tiles (+8.7%, 1080p16).** The chroma window packs {U,V}
  into one 32-bit element, halving the weight and accumulation loads; compose
  packs once, and the values, tap order and `precise` multiply are unchanged, so
  output is bit-identical. **282.1 -> 306.8 fps** (ABBA n=20, knlmvk flat).
  Measured +0.4% on the RX 7900 XTX, so it ships on every vendor.
- **2026-11-16 - the temporal window's planes are staged per frame (+135%,
  1080p16).** Compose reads every `(clip, channel, layer)` plane once per frame
  and the same read of a private copy measured several times faster on an
  RTX 5060 (mechanism unnamed), so the read, not the sweep, dominated. Each
  plane is now copied once per frame into filter-owned device-local memory and
  the address table points at the copy (`vkCmdCopyBuffer2`, one COPY->COMPUTE
  barrier). Same-session ABBA, `--repeat 3`, n=12, `--filter nlmeans`:
  **122.2 -> 286.6 fps**; knlmvk 225.4 in the same session, also fed in place.
  The copy costs 1.7% on the RX 7900 XTX, so staging is NVIDIA-only by default
  (see `notes/BILATERAL.md`). `VSFEEL_NLMEANS_STAGE=0` restores the in-place
  read.
- **2026-11-07 - the live set and the sweep tables are bounded at creation.**
  Two allocations were unbudgeted. One weight+acc round (ring + accumulators +
  window) is now checked against an eighth of the VRAM allowance, so a device
  that cannot host even batch 1 fails at creation with the three components
  named instead of on every frame; the comparison is the per-frame rule, not the
  96 MiB cache target, because the supported 4K f32 `d=2` case is a 317 MiB live
  set whose window alone is 159 MiB. And the `m=0..d` sweep tables grow as
  `d^2*a^2` (215.8 MiB at `a=64, d=16`, of which one variant is read per frame),
  so they are rejected when they exceed a thirty-second of the allowance capped
  at 64 MiB. The VRAM banner now names every buffer it sizes: ring, window, `u2`,
  `u5`, the address table, the tables (with `wq`/`aq` split) and the cache the
  round target came from.

- **2026-11-07 - the round target follows the part's cache.** The 96 MiB target
  is the 7900 XTX's Infinity Cache, and the only adjustment was `vram/16`, which
  never bites on a real card: a 32 MiB-cache part still planned a 96 MiB live
  set and re-read the ring from DRAM, the exact failure round sizing exists to
  fix. It now goes through `vsfeel_llc_budget` (the PCI-ID cache table in
  `src/core/vsfeel.h`, the same one DFTTest's stripe ring uses): the tuned 96 MiB
  capped by the cache, floored at 32, then `VSFEEL_NLMEANS_RING_TARGET` (MiB)
  and the VRAM `/16` allowance on top, with the cache printed in the banner. On
  the target nothing moves (cache 96 MiB -> target 96, batch 3 at 1080p u16
  `d=2`); a 64 MiB-cache part drops to batch 1-2, which is unmeasured here but
  is the same "fit the cache rather than stream it" trade DFTTest measured at
  -46% for a ring over its cache.

- **2026-11-07 - a 24-row tile is measured and rejected.** The shipped 48-row
  tile needs 17,168/18,240/19,344/20,480 B at `s=5..8`, over core Vulkan's
  16 KiB floor; a `VRT_RESULT=3` shape (24 rows, 12,800 B at `s=8`) was built
  and A/B'd as both a portability fallback and an occupancy lever (5 resident
  workgroups instead of 3). It loses: 1.9% at `s=6` (1020 vs 1001 fps) and
  14.8% at `s=8` (946 vs 806 fps), `d=2 a=2 h=0.2` 1080p UV16 medians of 12,
  because the extra halo work outweighs the occupancy. The shape was removed
  once vsfeel adopted 32 KiB of workgroup memory as its design floor (no
  Vulkan 1.4 part ships 16 KiB), so `VRT_RESULT` is a constant again. Its A/B
  did surface a real fix, kept: the u16 load is `precise` (below).

The pre-R80 design and every round that shaped it, kept for the mechanisms:

- **2026-11-01 — round sizing was past the Infinity Cache.** The f32 ring's fixed
  128 MiB budget made a round's live set 130 MiB+, so the accumulation re-read
  every weight plane from DRAM; sizing the round to the 96 MiB cache and taking
  the weight tile to 32x48 gave luma 249 → 330 fps and chroma 1042 → 1271 fps
  (jpbd 1080p u16, graded medians). A unorm16 ring measured +2% on luma and lost
  on chroma, so the ring stays f32.
- **2026-11-01 — the `channels` comparison is portable.** `strcasecmp` is
  POSIX-only, so an MSVC build of the filter failed; the call sites now use a
  local `iequals` that selects `_stricmp` on Windows. No behavior or perf
  change.
- **2026-10-18 — f16 io shipped; full-fp16 internals rejected.** The half window
  measured +3.5% over u16 and +12.2% over f32 (default: resident GPU input, no
  download, 3000 frames, medians of 3). The probe that also narrowed the ring,
  accumulators and LDS tiles measured +10.4%, below the 30% bar that would have
  paid for its accuracy loss, so weights/accumulators/LDS stay f32 and half is a
  storage width. The plain fp16 ring's own accuracy failure is the banner's
  earlier round.
- **The R80 port's scoreboard is void.** It read 1082.9 → 1080.3 (CPU cache) and
  1065.9 → 1083.4 (`--download`) fps against the pre-fix benchmark harness
  (`notes/METHOD.md`); the same-session deltas it carried (−0.2%, +1.6%) stand.
  The banner's table replaces the absolute numbers.
- **R80 port** (`src/filters/nlmeans/nlmeans.cpp` 1818 → 1295 lines). Deleted: the slot pool
  (`CacheSlot`, `res_token` holders, `writer_token`/`writer_count`,
  `cache_cv`, the all-or-nothing acquire), host compose into per-stream staging,
  the ReBAR staging option (`VSFEEL_NLMEANS_HD`), per-stream
  `u1z/u2/u4a/u5`/command pools/fences/descriptor sets, the host download
  memcpy, the `submit_count`/`submit_cv` cross-submission handshake, the
  per-stream queue assignment and the 512 MiB slot budget.
- **Speculative out-of-bounds loads (correctness).** Anything selected by `?:`
  — the zero-border candidate, the out-of-frame cell, the mirrored weight — was
  if-converted by ACO into an unconditional load. `PhysicalStorageBuffer`
  accesses get no robust-buffer clamp (and the ring read did not behave as if
  SSBO reads did either), so a far-negative index read unrelated VRAM:
  nondeterministic garbage and periodic device recovery, worst at
  `a=64, d=16, 640x360` where the search reaches 64 px past the frame. A
  determinism probe (same config, same process) separated it from the fp16
  weight envelope. Fixed by clamping the index; the compose pass then removed
  the whole class by giving the sweep a zero margin again.
- **Address-table write fence.** A host-written table in the VRAM BAR is
  write-combining; `store_fence()` before submit.
- **Slot-direct cache + reservation tokens** — a shared pool of padded
  per-(clip,frame,channel) tiles with holder tokens, filled by the host. Worth
  ~1.4x over vszipcl pre-R80; superseded by the core's frame cache.
- **ReBAR upload staging (+7.7%)** — the pre-R80 per-stream staging was
  host-visible VRAM so the host compose wrote VRAM directly.
- **Kernel levers (measured, still shipped).** Exact per-instance LDS sizing
  via spec-constant array dims (+13% weight batch); native u16 io (+14%);
  interior/border tile split with batched loads and no per-cell checks in the
  interior (+32%).
- **fp16 weight ring ×4096**: unscaled weights <6e-5 lose mantissa bits
  exponentially, so `w*4096` on store and `1/4096` on load replaced them; drift
  measured ≤5 LSB / ~1e-4 on the old clip, up to ~180 LSB on real content at
  `a=64` (superseded by the f32 ring above). `finish_sample` returns the centre
  sample on a zero total weight instead of 0/0; that fallback stays.
- **Boundary/rclip fixes**: the guide half's slot table used the full-window
  stride when `n < d` and read past the vector (fixed key offset), and holder
  identity is a per-reservation token, not a frame index.
- **Validation hardening (no perf change).** `h` is rejected unless finite and
  > 0: `+Inf` drove `h2_inv_norm` to 0 and turned the filter into a plain box
  mean where the reference errors. `VSFEEL_NLMEANS_PACK` and the ring-budget
  default are clamped so the weight dispatch's Z — one table row per sweep
  entry, two when the temporal offset is non-zero, so up to `2*qb*pack` — fits
  `maxComputeWorkGroupCount[2]`; a tiny frame could pass the guaranteed 65535 on
  the default alone. The unreachable `any_process` early return is gone (every
  plane0/channels combination processes at least one plane).
- **GPU-trace stage labels.** The probe wrote three stamps per round but the
  summary consumed two, so "weight"/"acc" rotated over weight, acc and the
  inter-round gap and the batch count printed 1.5× the rounds. It now consumes
  three (weight start/end, accum end) and reports the gap separately.

## Open work

- **A packed two-pixels-per-lane half2 sweep is the only untried f16 form.**
  Every half variant tried so far narrows storage only and ACO emits scalar
  `v_fma_f16` (see Performance), so the FMA rate never moves. Packing two output
  pixels per lane in `half2` could reach `v_pk_*`, but the accumulator's range
  (hundreds of thousands at `a=64, d=16`) and the weight ring both need scaling,
  and the u2/u5 interleave has to be repacked. Estimated as a rewrite, not a
  tweak.
- **Subgroup-shuffle box sums** to cut LDS phases (complex). On AMD a shuffle
  lowers to `ds_bpermute`, i.e. the same LDS pipe the box sum already saturates,
  so this trades one LDS instruction for another rather than relieving it.
- **Vectorise the horizontal box sum for `s=0/1`**: their union's head and tail
  overlap (s=1) or collapse (s=0), so they keep the scalar loop; a dedicated
  pattern would cover them.
- **Incremental window cache**: copy only newly-entered layers instead of
  rebuilding the whole window, if a large-`d` workload ever makes the copy
  matter.
- Residual kernel gap vs vszipcl: cooperative-matrix (WMMA) box sums and launch
  structure.

### Do not retry

- **Output staging.** 1.00x on an RTX 5060: the `finish` stores are already
  coalesced, so the bulk copy is pure added work.
- **A 64-wide weight tile.** The weight pass runs 32 columns per workgroup and
  the halo plus the row sums are its measured floor, so a 64-wide tile looked
  like the last unswept dimension: its per-output cells fall from 2.625 to
  2.479. Built (`-DNLM_BX=64`, one module per depth, the box-sum indexing
  generalised to any width) and measured, it is **6.5% slower** with
  `channels='UV'` (1229.9 vs 1315.3 fps) and **7.0% slower** on luma (316.4 vs
  340.3) at 1080p u16, ABBA n=12. The tile is 30,464 B at s=4, which drops the
  device from four resident workgroups to two, and that costs more than the
  5.5% of cells it saves. A wider tile would have to keep the LDS under the
  four-workgroup step, i.e. shrink the row count at the same time, which is the
  VRT ladder the notes already swept.
- **Composing only the layers a boundary frame reads.** A frame within `d` of a
  clip boundary reads `2m+1` layers but the compose pass copies all `2d+1`.
  Dispatching per (clip, channel) with the tile base in the push constants and
  `z = 2m+1` measured **flat on the arm built to show it** (a 16-frame loop at
  `d=16`: 38.64 vs 38.73 fps) and **2.3% slower** on a 200-frame cache
  (38.85 vs 39.78), so the copy it saves is smaller than the extra dispatch
  costs. At 1080p u16 one u16 luma layer is 4.2 MB, so even a 33-layer boundary
  copy is under 1% of that frame's 26 ms. The window copy is not the lever.
- **Full-half internals** (ring + LDS + accumulators): +10.4% vs the shipped
  mixed path, and the ring alone is +10.6%, so the LDS/accumulator half reach is
  slightly negative (mechanism in Performance). Do not retry without a shape ACO
  packs into `v_pk_*`.
- **Buffer-reference reads in the sweep kernels** — measured −10% on 1080p
  `channels='UV'` (mechanism above). The compose is cheaper.
- **Compile-time `-DNLM_S=4`**: within noise of the spec-constant version.
- **wave32 required-subgroup-size pNext**: no effect here.
- **Manual straight-line unroll of the distance loops**: no effect.
- **Ranked-intermediate depth cut** (BM3D's per-window-list win): no
  application — NLMeans has no top-k or candidate list.
- **Grouped all-weights-first**: BROKE correctness — the u4a ring is reused by
  every batch; the interleaved W→A barrier order is load-bearing.
- **Run-merging** (one WG sweeping consecutive-i displacements with
  LDS-resident union tiles): neutral; the warm weight kernel is ALU/LDS/barrier
  bound, not load bound.
- **A narrower weight ring does not pay: unorm16 measured +2%.** A weight is
  already in [0,1] with a clean ≤0.5 LSB bound, and the round it funds doubles
  the batch (luma 3 → 6, chroma 19 → 39), but accumulation is bound per
  entry-pixel, not by ring bytes. The accuracy cost is not worth it; f32 stays.
- **A bigger round than the cache allows loses.** Past the 96 MiB live set the
  accumulation re-reads the round's ring from DRAM: luma batch 5/6/8 measured
  272/263/247 fps against 293 at 3-4 (400-frame screen). The old note's
  "pack=2 tied, 4/8 lost" was the fp16 ring at the fixed 128 MiB budget. The
  10-binding push-descriptor layout is bounded by `maxPushDescriptors` (checked
  at layout creation; the per-stage pool limits do not apply to push
  descriptors), which RADV reports at the minimum of 32. The ring target is
  capped by the core's VRAM limit, so a smaller allowance plans a smaller round.
  On an RTX 5060, raising the unknown-part fallback from 96 to
  128/160/192/224 MiB measured 119.9/123.4/124.8/125.1 luma fps against 116.5
  at 96, inside the spread; it stays 96 without a cross-cache-class test.
- **Input staging off for the f16 widen path.** 340.8 in-place vs 334.2 staged
  fps on an RTX 5060 (`VSFEEL_NLMEANS_STAGE=0`), inside the ±9% spread.
- **`a=64, d=16` hard-recovers the GPU when the device is shared** — a
  co-scheduled weight sweep is the trigger, not an OOB or a timeout. Do not run
  it beside another GPU client; `-n 8 --dist loadfile` keeps it serial per file.

## Debug env vars

Flags are `VSFEEL_NLMEANS_<FLAG>`.

- `VSFEEL_NLMEANS_TIMING=1` — per-frame host stage split (acquire/record/submit).
- `VSFEEL_NLMEANS_GPUTRACE=<frame>` — one-shot per-batch GPU timestamps
  (default 100; the value is the first traced frame).
- `VSFEEL_NLMEANS_PACK=N` — entries per weight+acc round (default: the largest
  that fits the round target; clamped 1..16384 and the device's Z limit).
- `VSFEEL_NLMEANS_VRAM=1` — creation banner with ring, window, `u2`, `u5`, the
  address table, the sweep tables and the cache the round target came from.
- `VSFEEL_NLMEANS_RING_TARGET=<MiB>` — override the round target (default: the tuned 96 MiB, capped by the cache table; a table miss gets the tuned plan).
- `VSFEEL_NLMEANS_STAGE=1|0` — stage the window's planes per frame, or read
  them in place (default: the device row; `VSFEEL_STAGE` sets it for every
  filter).
- `VSFEEL_NLMEANS_WINCACHE=1|0` — compose only the layers the window ring does
  not already hold, or rebuild the whole window every frame (the A/B arm, and
  the fallback when the ring does not fit).
- `VSFEEL_NLMEANS_PAIR=1|0` — pack the UV window tiles as 32-bit pairs, or use
  scalar tiles (default: on for 16-bit UV).
- `VSFEEL_NLMEANS_PAIR_X2=1|0` — two pixels per accumulation thread, or the scalar kernel (default: on where the lattice, pitch and u4a layer stride are even).
- `VSFEEL_NLMEANS_WEIGHT_PRELOAD=1|0` — preload phase 3's hsum window in registers, or re-load it per output row (default: NVIDIA).
- `VSFEEL_DEBUG`/`VSFEEL_TRACE` and `RADV_DEBUG=asm|shaderstats` as elsewhere.
