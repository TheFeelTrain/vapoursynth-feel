# BM3D — notes

**shipped.** Vulkan port of mawen's CPU V-BM3D (`reference/VapourSynth-BM3D`); output
differs from any CUDA-matcher build in tie order only. Oracle is `bm3dvk2`
(HolyWu's Vulkan port of the same code).

- **Agreement with the CPU source is exact except its tie order.** Reference-only
  groups (`th_mse=0`) agree to 2.4e-7 (1080p, r=0). Over 32400 reference blocks
  (frame 28885, r=0, bm_range 9, step 8) both matchers take the same candidate
  multiset with zero ranking differences; 2088 blocks differ only in which
  equally-distant candidate `partial_sort` kept. The SSD follows the CPU's
  accumulation order but not its rounding (ACO fuses the multiply-adds), so
  ~1/3 of candidates differ by 1 ulp; that is deliberate, see `precise` below.
- The matcher is graded coordinate-for-coordinate against a scalar CPU model
  (`tests/bm3d_oracle.py` + `VSFEEL_BM3D_MATCHTRACE`), 26 configs.
- Every plane of a color clip is denoised: one entry per plane, or one joint
  4:4:4 entry under `chroma=True` whose groups come from luma. A plane below its
  sigma threshold is a bit-exact source copy; all planes below it and the filter
  is the source clip (validation still runs first).
- `th_mse` (8-bit MSE, inclusive, 0 = reference only) defaults to
  `sigma[0]*80 + 400` basic and `sigma[0]*10 + 200` final.
- u16 and f16 are the same filter: every depth runs float arithmetic, a 2-byte
  sample is widened once into the ring and the store returns to the native type,
  so no `depth()` node is needed.

Scoreboard — 1080p jpbd, `tools/benchmark.py -f bm3d`, harness defaults
(sigma 0.7, radius 2, bm_range 9, ps_range 4, block_step 8), 5 s window,
medians of 3, default (resident GPU input, no output download):

| arm | fps | |
|---|---|---|
| vsfeel | **1288** | mawen matcher, per-frame accumulators |
| vsfeel, 16 bit in | **1310** | same kernels, half the io bytes |
| vsfeel, f16 in | **1316** | same kernels, half the io bytes |
| bm3dvk2 | 1033 | |
| bm3dvk | 264 | fixed 8-member groups |
| vszipcl | 124 | |

**1.25x the faster reference**, but not on equal work: they always group eight
while the default threshold accepts ~80% of candidates.

## Implementation

One file per job: `bm3d.comp` (match/group/filter), `bm3d_agg.comp` (normalize),
`bm3d_copy.comp` (widen into the ring), `bm3d_opp.comp` (RGB<->OPP). Details not
here are in the code; this section records only what a reader cannot infer.

- **Depth is transport only.** The ring, accumulation and arithmetic are f32 for
  u16, f16 and f32. `bm3d_copy` widens on the way in (gain 1/65535 less the chroma
  neutral for integers, exact for halves); only the store is depth-specific (u16:
  the reference's `Float2Int` with its clamp; f16: round-to-nearest; f32: exact).
  The f16 arm is bit-for-bit the f32 arm up to that store (worst 2.85e-4 on the
  losslessly widened clip, one half step — the aggregation's ~3e-8 jitter crossing
  a half tie; bm3dvk2 grades as the oracle only on that widened clip, not its
  half-precision path).
- **Range follows each frame's `_Range`** like the CPU reference (`bm3d.cpp`):
  full spans the whole code range, limited is 219/224 with 4096 luma/RGB and
  32768 chroma offsets; f16 is already in the reference's float domain.
- **Entries.** One per processed plane, or one over all three of a 4:4:4 clip
  under `chroma=True`. An entry owns a source ring `[slot][clip][plane][h][stride]`
  and an accumulator ring `[slot][plane][2][h][stride]`; planes in an entry share
  geometry, so the plane stride is a spec constant (1 per-plane). Per-plane
  `sigma`, `radius`, `block_step`, `bm_range`, `ps_num`, `ps_range` inherit; the
  frame requests the widest entry's window and the shared rings are sized for it.
- **Search.** The reference block is group index 0, excluded from the current-frame
  scan by origin. Each neighbour frame is searched over the union of its clipped
  predictive windows, each origin once (matching the CPU's `GenSearchPos`/`unique`):
  for `PS_NUM <= 2` the uncovered rectangles are precomputed in shared memory; above
  that, ownership is tested per candidate. Every candidate gets a direct SSD
  against the same fixed reference patch — shifted-column reuse is invalid and
  changes ranks. A frame keeps its best eight qualifying candidates in
  `(error, y, x)` order; only its first `ps_num` seed the next frame, and both
  temporal directions restart from the current frame's seeds.
- **Selection is the global top-K by `(error, y, x)`.** A three-round
  `subgroupShuffleXor` tournament leaves identical copies in every lane, so there
  is no LDS round trip or head table; the merge is stable where `partial_sort` is
  not. Per-lane lists are 8 deep in registers (`pe`/`pxy`), one sorted list per lane
  updated by a single compare-exchange per slot. The seeds live in shared memory
  because every lane reads all of them (a register array indexed by a runtime count
  would spill). Eight is the floor: a neighbour's candidates 3–8 join the final
  group. The combined group list (`ge`/`gxy`/`gz`) is the one private array whose
  index is not a compile-time constant; it stays per-lane (shared is 2.6x slower
  on Ada, see Performance).
- **The group keeps concatenation order until it overflows past eight**, then keeps
  the reference plus the best seven of the tail. Each frame's list is consumed
  best-first and an overflowing group's tail is sorted, so the loop stops at the
  first entry that cannot beat the tail's worst.
- **Filtering follows the CPU**: strict `|c| > thr` with no exempt coefficient,
  weight one when every coefficient was thresholded away, Wiener
  `ref^2/(ref^2 + sigma^2)` with its `den > 0` fallback, and
  `1/max(FLT_EPSILON, sum coeff^2)`. The group-axis transform is a scaled DCT-II
  (tables for N=1..7, fast butterfly at N=8, `A^T A = 2N I`); threshold and Wiener
  shrinkage use `sigma * sqrt(N/8)` and inverse gain `1/(512N)`. Each plane's sigma
  is the CPU's `2.7*norm*64/255` (final `norm*64/255`); norms come from the
  reference's resolution-selected matrix (SD smpte170m, HD bt709, UHD bt2020nc, or
  `matrix=`). In this kernel's `A = D^-1 F` domain the CPU's per-DC-axis threshold
  collapses to a uniform one; count only the 64N real coefficients and zero unused
  members rather than addressing them. RGB is converted to opponent space inside the filter
  (`bm3d_opp.comp`); aggregation stays in OPP.
- **Temporal order is a cursor.** A centre frame searches only real frames
  (`zlo = max(0, r-m)`, `zhi = min(2r, nframes-1-m+r)`). Each group member's filtered
  patch is scattered into the frame it was taken from; the accumulator is a numerator
  plane plus a per-block denominator plane (one weight per block at its top-left),
  and `bm3d_agg` divides by a separable `BLOCK x BLOCK` box sum of block weights in
  one normalize. Per-block weights replace two atomics per pixel: the estimate's
  0.40 ms was transform plus two atomics (CAS arm +0.66 ms/frame bounded them),
  and one weight add per block removed half. One command buffer per request
  (scatter, normalizes, source copies).
  A request the cursor cannot reach (seek, or a frame it has passed) uses a private
  one-window ring with `focus` set. A forward seek re-anchors the cursor to
  `n+1-r` unless a pending frame inside `kMaxJump` (=24) would be stranded. A
  backward seek moves it after `kRewindAfter` (=4) requests in a row with none
  waiting at or past it; moving sooner lets two alternating readers thrash it.
- **A request may only fetch what it asked for at `arInitial`.** Advancing the cursor
  fetches the sources not yet copied *and* the centre frame of every older pending
  request it finishes on the way, so both must be at or above the request's lower
  bound; otherwise it runs isolated and the older frame waits for its own request.
  The range reaches back to the oldest pending request, not to the cursor: with
  none older a frame asks for its own window, so a broken source elsewhere cannot
  fail it. Requests queued behind a failing one still share its fate once.
- **A failed frame restarts the cursor, it does not poison it.** `restart_cursor` only
  clears the slot tags and counters; every slot is zeroed or copied again before use,
  in a later submission on the same queue behind a full barrier, so it needs no wait
  for work in flight. An abandoned recording never runs, so nothing on the GPU needs
  undoing. `arError` drops the request from `pending`, or the cursor waits for it.
- **Rings.** Accumulator ring `2*max_radius+1` slots (capped by clip length), keyed
  by frame index, zeroed on assignment and reused only after retirement; every entry
  uses that floor, so a spatial plane stays live until the widest window completes.
  Source ring `2r+3` (radius 0: private per-frame slots). Radius accepts 0..16.
  Radius 0 sizes its private rings for the exec pool's four frames
  (`kInflightFrames`); two frames put the host at the GPU's pace. Persistent
  allocations share a quarter of the core's VRAM allowance — an oversized temporal
  config fails at creation — and the finished-frame cache (40 frames max) claims
  the rest via `vsfeel_cache_claim`, polls at frame boundaries, and shrinks or
  regrows as the grant moves. Entries reserve cache capacity atomically across
  entries: one at a time deadlocks concurrent colour runs (~40%, entry 0 vs entry 1).
- **Atomics.** Estimation uses hardware buffer float atomics where the device
  reports `shaderBufferFloat32AtomicAdd` (`VK_EXT_shader_atomic_float`; the plain
  load/store/exchange bit is not enough), else the reference's `atom_add_f` CAS
  loop (`-DNO_FLOAT_ATOMICS`; `VSFEEL_BM3D_CAS=1` forces it). Both arms declare the
  accumulation buffer `coherent`. There is no cheaper fallback (shared atomics
  cannot help: a group's patches land anywhere). The CAS loop's retry bound counts
  the temporal centres (`8*(2*radius+1)*cells^2`, `cells = ceil((2*bm_range+8)/block_step)+1`);
  creation rejects a config whose bound exceeds `UINT32_MAX` in uint64, so no
  `shaderInt64` variant is needed (comment in `bm3d.cpp`).
- **Device pairs come from `src/core/vsfeel_devices.h`** (patch home / fused-vs-split
  / estimate-in-LDS / four-row item). AMD RADV: fused, shared patch, four-row item.
  Ada, Ampere, Blackwell: split, LDS estimate, shared patch, four-row item.
  Turing: register patch (+11.1%), split, LDS estimate. Unmatched parts keep the
  conservative pair. `VSFEEL_BM3D_*` overrides apply on top.
- **`extractor_exp` rounding must stay under `precise`** (`bm3d.comp`): `(x + E) - E`
  pre-rounding per addend. RADV folds the pair to `x` when E is a known spec
  constant, so the `precise` qualifier is load-bearing; the 1-ulp SSD divergence
  from the CPU is the deliberate price (~8 ALU ops/row to buy back ~10% of the tie
  floor). A future walk over the SSD must pin its rounding rather than match the
  shipped arms.
- **Degenerate paths.** `sigma < FLT_EPSILON` copies a plane through; with no plane
  above it the filter is not built. Validation runs before that shortcut:
  `extractor_exp` in [0, 127], `th_mse` finite and non-negative (saturated to
  `FLT_MAX` when it does not fit a float, raised to `FLT_TRUE_MIN` when a positive
  value underflows — spec constant 17).
- **Submission.** Everything records through the exec pool; the filter owns no pool,
  timeline or fence. Radius 0 records one submission per frame
  (`VSFEEL_BM3D_SPLIT=0` collapses its chunks). Cross-frame handoff is one full
  pipeline barrier emitted for the first processed plane (later planes are disjoint);
  radius 0 uses private slots. R80 API: `clip:vnode:gpu` in/out with `ffGPUOutput`;
  an unprocessed plane is shared from the centre frame.

## Performance

Current-frame mechanisms only; superseded numbers live (at most) in Historical.

- **Search is instruction-bound, not bandwidth-bound.** The per-candidate loop is
  ~309 instructions (SSD 45%, insert 27%, addressing 9%, waits 6%, `s_delay_alu`
  14%); every per-candidate piece is if-converted, so the warp pays the insert
  whenever any lane passes, and `gpu_busy_percent` reads 100%. Marginal cost is
  ~0.003 ms per candidate per lane with a ~1.4–2.0 ms intercept at tiny windows.
  Do not unroll the walk: wider unrolls only raise registers (1-wide 168 VGPRs /
  9 waves beats 2-wide and 4-wide, both 192/8, in interleaved A/B).
- **LDS is a trap here.** Three attempts to move kernel-live data into shared memory
  raised VGPRs 216 → 240, dropped occupancy 7 → 6 waves/SIMD, and lost 5–90%: the
  cost is dynamic LDS addressing, not traffic. The reference patch in shared memory
  cost 8–10% on RADV (952.8 vs 879.1 fps, ABBA n=12) and the group arrays 5.8% even
  while cutting VGPRs 192 → 144, though on Ada the group move is 2.6x worse. The
  winnings came from reducing the data (see Implementation). Exception: the
  estimate group in LDS is what makes the split the Ampere/Ada/Blackwell pair.
- **The four-row item walk** loads each source row once for four vertically adjacent
  candidates and, with the shared patch, each patch row once per item; rows past
  the bottom read the source ring's four-row tail (`kSrcTailRows`) and are dropped.
  On the 7900 XTX it took the kernel 0.744 → 0.688 ms (1223 → 1288 fps) inside the
  1163 → 1288 fps window-subtraction round; on the 5060 it took 273.05 → 321.84 fps.
- **Estimation launch shape comes from the device, not a fixed warp.** The
  specialization constant starts at two waves (64 threads at subgroup 32; a one-wave
  CTA can be capped by CU workgroup slots) then clamps by invocations, subgroup
  budget and per-group LDS. RDNA3 gains little (the register file binds first):
  64 vs 32 threads +0.6%, 128 +0.9% (ABBA, jpbd 1080p, 1000 frames x3).
  `VSFEEL_BM3D_WORKGROUP` forces.
- **Widen at copy time; a u16 ring is a pessimisation.** The SSD re-reads each source
  sample once per candidate origin out of an L1-resident window, so halving the
  bytes saves no DRAM traffic while the load path doubles (+3% at 1080p when widened
  at copy time). f16 is the same io-only win and inside the noise at the benchmark
  config (f16 972–978, f32 960–973, u16 970–974 fps, 1000 frames x3): the ring and
  accumulator stay f32. Narrowing the transport ships; narrowing the processing
  mode does not (see Open work).
- **A forward seek re-anchors the cursor: 249 → 643 fps** (10 frames at 0 then
  500..2999 looped, 1080p f32, r=2, 5 s x3). Without it every later frame recomputed
  a full window; unconditional re-anchoring strands vspipe's prefetch batch
  (1169 → 793 fps), so it is gated on no pending frame inside `kMaxJump`.
- **A backward seek moves it too: 5.0 → 1.2 match passes per frame** over the first
  100 frames (r=2; 9.0 → 1.4 at r=4), linear unchanged at 1.01. Two positions read one
  or two frames at a time stay at the old 3.0; runs of four or five frames with
  nothing in flight at the other position are the worst case (+31% passes at r=2,
  +37% at r=4), and runs of twelve or more are cheaper than before.
- Color costs the planes: 4:2:0 is 1.5x the luma-only estimate/source footprint and
  4:4:4/RGB 3x, inside the same `maxStorageBufferRange` budget.

## Historical

Dead ends and superseded mechanisms only. One or two bullets each; the replacement
is named. Correctness-only rounds with no surviving mechanism are omitted — their
fixes are visible in `src/` and pinned by tests.

- **2026-12-15 — r4: windows subtract, four-row item ships.** Earlier-window marking
  became shared `PS_NUM <= 2` uncovered rectangles (+4.5% per-candidate); the
  shared-patch four-row item took the 7900 XTX to 1288 fps and the 5060 to
  321.84 vs 273.05 fps (+17.9%), merging it into the Blackwell profile. The item
  mask that preceded it lost 3.6% and is gone.
- **2026-12-09 — the 5060 keeps the GB206 patch arm; the 5090 follows Ada.** The
  5090 (GB202) measured Ada-like; the 5060 Laptop (GB206, 0x2d19) measured the
  opposite (+7.2%, 237.5 → 254.5 fps, 1080p f32, ABBA n=12). Both now point at the
  Ampere/Ada/Blackwell profile; GB20x stays Ada.
- **2026-12-08 — Turing's row is measured, and it follows Ampere.** 2080 Ti
  (TU102, 1080p u16, sigma 0.7, r=2, 3 s ABBA x3): register patch beat shared
  (+11.1%), split beat fused (-6.1%), LDS estimate beat registers (+32.2% with the
  shared patch on, +38.5% re-graded alone), staging noise. Hence the Turing profile
  in `vsfeel_devices.h`.
- **2026-12-05 — Ampere and Ada take the split pair with the group in LDS.** Fused
  is 1.70 ms/frame against 1.03 + 0.40 split on a 3080 Ti (1080p f32, two interleaved
  2x3 s rounds). Supersedes the earlier "split is a RADV loss" reading: the arch row
  decides, not the vendor. Launch width 256 lost 68%; 32 vs 64/128 was within 0.4%.
- **2026-10-10 — split on RADV loses** (RADV ABBA 800f×3 n=12: 950.5 vs 824.9 fps,
  −13.2%; still 3.3% slower, 1057 vs 1023, with the estimate a no-op — RADV re-reads
  the group the fused kernel keeps in registers; handoff-barrier narrowing changed
  nothing). Superseded per-vendor by the arch row above; do not force
  `VSFEEL_BM3D_SPLIT_KERNEL=1` on RADV.
- **2026-12-05 — one 32-lane warp per block (`VSFEEL_BM3D_MATCH_WARP`) is a dead end
  (-33%).** The walk is instruction-bound, so the decomposition gains nothing, while
  the merge it forces is not amortised: search 0.795 → 1.560 ms, A/B 658.1 → 440.4 fps
  (1080p f32). Gate retained for A/B only.
- **2026-11-16 — the reference patch's home is an arch choice; Blackwell inverts it
  (+7.2%, 1080p f32).** Non-RADV took the shared patch from one Ada measurement; on
  GB206 per-lane registers are faster (237.5 → 254.5 fps, ABBA n=12), so the
  Blackwell row picks it. (Later merged: the shared-patch four-row item restored it
  for Blackwell, see 2026-12-15.)
- **2026-10-19 — batched and shared-buffer candidate selection; removed.** The
  register batch (eight candidates per lane, odd-even + bitonic merge) costs 24
  VGPRs and one wave on RADV (987 vs 1071 fps) and runs at 5 fps on a 3080 (the
  private-array staging that costs the patch and group-list arms their Ada runs).
  The shared-buffer variant holds VGPRs but costs ~30% on RADV (803 vs 1152 fps)
  because the four 8-lane groups must enter every pass together. The per-candidate
  insert is the selection on both vendors.
- **2026-10-10 — item-based row reuse in the search walk; removed.** One lane owned
  2 or 4 vertically adjacent candidates so a source row loaded once (64 → 36 → 22
  loads per candidate). It needed the shared patch; Nvidia screens were flat-to-
  slower and RADV small (+1.0% at 4 rows), and at 4 rows one SSD term rounded
  differently and flipped a near-tie (26 output codes apart) because ACO contracts
  `a + d * d` into an FMA per site. The oracle models the CPU's two roundings, so
  `precise` is the fix and `fma()` is not; a future walk over the SSD must pin its
  rounding. (Superseded in form by the four-row window item, 2026-12-15, which
  reuses rows across candidates in a column rather than owning them per lane.)
- **2026-10-09 — force-unrolling the fixed-trip loops is a dead end; reverted.**
  `[[unroll]]` removes the `OpLoopMerge` but buys nothing (RADV 898.5 vs 896.5 fps),
  costs build time (module 135 → 576 KB per variant) and once pushed wheel builds
  past their timeouts. A private array a backend will not promote is not a reason
  to force the frontend to unroll.
- **2026-10-09 — the group list in shared memory is a 2.6x regression on Ada;
  reverted.** With the patch already shared, moving the runtime-indexed group list
  to LDS took the 4070 default arm 232.9 → 90.4 fps; RADV was indifferent, so the
  cost is the backend's, not the access pattern's.
- **2026-10-08 — struct staging in the search walk was the Nvidia slowdown.** The
  two walk loops staged state Nvidia's backend will not promote (`int c[4]`/`int r[4]`
  and `Window`/`Walk` structs crossing the walk helpers once per candidate). Taking
  scalars and hoisting the window fields took the search alone 1.22 → 127.3 fps
  (3080, GRAYS 1080p, r=2, bm_range 9, ps_range 4, block_step 8). Scalars only (no
  struct hoist) left the structs; explicit 4-wide call sites multiplied inlined
  copies 5 → 11 and cost the Ada run.
- **2026-10-08 — the reference patch in shared memory where the backend will not
  promote it (60 → 200 fps).** The patch is a statically indexed private array, so
  the register arm exists only on a backend that promotes it; the gate is the arch
  row now, not the driver id.
- **2026-10-03 — the search's bookkeeping was the whole cost (+12%).** Fixed by
  shrinking per-candidate code, not gating it: seeds into registers, the merge to a
  `subgroupShuffleXor` tournament, candidate lists out of LDS, one compare-exchange
  per slot, and `group_add` bailing at the first hopeless entry. Each is exact.
- **2026-10-03 — the walk unroll was a mis-read, and 1-wide is the shape that
  ships.** Unrolling looked like a win against drifted baselines; re-measured with
  the unroll as the only difference, 1-wide (168 VGPRs / 9 waves) beats 2-wide and
  4-wide (192/8) by 1.6% and 2.7%. Do not unroll the walk (see Performance).
- **2026-10-02 — filtering becomes mawen's.** The kernel had kept vszipcl conventions
  (non-strict threshold, global-DC exemption, sigma rounded to `lambda * 0.75`),
  leaving a 0.0197 speckle floor against the CPU; the ported convention leaves 4e-7.
- **2026-10-02 — the matcher becomes mawen's, groups become variable length.** The
  CUDA matcher scored an origin once per window (taking two group slots), kept only
  `ps_num` results per frame, had no threshold and read clamped endpoint frames.
  All four are gone; ACO and throughput did not move (790 vs 798 fps).
- **2026-09-21 — block-match scan rounds, superseded by the mawen matcher.** Packing
  `(x, y)` into one word (3.96 → 3.72 ms) and the merge lemma survive; the depth cut
  is void (a frame contributes up to eight members). Dead ends, all at VGPR 240 /
  6 waves: the resolved group in LDS (5.36 ms), per-lane lists in LDS (7.27 ms),
  invariant centres in LDS (3.88 vs 3.72 ms). `NOSEARCH=1` cannot price the search.
- **2026-09-20 — R80 GPU API port: -4..6%, all of it the download.** A CPU consumer
  pays a full-frame DMA into cached staging (a discrete card's planes are
  write-combined); the upload is one memcpy into the frame's VRAM plane. Dead ends,
  all slower: own host staging (-12.8%), direct ring writes (a second IO path),
  cached vs uncached staging and NT stores (neutral).
- **2026-09-20 — runs where buffer float atomics are missing.** RADV gates
  `shaderBufferFloat32AtomicAdd` at GFX11, so Polaris/Vega/RDNA1-2 failed at
  creation. The `-DNO_FLOAT_ATOMICS` build runs zipcl's `atom_add_f` CAS loop,
  bit-identical at `extractor_exp=8`; cost +17% (314.8 vs 260.0 fps, 1080p GRAY32
  r=2). The CAS arm is what ships for those parts.
- **2026-09-20 — the direct-upload path needs a real ReBAR heap, not just the
  memory type.** An RX 580/Windows reports a 256 MiB aperture heap whose type looks
  usable, while staging from it failed with `VK_ERROR_OUT_OF_DEVICE_MEMORY` and
  VRAM sat empty. `rebar_available` now requires the backing heap to be a quarter
  of the largest device-local heap.
- **2026-10-03 — not taken.** Dropping the `xy` tie-break from the group-key compare
  (invalid for the temporal walk, whose union enumeration is not in scan order);
  dropping the layout-restoring transposes from the collaborative filter (moves
  the Wiener `sum coeff^2` grouping, a rounding change for ~2% of the frame);
  moving the reference patch or the group arrays to LDS (see Performance).
- **2026-10-02 — the CPU oracle was a stale build; the residual is the tie order.**
  PyPI's 10.1 predates `reference/` (upstream force-pushed the September commits
  away, so the wheel lacks the per-coefficient Wiener variance and zero-distance
  matches), which is what every unexplained CPU-comparison residual came from.
  The bounds are re-measured against the pinned commit (~2-3x tighter), and the
  same run prices the rest as `partial_sort`'s tie order. No kernel change.
- **2026-10-05 — integer chroma: the neutral code and a null binding.** A YUV
  chroma plane is centred on zero in the reference's float domain, so the copy
  subtracts 32768 and the store adds it back (the u16 arm had filtered a plane
  offset by 0.5). Chroma-only `sigma` also left plane 0 unprocessed, so the
  estimation kernel's unused destination binding was null, invalid without
  `nullDescriptor`; it now binds a processed plane's output (comment in
  `bm3d.cpp`).

## Open work

- **The search is the remaining kernel cost**, and the only one: the sigma-scaled
  threshold rejects most candidates on real content, so the filter cost behind it
  is small. The `PS_NUM <= 2` union now skips duplicate origins via precomputed
  rectangles; the `ps_num > 2` fallback still tests ownership per candidate and
  has not been measured.
- **The 2-byte copy and store are unvectorized and unmeasured.** `bm3d_copy` converts
  one element per thread and `store_result` writes one, so a 4-element copy
  (`uint64` in, `vec4` out) and a packed 8-byte store would cut their instruction
  counts 4x. The store's catch is alignment (an 8-byte guard or scalar tail) and the
  copy's ceiling is low; measure first.

## Do not retry

- **Workgroups 64/128/256**: -0.8 to -1.5% on an RTX 5060, 32 stays. (The estimation
  launch in Implementation starts at two waves and clamps by device; that is a
  different knob.)
- **A half-precision or otherwise narrowed *processing* mode.** The filter is not
  bandwidth-bound (1080p r=2: busy 100%, memory ~35%) and its compute is
  depth-independent (u16 979.4 vs f32 956.5 fps, 977.5 vs 968.5 with io removed).
  The float estimate stack cannot narrow (no f16/u16 atomics), and bm3dvk2's fp16
  mode is 16% slower here while reading half the bytes. Narrowing the *transport*
  is what ships.
- **Output staging on the aggregation** (`VSFEEL_BM3D_OSTAGE=1`, default off).
  241.7 staged vs 244.6 direct fps on an RTX 5060 (1080p f32, ABBA n=12); the
  control moved +2.8% the other way. Coalesced stores do not need a copy.
- **Emulating libstdc++'s `partial_sort` tie order.** Survivors are heap positions,
  not a positional rule; exactness needs the whole candidate sequence replayed
  through a 7-element heap (serial pass on a search-bound kernel, tied to one STL).
  Priced: a stable-sort build lands 4.4x closer to the CPU there (mean
  5.15e-5 → 1.18e-5) — that is the whole residual either way.
- **Interleaving the estimate stack's `num`/`den` arrays.** Moot now that numerator
  and per-block denominator share one frame accumulator.
- Any LDS restructure here — see the mechanism under Performance.
- `#pragma unroll`: glslc ignores it in GLSL and ACO already unrolls fixed-trip
  loops; `[[unroll]]` forces the frontend to unroll but is not worth the build cost
  (see Historical).
- A different SSD accumulation order (a running window sum, say): it decides which
  blocks match.
- An uncapped queue: uncapped is best or tied.

## Debug env vars

All flags are `VSFEEL_BM3D_<FLAG>`, read through `vsfeel.h`'s helpers; `TRACE` and
`DUMP` are cached at creation, not read per frame. Device-pair overrides
(`PATCH_LDS`/`SPLIT_KERNEL`/`EST_LDS`/`MATCH4`) follow
`src/core/vsfeel_devices.h` when unset.

- `VSFEEL_BM3D_TRACE=1` — acquire/submit/wait trace.
- `VSFEEL_BM3D_TIMING=1` — per-frame host-stage split.
- `VSFEEL_BM3D_PROFILE=1` — per-dispatch GPU kernel table at free.
- `VSFEEL_BM3D_VRAM=1` — creation-time VRAM budget and emitted cap.
- `VSFEEL_BM3D_SPLIT=0` — radius 0: one estimation submission per frame.
- `VSFEEL_BM3D_INFLIGHT=<1..8>` — radius 0: private slots for this many frames
  (default 4). Temporal rings are fixed; the isolated source ring is lazy.
- `VSFEEL_BM3D_CAS=1` — force the CAS aggregation build (A/B only).
- `VSFEEL_BM3D_OSTAGE=1` — write the aggregation through a private buffer and bulk-copy it, or store directly (default: off).
- `VSFEEL_BM3D_PATCH_LDS=0/1` — force either reference-patch arm.
- `VSFEEL_BM3D_SPLIT_KERNEL=0/1` — force fused or split estimation.
- `VSFEEL_BM3D_EST_LDS=0/1` — force the split filter's group into shared memory or per-lane registers.
- `VSFEEL_BM3D_MATCH4=0/1` — force the four-row window item or the per-candidate scan.
- `VSFEEL_BM3D_MATCH_WARP=1` — one 32-lane warp per block (dead end; A/B only, needs the split and the shared patch).
- `VSFEEL_LIMIT_VENDOR_ID`/`..._DEVICE_ID`/`..._DRIVER_ID` — tests only: pin a policy or cache row on any one machine.
- `VSFEEL_BM3D_SUBGROUP=64` — force wave64 instead of the driver's default.
- `VSFEEL_BM3D_WORKGROUP=<n>` — launch width, a multiple of 8.
- `VSFEEL_BM3D_NOSEARCH=1` / `NOESTIMATE=1` — ablation knobs; NOSEARCH is the
  matcher's reference-only path (what `th_mse=0` selects), so it cannot price
  the search.
- `VSFEEL_BM3D_MATCHTRACE=<frame>,<x>,<y>` — record and print the group the
  matcher selects for one reference block. `<x>,<y>` must be a reference-block
  origin, else a creation error. Waits the traced frame out.
- `VSFEEL_BM3D_DUMP=1` / `VSFEEL_BM3D_GPUTRACE=1` — slot dump / GPU timestamps
  (never a benchmark).
- `VSFEEL_BM3D_FAULT=<n>` — fail frame `n`: radius 0 after its reservations but
  before any command buffer (pins the private-slot release), radius > 0 by
  abandoning its recording after the cursor advanced (pins the restart).
