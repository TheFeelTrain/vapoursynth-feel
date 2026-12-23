# WNNM — notes

Status: **shipped** (performance work continues). Port of `reference/vapoursynth-zip`;
vszipcl/vszipcu never had a GPU WNNM. Everything is **f32**: three-kernel estimate
(Gram, eigen, scatter), spatial match (`ENTRY_SPATIAL`, register top-8), temporal
fused matcher (32 threads/centre) into a per-centre cache, then the same three
kernels. `group_size > 8` runs the fused solver on the cached records. `radius`
is per plane like `sigma` (short list repeats last, first defaults to 0). A
**u16/f16 clip** widens into a persistent f32 ring at the edge and narrows at the
finish (`depth`-exact, `_Range`-aware); on NVIDIA the window planes are staged
device-side, re-copied only on a slot miss (see Implementation).

| config (jpbd 1080p, `sigma=3`, 5 s medians) | vsfeel | vszip |
|---|---|---|
| chroma U/V, `radius=1` (the benchmark default) | **1287 fps** | 207 fps |
| chroma U/V, radius=0 | **1615 fps** | 408 fps |
| luma, radius=0 | **1291 fps** | 204 fps |
| chroma U/V, `radius=1`, `group_size=10` | **383 fps** | 186 fps |
| chroma U/V, `radius=1`, `group_size=16` | **164 fps** | 92 fps |
| chroma U/V, `radius=1`, `group_size=32` | 8.5 fps | 12.5 fps |
| 1080p YUV420PS defaults, **RTX 3060** (ABBA medians) | **478 fps** | 558 fps (`nss_vk`, local non-AVX2 build) |

The radius=1 row is 6.2x vszip and the temporal matcher is ~62% of it; the same
content at radius=0 runs 1.26x faster (3.96x vszip's 408 fps). On the RTX 3060
the matcher round took the defaults from 410 to 478 fps (0.72x -> 0.85x
`nss_vk`); the shipped r4 `nss_vk` binary uses AVX/BMI and SIGILLs on the
AVX-only build host, so the oracle is built from
`reference/vapoursynth-nssfactory` without host ISA flags. A wide group is
still behind the CPU reference until its fused solver gets the same treatment.

Accuracy, against vszip and against an independent f64 exact-SVD oracle
(320x240 / 640x360, `sigma=3`; max abs diff, "bad" = pixels over 1e-5):

| | vs vszip | vs f64 exact oracle |
|---|---|---|
| vsfeel (default) | 2.9e-3 (640x360) | 3.1e-5, 47 bad |
| nssfactory CPU (`nss.WNNM`, built from `reference/vapoursynth-nssfactory`) | 4.7e-3, 889 bad | same |

The port is f32 end to end.

## Implementation

- `wnnm.cpp` (host) + `wnnm.comp`: one shader module with `-DENTRY_*` variants,
  f32 internally. One workgroup per reference block on a `step` lattice at
  `min(k*step, W-bs)` on both axes (the reference's lattice walk). A u16/f16
  clip is widened at the edge (banner).
- **Spatial match (radius 0)**: one fused kernel (`ENTRY_SPATIAL`) keeps a
  sorted top-8 per lane (strict-`<` insert matching `selectTopIdx`'s stable
  `(error, scan index)` order), extracts the list with subgroup shuffles, and
  forces the centre block into slot 0. Three shapes (`SpatialKind`), one
  per-candidate sum order, so the choice cannot change a selection:
  - up to `wnnm_lane_window` floats of window (device table): one 32-lane
    subgroup per block stages it, two candidates per lane, `LANES` apart.
  - wider: 128 threads share one staged window (`wnnm_spatial_wide`); a private
    one per subgroup leaves too few groups in flight. Any subgroup of 8 lanes
    or more works: the subgroups' lists are merged by rank. A device without
    32-lane subgroups, or `NOSPATIAL=1`, takes it for small windows too.
  - past shared memory, or 128 floats per block pixel: 128 threads read the
    plane (`wnnm_spatial_far`), the reference operand included. A staged
    reference block makes every lane hit one LDS bank (6-32% slower here,
    although the temporal matcher is 15% slower without it).
  - A slot that NaN or Inf leaves empty holds a real index: `~0u` hung two GPUs.
- **Overlapping spatial blocks** (`block_step <= block_size/2`, G divides block
  and step, 2..4 block tiles/side): `ENTRY_TILE` (`-DTILE_G/_R/_S`) gives a
  16x16 thread grid of GxG tiles, shares distances across containing
  references, keeps top-8 in registers, and runs extra clamped-edge passes off
  the step grid. Fma column sums and a tile tree change rounding, so near ties
  move (tile-vs-lane 3.1e-3 max on 1080p chroma 8/4; vs vszip 5.7e-6); <2x
  reuse (8/6, 12/8) keeps `ENTRY_SPATIAL`.
- **Temporal match (radius > 0)**: the predictive search is sequential (each
  layer seeds from the previous selection; each direction restarts from the
  centre list, `ctr_xy` in `wnnm.comp`), so one kernel stops after the
  selection and publishes a record per *centre*. Each lane keeps its own
  sorted top-GS (strict-`<` insert, scan-index ties) in registers: the insert,
  take and init loops are `[[unroll]]`, without which `le[8]`/`lidx[8]` sit
  in Function storage (local memory). One candidate per lane per pass at
  consecutive scan indices coalesces the warp's block loads. `fr_tile` stays
  for `GS` > 8, a wider workgroup, or `PS_NUM` > `GS`: the next layer needs
  `PS_NUM` seeds and the lanes publish `GS`. It runs at **32 threads per
  group**; a 128-thread group left three quarters idle (1.6x at 32). Wave64
  devices take `-DWG=64 -DTFULL=64`. Where subgroup size control gives a
  32-lane wave, `-DCOH=4 -DWG=128` (`wnnm_group_q8_mo4`) packs four references
  as four cohorts per workgroup with private shared slices and `subgroupBarrier`
  /`subgroupMemoryBarrierShared`; output and arithmetic are unchanged. The
  device table's `wnnm_match_coh` (NVIDIA only; AMD RADV and
  unmeasured off) picks the arm; `VSFEEL_WNNM_NOCOH=1` / `MATCH_COH=0|1`
  override.
- **Per-centre match cache (radius > 0)**: a centre's selection serves all
  `2r+1` outputs that consume it, so `CACHE`/`RING` key match records by centre
  frame in a persistent ring spanning the in-flight requests (`numThreads +
  2folds`, rounded to a power of two). The host tags slots (`centre or
  INT_MIN`) and dispatches only missing centres, each with its own `locs`
  region so those dispatches overlap behind one barrier. Records store the
  position in the centre's own window and consumers rebase it
  (`layer_base_of`); tags publish after the submit and a cached frame starts
  with a whole-queue barrier, so record order is submission order. Its
  budget is claimed from the graph (`vsfeel_cache_claim`, `vram/8` cap — see
  Historical) and halves the ring when records do not fit;
  `VSFEEL_WNNM_NOCACHE` drops it. One accessor, `match_rec(slot)`, is the
  record's address for *every* read (count, positions, layers; shader comment
  in `wnnm.comp`): reading the count from the linear slot is invisible while
  the ring slot equals the fold and wrong everywhere else.
- **Per-plane radius**: each plane owns its window end to end — `4r+1` address
  table, scratch, dispatch widths, estimate ring, cached-fold mask and match
  tags (a tag one plane published says nothing about another's). A spatial plane
  beside a temporal one uses the spatial matcher and keeps its records in the
  per-frame buffer, so the two never share a slot.
- **Native 16-bit transport**: processed planes widen into a persistent ring
  of `4*Rmax+2` slots that the address table points at (one linear range per
  copy, `STRIDE` in samples); only processed planes convert (sigma-0
  bit-exact) and `rclip` gets its own slots. Slots tag after submit and a
  16-bit frame holds the ring lock through its submit behind a whole-queue
  barrier; clamped positions collapse to one queued copy per (set, plane,
  frame). The ring must not use `gpuExecUsesBuffer` (it frees on submission).
  `wnnm_copy.comp` has one arm per depth: the integer arm applies
  `(code * gain - neutral)` with the frame's `_Range` (luma 4096, chroma 32768),
  the half arm widens exactly, and the finish inverts or narrows to half.
- **The f32 staged ring is sized by the frames in flight**: `4*Rmax +
  clamp(threads, 2, 8)` slots (comment in `wnnm.cpp`: core pool depth, so a
  window's tags are not evicted before the frame reading them), shrinks under
  its `vram/4` share or one descriptor's range, and retires under pressure by
  handing its buffer to the recording in flight; a ring that does not fit or
  fails to allocate drops to per-frame staging (see Historical).
- **Estimate phase** (any radius, `group_size <= 8`), three kernels over
  `NG * (2*radius+1)` slots, so each phase runs at the width its work needs:
  - `ENTRY_GRAM`: 8 lanes per group (`gl_SubgroupID`/`gl_SubgroupSize`, not
    local invocation index — Vulkan does not promise they agree; shader
    comment), lane l taking column l of every patch row. Each lane
    accumulates the whole outer-product sum over its pixels (per-lane rows
    cannot be shuffle-reduced) and a three-step `subgroupShuffleXor` tree
    adds the eight partial matrices; lane 0 stores it row-major, one writer
    per element (equal values from several lanes would still be a write
    race). A device without shuffle or 8-lane subgroups takes the fused
    kernel instead.
  - `ENTRY_SOLVE`: one thread per group, with the Gram, the eigenvectors and
    every rotation index in **registers**: the sweep is written out over its
    28 pairs (`JSWEEP`), since one dynamic index moves both 64-float arrays
    to local memory. 20 sweeps, branch-free rotations, and the four corners
    set from the closed form (`app - h`, `ajj + h`, zeros) rather than
    rotated (shader comment: both passes touch them). Up to 20 sweeps, exiting
    once the off-diagonal sum is below `1e-13 * diag` or `1e-30` (nss_vk's
    criterion; converged spectra take about half). 16 fixed sweeps does not
    converge in f32 (2.4e-3 output error); 20 does, 24/30 identical. `M` is
    order-free, so only rank 0 must be known.
  - `ENTRY_APPLY`: 8 lanes per group, lane l taking column l of every patch
    row so both the loads and the atomics are consecutive words; the output
    columns come from the 64-entry `M` in registers. A temporal fold scatters
    only the patches whose source layer is its own destination slab
    (`fold_dest`), which is how the reference's VAggregate hands each output
    one slab. The weight is one add per matched block at its origin, summed
    in the finish.
  - `ENTRY_FINISH`: a 16x8 tile stages the `BS x BS` block-weight window in
    shared memory and reduces it separably before dividing the numerator,
    then stores the native depth. Compiled per block class (`-DBSMAX`
    8/16/32/64): 2.3 KiB of window at 8x8, 27 KiB at 64x64.
  - Scratch: `split_stride(m, residual)` floats per group (the Gram then M,
    the residual mean, the aggregation weight; `wnnm.cpp` /
    `MAT_WEIGHT` in the shader), so a larger block gets its own stride; it is
    the buffer the fused path uses for its patch matrix.
- **Wide groups (`group_size > 8`)**: the matcher is its own kernel (the same
  MATCH_ONLY module, which needs no eigen workspace, so one q8 pair serves
  every group size) into the same per-centre ring, and the fused solver reads
  one record per fold instead of searching (`NOMATCH`): one estimate dispatch
  per plane for all its folds, behind a barrier. The record carries each
  match's layer, which the consumer rebases like the split path's. A record
  arm keeps the top list at `GS` and drops the matcher's arrays, so it holds
  952/3352/12760 B of LDS at q8/16/32 against the fused 3592/5992/15400 plus
  `BS²*4`. Traps (Historical): the estimate needs its own dispatch, and
  `top_t` comes from the record even with the cache off.
- **Fused solver**, one workgroup per group: Gram, nssfactory's round-robin
  parallel Jacobi in f32, shrink, `V diag(r) V^T`, scatter. An odd `q` is
  padded to an even index count, so `gm` and `vt` are both `q + 1` wide there.
  The parallel form accumulates `v <- v J`, so the eigenvectors arrive as
  columns and need one transpose before the sort (shader comment).
- `residual` subtracts each pixel's mean over the group (sequential f32 sum,
  then divide) and adds it back in the scatter. Temporal (`radius > 0`)
  reproduces the VAggregate fold's `(frame, slab)` pairs including the clipped
  boundaries (slab index `n-m+r`; shader comment).
- `q = min(bs^2, group_size)` picks a `-DQMAX` 8/16/32 variant; q > 32 is
  rejected (the reference allows 64), and `group_size`/`ps_num` stop at 64
  (the shader's list width). The per-frame scratch is budgeted against the
  core's VRAM allowance at creation, and each scratch buffer separately
  against the device's `maxStorageBufferRange`.

### Numerics

The f32 estimate reproduces vszip's f64 *decisions* except where an eigenvalue
sits within ~1e-5 of the shrink threshold (~0.2% of groups), which moves the
affected pixels by up to 1.4e-2 (typically ~3e-3): a deliberate trade for 13.5x
on the estimate, with the bound documented in the tests (`REF_TOL`). The
default-parameter error against an f64 exact-SVD oracle is 3.1e-5 with 47 bad
pixels at 640x360, 150x closer than the nssfactory CPU reference (4.7e-3, 889
bad); `REF_TOL` keeps both references' own spread visible. Matching vszip is
matching the algorithm: an independent f64 exact-SVD oracle matches vszip and
the f64 port to 1.8e-7 but nssfactory only to 4.7e-3, so where they disagree
nssfactory's f32 SVD is the one that is wrong. f32 was rejected on the old
fused kernel (2.2e-3 at 640x360; a near-degenerate pair straddling the
threshold rotates the f32 basis itself); the current split reaches 3.1e-5
against the exact oracle — the difference is the branch-free 20-sweep register
Jacobi with the corner corrections. **Void, do not quote:** per-phase numbers
from 12-frame vspipe screens (they misattributed the whole frame).

### Tests

`tests/test_wnnm.py`: parity against `vszip.WNNM` (spatial sweep, `rclip`,
per-plane sigma, `residual`, `adaptive_aggregation`, starved frames, ties, odd
geometry, temporal boundary fold), the fused f32 path (`VSFEEL_WNNM_NOSPLIT`;
no f64 path) including the wide-group record arm, self-consistency
(determinism, parallel load, request order, props, GPU chaining), creation
variants and every error path. Per-plane radius has no reference: each plane of
a mixed config is graded against a single-plane run at that radius (atomic-
ordering floor only), plus the short-list repeat rule, mixed-radius request
order with/without cache, and the u16 chain. Native depths grade against the
manually widened clip (u16 limited/full with/without `rclip`) to **1 code**,
f16 to **half an ulp**, plus a sigma-0 bit-exact copy.

## Performance

Current-frame mechanisms only; superseded rounds are in Historical.

- **Wide groups reuse the cached matcher too.** Splitting the matcher out also
  halves the estimate's LDS (5992 B fused at q16, 3352 record-reading), so the
  win is larger than the search removed. GPUTRACE at 360p prices the cached
  matcher at 374 us against the estimate's 3332 (q16) / 37130 (q32).
- **The solved-M cache is worth ~19.6% where it fits (1284 vs 1074 fps) and
  its budget scales with the device allowance (up to 512 MiB)**, so 1080p
  keeps it too; it removes the cached folds' Gram and Solve, and shrinking the
  match ring to make room loses more (see Historical).
- **The matcher's LDS footprint was the occupancy limiter (839 -> 917 fps).**
  Fused-path per-group arrays cost 3 KB of a CU's 32 KB LDS; the split variant
  needs only `top_*` at `GS` and a `BS*BS` refblk (2 KB, 11 -> 16
  subgroups/SIMD). Latency-bound, so occupancy beats any kernel change.
- **The planes' estimate dispatches overlap (917 -> 984 fps).** Per-plane
  regions are disjoint, but the frame recorded one plane's pipeline before
  the next; recording phase-major (both matchers, then both Grams, ...) lets
  the GPU fill the eigen step's idle CUs with the other plane's work.
- The per-centre cache took the temporal default from 270 to 430 fps; order-
  independent tags recovered out-of-order requests to 473, the record-count
  read fix took it to 505, spanning the request depth to 839, and occupancy
  plus phase-major to **984** (38% of vspipe frames arrive out of order).
- **The spatial match is one fused kernel and +16% end to end** (ABBA `.so`,
  1080p f32, `sigma=[0,3,3]`, `radius=[0]`: 2698 vs 2323 fps): no distance
  buffer and no selection dispatch.
- **Wide windows share one staged copy among 128 threads** (match us, 1080p
  luma f32, GPU timestamps on a Radeon 8060S, distance + selection pair -> now):
  `bm_range` 13 5064 -> 1468, 20 11337 -> 3224, 32 28777 -> 10074; `block_size`
  4 (bm 16) 21142 -> 4457, 32 (bm 20) 4738 -> 2500. The pair's buffer was 125 MB
  per frame at `bm_range=15`. The temporal matcher at radius 0 instead: up to 3x
  slower at `block_size=64`. On an RTX 5090 the 32-lane shape wins up to 4096.
- **The tiled matcher wins across overlapping shapes** (ABBA `.so` A/B, 1080p
  f32 `clip.mkv`, `sigma=[0,3,3]`, `radius=[0]`: 8/4 1279 vs 922 fps (+39%),
  16/8 1534 vs 1255 (+18%), 8/2 +34%, 16/4 +46%, 12/4 +34%, 6/3 +28%; 8/6 -25%
  and 12/8 +1% stay fused). At 8/4 match 0.72 -> 0.42 ms; vs vszip mean
  5.7e-6 / 93.6 dB (lane 1.2e-5 / 90.2 dB); tile vs lane max 3.1e-3.
- **The 2-byte transport costs nothing measurable** (pre-cache): 987 fps (u16)
  and 989 (f16) against 984 (f32). The conversion copy is roughly what the
  shorter source uploads save, so a caller need not add a `depth` node.
- The benchmark chain (device-resident, no decode) vs live-decode differ only by
  the decoder; the screen that read ~630 with the benchmark at 505 was the small
  ring re-searching every fold (see Historical).
- Staging the search window in LDS is worth 1.17x on the whole frame: the SSD's
  two global loads per term become two LDS loads from the shared 2 KB window.
- The three-kernel split took the estimate from 0.74 ms to 0.41 ms (815 -> 1100
  fps): the eigen step gets a whole thread per group, matrices in registers.
- f32 is **13.5x** the f64 estimate, which is why there is no f64 path (Numerics).
- Porting the split estimate to temporal took the chroma `radius=1` default
  from 24.5 to 99.5 fps: the estimate was the fused kernel's f64 half there too.
- The temporal matcher's cost was almost entirely its **serial top-k insert**:
  ablating it gave 2353 fps, and replacing it with the parallel rank selection
  gave 101 -> 178. Shrinking the selection tile from 256 to 32 candidates (the
  rank is quadratic in the tile) took it to 190, and cutting the list arrays
  from 256 to 64 entries (they were the whole 64 KB LDS budget, i.e. occupancy)
  to **270 fps**. `ps_num` now stops at 64, where those arrays do.
- **The denominator is one weight per block at its origin, summed in the finish**
  (alternate A/B, n=6, 1080p 5 s medians: 1200 vs 1177 fps at the benchmark
  default, +2.0%; 2192 vs 2036 at `radius=0`, +7.7%). The apply adds up to eight
  weights per group instead of `BS*BS` per member, and the finish stages the
  `BS x BS` window in a 16x8 tile and reduces it separably (one-frame
  `VSFEEL_WNNM_GPUTRACE` screen at 360p, radius 4: 24 vs 14 µs, so the tile
  costs ~10 µs against the scatter saving). Largest where the scatter is a
  bigger share (spatial); the finish variant is classed by `block_size`
  (`BSMAX` 8/16/32/64: 2.3 KiB of shared window at 8x8, 27 KiB at 64x64).
- Match cost is bounds-checked (`bm_range` 3 vs 7 flat when Jacobi dominated):
  one global load pair per SSD term, not the window size. `group_size=1` /
  `bm_range=0` collapse to 1x1 and run 5x faster — how the estimate path was found.

## Historical

Chronological. One or two bullets per round; mechanisms and replacements, not
totals. Correctness-only rounds whose lesson is in `src/` comments or pinned by
tests get at most a pointer.

- **2026-12-23 — the search locations crossed threads without a guarantee.**
  Lane 0 writes `locs` and the others read it after `barrier()`, which orders
  shared memory only. `locs` is now `coherent`, and `SYNC_BUF` adds buffer memory
  to the barriers around it. No cost on a Radeon 8060S (within 1%).
- **2026-12-19 — coalesced matcher loads and a solve convergence exit
  (+15.7%, RTX 3060).** One temporal candidate per lane at consecutive scan
  indices replaces the `2*tid` layout whose loads staggered every other float
  across the warp (match 1854 -> 1472 us, 1080p trace, same tie order);
  `[[unroll]]` on the lane list loops moves `le[8]`/`lidx[8]` out of Function
  storage (1591 -> 1410 us); the solve convergence exit halves solve (430 ->
  213 us). The spatial matcher keeps two accumulators `LANES` apart (LDS
  reads, match 1886 -> 1772 us). ABBA `.so` vs the committed baseline: default
  478.3 vs 413.3 fps, `radius=0` 344.4 vs 303.4. Dead ends: FMA contraction of
  the SSD term changed match by <0.5%; 4-candidate unrolling and a horizontally
  tiled 8-candidate SSD lost +2% / +30% (register pressure, not up to date
  with the register-resident lists). Output bit-identical; still 0.85x
  `nss_vk`.
- **2026-12-19 — match kernels run four cohorts per workgroup (+10.6%, RTX
  3060).** The 32-thread single-subgroup match workgroups capped occupancy
  (~16 warps/SM); `-DCOH=4 -DWG=128` packs four references around private
  shared slices with subgroup barriers and `subgroupMemoryBarrierShared`,
  gated on a resolvable 32-lane subgroup (`wnnm_group_q8_mo4`; the 32-thread
  kernel stays for `GS`/`PS_NUM` > 8, no shuffle, no 32-lane wave, and
  `VSFEEL_WNNM_NOCOH=1`). Default 1080p YUV420PS, ABBA A/B on the real clip
  (n=6 medians): 376.7 -> 416.9 fps on the RTX 3060; the 7900 XTX measured
  1609.7 -> 1584.1 fps (-1.6%, n=8), so the device row gates it to the NVIDIA
  profiles (`VSFEEL_WNNM_MATCH_COH` overrides). Match phase 2171 -> 1679 us
  (blank clip, `VSFEEL_WNNM_GPUTRACE`). Output bit-identical (all WNNM tests
  pass); still 0.72x `nss_vk` on the RTX 3060. The spatial fused matcher did
  not gain (308.4 vs 305.9 fps at `radius=0`, +0.8%), so it keeps one 32-lane
  subgroup per workgroup.
- **2026-12-16 — the temporal matcher selects in lanes (+17.9%, RTX 5070).** A
  lane-local sorted top-GS with `subgroupShuffleXor` head reduction replaces
  `fr_tile`'s barriers/merges; two candidates share a pass (`block_dist_ref2`).
  Output unchanged.
- **2026-12-14 — overlapping spatial matching shares tile distances (up to
  +46%).** General GxG tiles with G dividing block and step (16x16 thread grid,
  block 2..4 tiles per side, step at most half the block), with extra clamped
  edge passes for lattices off the step grid (see Implementation). Tile summing
  uses fma column sums and a tree over tiles, so near ties move.
- **2026-12-14 — spatial WNNM matches in one subgroup kernel (+16%).** The
  radius-0 `ENTRY_DIST` + `ENTRY_SELECT` pair wrote 225 distances per group to
  global and read them back in a second dispatch; `ENTRY_SPATIAL` removes both
  (see Performance). The `win` array sized from `WIN_W * WIN_H` needs the
  ternary macros fully parenthesised: a missing paren folded the product wrong
  and reproduced the narrow-window LDS overrun (guard is `WIN_W * WIN_H`, not
  `WIN_W^2`; shader comment in `wnnm.comp`).
- **2026-12-13 — a wide group caches its matcher too (+95% at `group_size=16`).**
  `group_size > 8` runs the q8 MATCH_ONLY matcher into the same per-centre
  ring and reads one record per fold in its fused solver (`NOMATCH`), carrying
  the record's layer for the rebase (see Implementation). Traps: the estimate
  needs its own dispatch (otherwise the accumulator denominator stayed zero,
  reading NaN), and `top_t` comes from the record even with the cache off.
- **2026-12-02 — a source ring that does not fit stages per frame instead.**
  Creation rejected a configuration whose f32 slot ring exceeded its `vram/4`
  share, one descriptor's range, or which simply failed to allocate, even
  though the per-frame staging path needs no persistent buffer at all; it now
  falls back to that path. Forced through the fault-injection knob, the ring and
  fallback arms differ by 1.8e-7 (inside the aggregation's own 2.4e-7 floor).
  No throughput claim: the fallback is the slower arm by construction, and on
  the target the budget checks that could reach this path never bind, so it is
  a range/out-of-memory fallback in practice.
- **2026-11-29 — the f32 source ring is sized by the request depth (+4.5%).**
  `4*Rmax+2` slots covered two frames in flight where the core keeps eight, so
  tags evicted and frames re-copied slices they had; `4*Rmax +
  clamp(threads,2,8)` took 311.2 -> 325.4 fps (1080p yuv420 f32, ABBA n=12;
  see Implementation for the sizing rule). No perf change claimed on the XTX.
- **2026-11-19 — the solved-M estimate ring moves as `vec4` (+2.8% RTX 5060,
  flat on XTX).** `EstBuf` holds one 68-float record per cached centre; `ENTRY_SOLVE`
  wrote 64 scalars and `ENTRY_APPLY` read them back scalar. The ring is now a
  `vec4` view: 17 16-byte accesses each way, with `EST_BASE >> 2` exact because
  every plane base is a multiple of 68 (17 vec4s). The stored floats are
  identical lane-for-lane; the padding floats are now deterministic zeros and
  unread. Neutral where the scalar loads were already coalesced.
- **2026-11-18 — the f32 window lands in a persistent slot ring too (+18.6% r=1,
  +25.7% r=2, RTX 5060).** Each window's planes live in a frame-slot-indexed
  device-local ring (tagged per slot, written only on a miss, the same per-frame
  queue barrier and post-submit tag publish), so a frame that shares window
  layers with the previous re-copies nothing. Byte-verbatim copies (no widening
  kernel), ordered by a COPY->COMPUTE barrier. The ring follows the f32 staging
  default, so it is NVIDIA-only in practice; `VSFEEL_WNNM_STAGECACHE=0` restores
  per-frame staging. With staging forced on, an RX 7900 XTX measured small gains
  too, so the ring itself is not NVIDIA-specific.
- **2026-11-16 — the window's planes are staged per frame (+469%, f32 YUV420).**
  The float path hands kernels the source planes' device addresses and the
  matcher and estimate read them several times per frame, so those reads were
  the whole filter on an RTX 5060. Each plane is now copied once per frame into
  filter-owned device-local memory (with the device-address usage bit) and the
  address table points at the copy; with no guide clip the reference slot reuses
  the source's copy instead of staging the same plane twice, and the 2-byte path
  stages `c.src` for its widening pass the same way (copies recorded before the
  widening dispatches, so one COPY->COMPUTE barrier covers them). The copy costs
  ~3.5% on an XTX, so staging is NVIDIA-only by default (see `notes/BILATERAL.md`).
  `VSFEEL_WNNM_STAGE=0` restores the in-place read.
- **2026-11-12 — the aggregation weight moves to the block origin (+2.0% /
  +7.7%).** The scatter's cost was not the atomic type: replacing both atomics
  with a plain store had measured flat and was read as "do not den box-sum", but
  that variant kept every per-pixel store. Moving the weight to one add per
  matched block and summing the `BS x BS` block window in a 16x8 shared tile in
  the finish measured the gains (see Performance). Fixed-point accumulation is
  still not worth it.
- **2026-11-10 — the match ring and the estimate cache are capped by the VRAM
  allowance.** Both budgets are now `vram/8` with no floor (the ring budget was
  `min(160 MiB, range)`, the estimate `min(512 MiB, max(320 MiB, limit/8))`); the
  ring's literal 256-slot cap is gone (on a >250-thread core it cut the ring
  below the request depth — a short ring costs ~3x the matcher's time), and the
  estimate keeps its 512 MiB ceiling. The 1080p/32-thread plans are unchanged,
  so no perf change here; the device-limit tests pin the new caps.
- **2026-11-10 — folding the accumulator clear into the normalize pass is
  byte-neutral.** A folded accumulator replaced the fill with the same bytes of
  stores and measured flat (inside the 2-4% spread); removing the fill entirely
  also measured flat, so the fill is free and the report's ~1% was bandwidth
  arithmetic rather than a measurement. Reverted; the fill and its
  transfer-to-compute barrier stay.
- **2026-11-07 — the matcher width follows the device's wave.** The group and
  temporal-matcher kernels were fixed at `-DWG=32`, the measured RDNA3 shape, so
  a wave64-only device (GCN/CDNA) ran one reference block on half a wave. Both
  entries now also ship `-DWG=64 -DTFULL=64` (one candidate per lane, `cand` and
  the tile arrays +32 entries = +384 B of LDS) and creation picks them when the
  device cannot launch a 32-lane wave. The target reports a 64-lane *default*
  subgroup size (RADV) but has `minSubgroupSize=32` and size control, so it
  keeps the 32-thread arm. The temporal and fused pixels are unchanged
  (<=4.2e-7, the atomic floor).
- **2026-11-05 — the stride probe is short, after the geometry checks.** A
  65535x65535 GRAY16 clip allocated an 8.6 GB probe frame before the lattice
  check; the probe now reads only the width-dependent pitch, and WNNM's
  block-lattice checks run before it. No output change.
- **2026-11-01 — the lattice and the conversion ring are checked for 32-bit
  overflow.** `gx * gy` is an int32 spec constant, so a 65535x65535 plane at
  `block_step=1` wrapped it negative; the 16-bit copy's destination offset is a
  uint32 element index, so a large ring (2 sets x 62 slots) wrapped too. Both
  are now rejected at creation, before the (one-row) probe frame or any ring
  allocation. No perf change.
- **2026-10-30 — the estimate-cache budget now follows the device allowance.**
  Three processed 1080p planes need ~404 MiB for the solved-M ring, so the old
  fixed 320 MiB target dropped the cache (333.4 -> 387.2 fps, +16.1%). The
  budget is now `min(512 MiB, max(320 MiB, limit/8))` before its `vram/8` cap
  landed (2026-11-10), so a small device keeps the old target; the chroma
  default already fit and is unchanged.
- **2026-10-30 — shrinking the match ring to keep the M cache does not pay.**
  Ring 64 with the cache 1284 fps, without it 1074 (-19.6%); ring 32 with the
  cache 1108, without 968; at three planes the lost match hits cancel the
  estimate gain, so the budget, not the ring, was the lever (see Performance).
- **2026-10-30 — compacting the temporal location scratch is not worth it.**
  Inflating the per-frame locs allocation 2x/4x without touching its bytes left
  the default arm flat, so only the allocation size changes and nothing
  measurable depends on it. Each searched fold also needs its own region for
  the matcher dispatches to overlap, which compacting would serialize; not
  shipped.
- **2026-10-30 — creation-failure safety (no perf change).** A failed pipeline
  creation freed the input nodes once per failure (the split branch created all
  three kernels before checking any, and every failing `add` freed `clip` and
  `rclip`); creation now returns after each pipeline and `set_error` clears the
  freed pointers. A failed match-ring allocation left the pipelines on the
  cached layout (the ring is now allocated before any pipeline is created, so
  the fallback settles the layout first). Freeing a filter now also frees the
  `clip`/`rclip` references `mapGetNode` took. The split Gram and the fused
  Jacobi wrote shared state from several lanes (lane 0 stores the Gram;
  `jflag` is an `atomicMax` — equal values are still a write race).
- **2026-10-30 — boundary windows queued duplicate conversions.** `queue_copy`
  only checked published tags, so every window position that clamped to the same
  frame queued another copy into its slot before any tag moved, and the equal
  writes raced. Pending copies are deduplicated by set, plane and frame.
  Interior frames are unchanged.
- **2026-10-30 — the Gram reduction assumed local invocation indices were
  subgroup lanes.** It grouped by `gl_LocalInvocationIndex` and XOR-reduced the
  groups, but Vulkan does not promise that order matches
  `gl_SubgroupInvocationID`. Groups now come from `gl_SubgroupID`/
  `gl_SubgroupSize` (see Implementation), and a device without shuffle or
  8-lane subgroups falls back to the fused kernel.
- **2026-10-30 — the scratch limit measured the sum against a per-buffer cap.**
  `maxStorageBufferRange` caps one descriptor's range, and every per-frame
  scratch region is its own buffer, so a 70 MiB device rejected 1080p luma
  `radius=1` at the defaults (126 MiB sum, 60 MiB largest buffer). Each buffer
  is checked now; the aggregate VRAM budget is unchanged. No perf change.
- **2026-10-25 — `radius` is per plane, like `sigma`.** Each plane's address
  table, fold count and match/estimate records are its own, so a spatial plane
  can sit beside a temporal one; the frame requests the widest plane's window
  (see Implementation). Perf-neutral on the default arm.
- **2026-10-25 — solved M cache (+18.0%).** The split path keeps each centre's
  8x8 M and weight in a persistent ring keyed by the match slot; Gram and Solve
  skip folds already in the match ring and Apply reads the cached M. The cache
  is disabled at 4K or for residual when the budget does not fit; cached vs
  no-cache pixels differ by 8.9e-8 (see Performance for the current budget).
- **2026-10-25 — the cache budget respects `maxStorageBufferRange`.** The ring
  budget was a fixed 160 MiB, so on a device with a smaller storage range the
  ring passed the budget, failed allocation and the cache was dropped whole.
  It is now `min(160 MiB, range)` before its `vram/8` cap (2026-11-10); the
  default arm is unchanged.
- **2026-10-25 — `ps_num` 33..64 merges in parallel (+97%).** The running list
  was capped at SELCAP=32, so those folds fell back to a serial O(span*cap)
  insert on thread 0. `fr_tile_wide` keeps the KMAXL-wide list, drops the
  largest entries from the ends and merges backwards in place; LDS is unchanged.
- **2026-10-25 — the temporal matcher's dispatches overlap (+9.1%).** Every
  per-centre dispatch had a full barrier after it because all folds shared one
  `locs` region. Giving each fold its own region and recording the
  planes'/folds' dispatch back-to-back before one barrier took the default arm
  up (5 s ABBA, n=12); costs 3x locs scratch at 1080p chroma.
- **2026-10-25 — the temporal distance buffer was dead.** `dists` was laid out
  and allocated for every split configuration (~14.7 MB/frame at 1080p chroma)
  but only the spatial matcher reads it. Gated to `radius=0`. No output change.
- **2026-10-25 — the 16-bit source ring could be overwritten in flight.** The
  whole-queue barrier that orders slot reuse was recorded only on the
  match-cache path, and the 16-bit path did not hold the cache lock, so a later
  frame's copy could enqueue before the frame whose slot it reused (RADV's
  in-order queue hid it). The ring path now takes the same lock through submit
  and always records the barrier (see Implementation).
- **2026-10-25 — parameter bounds match the kernels.** `group_size` above 64
  overran the shader's 64-entry lists and `bm_range`/`ps_range` at `INT_MAX`
  overflowed the layout; they now stop at 64 and 4096. The README matches. No
  pixel change below the caps.
- **2026-10-25 — the split matcher overran `win[]` on narrow planes.** The guard
  was `WIN_W^2`, but the row stride is clamped by the plane width while the
  staged height follows its height: 32x200 at `bm_range=13` stages 32x34 floats
  and wrote past the 4 KB block. The guard now tests `WIN_W * WIN_H` (shader
  comment in `wnnm.comp`). No default-arm change.
- **2026-10-25 — the split residual mean overran its fixed slot.** The mean
  vector was a 64-float region sized for `block_size=8`, so any larger block
  wrote into the aggregation weight and the next group's Gram. It is now `M`
  floats with a per-`M` stride, and the mean divides instead of multiplying by
  a reciprocal, matching the reference. No default-arm change.
- **2026-10-25 — the serial merge's barrier was non-uniform.** Both `fr_feed`
  fallbacks (`group_size` or `ps_num` above 32) called `barrier()` inside
  `if (tid == 0)`, so the next tile overwrote `cand` under the feeding thread.
  (`group_size=33/64` was 1.5e-2/1.9e-2 wrong and once reset the device.)
  Hoisted out of the branch; the tolerance is pinned in the tests (`SERIAL_TOL`).
  No default-arm change.
- **2026-10-24 — the matcher's occupancy and the planes' overlap (839 -> 984
  fps).** Two changes, each graded A/B on the default arm (see Performance):
  cutting the temporal matcher's LDS to the split path's real needs took the
  shader from 11 to 16 subgroups/SIMD, and recording phase-major over both
  planes lets the eigen step's idle CUs run the other plane's work. Rejected:
  reordering the Jacobi sweep to the round-robin schedule for ILP (no measurable
  change, so the arithmetic stayed as it was), and moving the cross-frame queue
  barrier after the matcher (unsafe once the ring no longer spans the in-flight
  window).
- **2026-10-24 — the cache ring spans the request depth (505 -> 839 fps).** The
  ring held two folds' worth of slots (8), but the core keeps one request per
  thread in flight (32 here), so a centre's tag was evicted before the
  neighbouring frame that would hit it ran and every frame dispatched the
  matcher for all folds. Sizing it from `numThreads + 2folds` (64 slots) gives
  the hits (see Implementation); a budget halves the ring when the records do
  not fit, which keeps a partial cache instead of dropping to per-frame slots.
  The live-decode screen had hidden this because the decoder limits how many
  frames are queued; `vspipe -r 8` reproduces the fast arm, `-r 32` the slow.
- **2026-10-24 — the temporal matcher looks a centre up once (270 -> 505 fps).**
  Three changes, each measured A/B on the default arm: 32 threads and a
  32-candidate tile for the temporal matcher (the fused matcher ran 128 threads
  for a 32-wide tile, so 96 lanes hit barriers and nothing else: 1.6x), the
  per-centre match cache (one search per centre, tags and a ring instead of a
  request-order cursor), and a one-line fix to the record count. Traps:
  (1) the count read went through the *linear* slot while every other field went
  through `match_rec` (see Implementation) — invisible while the ring slot
  equals the fold, dropping a fold's whole contribution wherever a boundary
  clamps the centre; (2) wrapping the temporal path in a cursor that invalidated
  the cache on any out-of-order frame made it useless, because vspipe's requests
  are not in order; (3) a vspipe screen whose input is CPU-resident measures the
  upload, not the filter — probe with `std.GPUUpload` or not at all.
- **2026-10-24 — f32 only, and the benchmark measures chroma + `radius=1`.**
  The benchmark now mirrors the filter's real use (`sigma=[0, s, s]` on the f32
  clip, temporal search). Deleting f64 removed the `EIG_DOUBLE` variants,
  `VSFEEL_WNNM_NOF64` and the `shaderFloat64` device flag. Two traps: the
  temporal match record must be keyed by *fold index* (the clamped centre can
  repeat), and the fold's destination slab has to filter the scatter, or the
  three folds average instead of accumulating (see `fold_dest`).
- **2026-10-24 — LDS staging for the matcher (+17%).** The distance kernel read
  both patch pixels through L1 for every term. Staging the clamped search
  window (1024 floats = 4 KB, shared by the workgroup's 128 threads) took
  1140 -> 1329 fps. Windows above 32x32 (bm_range > 12 at bs 8) keep the global
  path: the test folds at pipeline creation because both sizes are spec
  constants.
- **2026-10-24 — the split estimate and the f32 decision.** Three kernels
  (see Implementation) took the estimate from 0.74 to 0.41 ms and 815 -> 1100
  fps; the f32 solve was chosen after measuring that f64 was 13.5x. Two bugs
  worth remembering: the lane partials were per-lane *rows* of the Gram, which
  no shuffle can reduce (each lane must own the whole outer-product sum), and a
  rotation must set the four corner elements from the closed form after the
  column and row passes, because both passes touch them (see Implementation).
  16 sweeps is not converged in f32; 20 is.
- **2026-10-24 — the references are not identical, and vszip is the accurate
  one.** Building the nssfactory CPU plugin and diffing it against vszip showed
  1.1e-6 agreement on small frames but 4.7e-3 / 889 pixels at 640x360, up to
  2.0e-2 with `sigma=10`. An independent f64 exact-SVD oracle matches **vszip
  to 1.8e-7 and the f64 port to 1.8e-7, but nss by 4.7e-3**: where they disagree,
  nss's f32 SVD is the one that is wrong (see Numerics).
- **2026-10-23 — round-robin Jacobi (3.77x).** The nssfactory schedule replaced
  a serial chain of ~28 dependent f64 rotations per sweep. Two traps: the
  schedule needs an even index count, so odd `q` pads the stride (see
  Implementation), and the parallel form accumulates
  `v <- v J` where the reference accumulates `J^T v`, so the eigenvectors
  arrive as columns and need one transpose before the sort (shader comment in
  `wnnm.comp`).
- **2026-10-23 — f32 was rejected on the old kernel, and that verdict is void
  for the new one.** (Mechanism in Numerics.)
- **2026-10-23 — first port.** A numpy prototype picked the arithmetic and
  fixed two reading errors of the temporal fold (the slab index is `n-m+r`,
  and the clipped boundaries read some `(frame, slab)` pairs twice; see
  Implementation). Three kernel bugs then showed up as 1e-3..1e-1 diffs: the
  temporal seed list was not restored per direction (each direction restarts
  from the centre list, `ctr_xy` in the shader), the stable merge filled from
  the wrong end, and the plane base offsets were byte counts where the kernels
  index elements.

## Open work

- **Lane-cooperative matcher (planned).** Four cohorts and coalesced loads
  closed part of the RTX 3060 gap (0.85x `nss_vk` at the defaults, 0.89x at
  `radius=0`); what remains is per-candidate work: vsfeel's lane computes a
  full BS x BS SSD (64 scalar loads, one long chain) against scattered
  candidates, while `nss_vk` puts 8 lanes on one candidate (one block column
  per lane, a shuffle-tree sum) with row-shift reuse and a bit-key top-k.
  The estimate half trails too (`group_size=16` at 0.21x), and `bm_range` > 12
  (0.24x with the old kernels) has not been measured there since.
- **The depth-sized f32 ring assumes consecutive frame numbers** (vspipe's fifo
  order, not a guarantee); its win is inferred from tag eviction, not logged.
- **The eigen step is latency-bound.** One thread per group means ~2 waves/SIMD
  whatever the group count, mostly a dependency chain. A warp-per-group LDS
  Jacobi measured slower; a 4-lane-per-group shape (8 groups per warp) is the
  only lever. Apply (~0.18 ms) is second.
- **A wide group's fused solver is now the whole frame** (~90% at
  `group_size=16`; 32 still behind vszip). Reusing a centre's solved M needs a
  `qmax²+1`-float record per group per centre (8.5 MB/centre/plane at 1080p
  chroma q16; a request-depth ring costs 544 MB against 512 MiB). Porting the
  split estimate to q=16/32 needs a different eigen step: 16x16 f32 does not fit
  in registers (nssfactory uses 16 lanes per group over LDS).
- q > 32 is rejected (LDS eigen workspace); the reference allows 64.

## Do not retry

- **Cooperative 8-lane SSD with all eight lanes inserting every candidate.**
  Each stream got the reduced sum on all eight lanes, and each lane's own
  top-8 list took a full insert per candidate; the first probe was *slower*
  (match 1410 -> 1459 us, RTX 3060, blank 1080p default). An 8-lane
  cooperative matrix is only worth it with the list distributed one key a
  lane (`nss_vk`'s bit-key + ballot shift) or only one lane inserting.
- **BS==8 SSD inner loops unrolled with literal bounds.** Forcing
  `[[unroll]]` over the 8x8 term loop (instead of the rolled `BS` specialization
  constant) moved match 1410 -> 1571 us on the 3060; the bigger live range and
  spills cost more than the loop control.
- **Horizontally tiled or 4-candidate SSD loops.** An 8-candidate SSD sharing
  a row segment (register `row[15]` + `acc[8]`, or four accumulators at a
  stride) lost 2-30% on the 3060: dynamic index arithmetic and register
  pressure outweigh the fewer loads (the tiled loss predates the
  register-resident lane lists). FMA-contracting the SSD term changed match by
  <0.5%; it is load-bound, not ALU-bound.
- **A temporary `TOP_INSERT` ablation by disabling the insert.** With the
  condition forced false the top list keeps `~0u` index sentinels and the
  reduction/take loop spins on them (the trace hung on the GPU); any selection
  ablation must keep the list monotone and leave valid indices, or replace the
  SSD with a constant instead.
- **KMAXD-sized matcher lists.** The LDS saving vanishes above kk=32
  (`next_pow2` saturates at 64) and the lists are not the occupancy limiter
  there; the wired build measured +1.59% against an R08-only arm on an RTX
  5060, inside noise, and a revival needs the full host LDS-model wiring.

## Debug env vars

- `VSFEEL_WNNM_DEBUG=1` (formerly `VSFEEL_WNNM=1`) — creation banner and
  per-frame lines (geometry, scratch bases, qmax, estimate path, cached folds,
  conversions).
- `VSFEEL_WNNM_TIMING=1` — per-frame host split (acquire/record/submit).
- `VSFEEL_WNNM_DUMP=<frame>` — dump each searched centre's selected group
  (errors, positions, temporal slot, kept count, weight) to stderr. Cached
  centres are not re-traced, so they are omitted.
- `VSFEEL_WNNM_NOCACHE=1` — no per-centre match cache: one record per fold per
  frame (the fallback path, and the A/B arm for the cache).
- `VSFEEL_WNNM_STAGE=1|0` — stage the window's planes per frame, or read them
  in place (default: the device row; `VSFEEL_STAGE` sets it for every filter).
- `VSFEEL_WNNM_STAGECACHE=1|0` — re-copy only window slots that fell out of the
  ring, or re-stage every plane per frame (default: on where staging is on).
- `VSFEEL_WNNM_NORING=1` — forces the match-ring allocation to fail, so the
  per-frame fallback runs through the same teardown as a real out-of-memory.
- `VSFEEL_WNNM_NOSRCRING=1` — forces the f32 source ring's allocation to fail,
  exercising the staging fallback on a device whose ring does fit.
- `VSFEEL_WNNM_GROUP_WG=32|64` — force the group/matcher workgroup width
  instead of taking it from the device's wave.
- `VSFEEL_WNNM_NOCOH=1` / `VSFEEL_WNNM_MATCH_COH=0|1` — force the cohort
  matcher off/on instead of taking the device row's gate; the A/B knobs for
  the four-cohort packing.
- `VSFEEL_WNNM_RING=<n>` — cap the match ring at the next power of two (below
  one fold pair's slots the cache is dropped); the ring-size A/B knob.
- `VSFEEL_WNNM_NOEST=1` — keep the match cache but recompute every fold's M;
  the A/B arm for the solved-M cache.
- `VSFEEL_WNNM_ESTBUDGET=<MiB>` — override the solved-M cache budget.
- `VSFEEL_WNNM_GPUTRACE=<frame>` — one-shot GPU timestamps around the match,
  Gram, solve, apply and finish dispatches of that frame, printed to stderr.
  Feed the filter device-resident frames or the number is the upload.
- `VSFEEL_WNNM_NOSPLIT=1` — take the fused kernel for the split path's configs
  too (the `group_size > 8` code path).
- `VSFEEL_WNNM_LANE_WINDOW=<floats>` (32-lane limit), `VSFEEL_WNNM_NOSPATIAL=1`
  — the 128-thread spatial matcher for every window, tiled shapes included.
- `VSFEEL_WNNM_SKIPMATCH=1` / `VSFEEL_WNNM_SKIPGROUP=1` — ablations: skip the
  match phase or the estimate phase (output is garbage, timing only).
- `VSFEEL_WNNM_NOGRAM=1` / `VSFEEL_WNNM_NOSOLVE=1` / `VSFEEL_WNNM_NOAPPLY=1` —
  ablations: skip one estimate dispatch (output is garbage, timing only).
