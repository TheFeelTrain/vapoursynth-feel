# WNNM — notes

Status: **shipped** (performance work continues). Port of `reference/vapoursynth-zip`;
vszipcl/vszipcu never had a GPU WNNM. Everything is **f32**. A frame is three
passes: a matcher (`wnnm_match.comp`), one kernel that solves each group and adds
its patches to the weighted sums (`wnnm_group.comp`), and the division
(`ENTRY_FINISH`). With `radius` a centre is searched, solved and added **once**,
into the sums of all the frames it belongs to, which live in a ring. Larger blocks
(above 8x8) and groups (above 16), and devices without the subgroups, take the
older kernels in `wnnm.comp`. `radius` is per plane like `sigma` (short list
repeats last, first defaults to 0). A **u16/f16 clip** widens into a persistent f32
ring at the edge and narrows at the finish (`depth`-exact, `_Range`-aware).

1080p luma f32 at `sigma=3`, frames per second under load, before the 2026-12-23
kernels -> now. RTX 5070 Ti Laptop (driver 615.78.08, 80 W), Radeon 860M (RADV), and
vszip 25 on the same laptop's Ryzen AI 7 350:

| | RTX | `nss_vk`, RTX | Radeon | `nss_vk`, Radeon | vszip |
|---|---|---|---|---|---|
| defaults | 861 -> 1690 | 926 | 224 -> 372 | 33 | 78 |
| `radius=1` | 346 -> 986 | 466 | 74 -> 209 | 29 | 38 |
| `radius=2` | 221 -> 746 | 279 | 50 -> 144 | 25 | 27 |
| `block_step=4` | 486 -> 814 | 386 | 116 -> 169 | 11 | 20 |
| `group_size=16` | 134 -> 719 | 203 | 42 -> 133 | 34 | 23 |
| `radius=1`, `group_size=16` | 92 -> 519 | 152 | | | 16 |

Accuracy against vszip (f64 solve) at `sigma=3`, six 1280x720 luma frames of real
footage, before the 2026-12-23 kernels -> now:

| | largest | mean | samples over 1e-5 |
|---|---|---|---|
| defaults | 3.3e-3 -> 2.6e-6 | 5.3e-7 -> 5.3e-8 | 0.31% -> 0 |
| `radius=1` | 5.2e-3 -> 6.0e-7 | 5.6e-7 -> 5.2e-8 | 0.43% -> 0 |
| `radius=2` | 4.9e-3 -> 6.0e-7 | 4.8e-7 -> 5.2e-8 | 0.28% -> 0 |
| `group_size=16` | 5.5e-3 -> 1.4e-6 | 9.1e-7 -> 6.1e-8 | 0.42% -> 0 |
| `block_step=4` | 4.4e-3 -> 4.4e-3 | 4.6e-6 -> 4.3e-6 | 9.6% -> 9.4% |

The last row is the tiled matcher, which picks other blocks on near ties.

## Implementation

- **Column matcher** (`wnnm_match.comp`; blocks up to 8x8, `group_size` up to 16,
  `ps_num` up to 8, any `radius` and range): one 32-lane subgroup per reference
  block, no shared memory and no barrier.
  - A lane walks down one column of candidates. Each row of samples it loads
    extends the sums of the (up to) `BS` candidates that contain it, so a sample
    loads once per column instead of once per candidate, and every sum still adds
    its terms in the reference's row-major order: distances and selections are
    bit-identical to a plain loop.
  - The rows where the first candidates start and the last ones end are written
    out. A test per candidate and row costs about 11 issue slots on NVIDIA, as
    much as the arithmetic it saves.
  - The subgroup works as two halves of 16 lanes: the upper and the lower part of
    the centre frame's window, then the frames before and after the centre. With
    `radius`, a column takes the union of the seeds' windows, so nothing is
    computed twice.
  - Per lane 8 new distances are sorted by a network and merged into its best
    8 (or 16); the group then comes from the lanes' heads. The rank is (distance,
    layer order, y, x) in two words, which is a total order, so lanes and halves
    can merge in any order.
  - A non-finite distance counts as the largest finite one and keeps the block's
    own position. Every slot therefore holds a real position (`~0u` hung two
    GPUs), and NaN never brings another block into a group.
- **Tiled matcher** (`-DTILE_G/_R/_S`; radius 0, groups up to 8, `block_step <=
  block_size/2`, G divides block and step, 2..4 block tiles a side): 16x16 threads
  of GxG tiles share distances across the blocks that contain them, 16
  displacements per pair of barriers. Its sums (column fma, then a tree over tiles)
  round differently from the plain ones, so near ties move against vszip.
- **Group kernel** (`wnnm_group.comp`, `-DSIZE=8|16`):
  - `SHARE` lanes own a group together and solve it in registers, a few columns of
    the matrices each. The pixel work before and after is shared: a cluster of 8
    lanes takes its groups in turn, one lane per block column.
  - Eight lanes a group keep the patches of 16 groups in flight per workgroup
    instead of 32, which the caches need with a `radius`, with blocks above 8x8 and
    for 16 patches. Four solve the many small groups of radius 0 faster (8 against
    4 lanes at `radius=2`: estimate 1.9 against 2.9 ms on a Radeon 860M; at
    `block_step=4` 0.73 against 0.63 ms on an RTX 5070 Ti Laptop). One lane a group
    is slowest nearly everywhere.
  - The patches go through a Hadamard transform before the Gram matrix. That is a
    rotation, so the eigenvalues stay, but what the patches share lands in one row
    and the rest is formed from differences: it keeps the digits a large mean
    rounds away.
  - The solver is Householder reflections to a tridiagonal matrix, then implicit
    QR steps with Wilkinson's shift. An off-diagonal entry counts as zero below
    `1e-6` of the shrink threshold (or of the group's energy, if that is less) as well
    as relative to its neighbours; without that floor flat groups stall. 9 to 14 steps on real footage, 17 to 25 for 16.
  - A patch that lands in no frame of the dispatch adds zero to a valid place: a
    test around every add is slower.
  - Its fixed loops are macro lists. `glslc` unrolls loops too, but needs 9-25 s
    and over 1 GB for them here (2-5 s now), and leaves one rolled if its step
    halves or an `if` holds another loop, which moves its arrays to memory. Check
    with `spirv-dis | grep -c OpLoopMerge`: 8 in SIZE 8, 10 in SIZE 16, 6 in the
    matcher, 2 in the tiled one.
- **Temporal sums**: a ring of `2r+5` frames per plane, each its weighted sum and
  its weight plane. `wnnm_plan` lists the centres a frame still lacks and which
  frames each one is added to: this one and those ahead in reading order
  (`Slot::added` has a bit per centre). Every slot gets its frame before any centre is
  added: after a seek, or in a short ring, a frame ahead takes the slot of one behind,
  whose patches would otherwise land in the new sums. That costs repeated searches,
  never correctness; one slot is the least. The ring claims its size
  from the graph (`vsfeel_cache_claim`), `vram/4` and one descriptor's range at
  most. Frames record near each other (`FrameTurn`), state moves on only after the
  submit. At the clip's ends several folds of a frame share a centre: `times`
  counts them.
- **Barriers**: matching reads only source planes, so an f32 clip matches beside the
  end of the previous frame; one whole-queue barrier then precedes the estimate. A
  16-bit clip's ring and the older matchers with at most 64 threads start behind a
  barrier of their own (`match_alone`; NVIDIA 620 slows those beside another
  kernel). The ring slot the next frame starts is cleared beside this frame's
  finish, behind a barrier that covers transfers: a patch that lands nowhere adds zero
  to some slot, and that must not undo the clear.
- **Finish**: a thread adds up one column of block-origin weights for each of 16
  rows in registers, then `BS` neighbouring columns through shared memory. One
  variant per depth serves every block size.
- **Per-plane radius**: each plane owns its window end to end (`4r+1` address
  table, records, sums, dispatch widths).
- **Older matchers** (`wnnm.comp`), for what the column matcher does not take:
  `ENTRY_SPATIAL` at radius 0 (one subgroup per block for a window up to
  `wnnm_lane_window` floats, 128 threads sharing a wider one, or reading the plane
  past shared memory) and `ENTRY_MATCH` (32 or 64 threads per block). A window
  limit of 4096 instead of 1024 makes 12x12 and 16x16 blocks at a `bm_range` of 12 to
  20 6-19% faster on an RTX 5070 Ti Laptop, and 46% slower at 20 on a Radeon 860M.
- **Groups above 16** (`ENTRY_ROWS`): a thread per matrix row, parallel cyclic
  Jacobi in registers with subgroup shuffles, `-DSHARED_ROWS` through shared memory
  without a 32-lane subgroup. A row is a patch, or a pixel when the group has more
  patches than the block has pixels. A shuffle reads only active lanes, so it must
  stand outside any choice a single lane makes.
- **Native 16-bit transport**: processed planes widen into a persistent ring
  of `4*Rmax+2` slots that the address table points at; only processed planes
  convert (sigma-0 bit-exact) and `rclip` gets its own slots. Clamped positions
  collapse to one queued copy per (set, plane, frame). The ring must not use
  `gpuExecUsesBuffer` (it frees on submission). `wnnm_copy.comp` has one arm per
  depth: the integer arm applies `(code * gain - neutral)` with the frame's
  `_Range` (luma 4096, chroma 32768), the half arm widens exactly.
- `residual` subtracts each pixel's mean over the group (sequential f32 sum,
  then divide) and adds it back in the scatter.
- `q = min(bs^2, group_size)` above 32 is rejected (the reference allows 64),
  and `group_size`/`ps_num` stop at 64 (the shader's list width). The per-frame
  scratch is budgeted against the core's VRAM allowance at creation, and each
  buffer separately against the device's `maxStorageBufferRange`.

### Numerics

f32 reaches vszip's f64 result to float rounding for groups up to 16: what is left
is a flipped keep/drop decision where an eigenvalue sits within rounding of the
threshold (a few in a million groups, each worth up to 1.4e-2). Two things did it:
the Hadamard transform (kept counts that differ from f64 on real groups 0.1% ->
0, samples over 1e-5 5.3% -> 2.8% with the old solver) and the tridiagonal QR
(-> 0). The Jacobi it replaced stopped at `1e-13` of the squared diagonal, which the
mean dominates: that left 1% errors in the small eigenvectors. Groups above 16 still
have both (`REF_TOL`). An independent f64 exact-SVD oracle matches vszip to 1.8e-7
but nssfactory only to 4.7e-3, so where they disagree nssfactory's f32 SVD is the
one that is wrong.

Equal largest eigenvalues need a rule: flat chroma with a stray sample here and there
gives them, any mixture of their vectors is an eigenvector, and after the Hadamard
transform the solver returns a mixture of all patches (up to 2e-2 off in made-up
planes, 1e-3 on real chroma). vszip rotates the patches in order, which merges two that
repeat each other into the later one, or into the earlier one if their signs differ,
and then takes the first. On a tie the kernel forms the projection onto their space
with a second run of the shrink loop and finds that patch in it (`PLACE`): the same
choice in 103 of 103 real ties, no more registers, and no cost for other groups. What is
left are patches that overlap in several strays: there vszip's choice depends on every
rotation, and the old Jacobi in float missed it more often.

Samples over 1e-4 from vszip on real 4:2:0 footage at `sigma=3`, 72 frames from 9 clips
per setting, before -> now:

| | luma | largest | chroma | largest |
|---|---|---|---|---|
| defaults | 27554 -> 80 | 1.2e-2 -> 2.0e-3 | 71 -> 0 | 1.6e-3 -> 2.7e-7 |
| `radius=1` | 33035 -> 41 | 8.7e-3 -> 9.0e-4 | 56 -> 0 | 8.9e-4 -> 2.1e-7 |
| `radius=2` | 33600 -> 104 | 9.3e-3 -> 2.1e-3 | 143 -> 0 | 1.2e-3 -> 2.1e-7 |
| `group_size=16` | 91467 -> 124 | 1.1e-2 -> 1.5e-3 | 576 -> 26 | 3.6e-3 -> 4.8e-4 |
| `radius=1`, `group_size=16` | 104619 -> 46 | 1.3e-2 -> 9.5e-4 | 743 -> 61 | 2.5e-3 -> 9.9e-4 |

### Tests

`tests/test_wnnm.py`: parity against `vszip.WNNM` (spatial sweep, `rclip`,
per-plane sigma, `residual`, `adaptive_aggregation`, starved frames, ties, odd
geometry, temporal boundary fold), the wide-group path at small sizes
(`VSFEEL_WNNM_NOSPLIT`) and through shared memory, self-consistency
(determinism, parallel load, request order, props, GPU chaining), creation
variants and every error path. Per-plane radius has no reference: each plane of
a mixed config is graded against a single-plane run at that radius (atomic-
ordering floor only), plus the short-list repeat rule, mixed-radius request
order with/without cache, and the u16 chain. Native depths grade against the
manually widened clip (u16 limited/full with/without `rclip`) to **1 code**,
f16 to **half an ulp**, plus a sigma-0 bit-exact copy.

## Performance

GPU time per frame of 1080p luma f32, one pass at a time, RTX 5070 Ti Laptop (driver
615.78.08), before -> now, in us. The clock moves by 20%, so read the ratios:

| | matching | estimate | finish | frame |
|---|---|---|---|---|
| defaults | 592 -> 273 | 330 -> 201 | 54 -> 26 | 989 -> 516 |
| `radius=1` | 2045 -> 640 | 711 -> 253 | 69 -> 39 | 2841 -> 949 |
| `radius=2` | 2914 -> 938 | 1066 -> 275 | 63 -> 41 | 4056 -> 1269 |
| `block_step=4` | 627 -> 493 | 1403 -> 616 | 79 -> 26 | 2125 -> 1150 |
| `group_size=16` | 670 -> 391 | 6871 -> 1167 | 55 -> 30 | 7609 -> 1605 |

- **Matching is bound by issued instructions** on every GPU here, so what is not
  arithmetic went: loads (once per column), tests per row (written-out ends),
  address arithmetic (one per row), sorted insertion (a network per 8 candidates).
- **Adding a centre once** makes the estimate nearly independent of `radius`: it ran
  `2r+1` times over the same patches, for one frame each.
- **The estimate is bound by memory**: with one lane a group, skipping the global
  adds took it from 235 to 143 us at the defaults, a single QR step only to 226.
- On a Radeon 860M the same change gives 5.6 -> 3.1 ms at the defaults, 16.3 -> 5.4 at
  `radius=1`, 23.0 -> 7.8 at 2, 9.8 -> 7.0 at `block_step=4` and 27.5 -> 8.6 with
  `group_size=16`; its shared DDR5 sets the estimate there.
- VRAM at 1080p luma: a frame in flight took 126 MiB at `radius=1` and 200 at 2, now 6
  and 11. The shared rings went from 84 to 111 and from 168 to 142 MiB.
- **If GPU frames leave the script and are freed in the callback**, `radius` above 0
  can get slower: 331 -> 441 us at `radius=1`, 4:2:0, on an RTX 5090 with 16 requests
  and 8 threads. VapourSynth (R82, R83) then frees every frame under its thread pool's
  lock and waits there for the GPU, threads start in bursts, frames record out of order,
  and one takes 4.1 searches instead of 3. It starts once the last filter's cache is
  empty, after about 13 s, and in `vspipe --` at once, because that switches the cache
  off. One request per thread, vspipe's default, takes 3.0-3.2 searches there,
  `--requests 16` with 8 threads 3.5. An encode gets CPU frames and keeps 3.0. For
  timings end the script in a small crop and `std.GPUDownload`.

## Historical

Chronological. One or two bullets per round; mechanisms and replacements, not
totals. Correctness-only rounds whose lesson is in `src/` comments or pinned by
tests get at most a pointer.

- **2026-12-23 — new matcher, one estimate kernel, each centre added once.**
  Replaced: the fused and cohort matchers for the common sizes, Gram/Solve/Apply
  with their per-group scratch, the per-centre match ring and the solved-M ring
  (up to 512 MiB), and the finish kernel's four size classes. What pointed the way,
  RTX 5070 Ti Laptop: removing 7 of 8 window loads gained 7%, a third of the
  arithmetic 9%, and twice the arithmetic without the per-row tests cost 3%, so the
  matcher was bound by issued instructions and not by loads. A clustered subgroup
  minimum or sum costs far more there than the same tree of `subgroupShuffleXor`
  (matcher -27%, Gram -20%): the driver handles inactive lanes. On a Radeon 860M five
  of six vector instructions around a load were 64-bit address arithmetic; one row
  pointer with constant offsets also lets the loads merge (121 -> 31).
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
  3060).** 32-thread workgroups capped occupancy (~16 warps/SM), so four references
  shared one of 128. The column matcher keeps that shape. The older matchers dropped
  it: on an RTX 5070 Ti Laptop it is 7% faster to 4% slower for what is left to them,
  one pass at a time, and no faster under load.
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
  ~3.5% on an XTX. Removed 2026-12-23, with the slot ring below: since VapourSynth
  R82 it gains nothing on NVIDIA either.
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
- **2026-10-24 — the cache ring spans the request depth (505 -> 839 fps).** With 32
  requests in flight in any order, 8 slots evicted a centre before its neighbours
  ran, so the ring took one slot per thread until frames recorded in order.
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

- **Matching is close to its floor**: 1536 of about 2200 vector operations per block
  at the defaults are the three operations per term that the exact sum needs. An fma
  would save a third of them and change which of two near-equal blocks wins.
- **The scatter's writes** are the largest part of the estimate (about 90 of 235 us
  at the defaults with one lane a group, RTX 5070 Ti Laptop; a plain store costs the
  same as an atomic). With `radius` they and the source reads set the speed on a
  Radeon: three times the cache lines of radius 0.
- Groups of 17 to 32 could take the tridiagonal solver too (eight lanes a group).
- q > 32 is rejected (a row per lane of one subgroup); the reference allows 64.

## Do not retry

- **Exact-output search and estimate dissections (2026-12-26, 1080p f32 and u16 on
  an RTX 5070 Ti and a Radeon 8060S).** Removing all distance arithmetic from
  `wnnm_match.comp` leaves 62-73% of match time on the RTX 5070 Ti and 46-57% on
  the Radeon 8060S, which closes two screening routes at once: 8-bit
  `dotPacked4x8EXT` screening (even with zero exact refinement) runs at 0.94-1.17x
  on the RTX 5070 Ti and 1.18-1.39x on the Radeon 8060S, and a second Vulkan
  device for NVIDIA matrix units spends ~50 us on handover against a 54-153 us
  distance-math budget while temporal predictive windows are not a static GEMM.
  None of the exact follow-ups on the remaining time reached 15% whole-frame on
  either card: staging the reference block or a 4-block search window in shared
  memory lost 16-43% on the RTX 5070 Ti and 3-27% on the Radeon 8060S; 2D tile
  dispatch order was flat (-2% to +3%); skipping the per-column sort/merge behind
  a subgroup-wide cutoff helped only `radius=2` on the Radeon 8060S (-11% match,
  -7% frame) while regressing `radius=0`, chroma `radius=1` (+96% on the RTX 5070
  Ti) and the RTX 5070 Ti overall; an unsorted lazy per-lane list with zero
  bitonic sort/merge (bit-exact `WNNM_DUMP`) lost 8-26% on the RTX 5070 Ti and
  9-60% on the Radeon 8060S; replacing the XOR-butterfly head reduction with
  `subgroupMin`/`subgroupBallot` (bit-exact) lost 4-15% on the RTX 5070 Ti and
  was flat to -18% on the Radeon 8060S; and flipping `SHARE` (4 vs 8 lanes per
  group) in `wnnm_group.comp` lost 10-73% on the Radeon 8060S and saved at most
  3.8% of the frame at `radius=1` on the RTX 5070 Ti while regressing `radius=2`
  and chroma. On `u16` clips the widening copy and barrier add only 2-8% of the
  frame on the RTX 5070 Ti (0% on `f32`), and RADV already merges `RowRef` into
  two `global_load_b128` at 16 subgroups/SIMD. In `wnnm_group.comp`, the largest
  slice is the scattered float `atomicAdd` writes (18-21% of frame at defaults,
  12-14% at `radius=1`); the solve itself is only 4-8% on the RTX 5070 Ti and
  0.4-3.9% on the Radeon 8060S. Reaching 15% faster without tensor cores requires
  changing the distance arithmetic or ranking rather than exact-output tuning.
- **Matching and estimate fused into one kernel** (no records, no barrier): 832 vs
  546 us at the defaults on an RTX 5070 Ti Laptop, 2717 vs 2410 on a Radeon 860M. A
  subgroup needs 32 blocks for the solve, so a frame is 22 long subgroups per SM.
- **Summing a workgroup's patches in shared memory first** (radius 0, float
  atomics, nine times fewer global adds): estimate 234 -> 309 us on the RTX, 1308 ->
  3159 on the Radeon.
- **16-bit weights** (1/k as multiples of 1/840, exact): half the weight plane, but
  1-4% of the frame on the Radeon for a second mode.
- **Walking the groups in vertical strips** for the L2 cache: 15% slower on the
  Radeon. The groups in flight alone exceed the cache.
- **`vec4` loads with a shift per lane** in the matcher: exact, no gain on the RTX.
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
  per-frame lines (geometry, scratch bases, estimate path, cached folds,
  conversions).
- `VSFEEL_WNNM_TIMING=1` — per-frame host split (acquire/record/submit).
- `VSFEEL_WNNM_DUMP=<frame>` — dump each searched centre's selected group
  (errors, positions, temporal slot, kept count, weight) to stderr. Cached
  centres are not re-traced, so they are omitted.
- `VSFEEL_WNNM_NOCACHE=1` — keep the temporal sums of one frame only, so every frame
  searches all its centres.
- `VSFEEL_WNNM_NORING=1` — forces the first allocation of the ring of temporal sums
  to fail, as a real out-of-memory would.
- `VSFEEL_WNNM_GROUP_WG=32|64` — force the temporal matcher's workgroup width
  instead of taking it from the device's wave.
- `VSFEEL_LIMIT_FLOAT_ATOMICS=0` — tests only: a GPU without float atomics (Radeons before
  RDNA 3, Intel's integrated ones), which gets the `_cas` kernels.
- `VSFEEL_WNNM_GPUTRACE=<frame>` — one-shot GPU timestamps around that frame's
  matching, estimate and finish, printed to stderr. Feed the filter
  device-resident frames or the number is the upload.
- `VSFEEL_WNNM_NOSPLIT=1` — take the older matcher and the kernel for groups above 16
  at any size.
- `VSFEEL_WNNM_NOSPATIAL=1` — the older matchers for every block size: 128 threads
  at radius 0, `ENTRY_MATCH` above. `VSFEEL_WNNM_LANE_WINDOW=<floats>` moves the
  window limit of the 32-lane one.
- `VSFEEL_WNNM_SKIPMATCH=1` / `VSFEEL_WNNM_SKIPGROUP=1` — ablations: skip the
  match phase or the estimate phase (output is garbage, timing only).
