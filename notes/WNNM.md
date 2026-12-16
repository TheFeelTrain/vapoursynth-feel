# WNNM — notes

Status: **shipped** (performance work continues). Port of `reference/vapoursynth-zip`
(`src/filters/wnnm.zig`, `src/vapoursynth/wnnm.zig`); vszipcl/vszipcu never had a
GPU WNNM. Everything is
**f32**: the estimate is a three-kernel split (Gram, eigen step, scatter), the
spatial match a distance kernel plus a one-thread-per-group register top-8, and
temporal mode runs the fused matcher one centre at a time (32 threads) into a
per-centre match cache, then the same three kernels. `group_size > 8` still runs
the fused solver, reading the same cached records instead of searching again.
`radius` is per plane like `sigma` (a short list repeats its
last entry, the first defaults to 0), so one plane can search temporally while
another stays spatial. A **u16 or f16 clip** is accepted natively: a copy kernel
widens each window plane into a persistent f32 conversion ring and the finish
kernel narrows the result, so the kernels above never see a 2-byte sample. On
NVIDIA the window's planes are copied into private device-local memory before
the matcher and the estimate read them, re-copied only on a slot miss (see
Historical). The widening reproduces VapourSynth's `depth` bit for bit and reads
the frame's `_Range`, so `WNNM(clip)` and `WNNM(depth(clip, 32))` agree to the
last code.

| config (jpbd 1080p, `sigma=3`, 5 s medians) | vsfeel | vszip |
|---|---|---|
| chroma U/V, `radius=1` (the benchmark default) | **1287 fps** | 207 fps |
| chroma U/V, radius=0 | **1615 fps** | 408 fps |
| luma, radius=0 | **1291 fps** | 204 fps |
| chroma U/V, `radius=1`, `group_size=10` | **383 fps** | 186 fps |
| chroma U/V, `radius=1`, `group_size=16` | **164 fps** | 92 fps |
| chroma U/V, `radius=1`, `group_size=32` | 8.5 fps | 12.5 fps |

The radius=1 row is 6.2x vszip and the temporal matcher is ~62% of it; the same
content at radius=0 runs 1.26x faster (3.96x vszip's 408 fps). A wide group is
still behind the CPU reference until its fused solver gets the same treatment.

Accuracy, against vszip and against an independent f64 exact-SVD oracle
(320x240 / 640x360, `sigma=3`; max abs diff, "bad" = pixels over 1e-5):

| | vs vszip | vs f64 exact oracle |
|---|---|---|
| vsfeel (default) | 2.9e-3 (640x360) | 3.1e-5, 47 bad |
| nssfactory CPU (`nss.WNNM`, built from `reference/vapoursynth-nssfactory`) | 4.7e-3, 889 bad | same |

The port is f32 end to end; there is no f64 path any more.

## Implementation

- `src/filters/wnnm/wnnm.cpp` (host) + `src/filters/wnnm/wnnm.comp`: one shader
  module with `-DENTRY_GROUP/…` variants selected by `-D`. f32 internally; the
  reference is f32-only and a u16/f16 clip is widened at the edge (banner). One
  workgroup per reference block on a `step` lattice, at `min(k*step, W-bs)` on
  both axes, which is the reference's own lattice walk.
- **Spatial match phase** (radius 0): one fused kernel (`ENTRY_SPATIAL`), one
  32-lane subgroup per reference block: stages the window in LDS (`WIN_W *
  WIN_H`), keeps a sorted top-8 per lane (strict-`<` shift-insert matching
  `selectTopIdx`'s stable `(error, scan index)` order), and extracts the list
  with subgroup shuffles, forcing the centre block into slot 0.
  `VSFEEL_WNNM_NOSPATIAL=1`, no 32-lane subgroup, or a window above 1024
  floats takes the old `ENTRY_DIST` (128 threads/group) + `ENTRY_SELECT` pair.
- **Overlapping spatial blocks** (`block_step <= block_size/2`, G divides block
  and step, 2..4 block tiles/side): `ENTRY_TILE` (`-DTILE_G/_R/_S`) gives a
  16x16 thread grid GxG tiles, shares distances across containing references,
  keeps top-8 in registers, and runs extra clamped-edge passes off the step
  grid. Fma column sums and a tile tree change rounding; <2x reuse (8/6, 12/8)
  keeps `ENTRY_SPATIAL`.
- **Temporal match** (`radius > 0`): the predictive search is sequential (each
  layer seeds from the previous selection), so one kernel stops after the
  selection and publishes a record per *centre*. Each lane keeps its own sorted
  top-GS (strict-`<` insert, scan-index ties); the spatial phase and every
  layer's locations reduce the lanes' heads with subgroup shuffles
  (`TOP_HEAD`/`TOP_TAKE`), so the selection has no per-tile barriers. `fr_tile`
  stays for `GS`/`PS_NUM` > 8 or a wider workgroup. It runs at **32 threads per
  group**; a 128-thread group left three quarters idle (1.6x at 32). Wave64-only
  devices take `-DWG=64 -DTFULL=64`.
- **Per-centre match cache** (`radius > 0`): a centre's selection serves all
  `2r+1` outputs that consume it, so `CACHE`/`RING` key match records by centre
  frame in a persistent ring spanning the in-flight requests (`numThreads +
  2folds`, rounded to a power of two). The host tags slots (`centre or
  INT_MIN`) and dispatches only missing centres, each with its own `locs`
  region so those dispatches overlap behind one barrier. Records store the
  position in the centre's own window and consumers rebase it
  (`layer_base_of`). Tags publish after the submit and a cached frame starts
  with a whole-queue barrier, so record order is submission order. Its
  `min(160 MiB, range, vram/8)` budget is claimed from the graph and halves
  the ring when records do not fit; `VSFEEL_WNNM_NOCACHE` drops it.
- **Per-plane radius**: each plane owns its window end to end: its `4r+1`-entry
  address table, scratch and dispatch widths, estimate ring, cached-fold mask
  and match tags (a tag one plane published says nothing about another's). A
  spatial plane beside a temporal one uses the spatial matcher and keeps its
  records in the per-frame match buffer, so the two never share a slot.
- **Native 16-bit transport**: processed planes widen into a persistent
  device-local ring of `4*Rmax+2` slots; each plane copies its own window and
  the address table points at those slots, one linear range per copy with
  `STRIDE` in samples. Only processed planes convert (sigma-0 is a bit-exact
  copy) and an `rclip` gets its own slots. Slots tag after submit and a 16-bit
  frame holds the ring lock through its submit behind a whole-queue barrier;
  clamped positions collapse to one queued copy per (set, plane, frame). The
  ring must not use `gpuExecUsesBuffer` (it frees on submission).
  `wnnm_copy.comp` has one arm per depth: the integer arm applies
  `(code * gain - neutral)` with the frame's `_Range` (219/224 limited with
  luma 4096 and chroma 32768), the half arm widens exactly, and the finish
  inverts or narrows to half.
- **The f32 staged ring is sized by the frames in flight**: it takes
  `4*Rmax + clamp(threads, 2, 8)` slots, shrinks toward the old floor, and
  retires under pressure by handing its buffer to the recording in flight. A
  ring that does not fit its `vram/4` share or one descriptor's range, or that
  fails to allocate, drops to per-frame staging.
- **Estimate phase** (any radius, `group_size <= 8`), three kernels over
  `NG * (2*radius+1)` slots, so each phase runs at the width its work needs:
  - `ENTRY_GRAM`: 8 lanes per group, lane l takes column l of every patch row.
    Each lane accumulates the whole outer-product sum over its pixels and a
    three-step `subgroupShuffleXor` tree adds the eight partial matrices; lane 0
    stores it row-major, one writer per element. Groups come from
    `gl_SubgroupID`/`gl_SubgroupSize`, not local invocation index; a device
    without shuffle or 8-lane subgroups takes the fused kernel instead.
  - `ENTRY_SOLVE`: one thread per group, with the Gram, the eigenvectors and
    every rotation index in **registers**: the sweep is written out over its 28
    pairs (`JSWEEP`), since one dynamic index moves both 64-float arrays to local
    memory. 20 sweeps, branch-free rotations, and the four corners set from the
    closed form (`app - h`, `ajj + h`, zeros) rather than rotated. No sorting:
    `M = sum_k gain_k v_k v_k^T` is order-free, so only rank 0 must be known.
  - One accessor, `match_rec(slot)`, is the record's address for *every* read
    (count, positions, layers); reading the count from the linear slot instead
    is invisible while the ring slot equals the fold and wrong everywhere else.
  - `ENTRY_APPLY`: 8 lanes per group, lane l taking column l of every patch row
    so both the loads and the atomics are consecutive words; the output columns
    come from the 64-entry `M` in registers. A temporal fold scatters only the
    patches whose source layer is its own destination slab (`fold_dest`), which
    is how the reference's VAggregate hands each output one slab. The weight is
    one add per matched block at its origin, summed in the finish.
  - `ENTRY_FINISH`: a 16x8 tile stages the `BS x BS` block-weight window in
    shared memory and reduces it separably before dividing the numerator, then
    stores the native depth. Compiled per block class (`-DBSMAX` 8/16/32/64):
    2.3 KiB of window at 8x8, 27 KiB at 64x64.
  - Scratch: `split_stride(m, residual)` floats per group (the Gram then M, the
    residual mean, the aggregation weight), so a larger block gets its own
    stride; it is the buffer the fused path uses for its patch matrix.
- **Wide groups** (`group_size > 8`): the matcher is its own kernel (the same
  MATCH_ONLY module, which needs no eigen workspace, so one q8 pair serves every
  group size) into the same per-centre ring, and the fused solver reads one
  record per fold instead of searching (`NOMATCH`): one estimate dispatch per
  plane for all its folds, behind a barrier. The record carries each match's
  layer, which the consumer rebases like the split path's. A record arm keeps the
  top list at `GS` and drops the matcher's arrays, so it holds 952/3352/12760 B
  of LDS at q8/16/32 against the fused 3592/5992/15400 plus `BS²*4`.
- **Fused solver**, one workgroup per group: Gram, nssfactory's round-robin
  parallel Jacobi in f32 (vszip's own Jacobi is a serial row-major sweep),
  shrink, `V diag(r) V^T`, scatter. Odd `q` takes the reference's serial
  rotation order: the padded round-robin does not converge.
- `residual` subtracts each pixel's mean over the group (sequential f32 sum,
  then divide) and adds it back in the scatter.
- Temporal (`radius > 0`) reproduces the VAggregate fold's `(frame, slab)` pairs
  including the clipped boundaries, which read some slabs twice.
- `q = min(bs^2, group_size)` picks a `-DQMAX` 8/16/32 variant; q > 32 is
  rejected (the reference allows 64), and `group_size`/`ps_num` stop at 64
  (the shader's list width). The per-frame scratch is budgeted against the
  core's VRAM allowance at creation, and each scratch buffer separately against
  the device's `maxStorageBufferRange`.

### Numerics

The f32 estimate reproduces vszip's f64 *decisions* except where an eigenvalue
sits within ~1e-5 of the shrink threshold (~0.2% of groups), which moves the
affected pixels by up to 1.4e-2 (typically ~3e-3): a deliberate trade for 13.5x
on the estimate, with the bound documented in the tests (`REF_TOL`). The
default-parameter error against an f64 exact-SVD oracle is 3.1e-5 with 47 bad
pixels at 640x360, 150x closer than the nssfactory CPU reference (4.7e-3, 889
bad); `REF_TOL` keeps both references' own spread visible.

### Tests

`tests/test_wnnm.py`: parity against `vszip.WNNM` (spatial sweep, `rclip`,
per-plane sigma, `residual`, `adaptive_aggregation`, starved and tiny frames, odd
geometry, temporal with the boundary fold), the fused f32 path
(`VSFEEL_WNNM_NOSPLIT`; there is no f64 path) including the wide-group record arm
against that fused search, self-consistency (determinism,
parallel load, request order, frame props, GPU chaining), creation variants and
every error path. Per-plane radius has no reference, so each plane of a mixed
configuration is graded against a single-plane run at that plane's radius (the
atomic-ordering floor is the only difference), plus the short-list repeat rule,
a mixed-radius request order with and without the cache, and the u16 chain on
the mixed radii. Native depths are graded against the same filter on the
manually widened clip (u16 limited and full range with and without `rclip`) to
**1 code**, f16 to **half an ulp**, plus a sigma-0 bit-exact copy.

## Performance

- **Wide groups reuse the cached matcher too (ABBA `.so` A/B, 1080p f32,
  `sigma=[0,3,3]`, `radius=[1]`: 383 vs 162 fps at `group_size=10`, 162 vs 83 at
  16, and 8.4 vs 7.4 at 32 at a 30% spread).** Splitting the matcher out also
  halves the estimate's LDS (5992 B fused at q16, 3352 record-reading), so the
  win is larger than the search the cache removes. `VSFEEL_WNNM_GPUTRACE` at
  360p prices the cached matcher at 374 us against the estimate's 3332 (q16)
  and 314 against 37130 (q32): the fused solver is where the rest is.
- **The solved-M cache is worth ~19.6% where it fits (1284 vs 1074 fps on the
  chroma default) and its budget now scales with the device allowance (up to
  512 MiB), so three-plane 1080p keeps it too.** The cache removes the cached
  folds' Gram and Solve; shrinking the match ring to make room instead loses
  more than it gains (see Historical).
- **The matcher's LDS footprint was the occupancy limiter (839 -> 917 fps).**
  Its per-group arrays were sized for the fused path (`top_*` 64 entries,
  `refblk` 256 floats), 3 KB of the 32 KB LDS a CU has; the split temporal
  variant only needs the top list at `GS` and a `BS*BS` reference block, which
  took it to 2 KB and the shader from 11 to 16 subgroups/SIMD. The matcher is
  latency-bound, so occupancy is worth more than any single kernel change.
- **The planes' estimate dispatches overlap (917 -> 984 fps).** Every per-plane
  region (accumulator, patch scratch, ring slots, address table) is disjoint,
  but the frame recorded one plane's match, Gram, solve, scatter and normalize
  before the next plane's, with a barrier after each. Recording phase-major
  (both planes' matchers, then both Grams, and so on) lets the GPU fill the
  eigen step's idle CUs with the other plane's work; it is one thread per group,
  so a single plane's dispatch leaves most of the CU empty.
- The per-centre cache took the temporal default from 270 to 430 fps; making the
  tags order-independent recovered the out-of-order requests to 473, fixing the
  record-count read took it to 505, spanning the core's request depth took it to
  839, and the occupancy and phase-major rounds took it to **984**. Request order
  is not sequential: 38% of vspipe's frames arrived out of order.
- **The spatial match is one fused kernel and +16% end to end** (ABBA `.so`
  A/B, 1080p f32, `sigma=[0,3,3]`, `radius=[0]`: 2698 vs 2323 fps, +16.1%; 5 s
  medians 2697 fps against vszip's 457). It removes the per-frame distance
  buffer (14.7 MiB at 1080p chroma) and the selection dispatch; the old frame
  was match ~0.25 ms of 0.62 ms.
- **The tiled matcher wins across overlapping shapes** (ABBA `.so` A/B, 1080p
  f32 `clip.mkv`, `sigma=[0,3,3]`, `radius=[0]`: 8/4 1279 vs 922 fps (+39%),
  16/8 1534 vs 1255 (+18%), 8/2 +34%, 16/4 +46%, 12/4 +34%, 6/3 +28%; 8/6
  -25% and 12/8 +1% stay fused). At 8/4 match 0.72 -> 0.42 ms; vs vszip mean
  5.7e-6 / 93.6 dB (lane 1.2e-5 / 90.2 dB); tile vs lane max 3.1e-3.
- **The 2-byte transport costs nothing measurable** (pre-cache): 987 fps (u16)
  and 989 (f16) against 984 (f32). The conversion copy is roughly what the
  shorter source uploads save, so a caller need not add a `depth` node.
- The benchmark chain (device-resident frames, no decode) and the live-decode
  screen differ only by the decoder: 984 fps vs a decode-bound 560-630. The
  screen that read ~630 while the benchmark read 505 was the small ring
  re-searching every fold (see Historical).
- Staging the search window in LDS is worth 1.17x on the whole frame (ABBA,
  n=12: 1140 -> 1329 fps): the SSD's two global loads per term become two LDS
  loads from the 2 KB window the workgroup shares.
- The three-kernel split took the estimate from 0.74 ms (one 32-thread
  workgroup per group, fused) to 0.41 ms, and 815 -> 1100 fps, because the eigen
  step gets a whole thread per group with the matrices in registers instead of
  one warp cooperating over LDS.
- f32 is **13.5x** the f64 estimate (ABBA, n=8: 41.8 vs 553.5 fps when the frame
  was 24 ms), which is why there is no f64 path at all now; sizing the fused
  group kernel to 32 threads was another 553 -> 815.
- Porting the split estimate to temporal took the chroma `radius=1` default from
  24.5 to 99.5 fps: the estimate was the fused kernel's f64 half there too.
- The temporal matcher's cost was almost entirely its **serial top-k insert**:
  ablating it gave 2353 fps, and replacing it with the parallel rank selection
  gave 101 -> 178. Shrinking the selection tile from 256 to 32 candidates (the
  rank is quadratic in the tile) took it to 190, and cutting the list arrays from
  256 to 64 entries (they were the whole 64 KB LDS budget, i.e. occupancy) to
  **270 fps**. `ps_num` now stops at 64, where those arrays do.
- **The denominator is one weight per block at its origin, summed in the finish
  (alternate A/B, n=6, 1080p 5 s medians: 1200 vs 1177 fps at the benchmark
  default, +2.0%; 2192 vs 2036 at `radius=0`, +7.7%).** The apply adds up to
  eight weights per group instead of `BS*BS` per member, and the finish stages
  the `BS x BS` window in a 16x8 tile and reduces it separably (one-frame
  `VSFEEL_WNNM_GPUTRACE` screen at 360p, radius 4: 24 vs 14 µs, so the tile
  costs ~10 µs against the scatter saving). Largest where the scatter is a
  bigger share (spatial); the finish variant is classed by `block_size`
  (`BSMAX` 8/16/32/64: 2.3 KiB of shared window at 8x8, 27 KiB at 64x64).
- Match cost is bounds-checked: `bm_range` 3 vs 7 was flat when the Jacobi
  dominated, so it is one global load pair per SSD term, not the window size.
- `group_size=1` and `bm_range=0` collapse to a 1x1/1x1 estimate and are 5x
  faster, which pointed at the estimate path in the first place.

## Historical

- **2026-12-16 — the temporal matcher selects in lanes (+17.9%, RTX 5070).** A
  lane-local sorted top-GS with `subgroupShuffleXor` head reduction replaces
  `fr_tile`'s barriers/merges; two candidates share a pass (`block_dist_ref2`).
  ABBA `.so` A/B, 1080p f32, `sigma=[0,3,3]`, `radius=[1]`: RTX 5070 963 vs 817;
  RX 7900 XTX `GROUP_WG` 32/64: 1594 vs 1335 / 1522 vs 1287; output unchanged.
- **2026-12-14 - overlapping spatial matching shares tile distances (up to
  +46%).** General GxG tiles with G dividing block and step (16x16 thread grid,
  block 2..4 tiles per side, step at most half the block), with extra clamped
  edge passes for lattices off the step grid, were measured across shapes
  (+39% at 8/4, +18% at 16/8, +34% at 8/2, +46% at 16/4, +34% at 12/4, +28%
  at 6/3; 8/6 -25% and 12/8 +1% gated off). Tile summing uses fma column sums
  and a tree over tiles, so near ties move: on 1080p `clip.mkv` chroma (8/4)
  tile vs lane is 3.1e-3 max / 1.4e-5 mean and vs vszip 5.7e-6 against 1.2e-5.
- **2026-12-14 - spatial WNNM matches in one subgroup kernel (+16%).** The
  radius-0 `ENTRY_DIST` + `ENTRY_SELECT` pair wrote 225 distances per group to
  global and read them back in a second dispatch. `ENTRY_SPATIAL` runs one
  32-lane subgroup per group, computes pairs of adjacent candidates, keeps each
  lane's sorted top-8 in registers, and extracts the list with subgroup
  shuffles; the distance buffer is gone (14.7 MiB/frame at 1080p chroma). ABBA
  `.so` A/B, 1080p f32 `sigma=[0,3,3]`, `radius=[0]`: 2698 vs 2323 fps (+16.1%);
  5 s medians 2697 vs vszip 457. The `win` array sized from `WIN_W * WIN_H`
  needs the ternary macros fully parenthesised: a missing paren folded the
  product wrong and reproduced the narrow-window LDS overrun.
- **2026-12-13 - a wide group caches its matcher too (+95% at `group_size=16`).**
  `group_size > 8` now runs the q8 MATCH_ONLY matcher into the same per-centre
  ring and reads one record per fold in its fused solver (`NOMATCH`), carrying
  the record's layer for the rebase. ABBA `.so` A/B, 1080p f32 `radius=[1]`:
  383 vs 162 fps at `group_size=10`, 162 vs 83 at 16, 8.4 vs 7.4 at 32, flat at
  the default 8. The split also halves the estimate's LDS. Traps: the estimate
  needs its own dispatch (otherwise the accumulator denominator stayed zero,
  reading NaN), and `top_t` comes from the record even with the cache off.
- **2026-12-02 — a source ring that does not fit stages per frame instead.**
  Creation rejected a configuration whose f32 slot ring exceeded its `vram/4`
  share, one descriptor's range, or which simply failed to allocate, even
  though the per-frame staging path needs no persistent buffer at all. It now
  falls back to that path (the ring only saves the re-copies). Forced through
  the new fault-injection knob on the 360p f32 clip, frames 0/7/12/23 differ
  from the ring arm by 1.8e-7, inside the aggregation's own run-to-run 2.4e-7.
  No throughput claim: the fallback is the slower arm by construction, and on
  the target the budget checks that could reach this path never bind (per-frame
  scratch is held to `vram/8` and is over twice the ring's bytes at every
  radius), so it is a range/out-of-memory fallback in practice.
- **2026-11-29 — the f32 source ring is sized by the request depth (+4.5%,
  RTX 5060).** `4*Rmax+2` slots covered two frames in flight where the core
  keeps eight, so tags evicted and frames re-copied slices they had;
  `4*Rmax + clamp(threads,2,8)` took 311.2 -> 325.4 fps (1080p yuv420 f32,
  default args, ABBA n=12), and +0.07% on an RX 7900 XTX with staging forced.
  Growing it unconditionally failed creation against the suite's 70 MiB
  `maxStorageBufferRange` knob, hence the shrink-to-floor cap.
- **2026-11-19 — the solved-M estimate ring moves as `vec4` (+2.8% RTX 5060,
  flat on RX 7900 XTX).** `EstBuf` holds one 68-float record per cached
  centre; `ENTRY_SOLVE` wrote 64 scalars and `ENTRY_APPLY` read them back
  scalar. The ring is now a `vec4` view: 17 16-byte accesses each way, with
  `EST_BASE >> 2` exact because every plane base is a multiple of 68 (17
  vec4s). The stored floats are identical lane-for-lane; the padding floats
  are now deterministic zeros and unread. Same-session ABBA: RTX 5060 (1080p
  yuv420p10, chroma radius=1) 257.05 -> 264.45 fps (+2.80%, 6/8 pairs); RX
  7900 XTX (1080p f32, default benchmark config) 1305.5 -> 1306.3 fps
  (-0.06%, 24 samples), i.e. neutral where the scalar loads were already
  coalesced.
- **2026-11-18 — the f32 window lands in a persistent slot ring too
  (+18.6% r=1, +25.7% r=2, f32 1080p, RTX 5060 Laptop / GB206).** The
  2-byte path's slot ring was extended to f32: each window's planes live in a
  frame-slot-indexed device-local ring (tagged per slot, written only on a
  miss, the same per-frame queue barrier and post-submit tag publish), so a
  frame that shares window layers with the previous re-copies nothing.
  Byte-verbatim copies (no widening kernel), ordered by a COPY->COMPUTE
  barrier. Same-session ABBA, `--filter wnnm --format f32 --gpu-cache-mb 4096
  --cache-frames 400`: r=1 **218.2 -> 258.7 fps**, r=2 **157.3 -> 197.6 fps**.
  Output unchanged; 129 wnnm tests passed. The ring follows the f32 staging
  default, so it is NVIDIA-only in practice; `VSFEEL_WNNM_STAGECACHE=0`
  restores the per-frame staging. With staging forced on, an RX 7900 XTX
  measured +0.8% r=1 and +3.2% r=2 (same-session ABBA, f32 1080p), so the ring
  itself is not NVIDIA-specific.
- **2026-11-16 - the window's planes are staged per frame (+469%, f32 YUV420).**
  The float path hands kernels the source planes' device addresses and the
  matcher and the estimate read them several times per frame, so those reads were
  the whole filter on an RTX 5060. Each plane is now copied once per frame into
  filter-owned device-local memory (with the device-address usage bit) and the
  address table points at the copy; with no guide clip the reference slot reuses
  the source's copy instead of staging the same plane twice, and the 2-byte path
  stages `c.src` for its widening pass the same way (copies recorded before the
  widening dispatches, so one COPY->COMPUTE barrier covers them). Same-session
  ABBA, `--filter wnnm` (default `sigma=[0,3,3]`, `radius=[1]`): **31.8 -> 209.9
  fps**, vszip 83.3 in the same session. The copy costs 3.5% on the RX 7900 XTX,
  so staging is NVIDIA-only by default (see `notes/BILATERAL.md`).
  `VSFEEL_WNNM_STAGE=0` restores the in-place read.
- **2026-11-12 - the aggregation weight moves to the block origin (+2.0% /
  +7.7%).** The scatter's cost was not the atomic type: replacing both atomics
  with a plain store had measured flat (769 vs 814 fps) and was read as "do not
  den box-sum", but that variant kept every per-pixel store. Moving the weight
  to one add per matched block, and summing the `BS x BS` block window per pixel
  in a 16x8 shared tile in the finish, measured 1200.2 vs 1176.8 fps at the
  benchmark default (+2.0%) and 2191.8 vs 2036.0 with `radius=0` (+7.7%) (jpbd
  1080p, 5 s medians, alternate A/B n=6). Fixed-point accumulation is still not
  worth it.
- **2026-11-10 - the match ring and the estimate cache are capped by the VRAM
  allowance.** The ring budget was `min(160 MiB, range)` and the estimate
  `min(512 MiB, max(320 MiB, limit/8))`, so a 1 GiB device could plan a
  270.9 MiB chroma-only estimate cache against its 128 MiB eighth (135.5 MiB at
  a 32-slot ring), and a 512 MiB device could plan a 134.5 MiB ring against
  64 MiB. Both budgets are now `vram/8` with no floor, the ring's literal
  256-slot cap is gone (on a >250-thread core it cut the ring below the request
  depth: 256 instead of 512 at 320x180, and a short ring costs ~3x the matcher's
  time), and the estimate keeps its 512 MiB ceiling. The 1080p/32-thread plans
  are unchanged (ring 64/32, estimate 270.9/404.4 MiB), so no perf change here;
  the device-limit tests pin the new caps.
- **2026-11-10 - folding the accumulator clear into the normalize pass is
  byte-neutral.** The fill wrote 7.9 MiB per frame at the chroma default and
  23.7 MiB with three planes; a folded accumulator (one persistent buffer, the
  normalize pass storing 0 to each cell after reading it) replaced that with the
  same bytes of stores: 1266.0 vs 1260.6 fps (chroma default) and 385.1 vs
  385.1 (three planes), ABBA n=12 over 5 s runs, both inside the 2-4% spread.
  Removing the fill *entirely* (a persistent buffer never cleared, for timing
  only) also measured flat, 381.5 vs 380.0, so the fill is free and the report's
  ~1% was bandwidth arithmetic rather than a measurement. Reverted; the fill and
  its transfer-to-compute barrier stay.
- **2026-11-07 - the matcher width follows the device's wave.** The group and
  temporal-matcher kernels were fixed at `-DWG=32`, the measured RDNA3 shape, so
  a wave64-only device (GCN/CDNA) ran one reference block on half a wave. Both
  entries now also ship `-DWG=64 -DTFULL=64` (one candidate per lane, `cand` and
  the tile arrays +32 entries = +384 B of LDS) and creation picks them when the
  device cannot launch a 32-lane wave. The target reports a 64-lane *default*
  subgroup size (RADV) but has `minSubgroupSize=32` and size control, so it
  keeps the 32-thread arm, which the A/B confirms: 64 threads is 1% slower on
  both the fused (`group_size=32`) and the temporal (`radius=2`) matcher at
  1080p, medians of 12, and a 64-lane wave predicts exactly that. The temporal
  and fused pixels are unchanged (<=4.2e-7, the atomic floor).

- **2026-11-05 - the stride probe is short, after the geometry checks.** A
  65535x65535 GRAY16 clip allocated an 8.6 GB probe frame before the lattice
  check; the probe now reads only the width-dependent pitch, and WNNM's
  block-lattice checks run before it. No output change.
- **2026-11-01 - the lattice and the conversion ring are checked for 32-bit
  overflow.** `gx * gy` is an int32 spec constant, so a 65535x65535 plane at
  `block_step=1` wrapped it negative; the 16-bit copy's destination offset is a
  uint32 element index, so a large ring (2 sets x 62 slots) wrapped too. Both are
  now rejected at creation, before the (one-row) probe frame or any ring
  allocation. No perf change.
- **2026-10-30 - the estimate-cache budget now follows the device allowance.**
  Three processed 1080p planes need ~404 MiB for the solved-M ring, so the old
  fixed 320 MiB target dropped the cache and the all-plane arm paid for it: 333.4
  -> 387.2 fps (+16.1%, 5 s ABBA, n=12). The budget is now
  `min(512 MiB, max(320 MiB, limit/8))`, so a small device keeps the old target;
  the chroma default already fit and is unchanged (1284.1 vs 1283.4 fps).
- **2026-10-30 - shrinking the match ring to keep the M cache does not pay.**
  1080p chroma default: ring 64 with the cache 1284 fps, without it 1074
  (-19.6%); ring 32 with 1108, without 968; ring 16 with 815. At three planes
  ring 32 with the cache was 332.6 against 334.6 without, so the lost match hits
  cancel the estimate gain. The budget, not the ring, was the lever.
- **2026-10-30 - compacting the temporal location scratch is not worth it.**
  Inflating the per-frame locs allocation 2x/4x without touching its bytes left
  the default arm at 1279.4/1277.2 fps against 1284.4, so only the allocation
  size changes and nothing measurable depends on it. Each searched fold also
  needs its own region for the matcher dispatches to overlap, which compacting
  would serialize; not shipped.
- **2026-10-30 - a failed pipeline creation freed the input nodes once per
  failure.** The split branch created gram, solve and apply before checking any
  of them, and every failing `add` called `set_error`, which frees `clip` and
  `rclip`: with a 64-invocation cap three failures released the same nodes three
  times (the reported error was apply's, not the first). Creation now returns
  after each pipeline and `set_error` clears the freed pointers. No perf change.
- **2026-10-30 - boundary windows queued duplicate conversions.** `queue_copy`
  only checked published tags, so every window position that clamped to the same
  frame queued another copy into its slot before any tag moved (61 per plane on a
  one-frame `radius=15` clip), and the equal writes raced. Pending copies are
  deduplicated by set, plane and frame: 183 -> 3 conversions on a three-plane
  one-frame clip. Interior frames are unchanged.
- **2026-10-30 - the Gram reduction assumed local invocation indices were
  subgroup lanes.** It grouped by `gl_LocalInvocationIndex` and XOR-reduced the
  groups, but Vulkan does not promise that order matches `gl_SubgroupInvocationID`
  on any driver. Groups now come from `gl_SubgroupID`/`gl_SubgroupSize`, and a
  device without shuffle or 8-lane subgroups falls back to the fused kernel.
  The default A/B is flat (1278.9 vs 1276.3 fps) and frames match to the 3.0e-7
  atomic floor.
- **2026-10-30 - the scratch limit measured the sum against a per-buffer cap.**
  `maxStorageBufferRange` caps one descriptor's range, and every per-frame
  scratch region is its own buffer, so a 70 MiB device rejected 1080p luma
  `radius=1` at the defaults (126 MiB sum, 60 MiB largest buffer). Each buffer
  is checked now; the aggregate VRAM budget is unchanged. No perf change.
- **2026-10-30 - the split Gram and the fused Jacobi wrote shared state from
  several lanes.** All eight Gram lanes stored the same 64 words and every
  rotating pair assigned the same `jflag`; equal values are still a write race
  under Vulkan's memory model. Lane 0 now stores the Gram and `jflag` is an
  `atomicMax`. Output matches the old build to the 3.6e-7 atomic floor; the
  default and `group_size=10` A/Bs are flat (1276 vs 1271, 135.4 vs 135.6 fps).
- **2026-10-30 - a failed match-ring allocation left the pipelines on the
  cached layout.** The ring was allocated after the pipelines were specialized,
  so falling back to per-frame slots rebuilt the host layout but not their
  `cache`/`ring`/`match_base` spec constants (1.08e-2 wrong under the forced
  failure). The ring is now allocated before any pipeline is created, so the
  fallback settles the layout first; no perf change.
- **2026-10-30 - freeing a filter released neither input node.** `WNNMFree`
  deleted the state but never freed the `clip`/`rclip` references taken by
  `mapGetNode`, so a discarded graph kept its upstream nodes alive. They are
  freed in teardown now; no perf change.
- **2026-10-25 - `radius` is per plane, like `sigma`.** Each plane's address
  table, fold count and match/estimate records are its own, so a spatial plane
  can sit beside a temporal one; the frame requests the widest plane's window.
  Perf-neutral on the default arm (ABBA, n=12: 1275.0 vs 1275.3 fps), and the
  mixed configurations are graded against single-plane runs.
- **2026-10-25 - solved M cache (+18.0%).** The split path keeps each centre's
  8x8 M and weight in a persistent ring keyed by the match slot; Gram and Solve
  skip folds already in the match ring and Apply reads the cached M. Default
  1073.2 -> 1266.8 fps (5 s ABBA, n=12), 270.9 MiB at 1080p; disabled at 4K or
  for residual when the 320 MiB estimate budget does not fit. Cached vs
  no-cache pixels differ by 8.9e-8.
- **2026-10-25 - the cache budget respects maxStorageBufferRange.** The
  ring budget was a fixed 160 MiB, so on a device with a smaller
  storage range the ring passed the budget, failed allocation and the
  cache was dropped whole. It is now `min(160 MiB, range)`; reproduced
  at 70 MiB on the 1080p luma-only ring: cache off (ring=3) before,
  cache on with 64 -> 32 slots (67.2 MiB) after. Default arm unchanged.
- **2026-10-25 - ps_num 33..64 merges in parallel (+97%).** The running
  list was capped at SELCAP=32, so those folds fell back to a serial
  O(span*cap) insert on thread 0. `fr_tile_wide` keeps the KMAXL-wide
  list, drops the largest entries from the ends and merges backwards in
  place; `ps_num=33` temporal went 200.3 -> 317.7 fps and `ps_num=64`
  85.5 -> 168.4 (1080p, 5 s ABBA, n=12), while the default stayed 1076.2 ->
  1077.0. LDS is unchanged.
- **2026-10-25 - the temporal matcher's dispatches overlap (+9.1%).**
  Every per-centre dispatch had a full barrier after it because all folds
  shared one `locs` region. Giving each fold its own region and recording
  the planes'/folds' dispatch back-to-back before one barrier took the
  default arm from 986 to 1076 fps (5 s ABBA, n=12). Costs 3x locs scratch
  (10.6 -> 31.8 MB/frame at 1080p chroma).
- **2026-10-25 - the temporal distance buffer was dead.** `dists` was laid
  out and allocated for every split configuration (~14.7 MB/frame at 1080p
  chroma) but only the spatial matcher reads it. Gated to `radius=0`; default
  fps 986.6 -> 986.9 (n=6, 5 s) and the per-frame scratch is smaller. No
  output change.
- **2026-10-25 - the 16-bit source ring could be overwritten in flight.** The
  whole-queue barrier that orders slot reuse was recorded only on the
  match-cache path, and the 16-bit path did not hold the cache lock, so a later
  frame's copy could enqueue before the frame whose slot it reused (RADV's
  in-order queue hid it). The ring path now takes the same lock through submit
  and always records the barrier; native-u16 `radius=0` fps is 2179.8 ->
  2174.5 (-0.24%).
- **2026-10-25 - parameter bounds match the kernels.** `group_size` above 64
  overran the shader's 64-entry lists and `bm_range`/`ps_range` at `INT_MAX`
  overflowed the layout; they now stop at 64 and 4096. The README matches. No
  pixel change below the caps.
- **2026-10-25 - the split matcher overran `win[]` on narrow planes.** The
  guard was `WIN_W^2`, but the row stride is clamped by the plane width while
  the staged height follows its height: 32x200 at `bm_range=13` stages 32x34
  floats and wrote past the 4 KB block (8.4e-4). The guard now tests
  `WIN_W * WIN_H`. No default-arm change.
- **2026-10-25 - the split residual mean overran its fixed slot.** The mean
  vector was a 64-float region sized for `block_size=8`, so any larger block
  wrote into the aggregation weight and the next group's Gram (1.04 output
  error at `bs=9`). It is now `M` floats with a per-`M` stride, and the mean
  divides instead of multiplying by a reciprocal, matching the reference. No
  default-arm change.
- **2026-10-25 - the serial merge's barrier was non-uniform.** Both `fr_feed`
  fallbacks (`group_size` or `ps_num` above 32) called `barrier()` inside
  `if (tid == 0)`, so the next tile overwrote `cand` under the feeding thread:
  `group_size=33/64` was 1.5e-2/1.9e-2 wrong and once reset the device. Hoisted
  out of the branch; now <= 2.1e-3 against vszip. No default-arm change.
- **2026-10-24 - the matcher's occupancy and the planes' overlap (839 -> 984
  fps).** Two changes, each graded A/B on the default arm. The temporal
  matcher's per-group LDS was 3 KB, sized for the fused path; cutting it to the
  split path's real needs (2 KB) took the shader from 11 to 16
  subgroups/SIMD: 839 -> 917. Then the frame was recorded plane-major with a
  barrier between every dispatch; recording phase-major over both planes (their
  buffers are disjoint) lets the eigen step's idle CUs run the other plane's
  work: 917 -> 984. Rejected: reordering the Jacobi sweep to the round-robin
  schedule for ILP (no measurable change, so the arithmetic stayed as it was),
  and moving the cross-frame queue barrier after the matcher (+0.5%, and only
  safe while the ring spans the in-flight window).
- **2026-10-24 - the cache ring spans the request depth (505 -> 839 fps).** The
  ring held two folds' worth of slots (8), but the core keeps one request per
  thread in flight (32 here), so a centre's tag was evicted before the
  neighbouring frame that would hit it ran: 0.95 of 3 centres hit and every
  frame dispatched the matcher for all folds, roughly doubling its GPU time
  (2.45 vs 1.18 ms). Sizing it from `numThreads + 2folds` (64 slots, 68 MiB at
  1080p chroma) gives 1.99 of 3 and one matcher dispatch per frame; a 160 MiB
  budget halves the ring when the records do not fit, which keeps a partial
  cache instead of dropping to per-frame slots. The live-decode screen (631 fps)
  had hidden this because the decoder limits how many frames are queued, so the
  filter looked like it had submission-side headroom; `vspipe -r 8` reproduces
  the fast arm exactly and `-r 32` the slow one.
- **2026-10-24 - the temporal matcher looks a centre up once (270 -> 505 fps).**
  Three changes, each measured A/B on the default arm: 32 threads and a
  32-candidate tile for the temporal matcher (the fused matcher ran 128 threads
  for a 32-wide tile, so 96 lanes hit barriers and nothing else: 1.6x), the
  per-centre match cache (one search per centre, tags and a ring instead of a
  request-order cursor), and a one-line fix to the record count. Traps this
  round: (1) the count read went through the *linear* slot while every other
  field went through `match_rec`, which is invisible while the ring slot equals
  the fold and drops a fold's whole contribution wherever a clip boundary clamps
  the centre - the request-order test caught it on frame 0 only, at 5.2e-3,
  while every other frame agreed to 3e-7; (2) wrapping the temporal path in a
  cursor that invalidated the cache on any out-of-order frame made it useless,
  because vspipe's requests are not in order; (3) a vspipe screen whose input is
  CPU-resident measures the upload, not the filter, and made radius 0 and 1 look
  identical - probe with `std.GPUUpload` or not at all.
- **2026-10-24 - f32 only, and the benchmark measures chroma + `radius=1`.** The
  benchmark now mirrors the filter's real use (`sigma=[0, s, s]` on the f32 clip,
  temporal search): 24.5 fps with the fused f64 estimate, 83 with the same kernel
  in f32, 99.5 with the split estimate on all folds. Deleting f64 removed the
  `EIG_DOUBLE` variants, `VSFEEL_WNNM_NOF64` and the `shaderFloat64` device flag.
  Two traps: the temporal match record must be keyed by *fold index* (the
  clamped centre can repeat), and the fold's destination slab has to filter the
  scatter, or the three folds average instead of accumulating.
- **2026-10-24 - LDS staging for the matcher (+17%).** The distance kernel read
  both patch pixels through L1 for every term. Staging the clamped search window
  (1024 floats = 4 KB, shared by the workgroup's 128 threads) took 1140 -> 1329
  fps. Windows above 32x32 (bm_range > 12 at bs 8) keep the global path: the
  test folds at pipeline creation because both sizes are spec constants.
- **2026-10-24 - the split estimate and the f32 decision.** Three kernels
  (Gram / solve / apply) plus a one-thread-per-group register Jacobi took the
  estimate from 0.74 to 0.41 ms and 815 -> 1100 fps; the f32 solve was chosen
  after measuring that f64 was 13.5x. Two bugs worth remembering: the lane
  partials were per-lane *rows* of the Gram, which no shuffle can reduce (each
  lane must own the whole outer-product sum), and a rotation must set the four
  corner elements from the closed form after the column and row passes, because
  both passes touch them. 16 sweeps is not converged in f32 (2.4e-3 output
  error); 20 is, and 24/30 give the identical answer.
- **2026-10-24 - the references are not identical, and vszip is the accurate
  one.** Building the nssfactory CPU plugin (`.scratch/nss`,
  `cmake -DNSS_BUILD_CPU=ON`) and diffing it against vszip showed 1.1e-6
  agreement on small frames but 4.7e-3 / 889 pixels at 640x360, up to 2.0e-2
  with `sigma=10`. An independent f64 exact-SVD implementation of the same
  algorithm (`.scratch/nss/oracle2.py`, added as mode E of
  `.scratch/wnnm/proto.py`) matches **vszip to 1.8e-7 and the f64 port to
  1.8e-7, but nss by 4.7e-3**: where they disagree, nss's f32 SVD is the one
  that is wrong. So matching vszip is matching the algorithm, and the f32
  estimate's 3.1e-5 is still two orders closer than the "trusted" oracle.
- **2026-10-23 - round-robin Jacobi (3.77x).** The nssfactory schedule replaced a
  serial chain of ~28 dependent f64 rotations per sweep: 11.04 -> 41.57 fps
  (ABBA, n=6). Two traps: the schedule needs an even index count, so odd `q`
  pads the stride and keeps the serial order, and the parallel form accumulates
  `v <- v J` where the reference accumulates `J^T v`, so the eigenvectors arrive
  as columns and need one transpose before the sort.
- **2026-10-23 - f32 was rejected on the old kernel, and that verdict is void for
  the new one.** With the fused f64-era kernel, f32 Gram/Jacobi gave 1.1e-5 on
  64x48 but 2.2e-3 on 640x360 against vszip, and feeding f32 vectors to f64
  Rayleigh quotients did not rescue it (2.17e-3) because a near-degenerate pair
  straddling the threshold rotates the f32 basis itself. The *mechanism* stands,
  but the current f32 split reaches 3.1e-5 against the exact oracle, so the new
  arithmetic is not the old arithmetic; the difference is the branch-free
  20-sweep register Jacobi with the corner corrections.
- **2026-10-23 - first port.** A numpy prototype picked the arithmetic and
  fixed two reading errors of the temporal fold (the slab index is `n-m+r`, and
  the clipped boundaries read some `(frame, slab)` pairs twice); three kernel
  bugs then showed up as 1e-3..1e-1 diffs: the temporal seed list was not
  restored per direction, the stable merge filled from the wrong end, and the
  plane base offsets were byte counts where the kernels index elements.
- **Void, do not quote.** All per-phase numbers taken on 12-frame vspipe
  "screens" before this round are garbage: they said the match phase was 15 ms of
  24 ms when the graded A/B said 0.5 ms. The screens swing 10-25% and one of
  them misattributed the whole frame.

## Open work

- **The depth-sized f32 ring assumes consecutive frame numbers** (vspipe's fifo
  order, not a guarantee); its win is inferred from tag eviction, not logged.
- **The eigen step is the next latency-bound dispatch (~0.18 ms after the M
  cache, 0.26 before).** One thread per group means ~2 waves/SIMD whatever the
  group count, mostly a dependency chain (560 rotations of two transcendentals
  each). A warp-per-group LDS Jacobi measured solve 0.18 -> 0.26 ms and the
  frame 1.16 -> 1.18 ms; a 4-lane-per-group shape (8 groups per warp) is the
  only remaining lever.
- **The pre-cache default frame was 62% match, 18% apply, 15% solve, 4% gram,
  1% finish (GPUTRACE frame 5: 0.72/0.21/0.18/0.04/0.01 ms of 1.16 ms; the
  cached frame is the banner's 0.78 ms).** The matcher is at ~8 waves/SIMD;
  its 32 threads are right for the tile and barriers, but the SSD chains are
  latency-bound. The remaining lever is more groups per workgroup (two groups
  of 32 with subgroup barriers, per-group arrays via `gl_SubgroupID` and LDS
  under 1 KB) or one warp per reference block with the top-K by shuffle
  argmin; both need the candidate loop to stop using workgroup barriers.
- The M cache removed the cached folds' Gram+Solve; Apply is now the second
  cost (~0.21 ms). The estimate ring is `vec4` now; caching the per-centre
  estimated patches would skip Apply entirely but costs far more memory.
- What is left in the matcher itself is the SSD traffic: each candidate reads
  its 64 pixels from global (the reference block is already staged). The
  spatial pass could stage its window like `ENTRY_DIST` does, but `win` costs
  4 KB of the LDS that the occupancy depends on.
- **The spatial matcher's remaining cost is its SSD loop and per-lane top-8
  insertion.** The old distance/selection path stays for windows over 1024
  floats or devices without a 32-lane subgroup. Sharing overlapping-block
  comparisons is the next spatial lever.
- **A wide group's fused solver is now the whole frame** (~90% of it at
  `group_size=16`; the 32 case is still behind vszip). Reusing a centre's solved
  M there needs a `qmax²+1`-float record per group per centre: 8.5 MB per centre
  per plane at 1080p chroma `group_size=16`, so a request-depth ring costs 544 MB
  against the 512 MiB budget. Porting the split estimate to `q = 16/32` needs a
  different eigen step: 16x16 f32 does not fit in registers (nssfactory switches
  to 16 lanes per group over LDS).
- q > 32 is rejected (LDS eigen workspace); the reference allows 64.

### Do not retry

- **KMAXD-sized matcher lists.** The LDS saving vanishes above kk=32
  (`next_pow2` saturates at 64) and the lists are not the occupancy limiter
  there; the wired build measured +1.59% against an R08-only arm on an RTX
  5060, inside noise, and a revival needs the full host LDS-model wiring.

## Debug env vars

- `VSFEEL_WNNM_DEBUG=1` (formerly `VSFEEL_WNNM=1`) - creation banner and
  per-frame lines (geometry, scratch bases, qmax, estimate path, cached folds,
  conversions).
- `VSFEEL_WNNM_TIMING=1` - per-frame host split (acquire/record/submit).
- `VSFEEL_WNNM_DUMP=<frame>` - dump each searched centre's selected group
  (errors, positions, temporal slot, kept count, weight) to stderr. Cached
  centres are not re-traced, so they are omitted.
- `VSFEEL_WNNM_NOCACHE=1` - no per-centre match cache: one record per fold per
  frame (the fallback path, and the A/B arm for the cache).
- `VSFEEL_WNNM_STAGE=1|0` - stage the window's planes per frame, or read them
  in place (default: the device row; `VSFEEL_STAGE` sets it for every filter).
- `VSFEEL_WNNM_STAGECACHE=1|0` - re-copy only window slots that fell out of the ring, or re-stage every plane per frame (default: on where staging is on).
- `VSFEEL_WNNM_NORING=1` - forces the match-ring allocation to fail, so the
  per-frame fallback runs through the same teardown as a real out-of-memory.
- `VSFEEL_WNNM_NOSRCRING=1` - forces the f32 source ring's allocation to fail,
  exercising the staging fallback on a device whose ring does fit.
- `VSFEEL_WNNM_GROUP_WG=32|64` - force the group/matcher workgroup width instead
  of taking it from the device's wave.
- `VSFEEL_WNNM_RING=<n>` - cap the match ring at the next power of two (below
  one fold pair's slots the cache is dropped); the ring-size A/B knob.
- `VSFEEL_WNNM_NOEST=1` - keep the match cache but recompute every fold's M;
  the A/B arm for the solved-M cache.
- `VSFEEL_WNNM_ESTBUDGET=<MiB>` - override the solved-M cache budget.
- `VSFEEL_WNNM_GPUTRACE=<frame>` - one-shot GPU timestamps around the match,
  Gram, solve, apply and finish dispatches of that frame, printed to stderr.
  Feed the filter device-resident frames or the number is the upload.
- `VSFEEL_WNNM_NOSPLIT=1` - take the fused kernel for the split path's configs
  too (the `group_size > 8` code path).
- `VSFEEL_WNNM_NOSPATIAL=1` - use the old distance/selection spatial matcher.
- `VSFEEL_WNNM_SKIPMATCH=1` / `VSFEEL_WNNM_SKIPGROUP=1` - ablations: skip the
  match phase or the estimate phase (output is garbage, timing only).
- `VSFEEL_WNNM_NOGRAM=1` / `VSFEEL_WNNM_NOSOLVE=1` / `VSFEEL_WNNM_NOAPPLY=1` -
  ablations: skip one estimate dispatch (output is garbage, timing only).
