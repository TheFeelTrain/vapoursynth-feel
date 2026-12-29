# BM3D — notes

**shipped.** Vulkan port of mawen's CPU V-BM3D (`reference/VapourSynth-BM3D`), matching
as its release 12 does. Oracle is `bm3dvk2` (HolyWu's Vulkan port of the same code).

- **The matcher follows the CPU source to the order of equals**: by frame, then y, then x
  (Historical). What is left is rounding: 1.0-4.1% of the samples of 1080p frames differ in
  the basic estimate, at most 0.007% in the final one. The CPU orders by the 8-bit MSE as a
  float, the shader by the sum. That has the CPU's order but one `fma` per multiply-add, so
  ~1/3 of candidates differ by 1 ulp, on purpose (Do not retry). Both matchers spell the
  `fma` out. Written as `g + d * d`, an RTX 3060 rounded 4 of 42 distances differently from
  Blackwell, which swapped near-ties: up to 93 codes, on Turing and Ada too. RADV still
  rounds the first row its own way (Historical).
- The matcher is graded coordinate-for-coordinate against a scalar CPU model
  (`tests/bm3d_oracle.py` + `VSFEEL_BM3D_MATCHTRACE`), on both kernels wherever the fused
  one supports the settings.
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

RTX 5070 Ti Laptop (driver 615.78, 80 W), 1080p f32 luma of real footage in VRAM,
same parameters, fps as medians of 12-20 interleaved slices, one instance per
process:

| arm | r=0 | r=1 | r=2 | final r=0 | final r=1 | final r=2 |
|---|---|---|---|---|---|---|
| vsfeel | **1619** | **1013** | **748** | **1419** | **894** | **687** |
| vszip 25 (Vulkan) | 1515 | 926 | 671 | 1298 | 814 | 624 |

RTX 5090 (driver 620.85), the same at r=1 / 2 and final r=1 / 2: **4287 / 2980 / 3734 /
2800** against vszip's 3864 / 2856 / 3471 / 2605.

vszip does less there: it keeps two candidates per neighbour frame, not eight, and
drops a second window that starts within two pixels of the first.

Radeon 8060S (Mesa 26.2), 1080p f32 luma of real footage, r=0 / 1 / 2: **1915 / 1054 /
784** fps against vszip's 1364 / 702 / 507, before the faster search with motion.

## Implementation

One file per job: `bm3d.comp` (match/group/filter, or with `-DSPLIT_FILTER` the
filter alone), `bm3d_match.comp` (the split's matcher), `bm3d_agg.comp` (normalize),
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
  predictive windows, each origin once (matching the CPU's `GenSearchPos`/`unique`): it
  belongs to the first window that has it. What decides is a direct SSD against the same
  fixed reference patch (shifted-column reuse is invalid and changes ranks); bounds only
  spare it where it can't count. A frame keeps its best eight qualifying candidates in
  `(error, y, x)` order; only its first `ps_num` seed the next frame, a frame without
  any leaves the seeds as they are, and both temporal directions restart from the
  current frame's seeds.
- **The fused kernel ranks at 8 bits and decides exactly.** A tile is 5x5 origins of
  one block. Its samples are scaled to the block's own range, with some room around it,
  and rounded to 8 bits: a distance is then two energies less twice a dot product, four
  samples an instruction. A block keeps its 16 nearest and measures them exactly,
  nearest first, until nothing further down can enter the group or seed the next frame:
  8-9 of 360 origins in the centre frame, 3-4 in each other one. Where the list ends
  before that, one more pass over the tiles measures the rest: in 2-6% of the workgroups
  of a calm neighbour frame, but 30-48% with motion, where clamping to the block's range
  lets 58 origins through and 3 count. The means' difference, another safe bound, leaves 7.
  Why both are safe is in `bm3d.comp`; the scale has to be the block's, not the tile's.
- **Its eight blocks share their work.** 64 lanes work off the tiles of all of them, and
  the exact distances too; one lane a block keeps its lists. All of it goes through
  shared memory behind workgroup barriers, so the search needs no subgroup operation.
  A place in a list has up to 16 bits, enough for 256 origins each way: both
  `2*bm_range+1` and `bm_range+2*ps_range*radius+1`, since the windows can move apart by
  two `ps_range` a frame. There are two seeds. Beyond either, and on AMD GPUs without the
  dot product (`...4x8BitPackedUnsignedAccelerated`), the split pair runs.
- **The split's matcher picks the same groups, bit for bit.** Two lanes own a block and a
  step compares it with 10, 14 or 18 origins side by side (`bm3d_match_tile`), so a sample
  is loaded once for up to eight of them, as aligned vec4s shifted into place. One key,
  place in the window x plane + y x stride + x, is the tie order and the position; it fits an int
  because the ring's sample count does. One list of seven runs over all frames, and only a
  frame's best `ps_num` are kept beside it. The block's lanes search the first window of a
  neighbour frame; the odd row and what the later windows add go into a pool the whole
  workgroup works off, because that part differs from block to block. The distances travel
  back to the block's own lanes through shared memory. Every lane sums the same counts and
  so takes the same rounds, and every barrier is unconditional.
- **The group is the block and the best seven of all frames, nearest first**, full or
  not. Equal distances go by time, t-2 before t-1 before t+1, and not in the order of the
  search. So seven zeros end the fused kernel's search only once none is of a later frame:
  the frames behind the block come after it in the search and before it in the list. Until
  then, once the seeds for the next frame are settled, it measures no more than there are
  later ones. A trace doesn't take that exit; the still content of
  `test_bm3d_split_kernel_matches_fused` does.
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
- **The group transposes twice, not four times**: rows, columns, members, shrink,
  members, columns, rows, so each direction turns the group once. It
  goes through shared memory two members at a time (5% of a frame at r=0 on a 5070 Ti
  Laptop; the fused kernel uses its lists' words for it). The forward outputs
  are `precise`: fused into the next axis they move by an ulp, and coefficients at
  the threshold flip (1.3e-3 in 3 of 288 test planes).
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
- **Rings.** Accumulator ring `2*max_radius+1` slots (capped by clip length), keyed by
  frame index, zeroed on assignment and reused only after retirement; every entry uses
  that floor, so a spatial plane stays live until the widest window completes. Source
  ring `2r+3`. Radius accepts 0..16. Radius 0 has one slot of each for all frames: a
  frame is one submission behind a full barrier, so none of another frame runs inside
  it. Four slots fell out of a Radeon 8060S's last-level cache: one takes normalize from
  109-124 to 27-38 us and a frame to 0.89-0.95 (1080p, f32 and u16, GPU time).
  Persistent allocations share a quarter of the core's VRAM allowance — an oversized
  temporal config fails at creation — and the finished-frame cache (40 frames max)
  claims the rest via `vsfeel_cache_claim`, polls at frame boundaries, and shrinks or
  regrows as the grant moves. Entries reserve cache capacity atomically across entries:
  one at a time deadlocks concurrent colour runs (~40%, entry 0 vs entry 1).
- **Atomics.** Estimation uses hardware buffer float atomics where the device
  reports `shaderBufferFloat32AtomicAdd` (`VK_EXT_shader_atomic_float`; the plain
  load/store/exchange bit is not enough), else the reference's `atom_add_f` CAS
  loop (`-DNO_FLOAT_ATOMICS`; `VSFEEL_BM3D_CAS=1` forces it). Both arms declare the
  accumulation buffer `coherent`. There is no cheaper fallback (shared atomics
  cannot help: a group's patches land anywhere). The CAS loop's retry bound counts
  the temporal centres (`8*(2*radius+1)*cells^2`, `cells = ceil((2*bm_range+8)/block_step)+1`);
  creation rejects a config whose bound exceeds `UINT32_MAX` in uint64, so no
  `shaderInt64` variant is needed (comment in `bm3d.cpp`).
- **Fused or split comes from `src/core/vsfeel_devices.h`.** AMD on RADV runs the
  fused kernel, everything else the split pair: 1.35-1.9x the fused one on a 5070 Ti,
  3.5-5x on an RTX 3060.
- **Radius 0 reads 32-bit float input planes in place**, with either kernel. Against a
  copy: +5% for the basic and +9% for the final estimate on a 5070 Ti Laptop, +4% and
  +7-8% on an RTX 5060 and an RTX 3060, 12% and 24% less GPU time a frame on a Radeon
  8060S (fused). Other depths and RGB need the copy to become float, a joint entry to
  have its planes in one buffer. A plane has no tail rows: the tiles of both searches
  stop at its end, and one smaller than a tile (20-28 samples a row for the split, 12x12
  for the fused kernel) is copied.
- **`extractor_exp` rounding must stay under `precise`** (`bm3d.comp`): `(x + E) - E`
  pre-rounding per addend. RADV folds the pair to `x` when E is a known spec
  constant, so the `precise` qualifier is load-bearing. A future walk over the SSD
  must pin its rounding rather than match the shipped arms.
- **Degenerate paths.** `sigma < FLT_EPSILON` copies a plane through; with no plane
  above it the filter is not built. Validation runs before that shortcut:
  `extractor_exp` in [0, 127], `th_mse` finite and non-negative (saturated to
  `FLT_MAX` when it does not fit a float, raised to `FLT_TRUE_MIN` when a positive
  value underflows — spec constant 17).
- **The split matches the next centre beside this one's filter**, into the other of two
  handoffs. That takes one source frame more (`n+2r+1`), which a request only asks for if
  another is waiting or the GPU is behind (`gpu_behind`), and never again once it failed.
  The clear stops at the centre's window: the next one's newest slot still holds the frame
  about to be normalized. A budget too small for two leaves one for all planes.
- **Submission.** Everything records through the exec pool; the filter owns no pool,
  timeline or fence, and one submission holds a frame. Cross-frame handoff is one
  full pipeline barrier at its start. R80 API: `clip:vnode:gpu` in/out with `ffGPUOutput`;
  an unprocessed plane is shared from the centre frame.

## Performance

Current-frame mechanisms only; superseded numbers live (at most) in Historical.

- **The matching rules set a floor** (5070 Ti Laptop, 1080p): 356 distances a block at r=0
  and about 4 x 92 more at r=2, whose arithmetic alone is 127 of the split matcher's 310 us
  and 258 of 855. Compare cycles there and not times: the 80 W limit moves the clock.
- **Where the fused kernel's time goes** (Radeon 8060S, 1080p, r=0; priced by leaving
  parts out, instruction counts mislead): ranking 220 us, exact distances 70-90, filter
  180, of which 80-90 are the atomic adds. At r=2 the filter is 270-320 of 1070-1290 us,
  its atomics 150-180.
- **Shared memory decides how many waves of the fused kernel run.** 5.4 KB a workgroup is
  the measured best. At 9.5 KB the compiler sees that fewer waves fit and spends the
  registers it saves (144 to 252 VGPRs): 17-22% slower at r=0, 11-12% at r=2. At 3.3 KB,
  with the lists passed on in halves, more waves fit and it is 4-5% slower.
- **An atomic add costs by the cache line it touches, not by the float** (8060S): 16.6 M
  adds take 256 us in runs of 8 and 92 in runs of 16 or 32. A block's rows are runs of 8.
- **The pass for the rest stays out of the ranking's loop.** Inside, it cost calm footage 5%,
  though it hardly ran. With that and the means, r=2 takes 0.87 of the time with motion, other
  footage 0.92-0.97, r=0 the same. In fps: 1.10-1.15x on the public clip's first 100 frames,
  which move most, 1.03x on all 1000.
- **1920x432 on a Radeon 8060S stands in for 1080p on an RX 7900 XTX**: the same load per
  compute unit. 1249 and 1537 fps on 100 and 1000 frames, the real card 1286 and 1546.
- **Its worst case is noise far below an 8-bit step** (sd 0.0005): the scale cannot tell
  the origins apart, nearly all blocks need the extra pass, and r=0 takes 1.10 of the old
  kernel's time, r=2 0.89. Room of 1/255 around a block's range makes that 1.24 and 1.05,
  1/1023 costs real footage 2-3%. Flat frames take 1.05 and 0.69; there it matters that
  equal distances stay in raster order, so the first zeros end a frame's search.
- **What release 12's matching costs**: nothing at r=0 and r=1, 1-2% of the fps at r=2, 5-6% at
  r=4 on an RTX 5090. With motion 3% on an RTX 3090 and 6% on a Radeon 8060S, all of it the search
  past an unmatched frame; flat frames 2% and 5%, to find each earlier frame's seven zeros.
- **The matcher's longest warp decides on a large chip.** One takes 36 / 82 / 117 us at r=0
  / 1 / 2 (RTX 5070); a frame has 2040, which is 12 per SM on an RTX 5090.
- **Filter beside matcher, not behind it**, r=1 / 2, final r=1 / 2: RTX 5090 1.10 / 1.09 /
  1.11 / 1.12, 5070 Ti 1.16 / 1.15 / 1.13 / 1.13, 5070 1.10 / 1.11 / 1.05 / 1.06 in fps, basic
  into final 1.08-1.13. With a download behind the filter only 1-8% of requests met another
  one, and only `gpu_behind` made r=2 gain (1.02-1.15). Starting at one unfinished submission
  cost 6-7% at r=1 with two frames in flight.
- **What the matcher's time goes on** (RTX 5070, r=0, each left out): the block's own two
  loads a row 24%, the tile's five 21%, shifting 13%, lists 7%, half the multiply-adds 3%.
- **Equal distances must stay out of its lists**, a third of it on a constant frame, and a
  search ends once only zeros could enter: 1.6-2.0x in fps there, 0-1% lost on heavy grain.
- **A load costs NVIDIA one lookup per cache line its 32 lanes touch**, 8-9 lines with one
  lane per block. In a neighbour frame every block has its own window and nothing coalesces.
- **The second window is mostly the first again**: 10-40 of its 81 origins are new over six
  clips, but a warp pays for its worst block, hence the pool. Only a step wider than a
  window covers both: at `ps_range=5` ten origins took four times the steps of 14.
- **The split pair keeps no array in private memory, and must not start to.**
  NVIDIA's driver 620 leaves the filter's short loops alone and puts the 64 values
  they index into memory: 640 bytes a lane on an RTX 5090, 15-50% slower than the
  kernels before the rewrite. Driver 615 promotes the same module, so a 5070 Ti
  Laptop shows nothing. The loops are therefore marked `[[unroll]]`, and `spirv-dis`
  must show no `Function` or `Private` array in `bm3d_filter*` and `bm3d_match`.
  glslc ignores the mark, without a warning, when the trip count is a specialization
  constant, the loop breaks, or an `if` in it holds another loop; so the matcher
  loops to `MAX_SEEDS` and tests `PS_NUM` inside, and the scatter is eight calls.
  Modules grow (filter 50 → 307 KB, matcher 118 → 219 KB), creation takes 0.2-0.3 s
  a pipeline as before. The CAS fallback keeps its row loop: unrolled, 64 retry loops
  took 6 s to compile.
- **To see it, read "Local Memory Size" in the pipeline statistics**
  (`VK_KHR_pipeline_executable_properties`). NVIDIA reports 2^36 plus the bytes per
  lane, so only the low 32 bits count. It also spills into shared memory: the filter
  declares 2112 bytes a workgroup, the rest is spill. Driver 615.78, 1080p, r=0 / 1 / 2:

  | kernel | private, bytes per lane | shared, bytes | registers |
  |---|---|---|---|
  | matcher | 0 / 16 / 16 | 1472 | 128 |
  | filter | 16 / 16 / 16 | 3008 / 2880 / 2880 | 128 |
  | filter, final | 0 / 16 / 16 | 2112 / 4032 / 4032 | 164 / 168 / 168 |
  | normalize | 0 | 4992 | 38 |

  RADV reports no scratch and no spills for the fused kernel.
- **Normalize takes four pixels per thread** and sums rows straight from vec4 loads:
  77 → 34 us on a 5070 Ti Laptop, -10% on an 860M, bit-identical.
- **The launch is 32 threads, or one subgroup where that is wider.** The fused kernel
  asks for 64 lanes: waves of 32 are 8-10% slower at r=0 on a Radeon 8060S and 3-16% at
  r=2. 128 threads gain nothing. `VSFEEL_BM3D_WORKGROUP` forces.
- **Widen at copy time; a u16 ring is a pessimisation.** The SSD re-reads each source
  sample once per candidate origin out of an L1-resident window, so halving the bytes saves
  no DRAM traffic while the load path doubles (+3% at 1080p when widened at copy time). f16
  is the same io-only win and inside the noise at the benchmark config (f16 972–978, f32
  960–973, u16 970–974 fps, 1000 frames x3): the ring and accumulator stay f32. Narrowing
  the transport ships; narrowing the processing mode does not (see Open work).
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

- **2026-12-25 — lost on the way to a faster search with motion** (8060S, r=2, kernel time):
  - The rest's origins handed to all lanes, one each: 0.83-0.87 with motion like the pass
    that ships, but 1.02-1.07 where many tiles are left. The rounds cost more than idle lanes.
  - Up to four lanes sharing a tile's origins: the same time. The samples read are the limit.
  - Testing the means with all rows in registers: 256 VGPRs instead of 144, 1.35-1.40.
  - By simulation only: the means in the ranking itself would spare most of the pass, but
    every tile would pay for it; those of a tile's middle columns alone spare almost nothing.
- **2026-12-25 — two or four centres side by side in one submission, not taken.** A 1080p
  frame has too few workgroups to fill a large GPU to its end, and the fused kernel only adds,
  so nothing forbids it. On 1920x432 (see Performance) two took 0.90-0.94 of the kernel's
  time, and 91% of the centres found a partner at 16 requests, but fps rose by 1-5%, with
  four by 7%; 1080p on a Radeon 8060S by 2%. It takes an accumulator per centre more and a
  request that asks for later sources, which can then fail it.
- **2026-12-24 — a Radeon and an RTX pick different blocks where two are practically
  equal; left as it is.** Mesa turns the first row's `fma(d1, d1, fma(d0, d0, 0))` into
  `fma(d0, d0, d1 * d1)`, which SPIR-V allows, so 3% of the distances are an ulp off. An
  RTX computes the formula as written. With 8 bit material at 360p this moves up to 20 of
  3600 runs of 64 samples in luma, by 44 codes on average at most. Neither is wrong, the
  CPU rounds a third way, and a fix would add work to the matcher that RTX cards run.
- **2026-12-24 — lost on the way to filter beside matcher**, all with the same groups:
  - Four lanes a block, for warps half as long: 0.96-0.97 of the fps at r=1 and r=2 on an
    RTX 5090, 0.75-0.87 on an RTX 2080 Ti.
  - Unrolling the matcher's eight rows in the centre frame: 13% off the pass at r=0 on an
    RTX 5070, nothing at r=2, 16-37% slower on an RTX 2080 Ti.
  - Tiles of twelve from an aligned sample on, which need no shifting: 10% off at r=0, 11%
    slower at r=2, where fewer second windows fit in with the first.
  - Neighbour windows from the middle row out, and limits from a tile's two best before it is
    inserted: within 1%.
  - Reading the temporal window's source planes in place, by address: basic -1 to +2%, final
    0 to +2% on an RTX 5070 and 5070 Ti. Skipping the copy without replacing it had promised
    7-9%, but a ring that never changes fetches no new frame either.
  - One accumulator slot more, so that clear and copy run beside the last normalize: under 1%.
- **2026-12-24 — the fused kernel gets its present search.** Before it, a lane walked four
  rows of candidates at once with exact distances. Lost on the way, all on a Radeon
  8060S at 1080p, two clips, against the old fused kernel's time unless said otherwise:
  - The same tiles and shared lists with exact distances throughout: 0.75-0.96 at r=2,
    1.01-1.36 at r=0.
  - Summing the estimates in shared memory before the atomic adds: with shared float
    atomics the filter takes 545 us instead of 243, without any 6-35% more than now.
  - Bands of rows at r=2, so that the frames stay in the cache: 1.23-1.52 of a whole
    frame at a time with 4 bands, 1.75-2.14 with 8.
  - Transposes by shuffles as before, not through the lists' words: 2-5% slower.
  - A filter with fewer operations (the transforms' factors folded into one): equal at
    r=0, 3-5% faster at r=2, but coefficients at the threshold flip and move 0.07% of
    the samples by up to 3e-4.
- **Against the fused kernel before it** (GPU time a frame, 8060S, 1080p, two clips):
  0.71-0.83 at r=0, 0.70-0.76 at r=1 and r=2, 0.76-0.82 for the final estimate, 0.58-0.73
  at `block_step=4`, 0.77-0.86 for 4:2:0. A joint 4:4:4 entry only gets to 0.93-0.96: the
  search was a quarter to 40% of its frame, the filter runs once per plane, and each more
  plane now costs more (226 instead of 180 us at r=0). The CAS build takes 0.89 at r=0 and
  0.79 at r=2.
- **On NVIDIA the old matcher was bound by loads**, 22-27 source loads and 16 patch
  reads per candidate, 77% of the frame at r=2. Now 5.6 vec4 loads. What is left at
  r=2 is arithmetic 56%, loads 32%, list updates 11% (each priced by doubling it);
  at r=0 loads and lists are free and the issue rate binds.
- **2026-12-23 — an 8-bit lower bound before each distance loses on NVIDIA.** Only 9-20
  of about 360 centre origins can still enter a group once a good one is known. Bounding
  all of them with `dotPacked4x8` took half of the split matcher's time (r=0, 5070 Ti
  Laptop), but verifying the rest is a chain of load, sort and new limit that mostly
  waits. Four versions, all with the same groups: 1.18-1.31 of the matcher's time at r=0
  and 1.24-1.56 at r=2. The fused kernel does it differently, and there it pays.
- **2026-12-23 — walking down candidate columns, as WNNM's matcher does, gains nothing.**
  It saves loads, which the ten-origin tile already shares: 0.99 at r=0 on a 5070 Ti
  Laptop, 0.99-1.08 on an 860M. At r=1 and r=2 it chose wrong groups on NVIDIA only,
  likely from arrays filled under a condition, which validation does not report.
- **2026-12-23 — the split pair stays off on RADV.** What it costs hangs on the footage:
  GPU time against the fused kernel at r=0 / 1 / 2 is 1.11 / 1.08 / 1.15 on one clip and
  1.09 / 0.91 / 0.97 on another (Radeon 8060S). An 860M had it ahead, so do not judge
  the large parts by it.
- **2026-12-23 — summing a group's overlapping patches before the atomic adds loses.** It
  cuts 512 adds a block to 156-267 at r=0 but takes 128 registers to 176-192: the
  filter pass is 17 / 17 / 4% slower at r=0 / 1 / 2 on a 5070 Ti Laptop, a frame 13% on
  an 860M at r=0.
- **2026-12-23 — the split pair is rewritten for NVIDIA (1.3-1.5x on a 5070 Ti
  Laptop).** The device-specific arms went with it: register patch, per-candidate
  walk, LDS estimate, warp-per-block. Lost on the way, all exact and at 1080p r=0-2:
  - Two rows per tile: 80 sums live at once, so the compiler spills 3-4 KB into shared
    memory. 7% faster at r=0, equal at r=2.
  - Both windows copied to shared memory first: loads fall 5x, but 10 KB per
    workgroup leaves ten warps resident. Equal at r=2, slower at r=0. Copying one
    sample at a time instead of eight rows at once cost another 45%.
  - One loop for centre, own and pooled tiles: smaller code, 10% slower.
  - Only a tile's own two best as seed candidates: 6% slower at r=1 and r=2.
  - 8-byte loads and unrolled rows in the centre frame: inside the noise.
- **2026-12-15 — the four-row item ships** (until 2026-12-24). The shared-patch four-row item took the
  7900 XTX to 1288 fps and the 5060 to 321.84 vs 273.05 fps (+17.9%). The item mask that
  preceded it lost 3.6% and is gone.
- **2026-12-05 — Ampere and Ada take the split.** Fused is 1.70 ms/frame against 1.03 +
  0.40 split on a 3080 Ti (1080p f32, two interleaved 2x3 s rounds): the arch row
  decides, not the vendor. Launch width 256 lost 68%; 32 vs 64/128 was within 0.4%.
- **2026-10-10 — split on RADV loses** (RADV ABBA 800f×3 n=12: 950.5 vs 824.9 fps,
  −13.2%; still 3.3% slower, 1057 vs 1023, with the estimate a no-op — RADV re-reads
  the group the fused kernel keeps in registers; handoff-barrier narrowing changed
  nothing). Superseded per-vendor by the arch row above; do not force
  `VSFEEL_BM3D_SPLIT_KERNEL=1` on RADV.
- **2026-12-05 — one 32-lane warp per block is a dead end (-33%).** The merge it
  forces is not amortised: search 0.795 → 1.560 ms (1080p f32).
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
- **2026-10-09 — force-unrolling the fixed-trip loops is a dead end in the fused
  kernel; reverted.** (The split pair needs it, see Performance.)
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
- **2026-12-28 — the matching of the CPU plugin's release 12.** Three rules differ from the
  releases before it: a frame without a match no longer ends the search in its direction,
  a group that isn't full is sorted by distance too, and equals go by frame, y and x, where
  `std::partial_sort` had left them in the order of its heap. That order was the whole
  residual before. Within one frame both kernels already went by y and x, so radius 0
  keeps its groups.

## Open work

- **RDNA2 is not measured.** Its filter runs on the CAS loop.
- **Fewer cache lines per atomic add.** With the accumulator in tiles of 4x4 samples a
  whole 8x8 patch touches 7.6 lines instead of 11.5 on average. Not tried.
- **The rewritten pair** is measured on GB205 only. Turing to GB206 are open.
- **The 2-byte copy and store take one element per thread,** unmeasured. Four at once would cut
  their instructions 4x. The store needs 8-byte alignment, and the copy has little to gain.

## Do not retry

- **Loading the block's own rows as three vec4s at steps that are no multiple of four.**
  3-9% more matcher time than eight scalars on Blackwell, nothing on Turing.
- **Offering the split's lists a tile's best candidate first.** 230-290 passes through them
  a warp become 100-160, but each is dearer: +4-5% matcher time on real grain on an RTX
  2080 Ti (-4 to -8% on a 3060). Checking the ten again after each pass is worse still.
- **Testing for the end of the split's search after a tile, not before the next.** It
  wastes one tile a search and costs other pictures 2% of the matcher instead of 1%.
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
- **Interleaving the estimate stack's `num`/`den` arrays.** Moot now that numerator
  and per-block denominator share one frame accumulator.
- `#pragma unroll`: glslc ignores it in GLSL and ACO already unrolls fixed-trip
  loops; `[[unroll]]` forces the frontend to unroll but is not worth the build cost
  (see Historical).
- A different SSD accumulation order (a running window sum, say): it decides which
  blocks match.
- **Rounding the distances as the CPU does.** A rounding after each product instead of an
  `fma`, and the 8-bit MSE as the key, bring the basic estimate from 1.0-4.1% of the samples
  off release 12 to at most 0.06% (whole 1080p frames of the public clip), and the final one
  from at most 0.007% to none. It costs 8-10% of the fps at the defaults and 13-16% at
  `ps_range` 5 to 8 on an RTX 3090, 4070 Ti and 5070 Ti. The MSE as key alone changes next to
  nothing.
- An uncapped queue: uncapped is best or tied.
- **Curing the 18-column matcher's spill.** On Blackwell it gets 128 registers and 112-128
  private bytes a lane; an RTX 3060 and 2080 Ti give it 167 and none. Loading 16 of a row's
  28 samples first cures it and takes 5-10% off the pass alone on an RTX 5090, but both
  FAST passes run at 0.98 (luma) and 0.91-0.99 (4:2:0) in fps, 0.97-0.99 on a 5070, and an
  RTX 3060 loses 3% at r=0. Likely 167 registers leave less room beside the filter.
- **Fewer barriers for two passes in a row.** vszip's filters overlap on the one queue, ours
  do not: two interleaved take 0.84 of the sum of their times on an RTX 5090, ours 1.00, as
  each frame starts behind a full barrier. Yet at r=1 without that one and the one after
  clear and copy (wrong output, same work) the most is 1.05 basic and 1.01 final on 4:2:0
  there, 1.00-1.02 on a 5070, 3060 and 2080 Ti.
- **Looking for FAST's gap on 4:2:0 in chroma** (r=1, 0.93 of vszip on an RTX 5090): it
  takes 1.56 times luma's time for 1.5 times the pixels. vszip takes 1.38 times.

## Debug env vars

All flags are `VSFEEL_BM3D_<FLAG>`, read through `vsfeel.h`'s helpers; `TRACE` is
cached at creation, not read per frame.

- `VSFEEL_BM3D_TRACE=1` — acquire/submit/wait trace.
- `VSFEEL_BM3D_TIMING=1` — per-frame host-stage split.
- `VSFEEL_BM3D_PROFILE=1` — per-dispatch GPU kernel table at free.
- `VSFEEL_BM3D_VRAM=1` — creation-time VRAM budget and emitted cap.
- `VSFEEL_BM3D_CAS=1` — force the CAS aggregation build (A/B only).
- `VSFEEL_BM3D_OSTAGE=1` — write the aggregation through a private buffer and bulk-copy it, or store directly (default: off).
- `VSFEEL_BM3D_SPLIT_KERNEL=0/1` — force fused or split estimation (device row).
- `VSFEEL_LIMIT_VENDOR_ID`/`..._DEVICE_ID`/`..._DRIVER_ID` — tests only: pin a policy or cache row on any one machine.
- `VSFEEL_BM3D_SUBGROUP=32/64` — force the lanes of a wave.
- `VSFEEL_BM3D_WORKGROUP=<n>` — launch width, a multiple of 8.
- `VSFEEL_BM3D_NOSEARCH=1` / `NOESTIMATE=1` — ablation knobs; NOSEARCH is the
  matcher's reference-only path (what `th_mse=0` selects), so it cannot price
  the search.
- `VSFEEL_BM3D_MATCHTRACE=<frame>,<x>,<y>` — record and print the group the
  matcher selects for one reference block. `<x>,<y>` must be a reference-block
  origin, else a creation error. Waits the traced frame out.
- `VSFEEL_BM3D_GPUTRACE=1` — GPU timestamps
  (never a benchmark).
- `VSFEEL_BM3D_FAULT=<n>` — fail frame `n`: radius 0 before any command buffer,
  radius > 0 by abandoning its recording after the cursor advanced (pins the restart).
