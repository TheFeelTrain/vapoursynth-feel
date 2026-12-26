# EEDI3 — notes

Status: **shipped** — family-A semantics (eedi3m/eedi3vk2). u16/f32 bit-exact
vs eedi3vk2, with or without `hp`, except for small differences from the parallel
vcheck (k-order re-summed rolling sums, `precise` cost/relax/vcheck/cubic).
f16 is **storage-only** (half copies/AA, f32 arithmetic). EEDI3/EEDI3H/EEDI3AA
share kernels/geometry/pipelines on the **R80 GPU API** (`vnode:gpu` in,
`ffGPUOutput` out); parallel vcheck default.

Benchmark (`--filter eedi3`, the README's config; field=3, mdis=20, vcheck=2):
1080p jpbd, mask, benchmark args, 5 s medians of 3 on an RX 7900 XTX, before the
2026-12-23 row kernel (README differs):

| depth | vsfeel | eedi3vk2 | ratio |
|---|---|---|---|
| u16 | 2348 | 353 | 6.65x |
| f16 | 2167 | 242 | 8.96x |
| f32 | 2019 | 345 | 5.86x |

- **Batch size: as many frames as `vram/12` holds, up to 16** — a third of the core's
  quarter-limit in-flight budget (EEDI3AA fits fewer; RTX 4090: `EEDI3AA.md`) — **and fewer
  while the copies are the limit** (`FrameBatches::follow`, 2026-12-24). fps as a share of
  vszip's, clip and mask uploaded and the output downloaded (field=0, 1080p u16, 16
  requests), with full batches / now / always single frames:

  | RTX 5090 | 5070 | 2080 Ti | Radeon 8060S |
  |---|---|---|---|
  | 0.82 / 0.96 / 0.96 | 0.80 / 0.98 / 0.99 | 0.77 / 0.98 / 1.00 | 1.36 / 1.82 / 1.45 |
- **Radeon 8060S with the 2026-12-23 kernels** (same benchmark, medians of 2, vszip
  25 is the fastest rival there; EEDI3AA runs at 2x the source size):

| fps | main before | now | vszip |
|---|---|---|---|
| EEDI3 u16 / f16 / f32 | 956 / 989 / 466 | 2372 / 2437 / 1950 | 918 / 871 / 763 |
| EEDI3H u16 / f32 | 991 / 556 | 2101 / 1712 | 773 / 585 |
| EEDI3AA u16 / f32 | 48.9 / 27.3 | 157 / 104 | 49.7 / 27.1 |

- **RTX 5070 with the 2026-12-23 kernels** (GB205, input read in place, a 360p clip
  scaled up, medians of 3, fps main / now / vszip; EEDI3AA at 2160p, the rest at 1080p):

| mask | 615.78.08 | 620.85.02 |
|---|---|---|
| EEDI3 u16 | 1049 / 3000 / 1651 | 931 / 2937 / 700 |
| EEDI3 u16, no mask | 506 / 1658 / 1130 | 630 / 1660 / 1119 |
| EEDI3H u16 | 1053 / 2703 / 1563 | 1152 / 2655 / 1533 |
| EEDI3AA u16 | 166 / 430 / 257 | 161 / 423 / 150 |

- hp doubles the direction set and widens the relax to ±2.

## Implementation

Benchmark: `tools/benchmark.py --filter eedi3` (add `eedi3h`/`eedi3aa`, or
`--eedi3-args "hp=1"`).

Per plane the R80 path uploads nothing: it reads the core's GPU planes directly
and records mask predicate/dilation (+ transpose for EEDI3H), xpose, (hpfill),
row, vcheck/vcopy and tail blit/compose/assemble (2-6 dispatches).
EEDI3H adds `ENTRY_XPOSE` (16x16 tiled transpose, clip → R', sclip → B') and
`ENTRY_COMPOSE`; EEDI3AA adds `ENTRY_ASSEMBLEV` (vertical merge of the two
sub-frames) and reuses `ENTRY_COMPOSE` with a `comp_fuse` constant.

- **f16 is storage-only** (a third io depth): xpose copies (R'/B'),
  EEDI3AA's intermediate `v`/O_0 and the mask predicate (`MASK_HALF`) are native
  half; `dst`/`vout`/`hp` stay f32, so the result is the f32 result
  rounded once at the io store. **The AA merge spells out the chain's half
  rounding**: `ENTRY_ASSEMBLEV`/`merge_avg` narrow *before* `v1+(v2-v1)*0.5` via
  integer `half_rne` — the compiler folds a `float16_t` round trip away when it
  only feeds f32 arithmetic, and that drifted one half ulp (~2% of pixels after
  the horizontal DP). With it EEDI3AA f16 is bit-exact against the chain.
- **hp (half-pel)** doubles the direction set (spec constant 8 `HPF` = 2: `CENTER`
  in half-pel units; s1/s2 windows and gates take the half-pel direction, s0
  windows the half-pel rows for odd `u` and the kept rows at half the offset for
  even `u`, relax ±2 with halved gamma, even/odd 2-/4-tap interpolate and vcheck).
  `ENTRY_HPFILL` (one workgroup per kept row, before row) precomputes the half-pel
  rows into region `hp` (binding 8). The reference's hp fixups on masked columns
  take steps beyond ±2, so hp's table keeps 8 bits per step, and they can leave a
  direction whose tap lies a column or two outside the plane: `tap_col` mirrors it.
- **`ENTRY_ROW` is a subgroup-register DP**: a workgroup is one 32-lane subgroup that
  takes `ROWS` neighbouring rows through the columns together (4 at mdis=20, 2 at 40).
  A row has `LANES = ceil((CENTER+1)/3)` lanes, each with `K = 3` pairs of opposite
  directions ±p, which read the same samples; the relax reads its neighbours' path
  costs with `subgroupShuffleUp/Down`, so the column loop has no barrier. A column is
  one block without a branch away from the plane's edges. It needs exactly 32-lane
  subgroups with arithmetic, ballot (mask kernel) and shuffle-relative at creation.
- **No wrong value makes `ENTRY_ROW` run longer.** Every loop has a constant limit, and
  a lane's own condition never skips a shuffle, reduction or barrier; only the mask and
  "no turn in this tile" branch around them, reduced to the same value in all lanes. The
  kernel relies on the lanes rejoining after the walk's loop and after the stores that
  not all of them make: Vulkan promises that only with maximal reconvergence or
  subgroup-uniform control flow, which are not requested. The walk clamps the direction
  after every step, and full-pel to the columns in reach before the taps: noise in the
  table and the mask costs wrong pixels only (checked with GPU-assisted validation).
- **Costs**: `pool`, the kernel's shared memory, holds each kept row once per tile of 32
  columns, mirrored there. A pitch of 11 columns more than needed spreads the lanes over
  the memory's banks (+20% on a Radeon 8060S). A lane keeps the partial sums of the
  `2*NRAD` windows still open rather than their terms. u16 costs are exact, so one window
  holds s0+s1+s2; float keeps three, in the reference's order. A run of unmasked columns
  starts `2*NRAD` columns early.
- **`pbt`** holds which predecessor each direction took, one bit per candidate after the
  first: 4 bits per pair and column (8 with hp). A masked column repeats the bits before it.
- **The walk goes from turn to turn.** On real footage a path turns 6 to 16 times in 1920
  columns. Per tile, each lane makes its words into a mask of the columns that leave a
  direction as it is, and the walk jumps to the next one that does not. `old_step` has the
  reference's rules for gaps next to the plane's edges. Tiles without a direction in any
  row skip the taps along it; all loads of a tile come before its first store.
- **Who writes a pixel**: the row kernel all without a direction, and the kept rows; the
  parallel vcheck only the rest (`emit`). The serial forms still write every pixel.
- **Memory path (R80)**: every input plane is read at its own pitch from the core's
  GPU frame and every kernel writes into the output frame's own memory; the mask
  predicate/dilation and the horizontal transpose are GPU kernels too. The per-frame
  scratch (hp, dst, pbt, dmap, vout, bits, R', B', v, o0, rempty) is one
  `createGPUBuffer` per frame handed to the exec context with `gpuExecUsesBuffer`,
  so the pool reclaims it when the submission completes. One `Eedi3Job` per frame
  per sub-pass feeds `record_pass`, split into
  `kPack`/`kPrep`/`kHp`/`kRow`/`kVcheck`/`kTail` so a batch's frames are recorded with
  no barrier between them. EEDI3's parallel vcheck writes the output
  plane itself, kept rows included (`fuse_out`: no vout, no blit). Output frames are
  batched (`d->batch_size`, `VSFEEL_EEDI3_BATCH`) and cached for sibling `getFrame`
  calls (`FrameBatches` takes-or-claims under one lock — the gap used to
  return NULL with no error).
- **Only sequential access is batched** (`FrameBatches::plan`). A frame is served alone,
  pulling one input frame, until six of the last eight frames of its playback
  position were requested; from then on it gets its whole aligned block, so a
  linear run repeats almost no work. Four positions are tracked, and a step of
  more than eight frames starts a new one: the clip may be cut there, and the block
  must not ask for an input the cut skips. Reversed and
  random access stay unbatched. The invariants are in the code comment above it.
  Inside a run a request still asks for inputs a full batch past its own frame:
  asking for the block alone starved a slow CPU filter above (-29% at 8 threads).
- **A batch between CPU filters makes the two copies take turns**: nothing can be downloaded
  until all 16 inputs are up, then everything comes at once, and the GPU has work 5% of the
  time (RTX 5090). More CPU threads do not help. So `follow` halves the batch while the GPU is idle
  and three or more requests wait, and doubles it when the GPU always has two submissions
  more. One or two requests keep the full batch, which computes ahead (1.1-1.7x).
  **Only if the clip's node is the core's `GPUUpload`** (`getNodeName`; the core inserts it for a
  CPU clip). If a later VapourSynth names it differently, batches stay full, with the same picture,
  and `test_eedi3_family_batches_follow_the_load` fails. Behind GPU filters smaller batches ask
  for too few frames: BasedAA fell to 0.5x (RTX 5090, 4 requests), so it never adapts.
- `d->width_pipes` deduplicates per-width pipelines.
- **Staging (NVIDIA)**: on NVIDIA the clip, sclip and mask planes are copied
  device-side once per batch into private storage (`gpu_stage_plane`); EEDI3H
  stays in place (staging measured -2%). Jobs sharing a plane in one submission
  share its staged copy (per-submission dedup in `eedi3.cpp`): field doubling
  halves `sn` across a pair and the AA chain stages the same planes for both
  vertical sub-passes. Output staging
  (`VSFEEL_EEDI3_OSTAGE`) ships on NVIDIA for EEDI3H/EEDI3AA only; the vertical
  BLIT is flat and stays direct.

### vcheck contract (family A)

Runs once per plane **after** all interp rows exist (masked rows = cubic), on the
dst rows `dy = field` step 2; it writes `dy ∈ [2, dstH-3]` and passes the others on.

Taps at column x for interp row dy: `dst2p` = dst dy-2; `dst1p/dst1n` = dst
dy∓1 (kept source rows); `dst3p/dst3n` = source kept rows dy∓3;
`dst2n` = dst dy+2 (next interp row, still plain); `dmap[x±width]` = neighbour
interp rows' dmap.

`cint = sclip ? scpp[x] : cubic(dst1p,dst1n,dst3p,dst3n)`, which at `dirc==0` is the
stored dst value itself, so only rejected directions evaluate it; u16 cubic
`(9*(dst1p+dst1n)-(dst3p+dst3n)+8)/16` clamped [0,peak], floats unclamped.
`tline[x]=cint` directly if `dirc==0`, `max(dirc*dirt,dirc*dirb)<0`, or
`dirt==dirb==0`. Else the reference's inverse-distance blend (`d0..d3` from two
midpoint taps and three gradient sums, paired per mode, then
`a=min(max(mdiff0*rcpVthresh0, mdiff1*rcpVthresh1, max((vthresh2-|dirc|)*rcpVthresh2,0)),1)`,
`tline=(1-a)*dstp[x]+a*cint`); u16 stores round half-up into `vout`, floats
unclamped, then memcpy to dst. Tap expressions are `ENTRY_VCHECK` in
`src/filters/eedi3/eedi3.comp`. The kept rows (`g_kept`) are
found once per row: mirrored in every tap, they made the kernel three times as large
on NVIDIA (24 to 77 KB, 1.2 MB with hp).
hp's odd directions need two pixels of the row above, so its six steps were a tree of up
to 63 evaluations per pixel. `vc_ladder` first notes which pixels each step needs, then
evaluates each once, through shared memory; a row that does not fit takes the tree.

**Serial vs parallel.** The contract above is the serial walk
(`VSFEEL_EEDI3_VPARA=0`), where `dst2p` is the already-vchecked previous row.
The shipped default (`VPARA=6`) refines the un-vchecked row with that many
Jacobi steps, so rows are independent and one workgroup owns each. **The serial walk equals
eedi3vk2, 6 steps nearly do**: chains of more than 6 rows keep a rest. 30 real 1080p frames with
the defaults, u16: 6 of 31 million samples off by up to 2 codes, 130 after 5 steps, 1105 after 4;
f32 (`hp=1`, 11 frames): 1628 of 11 million, up to 3.9e-5. It comes with the content, not the
width: squashed pictures have longer chains (640x120: 6 in 3 frames). Never read the row you are writing in place — vszipcl's 1-barrier
global-read model races that way (a lane writing `dst[r][x]` read by another
computing `dst[r][x±dirc]`, up to 28 LSB at mdis=20, nondeterministic); the
parallel form escapes by construction and the serial form reads `vout`.

### Reference structure (five backends, READ-ONLY)

| ref | type | mclip | io convention |
|---|---|---|---|
| `eedi3m` (ORIGINAL) | C++ AVX2 | per-plane, same-fmt→8bit Point | native int scale (params ×1<<(bits-8)); f32 beta/gamma/vthresh ÷255; alpha unscaled; cost3 → alpha÷3; **f64 DP** |
| `eedi3vk2` | Vulkan GLSL | same as clip (planes[]) | native int scale; f32 `precise` DP |
| `vszip` | CPU Zig SIMD | single Gray→Gray8, all planes | native int scale; alpha÷3 beta÷255 gamma÷255; NO per-column clamp |
| `vszipcl` | OpenCL | **none** | **u16 normalized [0,1]** (÷65535); f32 identity; mirror-pad full mdis |
| `vszipcu` | CUDA (NVIDIA) | none | u16 normalized [0,1]; same structure as vszipcl |

**Two semantic families.** **A = eedi3m + eedi3vk2** (vsfeel's): clamped
direction set `umax=min(x,W-1-x,mdis)`, relax over `[max(-umax2,u-1),
min(umax2,u+1)]` with `umax2=min(x-1,W-x,mdis)`, MARGIN_H=12, `pbackt`
**absolute**, guard `x>=|3dir| && x<=W-1-|3dir|` else avg2, ascending-v
tie-break. **B = vszip + vszipcl:** full direction set per column via mirror pad
~3·mdis+nrad+8, `pbackt` **deltas**, center-pref tie-break; vszipcl's [0,1] u16
is a **third numeric domain** (thousands of LSB vs A). Accuracy drift at jpbd
frame 100 (1920x1080, field=1): vszipcl-vs-vszip ulp-level; eedi3m-vs-vszipcl
0.067 on 1e-4 of px (17 LSB on 3.1%); eedi3m-vs-eedi3vk2 0.067 on 0.003% —
family-gap sanity bound only (`eedi3h_vszipcl_loose`).

### Constraints vsfeel implements

- `eedi3m` validation: field 0..3; !dh ⇒ processed planes even; dh ⇒ field≤1;
  alpha+beta≤1; nrad 0..3; mdis 1..40; vcheck 0..3; vthresh*>0 if vcheck>0.
  Non-finite `alpha`/`beta`/`gamma`/`vthresh*` are rejected first (NaN passes
  every range check). vsfeel's clips differ: `mclip` must be Gray at the clip's
  width/height/frame count, any Gray depth (8/16/f32/f16 native, 10/12-bit
  converted via `SetFrameProps(_Range=1)` + Point), and a subsampled plane ORs
  the mask block under each of its pixels (vszip's rule); `sclip` must match the
  **output** info (doubled frames/axis under field/dh) and is read only when
  vcheck>0; `cost3` picks the s1/s2 search windows with the s0 fallbacks
  (`src/filters/eedi3/eedi3.comp`). Dependencies are `rpGeneral` whenever a
  batch reads past its own frame (AA's sclip is general even unbatched).
- `eedi3m` DP/backtrack: `z=(double)ppT[mdis+v] + (double)(gamma*|u-v|)` capped
  `FLT_MAX*0.9` on the f32 store; `fpath[x]=pbackt[tpitch*x+mdis+fpath[x+1]]`
  (column x's pbackt written during column x+1's DP); `copyMask` = per interp
  line last-scan dilation, `minmdis=min(W,mdis)`.
- **Mask predicate matches the reference Gray8 conversion exactly** (shader
  comment on `mask_bit`): u16 nonzero-after-conversion iff `v >= 129`;
  float (f32 and `MASK_HALF`) iff `v > 0.5/255` strict (`>=` is off by one ULP);
  byte iff != 0. Native u16/f32/f16 masks are read directly with no conversion
  node; 10/12/14-bit masks keep the reference conversion. One deliberate
  divergence: floats above ~8.42e6 overflow int32 in the reference conversion
  (byte 0) while the native path treats them as nonzero, matching eedi3vk2. The
  benchmark's mask follows the clip's depth like based_aa (same no-conversion
  path; see `tools/benchmark.py`).

## Performance

`VSFEEL_EEDI3_GPUTRACE=1` timestamps the phases inside the submission (it waits
each submission out: a diagnostic, never a benchmark config).

- **NVIDIA waits, it does not compute.** A lane waits for its own results, so speed is
  the number of rows under way: 512 registers per scheduler, so 4 workgroups at up to 128
  registers, 3 at 170, 2 above. The kernel takes 128 on Turing and Ampere and 163-168 on
  Blackwell. 7 pairs per lane spill on a Radeon 8060S and are slower.
- **Under a mask the pass waits for its longest rows** (up to 730 of 1920 columns where 7%
  are searched), however many frames share it: hence batches of 16. Longest rows first
  gained nothing, and a row cannot be split at a gap, which passes on its path costs.
- **AMD computes** (about IPC 1): there the gain is less arithmetic per column.
- **Mask dilation**: 32 lanes read 32 neighbouring samples and a ballot packs them. One
  lane per word read 32 cache lines at a time (Radeon 8060S, 8 frames: f32 500 -> 290 us).
- `eedi3h_vszipcl_loose` is a family-gap sanity bound, not a tolerance: 0.06 /
  16384 on this clip (3.9-4.0% differ, p99.9 ≤ 294 LSB). Only gross errors
  (wrong axis, broken composition) blow the fraction toward ~1.0.

## Historical

Chronological. Perf totals from rounds 2–13 are **void** (zero-mask harness,
below); the correctness fixes, accuracy proofs and mechanisms in those rounds
survive. Superseded detail is deleted, not archived.

- **2026-12-23 — the row kernel is rebuilt around its memory traffic, output
  bit-identical.** It replaces the padded plane, the per-term window rings, the
  byte-wise `pbt` with its load per walked column, the analytic seed for a masked
  left tail, the separate cubic plane `cint` and the `PROBE` ladder. Per-frame
  scratch at 1080p f32: 36.8 -> 15.3 MiB, EEDI3AA 64.5 -> 47.0 MiB. EEDI3AA's
  per-frame scratch clear is gone too: no output depends on unwritten scratch
  (`POISON`, 57 random configurations), and it cost about 10%. The `PROBE` numbers
  in the rounds below describe the old kernel.
- **2026-12-26 — the loops of `vc_ladder` take as many turns on every lane.** At widths of 125, 157,
  189, ... they hung an RTX 5070 Ti (620.73.04), see `LOOP_END` in `notes/GRAINER.md`. vcheck +1.8%
  on a Radeon 8060S (`hp=1`). `VCLDS=1` still hangs at 129, 161, 193; `VPARA=0` alone doesn't.
- **2026-12-23 — its first form hung an RTX 5070 Ti laptop (Xid 109, 615.78.08).** That
  driver compiles a variable index into a vector inside an array wrongly (`four[j][b]`
  in the walk): a 60-line shader with only the walk is wrong there and right on
  580.105.08 and 620.85.02. The wrong step led far outside the plane, which NVIDIA
  reports as a timeout and nothing else.
  **Compare the output on NVIDIA; a kernel that finishes proves nothing.**
- **2026-12-23 — the barrier before the row kernel drains the GPU (NVIDIA 620.85.02).**
  There a workgroup of at most 64 threads that uses shared memory runs far below its
  usual count after a kernel with less of it, or a long one without any, and stays so
  until the end of the command buffer: the row kernel took up to 2.8x as long after the
  mask dilation or the transpose. 128 threads and more are not affected, and neither is
  615.78.08. A plain barrier does not help; one that also waits for indirect reads
  (`gpu_barrier(..., true)`) does, and costs nothing on a Radeon 8060S. RTX 5070, u16
  with a mask: EEDI3 1403 -> 2937 fps, EEDI3H 1314 -> 2655.
- **2026-12-23 — two kernels read a buffer other threads wrote, without a
  guarantee.** The row kernel's backtrack read the other lanes' `pbt`, so that is
  `subgroupcoherent`. The serial vcheck reads the previous row's `vout`, so that is
  `coherent`, and its barrier now covers buffers: `groupMemoryBarrier(); barrier()`
  left the reads after it unordered.
  Output is unchanged. On a Radeon 8060S the one `pbt` load of the walk now skips
  the first-level cache (+1.8% GPU time at 1080p).
- **2026-11-18 — jobs sharing a plane in one submission share its staged copy
  (+18% EEDI3, +10% EEDI3AA, 1080p16, RTX 5060; +0.8%/+4.4% on an RX 7900 XTX).** A
  per-submission map from the plane's buffer to its staged copy stages each plane once.
  The bandwidth saved is only 3-6 MB per frame; the rest of the gain is unattributed.
- **2026-11-16 — the clip's planes are staged per batch (+23%, 1080p16).** On an
  RTX 5060 the pads' in-place reads measured several times slower than a private
  copy, so each frame's planes, sclip and mask are staged first (EEDI3H stays in
  place; see Implementation).
- **2026-11-05 — dependencies match the batched requests.** A batch reads
  `n..n+B-1` from all three and AA's sclip `2j`/`2j+1`; they are `rpGeneral` now
  (see Implementation).
- **2026-10-18 — f16 as a storage-only third io depth** (see Implementation).
  Full half arithmetic was rejected (ALU-issue bound; the DP does not pack).
- **2026-10-03 — hp (half-pel search), bit-exact against eedi3vk2.** `hp` was an
  accepted no-op in eedi3m ("only full pel is implemented"); eedi3vk2, vszip and
  vszipcl implement it, so vsfeel does too (see Implementation for the shape).
  Two traps: the host's pbt stride had to double with hp (a half-sized region
  corrupted the frame), and the reference's float 2-tap average in the *even*
  interpolate branch carries the integer `+1` (u16 must not add it: its store
  already rounds half-up; `eedi3.comp` comment). f32 is bit-exact except
  nrad=3 at mdis ≥ 25 (1.19e-7, the parallel vcheck's Jacobi residual). hp costs
  2.3x the full-pel row.
- **2026-10-02 — f32 bit-exactness (cost/relax/vcheck `precise` + k-order re-sum).**
  Without `precise` ACO contracts the expressions into FMAs an ulp off, and sums kept
  incrementally differ from the reference's k order: DP argmin flips up to 4.9e-2. The
  re-sum costs 1.2%.
- **The row kernel's subgroup requirements are checked, not assumed** (see Implementation).

### Pre-round-14 — the benchmark's mask was broken

The harness passed an already-scaled threshold to `Morpho.binarize_mask`, which
re-scales from the 32-bit range → 65535 → **mask 100% zero**, so every row took
the fully-masked early-out (real `vsaa`: `scale_mask(60, 8, 32)` = 15420).
Measured (700 f, ns=8): all-zero 593 fps vs vszipcl 203, real mask 274 / 202.

**Void perf record (do not quote):** rounds 2–13's totals, standings and
stream/queue knees, and round 10's "host is the wall / the DP is −1%" ladder.

What survives, by mechanism:

- **u16 bit-exact vs eedi3vk2** (round 2 onward) on every shared config — field
  0/1/2/3, dh, mdis 3..40, nrad 0..3, vcheck 0..3, custom alpha/beta/gamma/vthresh,
  sclip, mclip Gray8/16/32. f32 ~1 ulp (7.45e-9); gamma=5 + vcheck ≤5.45e-3 (tol
  5e-3). Residual flips vs eedi3m (13..1500 px of 115200, max ~3276 LSB) match
  eedi3m-vs-vk2's own count → eedi3m's f64 ordering.
- **Correctness**: the dh/field>1 segfault (`newVideoFrame2` got a null plane
  array; dst sized at source height); the nrad≥2 u16 divergence — the int path
  needs `ip=floor((t1+t2+1)*0.5)` and integer `v`, not the f32 midpoint, or 0.5
  on odd sums flips near-tie argmins; the `s2` gate keeps vk2's `x<width-u2`.
- **Dropped `ucubic`/`cost3`** (round 3): no other backend exposes them; the GPU
  family hardcodes `cost3=true` (alpha/=3, cost=s0+s1+s2) and `ucubic=true`.
- **sclip output semantics** (round 4): under field>1 sclip describes the OUTPUT
  (2N frames; 2x height under dh) — what `based_aa` supplies via
  `Interleave([s,s])`. based_aa's real call is `field = tff+2` = 3 even on
  progressive content.
- **`build_bmask_row` 6.11 → 0.28 ms/frame (22x)** (round 10, deleted host path):
  the scalar last-propagation dilation is a serial chain and dilations compose,
  so it collapses to O(log mdis) whole-array 64-bit shift-OR passes. Gotchas:
  the accumulator must span `width+mdis` bits or the right edge loses coverage;
  clear bits past `width`; the shift form equals the scalar only when
  `width >= 2*mdis`. (The shipped kernel dilates in registers; see
  `ENTRY_MASKDILATE`.)
- **Harness memory** (round 12): a bimodal f32 result was `make_aa_vpy`'s 48 GB
  `max_cache_size` plus the benchmark's decoded-frame list being **additive**,
  past 62 GB. Lower the f32 Python cap, **never** `max_cache_size`.

### Rounds 5–13 — pre-port host path (deleted by the R80 port)

Mechanism only; none of this code ships. The numbers in rounds 2–13 are void
(see pre-round-14 above), so this section keeps mechanisms, not totals.

- **`DEVICE_LOCAL|HOST_VISIBLE|COHERENT` staging written with ordinary stores
  collapsed to 27.6 fps** (RADV's coherent device memory is uncached). Origin
  of "host-visible VRAM is poison", which is **wrong for NT stores**.
- **Rolling-window costs** (round 5): the single largest kernel win. Bit-exact
  for integer pad (sums < 2^24).
- **Subgroup-register DP rewrite** (round 6): the masked-column *iteration*, not
  the DP, is the row cost.
- **Native u16 pad, NT copies, packed bmask** (round 7): pad halves CPU writes
  (16.6 → 8.3 MB H2D); `movntdqa` faults unaligned, so NT copies need
  `row_bytes%32==0`.
- **Span-skip** (round 7, shader-only, bit-exact) — see Implementation.
- **Round 8**: the GPU pad kernel is KEPT; the GPU bmask kernel is REVERTED (+7.3 MB
  H2D + 2 launches for CPU work that was already hidden); `ENTRY_VCOPY` is KEPT —
  it drops ~690 of 1080 barriers and proved barriers cost ~40 ns, not ~500 ns.
- **ReBAR direct upload**: a `DEVICE_LOCAL|HOST_VISIBLE|COHERENT` per-resource
  `up_dev`, CPU-written by the NT path, deletes the H2D and its barrier. The
  descriptor pool needs one set per *role* (pad kernel b0 = raw upload, row
  kernel b0 = built pad), or a path silently redirects writes out of bounds.
- **EEDI3H was first `Transpose → EEDI3 → Transpose`** with a 25-test transpose
  oracle (bit-exact u16 and f32); superseded by the native implementation, but the
  oracle and the vsaa integration survive. Gotcha: after `mapConsumeNode` into an
  args map, forget the pointer — `freeMap` releases it.

### Rounds 14–19 — the first honest cost model, on the pre-port build

- **Round 14**: honest ladder (900-frame runs, ns=8): **vcheck+vcopy 18-27%**, pad
  ~8%, raw gather ~8%, sclip gather ~7%, blit 4-5%. Pad parity skip +0.8%: every
  read pad row has parity `(field+1)&1`. Structured-mclip nondeterminism found
  here (fixed in round 16.2).
- **Round 15 — the row kernel is the dominant cost** (overturns round 10):
  walking `pbt` directly instead of staging the full TPITCH through LDS was
  faster, because the serial lane-0 walk consumes one byte per column and staging
  pulled ~41x the needed data through the store→load dependency. Rolling window
  under mclip is the same win as round 5. A two-dispatch DP/backtrack split was
  **NEUTRAL** (the phase boundary costs exactly what removing the same-WG
  store→load hazard saved). The u16 vs f32 asymmetry is Amdahl: **the f32 row
  kernel is entirely hidden**.
- **Round 16 — native float mask** (`mclip_native32`): based_aa passes the mask in
  the clip's format. The reference conversion's nonzero boundary is
  **`v > fl(0.5/255)`** — strict, since `>=` is off by one ULP (`0x3b008081` → byte
  0, `0x3b008082` → byte 1); verified over 63 cases. One deliberate divergence:
  above ~8.42e6 the reference conversion overflows int32 and emits byte 0, while
  the native path treats those as nonzero, matching eedi3vk2 (see Implementation).
- **Round 16.2 — the structured-mclip bug was a `break` that skipped the write.**
  The backtrack tile loop `break`ed for tiles entirely left of `xmin`, correctly
  skipping the *walk* but also the **cubic `dst` write** — every column below
  `xmin` kept uninitialized memory. Hence the structured-mask trigger and the
  all-zero/all-white/noise-mask cases being deterministic. Fix: write the vertical
  cubic for such tiles with the whole workgroup and `continue`. Perf-neutral.
  Regression test `test_eedi3_mclip_long_mask_off_prefix` (mutation-verified).
  A skip justified by what a region *reads* must also be checked for what it
  *writes* (see Method rules).
- **Rounds 17-18 — EEDI3H went native.** `std.Transpose` ≈ **0.91 ms/pass** at
  2x2160p u16 (16.6 MB read + 16.6 MB write, ~36 GB/s CPU memory path); the four
  passes were essentially all of EEDI3H's penalty. The same EEDI3 pipeline on the
  transposed plane (`Eedi3HCreate` sets `d->horiz = true`, kernel dims swapped)
  took it to parity-class. Traps: unused `std.Transpose` nodes are **pruned**;
  dropping `sclip` as a proxy for fewer transposes flips `HAS_SCLIP == 0` and
  makes the row kernel compute `cint` everywhere; ordinary stores into uncached
  ReBAR VRAM are catastrophic; **`vout` must be device-local**; the mask gather
  must key off the **mask's** depth, not the clip's.
- **Round 19 — host-path tuning.** Fused mask path (`gather_mask_bitmat`) and fused
  kept+interp gather (`gather_columns_pair`, exploiting based_aa's
  `Interleave([clip, clip])` handing out one plane pointer). Traps: **loop order
  matters more than byte count** (k-outermost keeps 64 row streams open and
  re-reads the mask frame per block, 2x slower), and the mask cost is the READ,
  not the ALU. Dead ends: `compose_tight` CPU merge (−4.8%), `NOMASKX`'s +33% was
  stale bits. Method: with a fixed variant order an **inert knob moved 5%** —
  session drift exceeds the effects; reverse the order on odd reps and grade only
  those (see Method rules).
- **Why EEDI3H cannot be closed further**: the mask read is 16.6 MB vs 8.3 (a
  transposed plane needs all `height` rows) and compose+blit is 49.8 MB vs 33.2
  (the output must be assembled from transposed interp values *and* kept columns).
  Every rearrangement — CPU merge, spread stores, SDMA D2H, `vout` in dev_buf, host
  import — measures worse or neutral in situ. The way out is the fused chain:
  EEDI3AA.

### Rounds 20–21 — the walk chain is dead; the vcheck verdict reverses

- **Round 20 — the harness bug that voided round 15's probe numbers**: a wrong
  `#if` in the ladder (gone since) made levels 4-7 return at once (1656 B vs 43720 B).
  Always `stat` the built `.spv` before trusting an ablation (see Method rules).
- **Breaking the walk's serial load chain is worth exactly zero** — issue/sector-
  throughput bound, not latency bound; 3840 dependent L1 loads per row are already
  overlapped. **2-bit pbt packing: ceiling ~5%, and the store is not bandwidth
  bound** — PROBE=9 is the direct proof (1/40th the traffic on one dirty line is
  *slower*, because repeated writes to one dirty line serialise).
- **The environment is bimodal**: the same binary and vpy swung EEDI3AA and the
  vertical build while clocks, `gpu_busy_percent`, thermals, host CPU and
  MemAvailable stayed pinned. **Effects under ~5% are not measurable here**
  (see Method rules).
- **Round 21 — the vcheck default flips to the global-read form.** The LDS
  ping-pong removes one global read per `dirc != 0` pixel, but its walk must visit
  **every** row and ends with an extra full-width flush, while the global form skips
  fully-masked rows via `ENTRY_VCOPY` — and ~2/3 of AA rows are fully masked.
  `VCHECK_LDS` now defaults to 0; the LDS pipeline is still built and selectable
  with `VSFEEL_EEDI3_VCLDS=1`. Zipcl's H/V ratio is ~0.91; the reversal is
  row-mask-density dependent.
- **Round 21 — EEDI3AA's horizontal compose merges in VRAM** (bit-exact): the two
  assembled horizontal planes used to go through staging for a CPU 50/50 merge.
  `ENTRY_COMPOSE` gained a `comp_fuse` push constant (sub-pass 0 parks O_0 in the
  device-local `o0` region, sub-pass 1 reads it back and averages exactly like
  `std::Merge`: `(a+b+1)>>1` u16, `0.5a+0.5b` f32).
- The remaining EEDI3H gap at ns=8 (~0.69 ms) is compose + blit + host. The compose
  is a 16.6 MB transpose writing directly to host memory at the PCIe line rate; a
  VRAM write + SDMA D2H moves the same bytes at the same rate. **Zipcl is not a
  counterexample**: its absolute horizontal overhead is smaller, but its vertical
  baseline is slower so the ratio looks worse.
- Re-confirmed dead ends: `COPY=7` (cached blit load); host-pointer import;
  `QUEUES=8` still wins; `NOPAD`/`NOXPOSE` stay unusable as ablations (they change
  the row kernel's input and branch mix).

### Rounds 22-26 — cross-cutting correctness and probe hygiene

One bullet each; no perf change in any of them. All bit-identical to the previous
build unless stated. (Details are in `src/` comments and tests; only the
non-obvious traps are repeated here.)

- **22 validation hardening**: shared `mapped_range` flush/invalidate; subgroup
  size control enabled only when advertised; extensions enumerated once;
  `apiVersion` checked; `vkCreateComputePipelines` takes `pipeline_cache_lock`;
  `allocate_memory` refuses rather than relaxing a `DEVICE_LOCAL|HOST_VISIBLE`
  request; `FramePool::emplace()` tears a failed creation down instead of leaking.
- **23 NT-store alignment**: the streaming store was gated on the element index,
  not the pointer, so any destination row whose cell was not a 32-byte multiple
  became a cached store into uncached VRAM. Predicate dropped; `nt` alone selects
  `_mm256_stream_*`. **Perf-neutral** (full-width AVX stores coalesce in the WC
  buffer, unlike the narrow scalar stores behind the old "27.6 fps").
- **24 four latent defects**: the `VkPipeline destroyed[8*3]` array had zero
  headroom (AA's worst case is exactly 24) → vector + dedup; host-memory import
  bound at `addr & (align-1)` without querying the buffer's `VkMemoryRequirements`
  → query and fall back; `field > 1` doubled an unknown (`-1`) `numFrames` → `if
  (numFrames > 0)`; `RAWSTAGE=1` alone was garbage and `NOBLIT` a silent no-op on
  AA → create-time errors.
- **25 probe cleanup**: GBENCH's `tag_id & 1` slot index merged every graph into
  slot 0 → four explicit slots; `MAXW` had two unlinked copies (host `MAXW_LDS` vs
  the shader rule, so the LDS-fit check could drift) → `EEDI3_MAXW` is the single
  source, default 4096.
- **26 probe corruption**: PROBE 7/8/10's "fake store" cleared the per-row empty
  flag (`pbt_base` is a byte offset, `f2` a sum of bytes), changing the vcheck's
  branch mix → replaced by a read-only `rowXmin` sink. `-Wall -Wextra -Wshadow`'s
  191 hits were all but 2 `-Wmissing-field-initializers`; silenced, baseline
  enforced.
- **Batch-cache races returned `nullptr` with no error**: `getFrame` checked the
  cache and took the frame under two locks, so a sibling batch could evict it in
  the gap (and a producer could lose its own frame after publishing). Claim and
  take are one `eedi3_take_or_claim` now (see Implementation). No perf change.

### Rounds 27-30 — the parallel vcheck, the fused AA submit, and hardening

- **27 — the vcheck is parallel by default, no longer the serial row walk.** Row r
  takes `d2p` from the *un-vchecked* dst row r-1, so no vcheck write feeds another
  row: one workgroup per interp row, no vcopy. The drift is a blend-decision flip
  that decays geometrically; **default level 6**, the lowest bit-exact on the
  tested surface; `VPARA=0` restores the serial A/B control, 1..6 pin a level
  (see Implementation).
- **28 — EEDI3AA's two horizontal submissions fused into one.** Both read only the
  merged frame the first fence finished, so one CB/fence/wait suffices; both
  parities use `gather_columns_pair` and the shared mask bits are built once.
  Bit-exact vs the `VSFEEL_EEDI3AA_HFUSE` control; pre-recording the CBs and the
  pair gather alone were bounded out.
- **29 — row-kernel levers.** **SGSIZE 64 / K=1:** neutral on EEDI3, not shipped
  (second row module plus device-limit handling for ~2% on one workload, and the
  kernel is issue-bound anyway — see Open work). The four 1D dispatches fold into
  Y (`ID.y * NumWorkGroups.x + ID.x`) because they reach ~130k workgroups at 8K,
  over the 65535-per-dimension limit (`eedi3_fill_grids` / `flat_index` in code).
  Shaderstats: 96 VGPRs, 0 spills. The `PROBE` attribution supersedes this round's
  latency reading: the kernel is issue bound (~1 IPC), which is why K=1 bought
  nothing.
- **30 — creation-time hardening and variant-gated pipelines.** `dh` now requires
  every plane; scratch over 2 GiB (int32 bases) and non-finite
  `alpha`/`beta`/`gamma`/`vthresh*` (NaN is false against every range check) are
  rejected at creation. Partial pipeline sets are owned from the first create (a
  failed later kernel leaked 2 `VkPipeline`s named at `vkDestroyDevice`).
  Pipelines are created per key's `horiz`, not `d->horiz` (a vertical EEDI3 built
  xpose/compose, EEDI3H built blit, every key built both mask forms).

- **2026-10-03 — EEDI3/EEDI3AA cost model and the transfer wall.** Added
  `VSFEEL_EEDI3_GPUTIME` (now `GPUTRACE`) and `VSFEEL_EEDI3_SKIP` and attributed
  the whole frame (Performance). The graded *vertical* number is a PCIe budget,
  not a kernel one: ablating every kernel moves it little and a bare 4K16
  upload+download dominates, so its kernels are 8.9% of the frame. Shipped:
  `PAD_STRIDE` as a compile-time constant (the host's `cfg.pad_stride` is
  `align16(WIDTH+24)`, so the pad pitch no longer rides a push constant),
  `roll_push` sharing the column `x+NRAD+1` triple between s1 and s2, and
  `combine_cost`'s centre taps hoisted to the column. Dead ends: a per-frame
  scratch free list through `gpuExecRetain` (neutral), a float pad to delete the
  u16→f32 converts (27% *slower*: load bytes beat the converts), the
  deep-interior hoist (neutral), the walk/interpolate split (−2.3%, Do not retry).
  The probes also hoisted the DP relax's `gamma*|dd|` to a bare `gamma` — valid
  only at full-pel (hp's `dd = ±2` is `2*gamma`), which failed the 12 hp tests;
  restored, no perf change.

## Open work

- **Lane use**: mdis=20 leaves 4 of 32 lanes idle.
- **f16's remaining levers**: half `dst`/`vout` and packed `f16vec2`
  cost windows both lose exactness; the non-limiter side.
- **Fuse the vcheck across planes** (one launch, `gl_WorkGroupID.y = plane`, as
  vszipcl does) — YUV-only, cannot move the Gray flagship, real for color AA.
- **The graded vertical number is a transfer budget** (~50 MB/frame across PCIe;
  the kernels are 8.9% of it). The one internal lever is the redundant sclip
  upload (`sclip` is `Interleave([s,s])` of the same image as `clip` in based_aa),
  but skipping it needs `sclip:vnode:all` and a fallback. Whole sclip leg
  (`vcheck=0`): 469 → 545 fps, ceiling ~16%.

### Method rules

- **Grade sweeps at >=900 frames** (a 700-frame queue sweep reported +14% for
  `queues=4`; at 900 it was a tie), and grade the median per-pair ratio over >=4
  order-reversed 2000-frame pairs: effects under ~5% are not measurable on this
  box (the vertical arm swung 20% after looking stable for an hour).
- **Never compare a number recorded in a different command** — interleave A/B in
  one session, and in the same *environment*: the EEDI3 batch knee is at 2 with
  RADV's transfer queue and does not move with it off, so a sweep run in the
  wrong env answers the wrong question.
- **Check `CMAKE_HOME_DIRECTORY` before trusting an A/B against a second build
  tree**: a copied `CMakeCache.txt` can point at the main checkout, so both arms
  become the same binary.
- **An isolated microbenchmark proposes; only an in-situ same-session A/B decides.**
- **Prove the stage split with an ablation, not theory**, and make each rung
  reproduce what the consumer reads. `VSFEEL_EEDI3_SKIP` is the live ladder;
  `VSFEEL_EEDI3_GPUTRACE` reads the per-phase GPU split directly.
- **Time with the VRAM full as well** (idle frames held first): that is where the
  f32 loss was, and an almost empty card hides it.
- **A change to the masked paths needs masks with a run end on every column.** Masks
  with one edge missed two bugs here; `runs_mask` in the tests has an odd period for
  that reason.
- **The benchmark's EEDI3 mask follows the clip's depth, like based_aa**; both
  depths take the same no-conversion path, with one deliberate documented
  divergence (floats above ~8.42e6).
- **A skip justified by what a region *reads* must also be checked for what it
  *writes*** (the structured-mclip bug). Regression test
  `test_eedi3_mclip_long_mask_off_prefix`, mutation-verified.
- **An accuracy relaxation still needs a noise-clip drift measurement and a
  `tests/test_eedi3.py` update in the same change.** fp16 pad/cost storage and
  adaptive `nrad`/`mdis` are void on mechanism (no removable traffic, ~0 gain
  for accuracy).

## Do not retry

- **Telling uploads by the frame or by the time they take** (`FrameBatches::follow`): only cards
  without a large PCIe window (RTX 2080 Ti) give an uploaded frame a semaphore, waits of 0.5-1.5 ms
  for uploads meet up to 0.5 for frames on the card, and as a share of the time between
  submissions the two overlap.
- **A cheaper column in `ENTRY_ROW`** (2026-12-24, all bit-identical). The cost windows are two
  thirds of the pass on an RTX 5070 Ti, and instructions count there, not loads. Two u16 rows
  in one word, 26 loads instead of 66: 3-9% slower. u16 costs as whole numbers: 2-11% slower on
  NVIDIA, 26-28% on a Radeon 860M. The midpoint computed when its samples enter the window:
  1.05x without a mask, 0.94-1.01x with one, BasedAA 28% slower on an RTX 3060. s0, s1 and s2
  are one series at three delays, but keeping it takes 14 KB per workgroup (not built).
- **Longest groups first**: again nothing on an RTX 5070 Ti, 0-10% on an RTX 5090.
- **A `return` in `ENTRY_ROW` before the search**, for groups without work: driver 580.126.09 (RTX
  3060) then gets the paths wrong in f32 and f16, even if it is never taken. u16 and drivers 595,
  615 and 620 are right. Only leaving it out or calling the rest as a function helped.
- **`subgroupOr(condition ? x : 0)` after the walk in `ENTRY_ROW`**, for whether any row has a
  direction in the tile: driver 580.126.09 (RTX 3060) gets 0 everywhere, so the picture is
  interpolated vertically. Only where a row has the subgroup to itself (`hp=1`, `mdis` from 24),
  at `nrad` 3 in u16 and 2 in float. `subgroupMax` and `subgroupAdd` are wrong as well. Unrelated
  edits hide it, so read the rows' words back instead. Drivers 595, 615 and 620 are right.
- **`uniform_flag || lane == constant` as a condition in `ENTRY_ROW`**: Mesa 26.2 (ACO)
  sets the wrong register and drops a shared-memory load. Found by output comparison.
- **Not writing `dst`/`dmap` where nothing is searched**: no gain with a real mask.
- **Rotating the open windows' slots instead of moving them** (the 2026-12-23
  kernel, loop unrolled by `2*NRAD`): 17-22% slower at mdis=20 on a Radeon 8060S.
  RADV keeps the loop and indexes the registers.
- **Killing the ring-shift register with a phased ring.** Three bit-exact
  implementations measured **-16.8%, -9.3% and -6.0%** on an RTX 5060 (1080p16,
  field=3, mdis=20, nrad=2, ABBA, 18/18 below base): the shift movs are
  effectively free there; extra control/encoding dominates. PROBE=15 priced
  issue slots, not throughput; re-test on a toolchain that folds the modulo chain.
- **`BT_TILE` 32 -> 64.** +1.51% on plain EEDI3, flat on EEDI3AA (RTX 5060, 1080p):
  issue-bound. A revisit must flip the host's `BT_TILE` too.
- **Vectorized `row_word` mask loads.** At most ~1% of `prep`; right only with
  `MASK_HALF` gated out.
- **Vertical output staging**: +0.02% on an RTX 5060, the BLIT's stores are already coalesced.
- **`VSFEEL_EEDI3_VPARA=1`** is +11% on an RTX 5060 but gives up the exact
  Jacobi chain; the spec default 6 is the accuracy-and-speed choice.
- **SGSIZE 64 / K=1.** +2% on EEDI3AA only, neutral on EEDI3: not worth a second
  row module and its device limits.
- **Ablating the row kernel with `PROBE=2`/`5`/`4`/`6`**: 2 and 5 leave `dmap`
  stale (the vcheck takes its `dirc == 0` branch, overstating the row kernel by
  ~9 points on EEDI3AA — use `PROBE=12`); round-15's 4/5/6 numbers are void (a
  `>=` guard compiled an empty kernel, 1656 B vs 43720 B).
- **`pbt` store traffic**: DP+store is 4.8% of the vertical frame and the 170 MB
  store runs at ~1.9 TB/s (L2/port, not DRAM). PROBE=9 proves bytes are not the
  cost — 1/40th the traffic on one dirty line is *slower*. Packing also adds
  ballots to an issue-bound kernel.
- **Splitting DP and backtrack into two dispatches** (round 15): neutral — the
  boundary costs what removing the same-WG store→load hazard saved.
  **Parallelising the walk (one lane per ROW) lost too**: hundreds of 32-lane
  workgroups already ran concurrently, so "31 of 32 lanes idle" was never the
  limiter; the split only added a dispatch, a barrier and a `dmap` round-trip.
- **Per-frame `VK_EXT_external_memory_host` imports** (default off): the import
  itself is GPU work on RADV. Re-test only if RADV's import path gets cheaper.
- **Multi-region `vkCmdCopyBuffer` for strided row copies** (~13 us *per region*
  in situ) and **`vout` in dev_buf + SDMA D2H**. **Lazy `cint`/`sclip` load in
  vcheck** is void: `cint_s` is both the `dirc == 0` result and the blend operand.
- **`LDS ping-pong tlineSh`**: the verdict flipped twice (round 14 +3%, round 21
  +11% the other way), both real — workload-dependent on row-mask density.
- **`core.max_cache_size` in the benchmark harness**: lowering it collapses
  *every* plugin by re-running the decode/mask chain.

## Debug env vars

- `VSFEEL_EEDI3_VCLDS` — `=1` forces the LDS vcheck back; needs `VPARA=0`.
- `VSFEEL_EEDI3_GPUTRACE` — `=1` stamps each phase inside the submission's command
  buffer and reports the split. It waits each submission out, so it serializes the
  pipeline: a diagnostic, never a benchmark config. Formerly `_GPUTIME`.
- `VSFEEL_EEDI3_SKIP` — comma-separated `mask,row,vcheck,tail` to leave a kernel
  out of the recording (EEDI3's tail is part of its vcheck). Changes the output by
  design; the GPU-cost ablation ladder.
- `VSFEEL_EEDI3_VPARA` — vcheck form: 0 = serial row walk (A/B control), 1..6 =
  parallel with that many Jacobi steps. Default 6 (see the vcheck contract).
- `VSFEEL_EEDI3_BATCH` — always this many frames per submission, 1..16 (default: up to what
  `limit/12` holds, following the load, which `VSFEEL_EEDI3_TRACE` prints).
- `VSFEEL_EEDI3_SCRATCH_MB` — overrides that cap in MiB, which is how a sweep
  asks what a smaller device would plan; `VSFEEL_EEDI3_TRACE` prints the cap,
  its source and the plan.
- `VSFEEL_EEDI3_TRACE` — one-shot banner: VRAM accounting, per-plane region
  layout, spec constants per geometry.
- `VSFEEL_EEDI3_TIMING` — per-frame host stage split (acquire/alloc/record/submit).
- `VSFEEL_EEDI3_STAGE=1|0` — stage the clip, sclip and mask planes, or read
  them in place (default; `VSFEEL_STAGE`).
- `VSFEEL_EEDI3_OSTAGE=1|0` — publish the output through a private copy, or
  write the plane directly (default).
- `VSFEEL_EEDI3_SYNC` — additionally wait each submission out and report its
  wall time (serializes the pipeline; for GPU-time measurements at depth 1).
- `VSFEEL_EEDI3_POISON` — EEDI3AA only: `<hex>[:<region>]` overlays a pattern on
  the scratch, or one named region, before the passes. Changes output by design.
- `EEDI3_MAXW` — CMake cache var: LDS vcheck max width -> `-DMAXW` +
  `-DEEDI3_MAXW_LDS` (default 4096).

The other tuned numbers are checked, so there is nothing to sweep: `SGSIZE` 32
and the 256-invocation helpers (blit, vcopy, assemble, hpfill, xpose, compose) are enforced at creation, `lsz_vcheck` is derived from the device, and
`MAXW_LDS`/`MAX_PLANES` are build-time or format bounds.
