# NNEDI3 — notes

*vsfeel's Vulkan implementation of nnedi3 (refs `VapourSynth-nnedi3vk` / `vapoursynth-zip` / `vapoursynth-zipcu` / CPU `znedi3`).*

Status: **shipped on the R80 GPU API.** Core owns transfers; filter owns two
kernels per io type, two uniform tables, one exec pool. `ENTRY_PRESCREEN` copies
the kept rows, writes the cubic and lists the groups of four pixels that hold a
rejected one; `ENTRY_PREDICT` runs the network over the listed groups. Field row
`f` is source row `DH ? f : 2f+parity`, interpolated row `r` is output row
`2r + 1-parity`. u16/f16/f32 by format; half is a storage width.

Scoreboard — 1080p luma, benchmark defaults (nsize=0, nns=4, qual=2, pscrn=4,
field=3), frames in VRAM, both staging copies off; ratio to vszip 25.
**Always quote the share of network pixels with a number**: it moves the frame
time 25x and decides which kernel is being measured.

GPU time per output frame, serialised, medians of 12 to 24 interleaved rounds, RTX
5070 Ti Laptop (driver 615.78.08, 80 W); before = the kernels this replaces:

| Network pixels | u16 | before | vszip | ratio (before) | f32 | before | vszip | ratio (before) |
|---|---|---|---|---|---|---|---|---|
| 0.06% | 74 us | 110 | 89 | 1.22x (0.82x) | 78 us | 128 | 106 | 1.33x (0.82x) |
| 3.0% | 285 us | 554 | 367 | 1.31x (0.66x) | 330 us | 595 | 415 | 1.26x (0.69x) |
| 12.6% | 981 us | 1889 | 1311 | 1.35x (0.69x) | 1170 us | 2296 | 1519 | 1.31x (0.67x) |
| 21.8% | 1780 us | 3375 | 2207 | 1.27x (0.67x) | 2163 us | 4244 | 2707 | 1.26x (0.65x) |

Plugin defaults (nsize=6, nns=1, qual=1, pscrn=2), u16:

| Network pixels | now | before | vszip | ratio (before) |
|---|---|---|---|---|
| 0.03% | 86 us | 189 | 123 | 1.43x (0.65x) |
| 1.9% | 94 us | 179 | 117 | 1.30x (0.63x) |
| 7.7% | 162 us | 415 | 259 | 1.58x (0.64x) |
| 10.1% | 226 us | 532 | 343 | 1.54x (0.63x) |

The smallest margins are where next to no pixel needs the network and a frame is
all latency. At 960x540 it is level with vszip, and with the former kernels at the
benchmark's settings. The 48x6 window (nsize=3) stays behind vszip on such a clip
at 1080p, 0.93x, where the former kernels were at 0.71x. All 70 networks beat the former kernels by 1.5x at least at 12.6%, on
that card (3x at the median) and on a Radeon 860M (RADV 26.2.5, 2.5x). End to end
on the Radeon at 0.06% and 12.6%: u16 1.39x and 1.87x, f32 1.32x and 1.76x, f16
1.41x and 1.30x.

`coopvec=0` nnedi3vk is the reference. u16 agrees within 1 code (2 at nsize=3
with nns=4 and qual=2), with about 1 sample in 1000 rounding the other way. In
f32 ours, main's former kernel and nnedi3vk are each up to 1.1e-6 off an f64
evaluation, at different samples. f16 is within half a step of f64; nnedi3vk's
half accumulation is up to 2e-3 off.
Weights blob `nnedi3_weights.bin` (13,574,928 B, md5 `5c97e25c4a7277d06d3e3851373f1065`).

## Implementation

- **One invocation computes four neighbouring pixels.** The prescreener decides in
  groups of four, and over 90% of the pixels of a listed group need the network.
  Their windows overlap: 66 samples serve four 8x6 windows. Rejected pixels are a
  4-bit mask in the list word; the other pixels keep their cubic.
- **The weights are uniform buffers**, (softmax, elliott) of two neurons per
  vec4, so the network's inner loop is `acc = fma(weight, sample, acc)` with no
  load instruction. A uniform range holds 64 KiB on NVIDIA, hence the array of
  blocks (`BLOCK_PAIRS`; the host mirrors it). A pass never straddles two
  blocks, which keeps the array index uniform for the workgroup as Vulkan asks.
- **Teams of `LANES` invocations share a group's neurons** and add their sums up
  through shared memory. A list too short to keep the device busy takes as long as
  one invocation, which reads its weights one cache line after another. So there
  are two predictors where that pays: for lists of up to 2^29 multiply-adds (16384
  groups of the default network, 2730 at the benchmark's settings) as many teams
  as fit, 8 or 16; for longer ones as few as keep an invocation short, since every
  team reads the window again. The prescreener grows one indirect grid for each,
  and a predictor leaves the other's lists alone.
- **Registers bound the workgroup.** It has to fit one compute unit, so 512
  invocations leave 128 registers each on NVIDIA and 64-lane devices stay at 256.
- `LANES` is the device's default subgroup size: 64 on RDNA is 1.35x faster than
  32, and no size is required any more. A team is a subgroup only where that size
  can be pinned (`PINNED`), else it is cut from `gl_LocalInvocationIndex`, which
  is as correct but hides from RADV that a subgroup reads one weight at a time
  (1.8x slower; NVIDIA does not care).
- Four networks bind 17 or 23 uniform buffers and Vulkan guarantees 15 per
  shader. The slices give way first; only nsize=3 with nns=4 and qual=2 then
  still needs 20 and is refused at creation.
- **`HELD` windows live in registers, wider ones are read again for every pass**, in
  a loop over the rows that must not be unrolled: the reads of a whole window pile
  up otherwise and spill (RADV 1733 registers at 48x6, NVIDIA up to 288 bytes).
- Nothing indexes a register array by a value the compiler cannot fold, and every
  loop over one is marked `[[unroll]]`. A driver that keeps such an array in
  private memory is several times slower. The four sums of a pass are plain
  variables for the same reason, because the loop over the passes stays rolled.
- The prescreener covers 4x4 pixels per invocation from 7x16 samples in registers,
  4x1 at pscrn=1, whose network needs four times the arithmetic. It accumulates
  `precise` in the references' order. Only its divisions are the driver's: at
  pscrn=1 two samples of the test clip sit within 3e-7 of the threshold and fall
  differently on an RTX 5070 Ti Laptop and a Radeon, as they did before. The
  predictor's two divisions are `precise` with an explicit fma: `exp(80)` leaves
  so little headroom that NVIDIA's compiler overflowed when it brought them over
  one denominator.
- The window is taken relative to one of its samples, which halves the f32 error.
  The host projects the mean out of the weights only up to their f32 rounding, so
  `pdSum`, the exact sum of a neuron's weights, times that sample goes back in.
  Without it 46 of the 70 networks shift, nsize=5 with nns=0 and qual=2 by 0.16 of
  a code. With it the mean difference from an f64 evaluation is at most 0.0007.
- The four windows share all but three columns at either end, so their means and
  variances come from one sum over the common part and six over the edges, all
  about the mean of the common part. A centre that depends on the other columns
  lets an edge beside a flat window leak into its variance: dithered flats next to
  line art then cross the 1.19e-7 threshold (up to 9e-4 off in f32, 6 codes).
- Source and output may be staged per frame (`gpu_stage_plane`,
  `gpu_stage_field`, `gpu_out_stage_begin`; device table). `field` is registered
  **required** (`:opt` with a null error killed the process); `field>1` doubling
  is guarded by `numFrames > 0`. `dh` needs every plane processed.
- Per frame: one scratch, two indirect structs per plane with the count behind the
  first, then one word per group. Creation caps it by `maxStorageBufferRange` and
  VRAM/8. Grids fold into Y past the X limit, in both kernels.

## Performance

Multiply-add rate by where the operands come from (RTX 5070 Ti Laptop, 11.9
TMAC/s peak at its 80 W limit, standalone kernels):

| Weight operand of `acc += w * x` | Share of peak |
|---|---|
| Literal in the code | 100% |
| Uniform, 2 KB range | 83% |
| Uniform, streamed, used for 2 or more pixels | 69% |
| Uniform, streamed, used once | 55% |
| Register (own load not counted) | 73% |
| Per-lane loads, 8 pixels per subgroup (vszip's layout) | 45-50% |
| Per-lane loads, 4 pixels per subgroup (the former kernel) | 35% |

- The matrix size does not matter from 48 KB to 1.1 MB: the former kernel was
  bound by load instructions per multiply-add, not by cache capacity.
- RADV reads uniforms through scalar registers, and gains as much.

## Historical

- **2026-12-23 — predictor and prescreener rewritten around uniform weights.**
  Replaces a 32-lane cooperative GEMV over a shared-memory window (one neuron per
  lane, 4 or 8 pixels per subgroup, five tile variants) and the packed-half f16
  predictor, whose half accumulation was up to 8.4e-4 off f64. The
  kept-row pass and the per-pixel list went with them.
- **2026-12-08 — Turing inverts the output copy** (direct +3.5%).
- **2026-11-23 — staged input is a compact field on NVIDIA** (copy -32%,
  bit-exact; RDNA3 loses 1.456x to the per-row regions).
- **2026-11-16 — output published through a copy, source staged per frame** on
  an RTX 5060 (+76%, +34% with the former kernels; re-measure with these).
- **2026-10-12 — R80 scoreboard void** (pre-fix harness).
- **2026-09-23 — R80 port**: deleted ReBAR pack, slot pool, `FramePool`,
  descriptor pool, fence waits, queue knobs.
- **Creation hardening:** pipelines owned from first create; `dh` geometry
  validated (the core sizes subsampled planes as `(2h)>>s`); `dh` height past
  `INT32_MAX/2` refused before doubling. The prescreen grid must cover
  `ceil(width/4)` groups per row, never `ceil(width*rows/4)`.
- **Dead ends:** predict over-launch (exiting subgroups still gather);
  output-frame batching (flat).

## Open work

- The staging defaults date from kernels that read each sample up to 80 times.
  Re-measure `STAGE` and `OSTAGE` per device; on an RTX 5070 Ti Laptop both are
  losses now (flat clip 1.5x).
- The 2^29 boundary between short and long lists is a compromise. A small GPU
  would like it lower: with the default network an RTX 5070 Ti Laptop loses 10% at
  1300 groups and 18% at 5000. An RTX 5090 is latency bound up to about 18000.
- Every plane of a YUV clip pays the predictor's floor, because the planes are
  recorded one after another. All prescreeners, one barrier, then all predictors
  would pay it once.
- First creation of a network compiles for 0.3-0.8 s on NVIDIA, 0.1-0.2 s before.
  It happens once per network and driver: the pipeline cache serves it afterwards
  (0.03 s on driver 615.78.08, 0.02 s on 620.85.02). To time a compile, turn off
  NVIDIA's own cache as well (`__GL_SHADER_DISK_CACHE=0`).

## Do not retry

- **Weights in half**: rounds the network, more than 1 code in u16.
- **Explicit fma in the prescreener**: 4 us faster of 80 on a flat clip, but it
  moves the odd pixel across the threshold (756 codes at one pixel in 460,800).
- **Whole groups copied as one 4-sample store** for the kept rows: no gain.
- **Two passes unrolled side by side**: RADV spills, 5x slower at 32x4.
- **One team count for every list**: 8 teams for the default network cost 25% on
  long lists, 16 teams at the benchmark's settings 14%.
- **Shorter floors by other means**: weights as a storage buffer (every case
  slower, the floor too), asking for a pass's weights ahead with one read per lane
  (floor 57 to 75 us: the constant path serves one miss at a time), counters reset
  by the host to save the first barrier (no change), rolled rows for a window that
  fits the registers (20% slower).
- **PXP=16, shared-memory tiles and other per-lane-load layouts**: bound by load
  bytes per multiply-add (Performance).

## Debug env vars

Knobs in `nnedi3.cpp`; `VSFEEL_DEBUG`/`VSFEEL_TRACE` global.

- `VSFEEL_NNEDI3_GPUTRACE=<frame>` — stamps (stage/pre/pred/publish; default 100;
  gated on `timestampValidBits`; `VSFEEL_NNEDI3_TSTAMP` alias works).
  `VSFEEL_NNEDI3_TIMING=1` — host split.
- `VSFEEL_NNEDI3_STAGE=1|0` (device row), `VSFEEL_NNEDI3_STAGE_FIELD=1|0` (compact
  field; needs STAGE), `VSFEEL_NNEDI3_OSTAGE=1|0` (private publish copy; device row).
