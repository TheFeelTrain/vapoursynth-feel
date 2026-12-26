# NNEDI3 — notes

*vsfeel's Vulkan implementation of nnedi3 (refs `VapourSynth-nnedi3vk` / `vapoursynth-zip` / `vapoursynth-zipcu` / CPU `znedi3`).*

Status: **shipped on the R80 GPU API.** Core owns transfers; filter owns two
kernels per io type, a uniform table, a weight buffer, one exec pool.
`ENTRY_PRESCREEN` copies the kept rows, writes the cubic and lists the groups of
four pixels that hold a rejected one; `ENTRY_PREDICT` runs the network over the
listed groups, in one of two forms by device. Field row
`f` is source row `DH ? f : 2f+parity`, interpolated row `r` is output row
`2r + 1-parity`. u16/f16/f32 by format; half is a storage width.

Scoreboard — 1080p luma, u16, us per frame at load (16 requests, 8 threads),
frames in VRAM, no staging copies, all builds in one process; ratios to vszip 25
and to the kernels of the last release. **Always quote the share of network pixels
with a number**: it moves the frame time 25x.

| Settings | Network pixels | RTX 2080 Ti | RTX 3060 | RTX 5070 Ti |
|---|---|---|---|---|
| nsize=0, nns=4, qual=2, pscrn=4 | 0.6% | 101 us, 1.57x, 2.10x | 236 us, 1.10x, 1.30x | 59 us, 1.25x, 1.90x |
| | 2.8% | 253 us, 1.38x, 1.91x | 363 us, 1.59x, 2.51x | 138 us, 1.14x, 1.77x |
| | 8.3% | 628 us, 1.35x, 1.92x | 1101 us, 1.19x, 2.15x | 323 us, 1.17x, 1.87x |
| | 12.6% | 942 us, 1.30x, 1.87x | 1597 us, 1.30x, 2.14x | 471 us, 1.18x, 1.87x |
| defaults (nsize=6, nns=1, qual=1, pscrn=2) | 0.6% | 54 us, 1.87x, 2.21x | 128 us, 1.62x, 1.95x | 30 us, 1.75x, 2.36x |
| | 2.8% | 70 us, 1.81x, 2.22x | 181 us, 1.33x, 1.70x | 39 us, 1.72x, 2.59x |
| | 8.3% | 101 us, 1.72x, 2.31x | 195 us, 1.42x, 2.01x | 57 us, 1.50x, 2.32x |
| | 12.6% | 123 us, 1.66x, 2.29x | 218 us, 1.33x, 2.43x | 71 us, 1.37x, 2.23x |

Drivers 595.112.07, 580.126.09 and 620.73.04. f32 gains as much (1.1-1.7x vszip,
1.3-2.6x the last release). Radeon 860M (RADV 26.2.5): 3380 us, 1.9x and 1.9x at
12.6% with the first settings; 604 us, 2.0x and 2.8x at 12.6%, 149 us, 1.8x and
1.8x at 0.06% with the defaults. Its clock moves with the CPU's load, so take
those for +-5%.

`coopvec=0` nnedi3vk is the reference. u16 agrees within 1 code (2 at nsize=3
with nns=4 and qual=2), with about 1 sample in 1000 rounding the other way. In
f32 ours and nnedi3vk are each up to 1.1e-6 off an f64 evaluation, at different
samples. f16 is within half a step of f64; nnedi3vk's half accumulation is up to
2e-3 off. Over all 70 networks on a picture of footage, noise, bars and dithered
flats both forms are as exact as the kernels before them: at most 2 codes in u16 and
2.4 sixteen-bit codes (3.7e-5) in f32, both with nns=4 and wide windows, and no
lasting shift above 0.0065 codes.
Weights blob `nnedi3_weights.bin` (13,574,928 B, md5 `5c97e25c4a7277d06d3e3851373f1065`).

## Implementation

- **Four neighbouring pixels are one unit of work.** The prescreener decides in
  groups of four, and about 90% of a listed group's pixels need the network (of
  a 4x2 block only 49-69% would, so larger groups do not pay). Rejected pixels
  are a 4-bit mask in the list word; the others keep their cubic.
- **Two predictors, by how the device reads weights** (`nnedi3_per_neuron` in the
  device table). Both read them from a storage buffer.
  - *A lane per neuron, two where there are 64 or more* (NVIDIA): each lane loads
    its own weights and uses them for four groups, whose cells the subgroup reads
    together from shared memory. `reduce` adds the lanes' sums up by halving the
    values with every exchange, a third of the work of a subgroup sum per pixel.
  - *A lane per group of pixels* (AMD, and every device that is not measured,
    because it runs at any subgroup size): a subgroup reads one weight at a time,
    which RADV puts into scalar registers. Windows up to 80 samples stay in
    registers (`HELD`); larger ones are read again for every pass, one row at a
    time. `SLICES` subgroups share the neurons of a large network. A second
    pipeline with more of them serves short lists, which take as long as one
    invocation; `SHORT_LIST` decides, and at most one of the two has work. Count
    its registers after a change (`RADV_DEBUG=shaderstats`): 129 instead of 125 at
    the first settings above cost two of eight waves per SIMD and 4%.
- **On NVIDIA the four pixels are four outputs of one filter, which takes 7
  products per run of four taps instead of 16** (Toom-Cook at 0, +-1/2, +-1, +-2;
  Winograd's F(4,4)). It is the same network, not an approximation: the window is
  transformed once per group (`transform`), the host transforms the weights, and
  the seven sums turn into the four pixels. The cells of integer input are exact in
  f32. The other form does without it, see "Open work".
- **A third predictor for tensor cores, on by default on NVIDIA (Linux) for large
  networks** (`nnedi3_coopvec`, `VSFEEL_NNEDI3_COOPVEC=0` turns it off): a lane
  is a pixel and evaluates the direct form with `VK_NV_cooperative_vector`,
  whose sums are half. Where the core enables the extension directly
  (`vkGetDeviceProcAddr` finds `vkConvertCooperativeVectorMatrixNV`), it runs on
  the core device for all 48 half-safe networks. On stock VapourSynth R81-R83,
  it acquires the shared second `VkDevice` (`ForeignDevice`, same module as
  `notes/ARTCNN.md`) for large networks with `neurons * qual >= 256` (128
  neurons at `nns=3` with `qual=2`, or 256 neurons at `nns=4` with either
  quality); smaller networks stay on the core because the ~60-100 us per-frame
  handover outweighs the kernel speedup at typical 2-5% network pixels. Windows
  above 128 samples and 32x4 with 256 neurons keep the f32 form: half does not
  hold them, up to 4100 codes off on footage. The 48 other networks differ from
  the exact path by about a hundredth of an 8-bit step on average where they
  differ (at most 2.2 sixteen-bit codes on network pixels) and up to 0.7 of an
  8-bit step at the worst pixel (148 codes on an RTX 2080 Ti; 1.8 and 106 on an
  RTX 5060). Written from the Khronos specification, not from nnedi3vk, which is
  GPL.
- **The loop over the points is rolled**, so that a third of the window's values
  is live at a time. Unrolled, NVIDIA loads all of them ahead: 190 registers
  instead of 100, half the threads, and slower than what it replaced.
- `PINNED` devices take subgroups for the teams, others cut them from
  `gl_LocalInvocationIndex`, which is as correct but hides from RADV that a
  subgroup reads one weight at a time (1.8x slower).
- Nothing indexes a register array by a value the compiler cannot fold, and every
  loop over one is marked `[[unroll]]`. A driver that keeps such an array in
  private memory is several times slower.
- The prescreener covers 4x4 pixels per invocation from 7x16 samples in registers,
  4x1 at pscrn=1, whose network needs four times the arithmetic. It accumulates
  `precise` in the references' order. Only its divisions are the driver's: at
  pscrn=1 two samples of the test clip sit within 3e-7 of the threshold and fall
  differently on an RTX 5070 Ti Laptop and a Radeon. Its first layer takes each
  weight to all four rows at once, because NVIDIA before Blackwell is slow at a
  uniform that is not used again at once (RTX 3060 65 to 58 us, same bits).
- Samples are loaded in aligned groups of four (35 loads for 112 samples in the
  prescreener). A plane's stride is a multiple of four samples. The predictor's
  lane per group reads one at a time, where it is used: RADV has instructions for
  that, and a row of a wide window held ahead costs 3-30%.
- The predictor's two divisions are `precise` with an explicit fma: `exp(80)`
  leaves so little headroom that NVIDIA's compiler overflowed when it brought them
  over one denominator. The clamp at -80 is gone: 256 such terms add up to 5e-33,
  against the 1e-10 below which a sum counts as empty.
- The window is taken relative to one of its samples, which halves the f32 error.
  The host projects the mean out of the weights only up to their f32 rounding, so
  `pdSum`, the exact sum of a neuron's weights, times that sample goes back in.
  Without it 46 of the 70 networks shift, nsize=5 with nns=0 and qual=2 by 0.16 of
  a code.
- The four windows share all but three columns at either end. Their means and
  squared deviations are taken about the mean of the shared columns (`statsBegin`;
  on NVIDIA per row, then combined the stable way). A centre that depends
  on the other columns lets an edge beside a flat window leak into its variance:
  dithered flats next to line art then cross the 1.19e-7 threshold (up to 9e-4 off
  in f32, 6 codes).
- Source and output may be staged per frame (`gpu_stage_plane`,
  `gpu_out_stage_begin`; off on every GPU). `field` is registered
  **required** (`:opt` with a null error killed the process); `field>1` doubling
  is guarded by `numFrames > 0`. `dh` needs every plane processed.
- **Planes run side by side**: all prescreeners, one barrier, all predictors. A
  barrier per plane lets one plane's few long invocations hold up the next. 4:2:0
  gains 1.1-1.8x at 360p and up to 1.2x at 1080p on an RTX 5070 Ti, 3060 and 2080
  Ti, and as much on a Radeon 860M; luma clips are level.
- Per frame: one scratch, two indirect structs per plane with the count behind the
  first, then one word per group. Creation caps it by `maxStorageBufferRange` and
  VRAM/8. Grids fold into Y past the X limit, in both kernels.

## Performance

How weights are read decides the rate, and the cards disagree. Multiply-adds per
second of standalone loops, as a share of the same loop with literal weights:

| Weights | RTX 2080 Ti | RTX 3060 | RTX 5070 Ti |
|---|---|---|---|
| Uniform, each used by 4 pixels in a row | 68-87% | 25-37% | 88% |
| Uniform, each used once | 2-5% | 3-7% | 60% |
| Loaded per lane, each used by 12 pixels | 85-89% | 47-56% | 78% |

- The share does not depend on the matrix size (12 to 196 KB), so it is not a
  question of cache capacity. The former kernel, uniform weights used four times,
  was 0.29x of its predecessor on the 2080 Ti at 12.6% network pixels.
- With 7 products instead of 16 a weight serves one product per group of four
  pixels, so a weight shared by a subgroup would be used once. Loaded per lane it serves four
  groups. Time for 100,000 pixels at the benchmark's settings, exp and division
  included: direct form with 12 pixels per load 746, 1492 and 328 us on the three
  cards, this form 608, 955 and 256 us.
- Two neurons per lane and four groups per subgroup is the best compromise:
  eight groups or one neuron need 255 registers or load more per product, and win
  on one card what they lose on another.
- RADV has no such penalty: a storage buffer read with a uniform index is within
  9% of a uniform buffer in a standalone loop, with no difference in the filter. It
  folds an offset into the load only where it knows the index cannot wrap, hence
  the mask on `own`.

### Tensor cores

- 1080p luma, u16, whole filter, us per frame and speed against the shader form.
  The frames are those with 2.8, 8.3 and 12.6% network pixels at the first
  settings, 1.5, 3.5 and 4.7% with the defaults. Test build of VapourSynth R83.

  | Settings | RTX 2080 Ti | RTX 3060 | RTX 5060 | RTX 5070 Ti |
  |---|---|---|---|---|
  | nsize=0, nns=4, qual=2, pscrn=4 | 148, 370, 553: 1.7x, 1.7x, 1.7x | 272, 541, 741: 1.6x, 2.0x, 2.2x | 173, 330, 455: 2.1x, 2.7x, 2.9x | 65, 134, 185: 2.1x, 2.4x, 2.5x |
  | defaults | 60, 72, 82: 1.2x, 1.4x, 1.5x | 120, 144, 161: 1.2x, 1.2x, 1.3x | 83, 101, 116: 1.2x, 1.4x, 1.4x | 31, 37, 40: 1.3x, 1.6x, 1.8x |

  Drivers 595.112.07, 580.126.09 (both 60s) and 620.73.04. Below 640x360 it gains
  little, and the 2080 Ti loses up to 10% there.
  This includes VapourSynth's automatic cache on the output, up to 50 us a frame
  for every form. With `SetVideoCache(mode=0)` the RTX 5060 takes 124, 297 and
  452 us: 2.6x, 2.9x, 2.9x, and 50, 66 and 74 us: 1.2x, 1.4x, 1.5x.
- The products are unrolled because no counted loop serves every card: with one the
  2080 Ti reaches 2.4x, but the 3060 falls to 0.97x. One product ahead of the loop,
  `subgroupBroadcastFirst` on the offset and full subgroups do not help the 3060,
  one loop instead of two only without the prescreener. Unrolled by four, it gets
  2.0x and the 2080 Ti 1.7x. The price is the first creation, 1-6 s at the first
  settings, cached afterwards.
- Error on the public clip, pixels the network computes, 16-bit codes against f64,
  RTX 5060 (the 5070 Ti gives the same, the older cards a fifth more). Inputs,
  weights and sums each bring a third of it, so no single fix helps; biases added in
  f32 after the product halve the lasting shift.

  | Settings | Form | Mean | Signed | Over 1 code | Largest |
  |---|---|---|---|---|---|
  | nsize=0, nns=4, qual=2 | ours / nnedi3vk `coopvec=1` | 1.27 / 1.30 | -0.05 / +0.09 | 41% / 42% | 52 / 52 |
  | defaults | ours / nnedi3vk `coopvec=1` | 1.98 / 2.01 | -0.02 / -0.12 | 58% / 59% | 42 / 56 |

  The f32 predictors stay at 0.25 (the rounding to a code), 0% and 1.
- **Second-device path on stock VapourSynth** (RTX 5070 Ti Laptop, 1080p luma
  u16, 16 requests, 8 threads, VRAM, `SetVideoCache(mode=0)`, median of 3):
  `nsize=0, nns=4, qual=2, pscrn=4` runs 164 us (1.98x) at 2.6% network pixels,
  243 us (2.18x) at 4.5%, and 637 us (2.24x) at 14%; `BasedAA` gains 1.07x at
  4.5% and 1.35x at 14%. Cutoff sweep on 1.7% and 3.0% network-pixel 1080p
  frames: below `neurons * qual = 256` (neuron count, not the `nns` argument),
  small windows regress at 1.7% (`defaults` 0.66-0.85x, `nsize=0/nns=2/qual=1`
  0.73x, `nsize=4/nns=3/qual=1` 0.98x); from `neurons * qual >= 256` (128
  neurons at `nns=3` with `qual=2`, or 256 neurons at `nns=4` with either
  quality) every window wins (1.12-2.03x at 1.7%, 1.37-2.18x at 3.0-4.5%).
  Real-frame u16 diff against exact f32 across 5 1080p frames
  (`nsize=0/nns=4/qual=2/pscrn=4`, 3.7% net): 2.7% of all pixels differ, mean
  2.36 codes on network pixels (0.087 overall), p99 19, max 91 (152 with `dh`,
  189 in `BasedAA`), zero systematic bias. Second-device cost on the same RTX
  5070 Ti (warm pipeline cache, `nvidia-smi` process VRAM): `nns=4` alone adds
  +37 ms creation (70 vs 32 ms) and uses 146 vs 271 MiB (skips the core exec
  pool slab); `BasedAA` adds +47 ms (144 vs 97 ms) and +29 MiB (685 vs 656 MiB);
  a graph with `BasedAA` plus two more large `NNEDI3` instances creates one
  shared `ForeignDevice` across all four instances (+67 ms, +36 MiB).
- Exact sums need `VK_KHR_cooperative_matrix` and gain little: five int8 products
  per weight (at most 0.84 codes off in all 70 networks) or the transform in two
  halves with f32 sums (1.6) reach 1.0-1.4x of the shader's speed, not counting the
  window's reads; three int8 products reach 1.5-1.9x but are up to 113 codes off.

## Historical

- **2026-12-23 — fast FIR with a lane per neuron on NVIDIA.** The direct form
  below stays for the others, without its uniform blocks, which four networks
  needed more of than Vulkan guarantees.
- **2026-12-23 — predictor and prescreener rewritten around uniform weights**, four
  pixels per invocation. Faster on Blackwell and RADV, but up to 3.5x slower than
  its predecessor on Turing and 1.5x on Ampere, where it had not been measured.
- **2026-12-08 — Turing inverts the output copy** (direct +3.5%).
- **2026-11-23 — staged input is a compact field on NVIDIA** (copy -32%,
  bit-exact; RDNA3 loses 1.456x to the per-row regions). Removed on
  2026-12-23: staging lost on every GPU measured with VapourSynth R82.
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

- On an RTX 5070 Ti the first settings above are slower on small luma frames than
  uniform weights were: 41 us against 34 at 360p, 75 against 68 at 540p, level from
  720p. A lane runs the whole network by itself, so a short frame probably waits
  for a few long invocations. Two subgroups sharing the neurons gain there and lose
  on Turing and Ampere (below).
- The fast FIR in the lane-per-group form, the transformed window in shared memory,
  is 1.05-1.4x faster than the direct form on a Radeon 860M at 8, 16 and 32x4
  windows, but up to 4x slower at 32x6 and 48x6, where it does not fit. Having both
  takes a third predictor.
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
- **The fast FIR on RADV with the rows transformed again for every pass**: 0.5-0.9x
  of the direct form.
- **Runs of eight taps at eleven points** (1.27x fewer products): fine for most
  networks, but up to 15 codes off with nns=4 and wide windows, where the seven
  points stay within the 2 codes of the direct form.
- **Skipping neurons whose exp is below rounding**: on real footage 96-100% of them
  count for a pixel, more for the 32 lanes that share an instruction.
- **The seven points split over seven subgroups** that exchange sums through
  shared memory: more than twice the time of one lane holding them all.
- **Subgroups of a workgroup sharing the neurons of the same four groups**, for
  shorter invocations: two are 8-21% faster on Blackwell above 2% network pixels,
  but 8-15% slower on Turing and about a third slower on Ampere, and four are
  slower still. Those cards need the subgroups to read the same weights at the
  same time.
- **Uniform weights in the order they are used**, or padded rows: no better, some
  orders half as fast.
- **Statistics row by row in the lane-per-group form**, with NVIDIA's code: 11 lines
  less and 1.06-1.08x at windows read again for every pass, but 0.92-0.95x at small
  networks on 8x4 and 8x6, whose window is in registers (Radeon 860M, pscrn=0).
- **One pipeline for all list lengths in the lane-per-group form**: with the long
  one's subgroups a nearly flat clip is 1.3x slower at 360p and 1.1x at 1080p on a
  Radeon 860M, with the short one's 1080p footage is 1.1x slower.
- **Counters reset by the host** to save the first barrier: no change.
- **Cooperative vectors with more than 64 sums per product**: up to nine times
  slower at 512 on Turing, three on Blackwell. Int8 ones are no faster than half.
- **Both outputs of a frame in one submission (field=2 and 3).** Submissions never
  overlap, and on a nearly flat picture most of one is waiting for a single long
  thread, so two outputs in each give up to 1.4x there. On footage, with 8 threads and a
  filter behind it, five RTX cards gain 1.04-1.11x while the GPU is the limit, and
  0.98-1.06x once whole 1080p frames are downloaded; with 4 threads nothing. Left out:
  about 200 lines, with threads that wait and frames that are held. Built and tested as
  197cc15.

- **Narrowing `ForeignSession::run_frame` locks to cut handover overhead.**
  Profiling on the RTX 5070 Ti showed the ~60-100 us per-frame handover cost is
  dominated by `exportGPUPlane` (`vkGetMemoryFdKHR`, ~30 us/plane uncontended)
  plus `close(fd)` (~10 us/plane) twice per plane and core release/acquire
  submissions. Moving output `import_planes` outside `session_lock_` increased
  concurrent `vkGetMemoryFdKHR` driver-lock contention across 8 threads
  (101 to 318 us at defaults, 164 to 277 us at `nsize=0/nns=4/qual=2`). Skipping
  per-frame fd exports on cache hits requires a VapourSynth GPU API change.

## Debug env vars

Knobs in `nnedi3.cpp`; `VSFEEL_DEBUG`/`VSFEEL_TRACE` global.

- `VSFEEL_NNEDI3_GPUTRACE=<frame>` — stamps (stage/pre/pred/publish; default 100;
  gated on `timestampValidBits`; `VSFEEL_NNEDI3_TSTAMP` alias works). Use a gray
  clip: the planes of others overlap.
  `VSFEEL_NNEDI3_TIMING=1` — host split.
- `VSFEEL_NNEDI3_STAGE=1|0` (private copy of the source; default 0),
  `VSFEEL_NNEDI3_OSTAGE=1|0` (private publish copy; default 0).
- `VSFEEL_NNEDI3_PER_NEURON=1|0` — the predictor (needs 32-wide subgroups).
- `VSFEEL_NNEDI3_COOPVEC=1|0` (tensor cores; on by default on NVIDIA Linux for
  128 neurons (`nns=3`) with `qual=2`, or 256 neurons (`nns=4`) with either
  quality, or all 48 half-safe networks if the core enables the extension; `0`
  turns it off).
