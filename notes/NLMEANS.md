# NLMeans — notes

Status: **shipped as one fused kernel, dispatched in parts for large searches.**
The whole search runs inside the workgroup: no window copy, no weight ring, no
accumulator buffers, no sweep tables, and no state between frames. One kernel per
sample type (u16, f16, f32); everything else is a specialization constant.

1080p, `a=2 s=4`, fps of the split kernels before / this one / vszip 25, medians of 3
(RTX 5070 Ti Laptop, driver 615.78.08; Radeon 8060S, Mesa 26.2.4):

| | RTX 5070 Ti Laptop | Radeon 8060S |
|---|---|---|
| Y u16 `d=1` | 206 / 1182 / 527 | 86 / 1057 / 516 |
| Y f32 `d=1` | 153 / 1095 / 440 | 87 / 1002 / 483 |
| UV 4:2:0 u16 `d=1` | 1184 / 2314 / 1055 | 517 / 2098 / 782 |
| 4:4:4 u16 `d=1` | 61 / 480 / 161 | 29 / 410 / 125 |

Against an exact double-precision NLMeans on real footage (dark gradient, flat
area, line art, grain; `wmode=0`, `a<=4`) u16 rounds to the exact code or, within
0.002 codes of a tie, its neighbour, f32 stays within 6e-8 and f16 within half a
step. The split kernels were off by up to 0.04 codes and 9e-7.

## Implementation

`nlmeans.comp` explains the kernel; `nlmeans_tile()` in `nlmeans.cpp` picks its
geometry.

- A workgroup of 128 threads owns a tile of 32x32 output pixels or less and keeps
  its accumulators in registers from the first offset to the last.
- Per far frame it stages the samples the offsets can reach in shared memory,
  zeros outside the picture (the reference's border), so no later step needs a
  bounds check on a load.
- Per offset: a row pass (squared differences and the horizontal box sum, 16
  columns per thread), a barrier, a column pass (vertical box sum, weight, far
  samples, 8 rows per thread), a barrier.
- Box sums split each window at a block edge, a suffix plus a prefix (van Herk):
  about 3 additions per output instead of `2s`, and no subtraction, so a bright
  patch leaves no error behind.
- At `d=0` and `a<=3` q and -q share one field (`SHARE`): the row pass covers the
  tile plus the shift and half the offsets run. Elsewhere each side has its own.
- A wide search is walked in blocks of `(2*REACH+1)^2` offsets with one staged
  tile per block, so shared memory stays under 32 KiB at any `a`. Sizes that do
  not fit shrink the tile first, then the block.
- Planes are reached through a small table of buffer addresses, which has no limit
  on `d`, channels or a guide clip. Only the staging, the centre pixels and the
  final store go through it, so 64-bit addressing costs nothing measurable.
- u16 stays in code units. `c | 0x4B000000` read as a float is `c + 2^23`, so a
  difference is exact and needs no conversion; the factor 1/65535 is part of
  `NORM`. RGB's red weight adds two such samples, which must stay `precise`: the
  NVIDIA compiler added them before taking 2^23 off, and with `wmode=2` some
  samples came out 6 codes wrong (RTX 5070 Ti Laptop).
- The average sums `w * (sample - centre)` and adds the centre at the end. Summing
  `w * sample` one offset at a time drifted on flat areas (15 codes at `a=64`).
- A frame is one submission up to 2^29 samples of the search per compute unit
  (at 1080p luma `a=8 d=1` still is on a Radeon 860M with 8, `a=16 d=1` on an RTX
  5070 Ti Laptop with 46). Beyond that it goes out some rows of tiles at a time, or
  parts of a row, so that no driver takes it for a hang. A push constant
  names the first tile. `CUT` keeps it out of the kernel for whole frames, where the
  sum costs the RTX 1%.
- The longest submission on the 860M: 0.21 s at 1080p and 2160p up to `a=32`, where
  a whole frame takes up to 8.6 s, and 0.67 s for one plane at `a=64 d=8 s=8`.
- The size follows the compute units because a GPU with fewer than four tiles for
  each is not full: with one the frame takes 2x to 3x as long, with two 1.1x to 1.3x.
  Cutting costs the RTX 6% at 1080p `a=32 d=4`, 5% at 960x544 `a=64 d=4` and 28% at
  `a=64 d=8` (two each). At `a=2`, 8 and 16 with `d=1` it cuts nothing.
- The limit bounds one submission, not how long a desktop waits: many long parts
  queued back to back can still keep the graphics queue waiting on a small GPU.
- Twice the limit for 16-bit clips would give the RTX back about 4% at `a=32 d=4`
  (estimated, 7 ms per part) and double the longest submission. Not done. Float
  takes about twice as long per sample as 16-bit.
- A tile is the smallest submission. Creation refuses the searches whose tables
  outgrew 64 MiB before the fused kernel (`a=64` from `d=9` on), because one tile of
  them takes the 860M half a second with one plane, and longer with more.
- The first `d` frames search only the layers that exist before them, on both
  sides, and past the last frame the last one repeats. Both follow the reference.

### Tests

`tests/test_nlmeans.py` compares u16/f16/f32 with vszipcl and knlmvk over every
parameter, a guide clip, odd sizes, request orders and short clips, and pins f16
to f32 rounded once.

## Performance

- **Memory traffic was the old limit.** The split kernels wrote every weight to a
  f32 ring and read it back, about 2 GB per frame for 1080p luma at `d=2`. Rounds
  sized to the last-level cache hid that for 4:2:0 chroma and not for luma.
- **Far samples come from shared memory because a tile's rows waste cache lines.**
  Read in place, a 28-pixel row over three frames touches several times its size
  in lines, and the resident workgroups evict each other: staging took the kernel
  from 0.81 to 1.31 thousand fps (Y u16 `d=1`, RTX 5070 Ti Laptop, kernel alone).
- **Registers decide on NVIDIA.** 8 rows per column thread: 16 took 168 registers
  instead of 123 and were 27% slower, 4 lose to the halo. A driver may keep a
  register array in memory when a loop over it survives compilation, so every
  such loop unrolls in the front end: `spirv-dis` must show six `OpLoopMerge`.
- **128 threads and two row segments** match 256 threads and four within 3% on
  luma, win 20% on chroma, and need half the shared memory.
- **The shared field is for one frame and a small radius.** It gains 14% (RTX 5070
  Ti Laptop) and 7% (Radeon 8060S) at `d=0 a=2` and nothing from `a=4`. At `d=1`
  its margin taxes 50 fields to save 12, and separate fields win by 9% and 34%.
- **The words of the far tile that don't fill a turn are loaded after the loop.** Every
  lane has to take as many turns, and a test for the end of the tile in every turn cost up
  to 12% (RTX 4090, 595.99.02) and 10% (RTX 5070 Ti, 620.73.04), most with f32 chroma.
- **NVIDIA's driver 595 costs the 50 series 9% to 26%.** The same build and call on an
  RTX 5070: 2066 / 2150 / 1522 fps (u16 / f16 / f32) with 595.91.07, and
  2262 / 2480 / 2062 with 615.71.09.

## Historical

- **2026-12-26 — every lane takes as many turns when a block loads the far tile.** With `d=0`, `a=1`,
  `s=7`, 3 channels, a guide, and 16-bit samples the tile has 1025 words for 128 lanes, which hung an
  RTX 5070 Ti (620.73.04), see `LOOP_END` in `notes/GRAINER.md`. No other setting gets there.
  The first form tested for the end of the tile in every turn, see Performance.
- **2026-12-23 — the fused dispatch replaced compose, weight and accumulation
  kernels** (20 modules became 3). Gone with them: the window ring and its lock,
  round sizing by cache size, the UV pair tiles, the two-pixel accumulation and
  the register-preload switch.
- **2026-11-07 — `h` must be finite and above 0** (`+Inf` silently became a box
  mean).
- **Pre-R80 — a zero total weight returns the centre sample** (`wref=0` at a low
  `h`), where the reference divides 0 by 0.

## Open work

- **Share distances between output frames.** The forward field of frame n is the
  backward field of frame n+k, shifted, so a frame could take it from its
  neighbour. The row pass is under half the time and only its temporal half would
  go; the estimate is 1.2x at `d>=1`, for per-frame partial sums in video memory
  and state that a seek has to rebuild.

## Do not retry

- **Counting turns instead of words in the loop that loads the far tile**: from 19% faster
  to 18% slower on an RTX 4090 and from 12% faster to 9% slower on an RTX 5070 Ti, by
  setting. `[[unroll]]` and `[[dont_unroll]]` don't change that.
- **`vkCmdDispatchBase` for the parts of a frame**: NVIDIA's driver 580 (RTX 3060)
  leaves the pipeline's dispatch-base flag out of its cache key. With a cached
  pipeline that lacks it, every part lands on the first tiles and the rest of the
  frame stays empty. Driver 595 is right.
- **Reading far samples from the planes in place**: see Performance; 2.4x slower
  at `a=8`.
- **A staged tile of floats for 16-bit clips**: no unpacking or realigning, but
  144 registers instead of 110, and 21-37% slower (RTX 5070 Ti Laptop, u16).
- **Centre rows packed two to a register**: fewer registers, but 5-15% slower for
  two and three channels (unpacking costs more than it frees).
- **Rows-per-thread or columns-per-thread of 4 and 8/8**: 20-30% slower.
- **f16 weights or sums**: 2^-11 per weight drifts the average by up to 180 codes
  at `a=64`, and RADV packs no half arithmetic (`notes/GAUSSBLUR.md`).

## Debug env vars

- `VSFEEL_NLMEANS_TIMING=1` — host stage split per frame.
- `VSFEEL_LIMIT_SHARED_MEMORY=<bytes>` — a smaller device; the tile shrinks to fit.
