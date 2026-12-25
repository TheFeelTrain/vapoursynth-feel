# Deband — notes

Status: **shipped on the R80 GPU API**. Port of libplacebo's `pl_shader_deband`
as `vs-placebo` applies it. Target GPU: RX 7900 XTX (RDNA3), RADV. The kernel
is bound by arithmetic at one round and by its reads from about four (see
Performance).

`core.vsfeel.Deband(clip, iterations, threshold, radius, grain, planes)` takes
`vnode:gpu` and returns `ffGPUOutput`. The parameter surface is vszipcu's:
`planes` is a list, the four scalars are per-plane arrays where a missing entry
repeats the previous one, and `iterations`/`threshold`/`radius`/`grain` default
to 1 / 3.0 / 16.0 / 4.0 (libplacebo's defaults). u8 is rejected like every other
vsfeel filter, so the reference's 8-bit dither stage has no path here.

Agreement with `placebo.Deband` on the 640x360 fixture, share of samples that
differ at all (frames 0-2, same content both plugins):

| case | u16 | f16 | f32 |
|---|---:|---:|---:|
| defaults (1 round, radius 16) | 0.0061% | 0.0075% | 0.0004% |
| 2 rounds, threshold 10 | 0.0210% | 0.0103% | 0.0039% |
| 3 rounds, radius 32 | 0.0273% | 0.0116% | 0.0056% |
| 8 rounds, radius 48 | 0.013% | — | — |
| 32 rounds, radius 64 | 0.026% | — | — |
| grain only (0 rounds) | 0.0059%, every difference 1 code | — | — |
| 2 rounds, grain off (exact load) | 0.0039% | — | — |
| YUV420P16 / RGBS, 2 rounds | 0.0165% / 0.0035% | — | — |

Two mechanisms, both the reference's, are behind the differences. A tap sampled
by the reference goes through its rasterizer, whose interpolated position
jitters slightly below the exact texel coordinate, so a tap lands on a
neighbouring texel on a fraction of rounds that grows with `iterations`. And
the reference's UNORM16 render target converts with one more bit of precision
than the shader has: the store reproduces that exactly, including round-to-even
for a true midpoint. The u16 load is a third, smaller source: the reciprocal
multiply is 1 ulp low for 512 of 65536 codes. With grain off nothing masks it,
and at 8+ rounds it compounds through the feedback, so those pipelines use an
exact load (their rows above are tap flips only). Low-round grain-on pipelines
keep the reciprocal, because the grain hides the error.

Scoreboard, `benchmark.py --filter deband` (1080p, u16, 4 rounds no grain,
vs-jetpack's wrapper defaults; vsfeel device-fed in place, references pay the
harness download): vsfeel **7805**, vszipcl 1896, placebo 1403 fps. vszipcu has
no arm on this box (CUDA/NVIDIA-only; registered in `benchmark.py`). With
`--download` the same arms read 4017/1880/1379 — compute hides behind the
download; the device-resident figure grades the kernel.

## Implementation

- One dispatch per processed plane. The workgroup is the GPU's (`deband_x`, `deband_y`
  and `deband_blocks` in the device table): 16x64 threads on RADV, 64x8 on NVIDIA,
  and 32x8 elsewhere or where the device cannot run the larger one. A thread computes
  one sample, or one in each of four blocks where `BLOCKS` is 4: on NVIDIA up to four
  rounds. With `PAIR` 2 (16-bit clips, up to two rounds) it computes two neighbours
  and stores them as one word, on 32x16 threads on NVIDIA (`deband_pair_x`, `_y`). An odd
  row's last sample is written twice, the second time into the padding. With `TILE` a
  group reads its taps from shared memory (see Performance). Planes
  outside `planes`, and planes whose configuration is the sample itself (no rounds
  with no grain, or no radius with no grain), are copied by the core
  (`newVideoFrame2` sharing the source plane) — no dispatch, no copy, no pipeline.
  A copied plane keeps its slot in the reference's seed count.
- Per plane, the kernel is the reference's formula for formula: `pcg3d` seeded
  with `(frame * planes + rank) & 0xFF`, `dist = rand.x * (i * radius)`,
  `theta = rand.y * 6.283185` (the reference's printed 2π literal), four taps
  at `clamp(floor(px + 0.5 + off), 0, w - 1)`, summed `(+d,+d) (-d,+d) (-d,-d)
  (+d,-d)` and scaled by 0.25, then `diff > bound ? res : avg` (a select, never
  a `mix`). `threshold`/`grain` are divided by 1000 in f32 on the host; the
  grain step is `fma(min(|res|, grain), rand.x - 0.5, res)`.
- `iterations`, "grain on", `BLOCKS`, `PAIR`, `TILE` and the workgroup are
  **specialization constants**, everything else a push constant (36 B) including each
  frame's own row pitch. The reference bakes the first two into its generated GLSL, so a
  compile-time trip count keeps the loop unrolled; two modules per element type (see
  Performance) serve every per-plane set, and pipelines dedup over (rounds, grain, tile) —
  at most three.
- The u16 load is `float(c) * (1/65535)` with the reciprocal as a **uniform**:
  correctly rounded for 65024 of 65536 codes, 1 ulp low for the rest. The
  grain-off and 8+-round specializations take the exact quotient instead:
  `fma(c, hi, c * lo)` with `hi + lo` = 1/65535 to 48 bits is correctly rounded
  for all 65536 codes. RADV merged that `fma` into the sums that use it, which
  moved 1.7% of the samples by a code; a free `clamp(.., 0, 1)` prevents it. Above
  16 rounds the same value comes from integer code, whose time keeps the reads
  apart: the RTX 5070 Ti Laptop is 10-15% slower there without it.
- The plain product of the other pipelines is `precise`. The NVIDIA compiler merges
  it into the sums otherwise, and flat areas come out up to 0.004 codes darker on
  average (code 65000, defaults).
- **So are the sum of the taps and `diff`.** Drivers 615 and 620 merge a `precise`
  product into a sum that is not. With 8 bit material and the threshold on one of its
  steps, `diff > bound` then went the other way in up to 1.3% of the samples (360p
  4:2:0, four rounds, RTX 5070, 5070 Ti and 5090; 580 and 595 were right). Against
  vs-placebo that was 0.23% of the samples and is 0.017% now, as on an RTX 3060 (8 bit
  shifted left by 8, differences above 40 codes). It costs 0 to 2.4% at 2160p.
- The 16-bit stores reproduce the render-target conversions: u16 rounds to
  nearest, a true midpoint to even (every grain-off tie had an odd floor and
  the reference stored the even value). One `fma(x, 65535, 1.5 * 2^23)` does that:
  an f32 has no fraction bits there, so the exact product is rounded once and the
  code sits in the low bits. f16 truncates and saturates at 65504 (`f16_rtz`). Both
  are RADV behaviour measured here; the u16 target at least converts differently on
  another vendor (Historical), so u16 pixels are vendor-local by construction.
- `fetch` truncates the tap coordinate straight to int and clamps the index;
  truncation equals floor after that clamp, so no floor is emitted. The host
  bounds `radius` so reach plus the larger dimension stays in int range, which
  is what makes the conversion defined without a per-tap float clamp.
- **Seed rule (load-bearing for tests):** frame `n` gets
  `(n * planes + rank) & 0xFF`. vs-placebo computes the same from 2.0.5 on. Up to
  2.0.4, the version in `uv.lock`, its seed counts dispatches, so it agrees only
  when frames are requested consecutively from 0 (checked: a frame asked for out of
  order has the seed of its place in the request order). Every comparison follows
  that pattern; the defaults are pinned by empty-kwargs rows in
  `tests/test_deband.py`, not `test_defaults.py` (its `frames=(0, 11)` cannot
  survive the counter).

### Tests

`tests/test_deband.py` grades the placebo comparison per depth and colour
family (Gray/YUV420/RGB at u16/f16/f32), per parameter range (including
`grain=0`, whose row pins both the exact load and the even tie rule), on
cropped frames, on a large finite radius, and on a processed-plane subset
(reference told the same mask). Self-consistency: identity at zero rounds/grain
and zero radius (pixels and banner kernel count), a 0..65535 ramp that must
round-trip every code, verbatim copy of unselected planes, array-repeat rule,
per-plane independence, determinism, parallel load, staged input. The f16 store
is pinned device-independently (f32 path rounded toward zero once, saturating).
Bounds are per parameter set, because the reference's tap divergence grows with
`iterations`.

## Performance

1080p u16, kernel alone, ms before -> after the 2026-12-24 round. The output is the
same bit for bit on the RTX 5070 Ti Laptop. On the Radeon 8060S 0.01% of the samples
with grain and fewer than eight rounds move by one code, up as often as down; on an
RTX 2080 Ti as many do.

| rounds, grain | Radeon 8060S | RTX 5070 Ti Laptop |
|---|---|---|
| 1, on (default) | 0.046 -> 0.041 | 0.035 -> 0.030 |
| 1, off | 0.047 -> 0.029 | 0.036 -> 0.030 |
| 2, on | 0.075 -> 0.070 | 0.059 -> 0.057 |
| 2, off | 0.082 -> 0.065 | 0.056 -> 0.054 |
| 4, on | 0.217 -> 0.189 | 0.131 -> 0.131 |
| 4, off | 0.259 -> 0.188 | 0.129 -> 0.132 |
| 8, off | 1.044 -> 0.906 | 0.673 -> 0.591 |
| 32, off, radius 8 | 7.515 -> 7.516 | 5.429 -> 5.460 |

- **One round is arithmetic, four are reads.** Without its reads the kernel takes
  the same time at one round and 40% of it at four (Radeon 8060S); on the RTX
  5070 Ti Laptop 70% and 40%. The generator is the largest part: 14 full 32-bit
  multiplications per sample at one round, which its results need.
- **The exact 16-bit conversions were the waste.** The load's integer fix-up took
  seven operations per tap and the store's about 50; they are two and two now. On
  the Radeon that is 1.4x at four rounds without grain.
- **Multiplications by a pitch cost AMD four clocks** unless the compiler sees that
  both factors fit 24 bits; `SMALL` masks the uniforms, which is free. Worth 5%
  at one round.
- **Rounds are unrolled in the front end up to 16.** The NVIDIA compiler keeps a
  loop otherwise and waits for each round's taps: 1.1-1.3x from five rounds on.
  Beyond 16 rounds the unrolled form loses, so a loop stays.
- **Four blocks per workgroup up to four rounds on NVIDIA** (1.1x to 1.4x at one
  round): the group is one column of 64x32 samples (64x64 with pairs), whose taps
  overlap. Beyond, the taps no longer fit the cache and it loses, as it always does on
  the Radeon.
- 32x8 won the block sweep on the RX 7900 XTX (64x4 -4.5%, 16x8 neutral, wave32
  -8%), which stopped at 256 threads. The round cliff is tap distance, not
  instruction count.

### The workgroup is the lever from two rounds on

A larger group gives the same reads more neighbours to share a cache with. Kernel
alone, 1080p, new workgroup against 32x8 threads (with four blocks at one and two
rounds on NVIDIA). The output is the same bit for bit.

| rounds, grain | 8060S | 860M | RTX 5090 | 5070 Ti | 5070 | 3060 | 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| u16, 1, on | 1.00x | 0.99x | 1.01x | 1.00x | 1.00x | 0.97x | 1.05x |
| u16, 2, on | 1.20x | 1.23x | 1.06x | 1.03x | 1.04x | 1.02x | 1.05x |
| u16, 4, off | 1.47x | 1.25x | 1.30x | 1.11x | 1.18x | 1.11x | 1.02x |
| f32, 4, off | 1.33x | 1.12x | 1.49x | 1.60x | 1.41x | 1.58x | 1.02x |
| u16, 8, off | 1.56x | 0.97x | 1.74x | 2.00x | 1.55x | 1.43x | 1.00x |

- **1024 threads win on AMD and lose on NVIDIA** (0.55x to 0.93x of one 32x8 block
  at one and two rounds).
  On the Radeon 32x32 is 5% faster than 16x64 at one round and 1.4x slower at eight.
- On NVIDIA 32x16 with four blocks equals 64x8 from three rounds on and is up to 6%
  slower at one.
- **Why vszip was level at four rounds on the Radeon**: the 32-lane waves it asks for.
  Its taps are the same 16-bit reads in the same order. It takes 0.28 ms with the
  driver's 64-lane waves and 0.22 with 32, as ours did in f16 on 32x8 threads. The exact
  u16 load, the 16-bit stores and the `precise` sums cost nothing measurable there.

### The tile: taps from shared memory

A group of 32x32 samples copies the 64x64 around it to shared memory and taps the copy.
That holds every tap while rounds times radius is at most 16, so also at the defaults.
Its threads are 16x8 in four blocks, two neighbours each.

| used from ... to 16 | 16 bit | f32 |
|---|---:|---:|
| NVIDIA | 10 | never |
| NVIDIA Turing (32 warps per SM) | 4 | 4 |
| AMD on RADV | never | 10 |

Kernel alone, 1080p, with grain, against one sample per thread and no tile. The output is
the same bit for bit. vszip has a tile too, but uses it only on AMD and Turing.

| rounds, radius | RTX 5090 | 5070 Ti | 5070 | 3060 | 2080 Ti | 8060S | 860M |
|---|---:|---:|---:|---:|---:|---:|---:|
| u16, 1, 16 (default) | 1.18x | 1.27x | 1.25x | 1.22x | 1.91x | 0.94x | 0.95x |
| what vszip runs there | 1.05x | 1.06x | 1.05x | 1.08x | 2.08x | 0.93x | 0.94x |
| u16, 1, 10 | 1.14x | 1.22x | 1.19x | 1.17x | 1.69x | - | - |
| u16, 2, 8 | 1.24x | 1.28x | 1.24x | 1.28x | 2.03x | 0.92x | - |
| f16, 1, 16 | 1.11x | 1.17x | 1.18x | 1.08x | 1.95x | 0.93x | 0.93x |
| f32, 1, 16 | 0.98x | 0.96x | 0.96x | 1.13x | 1.76x | 1.04x | 1.26x |

- **A thread loads its whole share of the tile before it stores any of it.** Loads and
  stores in turn are 4 to 13% slower on the 30 and 50 series.
- **Loads of 8 bytes instead of 16** are 10% faster on the 2080 Ti, but 9% slower on the
  3060, 5% on the 5070 and 10% in f32 on the 860M.
- **The tile holds halves as 16-bit words.** float16_t outside of buffers is an optional
  feature. With it the 3060 is 7% faster, the other cards the same. Halves converted to
  floats on filling are 12% faster on the 3060, but 4 to 6% slower on the 50 series and
  the 2080 Ti.
- Repeating the plane's edges in the tile, so that taps need no clamp, is up to 3% faster on
  the 3060 and as much slower on the 5070 and 5090.
- Four neighbours per thread are 2 to 4% faster on the 3060 and 6 to 8% slower on the
  2080 Ti.

### One unused word of shared memory

NVIDIA seems to divide its cache differently for a kernel that declares shared memory,
whether it uses it or not. Kernel alone, 1080p, radius 16, with one word it never touches
against without:

| rounds, grain | RTX 2080 Ti | 5070 Ti | 5090 |
|---|---:|---:|---:|
| u16, 4, off | 1.21x | 1.00x | 1.00x |
| f32, 4, off | 1.25x | 0.93x | 0.97x |
| f32, 2, on | 1.15x | 1.00x | 1.00x |
| f32, 1, on | 1.07x | 1.00x | 1.00x |

So the kernels exist twice. Those with `-DSHARED` have the tile, and Turing uses them
without it, too (`deband_shared`). The others declare no shared memory. A specialization
constant that turns the tile off is not enough.

- **A declaration alone does nothing.** The module has to refer to the variable. One load
  that nothing uses is enough, also in code that is compiled out.
- **Only Deband reacts.** On the RTX 2080 Ti 53 settings of the other filters stay within
  their scatter with such a word. On the 30 and 50 series the kernels that declare shared
  memory they don't use (one of BM3D's, EEDI3's `vcheck`, Grainer's generators) are as fast
  without it.

### Two neighbours per thread without the tile

For 16-bit clips up to two rounds. Same measure, u16.

| rounds, radius | RTX 5090 | 5070 Ti | 5070 | 3060 | 2080 Ti | 8060S | 860M |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, 16 (default) | 1.09x | 1.09x | 1.10x | 1.10x | 1.05x | 1.07x | 1.04x |
| 1, 4 | 1.13x | 1.18x | 1.15x | 1.15x | 1.14x | - | - |
| 1, 4, vszip | 1.26x | 1.29x | 1.23x | 1.26x | 0.99x | - | - |
| 1, 64 | 1.22x | 1.11x | 1.06x | 1.06x | 1.01x | - | - |
| 2, 16 | 1.03x | 1.02x | 1.04x | 1.03x | 1.00x | - | 1.02x |
| 0 (grain only) | 1.18x | 1.14x | 1.17x | 1.16x | 1.17x | - | - |

- Most of it comes from the two samples per thread (1.03x to 1.09x), 2 to 3% from storing
  them as one word. f16 gains as much within 4%.
- **At three rounds it loses** up to 4% with a radius of 64, at eight up to 46% with 16.
- **On NVIDIA the group must be 32x16.** Pairs on 64x8 threads equal it at a radius of 16
  and are up to 1.4x slower at 64. On AMD the same 16x64 threads are best.
- **With a radius of 4 vszip stays ahead on NVIDIA**: it computes four neighbours per
  thread. That gives ours 1.21x to 1.25x there, but 1.04x to 1.10x at 16 and 0.37x to 0.92x
  at 64.
- **The pixel function has to stay as it is and be called twice.** With the taps' positions
  of both first and their reads after, pairs are 7 to 11% slower than single samples on
  driver 580 (RTX 3060), unless one round is written without the loop.

## Historical

- **2026-12-04 — batching the rounds' gathers is flat** (-0.4% to +0.1% at 2/4/8/9
  rounds; +1-3% single A/B at 4/8): ACO already hoists the unrolled rounds'
  independent loads, and the rounds wait on L2 sectors, not load latency.
- **2026-12-04 — identity configurations stop dispatching** (`iterations=0` or
  `radius=0`, grain off): the source plane is shared (43.9k → 322k fps, the
  harness floor) but keeps its seed slot.
- **2026-12-04 — the pitch comes from the live frames** (creation-time stride
  probe deleted; push block takes each frame's own `getStride`). No pixels move.
- **2026-12-04 — the half store saturates instead of overflowing** (finite
  results past 65504 clamped, matching the R16F target; no perf change).
- **2026-11-28 — the compiler eats an exact residual.** `fma(a, b, -p)` with
  `p = a * b` is reassociated away on RADV, so ties always rounded down; `precise`
  and bitcasts did not stop it. Integer code did, until the 2026-12-24 forms,
  which need no residual.
- **2026-11-28 — the per-tap clamp/floor were dropped** (+5.9% at 2 rounds, flat
  at 4; see Performance).
- **2026-11-28 — a true UNORM16 midpoint rounds to even** (171 one-code diffs,
  every one at an odd floor: the hardware stores the even neighbour).
- **2026-11-28 — the reference's seed is a dispatch counter, not the frame**
  (up to vs-placebo 2.0.4, see Implementation; its `sh_prng` form is used, agreeing
  with the pinned checkout to 2^-24 of a texel).
- **2026-11-28 — the UNORM16 store is round-to-nearest, not the NVIDIA form**
  (zipcl's `(n+4)`-bit RTZ/half-down form disagrees with RADV on 3% of samples;
  midpoints follow the sign of the exact product).

## Open work

- **Staging is a narrow win on the XTX (+19% at 4 rounds, negative elsewhere)
  and a loss on NVIDIA.** Off by default.
- **Fewer reads.** From four rounds on nothing but the reads is left to save.

## Do not retry

- **Source-level batching of rounds' gathers** (Historical): flat; the limit is
  L2 sector throughput.
- **Float spellings of an exact product residual**: reassociated away.
- **An exact u16 load on the low-round grain-on path**: moves 0.01% of the samples
  by a code and costs up to 5%, and grain masks the error.
- **Without `precise` on that path's product**: at most 1% faster on the RTX 5070 Ti
  Laptop, and darker (Implementation).
- **Taps through a sampled image**, filled by a copy per frame: no gain over today's
  kernel on the Radeon 8060S, 1.1x to 3.9x slower on the RTX 5070 Ti Laptop.
- **The tile in 16 bit on AMD**: 5 to 9% slower than reading directly, and 8 to 16% slower
  than pairs.
- **Several blocks per thread on AMD**: 4% slower at one round, 60% at four.
- **32-lane waves on AMD**: with 32x8 threads 1.18x in f16 and 1.06x in u16, but 0.93x in
  f32. With 1024 threads the default 64 lanes are 10-15% faster.
- **Lanes in blocks of 8x4, 8x8 or 4x8 samples** instead of rows: no gain with 1024 threads.

## Debug env vars

- `VSFEEL_LIMIT_WARPS_PER_SM=32` with `VSFEEL_LIMIT_VENDOR_ID=4318` — Turing's row of the
  device table on any GPU.
- `VSFEEL_DEBAND_BLOCKS=<n>` — blocks per workgroup up to four rounds (device table:
  4 on NVIDIA, 1 elsewhere).
- `VSFEEL_DEBAND_STAGE=1|0` — force the per-frame input staging copy on/off
  (default: off). On the XTX worth +19% only at 4 rounds.
- `VSFEEL_DEBUG=1` — creation banner (rank, geometry, rounds, grain switch,
  scaled params, kernel count); `=2`/`VSFEEL_TRACE=1|2` — shared trace/trail.
