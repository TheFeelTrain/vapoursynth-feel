# Deband — notes

Status: **shipped on the R80 GPU API**. Port of libplacebo's
`pl_shader_deband` as `vs-placebo` applies it, verified against
`src/filters/deband/deband.{cpp,comp}`, `tools/benchmark.py` and `tests/test_deband.py`. Target
GPU: RX 7900 XTX (RDNA3, gfx1100), RADV. The kernel is gather-bound (see
Performance).

`core.vsfeel.Deband(clip, iterations, threshold, radius, grain, planes)` takes
`vnode:gpu` and returns `ffGPUOutput`. The parameter surface is vszipcu's:
`planes` is a list, the four scalars are per-plane arrays where a missing entry
repeats the previous one, and `iterations`/`threshold`/`radius`/`grain` default
to 1 / 3.0 / 16.0 / 4.0 (libplacebo's defaults). u8 is rejected like every other
vsfeel filter, so the reference's 8-bit dither stage has no path here.

Agreement with `placebo.Deband` on the 640x360 fixture, share of samples that
differ at all (frames 0-2 of the committed clip, both plugins fed the same
content):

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
by the reference goes through its rasterizer, whose interpolated position jitters
slightly below the exact texel coordinate, so a tap lands on a neighbouring texel
on a fraction of rounds that grows with `iterations`. And the reference's UNORM16
render target converts with one more bit of precision than the shader has: the
store reproduces that exactly (`unorm_tie_up`), including round-to-even for a true
midpoint.

The u16 load is a third, smaller source. The reciprocal multiply is 1 ulp low for
512 of the 65536 codes. With grain off nothing masks it, and at 8+ rounds it
compounds through the feedback, so those pipelines pay for an exact integer
fix-up (their rows above are tap flips only). The low-round grain-on pipelines
keep the reciprocal: the grain hides the error, and the fix-up costs 16-44% of
fps there, more as the round count grows (see Performance). The grain-only row
is that unmasked low-round cost: 0.0059% one-code differences.

Scoreboard, `benchmark.py --filter deband` (1080p, u16, 4 rounds with no grain,
vs-jetpack's `placebo_deband` wrapper defaults). The vsfeel arm is device-fed in
place, the reference arms pay the harness's download, which is the mode the
harness reports:

| plugin | fps |
|---|---:|
| **vsfeel** | **7805** |
| vszipcl | 1896 |
| placebo | 1403 |

vszipcu has no arm on this box (CUDA, NVIDIA-only); it is registered in
`benchmark.py` and runs where a CUDA device exists. With `--download` (the output
transfer restored) the same arms measure 4017 / 1880 / 1379 fps, so in that mode
the filter's own compute hides behind the per-frame download; the device-resident
figure above is the one that grades the kernel.

## Implementation

- One dispatch per processed plane, one thread per sample, 32x8 workgroups (the
  Vulkan 1.4 256-invocation floor). Planes outside `planes`, and planes whose
  configuration is the sample itself (no rounds with no grain, or no radius with
  no grain), are copied by the core (`newVideoFrame2` with the source frame as
  their plane source), so they cost no dispatch, no plane copy and no pipeline.
  A copied plane keeps its slot in the reference's seed count.
- Per plane, the kernel is the reference's formula for formula: `pcg3d` seeded
  with `(frame * planes + rank) & 0xFF`, `dist = rand.x * (i * radius)`,
  `theta = rand.y * 6.283185` (the reference's printed 2π literal), four taps at
  `clamp(floor(px + 0.5 + off), 0, w - 1)`, summed `(+d,+d) (-d,+d) (-d,-d)
  (+d,-d)` and scaled by 0.25, then `diff > bound ? res : avg` (a select, never a
  `mix`). `threshold` and `grain` are divided by 1000 in f32 on the host, and the
  grain step is `fma(min(|res|, grain), rand.x - 0.5, res)`.
- `iterations` and "grain on" are **specialization constants**, everything else
  is a push constant (36 B) including each frame's own row pitch, which the host
  reads rather than assumes. The reference bakes both constants into its
  generated GLSL, so a compile-time trip count is what keeps the loop unrolled;
  one module per element type then serves every per-plane parameter set, and
  pipelines are deduplicated over (rounds, grain) so three planes cost at most
  three.
- The u16 load is `float(c) * (1/65535)` with the reciprocal as a **uniform**: at
  65024 of the 65536 codes that is the correctly rounded quotient the reference's
  UNORM sampling produces, and it is 1 ulp low for the rest. The grain-off
  specialization adds a branchless exact fix-up: the bad codes are those whose
  significand, shifted so its leading 1 reaches bit 31, has exactly bit 23 of
  the low 25 set, i.e. one fixed mask on the shifted value, so the check is
  integer-exact and costs no memory. Grain-on pipelines compile it out below 8
  rounds (the grain hides the 1-code error, and the fix-up costs 16-44% of fps
  there, more as the round count grows; see Performance); at 8+ rounds the error
  compounds, so ITERATIONS >= 8 selects the fix-up as well. A hardware division
  is also inexact, and the exact quotient needs the residual of the product,
  which every float spelling loses to ACO (see Historical).
- The 16-bit stores reproduce the render-target conversions, not a shader
  conversion: u16 rounds to nearest, a true midpoint to even (measured: every
  grain-off tie had an odd floor and the reference stored the even value, and the
  exact-load row now differs only where a tap flips), and a non-tie is decided by
  the exact product's residual; f16 truncates and saturates at 65504 (`f16_rtz`).
  Both are the RADV behaviour measured here; the u16 target at least converts
  differently on another vendor (see Historical), so the u16 pixels are
  vendor-local by construction.
- `fetch` truncates the tap coordinate straight to int and clamps the index to
  the plane; truncation equals floor after that clamp (a negative index becomes
  0 either way), so no floor is emitted. The host bounds `radius` so the
  round-count reach plus the plane's larger dimension stays inside int range,
  which is what makes the conversion defined without a per-tap float clamp.

### Tests

`tests/test_deband.py` grades the placebo comparison per depth and colour family
(Gray/YUV420/RGB at u16, f16 and f32), per parameter range (including `grain=0`,
the separate exact-load specialization, whose row pins both the integer fix-up
and the even tie rule), on cropped frames whose pitch exceeds the visible width,
on a large finite radius (the host bound and the sampler's edge clamp), and on a
processed plane subset,
where the reference is told the same mask so its dispatch index still lines up. Self-consistency covers identity at zero
rounds/grain and at zero radius with rounds (pinned both on pixels and on the
creation banner's kernel count), a 0..65535 ramp that must
round-trip every code, the verbatim copy of unselected
planes, the array-repeat rule for short per-plane arrays, per-plane parameter
independence, determinism, parallel-load agreement and the staged-input path. The
f16 store is also pinned device-independently: the half path widens exactly and
runs the f32 arithmetic, so its output must equal the f32 path's rounded toward
zero once, saturating at half's max. Two rules the file documents and every
comparison follows: frames must
be requested **consecutively from frame 0** (the reference's PRNG seed is a
dispatch counter, so frame `n` only gets `n * planes + rank` when nothing is
skipped), and bounds are per parameter set, because the reference's own tap
divergence grows with `iterations`. The defaults are pinned by the empty-kwargs
rows there rather than by a `tests/test_defaults.py` row: that table's shared
`frames=(0, 11)` is exactly the request pattern the dispatch-index seed cannot
survive.

## Performance

The kernel is a scattered-gather pass: per sample, one load plus four taps per
round, over a frame that fits the 96 MiB Infinity Cache. At 2 rounds the 1080p
benchmark is at ~22.4k fps, i.e. ~45 µs/frame, so the gathers, not the host, are
the cost. A configuration that is the sample itself costs no pass at all: 0
rounds with grain off measures 322k fps (1080p GRAY16), the harness floor,
against 43.9k when it still ran the copy kernel.

The exact load's cost grows with the round count (A/B, grain on, 1080p GRAY16,
always-exact against the shipped `GRAIN_ON == 0 || ITERATIONS >= 8` switch):

| rounds | switch | always exact | cost |
|---:|---:|---:|---:|
| 1 | 31713 | 26562 | -16% |
| 2 | 22542 | 18079 | -20% |
| 4 | 10587 | 8408 | -21% |
| 7 | 5267 | 2964 | -44% |

That is why the low-round grain-on path keeps the reciprocal. The compact
fixed-mask form (see Implementation) is worth 4.1% at 7 rounds grain off (2856 →
2974 fps) and 2.3% at 9 rounds grain on (1955 → 2000) against the 22-instruction
form it replaced, and its code is 18% smaller at 9 rounds (6908 against 8424 B).

Dropping the per-tap float clamp and floor (the host now bounds the reach)
measured 21,094 against 19,924 fps at 2 rounds (A/B, 5 s, six medians, +5.9%)
and flat at 4 rounds (8,909 against 8,925). The block shape was swept at 4
rounds: 32x8 is best or equal (64x4 -4.5%, 16x8 neutral); a required wave32 lost
8%. The kernel is instruction-bound at 2 rounds and closer to cache-bound at 4,
which is why the 4-round time ignores the instruction cut.

The round count is the main cliff. Its cause is the tap distance, not the
instruction count: round `i` gathers over `i * radius`, so a wave's 32 lanes
touch more sectors the wider the disc and each round waits on more latency. The
kernel is not ALU-saturated at any count measured (~33% ALU utilisation at 4
rounds, ~21% at 9). Ladder, 1080p GRAY16, grain on, device-resident: 1 round
31.7k fps, 2 rounds 22.5k, 4 rounds 10.6k, 7 rounds 5.3k, 8 rounds 2.3k, 9 rounds
2.0k, 32 rounds 315.

The ISA confirms the loop shape. It is fully **unrolled** at every count up to
16, so `-D` round-count variants have nothing to recover: 197 / 279 / 443 / 1215
/ 1352 / 2298 instructions at 1 / 2 / 4 / 8 / 9 / 16 rounds, with the branch
count fixed at 3 (the prologue guard and the store's tie path). At 32, the one
count the plugin admits beyond 16, ACO keeps a rolled loop (278 instructions and
one backward branch), a regime of its own.

## Historical

- **2026-12-04 — batching the rounds' gathers is flat.** Issuing two rounds'
  eight taps before consuming either measured -0.4% to +0.1% at 2, 4, 8 and 9
  rounds (A/B, 1080p GRAY16, grain on); four rounds measured +1.0% at 4 and
  +2.9% at 8 (single A/B). VGPRs stayed at 48, nothing spilled and the code size
  did not move, so ACO was already hoisting the unrolled rounds' independent
  loads: the rounds wait on the random taps' L2 sectors, not on load latency,
  and batching cannot change how many sectors the taps touch.
- **2026-12-04 — identity configurations stop dispatching.** `iterations=0` with
  `grain=0`, and `radius=0` with `grain=0` (all taps on the centre), now share
  the source plane: 43.9k → 322k fps at 0 rounds (1080p GRAY16), i.e. the
  harness floor. A copied plane still takes its slot in the reference's dispatch
  count, so the remaining planes' grain and taps are unchanged.
- **2026-12-04 — the pitch comes from the live frames.** The creation-time stride
  probe is gone: each dispatch's push block takes the source and output frames'
  own `getStride`, and the buffer range and 32-bit addressing checks run there.
  No pixels move (the core's CPU and GPU pitches were already identical), and
  creation allocates one frame less.
- **2026-12-04 — the exact u16 load selects its bad codes with one fixed mask.**
  The 512 one-ulp-low codes are exactly those whose significand, shifted so its
  leading 1 reaches bit 31, has bit 23 of the low 25 set: 7 instructions instead
  of 22 and the same codes on all 65536 inputs. 7 rounds grain off 2856 → 2974
  fps (+4.1%), 9 rounds grain on 1955 → 2000 (+2.3%), A/B 1080p GRAY16. The
  fix-up still costs 16-44% as the round count grows, so the switch stays.
- **2026-12-04 — the half store saturates instead of overflowing.** A finite f16
  result past 65504 became `inf`, reachable when `grain` is above about 64000 and
  the plane sits near the top of half's range; it now clamps to 65504, which is
  what the reference's R16F target does. No perf change.

- **2026-11-28 — the compiler eats every float spelling of an exact residual.**
  Both render-target conversions need the rounding residual of a product
  (`fma(a, b, -p)`). glslc -O keeps it in the SPIR-V, but ACO reassociates the
  chain (`fma(x, 65536, -p) - x` became `fma(65536, x, -x)`, i.e. 65535x rounded,
  and `-q*peak + c` cancelled outright), so the tie test degenerated to "always
  round down" and the UNORM load lost its refinement while the SPIR-V still
  showed both. Isolating the value is what proved it: an f32 clip holding exactly
  `code/65535` matched the reference bit for bit, so the arithmetic was never
  wrong. The u16 store's tie-break is integer now (`unorm_tie_up`); the u16 load
  never uses a float residual (the grain-off pipeline compares code bits
  instead). Bitcasts, `precise` and uniform constants do not stop the
  reassociation.
- **2026-11-28 — exact u16 loads cost over 30% on the low-round grain-on path.**
  A 256 KiB table measured 15.6k fps and an always-on integer fix-up 14.2k,
  against 21.5k and 20.2k for the reciprocal (jpbd 1080p u16, 2 rounds, 5 s
  medians). The grain masks the 1-code error anyway, so only the grain-off and
  8+-round specializations pay for it; the grain-off path measures 17.3k against
  24.7k for its reciprocal predecessor; the 8- and 32-round rows dropped from
  0.70%/0.91% to 0.013%/0.026%.
- **2026-11-28 — the per-tap coordinate clamp and floor were dropped.** The host
  now bounds radius so the tap coordinate fits int; truncation equals floor after
  the int clamp, and the occupancy was already high. 2 rounds 19,924 → 21,094
  fps (+5.9%, A/B), 4 rounds flat (8,925 → 8,909). The 64x4 and 16x8 block
  shapes and a required wave32 were also measured and lost or tied (see Open
  work); no perf change was kept from them.
- **2026-11-28 — a true UNORM16 midpoint rounds to even.** With exact loads, the
  two-round grain-off row produced 171 one-code differences, every one
  reference = vsfeel+1 at an odd floor and none at an even floor: the hardware
  stores the even neighbour, not the lower one as the residual-only rule had
  assumed. `store_sample` now returns the even neighbour for a true tie; that row
  dropped from 0.0286% to 0.0039%, and no perf change was measurable.
- **2026-11-28 — the reference's seed is a dispatch counter, not the frame.**
  `pl_dispatch_reset_frame` is never called, so `dp->current_index` advances once
  per plane dispatch: a fresh node pulls frame 11 with seed 0, and frames pulled
  in order from 0 get `n * planes + rank`. The seeded pattern therefore looks
  static in any single-frame probe; vsfeel implements the counter's in-order
  value, which is what vszipcl and vszipcu do and what playback sees. The
  installed vs-placebo 2.0.4 carries libplacebo `libplacebo-*.so.371`, whose
  `sh_prng` returns `vec3(s) * 1.0/float(0xFFFFFFFFu)`; the pinned v7.387.0
  checkout returns `vec3(s >> 8) * (1.0/16777216.0)` instead. The two agree to
  within 2^-24 of a texel, so the port uses the installed form.
- **2026-11-28 — the UNORM16 store is round-to-nearest, not the NVIDIA form.**
  zipcl's notes describe an `(n+4)`-bit fixed-point intermediate with RTZ and a
  half-DOWN rescale; that form disagrees with RADV on 3% of samples here (7017 of
  230400 at grain 20, against 249 for round-to-nearest). Measured direction: of
  514 exact f32 midpoints, 275 rounded up and 239 down, following the sign of the
  exact product rather than any tie rule, which is what `unorm_tie_up` does.

## Open work

- **Staging is a narrow win on the 7900 XTX and unmeasured on NVIDIA.** Input
  staging measured +19% at 4 rounds on 1080p (+11% on the 360p fixture), but -17%
  at 2 rounds, -4% at 3, and negative at 5-8: at 4 rounds the tap footprint
  (about 43 KiB per block at radius 16) sits just past the 32 KiB L1, which is
  where a private copy pays for itself. The mechanism is inferred from the
  footprint, not proven. The default is still the device row (on for most NVIDIA
  parts, off elsewhere), and nobody has measured it for this filter on NVIDIA;
  after that it should be on only where it wins. Tiling has no reuse to exploit
  (the four taps are random), so it is not indicated.
- **Workgroup shape** is 32x8, the invocation floor. A 4-round sweep found 64x4
  4.5% slower and 16x8 neutral; wave32 was 8% slower. A shape that matches the
  gather footprint (the 4-round tile exceeds 32 KiB of L1) could still matter,
  but the sweep says not through block aspect or wave size.

### Do not retry

- **Source-level batching of rounds' gathers.** Two-round batching was flat and
  four-round only +1-3%: the unrolled rounds' loads are already independent,
  ACO hoists them, and the limit is the taps' L2 sector throughput, which
  batching cannot change (see Historical).
- **Float spellings of an exact product residual** (the Historical bullet above).
  Use integers.
- **An exact u16 load on the low-round grain-on path.** The compact fixed mask
  costs 16-21% of fps at 1-4 rounds and 44% at 7, with grain on (1080p GRAY16),
  and the grain masks the 1-code error anyway; the grain-off and 8+-round
  specializations already use it. Revisit only if the kernel stops being
  gather-latency-bound.

## Debug env vars

- `VSFEEL_DEBAND_STAGE=1|0` — force the per-frame input staging copy on or off
  (default: the device row, on for most NVIDIA parts). On the 7900 XTX it
  is worth +19% at 4 rounds and loses at every other count measured, so set it
  only for a 4-round workload.
- `VSFEEL_DEBUG=1` — prints the creation banner: per plane its rank, geometry,
  rounds, grain switch and scaled threshold/radius/grain, plus the kernel count.
- `VSFEEL_DEBUG=2`, `VSFEEL_TRACE=1|2` — the shared error trace and trail
  (`acquire`/`record`/`submit` marks are recorded in the frame path).
