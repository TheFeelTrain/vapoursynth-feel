# Deband — notes

Status: **shipped on the R80 GPU API**, kernel unoptimized (MVP). Port of
libplacebo's `pl_shader_deband` as `vs-placebo` applies it, verified against
`src/deband.{cpp,comp}`, `tools/benchmark.py` and `tests/test_deband.py`. Target
GPU: RX 7900 XTX (RDNA3, gfx1100), RADV.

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
keep the reciprocal because the grain hides the error and the fix-up measured
over 30% slower (see Performance). The grain-only row is that unmasked low-round
cost: 0.0059% one-code differences.

Scoreboard, `benchmark.py --filter deband` (jpbd 1080p, u16, 2 rounds, 4-5 s
windows, medians of 3). The vsfeel arm is device-fed in place, the reference arms
pay the harness's download, which is the mode the harness reports:

| plugin | fps |
|---|---:|
| **vsfeel** | **21114** |
| vszipcl | 2034 |
| placebo | 1299 |

vszipcu has no arm on this box (CUDA, NVIDIA-only); it is registered in
`benchmark.py` and runs where a CUDA device exists. With `--download` (the output
transfer restored) the same arms measure 3842 / 1914 / 1236 fps, so in that mode
the filter's own compute hides behind the per-frame download; the device-resident
figure above is the one that grades the kernel.

## Implementation

- One dispatch per processed plane, one thread per sample, 32x8 workgroups (the
  Vulkan 1.4 256-invocation floor). Planes outside `planes` are copied by the
  core (`newVideoFrame2` with the source frame as their plane source), so a
  selection costs no dispatch.
- Per plane, the kernel is the reference's formula for formula: `pcg3d` seeded
  with `(frame * planes + rank) & 0xFF`, `dist = rand.x * (i * radius)`,
  `theta = rand.y * 6.283185` (the reference's printed 2π literal), four taps at
  `clamp(floor(px + 0.5 + off), 0, w - 1)`, summed `(+d,+d) (-d,+d) (-d,-d)
  (+d,-d)` and scaled by 0.25, then `diff > bound ? res : avg` (a select, never a
  `mix`). `threshold` and `grain` are divided by 1000 in f32 on the host, and the
  grain step is `fma(min(|res|, grain), rand.x - 0.5, res)`.
- `iterations` and "grain on" are **specialization constants**, everything else
  is a push constant (36 B). The reference bakes both into its generated GLSL, so
  a compile-time trip count is what keeps the loop unrolled; one module per
  element type then serves every per-plane parameter set, and pipelines are
  deduplicated over (rounds, grain) so three planes cost at most three.
- The u16 load is `float(c) * (1/65535)` with the reciprocal as a **uniform**: at
  65024 of the 65536 codes that is the correctly rounded quotient the reference's
  UNORM sampling produces, and it is 1 ulp low for the rest. The grain-off
  specialization adds a branchless exact fix-up: the bad codes are decided by the
  code's bit pattern (leading bit n >= 8, low n-6 mantissa bits equal 2^(n-8)),
  so the check is integer-exact and costs no memory. Grain-on pipelines compile
  it out below 8 rounds (the grain hides the 1-code error, and both exact forms
  measured over 30% slower; see Performance and Do not retry); at 8+ rounds the
  error compounds, so ITERATIONS >= 8 selects the fix-up as well. A hardware
  division is also
  inexact, and the exact quotient needs the residual of the product, which every
  float spelling loses to ACO (see Historical).
- The 16-bit stores reproduce the render-target conversions, not a shader
  conversion: u16 rounds to nearest, a true midpoint to even (measured: every
  grain-off tie had an odd floor and the reference stored the even value, and the
  exact-load row now differs only where a tap flips), and a non-tie is decided by
  the exact product's residual; f16 truncates (`f16_rtz`). Both are the RADV
  behaviour measured here; the u16 target at least converts differently on another
  vendor (see Historical), so the u16 pixels are vendor-local by construction.
- `fetch` clamps the float coordinate to a defined range before converting it to
  an index, so a finite radius whose offsets overflow 32 bits cannot make the
  conversion undefined; the host rejects `radius > FLT_MAX/32` so the round-count
  product stays finite. The clamp costs 2.2% (A/B, 2 rounds, grain on).

### Tests

`tests/test_deband.py` grades the placebo comparison per depth and colour family
(Gray/YUV420/RGB at u16, f16 and f32), per parameter range (including `grain=0`,
the separate exact-load specialization, whose row pins both the integer fix-up
and the even tie rule), on cropped frames whose pitch exceeds the visible width,
on a huge finite radius (the coordinate clamp), and on a processed plane subset,
where the reference is told the same mask so its dispatch index still lines up. Self-consistency covers identity at zero
rounds/grain and at zero radius with rounds, the verbatim copy of unselected
planes, the array-repeat rule for short per-plane arrays, per-plane parameter
independence, determinism, parallel-load agreement and the staged-input path. The
f16 store is also pinned device-independently: the half path widens exactly and
runs the f32 arithmetic, so its output must equal the f32 path's rounded toward
zero once. Two rules the file documents and every comparison follows: frames must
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
benchmark is at 21.1k fps, i.e. ~47 µs/frame, so the gathers, not the host, are
the cost — there is no tuning in the kernel yet (see Open work). The grain-off
path pays for the exact load: 17.3k fps against 24.7k for the reciprocal's path
(2 rounds, 5 s medians), while low-round grain-on is unaffected. The coordinate
clamp costs 2-4%. Exact loads on the low-round grain-on path measured 15.6k (256
KiB table) and 14.2k fps (always-on integer fix-up) against 21.5k/20.2k, so they
are not used there.

The round count is the one cliff: 2 rounds measure 21114 fps, 8 rounds 2336 and
32 rounds 321, ~3.3x more per round. The 8+-round exact load costs 12% at 32
rounds (321 against 363 for the reciprocal's version). The loop bound is a specialization constant, so the
presumed mechanism is that ACO stops unrolling at the high end; it has not been
checked in the ISA.

## Historical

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

- **Flatten the round-count cliff.** `-D` variants for the common counts (1-4)
  would keep ACO unrolling without paying 32 compiled pipelines per module.
- **No staging or tiling has been tried.** The stores are coalesced, so output
  staging is not indicated; `VSFEEL_DEBAND_STAGE` (input staging, on by default
  for NVIDIA) is the only measured knob so far, and no sweep has been run.
- **Workgroup shape** is a single 32x8, chosen for the invocation floor and never
  swept; a shape that matches the gather pattern could matter more here than for
  the arithmetic-heavy filters.

### Do not retry

- **Float spellings of an exact product residual** (the Historical bullet above).
  Use integers.
- **An exact u16 load on the low-round grain-on path.** A 256 KiB table and an
  always-on integer fix-up both measured over 30% slower, and the grain masks the
  1-code error; the grain-off and 8+-round specializations already use the
  fix-up. Revisit only if the kernel stops being gather-latency-bound.

## Debug env vars

- `VSFEEL_DEBAND_STAGE=1|0` — force the per-frame input staging copy on or off
  (default: on for NVIDIA, off elsewhere, like every filter).
- `VSFEEL_DEBUG=1` — prints the creation banner: per plane its rank, geometry,
  rounds, grain switch and scaled threshold/radius/grain, plus the kernel count.
- `VSFEEL_DEBUG=2`, `VSFEEL_TRACE=1|2` — the shared error trace and trail
  (`acquire`/`record`/`submit` marks are recorded in the frame path).
