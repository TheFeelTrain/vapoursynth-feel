# Deband — notes

Status: **shipped on the R80 GPU API**. Port of libplacebo's `pl_shader_deband`
as `vs-placebo` applies it. Target GPU: RX 7900 XTX (RDNA3), RADV. The kernel
is gather-bound (see Performance).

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
than the shader has: the store reproduces that exactly (`unorm_tie_up`,
including round-to-even for a true midpoint). The u16 load is a third, smaller
source: the reciprocal multiply is 1 ulp low for 512 of 65536 codes; with grain
off nothing masks it, and at 8+ rounds it compounds through the feedback, so
those pipelines pay for an exact integer fix-up (their rows above are tap flips
only). Low-round grain-on pipelines keep the reciprocal — the grain hides the
error and the fix-up costs 16-44% of fps there (Performance).

Scoreboard, `benchmark.py --filter deband` (1080p, u16, 4 rounds no grain,
vs-jetpack's wrapper defaults; vsfeel device-fed in place, references pay the
harness download): vsfeel **7805**, vszipcl 1896, placebo 1403 fps. vszipcu has
no arm on this box (CUDA/NVIDIA-only; registered in `benchmark.py`). With
`--download` the same arms read 4017/1880/1379 — compute hides behind the
download; the device-resident figure grades the kernel.

## Implementation

- One dispatch per processed plane, one thread per sample, 32x8 workgroups (the
  Vulkan 1.4 256-invocation floor). Planes outside `planes`, and planes whose
  configuration is the sample itself (no rounds with no grain, or no radius
  with no grain), are copied by the core (`newVideoFrame2` sharing the source
  plane) — no dispatch, no copy, no pipeline. A copied plane keeps its slot in
  the reference's seed count.
- Per plane, the kernel is the reference's formula for formula: `pcg3d` seeded
  with `(frame * planes + rank) & 0xFF`, `dist = rand.x * (i * radius)`,
  `theta = rand.y * 6.283185` (the reference's printed 2π literal), four taps
  at `clamp(floor(px + 0.5 + off), 0, w - 1)`, summed `(+d,+d) (-d,+d) (-d,-d)
  (+d,-d)` and scaled by 0.25, then `diff > bound ? res : avg` (a select, never
  a `mix`). `threshold`/`grain` are divided by 1000 in f32 on the host; the
  grain step is `fma(min(|res|, grain), rand.x - 0.5, res)`.
- `iterations` and "grain on" are **specialization constants**, everything else
  a push constant (36 B) including each frame's own row pitch. The reference
  bakes both into its generated GLSL, so a compile-time trip count keeps the
  loop unrolled; one module per element type serves every per-plane set, and
  pipelines dedup over (rounds, grain) — at most three.
- The u16 load is `float(c) * (1/65535)` with the reciprocal as a **uniform**:
  correctly rounded for 65024 of 65536 codes, 1 ulp low for the rest. The
  grain-off specialization adds a branchless exact fix-up: the bad codes are
  those whose significand, shifted so its leading 1 reaches bit 31, has exactly
  bit 23 of the low 25 set — one fixed mask, integer-exact, no memory. Grain-on
  pipelines compile it out below 8 rounds (the grain hides the 1-code error;
  the fix-up costs 16-44% there); at 8+ rounds the error compounds, so
  `ITERATIONS >= 8` selects it too. A hardware division is also inexact, and
  the exact quotient needs the residual of the product, which every float
  spelling loses to ACO (Historical).
- The 16-bit stores reproduce the render-target conversions: u16 rounds to
  nearest, a true midpoint to even (every grain-off tie had an odd floor and
  the reference stored the even value), a non-tie decided by the exact product's
  residual; f16 truncates and saturates at 65504 (`f16_rtz`). Both are RADV
  behaviour measured here; the u16 target at least converts differently on
  another vendor (Historical), so u16 pixels are vendor-local by construction.
- `fetch` truncates the tap coordinate straight to int and clamps the index;
  truncation equals floor after that clamp, so no floor is emitted. The host
  bounds `radius` so reach plus the larger dimension stays in int range, which
  is what makes the conversion defined without a per-tap float clamp.
- **Seed rule (load-bearing for tests):** the reference's seed is a dispatch
  counter, not the frame (`pl_dispatch_reset_frame` is never called), so frame
  `n` gets `(n * planes + rank) & 0xFF` only when frames are requested
  consecutively from 0. Every comparison follows that pattern; the defaults
  are pinned by empty-kwargs rows in `tests/test_deband.py`, not
  `test_defaults.py` (its `frames=(0, 11)` cannot survive the counter).

### Tests

`tests/test_deband.py` grades the placebo comparison per depth and colour
family (Gray/YUV420/RGB at u16/f16/f32), per parameter range (including
`grain=0`, whose row pins both the integer fix-up and the even tie rule), on
cropped frames, on a large finite radius, and on a processed-plane subset
(reference told the same mask). Self-consistency: identity at zero rounds/grain
and zero radius (pixels and banner kernel count), a 0..65535 ramp that must
round-trip every code, verbatim copy of unselected planes, array-repeat rule,
per-plane independence, determinism, parallel load, staged input. The f16 store
is pinned device-independently (f32 path rounded toward zero once, saturating).
Bounds are per parameter set, because the reference's tap divergence grows with
`iterations`.

## Performance

The kernel is a scattered gather (one load plus four taps per round over a
frame that fits the Infinity Cache); at 2 rounds 1080p is ~22.4k fps (~45
µs/frame), so gathers, not the host, are the cost. The exact load's cost grows
with rounds (grain on, 1080p GRAY16): -16% at 1, -20% at 2, -21% at 4, -44% at
7 — why low-round grain-on keeps the reciprocal. The compact fixed-mask form is
worth +4.1% at 7 rounds grain-off and +2.3% at 9 rounds grain-on against the
22-instruction form it replaced, with 18% smaller code at 9 rounds. Dropping
the per-tap clamp/floor measured +5.9% at 2 rounds (21,094 vs 19,924), flat at
4 (instruction-bound at 2 rounds, closer to cache-bound at 4 — why the cut is
flat there); 32x8 won the block sweep (64x4 -4.5%, 16x8 neutral, wave32 -8%).
The round cliff is tap distance, not instruction count (ALU ~33% at 4 rounds, ~21% at 9):
1 round 31.7k, 2 rounds 22.5k, 4 rounds 10.6k, 7 rounds 5.3k, 8 rounds 2.3k,
32 rounds 315 fps. The loop is fully unrolled to 16 rounds (branch count fixed
at 3); at 32 ACO keeps a rolled loop — a regime of its own.

## Historical

- **2026-12-04 — batching the rounds' gathers is flat** (-0.4% to +0.1% at 2/4/8/9
  rounds; +1-3% single A/B at 4/8): ACO already hoists the unrolled rounds'
  independent loads, and the rounds wait on L2 sectors, not load latency.
- **2026-12-04 — identity configurations stop dispatching** (`iterations=0` or
  `radius=0`, grain off): the source plane is shared (43.9k → 322k fps, the
  harness floor) but keeps its seed slot.
- **2026-12-04 — the pitch comes from the live frames** (creation-time stride
  probe deleted; push block takes each frame's own `getStride`). No pixels move.
- **2026-12-04 — the exact u16 load selects its bad codes with one fixed mask**
  (7 instructions instead of 22, same codes on all 65536 inputs; still costs
  16-44% as rounds grow, so the grain/round switch stays).
- **2026-12-04 — the half store saturates instead of overflowing** (finite
  results past 65504 clamped, matching the R16F target; no perf change).
- **2026-11-28 — the compiler eats every float spelling of an exact residual.**
  Both conversions need `fma(a, b, -p)`; ACO reassociates it away (the tie test
  degenerated to "always round down" while SPIR-V still showed both). The u16
  store's tie-break is integer now (`unorm_tie_up`); the u16 load compares code
  bits. Bitcasts, `precise` and uniform constants do not stop it. Use integers.
- **2026-11-28 — exact u16 loads cost >30% on the low-round grain-on path**
  (table 15.6k, always-on fix-up 14.2k vs reciprocal 21.5k fps): only grain-off
  and 8+-round specializations pay for it.
- **2026-11-28 — the per-tap clamp/floor were dropped** (+5.9% at 2 rounds, flat
  at 4; see Performance).
- **2026-11-28 — a true UNORM16 midpoint rounds to even** (171 one-code diffs,
  every one at an odd floor: the hardware stores the even neighbour).
- **2026-11-28 — the reference's seed is a dispatch counter, not the frame**
  (see Implementation; the installed vs-placebo `sh_prng` form is used, agreeing
  with the pinned checkout to 2^-24 of a texel).
- **2026-11-28 — the UNORM16 store is round-to-nearest, not the NVIDIA form**
  (zipcl's `(n+4)`-bit RTZ/half-down form disagrees with RADV on 3% of samples;
  midpoints follow the sign of the exact product — `unorm_tie_up`).

## Open work

- **Staging is a narrow win on the XTX (+19% at 4 rounds, negative elsewhere)
  and unmeasured on NVIDIA.** At 4 rounds the tap footprint (~43 KiB/block at
  radius 16) sits just past 32 KiB L1, where a private copy pays; the mechanism
  is inferred, not proven. Default stays the device row until measured on
  NVIDIA. Tiling has no reuse to exploit (taps are random).
- **Workgroup shape** is 32x8, the invocation floor; a shape matching the
  gather footprint could still matter, but the sweep says not through aspect
  or wave size.

### Do not retry

- **Source-level batching of rounds' gathers** (Historical): flat; the limit is
  L2 sector throughput.
- **Float spellings of an exact product residual**: reassociated away; use
  integers.
- **An exact u16 load on the low-round grain-on path**: 16-44% cost, grain masks
  the 1-code error (see Performance).

## Debug env vars

- `VSFEEL_DEBAND_STAGE=1|0` — force the per-frame input staging copy on/off
  (default: the device row). On the XTX worth +19% only at 4 rounds.
- `VSFEEL_DEBUG=1` — creation banner (rank, geometry, rounds, grain switch,
  scaled params, kernel count); `=2`/`VSFEEL_TRACE=1|2` — shared trace/trail.
