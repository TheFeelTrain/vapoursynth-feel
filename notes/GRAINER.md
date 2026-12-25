# Grainer — notes

**Shipped.** `core.vsfeel.Grainer` is `vsdeband.Grainer` with the kind of grain as the argument
`type`, for 8 to 16-bit integer, f16 or f32. One pass per plane, and one more for a plane's
average with `luma_scaling` or `norm_brightness`.

| Type | Against the reference |
|---|---|
| gauss, perlin, simplex, fbm_simplex | the same samples, f32 within 1.5e-6 with the source added |
| poisson | the same distribution, other samples |
| placebo | with its `dither=False` the same at 8 bits, and a code off in under 0.2% of 16-bit samples. The reference itself comes out a code lower in 3% on NVIDIA, and in 6% at 8 bits on the Radeon |

| GPU µs per frame, 1080p u16, one at a time | gauss | perlin | simplex | fbm_simplex | poisson | gauss, scale 1.5 | gauss, luma_scaling |
|---|---:|---:|---:|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 40 | 61 | 61 | 228 | 42 | 96 | 62 |
| RTX 2080 Ti (595) | 27 | 48 | 44 | 123 | 30 | 60 | 49 |
| RTX 3060 (580) | 44 | 75 | 77 | 304 | 41 | 88 | 95 |

## Implementation

`noise.glsl` makes a sample of grain, `grainer.comp` does the rest, `grainer.cpp` draws what has
to be drawn in turn.

- **gauss is a table.** vs-noise draws one noise per kind of plane at creation, twice as high as
  the plane, and starts each frame at an offset from one of 256 stored seeds. The host draws the
  same table and uploads it. 8 bits per sample hold it for 8 and 16-bit clips: there the noise is
  a whole number of 8-bit codes, and `held` cuts it off as neutral grey plus a sample does.
- **perlin, simplex and fbm_simplex are bit for bit too**, as they only add and multiply per sample.
  The divisions by `size` are a table for the columns and one for the rows, the 256 shuffled
  permutations are drawn at creation. Everything is `precise`, and `nearest` rounds as C does.
- **poisson has the exact distribution.** Its input is always neutral grey, so an alias table per
  plane turns one random number per sample (pcg3d of position, frame and a key) into a count.
- **placebo** shares libplacebo's generator with Deband (`deband/random.glsl`).
- **Scaling happens within a group**: it makes the part of the layer that its tile of 39x39 needs,
  up to 49x49 samples, and scales it in shared memory with zimg's tables, in zimg's order of the
  axes, rounding after each step. A lane keeps one column of a step, and with it its weights.
- **Every frame of `temporal` is made again** instead of being kept. Even simplex costs less than
  a plane in memory would.
- **Whole samples round after each step** as the core's filters and akarin do.
- **The curve of AdaptiveGrainMask is a table** for whole samples. In white it is about 0, and a
  power of 0.1 makes 20% of the 1e-7 that a card's division by 255 can be off.

What the reference does and the filter copies:

- The stride of the noise is the width rounded up to 64, whatever the CPU. V reads the table of U
  at another offset. Seeds are cut off to 32 bits.
- The layer gets the properties of the clip, so resize scales every frame of grain for the
  `_ChromaLocation` and `_Field` of the clip's frame with its number, the last one beyond the
  end. With `temporal` and `scale` the filter asks for those frames, only for their properties.
- `norm_brightness` also moves planes without grain, by a code at 8 and 10 bits: the average of
  neutral grey is a bit above a half. The average is a float there, so `levelled` rounds it to one.
- `neutral_out` leaves the clip in planes that are left out, unless `protect_edges` is off or
  `luma_scaling` is on, which makes them grey.
- With `protect_edges_blend` the limits of float chroma are half a range further away, as the
  expression takes the lowest value off twice. So they hardly protect anything.
- akarin's Expr multiplies by the reciprocal and fuses `a * b + c`. `fused` does that with the
  lost bits of the product, as a driver may split an fma. Any other order is a code off in 1 of
  2000 to 40000 samples.
- With a weight of 0, `temporal` still moves the grain by its radius of frames.

What differs on purpose:

- poisson and placebo work for floats. vs-noise returns the memory as it was, vs-placebo adds
  nothing because its strength follows the sample, which is 0.
- poisson is the same on every run. In vs-noise it changes when several frames are asked for at once.
- perlin wraps around at 256 cells. vs-noise reads behind its table in 1 of 256 rows of cells.
- placebo rounds 8-bit samples, vs-placebo dithers the first plane: a quarter of its samples are a
  code off. It also numbers its grain by the order in which frames are asked for, this filter
  by the frame.
- `_Range` counts for each frame. vs-jetpack looks at the first one.
- `scale` refuses interlaced frames, as resize would scale their fields one by one. The mask of
  `luma_scaling` does follow the fields.
- On RGB, planes without the first one get grain. vs-noise takes the strength of the first plane
  for all, so they get none there.
- On RGB vs-noise reads behind its seeds for G and B with perlin, simplex and fbm_simplex.
- The luma of the mask for `luma_scaling` is rounded, the reference dithers it at random. That
  moves up to 0.2% of the samples by a code, or by a few of 65535 with a high value.
- A negative `luma_scaling` inverts the mask, as vs-jetpack documents. There it does nothing, as
  AdaptiveGrainMask raises to a negative power and clips the result to white.

The noise of gauss needs the C library's logarithm. It was compared on Linux x86-64 only: elsewhere
the last bits of f32 grain can differ.

### Poisson statistics

| Strength | Mean, sd in codes of 8 bits, 16-bit clip | Exact | vs-noise |
|---:|---|---|---|
| 0.3 | -0.022, 20.633 | -0.001, 20.656 | 0.011, 20.648 |
| 1 | -0.012, 11.312 | 0.000, 11.314 | 0.008, 11.311 |
| 4 | -0.006, 5.660 | 0.000, 5.657 | 0.000, 5.655 |
| 30 | -0.002, 2.067 | -0.002, 2.066 | -0.004, 2.067 |

Over 921600 samples. Chi-square against the exact probabilities gives p from 0.11 to 0.51 for 20
pairs of strength and depth. Correlation between neighbours, frames, planes and seeds stays
within 2.4 standard errors of 0, and the spectrum is flat.

## Performance

- **With frames in VRAM the host decides** on the NVIDIA cards for all types but fbm_simplex.
- **Scaling wants many lanes per byte of shared memory.** A group holds 31 KB, so few run at
  once. 256 lanes instead of 64, each with the weights of its own column, take 88 instead of
  339 µs on the RTX 3060 (gauss, scale 1.5).
- **The gradients have no branches.** A `switch` over the eight directions and an early exit per
  corner cost 15% to 45% of perlin, simplex and fbm_simplex on the RTX 3060 and 2080 Ti.
- **`coherent` on the sums cost more than the sums.** Every sample reads them in the last pass,
  and with it the read goes past the cache: gauss with `luma_scaling` took 98 instead of 49 µs
  on the RTX 2080 Ti. A barrier between the passes is enough.
- **Between two CPU filters** the copies decide. gauss, which costs the CPU one addition per
  sample, runs at 1.5x of vs-noise beside an RTX 5090 (16 threads of a Core Ultra 9 285K) and at
  1.8x beside an RTX 5070 Ti (18 of a Core Ultra 7 265KF), placebo there at 5x. An RTX 3060 with a
  slow link to the host gets 0.4x with gauss, although vs-noise had only 10 of 64 threads there.
- The longest submission is fbm_simplex over 31 frames at 8K: under 180 ms on an RTX 3060.

## Historical

- **2026-12-24 — first version.**

## Open work

- `scale` refuses interlaced frames, whose fields resize scales one by one.

## Do not retry

- **Permutations of a frame in shared memory**: up to 13% slower for perlin and simplex on the
  RTX 3060, 2% faster for fbm_simplex.

## Debug env vars

None of its own.
