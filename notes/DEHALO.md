# Dehalo — notes

**Shipped.** `core.vsfeel.DehaloAlpha` and `FineDehalo` are `vsdehalo.dehalo_alpha` and
`fine_dehalo` in one submission of up to three passes, for 16-bit integer, f16 or f32.
Integers are within one code at 0.04% of the samples at most, rarely two, f32 within 1e-6. Where the
reference takes a function or a detector, these take the finished clip.

| GPU µs per frame, one at a time | DehaloAlpha 1080p | FineDehalo 1080p | f32 | 2160p, upscaled | `pre_ss=2` without NNEDI3 |
|---|---:|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 300 | 257 | | | 478 |
| RTX 2080 Ti (595) | 245 | 244 | 230 | 427 | 493 |
| RTX 3060 (580) | 266 | 325 | 348 | 643 | 614 |
| RTX 5070 (615) | 88 | 104 | 112 | 234 | 206 |
| RTX 5070 Ti (620) | 56 | 74 | 78 | 173 | 156 |
| RTX 5090 (615) | 39 | 47 | 46 | 83 | 77 |

## Implementation

`src/filters/dehalo/dehalo.comp` has the passes in its header, `dehalo.cpp` builds the
weights.

- **An invocation is a column of 32 rows** (16 for f32), a group 128 of them. Steps along
  the column stay in registers and only those across it go through shared memory. `ROWS`,
  the taps and the ratio of `ss` are specialization constants, so every loop unrolls.
- **zimg's resizers are reproduced, not approximated.** `make_axis` computes its filter
  tables with the weights beyond an edge folded in, and rounds them to 14 bits with the
  error carried on. Each step then rounds as zimg does: across first when it enlarges,
  along first when it shrinks or keeps the size. The blur is zimg's as well, with
  `2 * radius` taps.
- **Weights across are a storage buffer, those along a uniform block** per row of groups.
  Rows of the same phase have the same block, so a frame is a dispatch for the first row of
  groups, one for the middle and one or two for the end. A ratio whose source rows do not
  divide `ROWS` gets a block for every row of groups, and windows one row wider (`WIDE`).
- **Fields and chroma sites.** zimg moves a resize by a part of `1 - 1 / ratio`: 0.25 for a
  field (`_Field`), 0.25 for 2x subsampled chroma beside the middle, half of that on top in a
  field (`vertical_shift`). So there are weights for every shift that a frame can ask for, and
  CLAMP takes those that its properties name. Shifted rows need the wide windows, and that
  kernel is compiled when the first such frame comes.
- **A lane asks the table which output columns read it.** The ratios of width and height
  can differ by rounding, so nothing across may be derived from the constants for the rows.
- **MASK's exclusion is bits**, 64 rows of a column in a `uvec2`. Growing by an ellipse is a
  few shifts per column beside it (`REACH`), and closing is that twice.
- **Groups without a mask stop.** MASK leaves a map of where it is above 0. HALO skips groups
  that no such place is near, and CLAMP those that have none. Within a group the lanes that
  nobody waits for skip their work too, which counts where all lanes of a subgroup do.
- **CLAMP must not read more than 8 rows or 10 columns away**, the margin of the map: what lies
  behind it was not computed, and a NaN there survives a weight of 0. `covered` checks that
  and that the pattern of rows has every weight, and creation fails otherwise. No size from
  8x8 on with `ss` from 1 to 4 does.
- **`pre_ss` calls `NNEDI3`** at creation and reads its picture turned, without the last
  transpose. The samples of the source are still in there, so CLAMP computes only those.

What the reference does and the kernels copy:

- **The ramps of the edges are one fused step**, `fma(edge, scale, offset)`, as LLVM makes of the
  expression (`DehaloRamp`), and 8-bit pictures have many edges right on a limit. The host
  computes it: all values of an integer ramp are in the table, and `light` is the weakest
  edge that passes the quarter. The sums of the detector have EdgeMasks' order.
- The clamp takes the lower limit where the enlarged limits cross.
- The sensitivity divides with the CPU's estimate, which Intel and AMD do not share. So its
  last bit cannot be matched, and it is where all differences come from.
- The edge detector mirrors at the frame's edge without the edge sample, the last box blur
  of a float mask does as well, everything else repeats it.
- The gradients are clamped to the plane's range for floats, -0.5 to 0.5 for chroma.
- An ellipse grows with a diamond, except for a square where the rest of the radius is 1 or
  4. Once one radius is used up it grows along the other only.
- `edgeproc` has its branches swapped in vs-jetpack 3.0.0: no value above 0 changes the
  picture. It is left out.

What differs on purpose:

- With `pre_ss`, the reference's NNEDI3 takes the field from the frame while its output is read as
  if from the argument, which moves separated fields. Here `_Field` is removed first.
- With `planes=[0, 1]` the reference's blur loses `_ChromaLocation`, and its resizes disagree.

### Tests

`tests/test_dehalo.py` compares with the reference. `pre_ss` runs it with vsfeel's NNEDI3.
`test_nothing_is_left_out_beside_the_mask` needs its single dots and `rx=0`: a map that was
too coarse for the last lanes of a group passed every test with real footage.
The random calls vary size, ratio, field and chroma site at once: with the default ones alone the
first version passed with five errors in it. `test_nothing_unwritten_is_read` first fills the
memory with NaNs, which survive a weight of 0.

## Performance

- **Half of the picture has no mask.** On two 1080p clips the mask is above 0 on 7% and 11% of
  the samples, 41% and 50% of CLAMP's groups have none, and 26% and 37% of HALO's have none
  near. Without the map, FineDehalo took 1.25x to 1.5x as long.
- **Neighbours read memory together.** 32 lanes that each read 16 bytes of their own column
  touch 32 cache lines. With the blocks of neighbouring columns side by side (`cell`) they
  touch 4, which saved 7% to 12% on five NVIDIA cards. The turned source has no such order, and
  reading it 16 bytes at a time instead of sample by sample made MASK 1.4x to 2.8x faster.
- **The Radeon multiplies whole numbers slowly**, unless the compiler sees that both have 24
  bits. The blur's weights are never negative, and a mask of 16 bits on them halved HALO.
- **Sums start at `HALF`.** The rounding constant used to be added at the end. RADV moves
  constants to the front of a sum, and the new sum then stands behind the last load, so every
  sample had to stay in a register: 576 of them instead of 212, and CLAMP took 2.4x as long
  there. NVIDIA gained as well, up to 1.2x for DehaloAlpha.

## Historical

- **2026-12-24 — first version.** It replaces `vsfeel.feel_dehalo`, a graph of close to 30 filters
  that took 8x to 14x as long and clamped the gradients of float chroma to 0 to 1. The first
  three passes had no map of the mask and stored whole columns one after the other: 1.5x to
  2.8x as long as now, 2.9x to 4x with `pre_ss=2`.

## Open work

- `contra` needs a 5x5 median of the dehaloed picture, which is a pass of its own. HQDering has
  the code.

## Do not retry

- **Weights made positive for the Radeon in CLAMP**, by adding 2^14 and taking the sum of the
  samples off again: 1.5x slower there and 1.5x to 2.8x on NVIDIA, for the registers it takes.
- **The source and the mask kept in registers**, packed, from the test at the start of CLAMP to
  the mix at its end: up to 11% slower than reading them twice.
- **Results written as rows of 16 bytes** through shared memory: 1% to 13% slower on five
  NVIDIA cards.
- **`left = first ? right : left` and then the reverse for `right`**: driver 615 leaves one of
  them out, for indices as for values.
- **Rounding as `v + 1.5 * 2^23 - 1.5 * 2^23`** with only the first step `precise`: NVIDIA's drivers
  leave it out. Both need it, or a conversion of the bits.
- **`blur` above 7**: the kernel runs out of registers, up to 5x slower, and takes 23 s to
  compile with driver 580. `blurred` takes any blur.

## Debug env vars

None of its own.
