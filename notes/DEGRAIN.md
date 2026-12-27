# Degrain — notes

**Shipped.** `core.vsfeel.Degrain` averages every block with its motion compensated
neighbours, `core.vsfeel.Compensate` returns those neighbours, `core.vsfeel.Super` prepares
the search clip, and `vsfeel.feel_degrain` runs the whole of vs-jetpack's `mc_degrain`. Integers of 8 to 16 bits are bit-exact against
MVUtensils 11, for u16 the whole chain included; f32 is exact against its build without
fused multiply-adds; f16 is the rounded f32 output. Blocks from 4 to 128 with overlaps
from 0 to half, `pel` 1 and 2, every `sharp` and `rfilter`; anything else is refused.

| ms per frame, 1080p 4:2:0 u16 | Radeon 8060S | RTX 5070 | RTX 5070 Ti | RTX 3060 | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|
| Degrain, tr=2, blocks 64 refined to 8 | 0.37 | 0.20 | 0.15 | 0.48 | 0.30 |
| the same, mvutensilsvk | 0.93 | 0.38 | 0.28 | 0.87 | 0.49 |
| Degrain, tr=1, blocks 16 refined to 8 | 0.24 | 0.16 | 0.12 | 0.43 | 0.25 |
| the same, mvutensilsvk | 0.96 | 0.27 | 0.20 | 0.62 | 0.33 |

Public clip, frames in VRAM; the middle one of 4, 8 and 16 requests, each the median of
short runs on shared cards, so good to about 15%. mvutensilsvk's number holds its render
Super, which Degrain does without.

## Implementation

`src/filters/mvtools/degrain.{comp,cpp}` and `super.cpp`; `mv_layout.h` holds the layout
of the super and vector frames, which the search shares.

- **No block is ever stored.** MVUtensils renders blocks and adds them up. With half
  overlap the grid cuts the picture into cells of half a block, each under the same four
  blocks, so a lane renders 4x4 samples of one cell (2x2 where half a chroma block is 2)
  and blends them at once.
- **Blocks that share a vector share its samples.** Four blocks per cell and direction
  have 1.15 to 1.49 distinct vectors on real pictures.
- **The rest has a kernel of its own, `ENTRY_GENERAL`,** which reads the moved samples from the
  `super` clip: other overlaps, blocks of 4, `sharp` 0 and 1, and a padding below 10 (5 in
  chroma). The options alone decide which one runs, never whether `super` was given. With the
  same blocks at `radius=3` (`sharp=1`) it takes 3 to 4 times as long as the other on an RTX
  3060, RTX 2080 Ti and Radeon 8060S, 1.3 to 1.7 times on an RTX 5070 and 5090. Probably the
  cache: the super's half-pel planes are four times the memory.
- **The usual kernel takes no super clip.** It computes a half-pel sample where it needs one, from
  the clip itself, with clamped coordinates. That equals MVUtensils' padded half-pel
  planes for integers when the padding is at least 10, 5 in chroma: its special
  rules for the outermost rows then only see the repeated edge. In f32 only samples of
  the outermost padding differ, which no block reads.
- **8 to 15 bits need no code of their own but for 8-bit loads and stores.** The super frame
  holds every integer in 16 bits, so the search and `rfilter` see one type, and SADs count on
  the clip's own scale as in MVUtensils. The largest sample, for the half-pel clamp, and the
  unit of the vectors (`pel`) are constants of the pipeline: for u16 at `pel=2` RADV makes the
  same machine code as before, instruction for instruction.
- **The host tabulates what MVUtensils computes in doubles** (`degrain.cpp`): the SAD weight `256 (1 - r²) / (1 + r²)` as the 257 SADs where it steps down.
- **Weights are normalised in integers** (`normalised()` in the shader):
  `int(w * (256.0 / sum))` is the floor of the quotient, except that a whole quotient
  comes out one lower when `256.0 / sum` was rounded down far enough. The remainder of
  `2^k / sum` decides that. Checked against doubles for every sum without `weights` and
  for 250 million random ones.
- **COUNT decides scene changes on the GPU**, so nothing waits for the vectors.
- **Compensate is a mode of `degrain.cpp` and a variant of `ENTRY_GENERAL`,** in which a block
  comes whole from one super frame: the other frame's below `thsad`, else its own frame's.
  `time` cuts the scaled vector toward zero, as a C division does. The general kernel is fast
  enough for it, and the other shaders keep their code byte for byte.
- **With several directions Compensate returns a group of frames,** in the order of time with the
  clip's own in the middle: what `MVTools.compensate` builds with `std.Interleave`, frame rate and
  durations included, so `std.SelectEvery` brings the clip's back. One dispatch makes one frame.
- **`interleave=0` is `std.SelectEvery` on a group without the clip's frame,** a node for each
  direction, in the order of the vectors. As one submission makes one frame, a clip nobody uses
  is not computed. The inner node's cache is off: several consumers switch it on, but
  they never share a frame.
- **`feel_clamp` is Compensate with `interleave=0` and one `std.Expr`.** The vectors' property names
  the super clip they need. First `min` with the upper limit, then `max` with the lower one, as in
  vs-jetpack: with a negative `clamp` the limits can cross.
- **The masks and SCDetection (`mask.comp`, `mask.cpp`) only read the vectors.** One pass counts the
  blocks above `thscd1` and gives every block a value, a second one enlarges the values.
  - An integer mask's values come from a table with the first SAD, length, or overlap that reaches
    each code: MVUtensils takes a power in doubles and cuts it off, which no GPU's `pow` repeats.
  - OcclusionMask spreads a value over several blocks and keeps the largest. `atomicMax` does that
    for floats, too, because the bits of floats that are not negative sort like the floats.
  - The enlarging uses `fma()`: MVUtensils' builds for CPUs with AVX2 or newer fuse there, and
    without it single codes differ with an overlap of a quarter or in 16 bits. A driver that
    splits it would show the same.
  - SCDetection's properties are needed on the CPU. A frame of two counters is all that
    `std.GPUDownload` brings there, and the clip's planes are never touched.
- **u16 sums are exact in floats** (at most 65535 * 256 + 128). f32 adds in MVUtensils'
  order with `precise` and without `fma`, which RADV would split anyway.
- **f16 is stored through `float16_t`**: `packHalf2x16` truncates on RADV and moved 47% of
  the samples by one step.
- **`prefilter_to_full_range`, `feel_degrain`'s default prefilter,** is a table (`std.Lut`) built
  from the reference's own output on a ramp, which is exact for integers and stays on the GPU.
  Floats take the curve's formula, and a call of the reference on a small clip for its checks.
  Clips whose size changes and 32-bit integers go through the reference itself.

### Float reference

MVUtensils chooses among builds for the CPU, and they differ in f32: the AVX2 and Zen 4
builds use fused multiply-adds and are up to 2.4e-7 away from the plain one. The kernel
follows the plain one. In the whole chain the float SADs differ as well, so 0.15% of the
samples, in a few cells per frame, come from another vector of nearly the same SAD (up to
2e-4 on the test clip).

### Tests

`tests/test_degrain.py` feeds MVUtensils' own vectors through `tests/mv_reference.py`, to
Compensate as well; `tests/test_feel_degrain.py` compares the chain with `mc_degrain`.

## Performance

`feel_degrain`, ms per frame, 1080p 4:2:0 u16, from memory to memory, 12 requests. The CPU
is the same for all cards, 22 of the 24 threads of a Core Ultra 9 285K, with vs-jetpack's
`mc_degrain`; "vk" is the same chain with mvutensilsvk, whose vectors differ from MVUtensils';
"-" was not measured.

| tr=2, blksize=64, refine=3 | CPU | Radeon 8060S / vk | RTX 5090 / vk | RTX 5070 / vk | RTX 3060 / vk | RTX 5070 Ti | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 14.9 | 5.1 / 23.9 | 2.0 / 6.1 | 3.2 / 13.6 | 10.1 / 38.2 | 2.7 | 6.5 |
| white noise, sigma 1 | 16.3 | 6.3 / 25.8 | 2.9 / 6.4 | 4.2 / 14.6 | 14.0 / 40.3 | 3.6 | 8.7 |
| white noise, sigma 3 | 26.4 | 10.2 / 42.8 | 4.5 / 9.7 | 6.7 / 25.5 | 23.6 / 69.0 | 5.7 | 14.3 |
| white noise, sigma 10 | 25.7 | 10.7 / - | 4.9 / 31.9 | 7.1 / 115 | 29.0 / 237 | 6.2 | 15.6 |
| AV1 grain, sigma 2 | 21.2 | 7.6 / 31.9 | 3.0 / 7.4 | 4.6 / 17.4 | 15.2 / 47.6 | 3.9 | 9.6 |
| AV1 grain, sigma 4 | 27.3 | 9.6 / 41.4 | 4.0 / 9.2 | 6.1 / 24.2 | 20.2 / 65.3 | 5.2 | 12.3 |

| defaults | CPU | Radeon 8060S / vk | RTX 5090 / vk | RTX 5070 / vk | RTX 3060 / vk | RTX 5070 Ti | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 6.7 | 4.4 / 5.1 | 1.9 / 1.5 | 2.7 / 3.4 | 8.0 / 9.7 | 2.3 | 5.6 |
| white noise, sigma 1 | 7.4 | 7.5 / 6.0 | 3.3 / 1.6 | 4.4 / 3.8 | 13.6 / 10.7 | 3.9 | 9.0 |
| white noise, sigma 3 | 9.8 | 13.4 / 12.0 | 6.5 / 2.6 | 8.1 / 7.3 | 24.0 / 20.5 | 7.3 | 16.5 |
| white noise, sigma 10 | 9.6 | 23.8 / - | 14.3 / 15.2 | 17.1 / 49.1 | 47.6 / 98.1 | 15.6 | 33.5 |
| AV1 grain, sigma 2 | 8.6 | 9.4 / 7.3 | 4.1 / 1.9 | 5.5 / 4.9 | 16.7 / 14.1 | 4.9 | 11.5 |
| AV1 grain, sigma 4 | 10.3 | 13.0 / 11.7 | 6.3 / 2.5 | 8.2 / 6.9 | 23.7 / 19.1 | 7.2 | 17.0 |

Public clip of 32 frames, 18 of them behind a scene cut. `feel_degrain` is the better of two
means over 2 s, the others the middle one of the passes over the clip in 9 s: on the RTX 50
series the driver slows down once for 2 to 3 s some 6 s after the start, with noise or without,
and the mean of such a run is up to 25% higher. A busy CPU spoils every number: with all cores at
work the search of a clean frame took 6 to 15 instead of 2.2 ms beside the RTX 5070. The
Radeon shares its power with the CPU, too, so its numbers are good to about 10%. They are from
before the coarser levels had a search kernel of their own; in turns on a busy machine that
took 1 to 10% off, and nothing at the defaults with noise of sigma 10. The RTX 3060's machine
copies to the host at 3.2 GB/s, which makes its numbers 1 to 1.5 ms too high.

GPU time per frame, 1080p 4:2:0 u16, tr=2, blocks 64 refined to 8, public clip:

| us | COUNT | WEIGHT | luma | chroma | sum |
|---|---:|---:|---:|---:|---:|
| Radeon 8060S | 21 | 9 | 156 | 123 | 309 |

The same sum is 177 us on an RTX 5070 and 437 us on an RTX 3060.

- **Half-pel filters and vector changes are what costs.** With all vectors zero the
  Radeon, the RTX 5070 and the RTX 3060 take 231, 83 and 272 us; without references 85, 31
  and 92 us.
- **Computing half-pels beats storing them.** Reading stored planes would still cost the
  zero-vector time and more, plus about 155 us on the Radeon to write them.
- **u16 sorts its work by filter:** first all references between two rows, then the rest.
  Neighbouring lanes then run the same branch.
- **A tile's own rows are loaded before the branch**, so lanes that part there share them.
- **NVIDIA ignores `[[unroll]]`** on a loop that holds a branch around another loop, or
  whose count is a specialization constant. Its arrays then live in memory; keep loop
  bounds plain macros.

## Historical

- **2026-12-24 — first version.** 433 us on the Radeon for the setting above. The split loop
  and the early row loads gave the rest there; the RTX 3060 stayed at 440 us.

## Open work

- One dispatch for all planes: it saves two dispatches' ramp-up, but luma and chroma have
  different tile sizes.
- WEIGHT inside RENDER: saves a pass and a barrier, repeats each block's weights for
  every tile.
- `pel=4`.

## Do not retry

- **Stored half-pel planes**, see Performance.
- **An array of filter taps with computed loop bounds:** 1072 us on the RTX 3060; the
  array goes to memory.
- **A loop for each of the four half-pel kinds:** 424 against 367 us on the Radeon. Each
  loop ends at its slowest lane.
- **32-lane subgroups on the Radeon:** no change.
- **Groups of 64x1 tiles:** 211 against 184 us on the RTX 5070, 541 against 480 us on the
  RTX 3060. **Lanes of 4x1 or 4x2 samples:** about equal.
- **Aligned 8-byte loads:** 192 against 179 us on the RTX 5070, 448 against 373 us on the
  RTX 2080 Ti. The shifts cost more than the loads.
- **Bit tricks for the conversions from and to float:** no change.
- **A fixed cache on `feel_degrain`'s super clip:** within the noise on every card.

## Debug env vars

None of its own. `VSFEEL_DEBUG=1|2` and `VSFEEL_TRACE=1|2` are shared.
