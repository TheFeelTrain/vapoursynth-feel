# Degrain — notes

**Shipped.** `core.vsfeel.Degrain` averages every block with its motion compensated
neighbours, `core.vsfeel.Super` prepares the search clip, and `vsfeel.feel_degrain` runs
the whole of vs-jetpack's `mc_degrain`. u16 is bit-exact against MVUtensils 11, the
whole chain included; f32 is exact against its build without fused multiply-adds; f16
is the rounded f32 output. Blocks from 8 to 64 at half overlap, `pel=2, sharp=2,
rfilter=1`; anything else is refused.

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
- **Degrain takes no super clip.** It computes a half-pel sample where it needs one, from
  the clip itself, with clamped coordinates. That equals MVUtensils' padded half-pel
  planes for integers when the padding is at least 10, 5 in chroma: its special
  rules for the outermost rows then only see the repeated edge. In f32 only samples of
  the outermost padding differ, which no block reads.
- **The host tabulates what MVUtensils computes in doubles** (`degrain.cpp`): the SAD weight `256 (1 - r²) / (1 + r²)` as the 257 SADs where it steps down.
- **Weights are normalised in integers** (`normalised()` in the shader):
  `int(w * (256.0 / sum))` is the floor of the quotient, except that a whole quotient
  comes out one lower when `256.0 / sum` was rounded down far enough. The remainder of
  `2^k / sum` decides that. Checked against doubles for every sum without `weights` and
  for 250 million random ones.
- **COUNT decides scene changes on the GPU**, so nothing waits for the vectors.
- **u16 sums are exact in floats** (at most 65535 * 256 + 128). f32 adds in MVUtensils'
  order with `precise` and without `fma`, which RADV would split anyway.
- **f16 is stored through `float16_t`**: `packHalf2x16` truncates on RADV and moved 47% of
  the samples by one step.
- **`feel_degrain`** makes the default prefilter with a table (`std.Lut`) built from the
  reference's own output on a ramp, which is exact for integers and stays on the GPU.

### Float reference

MVUtensils chooses among builds for the CPU, and they differ in f32: the AVX2 and Zen 4
builds use fused multiply-adds and are up to 2.4e-7 away from the plain one. The kernel
follows the plain one. In the whole chain the float SADs differ as well, so 0.15% of the
samples, in a few cells per frame, come from another vector of nearly the same SAD (up to
2e-4 on the test clip).

### Tests

`tests/test_degrain.py` feeds MVUtensils' own vectors through `tests/mv_reference.py`;
`tests/test_feel_degrain.py` compares the chain with `mc_degrain`.

## Performance

`feel_degrain`, ms per frame, 1080p 4:2:0 u16, from memory to memory, 12 requests. The CPU is a
Core Ultra 9 285K with vs-jetpack's `mc_degrain`; "vk" is the same chain with mvutensilsvk,
whose vectors differ from MVUtensils'; "-" was not measured.

| tr=2, blksize=64, refine=3 | CPU | Radeon 8060S / vk | RTX 5090 / vk | RTX 5070 / vk | RTX 3060 / vk | RTX 5070 Ti | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 14.9 | 8.6 / 23.9 | 6.6 / 6.1 | 7.3 / 13.6 | 14.1 / 38.2 | 7.0 | 13.1 |
| white noise, sigma 1 | 16.3 | 10.8 / 25.8 | 9.3 / 6.4 | 9.9 / 14.6 | 18.4 / 40.3 | 9.5 | 17.5 |
| white noise, sigma 3 | 26.4 | 19.2 / 42.8 | 15.4 / 9.7 | 16.5 / 25.5 | 30.8 / 69.0 | 16.2 | 28.9 |
| white noise, sigma 10 | 25.7 | 24.0 / - | 21.6 / 31.9 | 20.9 / 115 | 39.2 / 237 | 21.0 | 36.4 |
| AV1 grain, sigma 2 | 21.2 | 11.6 / 31.9 | 8.9 / 7.4 | 9.7 / 17.4 | 19.2 / 47.6 | 9.4 | 17.8 |
| AV1 grain, sigma 4 | 27.3 | 15.5 / 41.4 | 12.0 / 9.2 | 13.1 / 24.2 | 24.8 / 65.3 | 12.5 | 23.0 |

| defaults | CPU | Radeon 8060S / vk | RTX 5090 / vk | RTX 5070 / vk | RTX 3060 / vk | RTX 5070 Ti | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 6.7 | 5.5 / 5.1 | 2.9 / 1.5 | 3.8 / 3.4 | 9.4 / 9.7 | 3.4 | 7.4 |
| white noise, sigma 1 | 7.4 | 9.0 / 6.0 | 4.7 / 1.6 | 6.0 / 3.8 | 16.5 / 10.7 | 5.4 | 12.1 |
| white noise, sigma 3 | 9.8 | 16.3 / 12.0 | 8.7 / 2.6 | 10.8 / 7.3 | 28.1 / 20.5 | 9.7 | 22.8 |
| white noise, sigma 10 | 9.6 | 31.0 / - | 19.3 / 15.2 | 22.8 / 49.1 | 53.1 / 98.1 | 21.1 | 47.2 |
| AV1 grain, sigma 2 | 8.6 | 11.5 / 7.3 | 5.8 / 1.9 | 7.3 / 4.9 | 19.9 / 14.1 | 6.6 | 15.3 |
| AV1 grain, sigma 4 | 10.3 | 17.1 / 11.7 | 8.6 / 2.5 | 10.8 / 6.9 | 28.4 / 19.1 | 9.8 | 22.8 |

Public clip of 32 frames, 18 of them behind a scene cut; the middle one of the passes over it in
9 s. On the RTX 50 series the driver slows down once for 2 to 3 s some 6 s after the start, with
noise or without; the mean of such a run is up to 25% higher. The Radeon shares its power with
a busy CPU, so its numbers are good to about 10%.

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
- `pel` 1 and 4, other `sharp` and `rfilter` values, other overlaps. Only half overlap
  has the four-blocks-per-cell structure.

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
