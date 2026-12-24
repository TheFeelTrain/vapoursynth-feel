# Hysteresis — notes

**Shipped.** `core.vsfeel.Hysteresis(clipa, clipb, planes)` is `Hysteresis` of
vapoursynth-hysteresis 1.3 in one submission of three passes, for 8 to 16-bit integer, f16
or f32. Every plane is what the reference makes of it alone. HQDering uses the same code.

| GPU µs per frame, 1080p, one at a time | edges of HQDering, u16 | line masks, u8 | descale masks, u16 | the same, f32 |
|---|---:|---:|---:|---:|
| Radeon 8060S (RADV) | 67 | 49 | 60 | 105 |
| RTX 2080 Ti (595) | 37 | 29 | 32 | 47 |
| RTX 3060 (580) | 44 | 33 | 36 | 55 |

## Implementation

`src/filters/hysteresis/pieces.glsl` has the method in its header, for any kernel.
`hysteresis.comp` adds the loads and stores.

- **It joins pieces instead of growing them.** MARK joins the runs of marks within a tile in
  shared memory, JOIN joins them across the tiles' borders, and WRITE looks up which of them
  hang together with a seed. It is the same three passes for every picture.
- **Every search ends.** A run points to one with a smaller number or to itself, the
  only writes are `atomicMin`, and 0 is the seed. So a path gets strictly smaller. `FAR`
  is only there because a loop has to have a limit. While others join, a lane reads with
  relaxed atomic loads: an older pointer only makes its path longer.
- **One join per contact line.** Marks beside each other are joined in their tile or across
  its border anyway, so of a line of marks with marks straight above only the leftmost joins.
- **Samples are read as whole numbers of their size.** `v - 1 < LAST` is "above 0" for all
  formats: negative floats and NaN have larger numbers, and tiny floats stay what they are,
  which a GPU may take as 0 otherwise. So f16 needs no kernel of its own.

What the reference does and the kernel copies:

- A mark in `clipa` counts only if `clipb` has one there too.
- Integers above the peak are marks too, and every kept mark becomes the peak.
- A shorter `clipb` repeats its last frame.

What differs on purpose:

- **Each plane by itself.** The reference keeps its list of visited samples for all planes, so
  a later plane loses what an earlier one had at the same place.
  `core.hysteresis.Hysteresis(white, white)` of three white planes returns one white plane
  and two black ones.
- It takes f16, and `planes` that the clip does not have are an error.

### Tests

`tests/test_hysteresis.py` compares with the reference, sample for sample. Its pictures have
lines one sample wide with gaps of one, each a single piece through all tiles, random dots
around the density at which they begin to hang together, and what the three functions of
vs-jetpack that use the filter give it.

## Performance

- **Reading the masks is most of it**: 51 of 67 µs on the Radeon. So MARK reads `clipa` only in
  columns that have marks in `clipb`. That saves 11 to 20 of 63 µs there, 9 to 11 of 38 on the
  RTX 3060 and little on the RTX 2080 Ti.
- **One join per contact line halves JOIN** in solid masks: 8.9 to 5.4 µs on the Radeon, 10.2 to
  5.7 on the RTX 3060, 12.0 to 5.9 on the RTX 2080 Ti.
- **The worst pictures are lines one sample wide in rows**, with 16 runs in every word. They take
  1.6 to 2.1 ms at 2160p on these cards and up to 8 ms at 8K, solid white 0.3 to 0.4 and 0.8
  to 1.6.
- **Paths stay short in practice.** If all joins happened at the same moment, they would grow
  with the frame, to 512 steps at 1080p for lines in columns (simulated). On the cards the time
  per sample is the same from 1080p to 8K, as most joins find finished ones.
- **With frames in VRAM the host decides** on the NVIDIA cards: `std.Invert` is not faster.

## Historical

- **2026-12-24 — first version**, taken out of HQDering, which is as fast as before.

## Open work

- The scratch takes 2.25 bytes per sample and frame in flight, as every word has room for 16
  runs. Few pictures need them.

## Do not retry

- **Rounds**, each tile growing its marks until nothing changes: simulated on
  the CPU only. Footage needs up to 26 rounds, and a spiral visits a tile up to 334 times,
  so it needs a second method behind a limit.

## Debug env vars

None of its own.
