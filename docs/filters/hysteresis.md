# Hysteresis

Vulkan version of [vapoursynth-hysteresis](https://github.com/sgt0/vapoursynth-hysteresis) by sgt.

Combines a strict mask and a loose mask (grayscale images marking edges), keeping every connected region of the loose mask that touches the strict mask. Useful for keeping full lines while dropping isolated noise.

```python
core.vsfeel.Hysteresis(
    clip clipa,
    clip clipb[,
    int[] planes]
)
```

## Parameters

- ### `clipa`
    (clip): Strict mask selecting which regions to keep.
- ### `clipb`
    (clip): Loose mask supplying the full connected regions.
- ### `planes`
    (int[], default: all): Which planes to process; skipped planes copy `clipa`.

Also accepts 8- to 15-bit integer clips. Both masks must match in format, dimensions, and frame count. Any pixel above `0` counts as part of a mask, pixels touching at an edge or corner are connected, and output is pure black and white. Each plane is processed independently (the original plugin carries state across planes and can drop regions from later planes by mistake).

## Examples

```python
# Thresholds for 16-bit integer clips
edges = core.std.Prewitt(core.std.ShufflePlanes(clip, 0, vs.GRAY))
strict = core.std.Binarize(edges, 20000)
loose = core.std.Binarize(edges, 6000)
mask = core.vsfeel.Hysteresis(strict, loose)
```
