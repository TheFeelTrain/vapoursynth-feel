# Hysteresis

Vulkan version of [vapoursynth-hysteresis](https://github.com/sgt0/vapoursynth-hysteresis) by sgt.

Combines a strict mask and a loose mask of the same clip, keeping every connected region of the loose mask that touches the strict mask. Useful for building clean line masks without isolated noise.

```python
core.vsfeel.Hysteresis(clip clipa,  # strict mask selecting which regions to keep
    clip    clipb[,                 # loose mask supplying the full regions
    int[]   planes])                # planes to process; default: all; others copy clipa
```

- Also accepts 8- to 15-bit integer clips. Both masks must match in format, dimensions, and frame count.
- Any pixel above `0` belongs to a mask. Pixels touching at an edge or corner are connected.
- Output is binary (black and white).
- Each plane is processed independently. The original plugin carries state across planes and can drop regions from later planes by mistake.

## Examples

```python
edges = core.std.Prewitt(core.std.ShufflePlanes(clip, 0, vs.GRAY))
strict = core.std.Binarize(edges, 20000)
loose = core.std.Binarize(edges, 6000)
mask = core.vsfeel.Hysteresis(strict, loose)
```
