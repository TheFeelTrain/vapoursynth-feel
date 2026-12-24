# Hysteresis

Combines a strict and a loose mask of the same clip: it keeps every area of the loose one that the strict one touches. That gives whole lines without the noise.

Vulkan version of [vapoursynth-hysteresis](https://github.com/sgt0/vapoursynth-hysteresis) by sgt.

```python
core.vsfeel.Hysteresis(clip clipa,  # strict mask, which says what to keep
    clip    clipb[,                 # loose mask, whose areas are kept
    int[]   planes])                # planes to process; default: all; the others come from clipa
```

- It also takes integer clips with 8 to 15 bits. Both masks need the same format, size, and length.
- Every pixel above 0 belongs to a mask. Pixels that touch at a side or a corner are connected.
- The result is black and white.
- Each plane is processed by itself. The original remembers what it has seen in earlier planes, and can remove areas from later ones by mistake.

## Examples

```python
edges = core.std.Prewitt(core.std.ShufflePlanes(clip, 0, vs.GRAY))
strict = core.std.Binarize(edges, 20000)
loose = core.std.Binarize(edges, 6000)
mask = core.vsfeel.Hysteresis(strict, loose)
```
