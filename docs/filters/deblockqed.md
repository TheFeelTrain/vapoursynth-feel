# DeblockQED

Vulkan version of [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, as used in vs-jetpack's `deblock_qed`. Original Avisynth version by Manao and Fizick.

Reduces visible 8x8 [blocking artifacts](https://en.wikipedia.org/wiki/Deblocking_filter) in heavily compressed video while preserving stronger edges that belong to the image.

```python
core.vsfeel.DeblockQED(clip clip[,
    int[]   quant=[24, 26],         # deblocking strength for block borders and interiors, 0..60
    int[]   alpha=[1, 1],           # offset added to quant for max smoothed step and max change
    int[]   beta=[2, 2],            # offset added to quant for how flat both sides of a border must be
    int     chroma_mode=0,          # chroma handling: 0 = match luma; 1 or 2 = plain deblocking
    int     interlaced=0,           # 1 = treat each frame as a single field
    int[]   planes])                # planes to process; default: all
```

- `quant`, `alpha`, and `beta` each take `[border, interior]`, not per-plane values. A single value sets only the border.
- `chroma_mode=1` deblocks chroma using the border settings. `chroma_mode=2` uses the interior settings.
- `alpha` and `beta` can be negative. The sums `quant + alpha` and `quant + beta` are limited to 0..60, and no deblocking occurs where either is below 16.

## Examples

```python
# Stronger deblocking
deblocked = core.vsfeel.DeblockQED(clip, quant=[30, 32])
```

## Instead of vs-jetpack's deblock_qed

```python title="vs-jetpack"
from vsdenoise import deblock_qed

deblocked = deblock_qed(clip, quant=(24, 26))
```

```python title="vsfeel"
deblocked = core.vsfeel.DeblockQED(clip, quant=[24, 26])
```
