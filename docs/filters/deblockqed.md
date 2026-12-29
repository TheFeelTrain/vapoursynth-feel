# DeblockQED

Vulkan version of [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, as used in vs-jetpack's `deblock_qed`. Original Avisynth version by Manao and Fizick.

Reduces visible 8x8 [blocking artifacts](https://en.wikipedia.org/wiki/Deblocking_filter) in heavily compressed video while keeping real edges intact. For a single pass of the same filter, without the extra care for detail inside the blocks, use [Deblock](deblock.md).

```python
core.vsfeel.DeblockQED(
    clip clip[,
    int[] quant=[24, 26],
    int[] alpha=[1, 1],
    int[] beta=[2, 2],
    int chroma_mode=0,
    bool interlaced=False,
    int[] planes]
)
```

## Parameters

`quant`, `alpha`, and `beta` each take `[border, interior]` for block borders and interiors, not per plane. A single value sets only the border.

- ### `quant`
    (int[], default: `[24, 26]`, range: 0..60): Overall deblocking strength. Higher values smooth stronger blocking (for example, `[30, 32]`).
- ### `alpha`
    (int[], default: `[1, 1]`): Offset added to `quant` for the largest step that gets smoothed and the largest change allowed. Can be negative. `quant + alpha` is clamped to `0..60`, and values below `16` do nothing.
- ### `beta`
    (int[], default: `[2, 2]`): Offset added to `quant` for how flat both sides of a border must be before deblocking runs. Can be negative. `quant + beta` is clamped to `0..60`, and values below `16` do nothing.
- ### `chroma_mode`
    (int, default: 0): How chroma (color) planes are deblocked:

    - `0`: Match luma (brightness).
    - `1`: Plain deblocking using border settings.
    - `2`: Plain deblocking using interior settings.

- ### `interlaced`
    (bool, default: `False`): Set to `True` for interlaced video that is already separated into fields.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).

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
