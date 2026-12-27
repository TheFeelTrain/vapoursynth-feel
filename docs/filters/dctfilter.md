# DCTFilter

Vulkan version of [VapourSynth-DCTFilter](https://github.com/HolyWu/VapourSynth-DCTFilter) by HolyWu.

Weakens or removes chosen frequencies in every 8x8 block, using the same [transform](https://en.wikipedia.org/wiki/Discrete_cosine_transform) as JPEG and most video formats. Low frequencies are the broad shapes, high frequencies the fine detail and noise.

```python
core.vsfeel.DCTFilter(
    clip clip,
    float[] factors[,
    int[] planes]
)
```

## Parameters

- ### `factors`
    (float[], 8 values, range: 0..1): How much of each frequency to keep, from the lowest to the highest. `1` keeps a frequency unchanged, lower values weaken it, and `0` removes it. The first value is the average brightness of a block, so keep it at `1`, or the output gets darker and its colors shift.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).

Every frequency in a block has a horizontal and a vertical part and is multiplied by the factors of both. If the width or height is not a multiple of 8, the last column or row is repeated to fill the block.

Also accepts 8- to 15-bit integer clips.

## Examples

```python
# Remove the finest detail and noise
softened = core.vsfeel.DCTFilter(clip, factors=[1, 1, 1, 1, 1, 0.5, 0.2, 0])
```

## Instead of VapourSynth-DCTFilter or zsmooth

```python title="VapourSynth-DCTFilter"
filtered = core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])
```

```python title="zsmooth"
filtered = core.zsmooth.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])
```

```python title="vsfeel"
filtered = core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])
```

The output matches VapourSynth-DCTFilter within rounding, differing by at most 1 in integer clips. zsmooth's output also differs in blocks cut off by the right or bottom edge, because it fills them with a mirror image instead of repeating the last column or row.

vs-jetpack's `deblock_qed` calls `core.zsmooth.DCTFilter`. To replace all of `deblock_qed`, use [DeblockQED](deblockqed.md).
