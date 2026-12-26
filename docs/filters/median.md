# Median

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s Median by adworacz.

Replaces each pixel with the [median](https://en.wikipedia.org/wiki/Median_filter) of the box around it: the value in the middle once all of them are sorted. That removes single odd pixels and thin lines, but keeps edges sharp.

```python
core.vsfeel.Median(
    clip clip[,
    int[] radius=1,
    int[] planes]
)
```

## Parameters

- ### `radius`
    (int[], default: 1, range: 0..3): Size of the box: `1` is 3x3, `2` is 5x5, and `3` is 7x7. Higher values remove larger spots and more detail, and `0` skips a plane. Takes one value per plane, and the last one also counts for the planes after it.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

Also accepts 8- to 15-bit integer clips. Beyond the edges of the picture, it is mirrored.

## Examples

```python
# Remove spots on chroma only
cleaned = core.vsfeel.Median(clip, radius=2, planes=[1, 2])
```

## Instead of zsmooth

```python title="zsmooth"
cleaned = core.zsmooth.Median(clip, radius=3)
```

```python title="vsfeel"
cleaned = core.vsfeel.Median(clip, radius=3)
```

## `radius=1` and `std.Median`

VapourSynth's own `core.std.Median` runs on the GPU, too, and gives the same result as `radius=1` everywhere but in the outermost row or column of pixels on each side. There this filter mirrors the picture like zsmooth. If you only need a 3x3 median, there is no need to switch.
