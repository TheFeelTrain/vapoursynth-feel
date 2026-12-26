# Unsharpen

Vulkan version of `unsharpen` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the blur of [GaussBlur](gaussblur.md).

Sharpens video by adding back the difference between the clip and a blurred copy (unsharp masking). Also sharpens noise and grain, and high strength can add halos.

```python
core.vsfeel.Unsharpen(
    clip clip[,
    float[] strength=1.0,
    float[] sigma=1.5,
    clip blur,
    int[] planes]
)
```

## Parameters

`strength` and `sigma` take one value for all planes or one per plane.

- ### `strength`
    (float[], default: 1.0): How strong the sharpening is. `0` leaves the plane unchanged, and negative values blur instead.
- ### `sigma`
    (float[], default: 1.5, range: >= 0): Blur width in pixels for the internal blur. Higher values sharpen larger features.
- ### `blur`
    (clip, optional): Custom blurred clip to use instead of `sigma`. Must match `clip` in format, dimensions, and frame count.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

Also accepts 8- to 15-bit integer clips.

Works on whole frames and ignores `_FieldBased`. Separate interlaced video into fields before calling this filter. vs-jetpack's `unsharpen` blurs each field of an interlaced frame separately.

## Examples

```python
# Luma only
sharpened = core.vsfeel.Unsharpen(clip, strength=0.6, sigma=1, planes=0)
```

## Instead of vs-jetpack's unsharpen

```python title="vs-jetpack"
from vsrgtools import unsharpen

sharpened = unsharpen(clip, strength=0.5)
```

```python title="vsfeel"
from vsrgtools import gauss_blur

sharpened = core.vsfeel.Unsharpen(clip, strength=0.5)

# Slower, but an exact match: with the original blur
sharpened = core.vsfeel.Unsharpen(clip, strength=0.5, blur=gauss_blur(clip, 1.5))
```

With the built-in blur, interior 16-bit pixels differ by at most about 140 (out of 65535), and more along the outermost rows and columns.
