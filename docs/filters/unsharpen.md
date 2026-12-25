# Unsharpen

Vulkan version of `unsharpen` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the blur of [GaussBlur](gaussblur.md).

Sharpens a clip by adding back detail removed by a blur (unsharp masking). Also sharpens noise and grain, and high strength can introduce halos.

```python
core.vsfeel.Unsharpen(clip clip[,
    float[] strength=1.0,           # sharpening strength; 0 = off; negative blurs
    float[] sigma=1.5,              # blur sigma; higher sharpens larger features
    clip    blur,                   # custom blurred clip instead of sigma
    int[]   planes])                # planes to process; default: all
```

- Also accepts 8- to 15-bit integer clips.
- `strength` and `sigma` accept one value for all planes or one per plane.
- `blur` must match the format, dimensions, and frame count of `clip`.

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
