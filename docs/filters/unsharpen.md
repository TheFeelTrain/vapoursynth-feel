# Unsharpen

Sharpens by adding back what a blur takes away. Noise and grain get sharper too, and a high strength gives halos.

Vulkan version of `unsharpen` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the blur of [GaussBlur](gaussblur.md).

```python
core.vsfeel.Unsharpen(clip clip[,
    float[] strength=1.0,           # how much to add; 0 = nothing, negative values blur instead
    float[] sigma=1.5,              # size of the blur; higher values sharpen larger structures
    clip    blur,                   # your own blurred clip instead of sigma
    int[]   planes])                # planes to process; default: all
```

- It also takes integer clips with 8 to 15 bits.
- `strength` and `sigma` take one value for all planes or one per plane.
- `blur` needs the format, size, and length of `clip`.

## Examples

```python
# Luma only
sharpened = core.vsfeel.Unsharpen(clip, strength=0.6, sigma=1, planes=0)
```

## Instead of vs-jetpack's unsharpen

```python
from vsrgtools import gauss_blur

# Nearly the same, but faster
# vsrgtools.unsharpen(clip, strength=0.5)
sharpened = core.vsfeel.Unsharpen(clip, strength=0.5)

# The same, with the original's blur
# vsrgtools.unsharpen(clip, strength=0.5)
sharpened = core.vsfeel.Unsharpen(clip, strength=0.5, blur=gauss_blur(clip, 1.5))
```

With its own blur, a 16-bit pixel inside the frame differs by about 140 of 65535 at most, and more on the outermost rows and columns.
