# Box

Resizes with a [box kernel](https://en.wikipedia.org/wiki/Image_scaling#Box_sampling): every pixel becomes the average of the pixels it covers. Shrinking with it gives no ringing and no sharpening.

Vulkan version of [resize2](https://github.com/Jaded-Encoding-Thaumaturgy/vapoursynth-resize2)'s Box by Jaded Encoding Thaumaturgy.

```python
core.vsfeel.Box(clip clip[,
    int     width,                  # default: width of the clip
    int     height])                # default: height of the clip
```

When enlarging, it repeats the nearest pixel.

## Examples

```python
half = core.vsfeel.Box(clip, clip.width // 2, clip.height // 2)
```
