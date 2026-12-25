# Box

Vulkan version of [resize2](https://github.com/Jaded-Encoding-Thaumaturgy/vapoursynth-resize2)'s Box by Jaded Encoding Thaumaturgy.

Resizes a clip with a [box kernel](https://en.wikipedia.org/wiki/Image_scaling#Box_sampling), averaging all source pixels covered by each output pixel. Downscaling with it avoids ringing and added sharpening.

```python
core.vsfeel.Box(
    clip clip[,
    int width,
    int height]
)
```

## Parameters

- ### `width`, `height`
    (int, default: input size): Output dimensions in pixels.

When upscaling, Box uses nearest-neighbor sampling (repeating the closest pixel).

## Examples

```python
half = core.vsfeel.Box(clip, clip.width // 2, clip.height // 2)
```
