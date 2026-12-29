# AWarp

Vulkan version of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu, based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater. Original Avisynth version by SEt.

Pulls pixels toward bright areas of a mask (a grayscale image marking edges). Given a blurred edge mask, this thins and sharpens soft lines without adding halos. Use [AWarpSharp](awarpsharp.md) to build the edge mask automatically.

```python
core.vsfeel.AWarp(
    clip clip,
    clip mask[,
    int[] depth_h=3,
    int[] depth_v=depth_h,
    bool mask_first_plane,
    int[] planes]
)
```

## Parameters

- ### `mask`
    (clip): Edge mask guiding the warp. Must match `clip` in format, dimensions, and frame count, or `clip` can be 4x the width and height of `mask` for higher precision. The output matches `mask`'s size. Upscale that 4x clip with `src_left=0.375` and `src_top=0.375`, or the output shifts. With a 4x clip, `planes` must include every plane.
- ### `depth_h`, `depth_v`
    (int[], defaults: 3, `depth_h`, range: -128..127): Horizontal and vertical warp strength. Higher positive values pull lines thinner, and negative values blur. Accepts one value per plane, or one value for luma (brightness) with subsampled chroma (color) halved in each subsampled direction.
- ### `mask_first_plane`
    (bool, default: `True` for YUV): Set to `True` to use the mask's luma plane for all planes. Ignored on 4:4:4 clips, where each plane uses the matching plane of `mask`.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).

Also accepts 8- to 15-bit integer clips. Integer clips match the original output exactly, and float clips differ only by rounding.

## Examples

```python
mask = core.std.BoxBlur(core.std.Prewitt(clip), hradius=2, vradius=2)
warped = core.vsfeel.AWarp(clip, mask, depth_h=8)
```
