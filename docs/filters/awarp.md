# AWarp

Warps pixels toward bright areas of a mask. With a blurred edge mask, this thins and sharpens lines without introducing halos. [AWarpSharp](awarpsharp.md) builds the edge mask automatically.

Vulkan version of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu, based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater. Original Avisynth version by SEt.

```python
core.vsfeel.AWarp(clip clip, clip mask[,
    int[]   depth_h=3,              # horizontal warp strength, -128..127; negative values blur
    int[]   depth_v=depth_h,        # vertical warp strength, -128..127; negative values blur
    int     mask_first_plane,       # 1 = use mask luma for all planes; default: 1 for YUV
    int[]   planes])                # planes to process; default: all
```

- Also accepts 8- to 15-bit integer clips.
- `depth_h` and `depth_v` accept one value per plane. If only luma is given, chroma uses half of it in each subsampled direction: both in 4:2:0, only `depth_h` in 4:2:2.
- `mask` must match the format, dimensions, and frame count of `clip`. Alternatively, `clip` can be 4x the width and height of `mask` for higher precision, producing output at the dimensions of `mask`.
- On 4:4:4 clips, each plane uses its own plane of `mask`, whatever `mask_first_plane` is.

Integer clips match the original output exactly. Float clips differ only by rounding.

## Examples

```python
mask = core.std.BoxBlur(core.std.Prewitt(clip), hradius=2, vradius=2)
warped = core.vsfeel.AWarp(clip, mask, depth_h=8)
```
