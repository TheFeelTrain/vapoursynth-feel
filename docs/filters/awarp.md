# AWarp

Moves the picture towards the bright parts of a mask. With a blurred edge mask, lines get thinner and sharper without halos. [AWarpSharp](awarpsharp.md) makes the mask itself.

Vulkan version of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu, based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater. Original Avisynth version by SEt.

```python
core.vsfeel.AWarp(clip clip, clip mask[,
    int[]   depth_h=3,              # how far to move sideways, -128..127; negative values blur instead
    int[]   depth_v=depth_h,        # the same up and down
    int     mask_first_plane,       # 1 = use the luma of the mask for all planes; default: 1 for YUV
    int[]   planes])                # planes to process; default: all
```

- It also takes integer clips with 8 to 15 bits.
- `depth_h` and `depth_v` take one value per plane. If only luma gets one, it is halved for subsampled chroma.
- `mask` needs the format, size, and length of `clip`. Alternatively, `clip` can be four times as wide and high as `mask`. That is more precise, and the result has the size of the mask.
- In 4:4:4 every plane uses its own plane of the mask.

Integer clips give the same output as the original, float clips differ only by rounding.

## Examples

```python
mask = core.std.BoxBlur(core.std.Prewitt(clip), hradius=2, vradius=2)
warped = core.vsfeel.AWarp(clip, mask, depth_h=8)
```
