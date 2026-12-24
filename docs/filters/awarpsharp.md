# AWarpSharp

Makes lines thinner and sharper without halos, by moving the picture towards them.

Vulkan version of `awarpsharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu. Based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater, original Avisynth version by SEt.

```python
core.vsfeel.AWarpSharp(clip clip[,
    clip    mask,                   # your own edge mask; default: made from the edges in clip
    float   thresh=127.5,           # limit for the filter's own mask; lower = strong edges move less; 0 = none
    int     blur=3,                 # how many times the mask is blurred, 0..30
    int[]   depth_h=3,              # how far to move sideways, -128..127; negative values blur instead
    int[]   depth_v=depth_h,        # the same up and down
    int     mask_first_plane,       # 1 = use the edges of luma for all planes; default: 1 for YUV
    int[]   planes])                # planes to process; default: all
```

- It also takes integer clips with 8 to 15 bits.
- `depth_h` and `depth_v` take one value per plane. If only luma gets one, it is halved for subsampled chroma.
- `thresh` is on the 8-bit scale, 0 to 255. It does not limit your own `mask`.
- `mask` needs the format, size, and length of `clip`. Alternatively, `clip` can be four times as wide and high as `mask`. That is more precise, and the result has the size of the mask.
- `mask` is blurred too. For a blur of your own, blur it yourself and set `blur=0`.
- In 4:4:4 chroma stays as it is by default, as in `awarpsharp`. `mask_first_plane=0` gives every plane its own edges.

## Examples

```python
# Stronger, and only sideways
warped = core.vsfeel.AWarpSharp(clip, depth_h=8, depth_v=0)
```

## Instead of vs-jetpack's awarpsharp

```python
from vsmasktools import ASobel

# vsrgtools.awarpsharp(clip, thresh=100, depth_h=5)
warped = core.vsfeel.AWarpSharp(clip, thresh=100, depth_h=5)

# For 16-bit YUV or gray
# vsrgtools.awarpsharp(clip, mask=ASobel)
warped = core.vsfeel.AWarpSharp(clip, ASobel().edgemask(clip, clamp=(0, 32768), planes=0))
```

Integer clips give the same output, float clips differ only by rounding. The exception is `blur=1` with 32-bit float, where the outermost rows and columns are different.
