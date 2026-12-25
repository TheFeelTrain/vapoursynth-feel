# AWarpSharp

Vulkan version of `awarpsharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu. Based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater, original Avisynth version by SEt.

Thins and sharpens lines without halos by warping pixels toward detected edges.

```python
core.vsfeel.AWarpSharp(clip clip[,
    clip    mask,                   # custom edge mask; default: built from clip
    float   thresh=127.5,           # cap on the internal mask, 0..255; lower moves strong edges less; 0 = no cap
    int     blur=3,                 # mask blur passes, 0..30
    int[]   depth_h=3,              # horizontal warp strength, -128..127; negative values blur
    int[]   depth_v=depth_h,        # vertical warp strength, -128..127; negative values blur
    int     mask_first_plane,       # 1 = use luma edges for all planes; default: 1 for YUV
    int[]   planes])                # planes to process; default: all
```

- Also accepts 8- to 15-bit integer clips.
- `depth_h` and `depth_v` accept one value per plane. If only luma is given, chroma uses half of it in each subsampled direction: both in 4:2:0, only `depth_h` in 4:2:2.
- `thresh` uses an 8-bit scale (0 to 255) and applies only to the internal mask, not a supplied `mask`.
- `mask` must match the format, dimensions, and frame count of `clip`. Alternatively, `clip` can be 4x the width and height of `mask` for higher precision, producing output at the dimensions of `mask`.
- A supplied `mask` is also blurred by `blur` passes. If your mask is already blurred, set `blur=0`.
- On 4:4:4 clips without a `mask`, chroma is left unchanged by default apart from rounding, matching `awarpsharp`. Set `mask_first_plane=0` to detect edges on each plane independently.

## Examples

```python
# Stronger horizontal warp only
warped = core.vsfeel.AWarpSharp(clip, depth_h=8, depth_v=0)
```

## Instead of vs-jetpack's awarpsharp

```python title="vs-jetpack"
from vsmasktools import ASobel
from vsrgtools import awarpsharp

warped = awarpsharp(clip, thresh=100, depth_h=5)

# Another edge mask
warped = awarpsharp(clip, mask=ASobel)
```

```python title="vsfeel"
from vsmasktools import ASobel

warped = core.vsfeel.AWarpSharp(clip, thresh=100, depth_h=5)

# Another edge mask, here for 16-bit YUV or gray
mask = ASobel().edgemask(clip, clamp=(0, 32768), planes=0)
warped = core.vsfeel.AWarpSharp(clip, mask)
```

Integer clips match the original output exactly. Float clips differ only by rounding, except at `blur=1` with 32-bit float, where the outermost rows and columns differ.
