# AWarpSharp

Vulkan version of `awarpsharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu. Based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater, original Avisynth version by SEt.

Thins and sharpens soft lines without halos by finding edges and warping pixels toward them.

```python
core.vsfeel.AWarpSharp(
    clip clip[,
    clip mask,
    float thresh=127.5,
    int blur=3,
    int[] depth_h=3,
    int[] depth_v=depth_h,
    int mask_first_plane,
    int[] planes]
)
```

## Parameters

- ### `mask`
    (clip, optional): Custom edge mask (a clip marking edges); by default, one is built from `clip`. Must match `clip` in format, dimensions, and frame count, or `clip` can be 4x the width and height of `mask` for higher precision (output matches `mask`'s size).
- ### `thresh`
    (float, default: 127.5, range: >= 0): Caps how bright the internal edge mask can get, on an 8-bit scale. Lower values move strong edges less; `0` removes the cap. Ignored when you pass `mask`.
- ### `blur`
    (int, default: 3, range: 0..30): How many times to blur the edge mask before warping. Applies to a custom `mask` too, so set `0` if yours is already blurred.
- ### `depth_h`, `depth_v`
    (int[], defaults: 3, `depth_h`, range: -128..127): Horizontal and vertical warp strength. Higher positive values thin lines more; negative values blur. Accepts one value per plane, or one value for luma (brightness) with subsampled chroma (color) halved in each subsampled direction.
- ### `mask_first_plane`
    (int, default: 1 for YUV): Set to `1` to use luma edges for all planes. On 4:4:4 clips without a `mask`, chroma stays unchanged apart from rounding; set `0` to detect edges on each plane.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).

Also accepts 8- to 15-bit integer clips.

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
