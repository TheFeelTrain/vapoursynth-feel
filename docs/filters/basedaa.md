# BasedAA

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, using [NNEDI3](nnedi3.md) as the upscaler.

Smooths [aliasing](https://en.wikipedia.org/wiki/Jaggies) (jagged, stair-stepped lines) on edges while leaving the rest of the frame untouched. By default it doubles the frame size, antialiases the edges with [EEDI3](eedi3.md), and scales back down. With `supersampler=False` it skips the upscale and antialiases at the input size, as in `based_aa` and `feel_aa`.

BasedAA is a single filter that upscales with NNEDI3 by default, needs no vs-jetpack, and is faster than [`vsfeel.feel_aa`](../functions/feel_aa.md). That Python function chains several filters so you can swap steps, such as upscaling with ArtCNN (`based_aa`'s default). Use it as well for `based_aa`'s `rfactor`, `pscale`, `downscaler`, `prefilter`, and `antialiaser`, for another function as `postfilter`, and for EEDI3's `nrad`, `mdis`, `hp`, and `vcheck`.

```python
core.vsfeel.BasedAA(
    clip clip[,
    clip mask,
    int mask_thr=60,
    float alpha=0.125,
    float beta=0.25,
    float gamma=40,
    float[] vthresh=[12, 24, 4],
    bool postfilter=True,
    bool show_mask=False,
    bool supersampler=True]
)
```

## Parameters

- ### `mask`
    (clip, optional): Custom edge mask (a grayscale image where brighter pixels get more antialiasing). By default, one is built using `mask_thr`. Black (`0`) pixels skip the edge search, so a tighter mask runs faster. Must match `clip` in dimensions, frame count, bit depth, and integer/float type, and may be gray. For `based_aa`'s `mask=False` (antialias the whole frame), pass a white clip.
- ### `mask_thr`
    (int, default: 60, range: 0..255): Edge threshold for the built-in mask. Higher values restrict antialiasing to stronger edges, and lower values include fainter ones. Ignored when `mask` is given.
- ### `alpha`, `beta`, `gamma`
    (float, defaults: 0.125, 0.25, 40): Edge-connection weights passed to [EEDI3](eedi3.md).
- ### `vthresh`
    (float[], default: `[12, 24, 4]`): Sets `vthresh0`, `vthresh1`, and `vthresh2` in [EEDI3](eedi3.md).
- ### `postfilter`
    (bool, default: `True`): Limits the output with a bilateral filter to avoid over-smoothing. Set to `False` to keep the full EEDI3 effect.
- ### `show_mask`
    (bool, default: `False`): Set to `True` to show the built-in edge mask instead of the filtered clip, useful when tuning `mask_thr`. Ignored when `mask` is given.
- ### `supersampler`
    (bool, default: `True`): Set to `False` to skip the NNEDI3 upscale and antialias at the input size, matching `based_aa` and `feel_aa` with `supersampler=False`. The clip's width and height must then be even. Set to `True` (the default) to upscale by 2x first.

Accepts gray and YUV clips and processes luma (brightness) only. Separate interlaced clips into fields before calling this filter.

## Examples

```python
# Preview which edges get antialiased, then tune mask_thr
mask = core.vsfeel.BasedAA(clip, mask_thr=80, show_mask=True)

aa = core.vsfeel.BasedAA(clip, mask_thr=80)

# Antialias at the input size instead of upscaling
aa = core.vsfeel.BasedAA(clip, supersampler=False)
```

## Instead of vs-jetpack's based_aa

```python title="vs-jetpack"
from vsaa import NNEDI3, based_aa

aa = based_aa(clip, supersampler=NNEDI3(gpu=True))
aa = based_aa(clip, mask=False)
aa = based_aa(clip, supersampler=False)
```

```python title="vsfeel"
aa = core.vsfeel.BasedAA(clip)

# based_aa's mask=False, here for a 16-bit clip
white = core.std.BlankClip(clip, format=vs.GRAY16, color=65535, keep=True)
aa = core.vsfeel.BasedAA(clip, mask=white)

aa = core.vsfeel.BasedAA(clip, supersampler=False)
```

On two test clips, fewer than 1 in 10,000 pixels differed by more than one 8-bit step, and none by more than five.
