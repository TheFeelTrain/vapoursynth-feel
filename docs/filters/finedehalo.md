# FineDehalo

Vulkan version of `fine_dehalo` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Removes halos around lines by running [DehaloAlpha](dehaloalpha.md) only inside a narrow band next to detected lines, leaving both the lines and the rest of the frame untouched.

```python
core.vsfeel.FineDehalo(
    clip clip[,
    float[] blur=1.4,
    float[] lowsens=50,
    float[] highsens=50,
    float ss=1.5,
    float[] darkstr=0,
    float[] brightstr=1,
    int rx=2,
    int ry=rx,
    float[] thmi=80,
    float[] thma=128,
    float[] thlimi=50,
    float[] thlima=100,
    bool[] exclude=True,
    int pre_ss=1,
    int[] planes=0,
    clip edgemask,
    clip dehaloed,
    bool show_mask=False]
)
```

## Parameters

Parameters with `[]` (except `planes`) take one value for all planes or one per plane.

**Coming from vs-jetpack:** there, a tuple such as `blur=(2.0, 1.4)` or `brightstr=(0.85, 0.25)` runs one pass per value. Here, the same tuple means one value per plane, and the filter runs once, without an error. Run the passes with [DehaloAlpha](dehaloalpha.md) and give the result to `dehaloed`, as shown [below](#instead-of-vs-jetpacks-fine_dehalo).

- ### `blur`, `lowsens`, `highsens`
    (float[], defaults: 1.4, 50, 50): Halo width and detail protection, passed to [DehaloAlpha](dehaloalpha.md).
- ### `ss`
    (float, default: 1.5, range: 1..4): Internal upscaling factor, passed to [DehaloAlpha](dehaloalpha.md). `1` runs faster.
- ### `darkstr`, `brightstr`
    (float[], defaults: 0, 1): Strength of dark and bright halo removal, passed to [DehaloAlpha](dehaloalpha.md). By default, only bright halos are removed.
- ### `rx`, `ry`
    (int, defaults: 2, `rx`, range: 0..6): Horizontal and vertical width in pixels of the halo band around detected lines.
- ### `thmi`, `thma`
    (float[], defaults: 80, 128, range: 0..255 on integer clips): Lower and upper edge thresholds for finding lines. Below `thmi` is not a line, above `thma` is a line, and values in between fade smoothly. Integer clips clamp values above 255 to the peak, and float clips use them as given.
- ### `thlimi`, `thlima`
    (float[], defaults: 50, 100, range: 0..255 on integer clips): Lower and upper thresholds for the mask that excludes closely packed lines. Integer clips clamp values above 255 to the peak, and float clips use them as given.
- ### `exclude`
    (bool[], default: `True`): Set to `True` to skip areas with closely packed lines, such as text.
- ### `pre_ss`
    (int, default: 1, values: 1, 2, or 4): Upscale with [NNEDI3](nnedi3.md) before dehaloing for cleaner results. `2` is about 3.6x as slow, and `4` is much slower. Cannot be used with `edgemask` or `dehaloed`.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma, the brightness plane, only). In vs-jetpack, `planes=None` processes all planes. Here, it is the same as leaving `planes` out, so pass `planes=[0, 1, 2]`.
- ### `edgemask`
    (clip, optional): Custom edge mask (a clip marking lines). By default, built with Robinson3. Must match `clip` in format, dimensions, and frame count (may be gray when processing luma only).
- ### `dehaloed`
    (clip, optional): Custom dehaloed clip to apply inside the halo band instead of running DehaloAlpha. Same format rules as `edgemask`.
- ### `show_mask`
    (bool, default: `False`): Set to `True` to output the halo mask instead of the filtered clip, useful when tuning `rx` and `thmi`/`thma`.

Accepts gray and YUV clips.

## Examples

```python
# Inspect the halo mask
mask = core.vsfeel.FineDehalo(clip, rx=3, show_mask=True)

dehaloed = core.vsfeel.FineDehalo(clip, rx=3, blur=2)
```

## Instead of vs-jetpack's fine_dehalo

```python title="vs-jetpack"
from vsdehalo import fine_dehalo
from vsmasktools import Kirsch

dehaloed = fine_dehalo(clip, pre_ss=2)

# Another edge mask
dehaloed = fine_dehalo(clip, edgemask=Kirsch)

# Two passes
dehaloed = fine_dehalo(clip, (2.0, 1.4), brightstr=(0.85, 0.25))

# Two passes and contra-sharpening
dehaloed = fine_dehalo(clip, blur=(1.2, 1.8), contra=0.5)
```

```python title="vsfeel"
from vsmasktools import Kirsch

dehaloed = core.vsfeel.FineDehalo(clip, pre_ss=2)

# Another edge mask
dehaloed = core.vsfeel.FineDehalo(clip, edgemask=Kirsch().edgemask(clip))

# Two passes
rounds = core.vsfeel.DehaloAlpha(clip, blur=2.0, brightstr=0.85)
rounds = core.vsfeel.DehaloAlpha(rounds, blur=1.4, brightstr=0.25)
dehaloed = core.vsfeel.FineDehalo(clip, dehaloed=rounds)

# Two passes and contra-sharpening
rounds = core.vsfeel.DehaloAlpha(clip, blur=1.2)
rounds = core.vsfeel.DehaloAlpha(rounds, blur=1.8)
rounds = core.vsfeel.ContraDehalo(rounds, clip, 0.5)
dehaloed = core.vsfeel.FineDehalo(clip, dehaloed=rounds)
```

In 16-bit integer clips, a few pixels differ, by up to 5 (out of 65535) with `pre_ss`. Float clips differ only by rounding. `show_mask` replaces `attach_masks`, and `edgeproc` is omitted because it does nothing in vs-jetpack 3.0.
