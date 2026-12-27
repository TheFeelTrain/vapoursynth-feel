# DehaloAlpha

Vulkan version of `dehalo_alpha` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Removes bright or dark sharpening halos around lines and edges. It works on the whole frame. [FineDehalo](finedehalo.md) runs it only right next to lines and leaves the rest untouched.

```python
core.vsfeel.DehaloAlpha(
    clip clip[,
    float[] blur=1.4,
    float[] lowsens=50,
    float[] highsens=50,
    float ss=1.5,
    float[] darkstr=0,
    float[] brightstr=1,
    int[] planes=0,
    clip blurred]
)
```

## Parameters

Parameters with `[]` (except `planes`) take one value for all planes or one per plane.

**Coming from vs-jetpack:** there, a tuple such as `blur=(1.2, 1.8)` or `brightstr=(0.9, 0.5)` runs one pass per value. Here, the same tuple means one value per plane, and the filter runs once, without an error. Call it once per pass instead, as shown [below](#instead-of-vs-jetpacks-dehalo_alpha).

- ### `blur`
    (float[], default: 1.4, range: > 0 and <= 7): Blur width in pixels used to isolate halos. Raise it for wider halos.
- ### `lowsens`, `highsens`
    (float[], defaults: 50, 50, range: 0..100): Balance between halo removal and detail protection. Higher `lowsens` removes more halos, and higher `highsens` keeps more detail. Set both to `-1` to turn off detail protection.
- ### `ss`
    (float, default: 1.5, range: 1..4): Upscaling factor used internally to keep lines smooth. `1` turns it off and is about twice as fast, while `2` is about 1.5x as slow.
- ### `darkstr`, `brightstr`
    (float[], defaults: 0, 1, normally 0..1): Strength of dark and bright halo removal (`1` is full strength). By default, only bright halos are removed.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma, the brightness plane, only). For RGB clips, pass `[0, 1, 2]`. In vs-jetpack, `planes=None` processes all planes. Here, it is the same as leaving `planes` out, so pass `planes=[0, 1, 2]`.
- ### `blurred`
    (clip, optional): Custom blurred clip to use instead of the built-in blur. Must match `clip` in format, dimensions, and frame count (may be gray when processing luma only).

## Examples

```python
# Remove dark halos as well
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=2, darkstr=0.8)
```

## Instead of vs-jetpack's dehalo_alpha

```python title="vs-jetpack"
from vsdehalo import dehalo_alpha

dehaloed = dehalo_alpha(clip, blur=1.8)

# Two passes
dehaloed = dehalo_alpha(clip, blur=(1.2, 1.8), brightstr=(0.9, 0.5))
```

```python title="vsfeel"
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.8)

# Two passes
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.2, brightstr=0.9)
dehaloed = core.vsfeel.DehaloAlpha(dehaloed, blur=1.8, brightstr=0.5)
```

In 16-bit integer clips, a few pixels in 10,000 can differ by 1 (out of 65535), and rarely by 2. Float clips differ only by rounding.
