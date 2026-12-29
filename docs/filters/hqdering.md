# HQDering

Vulkan version of `hq_dering` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by mawen1250.

Removes ringing artifacts right next to lines while leaving the lines themselves and the rest of the frame untouched.

```python
core.vsfeel.HQDering(
    clip clip[,
    clip smooth,
    clip ringmask,
    int mrad=1,
    int msmooth=1,
    int minp=1,
    float mthr=60,
    bool incedge=False,
    float contra=1.4,
    int[] drrep=24,
    clip ref,
    float[] dark_thr=12,
    float[] bright_thr=dark_thr/4,
    float[] elast=2,
    int[] planes=0]
)
```

## Parameters

`drrep`, `dark_thr`, `bright_thr`, and `elast` take one value for all planes or one per plane.

- ### `smooth`
    (clip, optional): Custom smoothed clip blended in around lines. By default, a light blur and median of `clip`. Must match `clip` in format, dimensions, and frame count (may be gray when processing luma, the brightness plane, only).
- ### `ringmask`
    (clip, optional): Custom mask (a grayscale image marking where to smooth). By default, built around detected lines with the five settings below. May always be gray.
- ### `mrad`
    (int, default: 1, range: 0..14): How far outward from lines the ringing mask reaches, in pixels.
- ### `msmooth`
    (int, default: 1, range: 1..7): Softness of the ringing mask edges (`mrad + msmooth` must be at most `15`).
- ### `minp`
    (int, default: 1, range: 0..16): How far inward into lines the mask reaches, in pixels.
- ### `mthr`
    (float, default: 60): Edge threshold for line detection, on an 8-bit scale. Lower values catch fainter lines, but too low mistakes strong ringing for a line and leaves it.
- ### `incedge`
    (bool, default: `False`): Set to `True` to smooth the lines themselves along with the area beside them.
- ### `contra`
    (float, default: 1.4): Strength of sharpening applied to `smooth` to recover lost crispness. `0` turns it off.
- ### `drrep`
    (int[], default: 24, range: 0..24 or 26..28): [Repair](repair.md) mode used to restore detail. `0` turns it off. Recommended modes are `24`, `23`, `13`, `12`, and `1`.
- ### `ref`
    (clip, optional): Reference clip used for `dark_thr` and `bright_thr`. Defaults to `clip`. Same format rules as `smooth`.
- ### `dark_thr`, `bright_thr`
    (float[], defaults: 12, `dark_thr / 4`, range: 0..255): Maximum darkening and brightening allowed per pixel, on an 8-bit scale.
- ### `elast`
    (float[], default: 2, range: >= 0): Smoothly fades out changes above `dark_thr` and `bright_thr`, undoing them completely once a change reaches this multiple of the limit.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma only).

Also accepts 8- to 15-bit integer clips.

## Examples

```python
# Stronger deringing with a custom smoothed clip
smooth = core.vsfeel.DFTTest(clip, sigma=16, tbsize=1)
deringed = core.vsfeel.HQDering(clip, smooth=smooth, mrad=2)
```

## Instead of vs-jetpack's hq_dering

```python title="vs-jetpack"
from vsdehalo import hq_dering
from vsdenoise import Prefilter

deringed = hq_dering(clip, mthr=40)

# Another smoothed clip
deringed = hq_dering(clip, Prefilter.GAUSS)
```

```python title="vsfeel"
from vsdenoise import Prefilter

deringed = core.vsfeel.HQDering(clip, mthr=40)

# Another smoothed clip
deringed = core.vsfeel.HQDering(clip, Prefilter.GAUSS(clip))
```

- In vs-jetpack, `planes=None` processes all planes. Here, pass `planes=[0, 1, 2]`.
- Integer clips match the original output exactly. Float clips differ only by rounding. When processing multiple planes in one call, `hq_dering` misses some chroma lines, while this filter cleans each plane independently.
