# DehaloAlpha

Vulkan version of `dehalo_alpha` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Removes bright or dark sharpening halos around lines and edges.

```python
core.vsfeel.DehaloAlpha(clip clip[,
    float[] blur=1.4,               # sigma of the blur, > 0 and <= 7; higher for wider halos
    float[] lowsens=50,             # 0..100; higher removes more halos, lower keeps more detail
    float[] highsens=50,            # 0..100; higher keeps more detail
    float   ss=1.5,                 # 1..4; supersampling factor to keep lines smooth; 1 = off
    float[] darkstr=0,              # dark halo removal strength, normally 0..1; 1 = full
    float[] brightstr=1,            # bright halo removal strength, normally 0..1; 1 = full
    int[]   planes=0,               # planes to process; default: luma only
    clip    blurred])               # custom blurred clip instead of internal blur
```

- Every parameter except `ss` accepts one value for all planes or one per plane.
- For RGB clips, pass `planes=[0, 1, 2]`.
- Setting both `lowsens=-1` and `highsens=-1` disables detail protection.
- `blurred` must match the format, dimensions, and frame count of `clip`. It may be gray when processing luma only.
- Relative frame time against the defaults: `ss=1` takes 0.5x, and `ss=2` takes 1.5x.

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
dehaloed = dehalo_alpha(clip, blur=(1.2, 1.8))
```

```python title="vsfeel"
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.8)

# Two passes
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.2)
dehaloed = core.vsfeel.DehaloAlpha(dehaloed, blur=1.8)
```

In 16-bit integer clips, a few pixels in 10,000 can differ by 1 (out of 65535), and rarely by 2. Float clips differ only by rounding.
