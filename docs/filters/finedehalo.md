# FineDehalo

Vulkan version of `fine_dehalo` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Runs [DehaloAlpha](dehaloalpha.md) only within a narrow band around detected lines, leaving both the lines themselves and the rest of the frame untouched.

```python
core.vsfeel.FineDehalo(clip clip[,
    float[] blur=1.4, float[] lowsens=50, float[] highsens=50,
    float   ss=1.5, float[] darkstr=0, float[] brightstr=1,  # as in DehaloAlpha
    int     rx=2,                   # horizontal halo band radius around lines, 0..6
    int     ry=rx,                  # vertical halo band radius around lines, 0..6
    float[] thmi=80,                # lower edge threshold, 0..255; below this is not a line
    float[] thma=128,               # upper edge threshold, 0..255; above is a line, faded in between
    float[] thlimi=50,              # lower threshold for exclude mask
    float[] thlima=100,             # upper threshold for exclude mask
    int[]   exclude=1,              # 1 = skip areas with closely packed lines, such as text
    int     pre_ss=1,               # 2 or 4 = supersample with NNEDI3 first; cleaner, slower
    int[]   planes=0,               # planes to process; default: luma only
    clip    edgemask,               # custom edge mask; default: Robinson3
    clip    dehaloed,               # custom dehaloed clip, applied only inside the halo band
    int     show_mask=0])           # 1 = return the halo mask instead of the filtered clip
```

- Accepts gray and YUV clips.
- `edgemask` and `dehaloed` must match the format, dimensions, and frame count of `clip`. They may be gray when processing luma only. Neither can be used with `pre_ss` above `1`.
- Relative frame time against the defaults: `pre_ss=2` takes 3.6x, `pre_ss=4` takes 13x, and `ss=1` takes 0.65x.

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

# Two passes and contra-sharpening
dehaloed = fine_dehalo(clip, blur=(1.2, 1.8), contra=0.5)
```

```python title="vsfeel"
from vsmasktools import Kirsch
from vsrgtools import contrasharpening_dehalo

dehaloed = core.vsfeel.FineDehalo(clip, pre_ss=2)

# Another edge mask
dehaloed = core.vsfeel.FineDehalo(clip, edgemask=Kirsch().edgemask(clip))

# Two passes and contra-sharpening, which runs on the CPU
rounds = core.vsfeel.DehaloAlpha(clip, blur=1.2)
rounds = core.vsfeel.DehaloAlpha(rounds, blur=1.8)
rounds = contrasharpening_dehalo(core.std.GPUDownload(rounds), clip, 0.5)
dehaloed = core.vsfeel.FineDehalo(clip, dehaloed=rounds)
```

In 16-bit integer clips, a few pixels differ, by up to 5 (out of 65535) with `pre_ss`. Float clips differ only by rounding. `show_mask` replaces `attach_masks`, and `edgeproc` is omitted because it does nothing in vs-jetpack 3.0.
