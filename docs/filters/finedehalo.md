# FineDehalo

[DehaloAlpha](dehaloalpha.md) only in a narrow band around lines, where halos can be. The lines and the rest of the frame stay as they are.

Vulkan version of `fine_dehalo` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

```python
core.vsfeel.FineDehalo(clip clip[,
    float[] blur=1.4, float[] lowsens=50, float[] highsens=50,
    float   ss=1.5, float[] darkstr=0, float[] brightstr=1,  # as in DehaloAlpha
    int     rx=2,                   # width of the band to the left and right of a line, 0..6
    int     ry=rx,                  # and above and below
    float[] thmi=80,                # edges below this are no lines, 0..255
    float[] thma=128,               # edges above this are lines, in between the mask fades
    float[] thlimi=50,              # the same two limits for exclude
    float[] thlima=100,
    int[]   exclude=1,              # 1 = leave places alone where lines are close together, such as text
    int     pre_ss=1,               # 2 or 4 = enlarge the frame with NNEDI3 first; cleaner, but slower
    int[]   planes=0,               # planes to process; default: luma only
    clip    edgemask,               # your own edge mask; default: Robinson3
    clip    dehaloed,               # your own dehaloed clip, used only in the band
    int     show_mask=0])           # 1 = return the mask of where it cleans
```

- It takes gray and YUV clips.
- `edgemask` and `dehaloed` need the size and length of `clip` and its format. They can be gray if only luma is processed. They don't go together with `pre_ss`.
- Time per frame against the default: `pre_ss=2` 3.6x, `pre_ss=4` 13x, `ss=1` 0.65x.

## Examples

```python
# See where it works
mask = core.vsfeel.FineDehalo(clip, rx=3, show_mask=True)

dehaloed = core.vsfeel.FineDehalo(clip, rx=3, blur=2)
```

## Instead of vs-jetpack's fine_dehalo

```python
import vsrgtools
from vsmasktools import Kirsch

# vsdehalo.fine_dehalo(clip, pre_ss=2)
dehaloed = core.vsfeel.FineDehalo(clip, pre_ss=2)

# vsdehalo.fine_dehalo(clip, edgemask=Kirsch)
dehaloed = core.vsfeel.FineDehalo(clip, edgemask=Kirsch().edgemask(clip))

# Several rounds, or contra: make the dehaloed clip first
rounds = core.vsfeel.DehaloAlpha(core.vsfeel.DehaloAlpha(clip, blur=1.2), blur=1.8)
rounds = vsrgtools.contrasharpening_dehalo(core.std.GPUDownload(rounds), clip, 0.5)  # runs on the CPU
# vsdehalo.fine_dehalo(clip, blur=(1.2, 1.8), contra=0.5)
dehaloed = core.vsfeel.FineDehalo(clip, dehaloed=rounds)
```

In 16-bit clips a few pixels differ, by up to 5 of 65535 with `pre_ss`. Float clips differ only by rounding. `show_mask` replaces `attach_masks`, and `edgeproc` is left out because it does nothing in vs-jetpack 3.0.
