# HQDering

Vulkan version of `hq_dering` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by mawen1250.

Removes ringing artifacts next to lines while leaving the lines themselves and the rest of the frame untouched.

```python
core.vsfeel.HQDering(clip clip[,
    clip    smooth,                 # custom smoothed clip; default: light blur and median of clip
    clip    ringmask,               # custom mask of areas to smooth; default: built from lines
    int     mrad=1,                 # outer radius of the ring mask around lines, 0..14
    int     msmooth=1,              # mask edge softness, 1..7; mrad + msmooth <= 15
    int     minp=1,                 # inner reach of the ring mask into lines, 0..16
    float   mthr=60,                # edge threshold for line detection, 0..255
    int     incedge=0,              # 1 = include the lines themselves in smoothing
    float   contra=1.4,             # contra-sharpening applied to smooth; 0 = off
    int[]   drrep=24,               # Repair mode restoring detail, 0..24 or 26..28; 0 = off
    clip    ref,                    # reference clip for the limits below; default: clip
    float[] dark_thr=12,            # max darkening per pixel, 0..255
    float[] bright_thr=dark_thr/4,  # max brightening per pixel, 0..255
    float[] elast=2,                # change that is undone, as a multiple of the limit; in between it fades out
    int[]   planes=0])              # planes to process; default: luma only
```

- Also accepts 8- to 15-bit integer clips.
- Recommended `drrep` modes are `24`, `23`, `13`, `12`, and `1` (see [Repair](repair.md)).
- `drrep`, `dark_thr`, `bright_thr`, and `elast` accept one value for all planes or one per plane.
- `smooth` and `ref` must match the format, dimensions, and frame count of `clip`. They may be gray when processing luma only. `ringmask` may always be gray.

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
