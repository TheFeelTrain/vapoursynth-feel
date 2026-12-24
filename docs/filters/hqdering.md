# HQDering

Removes ringing, the faint ripples that compression and sharpening leave next to lines. The lines and the rest of the frame stay as they are.

Vulkan version of `hq_dering` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by mawen1250.

```python
core.vsfeel.HQDering(clip clip[,
    clip    smooth,                 # your own smoothed clip; default: a light blur and median of clip
    clip    ringmask,               # your own mask of where to smooth; default: made from the lines in clip
    int     mrad=1,                 # width of the ring around a line, 0..14
    int     msmooth=1,              # how softly the ring ends, 1..7; mrad and msmooth together at most 15
    int     minp=1,                 # how far the ring reaches into the line, 0..16
    float   mthr=60,                # how strong an edge has to be to count as a line, 0..255
    int     incedge=0,              # 1 = smooth the lines too
    float   contra=1.4,             # sharpens the smoothed clip by this much; 0 = off
    int[]   drrep=24,               # Repair mode that brings detail back, 0..24 or 26..28; 0 = off
    clip    ref,                    # clip that the limits below compare with; default: clip
    float[] dark_thr=12,            # how much darker a pixel may get, 0..255
    float[] bright_thr=dark_thr/4,  # how much brighter a pixel may get, 0..255
    float[] elast=2,                # a change this many times the limit is undone, in between it fades out
    int[]   planes=0])              # planes to process; default: luma only
```

- It also takes integer clips with 8 to 15 bits.
- Good modes for `drrep` are 24, 23, 13, 12, and 1. See [Repair](repair.md).
- `drrep`, `dark_thr`, `bright_thr`, and `elast` take one value for all planes or one per plane.
- `smooth` and `ref` need the format, size, and length of `clip`. They can be gray if only luma is processed. `ringmask` can always be gray.

## Examples

```python
# Stronger, with a smoother clip
smooth = core.vsfeel.DFTTest(clip, sigma=16, tbsize=1)
deringed = core.vsfeel.HQDering(clip, smooth=smooth, mrad=2)
```

## Instead of vs-jetpack's hq_dering

```python
from vsdenoise import Prefilter

# vsdehalo.hq_dering(clip, mthr=40)
deringed = core.vsfeel.HQDering(clip, mthr=40)

# vsdehalo.hq_dering(clip, Prefilter.GAUSS)
deringed = core.vsfeel.HQDering(clip, Prefilter.GAUSS(clip))
```

- `planes=None` means all planes there. Here that is `planes=[0, 1, 2]`.
- Integer clips give the same output, float clips differ only by rounding. With several planes in one call, `hq_dering` misses some lines in chroma. Here every plane is cleaned as if it were the only one.
