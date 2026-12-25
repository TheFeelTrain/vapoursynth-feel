# FineSharp

Vulkan version of `fine_sharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Sharpens fine detail on clean sources while holding back on hard edges to avoid halos. Also sharpens noise and grain.

```python
core.vsfeel.FineSharp(clip clip[,
    int     mode=0,                 # 0 or 1; 1 sharpens slightly more
    float   sstr=2.0,               # sharpening strength
    float   cstr,                   # how much of the blurred sharpening is subtracted again; default: from sstr
    float   xstr=0.19,              # final XSharpen-style sharpening strength, 0..1
    float   lstr=1.49,              # difference divisor in the sharpening curve, > 0; lower = sharper
    float   pstr=1.272,             # curve inverse exponent, > 0; higher treats differences more evenly
    float   ldmp,                   # small-difference damping; default: sstr + 0.1
    float   hdmp=0.01,              # small-difference damping, milder than ldmp
    int[]   planes])                # planes to process; default: all
```

Also accepts 8- to 15-bit integer clips.

## Examples

```python
# Luma only
sharpened = core.vsfeel.FineSharp(clip, sstr=1.5, planes=0)
```

## Instead of vs-jetpack's fine_sharp

```python title="vs-jetpack"
from vsrgtools import fine_sharp

sharpened = fine_sharp(clip, sstr=3)
```

```python title="vsfeel"
sharpened = core.vsfeel.FineSharp(clip, sstr=3)
```

Integer clips match the original output exactly. Float clips differ only by rounding. At unusual settings such as `pstr=0.5`, some 16-bit pixels can be off by 1 or 2 steps. Unselected planes are copied unchanged here, whereas `fine_sharp` modifies them.
