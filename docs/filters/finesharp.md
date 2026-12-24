# FineSharp

Sharpens fine detail in a clean source. Hard edges get less of it, so they don't get halos. Noise and grain get sharper too.

Vulkan version of `fine_sharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

```python
core.vsfeel.FineSharp(clip clip[,
    int     mode=0,                 # 1 sharpens more
    float   sstr=2.0,               # strength
    float   cstr,                   # how much of the blurred part it added is taken away again; default: by sstr
    float   xstr=0.19,              # strength of the final XSharpen-like sharpening, 0..1
    float   lstr=1.49,              # divisor of the difference in the sharpening curve; lower = sharper, above 0
    float   pstr=1.272,             # inverse exponent of it; higher = differences treated more alike, above 0
    float   ldmp,                   # damping of very small differences; default: sstr + 0.1
    float   hdmp=0.01,              # the same, but milder
    int[]   planes])                # planes to process; default: all
```

It also takes integer clips with 8 to 15 bits.

## Examples

```python
# Luma only
sharpened = core.vsfeel.FineSharp(clip, sstr=1.5, planes=0)
```

## Instead of vs-jetpack's fine_sharp

```python
# vsrgtools.fine_sharp(clip, sstr=3)
sharpened = core.vsfeel.FineSharp(clip, sstr=3)
```

Integer clips give the same output, float clips differ only by rounding. With a few unusual settings, such as `pstr=0.5`, some 16-bit pixels can be a step or two off. Planes that are not selected are copied here, while `fine_sharp` changes them.
