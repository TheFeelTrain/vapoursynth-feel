# FineSharp

Vulkan version of `fine_sharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Sharpens fine detail on clean video while holding back on hard edges to avoid halos. It also sharpens noise and grain.

```python
core.vsfeel.FineSharp(
    clip clip[,
    int mode=0,
    float sstr=2.0,
    float cstr,
    float xstr=0.19,
    float lstr=1.49,
    float pstr=1.272,
    float ldmp,
    float hdmp=0.01,
    int[] planes]
)
```

## Parameters

- ### `mode`
    (int, default: 0, values: 0 or 1): Sharpening mode. `1` sharpens slightly more than `0`.
- ### `sstr`
    (float, default: 2.0): Overall sharpening strength.
- ### `cstr`
    (float, default: depends on `sstr`): How much of the blurred sharpening effect to subtract back out to keep halos down.
- ### `xstr`
    (float, default: 0.19, range: 0..1): Strength of the final sharpening pass (XSharpen-style).
- ### `lstr`
    (float, default: 1.49, range: > 0): Scaling divisor in the sharpening curve. Lower values sharpen harder.
- ### `pstr`
    (float, default: 1.272, range: > 0): Exponent shaping the sharpening curve. Higher values sharpen small and large differences more evenly.
- ### `ldmp`
    (float, default: `sstr + 0.1`): Holds back sharpening on very small pixel differences (such as faint noise).
- ### `hdmp`
    (float, default: 0.01): Milder damping for small pixel differences than `ldmp`.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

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

Integer clips match the original output exactly, except at unusual settings such as `pstr=0.5`, where some 16-bit pixels can be off by 1 or 2 steps. Float clips differ only by rounding. Unselected planes are copied unchanged here, whereas `fine_sharp` modifies them.
