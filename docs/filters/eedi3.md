# EEDI3

[Edge-directed interpolation](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation) of missing lines, for deinterlacing, enlarging, and antialiasing.

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

```python
core.vsfeel.EEDI3(clip clip, int field[,    # EEDI3H is the same for columns
    int     dh=0,                   # 1 = double the height (EEDI3H: the width), keeping every source line
    int[]   planes,                 # planes to process; default: all
    float   alpha=0.2,              # 0..1; weight of similar neighborhoods; larger = more lines connected
    float   beta=0.25,              # 0..1; weight of the vertical difference it creates; larger = fewer connected
    float   gamma=20.0,             # 0 or more; penalty for changes of direction; larger = smoother directions
    int     nrad=2,                 # radius of the neighborhoods that are compared, 0..3
    int     mdis=20,                # largest connection distance in pixels, 1..40
    int     hp=0,                   # 1 = also search half-pixel connections; slower, usually sharper
    int     vcheck=2,               # strength of the vertical consistency check, 0..3; 0 = off
    float   vthresh0=32.0,          # thresholds of that check, above 0
    float   vthresh1=64.0,
    float   vthresh2=4.0,
    clip    sclip,                  # values for pixels that fail the check; default: vertical cubic interpolation
    clip    mclip])                 # edge mask; where it is black, pixels only get the cubic interpolation
```

- `alpha` and `beta` together can be 1 at most. With `beta=1` nothing is interpolated along edges.
- A larger `mdis` connects shallower lines, but is slower and more likely to connect the wrong ones.
- `sclip` needs the format, size, and length of the output. It has no effect with `vcheck=0`.
- `mclip` has to be gray, with the size and length of `clip`. Any bit depth works. It saves time where whole parts of a line are black.
- Time per frame against the default: `mdis=10` 0.65x, `mdis=40` 2.4x, `hp=1` 2.8x, `nrad=3` 1.4x.

`field` says which lines are kept. EEDI3H does the same with columns.

| `field` | |
|---|---|
| 0 | keeps the bottom field (odd lines) and interpolates the top one |
| 1 | keeps the top field (even lines) and interpolates the bottom one |
| 2 | double rate: two frames per input frame, first as 0, then as 1 |
| 3 | double rate: two frames per input frame, first as 1, then as 0 |

With `dh=1` every source line is kept, on the odd lines of the output for 0 and on the even ones for 1. 2 and 3 are not allowed with it.

The frame property `_FieldBased` overrides `field`, whatever its value. 1 (bottom field first) turns 0 and 1 into 0, and 2 and 3 into 2. 2 (top field first) turns them into 1 and 3.

vszip has no `planes`. About 1 in 100 pixels comes out differently there.

## Examples

```python
# Deinterlace to twice the frame rate, top field first
bobbed = core.vsfeel.EEDI3(clip, field=3)

# Double the size
doubled = core.vsfeel.EEDI3(clip, field=1, dh=True)
doubled = core.vsfeel.EEDI3H(doubled, field=1, dh=True)
```

For antialiasing there is [BasedAA](basedaa.md), or [EEDI3AA](eedi3aa.md) for only this step.
