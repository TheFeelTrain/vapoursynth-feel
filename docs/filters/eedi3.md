# EEDI3

[Edge-directed interpolation](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation) for deinterlacing, upscaling, and antialiasing by connecting matching edges across missing lines.

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

```python
core.vsfeel.EEDI3(clip clip, int field[,    # EEDI3H operates horizontally on columns
    int     dh=0,                   # 1 = double height (EEDI3H: width), keeping all source lines
    int[]   planes,                 # planes to process; default: all
    float   alpha=0.2,              # 0..1; weight for similar neighborhoods; higher = more edges connected
    float   beta=0.25,              # 0..1; weight for vertical difference; higher = fewer edges connected
    float   gamma=20.0,             # >= 0; penalty for direction changes; higher = smoother directions
    int     nrad=2,                 # neighborhood radius for matching, 0..3
    int     mdis=20,                # max connection distance in pixels, 1..40
    int     hp=0,                   # 1 = also search half-pixel connections; slower, usually sharper
    int     vcheck=2,               # vertical consistency check strength, 0..3; 0 = off
    float   vthresh0=32.0,          # vertical check thresholds, > 0
    float   vthresh1=64.0,
    float   vthresh2=4.0,
    clip    sclip,                  # fallback values for failed checks; default: vertical cubic interpolation
    clip    mclip])                 # edge mask; black pixels fall back to cubic interpolation
```

- `alpha + beta` must be at most `1`. At `beta=1`, no edge-directed interpolation is performed.
- Raising `mdis` connects shallower angles, but runs slower and increases the risk of wrong connections.
- `sclip` must match the output format, dimensions, and frame count. It has no effect when `vcheck=0`.
- `mclip` must be gray and match the dimensions and frame count of `clip` (any bit depth). Large black spans skip edge search and run faster.
- Relative frame time against the defaults: `mdis=10` takes 0.65x, `mdis=40` takes 2.4x, `hp=1` takes 2.8x, and `nrad=3` takes 1.4x.

`field` selects which lines are kept (or columns for `EEDI3H`).

| `field` | |
|---|---|
| 0 | keeps the bottom field (odd lines) and interpolates the top one |
| 1 | keeps the top field (even lines) and interpolates the bottom one |
| 2 | double rate: two frames per input frame, first as 0, then as 1 |
| 3 | double rate: two frames per input frame, first as 1, then as 0 |

With `dh=1`, all source lines are kept: on odd output lines for `field=0` and even output lines for `field=1`. `field=2` and `field=3` are not allowed with `dh=1`.

The `_FieldBased` frame property overrides `field` regardless of its value. `_FieldBased=1` (bottom field first) forces `0` and `1` to `0`, and `2` and `3` to `2`. `_FieldBased=2` (top field first) forces them to `1` and `3`.

Compared with vszip: vszip has no `planes` parameter, and about 1 in 100 pixels differs.

## Examples

```python
# Double-rate deinterlacing (bob), top field first
bobbed = core.vsfeel.EEDI3(clip, field=3)

# 2x upscale (vertical, then horizontal)
doubled = core.vsfeel.EEDI3(clip, field=1, dh=True)
doubled = core.vsfeel.EEDI3H(doubled, field=1, dh=True)
```

For antialiasing, see [BasedAA](basedaa.md) for a full edge-masked chain or [EEDI3AA](eedi3aa.md) for full-frame EEDI3 antialiasing.
