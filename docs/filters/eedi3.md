# EEDI3

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

Rebuilds missing lines using [edge-directed interpolation](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation), connecting matching edges across the gap instead of blending straight up and down. Use it for deinterlacing, 2x upscaling, or antialiasing jagged lines. `core.vsfeel.EEDI3` works vertically on rows, and `core.vsfeel.EEDI3H` takes the same parameters to work horizontally on columns.

```python
core.vsfeel.EEDI3(
    clip clip,
    int field[,
    int dh=0,
    int[] planes,
    float alpha=0.2,
    float beta=0.25,
    float gamma=20.0,
    int nrad=2,
    int mdis=20,
    int hp=0,
    int vcheck=2,
    float vthresh0=32.0,
    float vthresh1=64.0,
    float vthresh2=4.0,
    clip sclip,
    clip mclip]
)
```

## Parameters

- `clip` (clip): The input video clip.
- `field` (int): Selects which lines are kept and which are rebuilt (or columns for `EEDI3H`).

    | `field` | Behavior |
    |---|---|
    | `0` | Keeps the bottom field (odd lines) and rebuilds the top one |
    | `1` | Keeps the top field (even lines) and rebuilds the bottom one |
    | `2` | Double rate: two frames per input frame, first as `0`, then as `1` |
    | `3` | Double rate: two frames per input frame, first as `1`, then as `0` |

    With `dh=1`, all source lines are kept: on odd output lines for `field=0` and even output lines for `field=1`. `field=2` and `field=3` are not allowed with `dh=1`.

    The `_FieldBased` frame property overrides `field` regardless of its value. `_FieldBased=1` (bottom field first) forces `0` and `1` to `0`, and `2` and `3` to `2`. `_FieldBased=2` (top field first) forces them to `1` and `3`.

- `dh` (int, default: 0): Set to `1` (or `True`) to double the height (or width for `EEDI3H`), keeping all source lines and filling in the new lines between them.
- `planes` (int[], default: all): Plane indices to process (in YUV, `0` is luma, the brightness plane, and `1` and `2` are chroma, the color planes).
- `alpha` (float, default: 0.2, range: 0..1): Weight for matching similar neighborhoods across an edge. Higher values connect more edges. `alpha + beta` must be at most `1`.
- `beta` (float, default: 0.25, range: 0..1): Weight for keeping vertical differences small. Higher values connect fewer edges. `alpha + beta` must be at most `1`, and at `beta=1`, no edge-directed interpolation is performed.
- `gamma` (float, default: 20.0, range: >= 0): Penalty for changing connection direction from one pixel to the next. Higher values keep connection angles smoother along an edge.
- `nrad` (int, default: 2, range: 0..3): Radius in pixels of the neighborhood compared around each candidate match. Raising `nrad` to `3` takes 1.4x as long as the default.
- `mdis` (int, default: 20, range: 1..40): Maximum connection distance in pixels. Higher values connect shallower angles, but run slower and increase the risk of wrong connections. Compared with `20`, `10` takes 0.65x as long and `40` takes 2.4x.
- `hp` (int, default: 0): Set to `1` to search half-pixel connections in addition to whole pixels. Usually sharper, but takes 2.8x as long as `0`.
- `vcheck` (int, default: 2, range: 0..3): Strength of the vertical consistency check that catches bad connections and falls back to `sclip` (or vertical cubic interpolation). `0` turns the check off.
- `vthresh0` (float, default: 32.0, range: > 0): First vertical consistency check threshold.
- `vthresh1` (float, default: 64.0, range: > 0): Second vertical consistency check threshold.
- `vthresh2` (float, default: 4.0, range: > 0): Third vertical consistency check threshold.
- `sclip` (clip, optional): Fallback clip used when a pixel fails `vcheck`. Defaults to vertical cubic interpolation. Must match the output format, dimensions, and frame count. Has no effect when `vcheck=0`.
- `mclip` (clip, optional): Grayscale edge mask, where black pixels skip the edge search and fall back to cubic interpolation. Large black spans skip edge search and run faster. Must be gray and match the dimensions and frame count of `clip` (any bit depth).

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
