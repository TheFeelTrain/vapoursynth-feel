# EEDI3

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

Rebuilds missing lines using [edge-directed interpolation](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation), connecting matching edges across the gap. Use it for deinterlacing, 2x upscaling, or smoothing jagged lines. `core.vsfeel.EEDI3` works on rows, and `core.vsfeel.EEDI3H` takes the same parameters to work on columns.

```python
core.vsfeel.EEDI3(
    clip clip,
    int field[,
    bool dh=False,
    int[] planes,
    float alpha=0.2,
    float beta=0.25,
    float gamma=20.0,
    int nrad=2,
    int mdis=20,
    bool hp=False,
    int vcheck=2,
    float vthresh0=32.0,
    float vthresh1=64.0,
    float vthresh2=4.0,
    clip sclip,
    clip mclip]
)
```

## Parameters

- ### `field`
    (int): Which lines to keep and which to rebuild (or columns for `EEDI3H`).

    | `field` | Behavior |
    |---|---|
    | `0` | Keeps the bottom field (odd lines) and rebuilds the top one |
    | `1` | Keeps the top field (even lines) and rebuilds the bottom one |
    | `2` | Double rate: two frames per input frame, first as `0`, then as `1` |
    | `3` | Double rate: two frames per input frame, first as `1`, then as `0` |

    With `dh=True`, all source lines are kept (on odd lines for `0`, even lines for `1`), and `2` and `3` are not allowed. The `_FieldBased` frame property always overrides `field`: `_FieldBased=1` forces `0`/`2`, and `_FieldBased=2` forces `1`/`3`.

- ### `dh`
    (bool, default: `False`): Set to `True` to double the height (or width for `EEDI3H`), keeping every source line and filling the gaps between them. This shifts the output by half a pixel, which [`vsfeel.EEDI3`](../functions/backend.md#vsfeeleedi3) corrects.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV). With `dh=True`, all planes must be processed. Otherwise, each processed plane needs an even height (width for `EEDI3H`).
- ### `alpha`
    (float, default: 0.2, range: 0..1): How strongly matching neighborhoods connect edges. Higher values connect more edges. `alpha + beta` must be at most `1`.
- ### `beta`
    (float, default: 0.25, range: 0..1): How strongly vertical differences resist connecting edges. Higher values connect fewer edges, and `beta=1` turns edge connection off. `alpha + beta` must be at most `1`.
- ### `gamma`
    (float, default: 20.0, range: >= 0): How smoothly edge angles stay aligned from pixel to pixel. Higher values penalize sudden direction changes.
- ### `nrad`
    (int, default: 2, range: 0..3): Radius in pixels of the neighborhood compared when matching edges. Setting `3` is slower.
- ### `mdis`
    (int, default: 20, range: 1..40): Maximum distance in pixels to connect an edge. Higher values catch shallower angles, but risk wrong connections and run slower (about 2.4x as slow at `40`).
- ### `hp`
    (bool, default: `False`): Set to `True` to also search half-pixel offsets. Usually sharper, but almost 3x as slow.
- ### `vcheck`
    (int, default: 2, range: 0..3): How strictly to check rebuilt pixels for errors and blend bad ones toward `sclip` (or vertical cubic interpolation). `0` turns the check off.
- ### `vthresh0`, `vthresh1`, `vthresh2`
    (float, defaults: 32.0, 64.0, 4.0, range: > 0): Thresholds for `vcheck`. Lowering `vthresh0` or `vthresh1`, or raising `vthresh2`, uses the fallback more often.
- ### `sclip`
    (clip, optional): Fallback clip used where `vcheck` catches an error. Defaults to vertical cubic interpolation. Must match the output format, dimensions, and frame count, and has no effect when `vcheck=0`.
- ### `mclip`
    (clip, optional): Grayscale mask (a clip marking which pixels to process) where black pixels fall back to cubic interpolation and run faster. Must be gray and match the dimensions and frame count of `clip` (any bit depth).

Compared with vszip: vszip has no `planes` parameter, and about 1 in 100 pixels differs.

## Examples

```python
import vsfeel

# Double-rate deinterlacing (bob), top field first, with NNEDI3 as the fallback
clip = core.std.GPUUpload(clip)  # upload once, because both calls read it
fallback = core.vsfeel.NNEDI3(clip, field=3)
bobbed = core.vsfeel.EEDI3(clip, field=3, sclip=fallback)

# 2x upscale, without the half-pixel shift
doubled = vsfeel.EEDI3().supersample(clip)
```

For antialiasing, see [BasedAA](basedaa.md) for a full edge-masked chain or [EEDI3AA](eedi3aa.md) for full-frame EEDI3 antialiasing.

To use EEDI3 as an antialiaser or scaler in vs-jetpack, use [`vsfeel.EEDI3`](../functions/backend.md#vsfeeleedi3).
