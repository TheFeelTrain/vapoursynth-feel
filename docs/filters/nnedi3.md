# NNEDI3

Vulkan version of [vapoursynth-nnedi3](https://github.com/dubhater/vapoursynth-nnedi3) by dubhater, with parts of [VapourSynth-nnedi3vk](https://github.com/HolyWu/VapourSynth-nnedi3vk) by HolyWu and [vapoursynth-zipcu](https://github.com/dnjulek/vapoursynth-zipcu) by dnjulek. Original Avisynth version by tritical.

Neural-network interpolator for missing lines, used for deinterlacing and upscaling.

```python
core.vsfeel.NNEDI3(clip clip, int field[,
    int     dh=0,                   # 1 = double height, keeping all source lines
    int[]   planes,                 # planes to process; default: all
    int     nsize=6,                # predictor neighborhood size, 0..6, see below
    int     nns=1,                  # predictor neurons, 0..4: 16, 32, 64, 128, or 256
    int     qual=1,                 # 1 or 2; number of predictor networks averaged
    int     etype=0,                # 0 = trained on absolute error; 1 = squared error
    int     pscrn=2])               # prescreener mode, 0..4, see below
```

- `nsize`: `0` = 8x6, `1` = 16x6, `2` = 32x6, `3` = 48x6, `4` = 8x4, `5` = 16x4, `6` = 32x4 pixels.
- `pscrn` controls the prescreener that routes simple pixels to cubic interpolation instead of the neural network. `0` disables it so every pixel goes through the predictor. `1` uses the original prescreener. `2`, `3`, and `4` use the new prescreener at levels 0, 1, and 2: higher levels send more pixels to the predictor, trading speed for slightly higher quality.
- Relative frame time against the defaults: `nns=3` takes 2x, `nns=4` takes 3.7x, `qual=2` takes 1.4x, `nsize=3` takes 1.8x, and `pscrn=4` takes 2x. `pscrn=0` can take 10x to 20x as long. Actual cost depends on the clip, since detailed frames skip the predictor less often.

`field` works the same as in [EEDI3](eedi3.md): `0` keeps odd lines, `1` keeps even lines, and `2` and `3` output double-rate frames (not allowed with `dh=1`). Frame properties override `field` differently than in EEDI3:

- `_FieldBased` sets field order only for `field=2` and `field=3`. It never overrides `0` or `1`.
- With `dh=1`, `_Field=0` acts as `field=1`, and `_Field=1` acts as `field=0`.

Compared with vszip: 16-bit output differs by at most 1. vszip's `int16_predictor` does not exist here.

## Examples

```python
# Double-rate deinterlacing (bob), top field first
bobbed = core.vsfeel.NNEDI3(clip, field=3)

# 2x vertical upscale, higher quality and slower
doubled = core.vsfeel.NNEDI3(clip, field=1, dh=True, nns=4, qual=2)
```

To use NNEDI3 as a scaler in vs-jetpack, use [`vsfeel.NNEDI3`](../functions/backend.md#vsfeelnnedi3-and-vsfeeleedi3).
