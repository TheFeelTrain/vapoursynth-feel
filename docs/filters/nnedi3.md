# NNEDI3

Vulkan version of [vapoursynth-nnedi3](https://github.com/dubhater/vapoursynth-nnedi3) by dubhater, with parts of [VapourSynth-nnedi3vk](https://github.com/HolyWu/VapourSynth-nnedi3vk) by HolyWu and [vapoursynth-zipcu](https://github.com/dnjulek/vapoursynth-zipcu) by dnjulek. Original Avisynth version by tritical.

Rebuilds missing lines using a small neural network. Use it for deinterlacing or 2x vertical upscaling.

```python
core.vsfeel.NNEDI3(
    clip clip,
    int field[,
    bool dh=False,
    int[] planes,
    int nsize=6,
    int nns=1,
    int qual=1,
    int etype=0,
    int pscrn=2]
)
```

## Parameters

- ### `field`
    (int): Which lines to keep, using the same `0`..`3` values as [EEDI3](eedi3.md) (`0` keeps odd lines, `1` keeps even lines, `2` and `3` output double-rate frames and cannot be used with `dh=True`). Frame properties behave differently than in EEDI3: `_FieldBased` overrides only `2` and `3`, and with `dh=True`, `_Field=0` acts as `1` and `_Field=1` acts as `0`.
- ### `dh`
    (bool, default: `False`): Set to `True` to double the height, keeping all source lines and filling the gaps between them. This shifts the output by half a pixel, which [`vsfeel.NNEDI3`](../functions/backend.md#vsfeelnnedi3) corrects.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV). With `dh=True`, all planes must be processed. Otherwise, each processed plane needs an even height.
- ### `nsize`
    (int, default: 6, range: 0..6): Area around each pixel inspected by the predictor (`3` is slower): `0` = 8x6, `1` = 16x6, `2` = 32x6, `3` = 48x6, `4` = 8x4, `5` = 16x4, `6` = 32x4 pixels.
- ### `nns`
    (int, default: 1, range: 0..4): Number of neurons in the predictor: `16`, `32`, `64`, `128`, or `256`. Higher values look cleaner, but `3` is about 2x as slow and `4` is nearly 4x as slow.
- ### `qual`
    (int, default: 1, values: 1 or 2): How many neural networks to average. `2` is slightly cleaner and slower.
- ### `etype`
    (int, default: 0, values: 0 or 1): Which trained weights to use: `0` for absolute error, `1` for squared error.
- ### `pscrn`
    (int, default: 2, range: 0..4): Prescreener that sends simple pixels to fast cubic interpolation instead of the neural network:

    - `0`: Off. Every pixel uses the neural network, which is 10x to 20x slower.
    - `1`: Original prescreener.
    - `2`, `3`, `4`: New prescreener at levels 0, 1, and 2. Higher values send more pixels to the network for slightly better quality, and `4` is about 2x as slow.

Compared with vszip: 16-bit output differs by at most 1. vszip's `int16_predictor` does not exist here.

## Examples

```python
import vsfeel

# Double-rate deinterlacing (bob), top field first, higher quality and slower
bobbed = core.vsfeel.NNEDI3(clip, field=3, nns=4, qual=2)

# 2x upscale in both directions, without the half-pixel shift
doubled = vsfeel.NNEDI3().supersample(clip)
```

To use NNEDI3 as a scaler in vs-jetpack, use [`vsfeel.NNEDI3`](../functions/backend.md#vsfeelnnedi3).
