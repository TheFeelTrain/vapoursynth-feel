# DFTTest

Vulkan version of [VapourSynth-DFTTest](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest) by HolyWu, based on the GPU versions in [vs-dfttest2](https://github.com/AmusementClub/vs-dfttest2) by AmusementClub and [vapoursynth-zipcu](https://github.com/dnjulek/vapoursynth-zipcu) by dnjulek. Original Avisynth version by tritical.

Removes noise by converting overlapping 16x16 blocks to the [frequency domain](https://en.wikipedia.org/wiki/Discrete_Fourier_transform), filtering out weak frequencies, and converting them back. Works on single frames or across neighboring frames.

```python
core.vsfeel.DFTTest(
    clip clip[,
    int ftype=0,
    float sigma=8.0,
    float sigma2=8.0,
    float pmin=0.0,
    float pmax=500.0,
    int sbsize=16,
    int sosize=12,
    int tbsize=3,
    int swin=0,
    int twin=7,
    float sbeta=2.5,
    float tbeta=2.5,
    bool zmean=True,
    float f0beta=1.0,
    int ssystem=0,
    float[] slocation,
    float[] ssx,
    float[] ssy,
    float[] sst,
    int[] planes]
)
```

## Parameters

- ### `ftype`
    (int, default: 0, range: 0..4): How each frequency is filtered, where `psd` is its power (strength):

    | `ftype` | Multiplier |
    |---|---|
    | `0` | `max((psd - sigma) / psd, 0) ** f0beta` (smooth reduction) |
    | `1` | `0` if `psd` is below `sigma`, else `1` (sharp cutoff) |
    | `2` | `sigma`, always |
    | `3` | `sigma` inside `pmin..pmax`, else `sigma2` |
    | `4` | `sigma * sqrt(psd * pmax / ((psd + pmin) * (psd + pmax)))` |

- ### `sigma`
    (float, default: 8.0, range: >= 0): How strong the denoising is with `ftype=0` or `1`. Higher values remove more noise but also soften detail. For the other types, see the table above.
- ### `sigma2`
    (float, default: 8.0, range: >= 0): Strength outside `pmin..pmax` when `ftype=3`.
- ### `pmin`, `pmax`
    (float, defaults: 0.0, 500.0): Lower and upper power bounds for `ftype=3` and `ftype=4`.
- ### `sbsize`
    (int, default: 16): Spatial block size in pixels. Must be `16`.
- ### `sosize`
    (int, default: 12, values: 0..8, 12, 14, or 15): How many pixels adjacent blocks overlap. Higher values reduce block artifacts, but `14` is more than 4x as slow as `12` (while `8` is more than twice as fast).
- ### `tbsize`
    (int, default: 3, values: 1, 3, 5, or 7): Number of frames filtered together. `1` filters each frame alone and runs faster. `5` and `7` use more neighbors and run about 1.5x to 2x as slow.
- ### `swin`, `twin`
    (int, defaults: 0, 7, range: 0..11): Spatial and temporal window shapes: `0` Hann, `1` Hamming, `2` Blackman, `3` 4-term Blackman-Harris, `4` Kaiser-Bessel, `5` 7-term Blackman-Harris, `6` flat top, `7` rectangular, `8` Bartlett, `9` Bartlett-Hann, `10` Nuttall, `11` Blackman-Nuttall.
- ### `sbeta`, `tbeta`
    (float, defaults: 2.5, 2.5): Shape parameter for Kaiser-Bessel windows (`swin=4` or `twin=4` only).
- ### `zmean`
    (bool, default: `True`): Set to `True` to subtract each block's average brightness before filtering.
- ### `f0beta`
    (float, default: 1.0, range: > 0): Curve exponent for `ftype=0`. `1.0` is standard, and `0.5` takes a square root.
- ### `ssystem`
    (int, default: 0, values: 0 or 1): How frequency-dependent strengths are combined. `0` multiplies the horizontal, vertical, and temporal lookups, and `1` uses one radial lookup from `slocation` (or `sst`).
- ### `slocation`, `ssx`, `ssy`, `sst`
    (float[], optional): Frequency-dependent strengths, used instead of `sigma`, as `[freq, sigma, ...]` pairs from `0.0` (large, coarse shapes) to `1.0` (finest detail and grain), with both endpoints required. `slocation` applies to all directions and overrides the per-axis `ssx` (horizontal), `ssy` (vertical), and `sst` (temporal) lists. With `ssystem=1`, `slocation` strengths are used as written, while `sst` strengths are cube-rooted (square-rooted when `tbsize=1`) before use: a listed strength of `8` acts as `2` at `tbsize=3` from `sst` but as `8` from `slocation`, matching vszip.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

Compared with vszip: arguments and defaults match, except `ssystem` comes last in vszip (before `planes`). On the GPU, vszip takes no 16-bit float clips.

## Examples

```python
denoised = core.vsfeel.DFTTest(clip, sigma=4)

# Spatial only (no temporal neighbors)
denoised = core.vsfeel.DFTTest(clip, sigma=8, tbsize=1)

# Keep coarse shapes and filter fine grain the most
strength = [0.0, 0.0, 0.25, 4.0, 0.5, 8.0, 0.75, 16.0, 1.0, 32.0]
denoised = core.vsfeel.DFTTest(clip, slocation=strength, ssystem=1)
```

## Instead of vs-jetpack's DFTTest

In vs-jetpack 3.0.0, `DFTTest` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).  In later vs-jetpack versions, the `backend` parameter will be removed and the filter must be called directly. Its `sloc` pairs become the flat `slocation` list, and it filters each frame alone unless you pass `tr`, so set `tbsize=1` to match.

```python title="vs-jetpack"
import vsfeel
from vsdenoise import DFTTest

denoised = DFTTest(
    sloc=[(0.0, 4.0), (0.3, 8.0), (0.35, 24.0), (1.0, 48.0)],
    backend=vsfeel.Backend,
).denoise(clip, planes=0)
```

```python title="vsfeel"
denoised = core.vsfeel.DFTTest(
    clip,
    slocation=[0.0, 4.0, 0.3, 8.0, 0.35, 24.0, 1.0, 48.0],
    tbsize=1,
    planes=0,
)
```
