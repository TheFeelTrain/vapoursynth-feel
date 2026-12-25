# DFTTest

Spatial or temporal frequency-domain denoiser that transforms overlapping 16x16 blocks to the [frequency domain](https://en.wikipedia.org/wiki/Discrete_Fourier_transform), filters their frequencies, and transforms them back.

Vulkan version of [VapourSynth-DFTTest](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest) by HolyWu, based on the GPU versions in [vs-dfttest2](https://github.com/AmusementClub/vs-dfttest2) by AmusementClub and [vapoursynth-zipcu](https://github.com/dnjulek/vapoursynth-zipcu) by dnjulek. Original Avisynth version by tritical.

```python
core.vsfeel.DFTTest(clip clip[,
    int     ftype=0,                # frequency filter mode, 0..4, see below
    float   sigma=8.0,              # denoising strength
    float   sigma2=8.0,             # ftype=3 only: strength outside pmin..pmax
    float   pmin=0.0,               # ftype=3 and 4 only: lower power spectral density bound
    float   pmax=500.0,             # ftype=3 and 4 only: upper power spectral density bound
    int     sbsize=16,              # spatial block size; must be 16
    int     sosize=12,              # spatial overlap: 0..8, 12, 14, or 15; higher = fewer artifacts, slower
    int     tbsize=3,               # temporal block size in frames: 1, 3, 5, or 7; 1 = spatial only
    int     swin=0,                 # spatial window function, 0..11, see below
    int     twin=7,                 # temporal window function, 0..11
    float   sbeta=2.5,              # Kaiser-Bessel beta, swin=4 only
    float   tbeta=2.5,              # Kaiser-Bessel beta, twin=4 only
    int     zmean=1,                # 1 = subtract the windowed block mean before filtering
    float   f0beta=1.0,             # ftype=0 only: exponent > 0; 1.0 = Wiener, 0.5 = square root
    int     ssystem=0,              # how per-axis strengths below are combined, 0 or 1
    float[] slocation,              # frequency-dependent strength: [freq, sigma, ...]
    float[] ssx,                    # horizontal frequency-dependent strength
    float[] ssy,                    # vertical frequency-dependent strength
    float[] sst,                    # temporal frequency-dependent strength
    int[]   planes])                # planes to process; default: all
```

`ftype` selects the multiplier applied to each frequency bin, where `psd` is its power spectral density.

| `ftype` | Factor |
|---|---|
| 0 | `max((psd - sigma) / psd, 0) ** f0beta`, a generalized Wiener filter |
| 1 | 0 if `psd` is below `sigma`, else 1, a hard threshold |
| 2 | `sigma`, always |
| 3 | `sigma` if `psd` is from `pmin` to `pmax`, else `sigma2` |
| 4 | `sigma * sqrt(psd * pmax / ((psd + pmin) * (psd + pmax)))` |

- `swin` and `twin` window functions: `0` Hann, `1` Hamming, `2` Blackman, `3` 4-term Blackman-Harris, `4` Kaiser-Bessel, `5` 7-term Blackman-Harris, `6` flat top, `7` rectangular, `8` Bartlett, `9` Bartlett-Hann, `10` Nuttall, `11` Blackman-Nuttall.
- Frequencies in `slocation`, `ssx`, `ssy`, and `sst` run from `0.0` (flat areas) to `1.0` (finest detail), and both endpoints must be present. Intermediate values are interpolated. `slocation` overrides `ssx`, `ssy`, and `sst`.
- `ssystem=0` looks up the strength for each axis separately and multiplies the three values. `ssystem=1` looks it up once at the combined distance from frequency 0, using `slocation` if set and otherwise `sst`.
- Relative frame time against the defaults: `tbsize=1` takes 0.67x, `tbsize=5` takes 1.5x, and `tbsize=7` takes 1.9x. `sosize=8` takes 0.4x, and `sosize=14` takes more than 4x.

Compared with vszip: arguments and defaults match, except `ssystem` comes last in vszip (before `planes`). On the GPU, vszip takes no 16-bit float clips.

## Examples

```python
denoised = core.vsfeel.DFTTest(clip, sigma=4)

# Spatial only (no temporal neighbors)
denoised = core.vsfeel.DFTTest(clip, sigma=8, tbsize=1)

# Strong denoising in flat areas, none on fine detail
denoised = core.vsfeel.DFTTest(clip, slocation=[0.0, 16.0, 0.5, 8.0, 1.0, 0.0], ssystem=1)
```

In vs-jetpack, `DFTTest` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
