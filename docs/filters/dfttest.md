# DFTTest

Denoiser that transforms overlapping blocks of 16x16 pixels, over one or more frames, to the [frequency domain](https://en.wikipedia.org/wiki/Discrete_Fourier_transform), filters them there, and transforms them back.

Vulkan version of [VapourSynth-DFTTest](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest) by HolyWu. Original Avisynth version by tritical.

```python
core.vsfeel.DFTTest(clip clip[,
    int     ftype=0,                # what happens to a frequency, 0..4, see below
    float   sigma=8.0,              # denoising strength
    float   sigma2=8.0,             # ftype=3 only: strength outside pmin..pmax
    float   pmin=0.0,               # ftype=3 and 4 only: lower bound of the power spectral density
    float   pmax=500.0,             # ftype=3 and 4 only: upper bound
    int     sbsize=16,              # spatial block size; has to be 16
    int     sosize=12,              # spatial overlap: 0..8, 12, 14, or 15; more = fewer artifacts, slower
    int     tbsize=3,               # temporal block size in frames: 1, 3, 5, or 7; 1 = spatial only
    int     swin=0,                 # spatial window, 0..11, see below
    int     twin=7,                 # temporal window, 0..11
    float   sbeta=2.5,              # beta of the Kaiser-Bessel window, swin=4 only
    float   tbeta=2.5,              # beta of the Kaiser-Bessel window, twin=4 only
    int     zmean=1,                # 1 = subtract the windowed mean of a block before filtering
    float   f0beta=1.0,             # ftype=0 only: exponent, above 0; 1.0 = Wiener filter, 0.5 = its square root
    int     ssystem=0,              # how the strengths below are combined, 0 or 1
    float[] slocation,              # strength by frequency instead of sigma: [frequency, sigma, ...]
    float[] ssx,                    # the same for the horizontal axis only
    float[] ssy,                    # for the vertical axis only
    float[] sst,                    # for the temporal axis only
    int[]   planes])                # planes to process; default: all
```

`ftype` says what each frequency of a block is multiplied by. `psd` is its power spectral density.

| `ftype` | Factor |
|---|---|
| 0 | `max((psd - sigma) / psd, 0) ** f0beta`, a generalized Wiener filter |
| 1 | 0 if `psd` is below `sigma`, else 1, a hard threshold |
| 2 | `sigma`, always |
| 3 | `sigma` if `psd` is from `pmin` to `pmax`, else `sigma2` |
| 4 | `sigma * sqrt(psd * pmax / ((psd + pmin) * (psd + pmax)))` |

- `swin` and `twin`: 0 Hann, 1 Hamming, 2 Blackman, 3 Blackman-Harris with 4 terms, 4 Kaiser-Bessel, 5 Blackman-Harris with 7 terms, 6 flat top, 7 rectangular, 8 Bartlett, 9 Bartlett-Hann, 10 Nuttall, 11 Blackman-Nuttall.
- The frequencies in `slocation`, `ssx`, `ssy`, and `sst` go from 0 (flat areas) to 1 (finest detail), and both have to be in the list. The strength in between is interpolated. `slocation` overrides the other three.
- `ssystem=0` looks the strength up for each axis and multiplies the three. `ssystem=1` looks it up once, at the combined distance from frequency 0, in `slocation` or else in `sst`.
- Time per frame against the default: `tbsize=1` two thirds, 5 1.5x, and 7 1.9x. `sosize=8` 0.4x and `sosize=14` more than 4x.
- vszip has the same arguments and defaults, but `ssystem` comes last there, before `planes`.

## Examples

```python
denoised = core.vsfeel.DFTTest(clip, sigma=4)

# Only this frame, no neighbors
denoised = core.vsfeel.DFTTest(clip, sigma=8, tbsize=1)

# Strong in flat areas, nothing at the finest detail
denoised = core.vsfeel.DFTTest(clip, slocation=[0.0, 16.0, 0.5, 8.0, 1.0, 0.0], ssystem=1)
```

In vs-jetpack, `DFTTest` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
