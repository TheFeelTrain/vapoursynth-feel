# Backend

Lets [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) functions run their filters on the GPU through vapoursynth-feel. Pass `backend=vsfeel.Backend` directly:

```python
import vsfeel
from vsdenoise import DFTTest, bm3d, nl_means
from vsrgtools import bilateral, gauss_blur
from vstools import depth

# Upload first because some wrappers merge with src; bm3d requires 32-bit float
src = core.std.GPUUpload(depth(clip, 32))

blurred = bilateral(src, sigmaS=3.0, sigmaR=0.02, backend=vsfeel.Backend)
blurred = gauss_blur(src, 1.5, backend=vsfeel.Backend)
denoised = bm3d(src, 0.7, tr=2, profile=bm3d.Profile.NORMAL, planes=0, backend=vsfeel.Backend)
denoised = nl_means(src, h=0.2, tr=2, planes=[1, 2], backend=vsfeel.Backend)
denoised = DFTTest(src, backend=vsfeel.Backend).denoise({0.0: 16.0, 0.5: 8.0, 1.0: 0.0}, tr=1)
```

To route filters that vs-jetpack calls internally, use `vsfeel.Backend` as a context manager. Keep `clip` in CPU memory here:

```python
import vsfeel
from vsaa import based_aa

with vsfeel.Backend():
    aa = based_aa(clip, supersampler=vsfeel.NNEDI3(), antialiaser=vsfeel.EEDI3())
```

## vsfeel.NNEDI3 and vsfeel.EEDI3

vs-jetpack has NNEDI3 and EEDI3 as Python classes in `vsaa`. These two are the same classes, with the same methods, but run [NNEDI3](../filters/nnedi3.md) and [EEDI3](../filters/eedi3.md) from vapoursynth-feel. Pass one, with the settings you want, wherever a vs-jetpack function takes a scaler or an antialiaser, as `based_aa` does above, or call its methods yourself.

```python
vsfeel.NNEDI3(
    nsize=0,                        # predictor neighborhood size, 0..6
    nns=4,                          # predictor neurons, 0..4
    qual=2,                         # 1 or 2; number of predictor networks averaged
    etype=0,                        # 0 = trained on absolute error; 1 = squared error
    pscrn=4,                        # prescreener mode, 0..4
    scaler=Catrom,                  # corrects the shift from doubling and resizes to the final size
    noshift=False,                  # True = leave the shift in
    tff=None,                       # field order; default when deinterlacing: from the clip
    double_rate=True,               # deinterlace to two frames per input frame, antialias from both fields
    transpose_first=False)          # True = horizontal before vertical
```

The first five are the arguments of [NNEDI3](../filters/nnedi3.md), with defaults for higher quality.

```python
import vsfeel
from vstools import get_y

# Upscale luma 2x
doubled = vsfeel.NNEDI3().supersample(get_y(clip))

# As the upscaler in feel_aa, with faster settings
aa = vsfeel.feel_aa(clip, supersampler=vsfeel.NNEDI3(nns=2, qual=1))
```

```python
vsfeel.EEDI3(
    alpha=0.125,                    # these work as in the EEDI3 filter
    beta=0.25,
    gamma=40.0,
    nrad=2,
    mdis=20,
    hp=False,
    vcheck=2,
    vthresh=(12.0, 24.0, 4.0),      # vthresh0, vthresh1, and vthresh2
    sclip=None,                     # clip, or a function that makes it from the input
    mclip=None)                     # the same for the edge mask
```

`alpha`, `gamma`, and `vthresh` default to what `based_aa` uses, not to `vsaa.EEDI3`'s defaults. The last five arguments of `vsfeel.NNEDI3` work here too.

```python
import vsfeel
from vskernels import Point

# Antialias the whole frame
aa = vsfeel.EEDI3().antialias(clip)

# As the antialiaser in feel_aa, with a wider search
aa = vsfeel.feel_aa(clip, supersampler=Point, antialiaser=vsfeel.EEDI3(mdis=30))
```
