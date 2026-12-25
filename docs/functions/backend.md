# vs-jetpack backend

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
denoised = bm3d(
    src, 0.7, tr=2, profile=bm3d.Profile.NORMAL, planes=0, backend=vsfeel.Backend
)
denoised = nl_means(src, h=0.2, tr=2, planes=[1, 2], backend=vsfeel.Backend)
strength = {0.0: 16.0, 0.5: 8.0, 1.0: 0.0}
denoised = DFTTest(src, backend=vsfeel.Backend).denoise(strength, tr=1)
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

### vsfeel.NNEDI3

```python
vsfeel.NNEDI3(
    nsize=0,
    nns=4,
    qual=2,
    etype=0,
    pscrn=4,
    scaler=Catrom,
    noshift=False,
    tff=None,
    double_rate=True,
    transpose_first=False
)
```

- `nsize`, `nns`, `qual`, `etype`, `pscrn` (int, defaults: 0, 4, 2, 0, 4): Passed to [NNEDI3](../filters/nnedi3.md), using higher-quality defaults here.
- `scaler` (default: `Catrom`): Resizer used to fix the half-pixel shift from doubling and scale to the final size.
- `noshift` (bool, default: `False`): Set to `True` to skip fixing the half-pixel shift.
- `tff` (bool, default: `None`): Field order when deinterlacing; defaults to reading it from the clip.
- `double_rate` (bool, default: `True`): Deinterlace to two frames per input frame, or antialias from both fields.
- `transpose_first` (bool, default: `False`): Set to `True` to process horizontally before vertically.

```python
import vsfeel

# Upscale 2x
doubled = vsfeel.NNEDI3().supersample(clip)

# As the upscaler in feel_aa, with faster settings
aa = vsfeel.feel_aa(clip, supersampler=vsfeel.NNEDI3(nns=2, qual=1))
```

### vsfeel.EEDI3

```python
vsfeel.EEDI3(
    alpha=0.125,
    beta=0.25,
    gamma=40.0,
    nrad=2,
    mdis=20,
    hp=False,
    vcheck=2,
    vthresh=(12.0, 24.0, 4.0),
    sclip=None,
    mclip=None
)
```

- `alpha`, `beta`, `gamma`, `nrad`, `mdis`, `hp`, `vcheck` (defaults: 0.125, 0.25, 40.0, 2, 20, `False`, 2): Passed to [EEDI3](../filters/eedi3.md). `alpha`, `gamma`, and `vthresh` default to `based_aa`'s settings rather than `vsaa.EEDI3`'s.
- `vthresh` (tuple, default: `(12.0, 24.0, 4.0)`): Sets `vthresh0`, `vthresh1`, and `vthresh2` in [EEDI3](../filters/eedi3.md).
- `sclip`, `mclip` (default: `None`): Fallback clip and edge mask, passed as a clip or a function that builds one from the input.

The last five parameters of `vsfeel.NNEDI3` (`scaler`, `noshift`, `tff`, `double_rate`, `transpose_first`) work on `vsfeel.EEDI3` as well.

```python
import vsfeel
from vskernels import Point

# Antialias the whole frame
aa = vsfeel.EEDI3().antialias(clip)

# As the antialiaser in feel_aa, with a wider search
aa = vsfeel.feel_aa(clip, supersampler=Point, antialiaser=vsfeel.EEDI3(mdis=30))
```
