# Backend (vs-jetpack)

You can pass `backend=vsfeel.Backend` to [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) functions to run their filters on the GPU through vsfeel. 

```python
import vsfeel
from vsdenoise import bm3d, nl_means
from vstools import depth

# Upload once for the whole chain; bm3d requires 32-bit float
src = core.std.GPUUpload(depth(clip, 32))
ref = vsfeel.feel_degrain(src, tr=2, blksize=64, refine=3)

# BM3D on luma and NLMeans on chroma
denoised = bm3d(src, 0.7, tr=2, ref=ref, planes=0, profile=bm3d.Profile.NORMAL, backend=vsfeel.Backend)
denoised = nl_means(denoised, 0.2, tr=2, ref=ref, planes=[1, 2], backend=vsfeel.Backend)
```

`DFTTest`, `bilateral`, `gauss_blur`, and `ArtCNN` (see [Model](../filters/model.md)) also accept `backend=vsfeel.Backend`:

```python
import vsfeel
from vsdenoise import DFTTest
from vsrgtools import bilateral, gauss_blur
from vsscale import ArtCNN

denoised = DFTTest(clip, backend=vsfeel.Backend).denoise(8, tr=1)

blurred = bilateral(clip, sigmaS=3.0, sigmaR=0.02, backend=vsfeel.Backend)

blurred = gauss_blur(clip, 1.5, backend=vsfeel.Backend)

doubled = ArtCNN(backend=vsfeel.Backend).supersample(clip)
```

Additionally, `vsfeel.Backend` can be used as a context manager. An example is the `bilateral` and `gauss_blur` calls found inside of the `detail_mask_neo` function:

```python
import vsfeel
from vsmasktools import detail_mask_neo

with vsfeel.Backend():
    mask = detail_mask_neo(clip)
```

<!-- The extra download is a workaround: remove this paragraph with _cpu_in_cpu_out in vsfeel/backend.py. -->
If the input clip is in CPU memory, the output will return to CPU memory because vs-jetpack cannot merge CPU and GPU clips yet. This adds one download for each `bilateral` or `gauss_blur` call. Calling either directly with `backend=vsfeel.Backend` returns a GPU clip like normal.

When vsfeel already has a filter, it is recommended to use it instead. [BasedAA](../filters/basedaa.md) is faster than `based_aa` with the backend.

## Scalers and antialiasers

vs-jetpack has NNEDI3 and EEDI3 as Python classes in `vsaa`. `vsfeel.NNEDI3` and `vsfeel.EEDI3` have the same methods, but run [NNEDI3](../filters/nnedi3.md) and [EEDI3](../filters/eedi3.md) from vsfeel. You can use the vsfeel versions wherever a vs-jetpack function takes a scaler or an antialiaser, or call its methods yourself.

### vsfeel.NNEDI3

```python
vsfeel.NNEDI3(
    scaler=Catrom,
    nsize=0,
    nns=4,
    qual=2,
    etype=0,
    pscrn=4,
    *,
    tff=None,
    double_rate=True,
    transpose_first=False,
    noshift=False
)
```

- `scaler` (default: `Catrom`): Resizer used to fix the half-pixel shift from doubling and scale to the final size.
- `nsize`, `nns`, `qual`, `etype`, `pscrn` (int, defaults: 0, 4, 2, 0, 4): Passed to [NNEDI3](../filters/nnedi3.md), using higher-quality defaults here.
- `tff` (bool, default: `None`): Field order when deinterlacing. Defaults to reading it from the clip.
- `double_rate` (bool, default: `True`): Deinterlace to two frames per input frame, or antialias from both fields.
- `transpose_first` (bool, default: `False`): Set to `True` to process horizontally before vertically.
- `noshift` (bool, default: `False`): Set to `True` to skip fixing the half-pixel shift.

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
    mclip=None,
    *,
    tff=None,
    double_rate=True,
    transpose_first=False,
    scaler=Catrom,
    noshift=False
)
```

- `alpha`, `beta`, `gamma`, `nrad`, `mdis`, `hp`, `vcheck` (defaults: 0.125, 0.25, 40.0, 2, 20, `False`, 2): Passed to [EEDI3](../filters/eedi3.md). `alpha`, `gamma`, and `vthresh` default to `based_aa`'s settings rather than `vsaa.EEDI3`'s.
- `vthresh` (tuple, default: `(12.0, 24.0, 4.0)`): Sets `vthresh0`, `vthresh1`, and `vthresh2` in [EEDI3](../filters/eedi3.md).
- `sclip`, `mclip` (default: `None`): Fallback clip and edge mask, passed as a clip or a function that builds one from the input. They work for antialiasing and deinterlacing, but not for upscaling.

`scaler`, `tff`, `double_rate`, `transpose_first`, and `noshift` work as in `vsfeel.NNEDI3`.

```python
import vsfeel
from vskernels import Point
from vsscale import ArtCNN

# Antialias the whole frame without based_aa's additional masking and processing
aa = vsfeel.EEDI3().antialias(clip)

# As the antialiaser in feel_aa with a wider search
aa = vsfeel.feel_aa(clip, antialiaser=vsfeel.EEDI3(mdis=30))

# It is recommended to also run ArtCNN with the vsfeel backend
aa = vsfeel.feel_aa(clip, supersampler=ArtCNN(backend=vsfeel.Backend), antialiaser=vsfeel.EEDI3(mdis=30))
```