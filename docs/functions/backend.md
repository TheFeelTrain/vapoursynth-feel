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

`vsfeel.NNEDI3` and `vsfeel.EEDI3` are `vsaa` wrappers backed by vapoursynth-feel's filters.
