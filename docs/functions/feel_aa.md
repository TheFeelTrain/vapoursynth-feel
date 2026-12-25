# feel_aa

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Removes [aliasing](https://en.wikipedia.org/wiki/Jaggies) from edges with any upscaler. When using NNEDI3 as the upscaler, [BasedAA](../filters/basedaa.md) is faster.

```python
vsfeel.feel_aa(clip,
    rfactor=2.0,                    # supersampling scale factor
    mask=Prewitt,                   # edge detector, custom mask, or False for full frame
    mask_thr=60,                    # edge detection threshold, 0..255
    pscale=0.0,                     # fraction of rescale-only change to preserve
    downscaler=None,                # default: Box, or Catrom for non-integer rfactor
    supersampler=ArtCNN,            # upscaler used for supersampling
    antialiaser=EEDI3,              # default: vsfeel EEDI3 with based_aa settings
    prefilter=False,                # prefiltered clip or callable applied before AA
    postfilter=...,                 # callable, settings for default postfilter, or False
    show_mask=False)                # True = output the edge mask
```

- Accepts gray and YUV clips with even width and height.
- Extra keyword arguments are forwarded to `antialiaser`.
- `Point`, `Bilinear`, `Bicubic`, `Lanczos`, and `Spline` supersamplers run on the GPU. Other supersamplers, such as `ArtCNN`, are uploaded once after upscaling.

The default supersampler, `ArtCNN`, accepts float clips only and requires downloading its model once (either in your script's folder or globally):

```bash
vsscale onnx download ArtCNN
vsscale onnx download ArtCNN --global
```

## Examples

```python
import vsfeel
from vskernels import Lanczos

aa = vsfeel.feel_aa(clip, supersampler=Lanczos)
```

```python
import vsfeel
from vstools import depth

# Using the default ArtCNN supersampler
aa = vsfeel.feel_aa(depth(clip, 32))
```

## Instead of vs-jetpack's based_aa

```python title="vs-jetpack"
from vsaa import based_aa
from vskernels import Point

aa = based_aa(clip, supersampler=Point)
```

```python title="vsfeel"
import vsfeel
from vskernels import Point

aa = vsfeel.feel_aa(clip, supersampler=Point)
```

On a test clip, about 1 in 1,000 pixels differed by more than one 8-bit step, and none by more than seven.
