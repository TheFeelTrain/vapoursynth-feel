# feel_aa

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Smooths [aliasing](https://en.wikipedia.org/wiki/Jaggies) (jagged lines) on edges using any upscaler.

feel_aa is a Python function that needs vs-jetpack and chains several filters, so you can pick the upscaler, antialiaser, and other steps. To upscale with NNEDI3, use [BasedAA](../filters/basedaa.md) instead. It is a single filter that runs faster and gives almost the same output.

```python
vsfeel.feel_aa(
    clip,
    rfactor=2.0,
    mask=Prewitt,
    mask_thr=60,
    pscale=0.0,
    downscaler=None,
    supersampler=ArtCNN,
    antialiaser=EEDI3,
    prefilter=False,
    postfilter=...,
    show_mask=False,
    **aa_kwargs
)
```

## Parameters

- ### `rfactor`
    (float, default: 2.0): Upscaling factor used before antialiasing.
- ### `mask`
    (default: `Prewitt`): Edge detector, custom edge mask (a grayscale image marking lines), or `False` to process the full frame.
- ### `mask_thr`
    (int, default: 60, range: 0..255): Edge threshold for the built-in mask. Higher values restrict antialiasing to stronger edges.
- ### `pscale`
    (float, default: 0.0): How much of the change caused by resizing alone to keep. `0` removes it, and `1` keeps all of it.
- ### `downscaler`
    (default: `None`): Scaler used to shrink back to the original size. Defaults to `Box`, or `Catrom` when `rfactor` is not a whole number.
- ### `supersampler`
    (default: `ArtCNN`): Upscaler used before antialiasing. `Point`, `Bilinear`, `Bicubic`, `Lanczos`, `Spline`, and [`vsfeel.NNEDI3`](backend.md#vsfeelnnedi3) run on the GPU; others like `ArtCNN` upload once after upscaling. `ArtCNN(backend=vsfeel.Backend)` runs on the GPU through [Model](../filters/model.md), without another runtime.
- ### `antialiaser`
    (default: `EEDI3`): Antialiaser run on the upscaled clip; defaults to [`vsfeel.EEDI3`](backend.md#vsfeeleedi3), which has `based_aa`'s settings. Extra keyword arguments are forwarded to it.
- ### `prefilter`
    (default: `False`): Prefiltered clip or function applied before antialiasing.
- ### `postfilter`
    (default: built-in bilateral): Function, settings for the default postfilter, or `False` to skip postfiltering.
- ### `show_mask`
    (bool, default: `False`): Set to `True` to output the edge mask instead of the filtered clip. Ignored when `mask` is a clip or `False`.

Accepts gray and YUV clips with even width and height, and processes luma (brightness) only. Separate interlaced video into fields before calling this function.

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
