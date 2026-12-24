# feel_aa

`based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) with every step on the GPU. It removes aliasing from edges with any upscaler. With NNEDI3 as the upscaler, [BasedAA](../filters/basedaa.md) is faster.

```python
vsfeel.feel_aa(clip,
    rfactor=2.0,                    # how much the frame is enlarged for the work
    mask=Prewitt,                   # edge detector, your own mask, or False for the whole frame
    mask_thr=60,                    # how strong an edge has to be, 0..255
    pscale=0.0,                     # how much of the change by enlarging and shrinking alone is kept
    downscaler=None,                # default: Box, or Catrom if rfactor is not a whole number
    supersampler=ArtCNN,            # the upscaler
    antialiaser=EEDI3,              # default: vsfeel's, with based_aa's settings
    prefilter=False,                # clip or function to use before the antialiasing
    postfilter=...,                 # function, settings for the default one, or False
    show_mask=False)                # return the mask
```

- It takes gray and YUV clips with an even width and height.
- Other keyword arguments go to the antialiaser.
- Point, Bilinear, Bicubic, Lanczos, and Spline upscalers run on the GPU. The result of others, such as ArtCNN, is uploaded once.

The default upscaler, ArtCNN, only takes float clips. It also needs its model. Download it once, in the folder of your script or for all scripts:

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

# With the default, ArtCNN
aa = vsfeel.feel_aa(depth(clip, 32))
```

## Instead of vs-jetpack's based_aa

```python
import vsfeel
from vskernels import Point

# vsaa.based_aa(clip, supersampler=Point)
aa = vsfeel.feel_aa(clip, supersampler=Point)
```

On a test clip, 1 in 1,000 pixels differed by more than one step of 8-bit video.
