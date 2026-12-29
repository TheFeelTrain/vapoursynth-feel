# ContraSharp

Vulkan version of `contrasharpening` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Brings back sharpness lost during denoising. It limits sharpening on each pixel to what the denoiser removed from that pixel's neighborhood, which helps avoid new halos and noise.

```python
core.vsfeel.ContraSharp(
    clip flt,
    clip src[,
    int radius=1,
    clip sharp,
    int[] mode=3,
    int[] planes=0,
    bool fine=False]
)
```

## Parameters

- ### `flt`
    (clip): The denoised clip to sharpen.
- ### `src`
    (clip): The original clip before denoising, used to limit how much sharpening is allowed.
- ### `radius`
    (int, default: 1): Neighborhood size in pixels. Only `1` is supported.
- ### `sharp`
    (clip, optional): Pre-sharpened version of `flt`. By default, a built-in mild sharpening is used. Cannot be combined with `fine=True`.
- ### `mode`
    (int[], default: 3, range: 0..24 or 26..28): Clamping mode from [Repair](repair.md). Takes one value for all planes or one per plane.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma, the brightness plane, only). In vs-jetpack, `planes=None` processes all planes. Here, it is the same as leaving `planes` out, so pass `planes=[0, 1, 2]`.
- ### `fine`
    (bool, default: `False`): Set to `True` to sharpen `flt` with [FineSharp](finesharp.md) internally, which is faster than a separate call. Cannot be combined with `sharp`.

Also accepts 8- to 15-bit integer clips. All input clips must match in format, dimensions, and frame count.

## Examples

```python
import vsfeel

clip = core.std.GPUUpload(clip)  # upload once, because both calls read it
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
sharpened = core.vsfeel.ContraSharp(denoised, clip)
```

## Instead of vs-jetpack's contrasharpening

```python title="vs-jetpack"
from functools import partial

from vsrgtools import contrasharpening, fine_sharp

contra = contrasharpening(denoised, clip)

# With fine_sharp
contra = contrasharpening(denoised, clip, sharp=fine_sharp)

# With other fine_sharp settings
contra = contrasharpening(denoised, clip, sharp=partial(fine_sharp, sstr=3))
```

```python title="vsfeel"
contra = core.vsfeel.ContraSharp(denoised, clip)

# With FineSharp
contra = core.vsfeel.ContraSharp(denoised, clip, fine=True)

# With other FineSharp settings; upload once, because both filters read the clip
denoised = core.std.GPUUpload(denoised)
sharp = core.vsfeel.FineSharp(denoised, sstr=3)
contra = core.vsfeel.ContraSharp(denoised, clip, sharp=sharp)
```

Integer clips match the original output exactly. Float clips differ only by rounding.
