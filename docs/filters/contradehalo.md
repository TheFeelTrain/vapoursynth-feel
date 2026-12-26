# ContraDehalo

Vulkan version of `contrasharpening_dehalo` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Brings back sharpness lost during dehaloing. It moves each pixel no further than back to its original value, which helps avoid new halos.

For a denoised clip, use [ContraSharp](contrasharp.md). [HQDering](hqdering.md) already includes this step.

```python
core.vsfeel.ContraDehalo(
    clip flt,
    clip src[,
    float level=1.4,
    float alpha=2.49,
    int[] planes=0]
)
```

## Parameters

- ### `flt`
    (clip): The dehaloed clip to sharpen.
- ### `src`
    (clip): The original clip before dehaloing, used to limit how much sharpening is allowed.
- ### `level`
    (float, default: 1.4): How strong the sharpening is. `0` turns it off.
- ### `alpha`
    (float, default: 2.49): Multiplied with `level`, so changing one of them is enough.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma, the brightness plane, only). In vs-jetpack, `planes=None` processes all planes; here, it is the same as leaving `planes` out, so pass `planes=[0, 1, 2]`.

Also accepts 8- to 15-bit integer clips. Both clips must match in format, dimensions, and frame count.

## Examples

```python
clip = core.std.GPUUpload(clip)  # upload once, because both calls read it
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.8)
sharpened = core.vsfeel.ContraDehalo(dehaloed, clip, level=0.5)
```

## Instead of vs-jetpack's contrasharpening_dehalo

```python title="vs-jetpack"
from vsrgtools import contrasharpening_dehalo

sharpened = contrasharpening_dehalo(dehaloed, clip, 0.5)
```

```python title="vsfeel"
sharpened = core.vsfeel.ContraDehalo(dehaloed, clip, 0.5)
```

Integer clips match the original output exactly. Float clips differ only by rounding.
