# DebandDetailMask

Vulkan version of `deband_detail_mask` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Builds a grayscale mask (an image marking edges and fine detail, including faint detail in dark areas) so you can protect real texture while running [Deband](deband.md).

```python
core.vsfeel.DebandDetailMask(
    clip clip[,
    float sigma=1.0,
    float[] rxsigma=[50, 200, 350],
    float pf_sigma=1.0,
    float[] brz=[0.038, 0.068],
    int rg_mode=17]
)
```

## Parameters

- ### `sigma`
    (float, default: 1.0, range: > 0 and <= 12): Scale of detail to pick up.
- ### `rxsigma`
    (float[], default: `[50, 200, 350]`, range: >= 1): Two or more blur strengths used by [Retinex](retinex.md) to lift faint detail in dark areas first. See `sigma` in [Retinex](retinex.md).
- ### `pf_sigma`
    (float, default: 1.0, range: 0..12): Prefilter blur to keep noise out of the mask. Set to `0` to turn it off.
- ### `brz`
    (float[], default: `[0.038, 0.068]`, range: 0..1): Two thresholds (for detail and edges) deciding what becomes white in the mask. Must have two values; lower values protect more detail (more white).
- ### `rg_mode`
    (int, default: 17, range: 0..28): RemoveGrain mode that cleans noise out of the mask. Set to `0` to turn it off.

Accepts gray and YUV clips, including 8- to 15-bit integer clips. Processes luma (brightness) only and outputs a gray mask at the same bit depth.

## Examples

```python
# MaskedMerge requires all inputs on the GPU; filter outputs are already there
clip = core.std.GPUUpload(clip)
mask = core.vsfeel.DebandDetailMask(clip)
debanded = core.vsfeel.Deband(clip)
debanded = core.std.MaskedMerge(debanded, clip, mask, first_plane=True)
```

## Instead of vs-jetpack's deband_detail_mask

```python title="vs-jetpack"
from vsdeband import deband_detail_mask

mask = deband_detail_mask(clip)

# Without the prefilter
mask = deband_detail_mask(clip, pf_sigma=None)
```

```python title="vsfeel"
mask = core.vsfeel.DebandDetailMask(clip)

# Without the prefilter
mask = core.vsfeel.DebandDetailMask(clip, pf_sigma=0)
```
