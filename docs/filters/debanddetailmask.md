# DebandDetailMask

Vulkan version of `deband_detail_mask` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Builds an edge and detail mask, including faint detail in dark areas, to protect real detail during debanding.

```python
core.vsfeel.DebandDetailMask(clip clip[,
    float   sigma=1.0,              # scale of detail to detect, > 0 and <= 12
    float[] rxsigma=[50, 200, 350], # Retinex blur sigmas used to lift dark detail first
    float   pf_sigma=1.0,           # prefilter blur against noise, <= 12; 0 = off
    float[] brz=[0.038, 0.068],     # detail and edge thresholds, 0..1; lower = more white
    int     rg_mode=17])            # RemoveGrain mode for cleaning the mask, 0..28; 0 = off
```

- Accepts gray and YUV clips, including 8- to 15-bit integer clips. Processes luma only and outputs a gray mask at the same bit depth.
- `brz` takes exactly two values.
- For `rxsigma`, see `sigma` in [Retinex](retinex.md).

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
