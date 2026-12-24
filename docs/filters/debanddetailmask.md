# DebandDetailMask

Makes a mask of edges and fine detail, also in dark areas, to protect them from debanding.

Vulkan version of `deband_detail_mask` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

```python
core.vsfeel.DebandDetailMask(clip clip[,
    float   sigma=1.0,              # size of the detail to find, above 0 and up to 12
    float[] rxsigma=[50, 200, 350], # blur sizes of the Retinex that brightens faint detail first
    float   pf_sigma=1.0,           # blur against noise before that, up to 12; 0 = none
    float[] brz=[0.038, 0.068],     # how strong detail and edges have to be, 0..1; lower = more white
    int     rg_mode=17])            # RemoveGrain mode that cleans up the mask, 0..28
```

- It takes gray and YUV clips, also with 8 to 15 bits, and works on luma only. The mask is gray with the same bit depth.
- For `rxsigma` see `sigma` of [Retinex](retinex.md).

## Examples

```python
# MaskedMerge needs all its clips on the GPU, and the results of the filters are there
clip = core.std.GPUUpload(clip)
mask = core.vsfeel.DebandDetailMask(clip)
debanded = core.vsfeel.Deband(clip)
debanded = core.std.MaskedMerge(debanded, clip, mask, first_plane=True)
```

## Instead of vs-jetpack's deband_detail_mask

```python
# vsdeband.deband_detail_mask(clip)
mask = core.vsfeel.DebandDetailMask(clip)

# vsdeband.deband_detail_mask(clip, pf_sigma=None)
mask = core.vsfeel.DebandDetailMask(clip, pf_sigma=0)
```
