# ContraSharp

Contra-sharpens a denoised clip without adding halos or noise by limiting sharpening on each pixel to what denoising removed from its neighborhood.

Vulkan version of `contrasharpening` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

```python
core.vsfeel.ContraSharp(clip flt, clip src[,    # denoised clip and its original source
    int     radius=1,               # neighborhood radius; only 1 is supported
    clip    sharp,                  # pre-sharpened flt; default: built-in mild sharpening
    int[]   mode=3,                 # Repair clamping mode, 0..24 or 26..28; one per plane
    int[]   planes=0,               # planes to process; default: luma only
    int     fine=0])                # 1 = sharpen flt with FineSharp (faster than a separate call)
```

- Also accepts 8- to 15-bit integer clips.
- All input clips must match in format, dimensions, and frame count.
- `mode` uses the modes of [Repair](repair.md) (plus modes `26` to `28`). `fine=1` cannot be combined with `sharp`.

## Examples

```python
denoised = core.vsfeel.BM3D(clip, sigma=2, radius=1)
sharpened = core.vsfeel.ContraSharp(denoised, clip, planes=[0, 1, 2])
```

## Instead of vs-jetpack's contrasharpening

```python
# vsrgtools.contrasharpening(denoised, clip)
contra = core.vsfeel.ContraSharp(denoised, clip)

# vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)
contra = core.vsfeel.ContraSharp(denoised, clip, fine=True)

# Upload once so both filters below do not copy it to the GPU
denoised = core.std.GPUUpload(denoised)
sharp = core.vsfeel.FineSharp(denoised, sstr=3)
# vsrgtools.contrasharpening(denoised, clip, sharp=partial(fine_sharp, sstr=3))
contra = core.vsfeel.ContraSharp(denoised, clip, sharp=sharp)
```

Integer clips match the original output exactly. Float clips differ only by rounding.
