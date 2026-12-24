# ContraSharp

Sharpens a denoised clip, but gives no pixel more than the denoiser took away around it, so it adds no halos and no noise.

Vulkan version of `contrasharpening` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

```python
core.vsfeel.ContraSharp(clip flt, clip src[,    # the denoised clip, and the one it was made from
    int     radius=1,               # only 1 is supported
    clip    sharp,                  # flt, sharpened by another filter; default: a mild sharpening of its own
    int[]   mode=3,                 # Repair mode that sets the limit, 0..24 or 26..28; one per plane
    int[]   planes=0,               # planes to process; default: luma only
    int     fine=0])                # 1 = sharpen flt with FineSharp, faster than as a filter of its own
```

- It also takes integer clips with 8 to 15 bits.
- All clips need the same format, size, and length.
- The modes are those of [Repair](repair.md). `fine=1` doesn't go together with `sharp`.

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

# Upload it once, or both filters below copy it to the GPU
denoised = core.std.GPUUpload(denoised)
sharp = core.vsfeel.FineSharp(denoised, sstr=3)
# vsrgtools.contrasharpening(denoised, clip, sharp=partial(fine_sharp, sstr=3))
contra = core.vsfeel.ContraSharp(denoised, clip, sharp=sharp)
```

Integer clips give the same output, float clips differ only by rounding.
