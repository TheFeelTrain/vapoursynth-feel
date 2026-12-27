# GaussBlur

Vulkan version of [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl)'s GaussBlur by dnjulek.

Applies a smooth [Gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur) to soften a clip.

```python
core.vsfeel.GaussBlur(
    clip clip[,
    float[] sigma=0.5]
)
```

## Parameters

- ### `sigma`
    (float[], default: 0.5): How strong the blur is, in pixels. Takes one value for all planes or one per plane. `0` skips a plane, and giving one value scales subsampled chroma (color) down automatically. The largest allowed `sigma` is about a third of the plane's shorter side.

Works on whole frames and ignores `_FieldBased`. Separate interlaced video into fields before calling this filter. vs-jetpack's `gauss_blur` on the CPU blurs each field of an interlaced frame separately.

Compared with vszip: from `sigma=6` on, vszip approximates the blur on large planes. On a test clip that changed 16-bit pixels by up to 16 (out of 65535). Below that, the output differs by at most 1.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)

# Chroma only
blurred = core.vsfeel.GaussBlur(clip, sigma=[0, 1, 1])
```

In vs-jetpack, `gauss_blur` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
