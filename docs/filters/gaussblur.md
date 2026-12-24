# GaussBlur

[Gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur).

Vulkan version of [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl)'s GaussBlur by dnjulek.

```python
core.vsfeel.GaussBlur(clip clip[,
    float[] sigma=0.5])             # sigma of the blur in pixels, one value for all planes or one per plane
```

If only luma gets a `sigma`, subsampled chroma gets a smaller one: `sigma / sqrt(2)` in 4:2:2 and half of it in 4:2:0. A plane with 0 stays as it is.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)

# Chroma only
blurred = core.vsfeel.GaussBlur(clip, sigma=[0, 1])
```

In vs-jetpack, `gauss_blur` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
