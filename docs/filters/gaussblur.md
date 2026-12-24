# GaussBlur

Applies a [Gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur) to smooth or soften a clip.

Vulkan version of [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl)'s GaussBlur by dnjulek.

```python
core.vsfeel.GaussBlur(clip clip[,
    float[] sigma=0.5])             # blur strength in pixels; one value for all planes or one per plane
```

If only luma is given for `sigma`, subsampled chroma is scaled down (`sigma / sqrt(2)` for 4:2:2, half for 4:2:0). Setting a plane's `sigma` to `0` skips that plane.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)

# Chroma only
blurred = core.vsfeel.GaussBlur(clip, sigma=[0, 1])
```

In vs-jetpack, `gauss_blur` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
