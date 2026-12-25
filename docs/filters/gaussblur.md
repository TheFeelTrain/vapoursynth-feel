# GaussBlur

Vulkan version of [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl)'s GaussBlur by dnjulek.

Applies a [Gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur) to smooth or soften a clip.

```python
core.vsfeel.GaussBlur(clip clip[,
    float[] sigma=0.5])             # sigma of the blur in pixels; one value for all planes or one per plane
```

If only luma is given for `sigma`, subsampled chroma is scaled down (`sigma / sqrt(2)` for 4:2:2, half for 4:2:0). Setting a plane's `sigma` to `0` skips that plane. The largest `sigma` is about a third of the plane's shorter side.

Compared with vszip: from `sigma=6` on, vszip approximates the blur on large planes. On a test clip that changed 16-bit pixels by up to 16 (out of 65535). Below that, the output differs by at most 1.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)

# Chroma only
blurred = core.vsfeel.GaussBlur(clip, sigma=[0, 1])
```

In vs-jetpack, `gauss_blur` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
