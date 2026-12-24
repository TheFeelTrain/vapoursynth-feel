# Bilateral

[Bilateral filter](https://en.wikipedia.org/wiki/Bilateral_filter): blurs, but keeps edges, because pixels are weighted by distance and by how different they are.

Vulkan version of [VapourSynth-BilateralGPU](https://github.com/WolframRhodium/VapourSynth-BilateralGPU) by WolframRhodium.

```python
core.vsfeel.Bilateral(clip clip[,
    float[] sigma_spatial=3.0,      # sigma of the blur in pixels
    float[] sigma_color=0.02,       # how different pixels may be and still blend; lower keeps more edges
    int[]   radius,                 # radius of the window in pixels, 1..32767; default: 3 * sigma_spatial
    int     use_shared_memory=1,    # 0 = don't use the faster kernel for windows that fit the GPU's shared memory
    clip    ref,                    # weights computed from this clip, values still from clip
    int     block_x, int block_y,   # size of the GPU's work groups; default: by radius
    int     fast=0])                # 1 = about twice as fast, slightly less exact
```

- `sigma_spatial`, `sigma_color`, and `radius` take one value for all planes or one per plane. If only luma gets a `sigma_spatial`, subsampled chroma gets a smaller one: `sigma_spatial / sqrt(2)` in 4:2:2 and half of it in 4:2:0.
- `sigma_color` is relative to the full range, so it means the same at every bit depth.
- A plane with a sigma of 0 stays as it is.
- `block_x` and `block_y` default to 32 x 8, or 32 x 16 if a radius is above 12. They only change the speed.
- `ref` needs the format, size, and length of `clip`.
- The time grows with the area of the window: `sigma_spatial=6` takes 3.6x as long as the default.
- `fast=1` skips some of the pixels farther away, like vszip's `BilateralDirect`. With the default settings that changes pixels by less than 0.01% on average and 0.5% at most.
- In vszip it is called `BilateralDirect`, and gives the output of `fast=1`. Instead of its `planes`, set the sigma of the other planes to 0. The arguments have another order, so pass them by name.

## Examples

```python
blurred = core.vsfeel.Bilateral(clip, sigma_spatial=2, sigma_color=0.01, fast=True)

# Find the edges in a denoised clip, where noise can't hide them
denoised = core.vsfeel.BM3D(clip, sigma=3)
blurred = core.vsfeel.Bilateral(clip, ref=denoised)
```

In vs-jetpack, `bilateral` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
