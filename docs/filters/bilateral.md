# Bilateral

Edge-preserving [bilateral filter](https://en.wikipedia.org/wiki/Bilateral_filter) that smooths flat areas while keeping edges intact by weighting pixels by both distance and value difference.

Vulkan version of [VapourSynth-BilateralGPU](https://github.com/WolframRhodium/VapourSynth-BilateralGPU) by WolframRhodium.

```python
core.vsfeel.Bilateral(clip clip[,
    float[] sigma_spatial=3.0,      # sigma of the blur in pixels
    float[] sigma_color=0.02,       # sigma of the value difference; lower keeps more edges
    int[]   radius,                 # window radius in pixels, 1..32767; default: 3 * sigma_spatial
    int     use_shared_memory=1,    # 0 = disable the faster shared-memory path for small windows
    clip    ref,                    # guide clip for weights; values still come from clip
    int     block_x, int block_y,   # GPU work-group size; default: chosen from radius
    int     fast=0])                # 1 = about twice as fast, slightly less exact
```

- `sigma_spatial`, `sigma_color`, and `radius` accept one value for all planes or one per plane. If only luma is given for `sigma_spatial`, subsampled chroma is scaled down (`sigma_spatial / sqrt(2)` for 4:2:2, half for 4:2:0).
- `sigma_color` is relative to the full sample range, so it behaves the same at every bit depth.
- A plane is skipped if either sigma is `0`.
- `block_x` and `block_y` default to 32x8, or 32x16 when any `radius` is above 12. They affect speed only.
- `ref` must match the format, dimensions, and frame count of `clip`.
- Frame time scales with window area: `sigma_spatial=6` takes 3.6x as long as the default.
- `fast=1` skips some distant pixels, matching vszip's `BilateralDirect`. At default settings, output differs by less than 0.01% on average and at most 0.5%.

Compared with vszip: vszip calls this filter `BilateralDirect`, which matches `fast=1`. Instead of vszip's `planes`, set the sigma of skipped planes to `0`. Argument order also differs, so pass arguments by name.

## Examples

```python
blurred = core.vsfeel.Bilateral(clip, sigma_spatial=2, sigma_color=0.01, fast=True)

# Compute edge weights from a denoised clip so noise does not hide edges
denoised = core.vsfeel.BM3D(clip, sigma=3)
blurred = core.vsfeel.Bilateral(clip, ref=denoised)
```

In vs-jetpack, `bilateral` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
