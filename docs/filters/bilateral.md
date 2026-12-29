# Bilateral

Vulkan version of [VapourSynth-BilateralGPU](https://github.com/WolframRhodium/VapourSynth-BilateralGPU) by WolframRhodium.

Smooths flat areas while keeping sharp edges intact using a [bilateral filter](https://en.wikipedia.org/wiki/Bilateral_filter), which blends nearby pixels only when their brightness or color is close.

```python
core.vsfeel.Bilateral(
    clip clip[,
    float[] sigma_spatial=3.0,
    float[] sigma_color=0.02,
    int[] radius,
    bool use_shared_memory=True,
    clip ref,
    int block_x,
    int block_y,
    bool fast=False]
)
```

## Parameters

Parameters with `[]` take one value for all planes or one per plane.

- ### `sigma_spatial`
    (float[], default: 3.0, range: >= 0): How wide the blur spreads, in pixels. Higher values smooth a wider area and run slower (about 3.6x as slow at `6`). `0` skips a plane. Giving one value scales subsampled chroma (color) down automatically.
- ### `sigma_color`
    (float[], default: 0.02, range: >= 0): How different a neighbor can be and still get blended, relative to the full sample range. Lower values keep more edges, and `0` skips a plane.
- ### `radius`
    (int[], default: `3 * sigma_spatial`, range: 1..32767): Window radius in pixels around each pixel. Larger windows take longer to process. A single value sets only the first plane, and the others keep their default.
- ### `use_shared_memory`
    (bool, default: `True`): Set to `False` to turn off the faster GPU path for small windows.
- ### `ref`
    (clip, optional): Guide clip used to measure edges while still blurring `clip`, helpful when `clip` is noisy. Must match `clip` in format, dimensions, and frame count.
- ### `block_x`, `block_y`
    (int, defaults: 32, 8 or 16): GPU work-group size. `block_y` switches to `16` when `radius` is above `12`. Affects speed only.
- ### `fast`
    (bool, default: `False`): Set to `True` for about 2x the speed with a tiny accuracy trade-off, matching vszip's `BilateralDirect`.

Compared with vszip: vszip calls this filter `BilateralDirect`, which matches `fast=True`. Instead of vszip's `planes`, set the sigma of skipped planes to `0`. Argument order also differs, so pass arguments by name.

## Examples

```python
blurred = core.vsfeel.Bilateral(clip, sigma_spatial=2, sigma_color=0.01, fast=True)

# Compute edge weights from a denoised clip so noise does not hide edges
denoised = core.vsfeel.BM3D(clip, sigma=3)
blurred = core.vsfeel.Bilateral(clip, ref=denoised)
```

In vs-jetpack, `bilateral` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
