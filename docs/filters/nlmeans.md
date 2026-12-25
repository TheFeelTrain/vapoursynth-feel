# NLMeans

Vulkan version of [KNLMeansCL](https://github.com/Khanattila/KNLMeansCL) by Khanattila.

Spatial or temporal denoiser using [non-local means](https://en.wikipedia.org/wiki/Non-local_means), averaging pixels across a search window weighted by the similarity of their surrounding patches.

```python
core.vsfeel.NLMeans(clip clip[,
    int     d=1,                    # temporal search radius in frames, 0..16; 0 = spatial only
    int     a=2,                    # spatial search window radius in pixels, 1..64
    int     s=4,                    # comparison patch radius in pixels, 0..8
    float   h=1.2,                  # denoising strength, > 0; consistent across bit depths
    int     wmode=0,                # patch-distance weighting function, 0..3, see below
    float   wref=1.0,               # center pixel weight relative to the best match, >= 0
    string  channels="auto",        # planes to process jointly with one shared patch distance
    clip    rclip])                 # guide clip for weights; values still come from clip
```

- `channels` accepts `"Y"`, `"UV"`, `"YUV"` (4:4:4 only), `"RGB"`, or `"auto"`. `"auto"` selects `"RGB"` for RGB clips and `"Y"` for all others, leaving chroma untouched on YUV clips. On subsampled YUV clips, run `"Y"` and `"UV"` in separate calls.
- `wmode` sets the weight from patch distance `x`: `0` = `exp(-x)`, `1` = `max(1 - x, 0)`, `2` = `max(1 - x, 0) ** 2`, `3` = `max(1 - x, 0) ** 8`.
- `rclip` must match the format, dimensions, and frame count of `clip`.
- Relative frame time against the defaults: `d=0` takes 0.33x, `d=2` takes 1.7x, `a=4` takes 2.8x, and `a=8` takes 10x. `s` has little cost (`1.3x` at `s=8`).

Compared with vszip: arguments and defaults match, except `channels` comes before `wmode` in vszip.

## Examples

```python
# Denoise luma and chroma separately on a 4:2:0 clip
denoised = core.vsfeel.NLMeans(clip, h=0.6, channels="Y")
denoised = core.vsfeel.NLMeans(denoised, h=0.4, channels="UV")
```

In vs-jetpack, `nl_means` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
