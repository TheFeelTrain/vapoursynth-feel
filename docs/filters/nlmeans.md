# NLMeans

Denoiser that replaces every pixel with a weighted average of the pixels in a search window, weighted by how similar the [patches around them](https://en.wikipedia.org/wiki/Non-local_means) are.

Vulkan version of [KNLMeansCL](https://github.com/Khanattila/KNLMeansCL) by Khanattila.

```python
core.vsfeel.NLMeans(clip clip[,
    int     d=1,                    # temporal radius in frames, 0..16; 0 = spatial only
    int     a=2,                    # radius of the search window in pixels, 1..64
    int     s=4,                    # radius of the patches that are compared, 0..8
    float   h=1.2,                  # filtering strength, above 0; the same at every bit depth
    int     wmode=0,                # weighting function of the patch distance, 0..3, see below
    float   wref=1.0,               # weight of the pixel itself, relative to the best match, 0 or more
    string  channels="auto",        # planes to process, with one patch distance for all of them
    clip    rclip])                 # weights computed from this clip, values still from clip
```

- `channels`: `"Y"`, `"UV"`, `"YUV"` (4:4:4 only), or `"RGB"`. `"auto"` is `"RGB"` for RGB clips and `"Y"` for all others, so it leaves the chroma of a YUV clip alone. For subsampled clips, run it with `"Y"` and then with `"UV"`.
- `wmode`, with `x` for the patch distance: 0 = `exp(-x)`, 1 = `max(1 - x, 0)`, 2 = `max(1 - x, 0) ** 2`, 3 = `max(1 - x, 0) ** 8`.
- Time per frame against the default: `d=0` a third, `d=2` 1.7x, `a=4` 2.8x, `a=8` 10x. `s` hardly matters: 1.3x at 8.
- `rclip` needs the format, size, and length of `clip`.
- vszip has the same arguments and defaults, but `channels` comes before `wmode` there.

## Examples

```python
# Luma and chroma of a 4:2:0 clip
denoised = core.vsfeel.NLMeans(clip, h=0.6, channels="Y")
denoised = core.vsfeel.NLMeans(denoised, h=0.4, channels="UV")
```

In vs-jetpack, `nl_means` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
