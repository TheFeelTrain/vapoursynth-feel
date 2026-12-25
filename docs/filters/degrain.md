# Degrain

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Temporal denoiser using [motion compensation](https://en.wikipedia.org/wiki/Motion_compensation): averages each block with matching blocks in neighboring frames, excluding poor matches and frames across scene changes.

[`vsfeel.feel_degrain`](../functions/feel_degrain.md) runs all steps in one call.

```python
core.vsfeel.Degrain(clip clip,
    clip    vectors[,               # motion vectors from AnalyseMany or Recalculate
    int     radius,                 # temporal radius in frames; default: all frames in vectors
    int[]   thsad=[400, 400],       # soft SAD threshold for averaging a block (luma, chroma)
    int[]   thsad2=thsad,           # threshold for the farthest frames; interpolated in between
    int[]   planes,                 # planes to process; default: all
    float[] limit,                  # max change per pixel (luma, chroma); default: unlimited
    int[]   weights,                # per-frame weights; default: equal
    int     thscd1=400,             # block SAD above which a block counts as changed, 0..16320
    float   thscd2=51.0,            # percentage of changed blocks for a scene change, 0..100
    clip    center])                # clip to denoise, using neighboring frames from clip
```

- Accepts gray and YUV clips.
- `thsad`, `thsad2`, and `thscd1` are sums of absolute differences (SAD) normalized to an 8x8 block on an 8-bit scale, regardless of clip format or block size.
- Neighboring blocks receive less weight as their SAD approaches `thsad`. Raising `thsad` removes more noise, but blurs areas where motion tracking misses.
- `limit` uses the clip's native sample scale: in 16-bit integer, `256` equals one 8-bit step.
- `weights` takes `2 * radius + 1` non-negative integers, ordered from the last frame to the first with the current frame in the middle. Values are relative weights, and `0` excludes a frame.
- `vectors` must come from [AnalyseMany](analysemany.md) or [Recalculate](recalculate.md). Vectors from [Analyse](analyse.md) or other plugins are rejected.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=1)
denoised = core.vsfeel.Degrain(clip, vectors, thsad=300)
```
