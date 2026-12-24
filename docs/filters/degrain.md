# Degrain

Temporal denoiser with [motion compensation](https://en.wikipedia.org/wiki/Motion_compensation): averages every block of the frame with the matching blocks in the frames before and after. Blocks without a good match are left out, and so are frames behind a scene change.

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

[`vsfeel.feel_degrain`](../functions/feel_degrain.md) does all the steps in one call.

```python
core.vsfeel.Degrain(clip clip,
    clip    vectors[,               # motion vectors from AnalyseMany
    int     radius,                 # how many frames before and after to use; default: all in vectors
    int[]   thsad=[400, 400],       # soft SAD threshold for averaging a block; luma, chroma
    int[]   thsad2=thsad,           # the same for the frames furthest away, in between it is interpolated
    int[]   planes,                 # planes to process; default: all
    float[] limit,                  # largest change of a pixel; luma, chroma; default: no limit
    int[]   weights,                # weight of each frame; default: all the same
    int     thscd1=400,             # SAD above which a block counts as changed, 0..16320
    float   thscd2=51.0,            # percentage of changed blocks that makes a scene change
    clip    center])                # denoise this clip instead, with the frames before and after in clip
```

- It takes gray and YUV clips.
- `thsad`, `thsad2`, and `thscd1` are sums of absolute differences (SAD), scaled to a block of 8x8 pixels in 8 bit, whatever the format and block size.
- Blocks count less the closer their SAD gets to `thsad`. A higher value removes more noise, but blurs more where the motion is not found well.
- `limit` is in values of the clip: in 16 bits, 256 is one step of an 8-bit clip.
- `weights` has one value for every frame used, `2 * radius + 1` of them, from the last frame to the first.
- `vectors` from other plugins don't work.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=1)
denoised = core.vsfeel.Degrain(clip, vectors, thsad=300)
```
