# Degrain

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Removes noise by averaging each block with matching blocks in nearby frames using [motion compensation](https://en.wikipedia.org/wiki/Motion_compensation), skipping poor matches and scene cuts. [`vsfeel.feel_degrain`](../functions/feel_degrain.md) runs the full chain in one call.

```python
core.vsfeel.Degrain(
    clip clip,
    clip vectors[,
    int radius,
    int[] thsad=[400, 400],
    int[] thsad2=thsad,
    int[] planes,
    float[] limit,
    int[] weights,
    int thscd1=400,
    float thscd2=51.0,
    clip center,
    clip super]
)
```

## Parameters

- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md) or [Recalculate](recalculate.md). Vectors from [Analyse](analyse.md) or other plugins are rejected.
- ### `radius`
    (int, default: all frames in `vectors`): How many frames before and after the current one to average.
- ### `thsad`, `thsad2`
    (int[], defaults: `[400, 400]`, `thsad`): How different a neighboring block can be and still get averaged in, as `[luma, chroma]` (brightness and color) on an 8-bit 8x8-block scale. Higher values remove more noise, but can blur areas where motion tracking misses. With `radius` above `1`, `thsad2` sets the limit for the farthest frames, blending from `thsad` in between.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).
- ### `limit`
    (float[], default: unlimited, range: > 0): Largest allowed change per pixel, as `[luma, chroma]` in the clip's native scale (in 16-bit integer, `256` equals one 8-bit step).
- ### `weights`
    (int[], default: equal): Relative weight for each frame, given as `2 * radius + 1` non-negative integers from the last frame to the first, with the current frame in the middle. `0` excludes a neighboring frame, but the current one still fills in where blocks do not match.
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): Scene-change detection limits so frames across a cut are not blended. `thscd1` is the difference (same scale as `thsad`) that marks a block as changed, and `thscd2` is the percentage of changed blocks that triggers a scene change.
- ### `center`
    (clip, optional): Clip to denoise while pulling neighboring frames from `clip`.
- ### `super`
    (clip, optional): Clip from [Super](super.md), made from `clip` with the settings the vectors were made with. `onelevel=True` is enough. Only needed for blocks of 4, an overlap other than half, and with `pel=2` also for `sharp` `0` or `1` and a small `pad`. If it is missing, the error message shows the call that makes it.

Accepts gray and YUV clips. See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=1)
denoised = core.vsfeel.Degrain(clip, vectors, thsad=300)
```
