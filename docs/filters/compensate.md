# Compensate

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Moves the blocks of nearby frames to where they are in the current one, using [motion compensation](https://en.wikipedia.org/wiki/Motion_compensation). Any temporal denoiser then finds the same detail in the same place in every frame.

```python
core.vsfeel.Compensate(
    clip clip,
    clip super,
    clip vectors[,
    int thsad=10000,
    float time=100.0,
    int thscd1=400,
    float thscd2=51.0,
    bool interleave=True]
)
```

## Output

- **With vectors from [AnalyseMany](analysemany.md):** `2 * radius + 1` frames for every frame of `clip`, in order of time. The middle one is the frame itself, and the others are its neighbors, moved to match it. Run a temporal denoiser on this clip, then keep the middle frames with `std.SelectEvery`.
- **With vectors from AnalyseMany and `interleave=False`:** a list with a clip for each neighbor, without `clip` itself: the next frame, the previous one, the second next, the second previous, and so on. Each clip has the length and frame rate of `clip`.
- **With vectors from [Analyse](analyse.md):** one frame for every frame of `clip`, moved to match it. Which neighbor it comes from was chosen with `delta` in Analyse.

Where there is no neighbor, or a scene cut lies in between, the output is the frame of `clip` itself.

## Parameters

- ### `super`
    (clip): Prepared clip from [Super](super.md), made from `clip` with the settings the vectors were made with. `onelevel=True` is enough.
- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md), [Analyse](analyse.md), or [Recalculate](recalculate.md).
- ### `thsad`
    (int, default: 10000): Blocks with a difference below this are moved, on an 8-bit 8x8-block scale. The others come from the current frame of `super`. The default moves nearly all blocks. Lower values, such as `400`, keep poor matches out.
- ### `time`
    (float, default: 100.0, range: 0..100): How far to move the blocks, as a percentage of their motion.
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): Scene-change detection limits. `thscd1` is the difference (same scale as `thsad`) that marks a block as changed, and `thscd2` is the percentage of changed blocks that triggers a scene change.
- ### `interleave`
    (bool, default: `True`): Set to `False` to get the neighbors as separate clips. Clips you don't use are not computed. No effect with vectors from Analyse, which give one clip either way.

Accepts gray and YUV clips with 8 to 16-bit integers, half, or 32-bit float. See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
# DFTTest over the previous, the current, and the next frame
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=1)
moved = core.vsfeel.Compensate(clip, prepared, vectors)
denoised = core.vsfeel.DFTTest(moved, sigma=4, tbsize=3)
denoised = core.std.SelectEvery(denoised, cycle=3, offsets=1)
```

With another `radius`, use `tbsize=2 * radius + 1`, `cycle=2 * radius + 1`, and `offsets=radius`.

```python
# Median of each frame and its two neighbors, which removes spots that last one frame
following, previous = core.vsfeel.Compensate(clip, prepared, vectors, interleave=False)
cleaned = core.std.Expr([clip, following, previous], "x y min x y max z min max")
```
