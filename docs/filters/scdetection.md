# SCDetection

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Finds scene changes from motion vectors and marks them in the frame properties `_SceneChangePrev` and `_SceneChangeNext`. Filters such as `std.AverageFrames` read these.

```python
core.vsfeel.SCDetection(
    clip clip,
    clip vectors[,
    int thscd1=400,
    float thscd2=51.0]
)
```

`_SceneChangePrev` is `1` in the first frame of a scene and `_SceneChangeNext` in the last one, also at both ends of the clip. In all other frames they are `0`.

## Parameters

- ### `clip`
    (clip): Clip that gets the properties, in any format. Its frames do not change, and it stays on the GPU or in RAM.
- ### `vectors`
    (clip): Motion vectors. Those from [AnalyseMany](analysemany.md) set both properties. Those from [Analyse](analyse.md) set one: `_SceneChangeNext` with a positive `delta`, `_SceneChangePrev` with a negative one.
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): `thscd1` is the difference that marks a block as changed, on the scale of `thsad` in [Degrain](degrain.md), and `thscd2` is the percentage of changed blocks that makes a scene change.

## Examples

```python
# Average each frame with its neighbors, but not across scene changes
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=1)
clip = core.vsfeel.SCDetection(clip, vectors)
smooth = core.std.AverageFrames(clip, weights=[1, 2, 1], scenechange=1)
```
