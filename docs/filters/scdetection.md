# SCDetection

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Detects scene cuts from motion vectors and marks them with the frame properties `_SceneChangePrev` and `_SceneChangeNext`, which filters such as `std.AverageFrames` use to avoid blending across cuts.

```python
core.vsfeel.SCDetection(
    clip clip,
    clip vectors[,
    int thscd1=400,
    float thscd2=51.0]
)
```

With the default `delta=1`, `_SceneChangePrev` is `1` on the first frame of each scene (including the first frame of the clip), and `_SceneChangeNext` is `1` on the last frame of each scene (including the last frame of the clip). With a larger `delta`, that many frames are marked at each scene boundary instead (for example, the first two and last two frames with `delta=2`). All other frames get `0`.

## Parameters

- ### `clip`
    (clip): Clip to tag with the properties, in any format. Its pixels are unchanged, and it stays on the GPU or in RAM.
- ### `vectors`
    (clip): Motion vectors. Vectors from [AnalyseMany](analysemany.md) set both properties; vectors from [Analyse](analyse.md) set `_SceneChangeNext` when `delta` is positive and `_SceneChangePrev` when `delta` is negative.
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): Scene-change detection limits. `thscd1` is the block difference (on the same scale as `thsad` in [Degrain](degrain.md)) that counts a block as changed, and `thscd2` is the percentage of changed blocks that triggers a scene change.

## Examples

```python
# Average each frame with its neighbors, without blending across scene changes
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=1)
clip = core.vsfeel.SCDetection(clip, vectors)
smooth = core.std.AverageFrames(clip, weights=[1, 2, 1], scenechange=1)
```
