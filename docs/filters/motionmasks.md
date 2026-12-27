# SADMask, VectorLengthMask, OcclusionMask

Vulkan versions of the masks from [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Turn motion vectors into a gray mask:

- **SADMask** is bright where a block differs from its match in the other frame, mostly because the motion search failed there.
- **VectorLengthMask** is bright where the motion is fast.
- **OcclusionMask** is bright where neighboring blocks run into each other in the other frame, so that one covers the other.

```python
core.vsfeel.SADMask(          # or VectorLengthMask, OcclusionMask
    clip vectors[,
    float ml=100.0,
    float gamma=1.0,
    float time=100.0,
    float scval=0.0,
    int thscd1=400,
    float thscd2=51.0]
)
```

## What You Get

- **With vectors from [AnalyseMany](analysemany.md):** a list with a mask for each neighbor: the next frame, the previous one, the second next, the second previous, and so on. Masks you don't use are not computed.
- **With vectors from [Analyse](analyse.md):** one mask.

To get the mask of one neighbor, pick it from the list, or choose its distance with `delta` in Analyse:

```python
masks = core.vsfeel.SADMask(vectors)  # of AnalyseMany with radius=2
previous = masks[1]
second_next = masks[2]

second_next = core.vsfeel.SADMask(core.vsfeel.Analyse(prepared, delta=2))
```

A mask has the size, bit depth, and length of the clip the vectors were made from, and is full range.

## Parameters

- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md), [Analyse](analyse.md), or [Recalculate](recalculate.md).
- ### `ml`
    (float, default: 100.0, range: > 0): What makes the mask white. Lower values make it brighter.
    - SADMask: an average difference of `ml / 4` per pixel, chroma included, on an 8-bit scale.
    - VectorLengthMask: a motion of `ml` pixels.
    - OcclusionMask: two neighboring blocks that run into each other by `ml / 80` of the distance between them.
- ### `gamma`
    (float, default: 1.0, range: >= 0): Values above `1` darken weak parts of the mask, values below `1` brighten them.
- ### `time`
    (float, default: 100.0, range: 0..100): No effect in VectorLengthMask.
    - SADMask: where the mask lies, from the neighbor (`0`) to the frame itself (`100`). In between, its blocks move along with the motion.
    - OcclusionMask: how much of each covered area is marked.
- ### `scval`
    (float, default: 0.0): Value of the whole mask where there is no neighbor or a scene cut lies in between, on the scale of the mask, such as `255` for 8-bit clips, `65535` for 16-bit clips, and `1.0` for float clips.
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): Scene-change limits, as in [Compensate](compensate.md).

Accepts vectors of gray and YUV clips with 8 to 16-bit integers, half, or 32-bit float. See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
# Denoise over time. Where the motion search failed in both directions, denoise each frame alone.
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=1)
denoised = core.vsfeel.Degrain(clip, vectors)

following, previous = core.vsfeel.SADMask(vectors, ml=40, scval=65535)  # 16-bit clip
failed = core.std.Expr([following, previous], "x y min")
alone = core.vsfeel.DFTTest(clip, sigma=8, tbsize=1)
denoised = core.std.MaskedMerge(denoised, alone, failed)
```
