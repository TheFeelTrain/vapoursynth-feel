# SADMask, VectorLengthMask, OcclusionMask

Vulkan versions of the masks from [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Turn motion vectors into a full-range gray mask:

- **SADMask** is bright where a block differs from its match in the neighboring frame, usually where motion tracking failed (useful for falling back to spatial filtering or protecting those areas).
- **VectorLengthMask** is bright where motion is fast (useful for treating moving areas differently from still ones).
- **OcclusionMask** is bright where neighboring blocks move into the same spot in the other frame and one covers the other.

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

With vectors from [Analyse](analyse.md), each filter returns one mask. With vectors from [AnalyseMany](analysemany.md), it returns a list with one mask per neighbor: with the default `delta=1`, that is the next frame, the previous frame, the second next, the second previous, and so on (with a larger `delta`, steps are multiples of `delta`, such as +2, -2, +4, -4). Masks you do not use are not computed. Each mask matches the source clip's size, bit depth, and length, and is full range.

## Parameters

- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md), [Analyse](analyse.md), or [Recalculate](recalculate.md).
- ### `ml`
    (float, default: 100.0, range: > 0): Level that reaches full white in the mask. Lower values make the mask brighter and more sensitive:

    - **SADMask:** reaches white at an average difference of `ml / 4` per pixel, chroma included, on an 8-bit scale (25 at the default `100`).
    - **VectorLengthMask:** reaches white when a block moves by `ml` pixels.
    - **OcclusionMask:** reaches white when neighboring blocks move toward each other by `ml / 80` of the distance between them (1.25x at the default `100`).

- ### `gamma`
    (float, default: 1.0, range: >= 0): Adjusts the curve of mid-level values in the mask. Values above `1` darken weaker areas, and values below `1` brighten them.
- ### `time`
    (float, default: 100.0, range: 0..100): No effect in VectorLengthMask.

    - **SADMask:** places the mask along the motion path, from the neighboring frame (`0`) to the current frame (`100`). Values in between shift blocks along their motion.
    - **OcclusionMask:** controls how much of each covered area is marked.

- ### `scval`
    (float, default: 0.0): Value used for the whole frame when there is no neighbor or a scene cut lies in between, in the mask's native scale (for example, `255` for 8-bit, `65535` for 16-bit, or `1.0` for float).
- ### `thscd1`, `thscd2`
    (int / float, defaults: 400, 51.0, ranges: 0..16320, 0..100): Scene-change detection limits, as in [Compensate](compensate.md).

Accepts vectors from gray and YUV clips in 8- to 16-bit integer, half float, or 32-bit float. See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
# Pick a single neighbor from AnalyseMany, or request one directly with Analyse
masks = core.vsfeel.SADMask(vectors)  # from AnalyseMany with radius=2
previous = masks[1]
second_next = masks[2]

second_next = core.vsfeel.SADMask(core.vsfeel.Analyse(prepared, delta=2))
```

```python
# Denoise temporally, and fall back to spatial denoising where motion tracking fails in both directions
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=1)
denoised = core.vsfeel.Degrain(clip, vectors)

following, previous = core.vsfeel.SADMask(vectors, ml=40, scval=65535)  # 16-bit clip
failed = core.std.Expr([following, previous], "x y min")
alone = core.vsfeel.DFTTest(clip, sigma=8, tbsize=1)
denoised = core.std.MaskedMerge(denoised, alone, failed)
```
