# Recalculate

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Refines motion vectors from [AnalyseMany](analysemany.md) or [Analyse](analyse.md) using smaller blocks for finer tracking. Using `refine` inside [AnalyseMany](analysemany.md) does the same work faster.

```python
core.vsfeel.Recalculate(
    clip super,
    clip vectors[,
    int thsad=200,
    int smooth=1,
    int[] blksize,
    int search=2,
    int searchparam=2,
    int mvlambda=1000,
    int chroma=1,
    int pnew=25,
    int[] overlap,
    int meander=1,
    int satd=0]
)
```

## Parameters

- ### `super`
    (clip): Prepared clip from [Super](super.md). If it does not fit the new blocks, make one with the same `blksize` and `overlap`.
- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md) or [Analyse](analyse.md).
- ### `thsad`
    (int, default: 200): Re-searches any new smaller block whose match error is above this limit instead of reusing its existing vector.
- ### `smooth`
    (int, default: 1): Set to `1` to start from blended neighboring vectors, or `0` to copy the nearest block's vector.
- ### `blksize`
    (int[], default: from `Super`): New square block size (`8`, `16`, `32`, `64`, or `128`).
- ### `overlap`
    (int[], default: from `Super`): Block overlap in pixels, up to half of `blksize` ([Degrain](degrain.md) requires half of it). Pass it together with a smaller `blksize`.
- ### `mvlambda`
    (int, default: 1000): Keeps neighboring vectors pointing in similar directions.
- ### `chroma`
    (int, default: 1): Set to `0` to search luma (brightness) only and ignore chroma (color).
- ### `satd`
    (int, default: 0): Set to `1` to score block matches with SATD (a transform-based check) instead of plain pixel differences (SAD). Runs slower.
- ### `search`, `searchparam`
    (int, defaults: 2, 2): How to search and how far, like `search` and `pelsearch` in [AnalyseMany](analysemany.md).
- ### `pnew`, `meander`
    (int, defaults: 25, 1): Fine-tuning parameters matching MVUtensils.

See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
vectors = core.vsfeel.Recalculate(prepared, vectors, blksize=8, overlap=4)
denoised = core.vsfeel.Degrain(clip, vectors)
```
