# Recalculate

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Refines motion vectors from [AnalyseMany](analysemany.md) or [Analyse](analyse.md) using smaller blocks for finer tracking. Using `refine` inside [AnalyseMany](analysemany.md) does the same work faster.

```python
core.vsfeel.Recalculate(
    clip super,
    clip vectors[,
    int thsad=200,
    bool smooth=True,
    int[] blksize,
    int search=2,
    int searchparam=2,
    int mvlambda=1000,
    bool chroma=True,
    int pnew=25,
    int[] overlap,
    bool meander=True,
    bool satd=False]
)
```

## Parameters

- ### `super`
    (clip): Prepared clip from [Super](super.md). You can reuse the one the vectors were made with. If it is too small for the new blocks, the error message tells you to make a new one.
- ### `vectors`
    (clip): Motion vectors from [AnalyseMany](analysemany.md) or [Analyse](analyse.md).
- ### `thsad`
    (int, default: 200): Re-searches any new smaller block whose match error is above this limit instead of reusing its existing vector.
- ### `smooth`
    (bool, default: `True`): Set to `True` to start from blended neighboring vectors, or `False` to copy the nearest block's vector.
- ### `blksize`
    (int[], default: from `Super`): New square block size (`8`, `16`, `32`, `64`, or `128`).
- ### `overlap`
    (int[], default: from `Super`): Block overlap in pixels, up to half of `blksize`. Pass it together with a smaller `blksize`.
- ### `mvlambda`
    (int, default: 1000): Keeps neighboring vectors pointing in similar directions.
- ### `chroma`
    (bool, default: `True`): Set to `False` to search luma (brightness) only and ignore chroma (color).
- ### `satd`
    (bool, default: `False`): Set to `True` to score block matches with SATD (a transform-based check) instead of plain pixel differences (SAD). Runs slower.
- ### `search`, `searchparam`
    (int, defaults: 2, 2): How to search and how far, like `search` and `pelsearch` in [AnalyseMany](analysemany.md).
- ### `pnew`, `meander`
    (int / bool, defaults: 25, `True`): Fine-tuning parameters matching MVUtensils.

See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
vectors = core.vsfeel.Recalculate(prepared, vectors, blksize=8, overlap=4)
denoised = core.vsfeel.Degrain(clip, vectors)
```
