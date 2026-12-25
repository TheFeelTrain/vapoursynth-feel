# Analyse

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Finds how blocks move between each frame and one neighboring frame, like [AnalyseMany](analysemany.md) for a single offset. [Degrain](degrain.md) cannot use its output because it needs motion from both past and future frames.

```python
core.vsfeel.Analyse(
    clip super[,
    int[] blksize,
    int levels=0,
    int search=2,
    int searchparam=2,
    int pelsearch=2,
    int mvlambda=1000,
    int chroma=1,
    int delta=1,
    int lsad=400,
    int plevel=1,
    int globalmv=1,
    int pnew=25,
    int pzero=pnew,
    int pglobal=0,
    int[] overlap,
    int badsad=10000,
    int badrange=24,
    int meander=1,
    int trymany=0,
    int satd=0,
    int refine=0,
    int thsad=200]
)
```

## Parameters

- ### `super`
    (clip): Prepared clip from [Super](super.md).
- ### `delta`
    (int, default: 1): Which neighbor frame to search against. `1` searches the next frame and `-1` searches the previous frame.

Accepts all other parameters of [AnalyseMany](analysemany.md) except `radius`. See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.Analyse(prepared, delta=-1)
```
