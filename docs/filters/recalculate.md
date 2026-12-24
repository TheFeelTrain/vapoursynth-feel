# Recalculate

Recalculates the vectors of [AnalyseMany](analysemany.md) with smaller blocks. `refine` does the same inside AnalyseMany, and faster.

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.Recalculate(clip super, clip vectors[,
    int     thsad=200,              # SAD above which a new block is searched again, not only taken over
    int     smooth=1,               # 1 = start from interpolated old vectors, 0 = from those of the nearest block
    int[]   blksize,                # size of the new blocks: 8, 16, 32, or 64; default: as in Super
    int[]   overlap,                # how much they overlap, up to half; default: as in Super
    int     mvlambda=1000,          # penalty for vectors that differ from those of the neighbors
    int     satd=0,                 # 1 = compare with SATD (Hadamard transform) instead of SAD; slower
    int     chroma=1,               # 0 = compare luma only
    # As in MVUtensils
    int     searchparam=2, int pnew=25, int meander=1, int search=2])
```

Pass the arguments by name, their order is that of MVUtensils. [Degrain](degrain.md) needs an `overlap` of half of `blksize`.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
vectors = core.vsfeel.Recalculate(prepared, vectors, blksize=8, overlap=4)
denoised = core.vsfeel.Degrain(clip, vectors)
```
