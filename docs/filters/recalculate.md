# Recalculate

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Refines motion vectors from [AnalyseMany](analysemany.md) or [Analyse](analyse.md) using smaller blocks for finer motion tracking. Using `refine` inside [AnalyseMany](analysemany.md) does the same work faster.

```python
core.vsfeel.Recalculate(clip super, clip vectors[,
    int     thsad=200,              # SAD above which a new block is re-searched instead of reused
    int     smooth=1,               # 1 = seed from interpolated vectors; 0 = nearest block's vector
    int[]   blksize,                # new block size: 8, 16, 32, or 64; default: from Super
    int[]   overlap,                # block overlap, up to half of blksize; default: from Super
    int     mvlambda=1000,          # coherence penalty for vectors differing from neighbors
    int     satd=0,                 # 1 = match with SATD (Hadamard) instead of SAD; slower
    int     chroma=1,               # 0 = search luma only
    # Remaining fine-tuning parameters work as in MVUtensils.
    int     searchparam=2, int pnew=25, int meander=1, int search=2])
```

Pass arguments by name. Positional order follows MVUtensils, not the listing above. [Degrain](degrain.md) requires `overlap` to be half of `blksize`.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
vectors = core.vsfeel.Recalculate(prepared, vectors, blksize=8, overlap=4)
denoised = core.vsfeel.Degrain(clip, vectors)
```
