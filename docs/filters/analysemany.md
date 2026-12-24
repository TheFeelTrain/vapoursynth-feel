# AnalyseMany

Motion search: finds where every block of a frame was in the frames before and after, for [Degrain](degrain.md).

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.AnalyseMany(clip super[,    # from Super
    int     radius=1,               # how many frames before and after to look at, 1..25
    int     refine=0,               # then halve the blocks this many times, to follow small things too
    int[]   blksize,                # block size: 8, 16, 32, or 64, square; default: as in Super
    int[]   overlap,                # overlap, only half of blksize so far; default: as in Super
    int     mvlambda=1000,          # penalty for vectors that differ from those of the neighbors
    int     satd=0,                 # 1 = compare with SATD (Hadamard transform) instead of SAD; slower
    int     chroma=1,               # 0 = compare luma only
    int     thsad=200,              # with refine: SAD above which a halved block is searched again
    int     badsad=10000,           # SAD above which a wider search starts,
    int     badrange=24,            #   up to this many pixels
    # The rest is for fine-tuning and works as in MVUtensils.
    int     levels=0, int searchparam=2, int pelsearch=2, int delta=1, int lsad=400, int plevel=1,
    int     globalmv=1, int pnew=25, int pzero=pnew, int pglobal=0, int meander=1,
    int     search=2, int trymany=0])
```

- Pass the arguments by name. Their order is that of MVUtensils, not the one above.
- A larger `mvlambda` gives a steadier vector field in flat areas and noise, but can miss small moving objects.
- `thsad` and `badsad` are on the scale of [Degrain](degrain.md)'s `thsad`: SAD per 8x8 pixels in 8 bit.
- The blocks of the last `refine` step can't be smaller than 8.
- `search` and `trymany` only take these values so far.

## Examples

```python
# Blocks of 32, then 16, then 8
prepared = core.vsfeel.Super(clip, blksize=32, overlap=16)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```
