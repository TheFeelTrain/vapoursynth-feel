# AnalyseMany

Multi-frame motion search that tracks each block across preceding and following frames to produce motion vectors for [Degrain](degrain.md).

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.AnalyseMany(clip super[,    # prepared clip from Super
    int     radius=1,               # temporal search radius in frames, 1..25
    int     refine=0,               # times to halve block size for finer motion tracking
    int[]   blksize,                # square block size: 8, 16, 32, or 64; default: from Super
    int[]   overlap,                # block overlap; must be half of blksize; default: from Super
    int     mvlambda=1000,          # coherence penalty for vectors differing from neighbors
    int     satd=0,                 # 1 = match with SATD (Hadamard) instead of SAD; slower
    int     chroma=1,               # 0 = search luma only
    int     thsad=200,              # with refine: SAD above which halved blocks are re-searched
    int     badsad=10000,           # SAD threshold to trigger a wider search,
    int     badrange=24,            #   up to this many pixels
    # Remaining fine-tuning parameters work as in MVUtensils.
    int     levels=0, int searchparam=2, int pelsearch=2, int delta=1, int lsad=400, int plevel=1,
    int     globalmv=1, int pnew=25, int pzero=pnew, int pglobal=0, int meander=1,
    int     search=2, int trymany=0])
```

- Pass arguments by name. Positional order follows MVUtensils, not the listing above.
- Raising `mvlambda` produces a smoother vector field in flat or noisy areas, but can miss small moving objects.
- `thsad` and `badsad` use the same scale as [Degrain](degrain.md)'s `thsad` (SAD per 8x8 block on an 8-bit scale).
- The final `refine` pass cannot shrink blocks below 8x8.
- `delta` is the step between the frames, 1 or more: `radius=2, delta=2` searches 2 and 4 frames before and after.
- `search` and `trymany` currently accept only their default values (`2` and `0`).

## Examples

```python
# Refine from 32x32 down to 16x16 and 8x8 blocks
prepared = core.vsfeel.Super(clip, blksize=32, overlap=16)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```
