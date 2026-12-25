# Super

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Prepares a clip for motion search in [AnalyseMany](analysemany.md) or [Analyse](analyse.md), building padded frames, half-pixel planes, and coarse downscaled levels.

```python
core.vsfeel.Super(clip clip,
    int[]   blksize,                # motion search block size: 8, 16, 32, or 64
    int[]   overlap[,               # block overlap; must be half of blksize
    int[]   pad=[16, 16],           # border padding in pixels, 1..1024; vectors can point into it
    int     pel=2,                  # subpixel vector precision (half-pixel); only 2 is supported
    int     sharp=2,                # subpixel interpolation mode; only 2 is supported
    int     rfilter=1,              # downscaling filter for coarse levels; only 1 is supported
    int     onelevel=0])            # 1 = omit coarse levels (sufficient for Recalculate)
```

- Accepts gray and YUV clips.
- Blocks must be square, so give `blksize` as one value.
- `pad` accepts one value or `[horizontal, vertical]`. [Degrain](degrain.md) requires `pad` of at least 10.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```
