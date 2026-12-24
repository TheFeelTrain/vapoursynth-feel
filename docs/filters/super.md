# Super

Prepares a clip for the motion search in [AnalyseMany](analysemany.md): padding, half-pixel planes, and smaller versions of the frame for the coarse levels of the search.

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.Super(clip clip,
    int[]   blksize,                # block size of the search: 8, 16, 32, or 64
    int[]   overlap[,               # how much the blocks overlap: half of blksize
    int[]   pad=[16, 16],           # padding around the frame in pixels, 1..1024; vectors can point into it
    int     pel=2,                  # precision of the vectors: half a pixel; only 2 so far
    int     sharp=2,                # interpolation of the half pixels; only 2 so far
    int     rfilter=1,              # filter for the coarse levels; only 1 so far
    int     onelevel=0])            # 1 = without the coarse levels, enough for Recalculate
```

- It takes gray and YUV clips.
- The blocks have to be square.
- `blksize`, `overlap`, and `pad` take one value, or a horizontal and a vertical one. [Degrain](degrain.md) needs a `pad` of 10 or more.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```
