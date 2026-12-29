# AnalyseMany

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Tracks how blocks move across nearby past and future frames to produce motion vectors for [Degrain](degrain.md). Use it after [Super](super.md) when building a motion-compensated denoising chain. [`vsfeel.feel_degrain`](../functions/feel_degrain.md) runs the full chain in one call.

```python
core.vsfeel.AnalyseMany(
    clip super[,
    int[] blksize,
    int levels=0,
    int search=2,
    int searchparam=2,
    int pelsearch=2,
    int mvlambda=1000,
    bool chroma=True,
    int delta=1,
    int lsad=400,
    int plevel=1,
    bool globalmv=True,
    int pnew=25,
    int pzero=pnew,
    int pglobal=0,
    int[] overlap,
    int badsad=10000,
    int badrange=24,
    bool meander=True,
    bool trymany=False,
    bool satd=False,
    int refine=0,
    int thsad=200,
    int radius=1]
)
```

## Parameters

- ### `super`
    (clip): Prepared clip from [Super](super.md).
- ### `blksize`
    (int[], default: from `Super`): Square block size (`8`, `16`, `32`, `64`, or `128`).
- ### `overlap`
    (int[], default: from `Super`): Block overlap in pixels, from `0` to half of `blksize`. Less overlap means fewer blocks and a faster search.
- ### `mvlambda`
    (int, default: 1000): Keeps neighboring motion vectors pointing in similar directions. Raising it gives smoother motion in flat or noisy areas, but can miss small moving objects.
- ### `chroma`
    (bool, default: `True`): Set to `False` to track motion using luma (brightness) only and ignore chroma (color).
- ### `delta`
    (int, default: 1, range: >= 1): Step in frames between searched neighbors. For example, `radius=2, delta=2` searches 2 and 4 frames before and after.
- ### `badsad`
    (int, default: 10000, range: >= 1000): Match error that triggers a wider search, on the same scale as [Degrain](degrain.md)'s `thsad`.
- ### `badrange`
    (int, default: 24, range: 0..64): Search distance in pixels used when `badsad` triggers a wider search.
- ### `satd`
    (bool, default: `False`): Set to `True` to score block matches with SATD (a transform-based check) instead of plain pixel differences (SAD). Runs slower.
- ### `refine`
    (int, default: 0): How many times to split blocks in half for finer motion tracking. The last split must not go below 8x8. Needs an `overlap` of half.
- ### `thsad`
    (int, default: 200): Used with `refine`. Split blocks whose match error is above this limit are searched again. The limit is on the same scale as [Degrain](degrain.md)'s `thsad`.
- ### `radius`
    (int, default: 1, range: 1..25): How many frames before and after the current one to search.
- ### `search`
    (int, default: 2): How to search at full size. `2` follows hexagons to the best match, `1` tries every vector in range, and `3` first looks further out in a coarse pattern. With noise, `1` and `3` are much slower than `2`, and often slower than MVUtensils on a fast CPU.
- ### `pelsearch`
    (int, default: 2, range: 1..16): How far `search` goes. With `search=1`, at most `4`.
- ### `levels`, `searchparam`, `lsad`, `plevel`, `globalmv`, `pnew`, `pzero`, `pglobal`, `meander`
    (int / bool, defaults: 0, 2, 400, 1, `True`, 25, `pnew`, 0, `True`): Fine-tuning parameters matching MVUtensils.
- ### `trymany`
    (bool, default: `False`): Accepts only its default value.

See also [Differences from MVUtensils](super.md#differences-from-mvutensils).

## Examples

```python
# Refine from 32x32 down to 16x16 and 8x8 blocks
prepared = core.vsfeel.Super(clip, blksize=32, overlap=16)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2, refine=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```
