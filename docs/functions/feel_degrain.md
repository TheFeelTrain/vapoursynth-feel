# feel_degrain

Vulkan version of `mc_degrain` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Removes noise across neighboring frames using motion tracking, running [Super](../filters/super.md), [AnalyseMany](../filters/analysemany.md), and [Degrain](../filters/degrain.md) in one call. It is a Python function that needs vs-jetpack. Without vs-jetpack, call those three filters yourself.

```python
vsfeel.feel_degrain(
    clip,
    vectors=None,
    prefilter=None,
    mfilter=None,
    preset=MVToolsPreset.HQ_SAD,
    tr=1,
    blksize=16,
    overlap_div=2,
    refine=1,
    thsad=400,
    thsad2=None,
    thsad_recalc=None,
    limit=None,
    thscd=None,
    export_globals=False,
    planes=None
)
```

## Parameters

- ### `vectors`
    (default: `None`): Motion vectors from an earlier `export_globals=True` call with the same or a higher `tr`, skipping motion search.
- ### `prefilter`
    (default: `None`): Prefiltered clip or function used for motion search, helpful on noisy sources. By default, the preset picks one, usually [prefilter_to_full_range](prefilter_to_full_range.md).
- ### `mfilter`
    (default: `None`): Clip or function replacing the current frame. It is averaged with matching blocks, or used alone where none match.
- ### `preset`
    (default: `MVToolsPreset.HQ_SAD`): Motion search preset. Any `pel`, `sharp`, `rfilter`, `search`, and `trymany` settings in it must be supported by [Super](../filters/super.md) and [AnalyseMany](../filters/analysemany.md).
- ### `tr`
    (int, default: 1, range: 1..25): How many frames before and after the current one to use.
- ### `blksize`
    (int, default: 16, values: 8, 16, 32, 64, or 128): Starting block size in pixels. Larger blocks run faster, especially on the GPU, but track fine motion less closely.
- ### `overlap_div`
    (int, default: 2, or two values): Which part of a block overlaps the next one: `2` is a half (the most), `4` a quarter, and `0` none. Less overlap runs faster.
- ### `refine`
    (int, default: 1): How many times to split blocks in half after the first search. The last blocks must be 8x8 or larger, so the most is `0` with `blksize=8`, `1` with `16`, and `2` with `32`. `mc_degrain` goes on to 4x4 blocks, so `mc_degrain(clip, blksize=8)` needs `refine=0` here, and the result is not the same.
- ### `thsad`, `thsad2`
    (defaults: 400, `thsad`): How different a neighboring block can be and still get averaged in, as one value or `(luma, chroma)` (brightness and color). Higher values remove more noise, and `thsad2` sets the limit for the farthest frames when `tr` is above `1`.
- ### `thsad_recalc`
    (default: `thsad / 2`): Match error above which refined blocks are searched again.
- ### `limit`
    (default: `None`, range: > 0): Largest allowed change per pixel on an 8-bit scale, as one value or `(luma, chroma)`.
- ### `thscd`
    (default: `None`): Scene-change limits. See `thscd1` and `thscd2` in [Degrain](../filters/degrain.md).
- ### `export_globals`
    (bool, default: `False`): Set to `True` to return `(denoised, vectors)` for reuse in another call or in [feel_clamp](feel_clamp.md).
- ### `planes`
    (default: `None`): Which planes to process. Defaults to all planes.

Accepts gray and YUV clips. Performs best with large block sizes. At the defaults and 1080p, `mc_degrain` on a Core Ultra 9 285K (22 of its 24 threads) was faster than RTX 50 cards only with very strong noise, but faster than an RTX 3060, RTX 2080 Ti, or Radeon 8060S from moderate grain on.

## Examples

```python
import vsfeel

# Search with 64x64 blocks, then refine through 32, 16, and 8
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)

# On noisy sources, search for motion in a denoised clip
clip = core.std.GPUUpload(clip)  # upload once, because both calls read it
search = core.vsfeel.DFTTest(clip, sigma=16, tbsize=1)
denoised = vsfeel.feel_degrain(clip, prefilter=search, tr=2, blksize=64, refine=3)
```

The result is also a good guide for other denoisers, as in [BM3D's example](../filters/bm3d.md#examples).

## Instead of vs-jetpack's mc_degrain

```python title="vs-jetpack"
from vsdenoise import mc_degrain

denoised = mc_degrain(clip, tr=2, blksize=32, refine=2)
```

```python title="vsfeel"
import vsfeel

denoised = vsfeel.feel_degrain(clip, tr=2, blksize=32, refine=2)
```

Integer clips match the original output exactly. In float clips, a few blocks can differ slightly.
