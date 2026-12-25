# feel_degrain

Vulkan version of `mc_degrain` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Motion-compensated temporal denoiser that runs [Super](../filters/super.md), [AnalyseMany](../filters/analysemany.md), and [Degrain](../filters/degrain.md) in one call.

```python
vsfeel.feel_degrain(clip,
    vectors=None,                   # motion vectors from a prior export_globals call; skips search
    prefilter=None,                 # prefiltered clip or callable used for motion search
    mfilter=None,                   # fallback clip or callable used where matches fail
    preset=MVToolsPreset.HQ_SAD,    # motion search preset
    tr=1,                           # temporal radius in frames, 1..25
    blksize=16,                     # block size: 8, 16, 32, or 64; larger = faster, less exact
    overlap_div=2,                  # overlap divisor; only 2 (half overlap) is supported
    refine=1,                       # times to halve block size, down to 8x8 minimum
    thsad=400,                      # block SAD threshold for averaging, or (luma, chroma)
    thsad2=None,                    # threshold for the farthest frames; default: thsad
    thsad_recalc=None,              # SAD threshold for re-searching refined blocks; default: thsad / 2
    limit=None,                     # max change per pixel, 0..255, or (luma, chroma)
    thscd=None,                     # scene change thresholds; see thscd1 and thscd2 in Degrain
    export_globals=False,           # True = also return motion vectors for reuse
    planes=None)                    # planes to process; default: all
```

- Accepts gray and YUV clips.
- Performs best with large block sizes. At the defaults and 1080p, `mc_degrain` on a Core Ultra 9 285K (22 of its 24 threads) was faster than RTX 50 cards only with very strong noise, but faster than an RTX 3060, RTX 2080 Ti, or Radeon 8060S from moderate grain on.
- In a `preset`, `pel`, `sharp`, `rfilter`, `search`, and `trymany` must use values supported by [Super](../filters/super.md) and [AnalyseMany](../filters/analysemany.md).

## Examples

```python
import vsfeel

# Search with 64x64 blocks, then refine through 32, 16, and 8
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)

# Use motion-compensated prefiltering as the guide clip for BM3D
clip = core.std.GPUUpload(clip)  # upload once so both calls reuse it
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=1.5, radius=1)
```

## Instead of vs-jetpack's mc_degrain

```python title="vs-jetpack"
from vsdenoise import mc_degrain

denoised = mc_degrain(clip, tr=2, blksize=32, refine=2)
```

```python title="vsfeel"
import vsfeel

denoised = vsfeel.feel_degrain(clip, tr=2, blksize=32, refine=2)
```

16-bit integer clips match the original output exactly. In float clips, a few blocks can differ slightly.
