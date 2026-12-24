# feel_degrain

`mc_degrain` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) on the GPU. It removes noise and grain by averaging every block of the frame with the same block in the frames before and after, wherever it moved. The filters behind it are [Super](../filters/super.md), [AnalyseMany](../filters/analysemany.md) and [Degrain](../filters/degrain.md).

```python
vsfeel.feel_degrain(clip,
    vectors=None,                   # motion from an earlier call with export_globals; skips the search
    prefilter=None,                 # clip, or a function that makes one, to search the motion in
    mfilter=None,                   # the same for what is used where no good match was found
    preset=MVToolsPreset.HQ_SAD,    # settings for the search
    tr=1,                           # how many frames before and after are averaged, 1..25
    blksize=16,                     # size of the blocks: 8, 16, 32, or 64; larger = faster, less exact
    overlap_div=2,                  # only 2, an overlap by half
    refine=1,                       # then halve the blocks this many times, down to 8 at least
    thsad=400,                      # how much a block may differ and still be averaged; or (luma, chroma)
    thsad2=None,                    # the same for the frames furthest away; default: thsad
    thsad_recalc=None,              # search again where a halved block matches worse; default: thsad / 2
    limit=None,                     # largest change of a pixel, 0..255; or (luma, chroma)
    thscd=None,                     # when a frame counts as a scene change, see thscd1 and thscd2 of Degrain
    export_globals=False,           # also return the motion, for vectors
    planes=None)                    # planes to process; default: all
```

- It takes gray and YUV clips.
- It is fastest with large blocks. With small blocks and strong noise, `mc_degrain` on a fast CPU can be faster.
- `pel`, `sharp`, `rfilter`, `search`, and `trymany` in a `preset` only work with the values that [Super](../filters/super.md) and [AnalyseMany](../filters/analysemany.md) take.

## Examples

```python
import vsfeel

# Search with blocks of 64, then of 32, 16, and 8
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)

# Let BM3D do the denoising, and use the result only to show it what is picture and what is noise
clip = core.std.GPUUpload(clip)  # once, or both calls copy it to the GPU
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=1.5, radius=1)
```

## Instead of vs-jetpack's mc_degrain

```python
import vsfeel

# vsdenoise.mc_degrain(clip, tr=2, blksize=32, refine=2)
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=32, refine=2)
```

16-bit clips give the same output. In float clips a few blocks can come out slightly different.
