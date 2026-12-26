# feel_clamp

Vulkan version of `mc_clamp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Limits a filtered clip to the range of its source: each pixel stays between the lowest and highest source values at that spot across the current frame and its motion-aligned neighbors. That way a strong sharpener adds almost no halos.

It is a Python function that needs vs-jetpack and takes motion vectors from [feel_degrain](feel_degrain.md) or [AnalyseMany](../filters/analysemany.md).

```python
vsfeel.feel_clamp(
    flt,
    src,
    vectors,
    clamp=0,
    tr=None,
    thsad=None,
    time=None,
    thscd=None
)
```

## Parameters

- ### `flt`, `src`
    (clips): Filtered clip and its source, in the same format and size.
- ### `vectors`
    (clip): Motion vectors of the source or of the clip it was made from, from [feel_degrain](feel_degrain.md) with `export_globals=True` or from [AnalyseMany](../filters/analysemany.md). With vectors from [Analyse](../filters/analyse.md), only that one neighbor counts.
- ### `clamp`
    (float, default: 0, range: >= 0): How far pixels may go past the range on an 8-bit scale, as one value or `(below, above)`.
- ### `tr`
    (int, default: all frames in `vectors`, range: 1..12): How many frames before and after the current one to use. More frames make the range wider. Vectors with a radius above 12 need a value here.
- ### `thsad`
    (int, default: 10000): Maximum block difference (on [Degrain](../filters/degrain.md)'s scale) for a neighbor block to be used. For poorer matches, the source's block is used.
- ### `time`
    (float, default: 100.0, range: 0..100): How far to move the blocks, as a percentage of their motion.
- ### `thscd`
    (default: `None`): Scene-change limits; see `thscd1` and `thscd2` in [Compensate](../filters/compensate.md). If every neighbor counts as a scene change, for example with heavy noise, only the range of `src` itself is left, which undoes the filter with `clamp=0`. Raise the first limit if that happens.

Accepts gray and YUV clips in 8- to 16-bit integer, half float, or 32-bit float.

## Examples

```python
import vsfeel

# Denoise, sharpen strongly, then limit the halos
denoised, vectors = vsfeel.feel_degrain(clip, tr=2, export_globals=True)
sharp = core.vsfeel.Unsharpen(denoised)
sharp = vsfeel.feel_clamp(sharp, denoised, vectors, clamp=1)
```

## Instead of vs-jetpack's mc_clamp

```python title="vs-jetpack"
from vsdenoise import mc_clamp, mc_degrain

denoised, mv = mc_degrain(clip, tr=2, export_globals=True)
clamped = mc_clamp(filtered, clip, mv, clamp=1)
```

```python title="vsfeel"
import vsfeel

denoised, vectors = vsfeel.feel_degrain(clip, tr=2, export_globals=True)
clamped = vsfeel.feel_clamp(filtered, clip, vectors, clamp=1)
```

Integer clips match the original output exactly. Float clips can differ in a few blocks because their vectors can.
