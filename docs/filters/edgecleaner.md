# EdgeCleaner

Vulkan version of `edge_cleaner` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu.

Cleans light ringing and halo artifacts next to lines by gently warping pixels toward them.

```python
core.vsfeel.EdgeCleaner(
    clip clip[,
    int strength=5,
    int rmode=17,
    bool hot=False,
    bool smode=False,
    clip edgemask,
    int[] planes=0]
)
```

## Parameters

- ### `strength`
    (int, default: 5, range: -128..127): How strongly pixels are warped toward lines. Higher values clean more ringing, but also thin lines. Capped at `123` when `smode=True`.
- ### `rmode`
    (int, default: 17, range: 0..24 or 26..28): [Repair](repair.md) clamping mode that limits how far the output can stray from the source.
- ### `hot`
    (bool, default: `False`): Set to `True` for an extra limiting pass where edges get too strong.
- ### `smode`
    (bool, default: `False`): Set to `True` to warp harder (adds `4` to `strength` internally), then restore fine detail.
- ### `edgemask`
    (clip, optional): Custom mask (a clip marking edges to protect). By default, built with Prewitt. Values above `32` (on an 8-bit scale) count as edges, and the filter then blurs the mask slightly, so threshold out weak edges first. Must match `clip` in format, dimensions, and frame count. The second mask of `smode=True`, for fine detail, is always built with Prewitt, whereas `edge_cleaner` uses your detector for both.
- ### `planes`
    (int[], default: 0): Which planes to process. Defaults to `0` (luma, the brightness plane, only). In vs-jetpack, `planes=None` processes all planes. Here, it is the same as leaving `planes` out, so pass `planes=[0, 1, 2]`.

Also accepts 8- to 15-bit integer clips.

## Examples

```python
# Stronger cleanup, with fine detail restored
cleaned = core.vsfeel.EdgeCleaner(clip, strength=10, smode=True)
```

## Instead of vs-jetpack's edge_cleaner

```python title="vs-jetpack"
from vsdehalo import edge_cleaner
from vsmasktools import Kirsch

cleaned = edge_cleaner(clip, strength=8, hot=True)

# Another edge mask
cleaned = edge_cleaner(clip, edgemask=Kirsch)
```

```python title="vsfeel"
from vsmasktools import Kirsch

cleaned = core.vsfeel.EdgeCleaner(clip, strength=8, hot=True)

# Another edge mask
mask = Kirsch().edgemask(clip, lthr=4 / 255)
cleaned = core.vsfeel.EdgeCleaner(clip, edgemask=mask)
```

Integer clips match the original output exactly. In float clips, about 1 in 20,000 pixels can differ from rounding.
