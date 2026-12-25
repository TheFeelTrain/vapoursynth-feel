# EdgeCleaner

Vulkan version of `edge_cleaner` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu.

Cleans light ringing and edge artifacts alongside lines by slightly warping pixels toward them.

```python
core.vsfeel.EdgeCleaner(clip clip[,
    int     strength=5,         # warp strength, -128..127; higher values also thin lines
    int     rmode=17,           # Repair mode limiting output to source, 0..24 or 26..28
    int     hot=0,              # 1 = extra limiting pass where edges get too strong
    int     smode=0,            # 1 = warp harder, then restore fine detail
    clip    edgemask,           # mask of edges to protect; default: built with Prewitt
    int[]   planes=0])          # planes to process; default: luma only
```

- Also accepts 8- to 15-bit integer clips.
- `rmode` uses the modes of [Repair](repair.md) (plus modes `26` to `28`).
- `smode=1` adds `4` to `strength` internally, capping the allowed `strength` input at `123` instead of `127`.
- `edgemask` must match the format, dimensions, and frame count of `clip`. Pixels where `edgemask` exceeds `32` (on an 8-bit scale) keep the source unchanged. The filter blurs the mask slightly on its own, so threshold out weak edges first as in the second snippet below.

## Examples

```python
# Stronger cleanup on all planes
cleaned = core.vsfeel.EdgeCleaner(clip, strength=10, planes=[0, 1, 2])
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
