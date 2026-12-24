# EdgeCleaner

Removes the faint dirt and ringing right beside lines by pulling the picture a little towards them.

Vulkan version of `edge_cleaner` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu.

```python
core.vsfeel.EdgeCleaner(clip clip[,
    int     strength=5,         # how far it pulls, -128..127; higher values also thin the lines
    int     rmode=17,           # Repair mode that keeps the result close to the source, 0..24 or 26..28
    int     hot=0,              # 1 = limit the result once more, where edges come out too strong
    int     smode=0,            # 1 = pull harder, then put small details back
    clip    edgemask,           # which edges stay as they are; default: found with Prewitt
    int[]   planes=0])          # planes to process; default: luma only
```

- It also takes integer clips with 8 to 15 bits.
- The modes of `rmode` are those of [Repair](repair.md).
- `smode=1` adds 4 to `strength`, so the highest value you can give is then 123 instead of 127.
- `edgemask` needs the format, size, and length of `clip`. Where the mask is brighter than 32 of 255, the source stays as it is. The filter blurs the mask a little itself. Remove weak edges from it first, as in the second snippet below.

## Examples

```python
# Stronger, on all planes
cleaned = core.vsfeel.EdgeCleaner(clip, strength=10, planes=[0, 1, 2])
```

## Instead of vs-jetpack's edge_cleaner

```python
from vsmasktools import Kirsch

# vsdehalo.edge_cleaner(clip, strength=8, hot=True)
cleaned = core.vsfeel.EdgeCleaner(clip, strength=8, hot=True)

# vsdehalo.edge_cleaner(clip, edgemask=Kirsch)
cleaned = core.vsfeel.EdgeCleaner(clip, edgemask=Kirsch().edgemask(clip, lthr=4 / 255))
```

Integer clips give the same output. In float clips about 1 in 20,000 pixels can differ, because of rounding.
