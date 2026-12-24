# Repair

Clamps each pixel of a filtered clip to the 3x3 neighborhood of the same pixel in a reference clip, usually the source, to roll back overshoot and artifacts.

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s Repair by adworacz. Original Avisynth version by Kassandro.

```python
core.vsfeel.Repair(clip clip,
    clip    repair[,                # reference clip; also accepted as repairclip (zsmooth name)
    int[]   mode=3,                 # clamping mode, 0..24, see below; 0 = skip plane
    int[]   planes])                # planes to process; default: all
```

`repair` must match the format, dimensions, and frame count of `clip`. `mode` accepts one value for all planes or one per plane. Each mode inspects the 3x3 neighborhood around the pixel in `repair`:

| `mode` | Limits the pixel to |
|---|---|
| 1-4 | ranked values of the box, from the most extreme toward the middle |
| 5-9 | one pair of opposite neighbors, together with the center: 5 takes the pair that changes the pixel least, 9 the pair with the smallest difference, 6-8 weigh both (2:1, 1:1, and 1:2) |
| 10 | the closest pixel in the box, which replaces it |
| 11-14 | like 1-4, but ranks only the 8 pixels around the center and always allows the center |
| 15, 16, 18 | one pair of opposite neighbors, chosen for the center, and the center itself: 15 and 16 weigh like 5 and 6, 18 takes the pair whose farther pixel is closest |
| 17 | the highest minimum and the lowest maximum of the four pairs, and the center itself |
| 19-21 | the center plus or minus its distance to the closest neighbor (19), the second closest (20), or the closest pair (21) |
| 22-24 | nothing: the output is the center of `repair`, limited to the pixel plus or minus the pixel's distance to the same neighbors as in 19-21 |

[ContraSharp](contrasharp.md), [EdgeCleaner](edgecleaner.md), and [HQDering](hqdering.md) include Repair internally and add three extra modes from vs-jetpack. Mode `26` works like `17` using adjacent neighbor pairs instead of opposite pairs. Modes `27` and `28` use both adjacent and opposite pairs.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)
repaired = core.vsfeel.Repair(blurred, clip, mode=1)
```
