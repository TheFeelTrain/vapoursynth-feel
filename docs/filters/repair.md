# Repair

Limits each pixel of a filtered clip to what is around the same place in another clip, usually the source. This takes back what the filter did too much.

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s Repair by adworacz. Original Avisynth version by Kassandro.

```python
core.vsfeel.Repair(clip clip,
    clip    repair[,                # the other clip; also accepted as repairclip, zsmooth's name
    int[]   mode=3,                 # how to limit, 0..24, see below; 0 = not at all
    int[]   planes])                # planes to process; default: all
```

`repair` needs the format, size, and length of `clip`. `mode` takes one value for all planes or one per plane. The modes look at the 3x3 pixels around the same place in it:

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

[ContraSharp](contrasharp.md), [EdgeCleaner](edgecleaner.md), and [HQDering](hqdering.md) have Repair built in, with three more modes from vs-jetpack. 26 is like 17, but its pairs are neighbors that lie next to each other. 27 and 28 use these and the opposite pairs.

## Examples

```python
blurred = core.vsfeel.GaussBlur(clip, sigma=1.5)
repaired = core.vsfeel.Repair(blurred, clip, mode=1)
```
