# Repair

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s Repair by adworacz. Original Avisynth version by Kassandro.

Clamps each pixel of a filtered clip to the 3x3 neighborhood of that pixel in a reference clip (usually the original source) to undo overshoot and artifacts.

```python
core.vsfeel.Repair(
    clip clip,
    clip repair[,
    int[] mode=3,
    int[] planes]
)
```

## Parameters

- ### `repair`
    (clip): Reference clip (also accepted as `repairclip`, the zsmooth name). Must match `clip` in format, dimensions, and frame count.
- ### `mode`
    (int[], default: 3, range: 0..24 or 26..28): Clamping mode for the 3x3 box around each pixel in `repair` (`0` skips a plane). Takes one value for all planes or one per plane.

    | `mode` | Limits the pixel to |
    |---|---|
    | `1`-`4` | Ranked values of the box, from the most extreme toward the middle |
    | `5`-`9` | One pair of opposite neighbors, together with the center: `5` takes the pair that changes the pixel least, `9` the pair with the smallest difference, `6`-`8` weigh both (2:1, 1:1, and 1:2) |
    | `10` | The closest pixel in the box, which replaces it |
    | `11`-`14` | Like `1`-`4`, but ranks only the 8 pixels around the center and always allows the center |
    | `15`, `16`, `18` | One pair of opposite neighbors, chosen for the center, and the center itself: `15` and `16` weigh like `5` and `6`, `18` takes the pair whose farther pixel is closest |
    | `17` | The highest minimum and the lowest maximum of the four pairs, and the center itself |
    | `19`-`21` | The center plus or minus its distance to the closest neighbor (`19`), the second closest (`20`), or the closest pair (`21`) |
    | `22`-`24` | Nothing: the output is the center of `repair`, limited to the pixel plus or minus the pixel's distance to the same neighbors as in `19`-`21` |
    | `26` | Like `17`, but with pairs of adjacent neighbors instead of opposite ones |
    | `27` | Like `17`, but with both kinds of pairs |
    | `28` | Like `27`, except for one pair: the top-left pixel goes with the right one instead of the left one |

- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

## Examples

```python
# Keep antialiasing from damaging fine lines
clip = core.std.GPUUpload(clip)  # upload once, because both calls read it
aa = core.vsfeel.EEDI3AA(clip, field=3, planes=0)
aa = core.vsfeel.Repair(aa, clip, mode=13, planes=0)
```
