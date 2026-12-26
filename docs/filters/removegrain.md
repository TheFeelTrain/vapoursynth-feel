# RemoveGrain

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s RemoveGrain by adworacz. Original Avisynth version by Kassandro.

Smooths a clip by comparing each pixel with its eight neighbors. The modes range from removing single odd pixels to a plain blur.

```python
core.vsfeel.RemoveGrain(
    clip clip,
    int[] mode[,
    int[] planes]
)
```

## Parameters

- ### `mode`
    (int[], range: 0..24): What to do with each pixel (`0` skips a plane). Takes one value per plane, and the last one also counts for the planes after it: `[2, 4]` is `2` for luma and `4` for both chroma planes.

    | `mode` | Result |
    |---|---|
    | `1`-`4` | The pixel, limited to ranked values of its neighbors: `1` to their lowest and highest, `2` and `3` to the next ones, `4` to the middle two, which is the [median](https://en.wikipedia.org/wiki/Median_filter) of the 3x3 box |
    | `5`-`9` | The pixel, limited to one pair of opposite neighbors, which keeps thin lines: `5` takes the pair that changes the pixel least, `9` the pair with the smallest difference, `6`-`8` weigh both (2:1, 1:1, and 1:2) |
    | `10` | The neighbor closest to the pixel |
    | `11`, `12` | A soft blur, where closer pixels count more |
    | `13`, `14` | Every other row, interpolated from the rows above and below along the pair of neighbors that differs least: `13` makes the even rows, counted from 0, and `14` the odd ones. Both also make the first and the last row |
    | `15`, `16` | Like `13` and `14`, but with a wider average, limited to the pair |
    | `17` | The pixel, limited to the highest minimum and the lowest maximum of the four pairs |
    | `18` | The pixel, limited to the pair whose farther pixel is closest to it |
    | `19` | The average of the eight neighbors |
    | `20` | The average of the 3x3 box |
    | `21`, `22` | The pixel, limited to the lowest and highest average of the four pairs. They only round differently |
    | `23`, `24` | The pixel, with small halos and overshoot at edges reduced. `24` changes less |

- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV).

Also accepts 8- to 15-bit integer clips. Beyond the edges of the picture, it is mirrored.

## Examples

```python
# Remove single odd pixels, more of them on chroma
cleaned = core.vsfeel.RemoveGrain(clip, mode=[2, 4])
```

## Instead of zsmooth

```python title="zsmooth"
cleaned = core.zsmooth.RemoveGrain(clip, mode=17)
```

```python title="vsfeel"
cleaned = core.vsfeel.RemoveGrain(clip, mode=17)
```
