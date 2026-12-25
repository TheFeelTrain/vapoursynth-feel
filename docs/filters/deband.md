# Deband

Vulkan version of [libplacebo](https://github.com/haasn/libplacebo)'s Deband by haasn.

Smooths [color banding](https://en.wikipedia.org/wiki/Colour_banding), the visible steps in soft gradients like skies, and adds light grain by default.

```python
core.vsfeel.Deband(clip clip[,
    int[]   iterations=1,           # debanding passes, 0..32; 0 = grain only
    float[] threshold=3.0,          # max difference from the average to smooth, in 1/1000 of the range
    float[] radius=16.0,            # sampling radius for pass 1, in pixels
    float[] grain=4.0,              # grain strength, in 1/1000 of the range; 0 = none
    int[]   planes])                # planes to process; default: all
```

- `iterations`, `threshold`, `radius`, and `grain` accept one value for all planes or one per plane.
- `threshold`, `radius`, and `grain` must be 0 or higher (`1000` is the full range for `threshold` and `grain`). Setting `threshold=0` or `radius=0` leaves only grain.
- Each pass compares a pixel with the average of four samples at random distances and replaces it with that average, unless the difference is above `threshold` (so `threshold` is also the largest change). Pass `n` uses `n * radius` and `threshold / n`.
- Higher `threshold` removes stronger banding, at the cost of fine detail.
- Larger `radius` catches wider gradients. Smaller `radius` smooths more strongly.
- Frame time scales linearly with `iterations`: 4 passes take 4x as long as 1.

Unlike vs-placebo, `planes` is a list of plane indices rather than a bit mask. In vs-placebo, `planes=1` selects luma. Here `planes=1` processes U, and luma is `planes=0`.

Compared with vszip: vszip calls this filter `DebandPlacebo` and adds `dither` and `dither_algo` for 8-bit clips, which this filter does not accept.

## Examples

```python
# Stronger debanding, with less grain on chroma
debanded = core.vsfeel.Deband(clip, iterations=2, threshold=4, grain=[4, 2])

# Protect edges and fine detail with a mask
clip = core.std.GPUUpload(clip)  # MaskedMerge requires all inputs on the GPU
mask = core.vsfeel.DebandDetailMask(clip)
debanded = core.vsfeel.Deband(clip)
debanded = core.std.MaskedMerge(debanded, clip, mask, first_plane=True)
```

## Instead of vs-jetpack's placebo_deband

```python title="vs-jetpack"
from vsdeband import placebo_deband

debanded = placebo_deband(clip)
```

```python title="vsfeel"
debanded = core.vsfeel.Deband(clip, iterations=4, grain=0)
```

Output can differ slightly: through vs-placebo 2.0.4, results depend on the order in which frames are requested.
