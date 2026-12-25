# Deband

Vulkan version of [libplacebo](https://github.com/haasn/libplacebo)'s Deband by haasn.

Smooths [color banding](https://en.wikipedia.org/wiki/Colour_banding), the visible steps in soft gradients like skies, and adds light grain by default. Each pass averages a pixel with four random nearby samples unless the difference is above `threshold`, blending flat bands while leaving stronger edges intact.

```python
core.vsfeel.Deband(
    clip clip[,
    int[] iterations=1,
    float[] threshold=3.0,
    float[] radius=16.0,
    float[] grain=4.0,
    int[] planes]
)
```

## Parameters

- `clip` (clip): The input video clip.
- `iterations` (int[], default: 1, range: 0..32): Number of debanding passes. Pass `n` uses `n * radius` and `threshold / n`. Set to `0` to skip debanding and apply grain only. Frame time scales linearly with `iterations`, so `4` passes take 4x as long as `1`. Accepts one value for all planes or one per plane.
- `threshold` (float[], default: 3.0, range: >= 0): Maximum difference from the four-sample average for a pixel to be replaced, measured in 1/1000 of the full value range (`1000` is the full range). Because pixels change only when their difference stays below this limit, `threshold` is also the largest change a pass can make. Higher values remove stronger banding at the cost of fine detail. `0` leaves only grain. Accepts one value for all planes or one per plane.
- `radius` (float[], default: 16.0, range: >= 0): Sampling distance in pixels for the first pass. Larger values catch wider gradients, while smaller values smooth more strongly. `0` leaves only grain. Accepts one value for all planes or one per plane.
- `grain` (float[], default: 4.0, range: >= 0): Strength of the added grain, measured in 1/1000 of the full value range (`1000` is the full range). Set to `0` for no grain. Accepts one value for all planes or one per plane (for example, `[4, 2]` puts less grain on chroma, the color planes, than on luma, the brightness plane).
- `planes` (int[], default: all): List of plane indices to process (in YUV, `0` is luma, `1` is U, and `2` is V). Unlike vs-placebo, this is a list of plane indices rather than a bit mask: in vs-placebo, `planes=1` selects luma, while here `planes=1` processes U and luma is `planes=0`.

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
