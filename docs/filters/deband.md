# Deband

Vulkan version of [libplacebo](https://github.com/haasn/libplacebo)'s Deband by haasn.

Smooths [color banding](https://en.wikipedia.org/wiki/Colour_banding), the visible steps in soft gradients like skies, and adds light grain by default. Use it when flat gradients look stepped after compression.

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

`iterations`, `threshold`, `radius`, and `grain` take one value for all planes or one per plane.

- ### `iterations`
    (int[], default: 1, range: 0..32): How many debanding passes to run. `0` skips debanding and adds grain only. More passes are slower: `4` take about 3x to 5x as long as `1`.
- ### `threshold`
    (float[], default: 3.0, range: >= 0): How strong the debanding is, out of `1000`. Higher values remove stronger banding but also soften fine detail. `0` leaves only grain.
- ### `radius`
    (float[], default: 16.0, range: >= 0): Sampling distance in pixels for the first pass. Later passes reach farther. Larger values catch wider gradients, while smaller values smooth more strongly. `0` leaves only grain.
- ### `grain`
    (float[], default: 4.0, range: >= 0): How much grain to add after debanding, out of `1000`. Set to `0` for no grain, or to use [Grainer](grainer.md) instead. HDR clips need less, because grain can change their brightness.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, the brightness plane; `1` and `2` are chroma, the color planes, in YUV). Unlike vs-placebo, this is a list of plane numbers: here `planes=0` is luma and `planes=1` is U, whereas in vs-placebo `planes=1` is luma.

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

Output can differ slightly because, through vs-placebo 2.0.4, results depend on the order in which frames are requested.
