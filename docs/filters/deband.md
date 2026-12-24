# Deband

Smooths [color banding](https://en.wikipedia.org/wiki/Colour_banding), the visible steps in soft gradients like skies, and adds a little grain.

Vulkan version of [libplacebo](https://github.com/haasn/libplacebo)'s Deband by haasn.

```python
core.vsfeel.Deband(clip clip[,
    int[]   iterations=1,           # rounds, 0..32; 0 = grain only
    float[] threshold=3.0,          # cut-off: a pixel only changes by less than this, in 1/1000 of the range
    float[] radius=16.0,            # sampling radius of the first round, in pixels
    float[] grain=4.0,              # grain strength in 1/1000 of the range; 0 = no grain
    int[]   planes])                # planes to process; default: all
```

- `iterations`, `threshold`, `radius`, and `grain` take one value for all planes or one per plane.
- Each round compares a pixel with the average of four others at a random distance. Round `n` uses `n * radius` and `threshold / n`.
- The time grows with `iterations`: 4 rounds take 4x as long as one.
- A higher `threshold` removes stronger banding, but also takes more fine detail.
- A larger `radius` finds wider gradients, a smaller one smooths more.

`planes` is not the `planes` of vs-placebo. There it is a bit mask, where `planes=1` means luma. Here it is a list of plane numbers: `planes=1` from a vs-placebo script would process U, luma is `planes=0`.

In vszip it is called `DebandPlacebo`. Its `dither` and `dither_algo` are for 8-bit clips, which this filter doesn't take.

## Examples

```python
# Stronger, with less grain on chroma
debanded = core.vsfeel.Deband(clip, iterations=2, threshold=4, grain=[4, 2])

# Keep edges and detail out of it
clip = core.std.GPUUpload(clip)  # MaskedMerge needs all its clips on the GPU
mask = core.vsfeel.DebandDetailMask(clip)
debanded = core.vsfeel.Deband(clip)
debanded = core.std.MaskedMerge(debanded, clip, mask, first_plane=True)
```

## Instead of vs-jetpack's placebo_deband

```python
# vsdeband.placebo_deband(clip)
debanded = core.vsfeel.Deband(clip, iterations=4, grain=0)
```

Pixels can differ a little: up to vs-placebo 2.0.4, its result depends on the order in which frames are requested.
