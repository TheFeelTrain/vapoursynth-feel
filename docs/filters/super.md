# Super

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Prepares a clip for motion search in [AnalyseMany](analysemany.md) or [Analyse](analyse.md) by adding padded borders, half-pixel interpolation, and downscaled levels. [`vsfeel.feel_degrain`](../functions/feel_degrain.md) runs the full chain in one call.

```python
core.vsfeel.Super(
    clip clip,
    int[] blksize,
    int[] overlap[,
    int[] pad=[16, 16],
    int pel=2,
    int sharp=2,
    int rfilter=1,
    int onelevel=0]
)
```

## Parameters

- ### `blksize`
    (int[]): Square block size (`8`, `16`, `32`, or `64`), given as one value.
- ### `overlap`
    (int[]): Block overlap in pixels. Must be half of `blksize`.
- ### `pad`
    (int[], default: `[16, 16]`, range: 1..1024): Border padding in pixels, as one value or `[horizontal, vertical]`, so motion vectors can point past the frame edge. Must be even for 4:2:0 clips, and [Degrain](degrain.md) requires at least `10`.
- ### `pel`, `sharp`, `rfilter`
    (int, defaults: 2, 2, 1): Subpixel precision, interpolation mode, and downscaling filter. Currently accept only their default values.
- ### `onelevel`
    (int, default: 0): Set to `1` to skip building coarse downscaled levels (enough when feeding [Recalculate](recalculate.md)).

Accepts gray and YUV clips.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```

## Differences from MVUtensils

For Super, Analyse, AnalyseMany, Recalculate, and Degrain together:

- Blocks must be square, from 8 to 64 pixels, and overlap by half.
- Only `pel=2`, `sharp=2`, `rfilter=1`, `search=2`, and `trymany=0` are supported.
- `pelclip` and `prefix` do not exist. Degrain takes no super clip, and `center` replaces `centersuper`.
- Integer clips must be 16-bit.
- There is no `Compensate`, `Flow`, `FlowInter`, `FlowFPS`, `FlowBlur`, `SCDetection`, `SADMask`, `OcclusionMask`, `VectorLengthMask`, or Depan filter. Motion vectors do not work across the two plugins.
