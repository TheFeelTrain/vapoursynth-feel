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
    (int[]): Square block size (`8`, `16`, `32`, `64`, or `128`), given as one value.
- ### `overlap`
    (int[]): Block overlap in pixels. Must be half of `blksize`.
- ### `pad`
    (int[], default: `[16, 16]`, range: 1..1024): Border padding in pixels, as one value or `[horizontal, vertical]`, so motion vectors can point past the frame edge. Must be even for 4:2:0 clips, and [Degrain](degrain.md) requires at least `10`.
- ### `pel`
    (int, default: 2): Precision of motion vectors: `2` for half pixels, `1` for whole pixels.
- ### `sharp`
    (int, default: 2): Interpolation of half pixels. Only `2` is supported.
- ### `rfilter`
    (int, default: 1): Filter for the downscaled levels: `0` averages 2x2 pixels, `1` also counts the pixels next to them, and `2` reaches one pixel further.
- ### `onelevel`
    (int, default: 0): Set to `1` to skip building coarse downscaled levels (enough when feeding [Recalculate](recalculate.md)).

Accepts gray and YUV clips with 8 to 16-bit integers, half, or 32-bit float.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```

## Differences from MVUtensils

For Super, Analyse, AnalyseMany, Recalculate, and Degrain together:

- Blocks must be square, from 8 to 128 pixels, and overlap by half.
- Only `pel` 1 and 2, `sharp=2`, `search` 1 to 3, and `trymany=0` are supported.
- With `search=1`, `pelsearch` goes up to 4 only (in Recalculate, `searchparam`), because larger ranges would take seconds per frame in noisy video.
- `pelclip` and `prefix` do not exist. Degrain takes no super clip, and `center` replaces `centersuper`.
- There is no `Compensate`, `Flow`, `FlowInter`, `FlowFPS`, `FlowBlur`, `SCDetection`, `SADMask`, `OcclusionMask`, `VectorLengthMask`, or Depan filter. Motion vectors do not work across the two plugins.
