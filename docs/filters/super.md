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
    bool onelevel=False]
)
```

## Parameters

- ### `blksize`
    (int[]): Square block size (`8`, `16`, `32`, `64`, or `128`), given as one value.
- ### `overlap`
    (int[]): Block overlap in pixels, from `0` to half of `blksize`, as one value or `[horizontal, vertical]`.
- ### `pad`
    (int[], default: `[16, 16]`, range: 1..1024): Border padding in pixels, as one value or `[horizontal, vertical]`, so motion vectors can point past the frame edge. Must be even for 4:2:0 clips. With less than `10`, [Degrain](degrain.md) can need its `super` argument.
- ### `pel`
    (int, default: 2): Precision of motion vectors: `2` for half pixels, `1` for whole pixels.
- ### `sharp`
    (int, default: 2): Interpolation of half pixels, from soft to sharp: `0` is bilinear, `1` bicubic, and `2` Wiener. No effect with `pel=1`. With `pel=2`, [Degrain](degrain.md) needs its `super` argument for `0` and `1`.
- ### `rfilter`
    (int, default: 1): Filter for the downscaled levels: `0` averages 2x2 pixels, `1` also counts the pixels next to them, and `2` reaches one pixel further.
- ### `onelevel`
    (bool, default: `False`): Set to `True` to skip building coarse downscaled levels (enough when feeding [Recalculate](recalculate.md)).

Accepts gray and YUV clips with 8 to 16-bit integers, half, or 32-bit float.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)
```

## Differences from MVUtensils

For all motion filters together:

- Blocks must be square, from 8 to 128 pixels.
- `refine` in Analyse and AnalyseMany needs an overlap of half. With others, call [Recalculate](recalculate.md) for each step.
- Only `pel` 1 and 2, `search` 1 to 3, and `trymany=False` are supported.
- `pelsearch` and `searchparam` go up to 16, and `badrange` from 0 to 64. A negative `badrange` (MVUtensils' exhaustive search) is not supported.
- With `search=1`, `pelsearch` goes up to 4 only (in Recalculate, `searchparam`), because larger ranges would take seconds per frame in noisy video.
- `pelclip` and `prefix` do not exist. Degrain needs its [`super`](degrain.md) clip only for some settings, and `center` replaces `centersuper`.
- [Compensate](compensate.md) takes the vectors of several directions at once and then returns a group of frames for every frame, or with `interleave=False` a clip for each direction.
- [SADMask, VectorLengthMask, and OcclusionMask](motionmasks.md) also accept multi-direction vectors from AnalyseMany and return one mask clip per direction. With those vectors, [SCDetection](scdetection.md) checks the nearest frame on each side.
- All MVUtensils filters are included except the Flow filters (`Flow`, `FlowInter`, `FlowFPS`, and `FlowBlur`) and the Depan filters, with `Degrain1`, `Degrain2`, and so on combined into [Degrain](degrain.md) with `radius`. Motion vectors are not interchangeable between the two plugins.
