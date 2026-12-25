# BM3D

Vulkan version of [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) by mawen and HolyWu, with parts of [VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA) by WolframRhodium and [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl) by dnjulek.

Removes noise from video by grouping similar 8x8 pixel blocks within each frame, and optionally across neighboring frames, and [filtering them together](https://en.wikipedia.org/wiki/Block-matching_and_3D_filtering). Use it for spatial denoising or, with a nonzero `radius`, temporal denoising across nearby frames.

```python
core.vsfeel.BM3D(
    clip clip[,
    clip ref,
    float[] sigma=3.0,
    int[] block_step=8,
    int[] bm_range=9,
    int[] radius=0,
    int[] ps_num=2,
    int[] ps_range=4,
    float th_mse,
    int chroma=0,
    int extractor_exp=0,
    int matrix=2]
)
```

## Parameters

- `clip` (clip): The input video clip.
- `ref` (clip, optional): A denoised reference clip from a first pass. Without `ref`, BM3D runs a basic pass (hard thresholding) directly on `clip`. With `ref`, it matches blocks on `ref` and runs a cleaner final pass (a Wiener pass) guided by it. `ref` must match the format, dimensions, and frame count of `clip`.
- `sigma` (float[], default: 3.0): Denoising strength on an 8-bit scale. Higher values remove more noise and soften more detail. Setting a plane to `0` skips that plane. Accepts one value for all planes or one per plane (for example, `[2, 0, 0]` denoises only luma, the brightness plane, and leaves chroma, the color planes, untouched). In RGB clips, every plane is filtered even with a `sigma` of `0`.
- `block_step` (int[], default: 8, range: 1..8): Spacing in pixels between reference blocks. Lower values produce fewer artifacts, but cost much more time: compared with `8`, `4` takes 3x as long, `2` takes 12x, and `1` takes 70x. Accepts one value for all planes or one per plane.
- `bm_range` (int[], default: 9, range: 1..8192): Spatial search radius in pixels within each frame for finding similar blocks. Raising it gains little quality and slows processing (`16` takes 1.7x as long as `9`). Accepts one value for all planes or one per plane.
- `radius` (int[], default: 0, range: 0..16): Temporal radius, meaning how many neighboring frames before and after the current frame to search for matching blocks. `0` denoises each frame on its own (spatial only). Compared with `0`, `1` takes 1.6x as long, `2` takes 2x, and `4` takes 3x. Accepts one value for all planes or one per plane.
- `ps_num` (int[], default: 2, range: 1..8): Number of motion-predicted match candidates used to start the search in each neighboring frame. Only takes effect when `radius` is above `0`. Raising it gained nothing on a test clip and is very slow: with `radius=1`, `ps_num=8` takes 15x as long as the default. Accepts one value for all planes or one per plane.
- `ps_range` (int[], default: 4, range: 1..8192): Search radius in pixels around each predicted candidate in neighboring frames. Only takes effect when `radius` is above `0`. Raising it gained nothing on a test clip: with `radius=1`, `ps_range=8` takes 2x as long as the default. Accepts one value for all planes or one per plane.
- `th_mse` (float, default: from `sigma`): Maximum block difference (mean squared error on an 8-bit scale) allowed for two blocks to match. Uses a single value for all planes and defaults to `400 + 80 * sigma`, or `200 + 10 * sigma` with `ref`, using the first (luma) `sigma`. Lower it to match only closely similar blocks. `0` uses the reference block alone.
- `chroma` (int, default: 0): Set to `1` to match blocks on luma and reuse those groups for all planes. Only supported for YUV444 clips (where color planes are full resolution).
- `extractor_exp` (int, default: 0, range: 0..127): Controls whether repeated runs produce identical pixels. With `0`, some pixels differ between runs, by 1 in 16-bit integer and by less than 0.000001 in 32-bit float. Use `8` for bit-identical output across runs (1.05x as long as `0`), or `10` with `block_step=1`.
- `matrix` (int, default: 2): Color matrix used to scale `sigma` and `th_mse`, as VapourSynth-BM3D does. The default `2` picks by resolution: `6` up to 1024x576, `9` above 2048x1536, and `1` in between. Valid [`_Matrix`](https://www.vapoursynth.com/doc/apireference.html#reserved-frame-properties) values are `0`, `1`, `4`, `5`, `6`, `7`, `9`, and `10`, plus `100` for opponent color space. RGB clips are always filtered in opponent color space and ignore `matrix`.

For better quality, lower `block_step` or raise `radius` first.

Compared with vszip: vszip takes only 32-bit float clips, has no `th_mse` or `matrix`, and uses one `radius` for all planes. Its `bm_error_s`, `transform_1d_s`, and `transform_2d_s` parameters do not exist here (their defaults, SSD and DCT, are built in). The same `sigma` gives slightly different output.

## Examples

```python
# Luma only, temporal radius 1
denoised = core.vsfeel.BM3D(clip, sigma=[2, 0, 0], radius=1)

# Two-pass denoising: basic pass guides the final (Wiener) pass
basic = core.vsfeel.BM3D(clip, sigma=3, radius=1)
denoised = core.vsfeel.BM3D(clip, ref=basic, sigma=3, radius=1)
```

In vs-jetpack, `bm3d` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
