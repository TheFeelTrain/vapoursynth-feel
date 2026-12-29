# BM3D

Vulkan version of [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) by mawen and HolyWu, with parts of [VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA) by WolframRhodium and [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl) by dnjulek.

Removes noise by finding similar 8x8 pixel blocks within a frame, and optionally across neighboring frames, and [filtering them together](https://en.wikipedia.org/wiki/Block-matching_and_3D_filtering). Use it for spatial denoising or, with `radius` above `0`, temporal denoising across nearby frames.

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
    bool chroma=False,
    int extractor_exp=0,
    int matrix=2]
)
```

## Parameters

Parameters with `[]` take one value for all planes or one per plane.

- ### `ref`
    (clip, optional): Already denoised clip that guides the filter, usually from a motion-compensated denoiser such as [feel_degrain](../functions/feel_degrain.md). BM3D finds matching blocks in it and uses it to tell noise from detail. Must match `clip` in format, dimensions, and frame count.
- ### `sigma`
    (float[], default: 3.0, range: >= 0): How strong the denoising is, on an 8-bit scale. Higher values remove more noise but also soften detail. The default is strong. vs-jetpack's `bm3d` uses `0.5`. `0` skips a plane, except on RGB clips where every plane is always filtered.
- ### `block_step`
    (int[], default: 8, range: 1..8): Spacing in pixels between processed blocks. Lower values leave fewer artifacts, but cost a lot of speed: about 3x as slow at `4`, 12x at `2`, and much slower at `1`.
- ### `bm_range`
    (int[], default: 9, range: 1..8192): How far in pixels to look for matching blocks inside each frame. Raising it gains little quality and runs slower.
- ### `radius`
    (int[], default: 0, range: 0..16): How many frames before and after the current one to use. `0` works on each frame alone. `1` or `2` removes more noise for about 1.6x to 2x the time.
- ### `ps_num`
    (int[], default: 2, range: 1..8): How many starting locations to search in each neighboring frame when `radius` is above `0`. Raising it rarely helps and gets much slower.
- ### `ps_range`
    (int[], default: 4, range: 1..8192): Search distance in pixels around each starting location in neighboring frames when `radius` is above `0`. Raising it rarely helps and runs slower.
- ### `th_mse`
    (float, default: `400 + 80 * sigma`, range: >= 0): How different two blocks can be and still count as a match, on an 8-bit scale. Uses one value for all planes. The default follows the first `sigma` and is `200 + 10 * sigma` with `ref`. Lower it to match only closely similar blocks, or set `0` to disable matching.
- ### `chroma`
    (bool, default: `False`): Set to `True` to match blocks on luma (brightness) and reuse those matches for chroma (color). All planes then share the largest `radius` and luma's other settings, except for `sigma`. Works on YUV444 clips only.
- ### `extractor_exp`
    (int, default: 0, range: 0..127): Controls whether repeated runs give identical pixels. With `0`, pixels can differ slightly between runs. Use `8` for bit-identical output, or `10` with `block_step=1`.
- ### `matrix`
    (int, default: 2): Color matrix used to scale `sigma` and `th_mse`. The default `2` picks by resolution: `6` up to 1024x576, `9` if wider than 2048 or taller than 1536, and `1` in between. Valid [`_Matrix`](https://www.vapoursynth.com/doc/apireference.html#reserved-frame-properties) values are `0`, `1`, `4`, `5`, `6`, `7`, `9`, `10`, and `100` (opponent color space, always used for RGB).

For better quality, lower `block_step` or raise `radius` first.

Compared with vszip: vszip takes only 32-bit float clips, has no `th_mse` or `matrix`, and uses one `radius` for all planes. Its `bm_error_s`, `transform_1d_s`, and `transform_2d_s` parameters do not exist here (their defaults, SSD and DCT, are built in). The same `sigma` gives slightly different output.

## Examples

```python
import vsfeel

# Luma only
denoised = core.vsfeel.BM3D(clip, sigma=[1.5, 0, 0], radius=1)

# Luma with BM3D and chroma with WNNM, both guided by feel_degrain
clip = core.std.GPUUpload(clip)  # upload once for the whole chain
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=[0.7, 0, 0], radius=2)
denoised = core.vsfeel.WNNM(denoised, sigma=[0, 0.8, 0.8], radius=2, rclip=ref)
```

[NLMeans](nlmeans.md#examples) is also common for chroma instead of [WNNM](wnnm.md).

In vs-jetpack, `bm3d` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
