# BM3D

Vulkan version of [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) by mawen and HolyWu, with parts of [VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA) by WolframRhodium and [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl) by dnjulek.

Spatial or temporal denoiser that groups similar 8x8 blocks within a frame, and optionally across neighboring frames, and [filters them together](https://en.wikipedia.org/wiki/Block-matching_and_3D_filtering).

```python
core.vsfeel.BM3D(clip clip[,
    clip    ref,                    # guide clip from a first pass; switches to the final (Wiener) pass
    float[] sigma=3.0,              # denoising strength on an 8-bit scale; 0 skips the plane
    int[]   block_step=8,           # reference block spacing, 1..8; lower = fewer artifacts, slower
    int[]   bm_range=9,             # spatial search radius in pixels, 1..8192
    int[]   radius=0,               # temporal search radius in frames, 0..16; 0 = spatial only
    int[]   ps_num=2,               # motion-predicted candidates seeding each temporal search, 1..8
    int[]   ps_range=4,             # search radius around each predicted candidate, in pixels, 1..8192
    float   th_mse,                 # max block MSE to match, on an 8-bit scale
    int     chroma=0,               # 1 = match on luma and reuse those groups for all planes; YUV444 only
    int     extractor_exp=0,        # 8 = bit-identical output across runs, see below
    int     matrix=2])              # color matrix, see below
```

- `sigma`, `block_step`, `bm_range`, `radius`, `ps_num`, and `ps_range` accept one value for all planes or one per plane. In RGB clips every plane is filtered, even with a `sigma` of 0.
- Without `ref`, groups are filtered with a hard threshold (basic pass). With `ref`, blocks are matched on `ref` and filtered with a Wiener pass guided by `ref`. `ref` must match the format, dimensions, and frame count of `clip`.
- `ps_num` and `ps_range` only take effect when `radius` is above 0.
- For better quality, lower `block_step` or raise `radius` first. Raising `bm_range` gains little, and raising `ps_num` or `ps_range` gained nothing on a test clip.
- `th_mse` uses a single value for all planes. It defaults to `400 + 80 * sigma`, or `200 + 10 * sigma` with `ref`, using the first (luma) `sigma`. Lower it to match only closely similar blocks. `0` uses the reference block alone.
- `extractor_exp` accepts 0 to 127. With `0`, some pixels differ between runs, by 1 in 16-bit integer and by less than 0.000001 in 32-bit float. Use `8` for bit-identical output across runs, or `10` with `block_step=1`.
- `matrix` scales `sigma` and `th_mse` as VapourSynth-BM3D does. The default `2` chooses by resolution: `6` up to 1024x576, `9` above 2048x1536, and `1` in between. Valid [`_Matrix`](https://www.vapoursynth.com/doc/apireference.html#reserved-frame-properties) values are `0`, `1`, `4`, `5`, `6`, `7`, `9`, and `10`, plus `100` for opponent color space. RGB clips are always filtered in opponent color space and ignore `matrix`.

| Setting | Time per frame, against the default |
|---|---|
| `block_step` 4, 2, 1 | 3x, 12x, 70x |
| `bm_range=16` | 1.7x |
| `radius` 1, 2, 4 | 1.6x, 2x, 3x |
| `radius=1, ps_range=8` | 2x |
| `radius=1, ps_num=8` | 15x |
| `extractor_exp=8` | 1.05x |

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
