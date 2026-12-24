# BM3D

Denoiser that stacks similar 8x8 blocks, from the frame and optionally from the frames around it, and [filters them together](https://en.wikipedia.org/wiki/Block-matching_and_3D_filtering).

Vulkan version of [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) by mawen and HolyWu.

```python
core.vsfeel.BM3D(clip clip[,
    clip    ref,                    # basic estimate; with it this is the final (Wiener) pass
    float[] sigma=3.0,              # denoising strength, on the 8-bit scale; 0 skips the plane
    int[]   block_step=8,           # spacing of the reference blocks, 1..8; smaller = fewer artifacts, slower
    int[]   bm_range=9,             # spatial search radius in pixels, 1..8192
    int[]   radius=0,               # temporal search radius in frames, 0..16; 0 = spatial only
    int[]   ps_num=2,               # motion-predicted candidates that start each temporal search, 1..8
    int[]   ps_range=4,             # search radius around each of these candidates, in pixels, 1..8192
    float   th_mse,                 # matching threshold: largest mean squared error of a block, in 8 bit
    int     chroma=0,               # 1 = match on luma only and use its groups for all planes; needs YUV444
    int     extractor_exp=0,        # 8 = bit-identical output on every run, see below
    int     matrix=2])              # color matrix, see below
```

- `sigma`, `block_step`, `bm_range`, `radius`, `ps_num`, and `ps_range` take one value for all planes or one per plane.
- Without `ref`, the groups are filtered with a hard threshold. With `ref`, the blocks are matched on it and it sets the weights of a Wiener filter.
- `ps_num` and `ps_range` only matter with a `radius` above 0.
- `th_mse` is one value for all planes. It defaults to `400 + 80 * sigma`, or `200 + 10 * sigma` with `ref`, where `sigma` is the first value, the one for luma. Lower it to group only blocks that are very much alike. 0 uses the reference block alone.
- `extractor_exp`: with 0, the output differs from run to run by about the last digit. 8 makes it bit-identical, or 10 with `block_step=1`. It takes 0 to 127.
- `matrix` scales `sigma` and `th_mse` as VapourSynth-BM3D does. 2 picks one by the size of the clip: 6 up to 1024x576, 9 above 2048x1536, and 1 in between. The numbers are those of [`_Matrix`](https://www.vapoursynth.com/doc/apireference.html#reserved-frame-properties): 0, 1, 4, 5, 6, 7, 9, or 10. 100 is for a clip in the opponent color space. RGB clips are always filtered in that space and ignore `matrix`.
- vszip has no `th_mse` and `matrix`, and one `radius` for all planes. Its `bm_error_s`, `transform_1d_s`, and `transform_2d_s` don't exist here, their defaults (SSD and DCT) are built in. The same `sigma` gives a slightly different output.

| Setting | Time per frame, against the default |
|---|---|
| `block_step` 4, 2, 1 | 3x, 12x, 70x |
| `bm_range=16` | 1.7x |
| `radius` 1, 2, 4 | 1.6x, 2x, 3x |
| `radius=1, ps_range=8` | 2x |
| `radius=1, ps_num=8` | 15x |
| `extractor_exp=8` | 1.05x |

## Examples

```python
# Luma only, with one frame before and after
denoised = core.vsfeel.BM3D(clip, sigma=[2, 0, 0], radius=1)

# Two passes: the first result shows the second one what is picture and what is noise
basic = core.vsfeel.BM3D(clip, sigma=3, radius=1)
denoised = core.vsfeel.BM3D(clip, ref=basic, sigma=3, radius=1)
```

In vs-jetpack, `bm3d` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).
