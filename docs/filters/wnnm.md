# WNNM

Vulkan version of [VapourSynth-WNNM](https://github.com/WolframRhodium/VapourSynth-WNNM) by WolframRhodium, based on the CPU version in [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) by dnjulek.

Removes noise by grouping similar blocks within a frame or across neighboring frames, like [BM3D](bm3d.md), and filtering each group with weighted nuclear norm minimization instead of frequency filtering.

Most often used on chroma, with [BM3D](bm3d.md) on luma. On chroma, it usually looks better than [NLMeans](nlmeans.md) at a similar speed.

```python
core.vsfeel.WNNM(
    clip clip[,
    float[] sigma=3.0,
    int block_size=8,
    int block_step,
    int group_size=8,
    int bm_range=7,
    int[] radius=0,
    int ps_num=2,
    int ps_range=4,
    bool residual=False,
    bool adaptive_aggregation=True,
    clip rclip]
)
```

## Parameters

`sigma` and `radius` take one value for all planes or one per plane.

- ### `sigma`
    (float[], default: 3.0, range: >= 0): How strong the denoising is, on an 8-bit scale. The default is strong. vs-jetpack suggests `0.35` to `1`. `0` skips a plane. Needs roughly 1.5x to 1.7x [BM3D](bm3d.md)'s `sigma` for a similar strength.
- ### `block_size`
    (int, default: 8, range: 1..64): Width and height of each block in pixels. `min(block_size ** 2, group_size)` must be `32` or less.
- ### `block_step`
    (int, default: `block_size`, range: 1..`block_size`): Spacing in pixels between processed blocks. Lower values leave fewer artifacts, but run slower (about 2x as slow at `4`).
- ### `group_size`
    (int, default: 8, range: 1..64): How many similar blocks are grouped together. Higher values are slower (about 2x as slow at `16`), and `min(block_size ** 2, group_size)` must be `32` or less.
- ### `bm_range`
    (int, default: 7, range: 0..4096): How far in pixels to look for matching blocks inside each frame (about 2x as slow at `14`). `0` matches only the block itself in the current frame. With `radius=0`, the input stays unchanged. With `radius` above `0`, only neighboring frames are used.
- ### `radius`
    (int[], default: 0, range: 0..15): How many frames before and after the current one to use. `0` works on each frame alone, and `1` is about 1.5x as slow.
- ### `ps_num`
    (int, default: 2, range: 1..64): How many starting locations to check in each neighboring frame when `radius` is above `0`.
- ### `ps_range`
    (int, default: 4, range: 0..4096): Search distance in pixels around each starting location in neighboring frames when `radius` is above `0`.
- ### `residual`
    (bool, default: `False`): Set to `True` to subtract each group's average before filtering, instead of always keeping its largest component (singular value).
- ### `adaptive_aggregation`
    (bool, default: `True`): Set to `True` to give simpler groups (with fewer kept singular values) higher weight when combining overlapping blocks.
- ### `rclip`
    (clip, optional): Guide clip used to find matching blocks while still denoising `clip`. Must match `clip` in format, dimensions, and frame count.

Compared with vszip: vszip takes only 32-bit float clips, uses one `radius` for all planes, and allows `group_size` and `ps_num` up to 256.

## Examples

```python
import vsfeel

# Luma with BM3D and chroma with WNNM, both guided by feel_degrain
clip = core.std.GPUUpload(clip)  # upload once for the whole chain
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=[0.7, 0, 0], radius=2)
denoised = core.vsfeel.WNNM(denoised, sigma=[0, 0.8, 0.8], radius=2, rclip=ref)
```
