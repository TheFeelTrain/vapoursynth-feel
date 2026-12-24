# WNNM

Denoiser that groups similar blocks, like [BM3D](bm3d.md), but shrinks the singular values of each group (weighted nuclear norm minimization) instead of filtering its frequencies.

Vulkan version of [VapourSynth-WNNM](https://github.com/WolframRhodium/VapourSynth-WNNM) by WolframRhodium.

```python
core.vsfeel.WNNM(clip clip[,
    float[] sigma=3.0,              # denoising strength, on the 8-bit scale; 0 skips the plane
    int     block_size=8,           # size of the blocks, 1..64
    int     block_step,             # spacing of the reference blocks, 1..block_size; default: block_size
    int     group_size=8,           # blocks per group, 1..64
    int     bm_range=7,             # spatial search radius in pixels, 0..4096
    int[]   radius=0,               # temporal search radius in frames, 0..15; 0 = spatial only
    int     ps_num=2,               # motion-predicted candidates that start each temporal search, 1..64
    int     ps_range=4,             # search radius around each of these candidates, in pixels, 0..4096
    int     residual=0,             # 1 = subtract the group's mean first; 0 = keep the largest singular value
    int     adaptive_aggregation=1, # 1 = weight each group by the inverse of the number of values it kept
    clip    rclip])                 # match the blocks on this clip instead
```

- `sigma` and `radius` take one value for all planes or one per plane.
- A smaller `block_step` gives fewer artifacts.
- Time per frame against the default: about 2x for `block_step=4`, for `group_size=16`, and for `bm_range=14`, and 1.5x for `radius=1`.
- `min(block_size ** 2, group_size)` has to be 32 or less.
- `ps_num` and `ps_range` only matter with a `radius` above 0.
- `rclip` needs the format, size, and length of `clip`.
- vszip has one `radius` for all planes. It allows a larger `group_size` and `ps_num`, up to 256.

## Examples

```python
# Luma only, with one frame before and after
denoised = core.vsfeel.WNNM(clip, sigma=[2, 0, 0], radius=1)

# Find the blocks in a clip that is already denoised
basic = core.vsfeel.BM3D(clip, sigma=3, radius=1)
denoised = core.vsfeel.WNNM(clip, sigma=3, radius=1, block_step=4, rclip=basic)
```
