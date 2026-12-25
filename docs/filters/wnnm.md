# WNNM

Spatial or temporal denoiser that groups similar blocks like [BM3D](bm3d.md), but denoises each group by shrinking its singular values (weighted nuclear norm minimization) instead of filtering frequencies.

Vulkan version of [VapourSynth-WNNM](https://github.com/WolframRhodium/VapourSynth-WNNM) by WolframRhodium, based on the CPU version in [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) by dnjulek.

```python
core.vsfeel.WNNM(clip clip[,
    float[] sigma=3.0,              # denoising strength on an 8-bit scale; 0 skips the plane
    int     block_size=8,           # block width and height in pixels, 1..64
    int     block_step,             # reference block spacing, 1..block_size; default: block_size
    int     group_size=8,           # matched blocks per group, 1..64
    int     bm_range=7,             # spatial search radius in pixels, 0..4096
    int[]   radius=0,               # temporal search radius in frames, 0..15; 0 = spatial only
    int     ps_num=2,               # motion-predicted candidates seeding each temporal search, 1..64
    int     ps_range=4,             # search radius around each predicted candidate, in pixels, 0..4096
    int     residual=0,             # 1 = subtract the group mean first; 0 = keep the largest singular value
    int     adaptive_aggregation=1, # 1 = weight each group inversely by the number of kept singular values
    clip    rclip])                 # guide clip used for block matching
```

- `sigma` and `radius` accept one value for all planes or one per plane.
- The same `sigma` denoises less than in [BM3D](bm3d.md). WNNM needs roughly 1.5x to 1.7x BM3D's `sigma` for a similar effect.
- Lowering `block_step` reduces artifacts at the cost of speed.
- `min(block_size ** 2, group_size)` must be 32 or less.
- With `bm_range=0`, a block only matches itself in the current frame. With `radius=0` that returns the input unchanged, and with `radius` above 0 matches come only from neighboring frames.
- `ps_num` and `ps_range` only take effect when `radius` is above 0.
- `rclip` must match the format, dimensions, and frame count of `clip`.
- Relative frame time against the defaults: about 2x for `block_step=4`, `group_size=16`, or `bm_range=14`, and 1.5x for `radius=1`.

Compared with vszip: vszip takes only 32-bit float clips, uses one `radius` for all planes, and allows `group_size` and `ps_num` up to 256.

## Examples

```python
# Luma only, temporal radius 1
denoised = core.vsfeel.WNNM(clip, sigma=[2, 0, 0], radius=1)

# Match blocks on a pre-denoised clip
basic = core.vsfeel.BM3D(clip, sigma=3, radius=1)
denoised = core.vsfeel.WNNM(clip, sigma=3, radius=1, block_step=4, rclip=basic)
```
