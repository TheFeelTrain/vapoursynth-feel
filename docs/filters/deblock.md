# Deblock

Vulkan version of [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu. Original Avisynth version by Manao and Fizick.

Smooths the edges between 4x4 blocks to reduce visible [blocking artifacts](https://en.wikipedia.org/wiki/Deblocking_filter) in compressed video. [DeblockQED](deblockqed.md) runs the same filter twice and keeps more detail inside the blocks.

```python
core.vsfeel.Deblock(
    clip clip[,
    int quant=25,
    int aoffset=0,
    int boffset=0,
    int[] planes]
)
```

## Parameters

- ### `quant`
    (int, default: 25, range: 0..60): Overall deblocking strength. Higher values smooth stronger blocking but also blur more detail; values below `16` do nothing unless the offsets raise them.
- ### `aoffset`
    (int, default: 0): Offset added to `quant` for the largest step that gets smoothed and the largest change allowed. Higher values smooth stronger edges. Can be negative; `quant + aoffset` is clamped to `0..60`, and values below `16` do nothing.
- ### `boffset`
    (int, default: 0): Offset added to `quant` for how flat both sides of an edge must be before deblocking runs. Higher values also smooth edges in textured areas. Can be negative; `quant + boffset` is clamped to `0..60`, and values below `16` do nothing.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).

Also accepts 8- to 15-bit integer clips.

## Examples

```python
# Stronger deblocking
deblocked = core.vsfeel.Deblock(clip, quant=35)
```

## Instead of VapourSynth-Deblock

```python title="VapourSynth-Deblock"
deblocked = core.deblock.Deblock(clip, quant=24, aoffset=1, boffset=2)
```

```python title="vsfeel"
deblocked = core.vsfeel.Deblock(clip, quant=24, aoffset=1, boffset=2)
```

Integer and 32-bit float clips match the original output exactly. In 16-bit float clips, a few pixels can differ slightly, because both round along the way.

vs-jetpack's `deblock_qed` calls `core.deblock.Deblock` twice. To replace all of `deblock_qed`, use [DeblockQED](deblockqed.md).
