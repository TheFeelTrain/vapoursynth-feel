# DeblockQED

Smooths the visible [squares of 8x8 pixels](https://en.wikipedia.org/wiki/Deblocking_filter) in strongly compressed video. Larger steps between squares stay, because those are part of the picture.

Vulkan version of [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, as used in vs-jetpack's `deblock_qed`. Original Avisynth version by Manao and Fizick.

```python
core.vsfeel.DeblockQED(clip clip[,
    int[]   quant=[24, 26],         # strength at the edges of the squares and inside, 0..60
    int[]   alpha=[1, 1],           # added to quant for the largest step to smooth, and the largest change
    int[]   beta=[2, 2],            # added to quant for how smooth both sides of an edge have to be
    int     chroma_mode=0,          # chroma: 0 = like luma, 1 or 2 = plain deblocking
    int     interlaced=0,           # 1 = every frame is a single field
    int[]   planes])                # planes to process; default: all
```

- `quant`, `alpha`, and `beta` take a value for the edges and one for the inside, not one per plane.
- `chroma_mode=1` deblocks with the strength for the edges, 2 with the one for the inside.
- Nothing happens where `quant` plus `alpha`, or `quant` plus `beta`, is below 16.

## Examples

```python
# Stronger
deblocked = core.vsfeel.DeblockQED(clip, quant=[30, 32])
```

## Instead of vs-jetpack's deblock_qed

```python
# vsdenoise.deblock_qed(clip, quant=(24, 26))
deblocked = core.vsfeel.DeblockQED(clip, quant=[24, 26])
```
