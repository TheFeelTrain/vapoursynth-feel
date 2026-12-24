# BasedAA

Removes [aliasing](https://en.wikipedia.org/wiki/Jaggies), the stair steps on lines and edges, and leaves the rest of the frame exactly as it is.

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with [NNEDI3](nnedi3.md) as the upscaler. It enlarges the frame to twice its size, redraws the edges with [EEDI3](eedi3.md), and shrinks it again.

```python
core.vsfeel.BasedAA(clip clip[,
    clip    mask,                   # your own mask of where to work; default: made from the edges in clip
    int     mask_thr=60,            # how strong an edge has to be, 0..255
    float   alpha=0.125,            # as in EEDI3
    float   beta=0.25,
    float   gamma=40,
    float[] vthresh=[12, 24, 4],    # vthresh0 to vthresh2 of EEDI3
    int     postfilter=1,           # 0 = keep the full effect instead of limiting it with a bilateral filter
    int     show_mask=0])           # 1 = return the mask of where it works
```

- It takes gray and YUV clips. Only luma is processed.
- `mask` needs the size, length, and bit depth of `clip`, and can be gray. `mask_thr` doesn't apply to it.
- Interlaced clips have to be separated into fields first.

## Examples

```python
# Only the strongest edges
aa = core.vsfeel.BasedAA(clip, mask_thr=120)
```

## Instead of vs-jetpack's based_aa

```python
# vsaa.based_aa(clip, supersampler=NNEDI3)
aa = core.vsfeel.BasedAA(clip)
```

On a test clip, 1 in 10,000 pixels differed by more than one step of 8-bit video, and none by more than two. For another upscaler, `pscale`, or a prefilter, use [`vsfeel.feel_aa`](../functions/feel_aa.md).
