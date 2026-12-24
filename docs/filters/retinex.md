# Retinex

[Retinex](https://en.wikipedia.org/wiki/Color_constancy#Retinex_theory): compares each pixel with the average around it at several distances, which evens out the lighting and brings out detail in dark areas. Mostly used before an edge or detail mask.

Vulkan version of [VapourSynth-Retinex](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Retinex) by mawen, in the faster form of vs-jetpack's `retinex`.

```python
core.vsfeel.Retinex(clip clip[,
    float[] sigma=[25, 80, 250],    # two or more sigmas of the Gaussian blurs it compares with, each 1 or more
    float   lower_thr=0.001,        # share of the darkest pixels to clip to black, 0..1
    float   upper_thr=0.001])       # share of the brightest pixels to clip to white, 0..1
```

- It takes gray and YUV clips and works on luma only. The result is a full range gray clip.
- For the largest `sigma` it takes the average of the frame.
- Interlaced frames are not supported.

## Examples

```python
# An edge mask that also finds edges in dark areas
mask = core.std.Prewitt(core.vsfeel.Retinex(clip))
```

## Instead of vs-jetpack's retinex

```python
# vsmasktools.retinex(clip)
even = core.vsfeel.Retinex(clip)
```
