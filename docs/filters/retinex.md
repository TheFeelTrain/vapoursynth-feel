# Retinex

Vulkan version of [VapourSynth-Retinex](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Retinex) by mawen, in the faster form of vs-jetpack's `retinex`.

Multi-scale [Retinex](https://en.wikipedia.org/wiki/Color_constancy#Retinex_theory) filter that evens out lighting and lifts detail in dark areas, typically used as a prefilter before building edge or detail masks.

```python
core.vsfeel.Retinex(clip clip[,
    float[] sigma=[25, 80, 250],    # two or more Gaussian blur sigmas, each >= 1
    float   lower_thr=0.001,        # fraction of darkest pixels clipped to black, 0..1
    float   upper_thr=0.001])       # fraction of brightest pixels clipped to white, 0..1
```

- Accepts gray and YUV clips. Processes luma only and outputs a full-range gray clip.
- For the largest `sigma`, it compares against the frame average.
- Interlaced clips are not supported.

## Examples

```python
# Build an edge mask that also catches dark edges
mask = core.std.Prewitt(core.vsfeel.Retinex(clip))
```

## Instead of vs-jetpack's retinex

```python title="vs-jetpack"
from vsmasktools import retinex

even = retinex(clip)
```

```python title="vsfeel"
even = core.vsfeel.Retinex(clip)
```
