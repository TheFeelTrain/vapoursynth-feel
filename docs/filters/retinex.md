# Retinex

Vulkan version of [VapourSynth-Retinex](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Retinex) by mawen, in the faster form of vs-jetpack's `retinex`.

Evens out lighting and brings up detail hidden in dark areas using multi-scale [Retinex](https://en.wikipedia.org/wiki/Color_constancy#Retinex_theory). Usually used as a prefilter before building edge or detail masks. [DebandDetailMask](debanddetailmask.md) already includes it.

```python
core.vsfeel.Retinex(
    clip clip[,
    float[] sigma=[25, 80, 250],
    float lower_thr=0.001,
    float upper_thr=0.001]
)
```

## Parameters

- ### `sigma`
    (float[], default: `[25, 80, 250]`, range: >= 1): Two or more Gaussian blur sizes used to measure local lighting at different scales. For the largest value, the frame average is used.
- ### `lower_thr`, `upper_thr`
    (float, defaults: 0.001, 0.001, range: >= 0 and < 1): Fraction of the darkest and brightest pixels clipped to pure black and white to boost contrast.

Accepts gray and YUV clips, processes luma (brightness) only, and outputs a full-range gray clip. Interlaced clips are not supported.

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
