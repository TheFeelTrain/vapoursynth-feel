# EEDI3AA

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

Applies full-frame antialiasing using [EEDI3](eedi3.md), replacing a four-step vertical and horizontal vs-jetpack chain in one call. For edge-masked antialiasing that leaves flat areas untouched, use [BasedAA](basedaa.md).

```python
core.vsfeel.EEDI3AA(
    clip clip,
    int field[,
    ...,
    clip sclip,
    clip mclip]
)
```

## Parameters

Accepts all parameters of [EEDI3](eedi3.md) except `dh`, with these differences:

- ### `field`
    (int, values: 2 or 3): Double-rate field order. Both values give the same result unless the two frames of a pair in `sclip` differ.
- ### `sclip`
    (clip, optional): Fallback clip for failed checks. Must match `clip` in format and size, with 2 frames per input frame.
- ### `mclip`
    (clip, optional): Grayscale mask (a clip marking which pixels get the edge search). Black pixels still fall back to cubic interpolation rather than staying untouched; use [BasedAA](basedaa.md) to skip flat areas. Must be gray and match `clip` in dimensions and frame count (any bit depth).

Every processed plane must have even width and height.

## Examples

```python
aa = core.vsfeel.EEDI3AA(
    clip, field=3, alpha=0.125, gamma=40, vthresh0=12, vthresh1=24
)
```

In vs-jetpack, [`vsfeel.EEDI3`](../functions/backend.md#vsfeeleedi3) uses this filter for antialiasing.
