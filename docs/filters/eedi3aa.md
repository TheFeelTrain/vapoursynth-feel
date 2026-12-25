# EEDI3AA

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

Full-frame antialiasing using [EEDI3](eedi3.md). For edge-masked antialiasing with supersampling and postfiltering, use [BasedAA](basedaa.md).

Replaces a four-step vs-jetpack chain in one call: double-rate EEDI3 averaged across both fields, followed by the same pass horizontally with EEDI3H.

```python
core.vsfeel.EEDI3AA(clip clip, int field[, ...,     # accepts all EEDI3 parameters
    clip    sclip,                  # same format and size as clip, with 2 frames per input frame
    clip    mclip])                 # edge mask; black pixels get plain cubic interpolation
```

- `field` must be `2` or `3`. Both produce the same output unless the two `sclip` frames in a pair differ.
- `dh` is not supported.
- Every processed plane must have even width and height.
- `mclip` must be gray and match the dimensions and frame count of `clip` (any bit depth). Black pixels still get interpolated. To leave parts of the frame untouched, use [BasedAA](basedaa.md).

## Examples

```python
aa = core.vsfeel.EEDI3AA(clip, field=3, alpha=0.125, gamma=40, vthresh0=12, vthresh1=24)
```
