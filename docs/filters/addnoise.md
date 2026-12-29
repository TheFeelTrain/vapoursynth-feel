# AddNoise

Vulkan version of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w, a fork of [VapourSynth-AddGrain](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-AddGrain) by HolyWu. Original Avisynth version by Tom Barry.

Adds random noise to a clip, like the grain of film or of a camera sensor. A little of it hides [banding](https://en.wikipedia.org/wiki/Colour_banding). [Grainer](grainer.md) uses the same noise and can also make it coarser, blend it over time, and keep it out of dark, bright, or neutral areas.

```python
core.vsfeel.AddNoise(
    clip clip[,
    float var=1.0,
    float uvar=0.0,
    int type=0,
    float hcorr=0.0,
    float vcorr=0.0,
    float xsize=2.0,
    float ysize=2.0,
    float scale,
    int seed=-1,
    bool constant=False,
    int every=1,
    int opt=0]
)
```

## Parameters

- ### `var`, `uvar`
    (floats, defaults: 1.0, 0.0, range: up to 65535): How strong the noise is, `var` for luma (brightness) and `uvar` for chroma (color). `0` adds none. Gray and RGB clips only use `var`. The scale depends on `type`, but not on the bit depth.
- ### `type`
    (int, default: 0): Kind of noise:

    | `type` | Name | Look |
    |---:|---|---|
    | `0` | Gaussian | Fine and even, like film. `var=4` looks twice as strong as `var=1` |
    | `1` | Perlin | Soft blobs of one size |
    | `2` | Simplex | Soft blobs of one size, less aligned to rows and columns |
    | `3` | Fractional Brownian motion | Simplex noise of five sizes layered together |
    | `4` | [Poisson](https://en.wikipedia.org/wiki/Shot_noise) | Like a camera sensor: more noise in bright areas, little in dark ones. A higher `var` gives **less** noise |

- ### `hcorr`, `vcorr`
    (floats, defaults: 0.0, 0.0, range: 0..1): Streaks the noise horizontally or vertically (`type=0` only). High values also weaken it, so raise `var` along with them.
- ### `xsize`, `ysize`
    (floats, defaults: 2.0, 2.0, range: >= 0.01): Width and height of the blobs, for `type` `1`, `2`, and `3`.
- ### `seed`
    (int, default: -1): Starting number for the random pattern. Change it to get a different pattern. The default gives the same noise on every run, too.
- ### `constant`
    (bool, default: `False`): Set to `True` to freeze the same noise on every frame. Not for `type=4`.
- ### `every`
    (int, default: 1, range: >= 1): Changes the noise every `N` frames instead of every frame.
- ### `scale`, `opt`
    Do nothing. They are here so that scripts for vs-noise run unchanged.

Also accepts 8- to 15-bit integer clips. If the clip is on the CPU, `type=0` can be faster with vs-noise because of transfer overhead.

## Examples

```python
# Fine grain, weaker on chroma
noisy = core.vsfeel.AddNoise(clip, var=3, uvar=1)

# Vertical streaks that look like rain
rain = core.vsfeel.AddNoise(clip, var=800, vcorr=0.9)
```

## Instead of vs-noise

```python title="vs-noise"
noisy = core.noise.Add(clip, var=5, uvar=2, type=2, seed=1)
```

```python title="vsfeel"
noisy = core.vsfeel.AddNoise(clip, var=5, uvar=2, type=2, seed=1)
```

- Types `0` to `3` match the original output exactly in integer clips and apart from rounding in float clips.
- `type=4` adds noise with the same strength and distribution, though individual grains fall in different positions. It follows `every`, which vs-noise ignores for this type, and it works on float clips.
- vs-noise reads out-of-bounds memory in two cases, so output differs there: 1 in 256 rows of blobs with `type=1`, and the green and blue planes of RGB clips with `type` `1`, `2`, and `3` unless `constant=True`.
