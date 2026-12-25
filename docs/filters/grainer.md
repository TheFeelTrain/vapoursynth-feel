# Grainer

Vulkan version of `Grainer` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the noise of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w and of [libplacebo](https://github.com/haasn/libplacebo) by haasn.

Adds [film grain](https://en.wikipedia.org/wiki/Film_grain) or synthetic noise, with options to make it coarser, change slowly across frames, or avoid bright, dark, or neutral areas.

```python
core.vsfeel.Grainer(
    clip clip,
    float[] strength[,
    string type="gauss",
    int static=0,
    float[] size=2,
    int seed=-1,
    float[] scale=1,
    float sharp,
    float[] temporal=[0, 0],
    float[] protect_edges=1,
    float protect_edges_blend=0,
    int protect_neutral_chroma,
    float protect_neutral_chroma_blend,
    float luma_scaling,
    int[] planes,
    int neutral_out=0,
    int norm_brightness=0,
    float hcorr=0,
    float vcorr=0,
    int every=1]
)
```

## Parameters

- ### `strength`
    (float[], range: >= 0): How strong the grain is: one value for all planes, or `[luma, chroma]` (brightness and color). Scales differ by type: with `gauss`, `4` looks twice as strong as `1`, while higher `poisson` values add less grain.
- ### `type`
    (string, default: `"gauss"`): Look of the grain:

    | `type` | Look |
    |---|---|
    | `gauss` | Fine and even, like film or a camera sensor |
    | `perlin`, `simplex` | Soft blobs of one size, controlled by `size` |
    | `fbm_simplex` | Soft blobs of five sizes layered together |
    | `poisson` | Camera-sensor style; higher `strength` gives **less** grain |
    | `placebo` | libplacebo's uniform grain |

- ### `static`
    (int, default: 0): Set to `1` to freeze the same grain pattern on every frame.
- ### `size`
    (float[], default: 2): Pattern size as one value or `[width, height]` for `perlin`, `simplex`, and `fbm_simplex`.
- ### `seed`
    (int, default: -1): Starting number for the random pattern; change it to get a different pattern. Ignored by `placebo`.
- ### `scale`
    (float[], default: 1, range: >= 1): Makes grain coarser by generating it smaller and upscaling it, as one value or `[width, height]`.
- ### `sharp`
    (float, optional): Bicubic sharpness for upscaling the grain when `scale` is above `1`; by default, Lanczos is used instead.
- ### `temporal`
    (float[], default: `[0, 0]`): Blends grain across neighboring frames so it shimmers less, given as `[weight (0..1), radius (0..15)]`.
- ### `protect_edges`, `protect_edges_blend`
    (float[] / float, defaults: 1, 0): Keeps grain from pushing near-black or near-white pixels out of range (`0` turns it off, or pass custom `[low, high]` limits per plane). `protect_edges_blend` fades grain out smoothly near those limits, in the clip's native scale (in 16-bit integer, `256` equals one 8-bit step).
- ### `protect_neutral_chroma`, `protect_neutral_chroma_blend`
    (int / float, defaults: on for YUV, 2 on an 8-bit scale): Keeps color grain off neutral gray areas. `protect_neutral_chroma_blend` is the fade range around gray, in the clip's native scale.
- ### `luma_scaling`
    (float, default: 0): Reduces grain in bright areas (higher removes more from highlights) or in dark areas when negative. `0` turns it off.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).
- ### `neutral_out`
    (int, default: 0): Set to `1` to output only the grain on neutral gray (around `0` in float clips) instead of adding it to `clip`.
- ### `norm_brightness`
    (int, default: 0): Set to `1` to keep each frame's average brightness unchanged.
- ### `hcorr`, `vcorr`
    (float, defaults: 0, 0, range: 0..1): Streaks grain horizontally or vertically (`gauss` only).
- ### `every`
    (int, default: 1, range: >= 1): Updates the grain pattern every `N` frames instead of every frame.

Also accepts 8- to 15-bit integer clips. If the clip is on the CPU, `gauss` can be faster on CPU because of transfer overhead; the other grain types are normally faster on the GPU.

## Examples

```python
# Coarser, slowly changing grain, weaker on chroma
grained = core.vsfeel.Grainer(clip, [3, 1], scale=1.5, temporal=[0.3, 2])

grained = core.vsfeel.Grainer(clip, 1.5, type="simplex", size=2.5)
```

## Instead of vs-jetpack's Grainer

```python title="vs-jetpack"
from vsdeband import Grainer

grained = Grainer.GAUSS(clip, 2, temporal=(0.25, 2), luma_scaling=8)

# Another grain type
grained = Grainer.PERLIN(clip, (1.65, 0.65), size=3.0, seed=333)
```

```python title="vsfeel"
grained = core.vsfeel.Grainer(clip, 2, temporal=[0.25, 2], luma_scaling=8)

# Another grain type
grained = core.vsfeel.Grainer(clip, [1.65, 0.65], type="perlin", size=3.0, seed=333)
```

- `gauss`, `perlin`, `simplex`, and `fbm_simplex` match the original output apart from rounding. `poisson` looks the same, though individual grains fall in different positions.
- vs-noise reads out-of-bounds memory in two cases, so output differs there: 1 in 256 rows of `perlin`, and the green and blue planes of RGB clips with `perlin`, `simplex`, and `fbm_simplex` unless `static=True`.
- `poisson` and `placebo` on float clips, as well as negative `luma_scaling`, work here but not in vs-jetpack.
