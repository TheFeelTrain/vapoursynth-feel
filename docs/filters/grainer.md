# Grainer

Vulkan version of `Grainer` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the noise of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w and of [libplacebo](https://github.com/haasn/libplacebo) by haasn.

Adds [film grain](https://en.wikipedia.org/wiki/Film_grain) or synthetic noise with optional scaling, temporal blending, and brightness or edge protection.

```python
core.vsfeel.Grainer(clip clip,
    float[] strength[,              # grain strength; one value, or [luma, chroma]
    string  type="gauss",           # grain type, see below
    int     static=0,               # 1 = keep the same grain pattern on every frame
    float[] size=2,                 # pattern size (width, height) for perlin, simplex, fbm_simplex
    int     seed=-1,                # RNG seed for a different pattern; ignored by placebo
    float[] scale=1,                # coarseness scale factor (width, height), >= 1
    float   sharp,                  # Bicubic sharpness for scaling grain; default: Lanczos
    float[] temporal=[0, 0],        # temporal grain blend: [weight (0..1), radius (0..15)]
    float[] protect_edges=1,        # avoid grain that clips black/white; 0 = off
    float   protect_edges_blend=0,  # transition range for fading grain near these limits
    int     protect_neutral_chroma, # 1 = no chroma grain on gray; default: on for YUV
    float   protect_neutral_chroma_blend, # fade range around gray; default: 2 on an 8-bit scale
    float   luma_scaling,           # reduce grain in bright areas (higher = less); < 0 in dark; 0 = off
    int[]   planes,                 # planes to process; default: all
    int     neutral_out=0,          # 1 = output only the grain on neutral gray
    int     norm_brightness=0,      # 1 = preserve frame average brightness
    float   hcorr=0,                # horizontal grain correlation, 0..1; gauss only
    float   vcorr=0,                # vertical grain correlation, 0..1; gauss only
    int     every=1])               # update grain every N frames
```

| `type` | Grain |
|---|---|
| `gauss` | fine and even, like film or a camera sensor |
| `perlin`, `simplex` | soft blobs of one size, set by `size` |
| `fbm_simplex` | blobs of five sizes at once |
| `poisson` | like photons on a camera sensor; here a **higher** `strength` means less grain |
| `placebo` | the grain of libplacebo, each value equally likely |

- Also accepts 8- to 15-bit integer clips.
- `protect_edges` also accepts custom `[low, high]` limits per plane.
- These limits, `protect_edges_blend`, and `protect_neutral_chroma_blend` use the clip's native sample scale: in 16-bit integer, `256` equals one 8-bit step.
- If the clip is on the CPU, `gauss` can be faster on CPU because of upload and download overhead. The other grain types take the CPU about 3 to 170 times as long as `gauss`, so the GPU is normally faster for them.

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
