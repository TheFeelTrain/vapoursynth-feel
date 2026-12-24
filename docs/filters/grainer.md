# Grainer

Adds [film grain](https://en.wikipedia.org/wiki/Film_grain) or other noise.

Vulkan version of `Grainer` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the noise of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w and of [libplacebo](https://github.com/haasn/libplacebo) by haasn.

```python
core.vsfeel.Grainer(clip clip,
    float[] strength[,              # how much grain; one value, or one for luma and one for chroma
    string  type="gauss",           # kind of grain, see below
    int     static=0,               # 1 = the same grain in every frame
    float[] size=2,                 # size of the pattern (width, height); for perlin, simplex, and fbm_simplex
    int     seed=-1,                # another number gives other grain; not for placebo
    float[] scale=1,                # makes the grain this many times coarser (width, height); 1 or more
    float   sharp,                  # sharpness of the Bicubic that scales it; default: Lanczos
    float[] temporal=[0, 0],        # blends in the grain of nearby frames: how much (0..1), how many (0..15)
    float[] protect_edges=1,        # no grain where it would go below black or above white; 0 = off
    float   protect_edges_blend=0,  # fades the grain out over this range instead of cutting it off
    int     protect_neutral_chroma, # no chroma grain on gray; default: on for YUV
    float   protect_neutral_chroma_blend, # fades it out over this range; default: 2 of 255
    float   luma_scaling,           # less grain in bright areas, the higher the less; below 0: less in dark areas
    int[]   planes,                 # planes to process; default: all
    int     neutral_out=0,          # 1 = return only the grain, on gray
    int     norm_brightness=0,      # 1 = the grain does not change the brightness of a frame
    float   hcorr=0,                # draws the grain out sideways, 0..1; for gauss
    float   vcorr=0,                # draws the grain out downwards, 0..1; for gauss
    int     every=1])               # changes the grain only every so many frames
```

| `type` | Grain |
|---|---|
| `gauss` | fine and even, like film or a camera sensor |
| `perlin`, `simplex` | soft blobs of one size, set by `size` |
| `fbm_simplex` | blobs of five sizes at once |
| `poisson` | like photons on a camera sensor; here a **higher** `strength` means less grain |
| `placebo` | the grain of libplacebo, each value equally likely |

- It also takes integer clips with 8 to 15 bits.
- `protect_edges` also takes your own lowest and highest value, for each plane.
- If the clip isn't on the GPU anyway, `gauss` on the CPU can be faster, because copying takes time. The other types are faster here in any case.

## Examples

```python
# Coarser grain that changes slowly, less of it on chroma
grained = core.vsfeel.Grainer(clip, [3, 1], scale=1.5, temporal=[0.3, 2])

grained = core.vsfeel.Grainer(clip, 1.5, type="simplex", size=2.5)
```

## Instead of vs-jetpack's Grainer

```python
# Grainer.GAUSS(clip, 2, temporal=(0.25, 2), luma_scaling=8)
grained = core.vsfeel.Grainer(clip, 2, temporal=[0.25, 2], luma_scaling=8)

# Grainer.PERLIN(clip, (1.65, 0.65), size=3.0, seed=333)
grained = core.vsfeel.Grainer(clip, [1.65, 0.65], type="perlin", size=3.0, seed=333)
```

- `gauss`, `perlin`, `simplex`, and `fbm_simplex` give the same output, apart from rounding. `poisson` looks the same, but the grains sit in other places.
- vs-noise reads the wrong memory in two cases, which look different here: 1 in 256 rows of a `perlin` pattern, and the green and blue of RGB clips with `perlin`, `simplex`, and `fbm_simplex`, unless `static=True`.
- `poisson` and `placebo` for float clips and a negative `luma_scaling` work here, but not there.
