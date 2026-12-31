# Grainer

Vulkan version of `Grainer` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the noise of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w and of [libplacebo](https://github.com/haasn/libplacebo) by haasn.

Adds [film grain](https://en.wikipedia.org/wiki/Film_grain) or synthetic noise, with options to make it coarser, change slowly across frames, or avoid bright, dark, or neutral areas.

```python
core.vsfeel.Grainer(
    clip clip,
    float[] strength[,
    string type="gauss",
    bool static=False,
    float[] size=2,
    int seed=-1,
    float[] scale=1,
    float[] sharp,
    float[] temporal=[0, 0],
    float[] protect_edges=1,
    float protect_edges_blend=0,
    bool protect_neutral_chroma,
    float protect_neutral_chroma_blend,
    float luma_scaling,
    int[] planes,
    bool neutral_out=False,
    bool norm_brightness=False,
    float hcorr=0,
    float vcorr=0,
    int every=1]
)
```

## Parameters

- ### `strength`
    (float[], range: >= 0): How strong the grain is, as one value for all planes or `[luma, chroma]` (brightness and color). Scales differ by type: with `gauss`, `4` looks twice as strong as `1`, while higher `poisson` values add less grain.
- ### `type`
    (string / int, default: `"gauss"`): Look of the grain. Integers `0` to `4` are shorthand for `gauss`, `perlin`, `simplex`, `fbm_simplex`, and `poisson`, as in vs-noise and AddNoise:

    | `type` | Look |
    |---|---|
    | `gauss` | Fine and even, like film or a camera sensor |
    | `perlin`, `simplex` | Soft blobs of one size, controlled by `size` |
    | `fbm_simplex` | Soft blobs of five sizes layered together |
    | `poisson` | Camera-sensor style. Higher `strength` gives **less** grain |
    | `placebo` | libplacebo's uniform grain |

- ### `static`
    (bool, default: `False`): Set to `True` to freeze the same grain pattern on every frame.
- ### `size`
    (float[], default: 2): Pattern size as one value or `[width, height]` for `perlin`, `simplex`, and `fbm_simplex`.
- ### `seed`
    (int, default: -1): Starting number for the random pattern. Change it to get a different pattern. Ignored by `placebo`.
- ### `scale`
    (float[], default: 1, range: >= 0.25): Changes the size of the grain, as one value or `[width, height]`:

    - Above `1`, the grain is generated at a lower resolution and scaled up to match the clip, which makes it coarser.
    - Below `1`, the grain is generated at a higher resolution and scaled down, which makes it weaker: at `0.5`, `gauss` is about half as strong. The blobs of `perlin`, `simplex`, and `fbm_simplex` get smaller, too. To make up for the weaker grain, raise `strength` (with `poisson`, lower it). Lower values of `scale` take longer.

- ### `sharp`
    (float[], optional): Scales the grain with a bicubic filter when `scale` isn't `1`, both up and down. By default, Lanczos is used instead. A single value replaces `scaler=GrainFactoryBicubic(sharp)` from vs-jetpack and uses the same numbers: `50` is Catmull-Rom, and higher values are sharper. Two values `[b, c]` set B and C of the bicubic filter like `scaler=Bicubic(b, c)` in vs-jetpack, such as `[1/3, 1/3]` for Mitchell.
- ### `temporal`
    (float[], default: `[0, 0]`): Blends grain across neighboring frames so it shimmers less, given as `[weight (0..1), radius (0..15)]`.
- ### `protect_edges`, `protect_edges_blend`
    (float[] / float, defaults: 1, 0): Keeps grain from pushing near-black or near-white pixels out of range (`0` turns it off, or pass custom `[low, high]` limits per plane). Two flags work as in vs-jetpack, so `[1, 0]` is `(True, False)`, with `1` for the usual limit of that side and `0` for the darkest or brightest value the format has. Next to a real low limit, the high one can be such a flag too, but next to a real high limit, a low `0` or `1` is an ordinary limit. `protect_edges_blend` fades grain out smoothly near those limits, in the clip's native scale (in 16-bit integer, `256` equals one 8-bit step).
- ### `protect_neutral_chroma`, `protect_neutral_chroma_blend`
    (bool / float, defaults: `True` for YUV, 2 on an 8-bit scale): Keeps color grain off neutral gray areas. `protect_neutral_chroma_blend` is the fade range around gray, in the clip's native scale.
- ### `luma_scaling`
    (float, default: 0): Reduces grain in bright areas (higher removes more from highlights) or in dark areas when negative. `0` turns it off.
- ### `planes`
    (int[], default: all): Which planes to process (`0` is luma, `1` is U, and `2` is V in YUV).
- ### `neutral_out`
    (bool, default: `False`): Set to `True` to output only the grain on neutral gray (around `0` in float clips) instead of adding it to `clip`.
- ### `norm_brightness`
    (bool, default: `False`): Set to `True` to keep each frame's average brightness unchanged.
- ### `hcorr`, `vcorr`
    (float, defaults: 0, 0, range: 0..1): Streaks grain horizontally or vertically (`gauss` only).
- ### `every`
    (int, default: 1, range: >= 1): Updates the grain pattern every `N` frames instead of every frame.

Also accepts 8- to 15-bit integer clips. If the clip is on the CPU, `gauss` can be faster on CPU because of transfer overhead. The other grain types are normally faster on the GPU.

To add only the noise of vs-noise, without these options, use [AddNoise](addnoise.md).

## Examples

```python
# Coarser, slowly changing grain, weaker on chroma
grained = core.vsfeel.Grainer(clip, [3, 1], scale=1.5, temporal=[0.3, 2])

grained = core.vsfeel.Grainer(clip, 1.5, type="simplex", size=2.5)

# Coarser across, finer down
grained = core.vsfeel.Grainer(clip, 4, type="perlin", scale=[1.5, 0.75])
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

To change the grain with a custom function before it is added, as `post_process` does:

```python
# Instead of post_process: filter the grain before adding it
clip = core.std.GPUUpload(clip)  # MergeDiff needs both clips in the same place
grain = core.vsfeel.Grainer(clip, [3, 1], neutral_out=True, protect_neutral_chroma=False)
grain = core.std.BoxBlur(grain, hradius=1, vradius=1)
grained = core.std.MergeDiff(clip, grain)
```

This matches vs-jetpack when `protect_neutral_chroma` (on by default for YUV in both) and `luma_scaling` are off, because vs-jetpack applies them after `post_process` while here they are already in `grain`. With `planes`, pass the same `planes` to `MergeDiff`, and wrap `grain` with `core.std.GPUUpload(grain)` if your function returns a CPU clip.

- `gauss`, `perlin`, `simplex`, and `fbm_simplex` match the original output apart from rounding. `poisson` looks the same, though individual grains fall in different positions.
- vs-noise reads out-of-bounds memory in two cases, so output differs there: 1 in 256 rows of `perlin`, and the green and blue planes of RGB clips with `perlin`, `simplex`, and `fbm_simplex` unless `static=True`.
- `poisson` and `placebo` on float clips, as well as negative `luma_scaling`, work here but not in vs-jetpack.
