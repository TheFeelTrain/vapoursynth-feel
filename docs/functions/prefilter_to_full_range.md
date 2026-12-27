# prefilter_to_full_range

Vulkan version of `prefilter_to_full_range` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Converts a clip to full range and brightens dark areas so differences there count more in motion search. [feel_degrain](feel_degrain.md) does this by default.

It is a Python function that needs vs-jetpack and returns a GPU clip.

```python
vsfeel.prefilter_to_full_range(
    clip,
    slope=2.0,
    smooth=0.0625,
    func=None
)
```

## Parameters

- ### `slope`
    (float, default: 2.0, range: 0..`(1 + 2 * smooth) / smooth`): How much to boost differences in the darkest areas: `2` doubles them, `1` only converts the range, and lower values weaken them.
- ### `smooth`
    (float, default: 0.0625, range: > 0): How far up the brightness range the lift reaches. Higher values affect brighter pixels too.
- ### `func`
    (default: `None`): Function named in error messages.

Accepts gray and YUV clips in 8- to 16-bit integer, half float, or 32-bit float. Clips whose resolution changes work too, but run on the CPU.

Whether an integer clip is already full range is read from its first frame. Float clips always count as full range. The curve changes luma (brightness) only. Chroma changes only when the range is converted.

## Examples

```python
import vsfeel

clip = core.std.GPUUpload(clip)  # upload once, because two filters read it

# Search for motion in the prefiltered clip, but denoise the original
search = vsfeel.prefilter_to_full_range(clip)
prepared = core.vsfeel.Super(search, blksize=16, overlap=8)
vectors = core.vsfeel.AnalyseMany(prepared, radius=2)
denoised = core.vsfeel.Degrain(clip, vectors)

# feel_degrain with a weaker curve than its default
search = vsfeel.prefilter_to_full_range(clip, slope=1.5)
denoised = vsfeel.feel_degrain(clip, prefilter=search)
```

Integer clips match the original output exactly. Float clips differ only by rounding.
