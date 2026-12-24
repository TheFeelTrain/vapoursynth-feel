# DehaloAlpha

Removes halos, the bright or dark outlines that sharpening leaves around lines.

Vulkan version of `dehalo_alpha` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

```python
core.vsfeel.DehaloAlpha(clip clip[,
    float[] blur=1.4,               # width of the halos, above 0 and up to 7
    float[] lowsens=50,             # 0..100; higher removes more, lower keeps more detail
    float[] highsens=50,            # 0..100; higher keeps more detail
    float   ss=1.5,                 # 1..4; enlarges the frame for the work, which keeps lines smooth; 1 = off
    float[] darkstr=0,              # how much of a dark halo is removed, 1 = all of it
    float[] brightstr=1,            # how much of a bright halo is removed
    int[]   planes=0,               # planes to process; default: luma only
    clip    blurred])               # your own blurred clip instead of blur
```

- All arguments but `ss` take one value for all planes or one per plane.
- For RGB clips, set `planes=[0, 1, 2]`.
- With `lowsens` and `highsens` both -1, no detail is protected.
- Time per frame against the default: `ss=1` half, `ss=2` 1.5x.
- `blurred` needs the size and length of `clip` and its format. It can be gray if only luma is processed.

## Examples

```python
# Dark halos too
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=2, darkstr=0.8)
```

## Instead of vs-jetpack's dehalo_alpha

```python
# vsdehalo.dehalo_alpha(clip, blur=1.8)
dehaloed = core.vsfeel.DehaloAlpha(clip, blur=1.8)

# vsdehalo.dehalo_alpha(clip, blur=(1.2, 1.8))
dehaloed = core.vsfeel.DehaloAlpha(core.vsfeel.DehaloAlpha(clip, blur=1.2), blur=1.8)
```

In 16-bit clips a few pixels in 10,000 can differ by 1 of 65535, and very rarely by 2. Float clips differ only by rounding.
