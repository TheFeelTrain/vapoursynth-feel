# NNEDI3

Interpolates missing lines with a small neural network, for deinterlacing and enlarging.

Vulkan version of [vapoursynth-nnedi3](https://github.com/dubhater/vapoursynth-nnedi3) by dubhater. Original Avisynth version by tritical.

```python
core.vsfeel.NNEDI3(clip clip, int field[,
    int     dh=0,                   # 1 = double the height, keeping every source line
    int[]   planes,                 # planes to process; default: all
    int     nsize=6,                # neighborhood of the predictor, 0..6, see below
    int     nns=1,                  # neurons of the predictor, 0..4: 16, 32, 64, 128, or 256
    int     qual=1,                 # 1 or 2: number of predictor networks that are averaged
    int     etype=0,                # 0 = weights trained on absolute error, 1 = on squared error
    int     pscrn=2])               # prescreener, 0..4, see below
```

- `nsize`: 0 = 8x6 pixels, 1 = 16x6, 2 = 32x6, 3 = 48x6, 4 = 8x4, 5 = 16x4, 6 = 32x4.
- `pscrn`: the prescreener finds pixels for which cubic interpolation is good enough. 0 = off, every pixel goes through the predictor. 1 = the original prescreener. 2, 3, and 4 = the new one at level 0, 1, and 2, which leaves fewer and fewer pixels to cubic interpolation, so it gets slower and slightly better.
- Time per frame against the default: `nns=3` 2x, `nns=4` 3.7x, `qual=2` 1.4x, `nsize=3` 1.8x, `pscrn=4` 2x. `pscrn=0` can take 10 to 20 times as long. These depend on the clip, because more detail means fewer pixels skip the predictor.

`field` means the same as in [EEDI3](eedi3.md): 0 keeps the odd lines, 1 the even ones, and 2 and 3 are the double-rate variants, which are not allowed with `dh=1`. Frame properties override it differently:

- `_FieldBased` only sets which field comes first for 2 and 3. It never changes 0 and 1.
- With `dh=1`, a `_Field` of 0 acts as `field=1`, and 1 acts as `field=0`.

## Examples

```python
# Deinterlace to twice the frame rate, top field first
bobbed = core.vsfeel.NNEDI3(clip, field=3)

# Double the height, better and slower
doubled = core.vsfeel.NNEDI3(clip, field=1, dh=True, nns=4, qual=2)
```

To use it as a scaler in vs-jetpack, there is [`vsfeel.NNEDI3`](../functions/backend.md).
