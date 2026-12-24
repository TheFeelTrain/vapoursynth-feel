# EEDI3AA

Antialiasing with [EEDI3](eedi3.md) for the whole frame. For edges only, and with everything around it, use [BasedAA](basedaa.md).

It does what vs-jetpack does with four calls: EEDI3 with both fields, the average of the two results, and then the same with EEDI3H.

```python
core.vsfeel.EEDI3AA(clip clip, int field[, ...,     # all arguments of EEDI3
    clip    sclip,                  # format and size of clip, with two frames for each of its frames
    clip    mclip])                 # only work where this mask is not black
```

- `field` has to be 2 or 3. Both give the same output, unless the two `sclip` frames differ.
- `dh` is not supported.
- Width and height have to be even in every plane it processes.
- `mclip` has to be gray, with the size and length of `clip`.

## Examples

```python
aa = core.vsfeel.EEDI3AA(clip, field=3, alpha=0.125, gamma=40, vthresh0=12, vthresh1=24)
```
