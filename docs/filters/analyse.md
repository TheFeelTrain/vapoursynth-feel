# Analyse

[AnalyseMany](analysemany.md) for one other frame only. [Degrain](degrain.md) doesn't take the result, it needs the frames before and after.

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.Analyse(clip super[,    # from Super
    int     delta=1])               # which frame to look at: 1 = the next, -1 = the one before
```

It takes all other arguments of AnalyseMany too, except `radius`.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.Analyse(prepared, delta=-1)
```
