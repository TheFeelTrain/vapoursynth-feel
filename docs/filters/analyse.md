# Analyse

Single-frame motion search like [AnalyseMany](analysemany.md), comparing each frame against one neighboring frame. [Degrain](degrain.md) cannot use its output because it requires both past and future frames.

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

```python
core.vsfeel.Analyse(clip super[,    # prepared clip from Super
    int     delta=1])               # frame offset to search: 1 = next, -1 = previous
```

Accepts all other parameters of [AnalyseMany](analysemany.md) except `radius`.

## Examples

```python
prepared = core.vsfeel.Super(clip, blksize=16, overlap=8)
vectors = core.vsfeel.Analyse(prepared, delta=-1)
```
