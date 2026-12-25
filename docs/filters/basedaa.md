# BasedAA

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, using [NNEDI3](nnedi3.md) as the upscaler.

Removes [aliasing](https://en.wikipedia.org/wiki/Jaggies) (stair-stepping) on lines and edges while leaving the rest of the frame untouched. It supersamples the frame 2x, antialiases the edges with [EEDI3](eedi3.md), and downscales back to the original size.

```python
core.vsfeel.BasedAA(clip clip[,
    clip    mask,                   # custom edge mask; default: built from clip using mask_thr
    int     mask_thr=60,            # edge detection threshold, 0..255; higher = fewer edges
    float   alpha=0.125,            # as in EEDI3
    float   beta=0.25,
    float   gamma=40,
    float[] vthresh=[12, 24, 4],    # vthresh0, vthresh1, and vthresh2 of EEDI3
    int     postfilter=1,           # 1 = limit output with a bilateral filter; 0 = disable
    int     show_mask=0])           # 1 = output the edge mask instead of the filtered clip
```

- Accepts gray and YUV clips. Processes luma only.
- Raising `mask_thr` restricts antialiasing to stronger edges. Lowering it includes fainter edges. Use `show_mask=1` to inspect the mask.
- `mask` must match the dimensions, frame count, bit depth, and sample type (integer or float) of `clip`, and may be gray. `mask_thr` and `show_mask` are ignored when `mask` is supplied.
- `mask` blends proportionally (half range gives half the effect). Pixels where the mask is `0` skip the edge search, so a tighter mask also runs faster.
- `alpha`, `beta`, `gamma`, and `vthresh` correspond to the [EEDI3](eedi3.md) parameters (`vthresh` sets `vthresh0`, `vthresh1`, and `vthresh2`).
- Set `postfilter=0` to keep the full EEDI3 effect without bilateral limiting.
- Separate interlaced clips into fields before calling this filter.

## Examples

```python
# Antialias only the strongest edges
aa = core.vsfeel.BasedAA(clip, mask_thr=120)
```

## Instead of vs-jetpack's based_aa

```python title="vs-jetpack"
from vsaa import NNEDI3, based_aa

aa = based_aa(clip, supersampler=NNEDI3(gpu=True))
```

```python title="vsfeel"
aa = core.vsfeel.BasedAA(clip)
```

On two test clips, fewer than 1 in 10,000 pixels differed by more than one 8-bit step, and none by more than five. If you need a different upscaler, `pscale`, or a prefilter, use [`vsfeel.feel_aa`](../functions/feel_aa.md).
