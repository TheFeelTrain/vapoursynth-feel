# vapoursynth-feel

GPU-accelerated Vulkan filters for VapourSynth. Requires VapourSynth R80 or newer and a GPU with Vulkan 1.4.

```bash
# Filters only
pip install vapoursynth-feel

# With the Python functions (installs vs-jetpack)
pip install vapoursynth-feel[jetpack]
```

## Filters

- **Denoising:** [BM3D](filters/bm3d.md), [DFTTest](filters/dfttest.md), [NLMeans](filters/nlmeans.md), [WNNM](filters/wnnm.md)
- **MVUtensils:** [feel_degrain](functions/feel_degrain.md), [Super](filters/super.md), [Analyse](filters/analyse.md), [AnalyseMany](filters/analysemany.md), [Recalculate](filters/recalculate.md), [Degrain](filters/degrain.md)
- **Interpolation:** [EEDI3](filters/eedi3.md), [NNEDI3](filters/nnedi3.md)
- **Antialiasing:** [BasedAA](filters/basedaa.md), [EEDI3AA](filters/eedi3aa.md), [feel_aa](functions/feel_aa.md)
- **Debanding:** [Deband](filters/deband.md), [DebandDetailMask](filters/debanddetailmask.md), [Grainer](filters/grainer.md)
- **Cleanup:** [DCTFilter](filters/dctfilter.md), [Deblock](filters/deblock.md), [DeblockQED](filters/deblockqed.md), [DehaloAlpha](filters/dehaloalpha.md), [EdgeCleaner](filters/edgecleaner.md), [FineDehalo](filters/finedehalo.md), [HQDering](filters/hqdering.md)
- **Sharpening:** [AWarp](filters/awarp.md), [AWarpSharp](filters/awarpsharp.md), [ContraSharp](filters/contrasharp.md), [FineSharp](filters/finesharp.md), [Unsharpen](filters/unsharpen.md)
- **Blurring:** [Bilateral](filters/bilateral.md), [GaussBlur](filters/gaussblur.md)
- **Masking:** [Hysteresis](filters/hysteresis.md), [Retinex](filters/retinex.md)
- **Utility:** [Box](filters/box.md), [Repair](filters/repair.md)

To run vs-jetpack's own functions on these filters, see [vs-jetpack backend](functions/backend.md).

Speed notes on the pages, such as "about 2x as slow", were measured at 1080p on one GPU, with luma only.

## Formats

Unless a page states otherwise, every filter accepts 16-bit integer, 16-bit float, and 32-bit float clips and rejects other bit depths. Convert other clips first, for example 8-bit 4:2:0:

```python
# 16-bit integer
clip = core.resize.Point(clip, format=vs.YUV420P16)

# 32-bit float
clip = core.resize.Point(clip, format=vs.YUV420PS)
```

```python
# With vs-jetpack installed
from vstools import depth

# 16-bit integer
clip = depth(clip, 16)

# 32-bit float
clip = depth(clip, 32)
```
