# vapoursynth-feel

GPU-accelerated Vulkan filters for VapourSynth. Requires VapourSynth R80 or newer and a GPU with Vulkan 1.4.

```bash
# Filters only
pip install vapoursynth-feel

# With the Python functions (installs vs-jetpack)
pip install vapoursynth-feel[jetpack]
```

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

clip = depth(clip, 16)  # or 32 for float
```

## Filters

- **Denoising:** [BM3D](filters/bm3d.md), [DFTTest](filters/dfttest.md), [NLMeans](filters/nlmeans.md), [WNNM](filters/wnnm.md)
- **MVUtensils:** [Super](filters/super.md), [Analyse](filters/analyse.md), [AnalyseMany](filters/analysemany.md), [Recalculate](filters/recalculate.md), [Degrain](filters/degrain.md)
- **Antialiasing:** [BasedAA](filters/basedaa.md), [EEDI3](filters/eedi3.md), [EEDI3AA](filters/eedi3aa.md), [NNEDI3](filters/nnedi3.md)
- **Debanding:** [Deband](filters/deband.md), [Grainer](filters/grainer.md)
- **Cleanup:** [DeblockQED](filters/deblockqed.md), [DehaloAlpha](filters/dehaloalpha.md), [EdgeCleaner](filters/edgecleaner.md), [FineDehalo](filters/finedehalo.md), [HQDering](filters/hqdering.md)
- **Sharpening:** [AWarp](filters/awarp.md), [AWarpSharp](filters/awarpsharp.md), [ContraSharp](filters/contrasharp.md), [FineSharp](filters/finesharp.md), [Unsharpen](filters/unsharpen.md)
- **Blurring:** [Bilateral](filters/bilateral.md), [GaussBlur](filters/gaussblur.md)
- **Masking:** [DebandDetailMask](filters/debanddetailmask.md), [Hysteresis](filters/hysteresis.md), [Retinex](filters/retinex.md)
- **Utility:** [Box](filters/box.md), [Repair](filters/repair.md)
- **Python:** [feel_aa](functions/feel_aa.md), [feel_degrain](functions/feel_degrain.md), [Backend](functions/backend.md)

Speed notes on the pages, such as "about 2x as slow", were measured at 1080p on one GPU, with luma only.
