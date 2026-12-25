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
clip = core.resize.Point(clip, format=vs.YUV420P16)
```

```python
# With vs-jetpack installed
from vstools import depth

clip = depth(clip, 16)  # or 32 for float
```

## Filters

- **Denoising:** [BM3D](filters/bm3d.md), [DFTTest](filters/dfttest.md), [NLMeans](filters/nlmeans.md), [WNNM](filters/wnnm.md)
- **Motion (MVUtensils):** [Super](filters/super.md), [Analyse](filters/analyse.md), [AnalyseMany](filters/analysemany.md), [Recalculate](filters/recalculate.md), [Degrain](filters/degrain.md)
- **Antialiasing and interpolation:** [BasedAA](filters/basedaa.md), [EEDI3](filters/eedi3.md), [EEDI3AA](filters/eedi3aa.md), [NNEDI3](filters/nnedi3.md)
- **Debanding and grain:** [Deband](filters/deband.md), [DebandDetailMask](filters/debanddetailmask.md), [Grainer](filters/grainer.md)
- **Deblocking, dehaloing, deringing:** [DeblockQED](filters/deblockqed.md), [DehaloAlpha](filters/dehaloalpha.md), [FineDehalo](filters/finedehalo.md), [EdgeCleaner](filters/edgecleaner.md), [HQDering](filters/hqdering.md)
- **Sharpening:** [AWarp](filters/awarp.md), [AWarpSharp](filters/awarpsharp.md), [ContraSharp](filters/contrasharp.md), [FineSharp](filters/finesharp.md), [Unsharpen](filters/unsharpen.md)
- **Blurring and resizing:** [Bilateral](filters/bilateral.md), [Box](filters/box.md), [GaussBlur](filters/gaussblur.md)
- **Masks and repair:** [Hysteresis](filters/hysteresis.md), [Repair](filters/repair.md), [Retinex](filters/retinex.md)
- **Python functions:** [feel_aa](functions/feel_aa.md), [feel_degrain](functions/feel_degrain.md), [Backend](functions/backend.md)

The relative frame times on some pages were measured at 1080p on one GPU, with luma only.
