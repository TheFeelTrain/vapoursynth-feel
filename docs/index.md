# vapoursynth-feel

GPU-accelerated Vulkan filters for VapourSynth. Requires VapourSynth R80 or newer and a GPU with Vulkan 1.4.

```bash
# Filters only
pip install vapoursynth-feel

# With the Python functions (installs vs-jetpack)
pip install vapoursynth-feel[jetpack] --extra-index-url https://jaded-encoding-thaumaturgy.github.io/vs-wheels/simple
```

## Filters

- **Denoising:** [BM3D](filters/bm3d.md), [DFTTest](filters/dfttest.md), [NLMeans](filters/nlmeans.md), [WNNM](filters/wnnm.md)
- **MVUtensils:** [Analyse](filters/analyse.md), [AnalyseMany](filters/analysemany.md), [Compensate](filters/compensate.md), [Degrain](filters/degrain.md), [OcclusionMask](filters/motionmasks.md), [Recalculate](filters/recalculate.md), [SADMask](filters/motionmasks.md), [SCDetection](filters/scdetection.md), [Super](filters/super.md), [VectorLengthMask](filters/motionmasks.md)
- **Interpolation:** [EEDI3](filters/eedi3.md), [Model](filters/model.md) (ArtCNN), [NNEDI3](filters/nnedi3.md)
- **Antialiasing:** [BasedAA](filters/basedaa.md), [EEDI3AA](filters/eedi3aa.md)
- **Debanding:** [AddNoise](filters/addnoise.md), [Deband](filters/deband.md), [DebandDetailMask](filters/debanddetailmask.md), [Grainer](filters/grainer.md)
- **Cleanup:** [DCTFilter](filters/dctfilter.md), [Deblock](filters/deblock.md), [DeblockQED](filters/deblockqed.md), [DehaloAlpha](filters/dehaloalpha.md), [EdgeCleaner](filters/edgecleaner.md), [FineDehalo](filters/finedehalo.md), [HQDering](filters/hqdering.md)
- **Sharpening:** [AWarp](filters/awarp.md), [AWarpSharp](filters/awarpsharp.md), [ContraDehalo](filters/contradehalo.md), [ContraSharp](filters/contrasharp.md), [FineSharp](filters/finesharp.md), [Unsharpen](filters/unsharpen.md)
- **Blurring:** [Bilateral](filters/bilateral.md), [GaussBlur](filters/gaussblur.md)
- **Masking:** [Hysteresis](filters/hysteresis.md), [Retinex](filters/retinex.md)
- **Utility:** [Box](filters/box.md), [Median](filters/median.md), [RemoveGrain](filters/removegrain.md), [Repair](filters/repair.md)
- **Python functions:** [feel_aa](functions/feel_aa.md), [feel_clamp](functions/feel_clamp.md), [feel_degrain](functions/feel_degrain.md), [prefilter_to_full_range](functions/prefilter_to_full_range.md)

See [Backend](functions/backend.md) for how to use these filters inside of vs-jetpack functions.

## Formats

Unless a page states otherwise, every filter accepts 16-bit integer, 16-bit float, and 32-bit float clips while rejecting other bit depths. Convert other clips first, for example 8-bit 4:2:0:

```python title="Vanillia VapourSynth"
# 16-bit integer
clip = core.resize.Point(clip, format=vs.YUV420P16)

# 32-bit float
clip = core.resize.Point(clip, format=vs.YUV420PS)
```

```python title="vs-jetpack"
from vstools import depth

# 16-bit integer
clip = depth(clip, 16)

# 32-bit float
clip = depth(clip, 32)
```
