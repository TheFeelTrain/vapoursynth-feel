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

## Filters

Where a page lists relative frame times, they were measured at 1080p on one GPU on luma only. Other GPUs and clips will differ.

### vszip

These filters also exist in [vszip](https://github.com/dnjulek/vapoursynth-zip) with mostly the same arguments. Differences are noted on each page.

- [Bilateral](filters/bilateral.md): edge-preserving blur
- [BM3D](filters/bm3d.md): block-matching 3D denoiser
- [Deband](filters/deband.md): smooths color banding
- [DFTTest](filters/dfttest.md): frequency-domain denoiser
- [EEDI3](filters/eedi3.md): edge-directed line interpolation
- [GaussBlur](filters/gaussblur.md): Gaussian blur
- [NLMeans](filters/nlmeans.md): non-local means denoiser
- [NNEDI3](filters/nnedi3.md): neural-network line interpolation
- [WNNM](filters/wnnm.md): weighted nuclear norm denoiser, slower than BM3D

### MVUtensils

Motion-compensated denoising filters from [MVUtensils](https://github.com/myrsloik/mvutensils). [`vsfeel.feel_degrain`](functions/feel_degrain.md) runs them all in one call.

- [Super](filters/super.md): prepares a clip for motion search
- [AnalyseMany](filters/analysemany.md): tracks blocks across neighboring frames
- [Analyse](filters/analyse.md): tracks blocks against one neighboring frame
- [Recalculate](filters/recalculate.md): refines motion vectors with smaller blocks
- [Degrain](filters/degrain.md): motion-compensated temporal denoiser

### vs-jetpack

GPU equivalents of [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) functions. Arguments and defaults match and output matches within rounding, unless noted otherwise.

- [AWarpSharp](filters/awarpsharp.md): thins and sharpens lines
- [BasedAA](filters/basedaa.md): edge-masked antialiasing
- [ContraSharp](filters/contrasharp.md): contra-sharpens a denoised clip
- [DebandDetailMask](filters/debanddetailmask.md): builds a detail mask to protect from debanding
- [DeblockQED](filters/deblockqed.md): reduces 8x8 compression blocking
- [DehaloAlpha](filters/dehaloalpha.md): removes sharpening halos
- [EdgeCleaner](filters/edgecleaner.md): cleans light ringing and artifacts along lines
- [EEDI3AA](filters/eedi3aa.md): full-frame EEDI3 antialiasing
- [FineDehalo](filters/finedehalo.md): removes halos only in a band around lines
- [FineSharp](filters/finesharp.md): sharpens fine detail
- [Grainer](filters/grainer.md): adds film grain or synthetic noise
- [HQDering](filters/hqdering.md): removes ringing around lines
- [Retinex](filters/retinex.md): evens out lighting and lifts dark detail
- [Unsharpen](filters/unsharpen.md): unsharp masking

### Other plugins

- [AWarp](filters/awarp.md): warps pixels toward bright areas of a mask
- [Box](filters/box.md): box-kernel resizer
- [Hysteresis](filters/hysteresis.md): combines a strict mask and a loose mask
- [Repair](filters/repair.md): clamps a filtered clip to a reference neighborhood

## Python functions

Included in the package. Requires `vapoursynth-feel[jetpack]`.

- [feel_aa](functions/feel_aa.md): vs-jetpack's `based_aa` on the GPU
- [feel_degrain](functions/feel_degrain.md): vs-jetpack's `mc_degrain` on the GPU
- [Backend](functions/backend.md): lets vs-jetpack functions use vapoursynth-feel filters
