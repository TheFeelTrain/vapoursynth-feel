# vapoursynth-feel

GPU-accelerated filters in Vulkan for VapourSynth. They need VapourSynth R80 or newer and a GPU with Vulkan 1.4.

```bash
# Filters only
pip install vapoursynth-feel

# With what the Python functions need
pip install vapoursynth-feel[jetpack]
```

## Formats

Unless its page says otherwise, a filter takes 16-bit integer, 16-bit float, or 32-bit float clips and rejects any other depth. Convert other clips first, for example 8-bit 4:2:0:

```python
clip = core.resize.Point(clip, format=vs.YUV420P16)
```

## Filters

Where a page says how much time a setting takes, it was measured at 1080p on one GPU, with luma only. Other GPUs and clips differ.

### vszip

These are in [vszip](https://github.com/dnjulek/vapoursynth-zip) too, with mostly the same arguments. Where they differ, the page says so.

- [Bilateral](filters/bilateral.md) blurs, but keeps edges
- [BM3D](filters/bm3d.md) removes noise by averaging similar blocks
- [Deband](filters/deband.md) smooths color banding
- [DFTTest](filters/dfttest.md) removes noise by its frequencies
- [EEDI3](filters/eedi3.md) fills in missing lines along edges
- [GaussBlur](filters/gaussblur.md) blurs
- [NLMeans](filters/nlmeans.md) removes noise by averaging similar pixels
- [NNEDI3](filters/nnedi3.md) fills in missing lines with a neural network
- [WNNM](filters/wnnm.md) removes noise, slower than BM3D

### MVUtensils

The motion filters of [MVUtensils](https://github.com/myrsloik/mvutensils). [`vsfeel.feel_degrain`](functions/feel_degrain.md) runs them all in one call.

- [Super](filters/super.md) prepares a clip for the search
- [AnalyseMany](filters/analysemany.md) follows every block through the frames
- [Analyse](filters/analyse.md) does that for one frame
- [Recalculate](filters/recalculate.md) refines the result with smaller blocks
- [Degrain](filters/degrain.md) averages the blocks that belong together

### vs-jetpack

Each of these does what a function of [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) does. The arguments and defaults are the same and the output matches within rounding, unless the page says otherwise.

- [AWarpSharp](filters/awarpsharp.md) makes lines thinner and sharper
- [BasedAA](filters/basedaa.md) removes stair steps on edges
- [ContraSharp](filters/contrasharp.md) sharpens a denoised clip
- [DebandDetailMask](filters/debanddetailmask.md) finds what debanding should leave alone
- [DeblockQED](filters/deblockqed.md) removes the squares of strong compression
- [DehaloAlpha](filters/dehaloalpha.md) removes halos
- [EdgeCleaner](filters/edgecleaner.md) removes dirt and ringing beside lines
- [EEDI3AA](filters/eedi3aa.md) is antialiasing for the whole frame
- [FineDehalo](filters/finedehalo.md) removes halos, only around lines
- [FineSharp](filters/finesharp.md) sharpens fine detail
- [Grainer](filters/grainer.md) adds grain
- [HQDering](filters/hqdering.md) removes ringing
- [Retinex](filters/retinex.md) evens out the lighting
- [Unsharpen](filters/unsharpen.md) sharpens

### Other plugins

- [AWarp](filters/awarp.md) moves the picture towards the bright parts of a mask
- [Box](filters/box.md) resizes by averaging
- [Hysteresis](filters/hysteresis.md) combines a strict and a loose mask
- [Repair](filters/repair.md) limits a filtered clip to its source

## Python functions

These come with the package and need `vapoursynth-feel[jetpack]`.

- [feel_aa](functions/feel_aa.md) is vs-jetpack's `based_aa` on the GPU
- [feel_degrain](functions/feel_degrain.md) is vs-jetpack's `mc_degrain` on the GPU
- [Backend](functions/backend.md) lets functions of vs-jetpack use these filters
