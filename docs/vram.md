# VRAM Usage

A GPU with 8 GB is enough for every filter even at 2160p. The table shows the most VRAM a script needs with only this filter in it: 4:2:0 clips with 16 bits, 16 frames at once (a 16 thread CPU), and the limit VapourSynth sets itself on a GPU with 8 GB. Measured on an RTX 5070 Ti Laptop. For AMD, a Radeon 8060S uses roughly the same. Hover over a name for its settings.

| Filter | 1080p | 2160p | Filter | 1080p | 2160p |
|---|---:|---:|---|---:|---:|
| [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | 0.5 GB | 0.9 GB | [EEDI3H](filters/eedi3.md "core.vsfeel.EEDI3H(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | 1.8 GB | 2.9 GB |
| [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | 0.4 GB | 1.1 GB | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | 3.2 GB | 6.0 GB |
| [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | 3.1 GB | 5.3 GB | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | 1.5 GB | 4.5 GB |
| [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | 0.2 GB | 0.9 GB | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | 0.5 GB | 1.5 GB |
| [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | 0.9 GB | 2.2 GB | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | 0.4 GB | 1.0 GB |
| [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | 0.4 GB | 1.0 GB | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | 0.4 GB | 1.0 GB |
| [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | 0.5 GB | 1.2 GB | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | 0.4 GB | 1.0 GB |
| [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | 0.2 GB | 0.9 GB | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | 0.2 GB | 1.0 GB |
| [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | 0.2 GB | 0.9 GB | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | 0.5 GB | 1.5 GB |
| [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | 0.4 GB | 1.0 GB | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | 0.2 GB | 0.8 GB |
| [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | 0.2 GB | 0.8 GB | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | 0.5 GB | 1.1 GB |
| [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | 0.2 GB | 0.8 GB | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | 0.5 GB | 1.2 GB |
| [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | 0.5 GB | 1.2 GB | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | 0.2 GB | 0.8 GB |
| [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | 0.5 GB | 1.4 GB | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | 0.4 GB | 1.2 GB |
| [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | 0.2 GB | 0.8 GB | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | 0.4 GB | 1.0 GB |
| [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | 1.4 GB | 2.8 GB | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | 0.6 GB | 1.5 GB |
| [EEDI3AA](filters/eedi3aa.md "core.vsfeel.EEDI3AA(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | 2.2 GB | 3.3 GB |  |  |  |

Note that a script that does nothing but upload and download while running no vsfeel filters takes about 0.1 GB at 1080p and 0.5 GB at 2160p.

## Multiple filters

Multiple filters share the 16 frames, so a script needs less than their sum:

| Script | 1080p | 2160p |
|---|---:|---:|
| `feel_degrain` as `ref`, BM3D on luma, and WNNM on chroma | 2.8 GB | 5.9 GB |
| BasedAA, FineDehalo, and Deband | 3.2 GB | 6.4 GB |

## What affects VRAM usage

- **Frames at once:** vspipe works on as many frames as your CPU has threads. With 8, 16, and 32 frames, `feel_degrain` takes 1.2, 1.5, and 1.8 GB at 1080p.
- **Bit depth:** In 32-bit float, `feel_degrain` takes 2.5 GB instead of 1.5 GB, and BM3D 1.2 GB instead of 0.9 GB.
- **Settings:** BM3D takes 0.5 GB with `radius=0` and 1.0 GB with `radius=4`.
- **The GPU's VRAM:** EEDI3, EEDI3AA, BasedAA, and `feel_aa` compute more frames together on a larger GPU. BasedAA takes 4.0 GB instead of 3.1 GB on a GPU with 12 GB.

## Setting a limit

VapourSynth sets its limit to two thirds of the VRAM that is free when the script starts, or to an eighth of the RAM at most on integrated graphics. When a script reaches the limit, fewer frames run at once. The script gets slower, but it doesn't stop. One frame always runs, so a script can also go over the limit.

To leave more for other programs, set a lower limit at the top of the script:

```python
core.max_vram_cache_size = 2000  # in MB
```

With this limit, BasedAA takes 1.9 GB instead of 3.1 GB at 1080p and is less than 10% slower. Fewer frames at once also help: `core.num_threads = 8`, or `vspipe --requests 8`.

There is an error in two cases:

- **The GPU has no VRAM left at all**, for example because a game is running.
- **The buffers of BM3D or WNNM need more than a quarter of the limit.** BM3D with `radius=2` needs a limit of 3700 MB at 2160p. On a smaller GPU, lower `radius` or set a higher limit.
