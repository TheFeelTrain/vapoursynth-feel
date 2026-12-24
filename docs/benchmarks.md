# Benchmarks

Frames per second at 1080p. The number in brackets is how many times as fast vsfeel is as the reference. Hover a name for its parameters.

| GPU | Driver | CPU |
|---|---|---|
| RTX 5090 | TODO | TODO |
| RTX 5070 Ti | TODO | TODO |
| RTX 5070 | TODO | TODO |
| RTX 3060 | TODO | TODO |
| RTX 2080 Ti | TODO | TODO |
| Radeon 8060S | TODO | TODO |

vs-jetpack and the references with a * run on the CPU. Frames stay where each version works: in video memory on the GPU, in RAM on the CPU. In a script that otherwise runs on the CPU, copying every frame to the GPU and back limits any filter to about TODO fps in 16 bit.

## All cards

vsfeel in 16 bit.

| | RTX 5090 | RTX 5070 Ti | RTX 5070 | RTX 3060 | RTX 2080 Ti | Radeon 8060S |
|---|---:|---:|---:|---:|---:|---:|
| [Bilateral](filters/bilateral.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [BM3D](filters/bm3d.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [Deband](filters/deband.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [DFTTest](filters/dfttest.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [EEDI3](filters/eedi3.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [GaussBlur](filters/gaussblur.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [Hysteresis](filters/hysteresis.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [NLMeans](filters/nlmeans.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [NNEDI3](filters/nnedi3.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [Repair](filters/repair.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [WNNM](filters/wnnm.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [AWarpSharp](filters/awarpsharp.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [BasedAA](filters/basedaa.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [ContraSharp](filters/contrasharp.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [DebandDetailMask](filters/debanddetailmask.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [DeblockQED](filters/deblockqed.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [DehaloAlpha](filters/dehaloalpha.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [EdgeCleaner](filters/edgecleaner.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [FineDehalo](filters/finedehalo.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [FineSharp](filters/finesharp.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [Grainer](filters/grainer.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [HQDering](filters/hqdering.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [Unsharpen](filters/unsharpen.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [feel_aa](functions/feel_aa.md) | TODO | TODO | TODO | TODO | TODO | TODO |
| [feel_degrain](functions/feel_degrain.md) | TODO | TODO | TODO | TODO | TODO | TODO |

## By card

=== "RTX 5070 Ti"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md) | vszip | TODO | TODO | TODO |
    | [BM3D](filters/bm3d.md) | vszip | TODO | TODO | TODO |
    | [Deband](filters/deband.md) | vszip | TODO | TODO | TODO |
    | [DFTTest](filters/dfttest.md) | vszip | TODO | TODO | TODO |
    | [EEDI3](filters/eedi3.md) | vszip | TODO | TODO | TODO |
    | [GaussBlur](filters/gaussblur.md) | vszip | TODO | TODO | TODO |
    | [Hysteresis](filters/hysteresis.md) | hysteresis* | TODO | TODO | TODO |
    | [NLMeans](filters/nlmeans.md) | vszip | TODO | TODO | TODO |
    | [NNEDI3](filters/nnedi3.md) | vszip | TODO | TODO | TODO |
    | [Repair](filters/repair.md) | zsmooth* | TODO | TODO | TODO |
    | [WNNM](filters/wnnm.md) | nss_vk | TODO | TODO | TODO |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | TODO | TODO |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3)">based_aa</span> | TODO | TODO |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | TODO | TODO |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | TODO | TODO |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | TODO | TODO |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | TODO | TODO |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | TODO | TODO |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip, pre_ss=2)") | <span title="vsdehalo.fine_dehalo(clip, pre_ss=2)">fine_dehalo</span> | TODO | TODO |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | TODO | TODO |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | TODO | TODO |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | TODO | TODO |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | TODO | TODO |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | TODO | TODO |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | TODO | TODO |

Output of `tools/benchmark.py --readme` and `tools/benchmark_chains.py`, 16 frames in flight (Repair 8, DebandDetailMask 24). Bilateral runs with `fast=1`, the counterpart of vszip's.
