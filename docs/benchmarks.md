# Benchmarks

Frames per second at 1080p. The number in brackets is how many times as fast vsfeel is as the reference on the same system. vszip and nss_vk run on the GPU, the references with a * on the CPU. vs-jetpack runs on the CPU too, except for the NNEDI3 in `based_aa`.

Frames stay where each version works: in video memory on the GPU, in RAM on the CPU. In a script that otherwise runs on the CPU, no filter can be faster than copying every frame to the GPU and back, which is the last column of this table.

| GPU | Driver | CPU | Copy, fps |
|---|---|---|---:|
| RTX 5090 | 615.71.09 | Intel Core Ultra 9 285K (22 of 24 threads) | 2,064 |
| RTX 5070 Ti | 620.73.04 | Intel Core Ultra 7 265KF (18 of 20 threads) | 1,800 |
| RTX 5070 | 615.71.09 | AMD Ryzen Threadripper PRO 5955WX (6 of 32 threads) | 975 |
| RTX 2080 Ti | 595.112.07 | Intel Core i9-7980XE (16 of 36 threads) | 1,195 |
| Radeon 8060S | Mesa 26.2.4 | AMD RYZEN AI MAX+ 395 (16 of 32 threads) | 3,950 |
| RTX 3060 | 580.126.09 | AMD EPYC 7502 (10 of 64 threads) | 511 |

Where the brackets are missing, there is no fair comparison: the reference doesn't take the format, or it runs on the CPU and the system could use less than 80% of its threads.

The fastest filters often wait for the CPU that feeds the GPU. That's why Repair is no faster on the RTX 5090 than on the RTX 5070, and why the RTX 3060's highest numbers are too low.

## Filters

16-bit integer clips.

| | RTX 5090 | RTX 5070 Ti | RTX 5070 | RTX 2080 Ti | Radeon 8060S | RTX 3060 |
|---|---:|---:|---:|---:|---:|---:|
| [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | 12,787 (1.46x) | 6,648 (1.68x) | 4,409 (1.62x) | 4,000 (2.30x) | 2,381 (1.61x) | 1,772 (1.63x) |
| [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | 3,667 | 1,862 | 1,294 | 615 | 606 | 461 |
| [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | 24,237 (1.48x) | 13,144 (1.40x) | 8,828 (0.98x) | 3,465 (1.06x) | 4,398 (0.97x) | 2,801 (0.91x) |
| [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | 12,038 (1.78x) | 6,120 (1.79x) | 4,204 (1.85x) | 2,147 (1.75x) | 2,463 (1.80x) | 1,536 (1.64x) |
| [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | 16,491 (4.64x) | 8,975 (5.17x) | 5,870 (2.58x) | 3,925 (2.13x) | 5,179 (4.18x) | 2,979 (2.90x) |
| [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | 55,999 (1.17x) | 45,332 (1.47x) | 32,891 (1.49x) | 33,555 (1.89x) | 21,755 (1.17x) | 12,043 (2.03x) |
| [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | 33,530 (15.7x) | 30,851 (17.7x) | 25,337 | 23,386 | 14,332 | 14,863 |
| [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | 6,877 (3.00x) | 3,084 (3.29x) | 2,262 (3.10x) | 1,658 (2.40x) | 1,377 (3.23x) | 859 (2.64x) |
| [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | 14,611 (1.17x) | 7,868 (1.18x) | 5,991 (1.28x) | 4,255 (1.38x) | 3,510 (1.51x) | 2,194 (1.20x) |
| [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | 36,687 (8.41x) | 25,755 (6.94x) | 37,486 | 11,316 | 20,132 | 16,387 |
| [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | 7,910 | 4,289 | 2,910 | 1,583 | 1,439 | 989 |

## vs-jetpack replacements

16-bit integer clips.

| | RTX 5090 | RTX 5070 Ti | RTX 5070 | RTX 2080 Ti | Radeon 8060S | RTX 3060 |
|---|---:|---:|---:|---:|---:|---:|
| [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | 25,321 (34.8x) | 15,988 (27.6x) | 11,184 | 7,393 | 7,412 | 3,640 |
| [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | 1,144 (31.9x) | 586 (30.5x) | 430 | 263 | 248 | 192 |
| [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | 37,591 (151.1x) | 23,263 (117.0x) | 16,328 | 9,582 | 12,346 | 4,760 |
| [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | 12,794 (71.8x) | 8,872 (64.2x) | 6,681 | 4,277 | 5,350 | 2,285 |
| [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | 32,637 (73.6x) | 24,083 (66.4x) | 16,147 | 12,287 | 13,309 | 6,046 |
| [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | 20,562 (81.5x) | 13,475 (65.8x) | 9,513 | 4,271 | 3,478 | 2,770 |
| [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | 42,543 (77.9x) | 27,560 (63.4x) | 19,244 | 12,326 | 14,244 | 4,754 |
| [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | 19,620 (115.7x) | 12,225 (91.2x) | 10,011 | 5,144 | 5,221 | 2,696 |
| [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | 34,134 (104.0x) | 21,136 (80.8x) | 14,766 | 8,492 | 9,320 | 4,077 |
| [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | 45,880 (44.6x) | 31,965 (38.7x) | 22,268 | 18,664 | 14,538 | 7,403 |
| [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | 16,360 (63.0x) | 13,914 (67.3x) | 10,681 | 7,633 | 8,407 | 3,560 |
| [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | 51,431 (30.9x) | 42,199 (31.4x) | 29,424 | 26,587 | 15,841 | 9,463 |

## Functions

16-bit integer clips.

| | RTX 5090 | RTX 5070 Ti | RTX 5070 | RTX 2080 Ti | Radeon 8060S | RTX 3060 |
|---|---:|---:|---:|---:|---:|---:|
| [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | 861 (22.7x) | 434 (21.7x) | 324 | 174 | 203 | 161 |
| [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | 556 (7.89x) | 396 (9.05x) | 340 | 165 | 216 | 107 |

## By card

=== "RTX 5090"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | `12787 / 8755   (1.46x)` | `12621 / 8680    (1.45x)` | `12738 / 8434   (1.51x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 3667 / ---           ` | ` 3787 / ---            ` | ` 3548 / 2888   (1.23x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `24237 / 16323  (1.48x)` | `23346 / 15960   (1.46x)` | `16718 / 8560   (1.95x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | `12038 / 6782   (1.78x)` | `12070 / ---            ` | `10761 / 6473   (1.66x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | `16491 / 3551   (4.64x)` | `13895 / 3365    (4.13x)` | `13406 / 3098   (4.33x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `55999 / 47677  (1.17x)` | `56451 / 47764   (1.18x)` | `50580 / 44905  (1.13x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `33530 / 2136  (15.70x)` | `33034 / ---            ` | `30180 / 1518  (19.88x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 6877 / 2294   (3.00x)` | ` 7658 / 2312    (3.31x)` | ` 5218 / 2016   (2.59x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | `14611 / 12461  (1.17x)` | `10709 / 10065   (1.06x)` | `10533 / 9207   (1.14x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `36687 / 4361   (8.41x)` | `36820 / 93    (395.49x)` | `35318 / 1311  (26.93x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 7910 / ---           ` | ` 7973 / ---            ` | ` 8250 / 2362   (3.49x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `25321 / 728   (34.76x)` | `25970 / 410  (63.33x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | ` 1144 / 36    (31.86x)` | `  870 / 24   (35.81x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `37591 / 249  (151.09x)` | `38534 / 123 (314.31x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | `12794 / 178   (71.79x)` | `12348 / 86  (143.41x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `32637 / 444   (73.57x)` | `27365 / 213 (128.71x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `20562 / 252   (81.47x)` | `17122 / 138 (124.34x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `42543 / 546   (77.86x)` | `41262 / 245 (168.14x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `19620 / 170  (115.68x)` | `20384 / 76  (267.16x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `34134 / 328  (104.03x)` | `37434 / 162 (231.36x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `45880 / 1029  (44.60x)` | `43253 / 489  (88.38x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `16360 / 260   (63.04x)` | `16819 / 118 (142.54x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `51431 / 1663  (30.93x)` | `43965 / 817  (53.81x)` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `861 / 38 (22.73x)` | `628 / 28 (22.67x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `556 / 70  (7.89x)` | `512 / 34 (15.23x)` |

=== "RTX 5070 Ti"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 6648 / 3960   (1.68x)` | ` 6766 / 3958    (1.71x)` | ` 6715 / 3927   (1.71x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1862 / ---           ` | ` 1902 / ---            ` | ` 1844 / 1469   (1.25x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `13144 / 9359   (1.40x)` | `12874 / 9684    (1.33x)` | ` 9574 / 4492   (2.13x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 6120 / 3415   (1.79x)` | ` 6206 / ---            ` | ` 5404 / 3326   (1.62x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 8975 / 1736   (5.17x)` | ` 7334 / 1301    (5.64x)` | ` 7178 / 1599   (4.49x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `45332 / 30766  (1.47x)` | `47470 / 30050   (1.58x)` | `37891 / 30032  (1.26x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `30851 / 1746  (17.67x)` | `29766 / ---            ` | `25583 / 1199  (21.34x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 3084 / 937    (3.29x)` | ` 3283 / 949     (3.46x)` | ` 2692 / 888    (3.03x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 7868 / 6672   (1.18x)` | ` 6462 / 5388    (1.20x)` | ` 6363 / 5309   (1.20x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `25755 / 3712   (6.94x)` | `26703 / 57    (470.95x)` | `27102 / 917   (29.54x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 4289 / ---           ` | ` 4263 / ---            ` | ` 4357 / 1573   (2.77x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `15988 / 578   (27.64x)` | `17267 / 325  (53.06x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  586 / 19    (30.50x)` | `  445 / 16   (27.79x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `23263 / 199  (117.02x)` | `24893 / 98  (255.31x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 8872 / 138   (64.20x)` | ` 8522 / 70  (122.44x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `24083 / 363   (66.40x)` | `18862 / 175 (107.97x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `13475 / 205   (65.83x)` | `10036 / 113  (89.13x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `27560 / 434   (63.44x)` | `27699 / 199 (139.33x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `12225 / 134   (91.23x)` | `12492 / 62  (201.80x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `21136 / 262   (80.76x)` | `23706 / 130 (182.08x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `31965 / 826   (38.68x)` | `26179 / 400  (65.48x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `13914 / 207   (67.35x)` | `13076 / 97  (135.22x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `42199 / 1342  (31.44x)` | `26512 / 675  (39.29x)` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `434 / 20 (21.72x)` | `303 / 17 (17.91x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `396 / 44  (9.05x)` | `356 / 22 (16.13x)` |

=== "RTX 5070"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 4409 / 2730  (1.62x)` | ` 4579 / 2708  (1.69x)` | ` 4500 / 2662  (1.69x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1294 / ---          ` | ` 1339 / ---          ` | ` 1284 / 1094  (1.17x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 8828 / 8966  (0.98x)` | ` 8742 / 8772  (1.00x)` | ` 7861 / 4120  (1.91x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 4204 / 2272  (1.85x)` | ` 4250 / ---          ` | ` 3728 / 2216  (1.68x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 5870 / 2272  (2.58x)` | ` 5102 / 2040  (2.50x)` | ` 4923 / 1926  (2.56x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `32891 / 22096 (1.49x)` | `33706 / 21351 (1.58x)` | `26967 / 21284 (1.27x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `25337 / ---          ` | `25096 / ---          ` | `21402 / ---          ` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 2262 / 729   (3.10x)` | ` 2480 / 736   (3.37x)` | ` 2062 / 693   (2.98x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 5991 / 4663  (1.28x)` | ` 4876 / 3711  (1.31x)` | ` 4776 / 3613  (1.32x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `37486 / ---          ` | `37009 / ---          ` | `24188 / ---          ` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 2910 / ---          ` | ` 2996 / ---          ` | ` 2976 / 1223  (2.43x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `11184 / --- ` | `11943 / --- ` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  430 / --- ` | `  317 / --- ` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `16328 / --- ` | `17117 / --- ` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 6681 / --- ` | ` 6696 / --- ` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `16147 / --- ` | `12948 / --- ` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 9513 / --- ` | ` 7979 / --- ` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `19244 / --- ` | `18505 / --- ` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `10011 / --- ` | ` 9197 / --- ` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `14766 / --- ` | `16141 / --- ` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `22268 / --- ` | `18445 / --- ` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `10681 / --- ` | `10145 / --- ` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `29424 / --- ` | `19603 / --- ` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `324 / --- ` | `236 / --- ` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `340 / --- ` | `309 / --- ` |

=== "RTX 2080 Ti"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 4000 / 1740  (2.30x)` | ` 3882 / 1699  (2.29x)` | ` 3872 / 1678  (2.31x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  615 / ---          ` | `  633 / ---          ` | `  615 / 388   (1.58x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 3465 / 3280  (1.06x)` | ` 3476 / 3245  (1.07x)` | ` 3026 / 2763  (1.10x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 2147 / 1227  (1.75x)` | ` 2157 / ---          ` | ` 1857 / 1204  (1.54x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 3925 / 1841  (2.13x)` | ` 2616 / 1734  (1.51x)` | ` 2675 / 1610  (1.66x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `33555 / 17782 (1.89x)` | `31276 / 17485 (1.79x)` | `22390 / 16701 (1.34x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `23386 / ---          ` | `22435 / ---          ` | `16510 / ---          ` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 1658 / 690   (2.40x)` | ` 1651 / 683   (2.42x)` | ` 1417 / 562   (2.52x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 4255 / 3094  (1.38x)` | ` 3359 / 2508  (1.34x)` | ` 3218 / 2441  (1.32x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `11316 / ---          ` | ` 9924 / ---          ` | ` 9504 / ---          ` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 1583 / ---          ` | ` 1590 / ---          ` | ` 1602 / 917   (1.75x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | ` 7393 / --- ` | ` 7169 / --- ` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  263 / --- ` | `  189 / --- ` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | ` 9582 / --- ` | `10005 / --- ` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 4277 / --- ` | ` 3703 / --- ` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `12287 / --- ` | ` 9197 / --- ` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 4271 / --- ` | ` 4850 / --- ` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `12326 / --- ` | `11070 / --- ` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | ` 5144 / --- ` | ` 5034 / --- ` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | ` 8492 / --- ` | ` 9976 / --- ` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `18664 / --- ` | `11501 / --- ` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | ` 7633 / --- ` | ` 6872 / --- ` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `26587 / --- ` | `14036 / --- ` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `174 / --- ` | `131 / --- ` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `165 / --- ` | `136 / --- ` |

=== "Radeon 8060S"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 2381 / 1475  (1.61x)` | ` 2175 / 1396  (1.56x)` | ` 2426 / 1581   (1.53x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  606 / ---          ` | `  645 / ---          ` | `  623 / 550    (1.13x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 4398 / 4535  (0.97x)` | ` 3920 / 4362  (0.90x)` | ` 2086 / 1937   (1.08x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 2463 / 1365  (1.80x)` | ` 2626 / ---          ` | ` 2424 / 1350   (1.80x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 5179 / 1239  (4.18x)` | ` 4166 / 1110  (3.75x)` | ` 3918 / 959    (4.09x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `21755 / 18623 (1.17x)` | `22261 / 17727 (1.26x)` | `11596 / 11722  (0.99x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `14332 / ---          ` | `14084 / ---          ` | ` 8517 / ---           ` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 1377 / 427   (3.23x)` | ` 1592 / 435   (3.66x)` | ` 1485 / 402    (3.69x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 3510 / 2326  (1.51x)` | ` 2858 / 1806  (1.58x)` | ` 2574 / 1772   (1.45x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `20132 / ---          ` | `20290 / ---          ` | ` 9726 / ---           ` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 1439 / ---          ` | ` 1527 / ---          ` | ` 1424 / 128   (11.13x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | ` 7412 / --- ` | ` 5272 / --- ` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  248 / --- ` | `  158 / --- ` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `12346 / --- ` | ` 8337 / --- ` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 5350 / --- ` | ` 4089 / --- ` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `13309 / --- ` | ` 8060 / --- ` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 3478 / --- ` | ` 3056 / --- ` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `14244 / --- ` | `11331 / --- ` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | ` 5221 / --- ` | ` 3638 / --- ` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | ` 9320 / --- ` | ` 8120 / --- ` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `14538 / --- ` | ` 7266 / --- ` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | ` 8407 / --- ` | ` 6820 / --- ` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `15841 / --- ` | ` 7917 / --- ` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `203 / --- ` | `124 / --- ` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `216 / --- ` | `147 / --- ` |

=== "RTX 3060"

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 1772 / 1090 (1.63x)` | ` 1811 / 1077 (1.68x)` | ` 1773 / 1069 (1.66x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  461 / ---         ` | `  495 / ---         ` | `  453 / 394  (1.15x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 2801 / 3071 (0.91x)` | ` 2899 / 2844 (1.02x)` | ` 2458 / 2156 (1.14x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 1536 / 939  (1.64x)` | ` 1580 / ---         ` | ` 1385 / 933  (1.48x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 2979 / 1028 (2.90x)` | ` 2349 / 913  (2.57x)` | ` 2278 / 867  (2.63x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `12043 / 5936 (2.03x)` | `12414 / 6287 (1.97x)` | ` 9311 / 5580 (1.67x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `14863 / ---         ` | `13922 / ---         ` | ` 8857 / ---         ` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | `  859 / 326  (2.64x)` | `  903 / 306  (2.95x)` | `  849 / 240  (3.53x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 2194 / 1823 (1.20x)` | ` 1886 / 1499 (1.26x)` | ` 1817 / 1476 (1.23x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `16387 / ---         ` | `18898 / ---         ` | `10824 / ---         ` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | `  989 / ---         ` | `  993 / ---         ` | ` 1001 / 518  (1.93x)` |

    **vs-jetpack replacements**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `3640 / --- ` | `3813 / --- ` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | ` 192 / --- ` | ` 142 / --- ` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `4760 / --- ` | `5499 / --- ` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | `2285 / --- ` | `2228 / --- ` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `6046 / --- ` | `5118 / --- ` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `2770 / --- ` | `2502 / --- ` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `4754 / --- ` | `5520 / --- ` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `2696 / --- ` | `2806 / --- ` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `4077 / --- ` | `4672 / --- ` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `7403 / --- ` | `4598 / --- ` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `3560 / --- ` | `3782 / --- ` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `9463 / --- ` | `4949 / --- ` |

    **Functions**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `161 / --- ` | `121 / --- ` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `107 / --- ` | ` 88 / --- ` |

Output of `tools/benchmark.py --readme` and `tools/benchmark_chains.py` with the first 100 frames of [this clip](https://thefeeltra.in/clip.mkv) in a loop, 16 frames in flight (Repair 8, DebandDetailMask 24). Bilateral runs with `fast=1`, the counterpart of vszip's.

vs-jetpack can also run EEDI3 on the GPU, with `backend=EEDI3.Backend.VULKAN`. On the RTX 5070 Ti, that makes `based_aa` 1.9 times as fast with 16-bit integer clips and 1.4 times with 32-bit float. BasedAA is still 16 and 20 times as fast as that.

The Radeon 8060S's numbers come from one pass on a shared machine. On the RTX 5070 Ti, AWarpSharp gets about 6% slower after a few seconds. The numbers here are from the first seconds. DehaloAlpha, BM3D, and DFTTest stay within 3% of them over 30 seconds.
