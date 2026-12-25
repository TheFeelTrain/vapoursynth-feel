# Benchmarks

Frames per second at 1080p, as vsfeel / reference. Hover over a name for its settings.

vs-jetpack and the references with a * run on the CPU, except for `based_aa`'s NNEDI3. Their numbers are all from an Intel Core Ultra 9 285K. The Radeon 8060S was measured only once, on a shared machine.

=== "RTX 5090"

    **Filters, RTX 5090**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | `12787 / 8755   (1.46x)` | `12621 / 8680    (1.45x)` | `12738 / 8434   (1.51x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 3667 / ---    (0.00x)` | ` 3787 / ---     (0.00x)` | ` 3548 / 2888   (1.23x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `24237 / 16323  (1.48x)` | `23346 / 15960   (1.46x)` | `16718 / 8560   (1.95x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | `12038 / 6782   (1.78x)` | `12070 / ---     (0.00x)` | `10761 / 6473   (1.66x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | `16491 / 3551   (4.64x)` | `13895 / 3365    (4.13x)` | `13406 / 3098   (4.33x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `55999 / 47677  (1.17x)` | `56451 / 47764   (1.18x)` | `50580 / 44905  (1.13x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `33530 / 2136  (15.70x)` | `33034 / ---     (0.00x)` | `30180 / 1518  (19.88x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 6877 / 2294   (3.00x)` | ` 7658 / 2312    (3.31x)` | ` 5218 / 2016   (2.59x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | `14611 / 12461  (1.17x)` | `10709 / 10065   (1.06x)` | `10533 / 9207   (1.14x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `36687 / 4361   (8.41x)` | `36820 / 93    (395.49x)` | `35318 / 1311  (26.93x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 7910 / ---    (0.00x)` | ` 7973 / ---     (0.00x)` | ` 8250 / 2362   (3.49x)` |

    **vs-jetpack equivalents, RTX 5090**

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

    **Functions, RTX 5090**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `861 / 38 (22.73x)` | `628 / 28 (22.67x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `556 / 70  (7.89x)` | `512 / 34 (15.23x)` |

=== "RTX 5070 Ti"

    **Filters, RTX 5070 Ti**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 6648 / 3960   (1.68x)` | ` 6766 / 3958    (1.71x)` | ` 6715 / 3927   (1.71x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1862 / ---    (0.00x)` | ` 1902 / ---     (0.00x)` | ` 1844 / 1469   (1.25x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `13144 / 9359   (1.40x)` | `12874 / 9684    (1.33x)` | ` 9574 / 4492   (2.13x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 6120 / 3415   (1.79x)` | ` 6206 / ---     (0.00x)` | ` 5404 / 3326   (1.62x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 8975 / 1736   (5.17x)` | ` 7334 / 1301    (5.64x)` | ` 7178 / 1599   (4.49x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `45332 / 30766  (1.47x)` | `47470 / 30050   (1.58x)` | `37891 / 30032  (1.26x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `30851 / 2136  (14.44x)` | `29766 / ---     (0.00x)` | `25583 / 1518  (16.85x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 3084 / 937    (3.29x)` | ` 3283 / 949     (3.46x)` | ` 2692 / 888    (3.03x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 7868 / 6672   (1.18x)` | ` 6462 / 5388    (1.20x)` | ` 6363 / 5309   (1.20x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `25755 / 4361   (5.91x)` | `26703 / 93    (286.82x)` | `27102 / 1311  (20.67x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 4289 / ---    (0.00x)` | ` 4263 / ---     (0.00x)` | ` 4357 / 1573   (2.77x)` |

    **vs-jetpack equivalents, RTX 5070 Ti**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `15988 / 728  (21.95x)` | `17267 / 410  (42.10x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  586 / 36   (16.31x)` | `  445 / 24   (18.30x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `23263 / 249  (93.50x)` | `24893 / 123 (203.04x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 8872 / 178  (49.79x)` | ` 8522 / 86   (98.98x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `24083 / 444  (54.29x)` | `18862 / 213  (88.72x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `13475 / 252  (53.39x)` | `10036 / 138  (72.88x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `27560 / 546  (50.44x)` | `27699 / 245 (112.87x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `12225 / 170  (72.08x)` | `12492 / 76  (163.72x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `21136 / 328  (64.42x)` | `23706 / 162 (146.52x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `31965 / 1029 (31.08x)` | `26179 / 489  (53.49x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `13914 / 260  (53.62x)` | `13076 / 118 (110.81x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `42199 / 1663 (25.38x)` | `26512 / 817  (32.45x)` |

    **Functions, RTX 5070 Ti**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `434 / 38 (11.46x)` | `303 / 28 (10.93x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `396 / 70  (5.63x)` | `356 / 34 (10.61x)` |

=== "RTX 5070"

    **Filters, RTX 5070**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 4409 / 2730   (1.62x)` | ` 4579 / 2708    (1.69x)` | ` 4500 / 2662   (1.69x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1294 / ---    (0.00x)` | ` 1339 / ---     (0.00x)` | ` 1284 / 1094   (1.17x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 8828 / 8966   (0.98x)` | ` 8742 / 8772    (1.00x)` | ` 7861 / 4120   (1.91x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 4204 / 2272   (1.85x)` | ` 4250 / ---     (0.00x)` | ` 3728 / 2216   (1.68x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 5870 / 2272   (2.58x)` | ` 5102 / 2040    (2.50x)` | ` 4923 / 1926   (2.56x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `32891 / 22096  (1.49x)` | `33706 / 21351   (1.58x)` | `26967 / 21284  (1.27x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `25337 / 2136  (11.86x)` | `25096 / ---     (0.00x)` | `21402 / 1518  (14.10x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 2262 / 729    (3.10x)` | ` 2480 / 736     (3.37x)` | ` 2062 / 693    (2.98x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 5991 / 4663   (1.28x)` | ` 4876 / 3711    (1.31x)` | ` 4776 / 3613   (1.32x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `37486 / 4361   (8.60x)` | `37009 / 93    (397.52x)` | `24188 / 1311  (18.44x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 2910 / ---    (0.00x)` | ` 2996 / ---     (0.00x)` | ` 2976 / 1223   (2.43x)` |

    **vs-jetpack equivalents, RTX 5070**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `11184 / 728  (15.35x)` | `11943 / 410  (29.12x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  430 / 36   (11.98x)` | `  317 / 24   (13.06x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `16328 / 249  (65.63x)` | `17117 / 123 (139.61x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 6681 / 178  (37.49x)` | ` 6696 / 86   (77.77x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `16147 / 444  (36.40x)` | `12948 / 213  (60.90x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 9513 / 252  (37.69x)` | ` 7979 / 138  (57.94x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `19244 / 546  (35.22x)` | `18505 / 245  (75.41x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `10011 / 170  (59.03x)` | ` 9197 / 76  (120.53x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `14766 / 328  (45.00x)` | `16141 / 162  (99.76x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `22268 / 1029 (21.65x)` | `18445 / 489  (37.69x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `10681 / 260  (41.16x)` | `10145 / 118  (85.98x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `29424 / 1663 (17.69x)` | `19603 / 817  (23.99x)` |

    **Functions, RTX 5070**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `324 / 38 (8.56x)` | `236 / 28 (8.52x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `340 / 70 (4.83x)` | `309 / 34 (9.19x)` |

=== "RTX 2080 Ti"

    **Filters, RTX 2080 Ti**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 4000 / 1740   (2.30x)` | ` 3882 / 1699    (2.29x)` | ` 3872 / 1678   (2.31x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  615 / ---    (0.00x)` | `  633 / ---     (0.00x)` | `  615 / 388    (1.58x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 3465 / 3280   (1.06x)` | ` 3476 / 3245    (1.07x)` | ` 3026 / 2763   (1.10x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 2147 / 1227   (1.75x)` | ` 2157 / ---     (0.00x)` | ` 1857 / 1204   (1.54x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 3925 / 1841   (2.13x)` | ` 2616 / 1734    (1.51x)` | ` 2675 / 1610   (1.66x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `33555 / 17782  (1.89x)` | `31276 / 17485   (1.79x)` | `22390 / 16701  (1.34x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `23386 / 2136  (10.95x)` | `22435 / ---     (0.00x)` | `16510 / 1518  (10.88x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 1658 / 690    (2.40x)` | ` 1651 / 683     (2.42x)` | ` 1417 / 562    (2.52x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 4255 / 3094   (1.38x)` | ` 3359 / 2508    (1.34x)` | ` 3218 / 2441   (1.32x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `11316 / 4361   (2.59x)` | ` 9924 / 93    (106.59x)` | ` 9504 / 1311   (7.25x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 1583 / ---    (0.00x)` | ` 1590 / ---     (0.00x)` | ` 1602 / 917    (1.75x)` |

    **vs-jetpack equivalents, RTX 2080 Ti**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | ` 7393 / 728  (10.15x)` | ` 7169 / 410 (17.48x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  263 / 36    (7.33x)` | `  189 / 24   (7.77x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | ` 9582 / 249  (38.51x)` | `10005 / 123 (81.61x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 4277 / 178  (24.00x)` | ` 3703 / 86  (43.01x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `12287 / 444  (27.70x)` | ` 9197 / 213 (43.26x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 4271 / 252  (16.92x)` | ` 4850 / 138 (35.22x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `12326 / 546  (22.56x)` | `11070 / 245 (45.11x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | ` 5144 / 170  (30.33x)` | ` 5034 / 76  (65.98x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | ` 8492 / 328  (25.88x)` | ` 9976 / 162 (61.66x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `18664 / 1029 (18.14x)` | `11501 / 489 (23.50x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | ` 7633 / 260  (29.41x)` | ` 6872 / 118 (58.24x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `26587 / 1663 (15.99x)` | `14036 / 817 (17.18x)` |

    **Functions, RTX 2080 Ti**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `174 / 38 (4.59x)` | `131 / 28 (4.72x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `165 / 70 (2.35x)` | `136 / 34 (4.06x)` |

=== "Radeon 8060S"

    **Filters, Radeon 8060S**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 2381 / 1475  (1.61x)` | ` 2175 / 1396    (1.56x)` | ` 2426 / 1581   (1.53x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  606 / ---   (0.00x)` | `  645 / ---     (0.00x)` | `  623 / 550    (1.13x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 4398 / 4535  (0.97x)` | ` 3920 / 4362    (0.90x)` | ` 2086 / 1937   (1.08x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 2463 / 1365  (1.80x)` | ` 2626 / ---     (0.00x)` | ` 2424 / 1350   (1.80x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 5179 / 1239  (4.18x)` | ` 4166 / 1110    (3.75x)` | ` 3918 / 959    (4.09x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `21755 / 18623 (1.17x)` | `22261 / 17727   (1.26x)` | `11596 / 11722  (0.99x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `14332 / 2136  (6.71x)` | `14084 / ---     (0.00x)` | ` 8517 / 1518   (5.61x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 1377 / 427   (3.23x)` | ` 1592 / 435     (3.66x)` | ` 1485 / 402    (3.69x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 3510 / 2326  (1.51x)` | ` 2858 / 1806    (1.58x)` | ` 2574 / 1772   (1.45x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `20132 / 4361  (4.62x)` | `20290 / 93    (217.94x)` | ` 9726 / 1311   (7.42x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 1439 / ---   (0.00x)` | ` 1527 / ---     (0.00x)` | ` 1424 / 128   (11.13x)` |

    **vs-jetpack equivalents, Radeon 8060S**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | ` 7412 / 728  (10.18x)` | ` 5272 / 410 (12.86x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  248 / 36    (6.91x)` | `  158 / 24   (6.49x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `12346 / 249  (49.62x)` | ` 8337 / 123 (68.00x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 5350 / 178  (30.02x)` | ` 4089 / 86  (47.50x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `13309 / 444  (30.00x)` | ` 8060 / 213 (37.91x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | ` 3478 / 252  (13.78x)` | ` 3056 / 138 (22.20x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `14244 / 546  (26.07x)` | `11331 / 245 (46.18x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | ` 5221 / 170  (30.78x)` | ` 3638 / 76  (47.68x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | ` 9320 / 328  (28.41x)` | ` 8120 / 162 (50.18x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `14538 / 1029 (14.13x)` | ` 7266 / 489 (14.85x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | ` 8407 / 260  (32.40x)` | ` 6820 / 118 (57.80x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `15841 / 1663  (9.53x)` | ` 7917 / 817  (9.69x)` |

    **Functions, Radeon 8060S**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `203 / 38 (5.36x)` | `124 / 28 (4.46x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `216 / 70 (3.07x)` | `147 / 34 (4.38x)` |

=== "RTX 3060"

    **Filters, RTX 3060**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 1772 / 1090 (1.63x)` | ` 1811 / 1077   (1.68x)` | ` 1773 / 1069 (1.66x)` |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | `  461 / ---  (0.00x)` | `  495 / ---    (0.00x)` | `  453 / 394  (1.15x)` |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | ` 2801 / 3071 (0.91x)` | ` 2899 / 2844   (1.02x)` | ` 2458 / 2156 (1.14x)` |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 1536 / 939  (1.64x)` | ` 1580 / ---    (0.00x)` | ` 1385 / 933  (1.48x)` |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 2979 / 1028 (2.90x)` | ` 2349 / 913    (2.57x)` | ` 2278 / 867  (2.63x)` |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `12043 / 5936 (2.03x)` | `12414 / 6287   (1.97x)` | ` 9311 / 5580 (1.67x)` |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `14863 / 2136 (6.96x)` | `13922 / ---    (0.00x)` | ` 8857 / 1518 (5.83x)` |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | `  859 / 326  (2.64x)` | `  903 / 306    (2.95x)` | `  849 / 240  (3.53x)` |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 2194 / 1823 (1.20x)` | ` 1886 / 1499   (1.26x)` | ` 1817 / 1476 (1.23x)` |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `16387 / 4361 (3.76x)` | `18898 / 93   (202.99x)` | `10824 / 1311 (8.25x)` |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | `  989 / ---  (0.00x)` | `  993 / ---    (0.00x)` | ` 1001 / 518  (1.93x)` |

    **vs-jetpack equivalents, RTX 3060**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `3640 / 728   (5.00x)` | `3813 / 410  (9.30x)` |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | ` 192 / 36    (5.35x)` | ` 142 / 24   (5.84x)` |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `4760 / 249  (19.13x)` | `5499 / 123 (44.85x)` |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | `2285 / 178  (12.82x)` | `2228 / 86  (25.88x)` |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `6046 / 444  (13.63x)` | `5118 / 213 (24.07x)` |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `2770 / 252  (10.97x)` | `2502 / 138 (18.17x)` |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `4754 / 546   (8.70x)` | `5520 / 245 (22.49x)` |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `2696 / 170  (15.90x)` | `2806 / 76  (36.78x)` |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `4077 / 328  (12.43x)` | `4672 / 162 (28.87x)` |
    | [Grainer](filters/grainer.md "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `7403 / 1029  (7.20x)` | `4598 / 489  (9.39x)` |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `3560 / 260  (13.72x)` | `3782 / 118 (32.05x)` |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `9463 / 1663  (5.69x)` | `4949 / 817  (6.06x)` |

    **Functions, RTX 3060**

    | vsfeel | vs-jetpack | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `161 / 38 (4.25x)` | `121 / 28 (4.36x)` |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `107 / 70 (1.52x)` | ` 88 / 34 (2.61x)` |
