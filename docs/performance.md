---
hide:
  - toc
---

# Performance

=== "RTX 5090"

    FPS measured at 1080p on an RTX 5090 and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>58258 / 5681  (10.26x)</code> | <code>57858 / ---     (0.00x)</code> | <code>51430 / 3644  (14.11x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code>12787 / 8755   (1.46x)</code> | <code>12621 / 8680    (1.45x)</code> | <code>12738 / 8434   (1.51x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 3667 / ---    (0.00x)</code> | <code> 3787 / ---     (0.00x)</code> | <code> 3548 / 2888   (1.23x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>65359 / 61159  (1.07x)</code> | <code>65344 / 63089   (1.04x)</code> | <code>47544 / 49692  (0.96x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code>26212 / 16495  (1.59x)</code> | <code>26393 / 16069   (1.64x)</code> | <code>19937 / 8571   (2.33x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>47989 / 41602  (1.15x)</code> | <code>47930 / 41670   (1.15x)</code> | <code>46094 / 38001  (1.21x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code>12038 / 6782   (1.78x)</code> | <code>12070 / ---     (0.00x)</code> | <code>10761 / 6473   (1.66x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code>16491 / 3551   (4.64x)</code> | <code>13895 / 3365    (4.13x)</code> | <code>13406 / 3098   (4.33x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>55999 / 47677  (1.17x)</code> | <code>56451 / 47764   (1.18x)</code> | <code>50580 / 44905  (1.13x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>33530 / 2136  (15.70x)</code> | <code>33034 / ---     (0.00x)</code> | <code>30180 / 1518  (19.88x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>47986 / 6627   (7.24x)</code> | <code>45717 / 750    (61.00x)</code> | <code>47595 / 2668  (17.84x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 6877 / 2294   (3.00x)</code> | <code> 7658 / 2312    (3.31x)</code> | <code> 5218 / 2016   (2.59x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code>14611 / 12461  (1.17x)</code> | <code>10709 / 10065   (1.06x)</code> | <code>10533 / 9207   (1.14x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>54386 / 6553   (8.30x)</code> | <code>50613 / 444   (113.92x)</code> | <code>51985 / 2861  (18.17x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>36687 / 4361   (8.41x)</code> | <code>36820 / 93    (395.49x)</code> | <code>35318 / 1311  (26.93x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 7910 / ---    (0.00x)</code> | <code> 7973 / ---     (0.00x)</code> | <code> 8250 / 2362   (3.49x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>25321 / 728    (34.76x)</code> | <code>25970 / 410  (63.33x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code> 1144 / 36     (31.86x)</code> | <code>  870 / 24   (35.81x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>40048 / 937    (42.72x)</code> | <code>36701 / 442  (83.07x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>37591 / 249   (151.09x)</code> | <code>38534 / 123 (314.31x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code>12794 / 178    (71.79x)</code> | <code>12348 / 86  (143.41x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>32637 / 444    (73.57x)</code> | <code>27365 / 213 (128.71x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code>20562 / 252    (81.47x)</code> | <code>17122 / 138 (124.34x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>42543 / 546    (77.86x)</code> | <code>41262 / 245 (168.14x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>19620 / 170   (115.68x)</code> | <code>20384 / 76  (267.16x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>34134 / 328   (104.03x)</code> | <code>37434 / 162 (231.36x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>46216 / 1030   (44.85x)</code> | <code>43563 / 489  (89.16x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>36452 / 278   (131.03x)</code> | <code>35365 / 266 (133.15x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>39432 / 204   (193.01x)</code> | <code>36036 / 203 (177.87x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code>16490 / 42    (397.35x)</code> | <code>16733 / 42  (395.58x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>37392 / 8.8  (4249.09x)</code> | <code>34493 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>46187 / 409   (113.04x)</code> | <code>44157 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>16360 / 260    (63.04x)</code> | <code>16819 / 118 (142.54x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>51431 / 1663   (30.93x)</code> | <code>43965 / 817  (53.81x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 861 / 38  (22.73x)</code> | <code> 628 / 28  (22.67x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>3568 / 268 (13.32x)</code> | <code>3190 / 146 (21.88x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 556 / 70   (7.89x)</code> | <code> 512 / 34  (15.23x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | <code>  78 / --- (0.00x)</code> | <code>  78 / 70  (1.11x)</code> | <code> 78 / 71  (1.10x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | <code>  20 / --- (0.00x)</code> | <code>  20 / 14  (1.47x)</code> | <code> 20 / 14  (1.46x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=12)).supersample(clip)">trt12 11.5.0.63</span> | <code> 706 / --- (0.00x)</code> | <code> 704 / 762 (0.92x)</code> | <code>545 / 361 (1.51x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code>1021 / --- (0.00x)</code> | <code>1016 / 828 (1.23x)</code> | <code>548 / 358 (1.53x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md).

=== "RTX 4090"

    FPS measured at 1080p on an RTX 4090 and an AMD Ryzen 9 7950X (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>55512 / 8772   (6.33x)</code> | <code>54270 / ---     (0.00x)</code> | <code>41675 / 4309   (9.67x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code>11877 / 7004   (1.70x)</code> | <code>11953 / 6954    (1.72x)</code> | <code>11638 / 6810   (1.71x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 2757 / ---    (0.00x)</code> | <code> 2770 / ---     (0.00x)</code> | <code> 2706 / 2499   (1.08x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>41254 / 41253  (1.00x)</code> | <code>41474 / 40259   (1.03x)</code> | <code>39760 / 39828  (1.00x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code>22484 / 13192  (1.70x)</code> | <code>22514 / 13383   (1.68x)</code> | <code>17440 / 7250   (2.41x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>40294 / 39855  (1.01x)</code> | <code>40399 / 38334   (1.05x)</code> | <code>35334 / 36321  (0.97x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code>10577 / 5163   (2.05x)</code> | <code>10728 / ---     (0.00x)</code> | <code> 9126 / 4915   (1.86x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code>16062 / 3144   (5.11x)</code> | <code>11200 / 3050    (3.67x)</code> | <code>10758 / 2892   (3.72x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>40402 / 40413  (1.00x)</code> | <code>40463 / 40230   (1.01x)</code> | <code>37604 / 39395  (0.95x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>28829 / 2237  (12.89x)</code> | <code>28751 / ---     (0.00x)</code> | <code>28333 / 1633  (17.35x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>35161 / 5720   (6.15x)</code> | <code>32888 / 1119   (29.40x)</code> | <code>40350 / 2615  (15.43x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 4760 / 1890   (2.52x)</code> | <code> 5102 / 1909    (2.67x)</code> | <code> 4231 / 1539   (2.75x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code>12602 / 9728   (1.30x)</code> | <code>10504 / 7939    (1.32x)</code> | <code>10004 / 7742   (1.29x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>55993 / 5683   (9.85x)</code> | <code>54173 / 375   (144.52x)</code> | <code>40247 / 2726  (14.76x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>26965 / 4942   (5.46x)</code> | <code>26922 / 81    (332.13x)</code> | <code>26548 / 2300  (11.54x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 5682 / ---    (0.00x)</code> | <code> 5696 / ---     (0.00x)</code> | <code> 6014 / 2289   (2.63x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>24339 / 710    (34.29x)</code> | <code>22378 / 406  (55.16x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  810 / 33     (24.18x)</code> | <code>  678 / 24   (28.82x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>30674 / 954    (32.15x)</code> | <code>27886 / 424  (65.79x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>28356 / 251   (113.01x)</code> | <code>27244 / 116 (234.86x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code>11456 / 149    (76.63x)</code> | <code>10791 / 82  (130.90x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>30294 / 436    (69.55x)</code> | <code>25267 / 202 (125.19x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code>16501 / 233    (70.71x)</code> | <code>16554 / 132 (125.70x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>35960 / 532    (67.59x)</code> | <code>33076 / 243 (136.32x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>15348 / 144   (106.71x)</code> | <code>15318 / 73  (209.23x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>28132 / 335    (83.89x)</code> | <code>27619 / 154 (179.49x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>39322 / 990    (39.72x)</code> | <code>30434 / 452  (67.34x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>35118 / 263   (133.32x)</code> | <code>26956 / 259 (104.27x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>34996 / 196   (178.12x)</code> | <code>26939 / 194 (138.52x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code>12946 / 42    (308.23x)</code> | <code>13227 / 42  (313.51x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>36188 / 7.1  (5125.84x)</code> | <code>29243 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>39467 / 538    (73.32x)</code> | <code>31653 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>14391 / 243    (59.26x)</code> | <code>13704 / 114 (120.10x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>39251 / 1702   (23.05x)</code> | <code>28342 / 783  (36.21x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 640 / 34  (18.59x)</code> | <code> 409 / 28  (14.68x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>3325 / 271 (12.29x)</code> | <code>2460 / 146 (16.88x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 508 / 78   (6.51x)</code> | <code> 413 / 40  (10.36x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=3)).supersample(clip)">trt_rtx 1.8.2.18</span> | <code> 55 / --- (0.00x)</code> | <code> 55 / 53  (1.02x)</code> | <code> 53 / 53  (1.00x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code> 15 / --- (0.00x)</code> | <code> 15 / 11  (1.34x)</code> | <code> 15 / 11  (1.33x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT_RTX(num_streams=3)).supersample(clip)">trt_rtx 1.8.2.18</span> | <code>370 / --- (0.00x)</code> | <code>370 / 447 (0.83x)</code> | <code>298 / 375 (0.79x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=12)).supersample(clip)">trt12 11.5.0.63</span> | <code>857 / --- (0.00x)</code> | <code>858 / 799 (1.07x)</code> | <code>481 / 351 (1.37x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md).

=== "7900 XTX"

    FPS measured at 1080p on a Radeon RX 7900 XTX and an AMD Ryzen 9 7950X (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>58679 / 8772   (6.69x)</code> | <code>57682 / ---     (0.00x)</code> | <code>37544 / 4309   (8.71x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 6630 / 4590   (1.44x)</code> | <code> 6618 / 4549    (1.45x)</code> | <code> 6646 / 4576   (1.45x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 1453 / ---    (0.00x)</code> | <code> 1462 / ---     (0.00x)</code> | <code> 1425 / 1389   (1.03x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>57622 / 54386  (1.06x)</code> | <code>58240 / 58466   (1.00x)</code> | <code>42351 / 34855  (1.22x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code>13184 / 11209  (1.18x)</code> | <code>11368 / 11053   (1.03x)</code> | <code> 8137 / 5876   (1.38x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>44146 / 45555  (0.97x)</code> | <code>46137 / 44758   (1.03x)</code> | <code>35356 / 30299  (1.17x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 5456 / 3491   (1.56x)</code> | <code> 5583 / ---     (0.00x)</code> | <code> 5459 / 3673   (1.49x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 9645 / 1749   (5.51x)</code> | <code> 8072 / 1556    (5.19x)</code> | <code> 7743 / 1507   (5.14x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>49053 / 44695  (1.10x)</code> | <code>46906 / 41813   (1.12x)</code> | <code>36310 / 36569  (0.99x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>27254 / 2237  (12.18x)</code> | <code>26735 / ---     (0.00x)</code> | <code>21287 / 1633  (13.03x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>48200 / 5720   (8.43x)</code> | <code>47641 / 1119   (42.59x)</code> | <code>32109 / 2615  (12.28x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 2862 / 799    (3.58x)</code> | <code> 3126 / 810     (3.86x)</code> | <code> 2696 / 710    (3.80x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 6623 / 6469   (1.02x)</code> | <code> 6144 / 5126    (1.20x)</code> | <code> 5894 / 4941   (1.19x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>63591 / 5683  (11.19x)</code> | <code>62835 / 375   (167.63x)</code> | <code>40588 / 2726  (14.89x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>40442 / 4942   (8.18x)</code> | <code>40417 / 81    (498.61x)</code> | <code>37475 / 2300  (16.30x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 3850 / ---    (0.00x)</code> | <code> 3845 / ---     (0.00x)</code> | <code> 4072 / 103   (39.65x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>17129 / 710    (24.13x)</code> | <code>15682 / 406  (38.66x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  640 / 33     (19.12x)</code> | <code>  475 / 24   (20.20x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>31561 / 954    (33.08x)</code> | <code>26342 / 424  (62.14x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>29621 / 251   (118.05x)</code> | <code>26070 / 116 (224.74x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 6738 / 149    (45.07x)</code> | <code> 7364 / 82   (89.33x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>26640 / 436    (61.17x)</code> | <code>21428 / 202 (106.18x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code> 9335 / 233    (40.00x)</code> | <code>11976 / 132  (90.93x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>33490 / 532    (62.95x)</code> | <code>30419 / 243 (125.37x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>10540 / 144    (73.28x)</code> | <code>10511 / 73  (143.58x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>23266 / 335    (69.38x)</code> | <code>22098 / 154 (143.61x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>38372 / 990    (38.76x)</code> | <code>26189 / 452  (57.95x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>20957 / 263    (79.56x)</code> | <code>20350 / 259  (78.71x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>21492 / 196   (109.39x)</code> | <code>21064 / 194 (108.32x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 6728 / 42    (160.18x)</code> | <code> 7069 / 42  (167.56x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>33139 / 7.1  (4693.94x)</code> | <code>26197 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>33860 / 608    (55.72x)</code> | <code>26831 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>12400 / 243    (51.06x)</code> | <code>13924 / 114 (122.03x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>37503 / 1702   (22.03x)</code> | <code>27157 / 783  (34.70x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 522 / 34  (15.16x)</code> | <code> 333 / 28  (11.97x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>1853 / 271  (6.85x)</code> | <code>1341 / 146  (9.21x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 355 / 78   (4.55x)</code> | <code> 337 / 40   (8.45x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.R8F64(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code> 25 / --- (0.00x)</code> | <code> 25 / --- (0.00x)</code> | <code> 25 / 17  (1.43x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.R16F96(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>4.7 / --- (0.00x)</code> | <code>4.7 / --- (0.00x)</code> | <code>4.7 / 4.2 (1.11x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.C4F32(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>345 / --- (0.00x)</code> | <code>346 / --- (0.00x)</code> | <code>339 / 169 (2.01x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.C4F16(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>860 / --- (0.00x)</code> | <code>859 / --- (0.00x)</code> | <code>481 / 178 (2.70x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. MIGraphX takes f32 clips only. vsfeel ran on the [matrix units](filters/model.md). On Radeon cards, it uses them on Linux only.

=== "RTX 5070 Ti"

    FPS measured at 1080p on an RTX 5070 Ti and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>47582 / 5681   (8.38x)</code> | <code>47389 / ---     (0.00x)</code> | <code>36354 / 3644   (9.98x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 6648 / 3960   (1.68x)</code> | <code> 6766 / 3958    (1.71x)</code> | <code> 6715 / 3927   (1.71x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 1862 / ---    (0.00x)</code> | <code> 1902 / ---     (0.00x)</code> | <code> 1844 / 1469   (1.25x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>54411 / 50728  (1.07x)</code> | <code>54460 / 52731   (1.03x)</code> | <code>37504 / 38455  (0.98x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code>14018 / 9406   (1.49x)</code> | <code>13963 / 9756    (1.43x)</code> | <code>12482 / 4492   (2.78x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>45190 / 36427  (1.24x)</code> | <code>45428 / 36324   (1.25x)</code> | <code>34237 / 30053  (1.14x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 6120 / 3415   (1.79x)</code> | <code> 6206 / ---     (0.00x)</code> | <code> 5404 / 3326   (1.62x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 8975 / 1736   (5.17x)</code> | <code> 7334 / 1301    (5.64x)</code> | <code> 7178 / 1599   (4.49x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>45332 / 30766  (1.47x)</code> | <code>47470 / 30050   (1.58x)</code> | <code>37891 / 30032  (1.26x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>30851 / 2136  (14.44x)</code> | <code>29766 / ---     (0.00x)</code> | <code>25583 / 1518  (16.85x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>35458 / 6627   (5.35x)</code> | <code>31435 / 750    (41.94x)</code> | <code>35445 / 2668  (13.28x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 3084 / 937    (3.29x)</code> | <code> 3283 / 949     (3.46x)</code> | <code> 2692 / 888    (3.03x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 7868 / 6672   (1.18x)</code> | <code> 6462 / 5388    (1.20x)</code> | <code> 6363 / 5309   (1.20x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>42368 / 6553   (6.47x)</code> | <code>41768 / 444    (94.01x)</code> | <code>34902 / 2861  (12.20x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>25755 / 4361   (5.91x)</code> | <code>26703 / 93    (286.82x)</code> | <code>27102 / 1311  (20.67x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 4289 / ---    (0.00x)</code> | <code> 4263 / ---     (0.00x)</code> | <code> 4357 / 1573   (2.77x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>15988 / 728    (21.95x)</code> | <code>17267 / 410  (42.10x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  586 / 36     (16.31x)</code> | <code>  445 / 24   (18.30x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>23176 / 937    (24.73x)</code> | <code>21576 / 442  (48.84x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>23263 / 249    (93.50x)</code> | <code>24893 / 123 (203.04x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 8872 / 178    (49.79x)</code> | <code> 8522 / 86   (98.98x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>24083 / 444    (54.29x)</code> | <code>18862 / 213  (88.72x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code>13475 / 252    (53.39x)</code> | <code>10036 / 138  (72.88x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>27560 / 546    (50.44x)</code> | <code>27699 / 245 (112.87x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>12225 / 170    (72.08x)</code> | <code>12492 / 76  (163.72x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>21136 / 328    (64.42x)</code> | <code>23706 / 162 (146.52x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>31882 / 1030   (30.94x)</code> | <code>26080 / 489  (53.38x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>22955 / 278    (82.51x)</code> | <code>22494 / 266  (84.69x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>24113 / 204   (118.03x)</code> | <code>22769 / 203 (112.38x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 8028 / 42    (193.45x)</code> | <code> 8273 / 42  (195.57x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>29622 / 8.8  (3366.08x)</code> | <code>26370 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>32055 / 273   (117.50x)</code> | <code>27398 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>13914 / 260    (53.62x)</code> | <code>13076 / 118 (110.81x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>42199 / 1663   (25.38x)</code> | <code>26512 / 817  (32.45x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 434 / 38  (11.46x)</code> | <code> 303 / 28  (10.93x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>2169 / 268  (8.10x)</code> | <code>1886 / 146 (12.93x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 396 / 70   (5.63x)</code> | <code> 356 / 34  (10.61x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | <code> 39 / --- (0.00x)</code> | <code> 39 / 34  (1.14x)</code> | <code> 39 / 34  (1.14x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>9.3 / --- (0.00x)</code> | <code>9.3 / 5.6 (1.67x)</code> | <code>9.3 / 5.5 (1.67x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>391 / --- (0.00x)</code> | <code>386 / 401 (0.96x)</code> | <code>377 / 278 (1.36x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=12)).supersample(clip)">trt12 11.5.0.63</span> | <code>745 / --- (0.00x)</code> | <code>740 / 753 (0.98x)</code> | <code>444 / 326 (1.36x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md). ArtCNN ran on machines with a Ryzen 5 9600X (`R8F64`, `C4F32`) and a Core Ultra 7 265 (`R16F96`, `C4F16`).

=== "RTX 5070"

    FPS measured at 1080p on an RTX 5070 and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>37648 / 5681   (6.63x)</code> | <code>37673 / ---     (0.00x)</code> | <code>28417 / 3644   (7.80x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 4409 / 2730   (1.62x)</code> | <code> 4579 / 2708    (1.69x)</code> | <code> 4500 / 2662   (1.69x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 1294 / ---    (0.00x)</code> | <code> 1339 / ---     (0.00x)</code> | <code> 1284 / 1094   (1.17x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>40243 / 38665  (1.04x)</code> | <code>41786 / 39386   (1.06x)</code> | <code>27124 / 28059  (0.97x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code>10017 / 8924   (1.12x)</code> | <code> 9939 / 8654    (1.15x)</code> | <code> 9031 / 4123   (2.19x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>32441 / 29329  (1.11x)</code> | <code>32835 / 29069   (1.13x)</code> | <code>24671 / 24113  (1.02x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 4204 / 2272   (1.85x)</code> | <code> 4250 / ---     (0.00x)</code> | <code> 3728 / 2216   (1.68x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 5870 / 2272   (2.58x)</code> | <code> 5102 / 2040    (2.50x)</code> | <code> 4923 / 1926   (2.56x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>32891 / 22096  (1.49x)</code> | <code>33706 / 21351   (1.58x)</code> | <code>26967 / 21284  (1.27x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>25337 / 2136  (11.86x)</code> | <code>25096 / ---     (0.00x)</code> | <code>21402 / 1518  (14.10x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>35126 / 6627   (5.30x)</code> | <code>29297 / 750    (39.09x)</code> | <code>32241 / 2668  (12.08x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 2262 / 729    (3.10x)</code> | <code> 2480 / 736     (3.37x)</code> | <code> 2062 / 693    (2.98x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 5991 / 4663   (1.28x)</code> | <code> 4876 / 3711    (1.31x)</code> | <code> 4776 / 3613   (1.32x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>39474 / 6553   (6.02x)</code> | <code>39503 / 444    (88.91x)</code> | <code>34752 / 2861  (12.15x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>37486 / 4361   (8.60x)</code> | <code>37009 / 93    (397.52x)</code> | <code>24188 / 1311  (18.44x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 2910 / ---    (0.00x)</code> | <code> 2996 / ---     (0.00x)</code> | <code> 2976 / 1223   (2.43x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>11184 / 728    (15.35x)</code> | <code>11943 / 410  (29.12x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  430 / 36     (11.98x)</code> | <code>  317 / 24   (13.06x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>14946 / 937    (15.94x)</code> | <code>14045 / 442  (31.79x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>16328 / 249    (65.63x)</code> | <code>17117 / 123 (139.61x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 6681 / 178    (37.49x)</code> | <code> 6696 / 86   (77.77x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>16147 / 444    (36.40x)</code> | <code>12948 / 213  (60.90x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code> 9513 / 252    (37.69x)</code> | <code> 7979 / 138  (57.94x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>19244 / 546    (35.22x)</code> | <code>18505 / 245  (75.41x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>10011 / 170    (59.03x)</code> | <code> 9197 / 76  (120.53x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>14766 / 328    (45.00x)</code> | <code>16141 / 162  (99.76x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>22100 / 1030   (21.45x)</code> | <code>18336 / 489  (37.53x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>16388 / 278    (58.91x)</code> | <code>15876 / 266  (59.77x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>16331 / 204    (79.94x)</code> | <code>15757 / 203  (77.77x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 5419 / 42    (130.58x)</code> | <code> 5546 / 42  (131.11x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>19765 / 8.8  (2246.02x)</code> | <code>17239 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>22062 / 401    (55.07x)</code> | <code>19016 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>10681 / 260    (41.16x)</code> | <code>10145 / 118  (85.98x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>29424 / 1663   (17.69x)</code> | <code>19603 / 817  (23.99x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 324 / 38  (8.56x)</code> | <code> 236 / 28   (8.52x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>1866 / 268 (6.97x)</code> | <code>1619 / 146 (11.10x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 340 / 70  (4.83x)</code> | <code> 309 / 34   (9.19x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | <code> 27 / --- (0.00x)</code> | <code> 27 / 25  (1.10x)</code> | <code> 27 / 25  (1.10x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>6.8 / --- (0.00x)</code> | <code>6.8 / 4.0 (1.68x)</code> | <code>6.8 / 4.1 (1.67x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>297 / --- (0.00x)</code> | <code>295 / 297 (1.00x)</code> | <code>292 / 294 (1.00x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=8)).supersample(clip)">trt8 11.5.0.63</span> | <code>628 / --- (0.00x)</code> | <code>633 / 600 (1.06x)</code> | <code>558 / 595 (0.94x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md). ArtCNN ran on a machine with an EPYC 9354.

=== "RTX 4070"

    FPS measured at 1080p on an RTX 4070 and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>28979 / 5681   (5.10x)</code> | <code>29118 / ---     (0.00x)</code> | <code>21019 / 3644   (5.77x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 4545 / 2606   (1.74x)</code> | <code> 4574 / 2590    (1.77x)</code> | <code> 4550 / 2570   (1.77x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code> 1137 / ---    (0.00x)</code> | <code> 1150 / ---     (0.00x)</code> | <code> 1128 / 973    (1.16x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>35177 / 32769  (1.07x)</code> | <code>31370 / 29989   (1.05x)</code> | <code>21746 / 20053  (1.08x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code> 9337 / 6866   (1.36x)</code> | <code> 9282 / 6976    (1.33x)</code> | <code> 8020 / 3507   (2.29x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>31748 / 26785  (1.19x)</code> | <code>31875 / 27211   (1.17x)</code> | <code>20732 / 19500  (1.06x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 4229 / 2179   (1.94x)</code> | <code> 4309 / ---     (0.00x)</code> | <code> 3613 / 2109   (1.71x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 7018 / 2623   (2.68x)</code> | <code> 5294 / 2386    (2.22x)</code> | <code> 5138 / 2218   (2.32x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>29517 / 20570  (1.43x)</code> | <code>29945 / 20599   (1.45x)</code> | <code>20768 / 18875  (1.10x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>24968 / 2136  (11.69x)</code> | <code>24425 / ---     (0.00x)</code> | <code>19075 / 1518  (12.57x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>15878 / 6627   (2.40x)</code> | <code>14472 / 750    (19.31x)</code> | <code>22009 / 2668   (8.25x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 2116 / 803    (2.64x)</code> | <code> 2242 / 805     (2.79x)</code> | <code> 2015 / 569    (3.54x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 5674 / 4432   (1.28x)</code> | <code> 4618 / 3570    (1.29x)</code> | <code> 4462 / 3498   (1.28x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>27736 / 6553   (4.23x)</code> | <code>25714 / 444    (57.88x)</code> | <code>22480 / 2861   (7.86x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>17402 / 4361   (3.99x)</code> | <code>17780 / 93    (190.98x)</code> | <code>16845 / 1311  (12.85x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 2354 / ---    (0.00x)</code> | <code> 2370 / ---     (0.00x)</code> | <code> 2406 / 1061   (2.27x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>10998 / 728    (15.10x)</code> | <code>10323 / 410  (25.17x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  449 / 36     (12.51x)</code> | <code>  297 / 24   (12.21x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>14695 / 937    (15.68x)</code> | <code>13818 / 442  (31.28x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>13948 / 249    (56.06x)</code> | <code>14013 / 123 (114.30x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 6478 / 178    (36.35x)</code> | <code> 6234 / 86   (72.40x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>17457 / 444    (39.35x)</code> | <code>13273 / 213  (62.43x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code> 8339 / 252    (33.04x)</code> | <code> 6883 / 138  (49.99x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>17557 / 546    (32.13x)</code> | <code>16381 / 245  (66.75x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code> 8205 / 170    (48.38x)</code> | <code> 7451 / 76   (97.65x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>12950 / 328    (39.47x)</code> | <code>13513 / 162  (83.52x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>21232 / 1030   (20.61x)</code> | <code>12425 / 489  (25.43x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>15660 / 278    (56.29x)</code> | <code>13782 / 266  (51.89x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>15349 / 204    (75.13x)</code> | <code>13694 / 203  (67.59x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 4926 / 42    (118.69x)</code> | <code> 5075 / 42  (119.97x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>19091 / 8.8  (2169.40x)</code> | <code>14946 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>20948 / 246    (85.29x)</code> | <code>15398 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>10142 / 260    (39.08x)</code> | <code> 9086 / 118  (77.00x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>23239 / 1663   (13.97x)</code> | <code>15318 / 817  (18.75x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 275 / 38  (7.26x)</code> | <code> 217 / 28  (7.82x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>1629 / 268 (6.08x)</code> | <code>1305 / 146 (8.95x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 315 / 70  (4.47x)</code> | <code> 250 / 34  (7.45x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=3)).supersample(clip)">trt_rtx 1.8.2.18</span> | <code> 23 / --- (0.00x)</code> | <code> 23 / 22  (1.06x)</code> | <code> 23 / 22  (1.05x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=2)).supersample(clip)">trt2 11.5.0.63</span> | <code>5.9 / --- (0.00x)</code> | <code>6.0 / 4.2 (1.41x)</code> | <code>5.9 / 4.2 (1.39x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | <code>208 / --- (0.00x)</code> | <code>210 / 194 (1.08x)</code> | <code>180 / 193 (0.93x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code>476 / --- (0.00x)</code> | <code>479 / 434 (1.10x)</code> | <code>284 / 196 (1.45x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md). ArtCNN ran on a machine with a Ryzen 5 5600X.

=== "RTX 2080 Ti"

    FPS measured at 1080p on an RTX 2080 Ti and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>30257 / 5681   (5.33x)</code> | <code>24069 / ---     (0.00x)</code> | <code>18274 / 3644   (5.01x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 4000 / 1740   (2.30x)</code> | <code> 3882 / 1699    (2.29x)</code> | <code> 3872 / 1678   (2.31x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code>  615 / ---    (0.00x)</code> | <code>  633 / ---     (0.00x)</code> | <code>  615 / 388    (1.58x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>43503 / 43970  (0.99x)</code> | <code>39526 / 39781   (0.99x)</code> | <code>24440 / 24734  (0.99x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code> 4192 / 3315   (1.26x)</code> | <code> 4184 / 3268    (1.28x)</code> | <code> 3818 / 2773   (1.38x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>37770 / 31126  (1.21x)</code> | <code>33849 / 26409   (1.28x)</code> | <code>20624 / 21759  (0.95x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 2147 / 1227   (1.75x)</code> | <code> 2157 / ---     (0.00x)</code> | <code> 1857 / 1204   (1.54x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 3925 / 1841   (2.13x)</code> | <code> 2616 / 1734    (1.51x)</code> | <code> 2675 / 1610   (1.66x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>33555 / 17782  (1.89x)</code> | <code>31276 / 17485   (1.79x)</code> | <code>22390 / 16701  (1.34x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>23386 / 2136  (10.95x)</code> | <code>22435 / ---     (0.00x)</code> | <code>16510 / 1518  (10.88x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>16479 / 6627   (2.49x)</code> | <code>14036 / 750    (18.73x)</code> | <code>20251 / 2668   (7.59x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 1658 / 690    (2.40x)</code> | <code> 1651 / 683     (2.42x)</code> | <code> 1417 / 562    (2.52x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 4255 / 3094   (1.38x)</code> | <code> 3359 / 2508    (1.34x)</code> | <code> 3218 / 2441   (1.32x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>22107 / 6553   (3.37x)</code> | <code>25995 / 444    (58.51x)</code> | <code>14478 / 2861   (5.06x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>11316 / 4361   (2.59x)</code> | <code> 9924 / 93    (106.59x)</code> | <code> 9504 / 1311   (7.25x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 1583 / ---    (0.00x)</code> | <code> 1590 / ---     (0.00x)</code> | <code> 1602 / 917    (1.75x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code> 7393 / 728    (10.15x)</code> | <code> 7169 / 410  (17.48x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  263 / 36      (7.33x)</code> | <code>  189 / 24    (7.77x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>10470 / 937    (11.17x)</code> | <code> 9929 / 442  (22.47x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code> 9582 / 249    (38.51x)</code> | <code>10005 / 123  (81.61x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 4277 / 178    (24.00x)</code> | <code> 3703 / 86   (43.01x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>12287 / 444    (27.70x)</code> | <code> 9197 / 213  (43.26x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code> 4271 / 252    (16.92x)</code> | <code> 4850 / 138  (35.22x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>12326 / 546    (22.56x)</code> | <code>11070 / 245  (45.11x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code> 5144 / 170    (30.33x)</code> | <code> 5034 / 76   (65.98x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code> 8492 / 328    (25.88x)</code> | <code> 9976 / 162  (61.66x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>20166 / 1030   (19.57x)</code> | <code>12020 / 489  (24.60x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>13384 / 278    (48.11x)</code> | <code>12382 / 266  (46.62x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>13478 / 204    (65.97x)</code> | <code>12571 / 203  (62.05x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 4631 / 42    (111.59x)</code> | <code> 4693 / 42  (110.95x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>14656 / 8.8  (1665.49x)</code> | <code>14175 / ---   (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>21056 / 258    (81.45x)</code> | <code>16051 / ---   (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code> 7633 / 260    (29.41x)</code> | <code> 6872 / 118  (58.24x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>26587 / 1663   (15.99x)</code> | <code>14036 / 817  (17.18x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code> 174 / 38  (4.59x)</code> | <code>131 / 28  (4.72x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>1166 / 268 (4.35x)</code> | <code>859 / 146 (5.89x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code> 165 / 70  (2.35x)</code> | <code>136 / 34  (4.06x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code> 16 / --- (0.00x)</code> | <code> 16 / 14  (1.10x)</code> | <code> 15 / 14  (1.08x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code>4.5 / --- (0.00x)</code> | <code>4.4 / 3.0 (1.48x)</code> | <code>4.4 / 3.0 (1.48x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=2)).supersample(clip)">trt2 11.5.0.63</span> | <code>---              </code> | <code>---              </code> | <code>---              </code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>---              </code> | <code>---              </code> | <code>---              </code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md). ArtCNN ran on a machine with a Xeon E5-2673 v4.

=== "Radeon 8060S"

    FPS measured at 1080p on a Radeon 8060S and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>17438 / 5681  (3.07x)</code> | <code>17491 / ---     (0.00x)</code> | <code>10114 / 3644   (2.78x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 2381 / 1475  (1.61x)</code> | <code> 2175 / 1396    (1.56x)</code> | <code> 2426 / 1581   (1.53x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code>  606 / ---   (0.00x)</code> | <code>  645 / ---     (0.00x)</code> | <code>  623 / 550    (1.13x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>23674 / 20207 (1.17x)</code> | <code>22742 / 17937   (1.27x)</code> | <code>12636 / 10590  (1.19x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code> 6165 / 4544  (1.36x)</code> | <code> 5617 / 4061    (1.38x)</code> | <code> 3800 / 1935   (1.96x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>20856 / 21538 (0.97x)</code> | <code>21535 / 14508   (1.48x)</code> | <code>11256 / 10808  (1.04x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 2463 / 1365  (1.80x)</code> | <code> 2626 / ---     (0.00x)</code> | <code> 2424 / 1350   (1.80x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 5179 / 1239  (4.18x)</code> | <code> 4166 / 1110    (3.75x)</code> | <code> 3918 / 959    (4.09x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>21755 / 18623 (1.17x)</code> | <code>22261 / 17727   (1.26x)</code> | <code>11596 / 11722  (0.99x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>14332 / 2136  (6.71x)</code> | <code>14084 / ---     (0.00x)</code> | <code> 8517 / 1518   (5.61x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code>19937 / 6627  (3.01x)</code> | <code>18099 / 750    (24.15x)</code> | <code>11574 / 2668   (4.34x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code> 1377 / 427   (3.23x)</code> | <code> 1592 / 435     (3.66x)</code> | <code> 1485 / 402    (3.69x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 3510 / 2326  (1.51x)</code> | <code> 2858 / 1806    (1.58x)</code> | <code> 2574 / 1772   (1.45x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>22227 / 6553  (3.39x)</code> | <code>22809 / 444    (51.34x)</code> | <code>11899 / 2861   (4.16x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>20132 / 4361  (4.62x)</code> | <code>20290 / 93    (217.94x)</code> | <code> 9726 / 1311   (7.42x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code> 1439 / ---   (0.00x)</code> | <code> 1527 / ---     (0.00x)</code> | <code> 1424 / 128   (11.13x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code> 7412 / 728    (10.18x)</code> | <code> 5272 / 410 (12.86x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code>  248 / 36      (6.91x)</code> | <code>  158 / 24   (6.49x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>14553 / 937    (15.53x)</code> | <code> 7968 / 442 (18.04x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>12346 / 249    (49.62x)</code> | <code> 8337 / 123 (68.00x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code> 5350 / 178    (30.02x)</code> | <code> 4089 / 86  (47.50x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>13309 / 444    (30.00x)</code> | <code> 8060 / 213 (37.91x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code> 3478 / 252    (13.78x)</code> | <code> 3056 / 138 (22.20x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>14244 / 546    (26.07x)</code> | <code>11331 / 245 (46.18x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code> 5221 / 170    (30.78x)</code> | <code> 3638 / 76  (47.68x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code> 9320 / 328    (28.41x)</code> | <code> 8120 / 162 (50.18x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>14259 / 1030   (13.84x)</code> | <code> 7161 / 489 (14.66x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code> 8580 / 278    (30.84x)</code> | <code> 7222 / 266 (27.19x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code> 7659 / 204    (37.49x)</code> | <code> 6912 / 203 (34.12x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code> 2336 / 42     (56.28x)</code> | <code> 2569 / 42  (60.74x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>12190 / 8.8  (1385.17x)</code> | <code> 7673 / ---  (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>12623 / 644    (19.60x)</code> | <code> 7812 / ---  (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code> 8407 / 260    (32.40x)</code> | <code> 6820 / 118 (57.80x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>15841 / 1663    (9.53x)</code> | <code> 7917 / 817  (9.69x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code>203 / 38  (5.36x)</code> | <code>124 / 28  (4.46x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>589 / 268 (2.20x)</code> | <code>369 / 146 (2.53x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code>216 / 70  (3.07x)</code> | <code>147 / 34  (4.38x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.R8F64(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>7.8 / --- (0.00x)</code> | <code>7.2 / --- (0.00x)</code> | <code>6.7 / 5.2 (1.29x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | --- | <code>---              </code> | <code>---              </code> | <code>---              </code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.C4F32(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>107 / --- (0.00x)</code> | <code>106 / --- (0.00x)</code> | <code>103 / 62  (1.67x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="core.std.Interleave([vsscale.ArtCNN.C4F16(backend=vsscale.Backend.MIGX()).supersample(clip[i::2]) for i in range(2)])">migx v17.1</span> | <code>315 / --- (0.00x)</code> | <code>309 / --- (0.00x)</code> | <code>307 / 137 (2.23x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. MIGraphX takes f32 clips only. vsfeel ran on the [matrix units](filters/model.md). On Radeon cards, it uses them on Linux only. ArtCNN ran on a machine with a RYZEN AI MAX+ 395.

=== "RTX 3060"

    FPS measured at 1080p on an RTX 3060 and an Intel Core Ultra 9 285K (vsfeel / reference).

    **Filters**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [AddNoise](filters/addnoise.md "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | <code>19651 / 5681  (3.46x)</code> | <code>15242 / ---     (0.00x)</code> | <code>11329 / 3644 (3.11x)</code> |
    | [Bilateral](filters/bilateral.md "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | <code> 1772 / 1090  (1.63x)</code> | <code> 1811 / 1077    (1.68x)</code> | <code> 1773 / 1069 (1.66x)</code> |
    | [BM3D](filters/bm3d.md "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | <code>  461 / ---   (0.00x)</code> | <code>  495 / ---     (0.00x)</code> | <code>  453 / 394  (1.15x)</code> |
    | [DCTFilter](filters/dctfilter.md "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | <code>13920 / 13701 (1.02x)</code> | <code>13754 / 13402   (1.03x)</code> | <code> 9468 / 7565 (1.25x)</code> |
    | [Deband](filters/deband.md "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | <code> 3085 / 2981  (1.03x)</code> | <code> 3065 / 2939    (1.04x)</code> | <code> 3120 / 2213 (1.41x)</code> |
    | [Deblock](filters/deblock.md "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | <code>11961 / 10767 (1.11x)</code> | <code>11917 / 9137    (1.30x)</code> | <code> 7872 / 7699 (1.02x)</code> |
    | [DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | <code> 1536 / 939   (1.64x)</code> | <code> 1580 / ---     (0.00x)</code> | <code> 1385 / 933  (1.48x)</code> |
    | [EEDI3](filters/eedi3.md "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | <code> 2979 / 1028  (2.90x)</code> | <code> 2349 / 913     (2.57x)</code> | <code> 2278 / 867  (2.63x)</code> |
    | [GaussBlur](filters/gaussblur.md "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | <code>12043 / 5936  (2.03x)</code> | <code>12414 / 6287    (1.97x)</code> | <code> 9311 / 5580 (1.67x)</code> |
    | [Hysteresis](filters/hysteresis.md "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | <code>14863 / 2136  (6.96x)</code> | <code>13922 / ---     (0.00x)</code> | <code> 8857 / 1518 (5.83x)</code> |
    | [Median](filters/median.md "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | <code> 7734 / 6627  (1.17x)</code> | <code> 6906 / 750     (9.21x)</code> | <code>13659 / 2668 (5.12x)</code> |
    | [NLMeans](filters/nlmeans.md "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | <code>  859 / 326   (2.64x)</code> | <code>  903 / 306     (2.95x)</code> | <code>  849 / 240  (3.53x)</code> |
    | [NNEDI3](filters/nnedi3.md "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | <code> 2194 / 1823  (1.20x)</code> | <code> 1886 / 1499    (1.26x)</code> | <code> 1817 / 1476 (1.23x)</code> |
    | [RemoveGrain](filters/removegrain.md "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | <code>23334 / 6553  (3.56x)</code> | <code>24928 / 444    (56.11x)</code> | <code>17865 / 2861 (6.24x)</code> |
    | [Repair](filters/repair.md "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | <code>16387 / 4361  (3.76x)</code> | <code>18898 / 93    (202.99x)</code> | <code>10824 / 1311 (8.25x)</code> |
    | [WNNM](filters/wnnm.md "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | <code>  989 / ---   (0.00x)</code> | <code>  993 / ---     (0.00x)</code> | <code> 1001 / 518  (1.93x)</code> |

    **Equivalents to vs-jetpack**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [AWarpSharp](filters/awarpsharp.md "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | <code>3640 / 728    (5.00x)</code> | <code>3813 / 410  (9.30x)</code> |
    | [BasedAA](filters/basedaa.md "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | <code> 192 / 36     (5.35x)</code> | <code> 142 / 24   (5.84x)</code> |
    | [ContraDehalo](filters/contradehalo.md "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_dehalo</span> | <code>6716 / 937    (7.17x)</code> | <code>6648 / 442 (15.05x)</code> |
    | [ContraSharp](filters/contrasharp.md "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | <code>4760 / 249   (19.13x)</code> | <code>5499 / 123 (44.85x)</code> |
    | [DebandDetailMask](filters/debanddetailmask.md "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | <code>2285 / 178   (12.82x)</code> | <code>2228 / 86  (25.88x)</code> |
    | [DeblockQED](filters/deblockqed.md "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | <code>6046 / 444   (13.63x)</code> | <code>5118 / 213 (24.07x)</code> |
    | [DehaloAlpha](filters/dehaloalpha.md "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | <code>2770 / 252   (10.97x)</code> | <code>2502 / 138 (18.17x)</code> |
    | [EdgeCleaner](filters/edgecleaner.md "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | <code>4754 / 546    (8.70x)</code> | <code>5520 / 245 (22.49x)</code> |
    | [FineDehalo](filters/finedehalo.md "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | <code>2696 / 170   (15.90x)</code> | <code>2806 / 76  (36.78x)</code> |
    | [FineSharp](filters/finesharp.md "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | <code>4077 / 328   (12.43x)</code> | <code>4672 / 162 (28.87x)</code> |
    | [Grainer, gauss](filters/grainer.md "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | <code>7124 / 1030   (6.91x)</code> | <code>4469 / 489  (9.15x)</code> |
    | [Grainer, perlin](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;perlin&quot;)") | <span title="vsdeband.Grainer.PERLIN(clip, 5)">Grainer.PERLIN</span> | <code>4518 / 278   (16.24x)</code> | <code>5062 / 266 (19.06x)</code> |
    | [Grainer, simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 5, type=&quot;simplex&quot;)") | <span title="vsdeband.Grainer.SIMPLEX(clip, 5)">Grainer.SIMPLEX</span> | <code>4392 / 204   (21.50x)</code> | <code>4904 / 203 (24.21x)</code> |
    | [Grainer, fbm_simplex](filters/grainer.md "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | <code>1770 / 42    (42.65x)</code> | <code>1806 / 42  (42.69x)</code> |
    | [Grainer, poisson](filters/grainer.md "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | <code>8504 / 8.8  (966.31x)</code> | <code>6871 / ---  (0.00x)</code> |
    | [Grainer, placebo](filters/grainer.md "core.vsfeel.Grainer(clip, 20, type=&quot;placebo&quot;)") | <span title="vsdeband.Grainer.PLACEBO(clip, 20)">Grainer.PLACEBO</span> | <code>7386 / 227   (32.48x)</code> | <code>5955 / ---  (0.00x)</code> |
    | [HQDering](filters/hqdering.md "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | <code>3560 / 260   (13.72x)</code> | <code>3782 / 118 (32.05x)</code> |
    | [Unsharpen](filters/unsharpen.md "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | <code>9463 / 1663   (5.69x)</code> | <code>4949 / 817  (6.06x)</code> |

    **Functions**

    | vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
    |---|---|---:|---:|
    | [feel_aa](functions/feel_aa.md "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | <code>161 / 38  (4.25x)</code> | <code>121 / 28  (4.36x)</code> |
    | [feel_clamp](functions/feel_clamp.md "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | <code>712 / 268 (2.66x)</code> | <code>755 / 146 (5.18x)</code> |
    | [feel_degrain](functions/feel_degrain.md "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | <code>107 / 70  (1.52x)</code> | <code> 88 / 34  (2.61x)</code> |

    **ArtCNN**

    | Filter | Reference | u16 | f16 | f32 |
    |---|---|---:|---:|---:|
    | [ArtCNN, R8F64](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=3)).supersample(clip)">trt_rtx 1.8.2.18</span> | <code> 12 / --- (0.00x)</code> | <code> 12 / 9.6 (1.20x)</code> | <code> 11 / 9.6 (1.19x)</code> |
    | [ArtCNN, R16F96](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>2.6 / --- (0.00x)</code> | <code>2.6 / 1.9 (1.39x)</code> | <code>2.6 / 1.9 (1.38x)</code> |
    | [ArtCNN, C4F32](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | <code>110 / --- (0.00x)</code> | <code>111 / 98  (1.13x)</code> | <code> 98 / 98  (1.00x)</code> |
    | [ArtCNN, C4F16](filters/model.md "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=6)).supersample(clip)">trt6 11.5.0.63</span> | <code>216 / --- (0.00x)</code> | <code>216 / 230 (0.94x)</code> | <code>173 / 232 (0.75x)</code> |

    The columns show the input format. vsfeel and the references always compute in fp16. The references take their frames from RAM and return them there, so vsfeel does the same. TensorRT is fastest with f16 clips, so its setting was chosen with them. vsfeel ran on the [matrix units](filters/model.md). ArtCNN ran on a machine with a Xeon W-2133.

Hover over a name for its settings. vs-jetpack and references marked * run on the CPU, except `based_aa`'s NNEDI3 and `Grainer.PLACEBO`. The Radeon 8060S was measured only once, on a shared machine.
