# vapoursynth-feel

GPU-accelerated filters in Vulkan for VapourSynth.

Requires VapourSynth R80+ and a Vulkan 1.4-capable GPU.

Filter descriptions, parameters, and examples are in the [documentation](https://docs.thefeeltra.in/).

```bash
# Filters only
pip install vapoursynth-feel

# With the Python functions (installs vs-jetpack, some of whose dependencies aren't on PyPI)
pip install vapoursynth-feel[jetpack] --extra-index-url https://jaded-encoding-thaumaturgy.github.io/vs-wheels/simple
```

## Performance

FPS measured at 1080p on an RTX 5070 Ti and an Intel Core Ultra 9 285K (vsfeel / reference).

Hover over a name for its settings. vs-jetpack and references marked * run on the CPU, except `based_aa`'s NNEDI3. See the [Performance page](https://docs.thefeeltra.in/performance/) for f16 and more GPUs.

#### Filters

| Filter | Reference | u16 | f32 |
|---|---|---:|---:|
| [AddNoise](https://docs.thefeeltra.in/filters/addnoise/ "core.vsfeel.AddNoise(clip)") | <span title="core.noise.Add(clip)">noise 1.3*</span> | `47582 / 5681   (8.38x)` | `36354 / 3644   (9.98x)` |
| [Bilateral](https://docs.thefeeltra.in/filters/bilateral/ "core.vsfeel.Bilateral(clip, fast=True)") | <span title="core.vszip.BilateralDirect(clip)">vszip 25.0</span> | ` 6648 / 3960   (1.68x)` | ` 6715 / 3927   (1.71x)` |
| [BM3D](https://docs.thefeeltra.in/filters/bm3d/ "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip 25.0</span> | ` 1862 / ---    (0.00x)` | ` 1844 / 1469   (1.25x)` |
| [DCTFilter](https://docs.thefeeltra.in/filters/dctfilter/ "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf 4.0</span> | `54411 / 50728  (1.07x)` | `37504 / 38455  (0.98x)` |
| [Deband](https://docs.thefeeltra.in/filters/deband/ "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip 25.0</span> | `14018 / 9406   (1.49x)` | `12482 / 4492   (2.78x)` |
| [Deblock](https://docs.thefeeltra.in/filters/deblock/ "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock 10.0</span> | `45190 / 36427  (1.24x)` | `34237 / 30053  (1.14x)` |
| [DFTTest](https://docs.thefeeltra.in/filters/dfttest/ "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip 25.0</span> | ` 6120 / 3415   (1.79x)` | ` 5404 / 3326   (1.62x)` |
| [EEDI3](https://docs.thefeeltra.in/filters/eedi3/ "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip 25.0</span> | ` 8975 / 1736   (5.17x)` | ` 7178 / 1599   (4.49x)` |
| [GaussBlur](https://docs.thefeeltra.in/filters/gaussblur/ "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip 25.0</span> | `45332 / 30766  (1.47x)` | `37891 / 30032  (1.26x)` |
| [Hysteresis](https://docs.thefeeltra.in/filters/hysteresis/ "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis 1.3*</span> | `30851 / 2136  (14.44x)` | `25583 / 1518  (16.85x)` |
| [Median](https://docs.thefeeltra.in/filters/median/ "core.vsfeel.Median(clip, radius=2)") | <span title="core.zsmooth.Median(clip, radius=2)">zsmooth 0.20*</span> | `35458 / 6627   (5.35x)` | `35445 / 2668  (13.28x)` |
| [NLMeans](https://docs.thefeeltra.in/filters/nlmeans/ "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip 25.0</span> | ` 3084 / 937    (3.29x)` | ` 2692 / 888    (3.03x)` |
| [NNEDI3](https://docs.thefeeltra.in/filters/nnedi3/ "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip 25.0</span> | ` 7868 / 6672   (1.18x)` | ` 6363 / 5309   (1.20x)` |
| [RemoveGrain](https://docs.thefeeltra.in/filters/removegrain/ "core.vsfeel.RemoveGrain(clip, mode=17)") | <span title="core.zsmooth.RemoveGrain(clip, mode=17)">zsmooth 0.20*</span> | `42368 / 6553   (6.47x)` | `34902 / 2861  (12.20x)` |
| [Repair](https://docs.thefeeltra.in/filters/repair/ "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth 0.20*</span> | `25755 / 4361   (5.91x)` | `27102 / 1311  (20.67x)` |
| [WNNM](https://docs.thefeeltra.in/filters/wnnm/ "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk r4</span> | ` 4289 / ---    (0.00x)` | ` 4357 / 1573   (2.77x)` |

#### Equivalents to vs-jetpack

| vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
|---|---|---:|---:|
| [AWarpSharp](https://docs.thefeeltra.in/filters/awarpsharp/ "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `15988 / 728    (21.95x)` | `17267 / 410  (42.10x)` |
| [BasedAA](https://docs.thefeeltra.in/filters/basedaa/ "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  586 / 36     (16.31x)` | `  445 / 24   (18.30x)` |
| [ContraDehalo](https://docs.thefeeltra.in/filters/contradehalo/ "core.vsfeel.ContraDehalo(denoised, clip)") | <span title="vsrgtools.contrasharpening_dehalo(denoised, clip)">contrasharpening_&#8203;dehalo</span> | `23176 / 937    (24.73x)` | `21576 / 442  (48.84x)` |
| [ContraSharp](https://docs.thefeeltra.in/filters/contrasharp/ "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `23263 / 249    (93.50x)` | `24893 / 123 (203.04x)` |
| [DebandDetailMask](https://docs.thefeeltra.in/filters/debanddetailmask/ "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 8872 / 178    (49.79x)` | ` 8522 / 86   (98.98x)` |
| [DeblockQED](https://docs.thefeeltra.in/filters/deblockqed/ "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `24083 / 444    (54.29x)` | `18862 / 213  (88.72x)` |
| [DehaloAlpha](https://docs.thefeeltra.in/filters/dehaloalpha/ "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `13475 / 252    (53.39x)` | `10036 / 138  (72.88x)` |
| [EdgeCleaner](https://docs.thefeeltra.in/filters/edgecleaner/ "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `27560 / 546    (50.44x)` | `27699 / 245 (112.87x)` |
| [FineDehalo](https://docs.thefeeltra.in/filters/finedehalo/ "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `12225 / 170    (72.08x)` | `12492 / 76  (163.72x)` |
| [FineSharp](https://docs.thefeeltra.in/filters/finesharp/ "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `21136 / 328    (64.42x)` | `23706 / 162 (146.52x)` |
| [Grainer, gauss](https://docs.thefeeltra.in/filters/grainer/ "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `31882 / 1030   (30.94x)` | `26080 / 489  (53.38x)` |
| [Grainer, fbm_simplex](https://docs.thefeeltra.in/filters/grainer/ "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | ` 8028 / 42    (193.45x)` | ` 8273 / 42  (195.57x)` |
| [Grainer, poisson](https://docs.thefeeltra.in/filters/grainer/ "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | `29622 / 8.8  (3366.08x)` | `26370 / ---   (0.00x)` |
| [HQDering](https://docs.thefeeltra.in/filters/hqdering/ "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `13914 / 260    (53.62x)` | `13076 / 118 (110.81x)` |
| [Unsharpen](https://docs.thefeeltra.in/filters/unsharpen/ "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `42199 / 1663   (25.38x)` | `26512 / 817  (32.45x)` |

#### Functions

| vsfeel | vs-jetpack 3.0.0 | u16 | f32 |
|---|---|---:|---:|
| [feel_aa](https://docs.thefeeltra.in/functions/feel_aa/ "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | ` 434 / 38  (11.46x)` | ` 303 / 28  (10.93x)` |
| [feel_clamp](https://docs.thefeeltra.in/functions/feel_clamp/ "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)") | <span title="vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)">mc_clamp</span> | `2169 / 268  (8.10x)` | `1886 / 146 (12.93x)` |
| [feel_degrain](https://docs.thefeeltra.in/functions/feel_degrain/ "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | ` 396 / 70   (5.63x)` | ` 356 / 34  (10.61x)` |

#### ArtCNN

[ArtCNN](https://github.com/Artoriuz/ArtCNN) is a set of neural networks by Artoriuz that double the size of anime, or repair chroma and JPEG damage.

[Model](https://docs.thefeeltra.in/filters/model/) runs them on NVIDIA and AMD GPUs, exactly like vs-mlrt. The table compares it against TensorRT, and the [Performance](https://docs.thefeeltra.in/performance/) page lists additional GPUs.

| Filter | Reference | f16 | f32 |
|---|---|---:|---:|
| [ArtCNN, R8F64](https://docs.thefeeltra.in/filters/model/ "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R8F64&#x27;))") | <span title="vsscale.ArtCNN.R8F64(backend=vsscale.Backend.TRT_RTX(num_streams=5)).supersample(clip)">trt_rtx5 1.8.2.18</span> | ` 39 / 34  (1.14x)` | ` 39 / 34  (1.14x)` |
| [ArtCNN, R16F96](https://docs.thefeeltra.in/filters/model/ "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_R16F96&#x27;))") | <span title="vsscale.ArtCNN.R16F96(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | `9.3 / 5.6 (1.67x)` | `9.3 / 5.5 (1.67x)` |
| [ArtCNN, C4F32](https://docs.thefeeltra.in/filters/model/ "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F32&#x27;))") | <span title="vsscale.ArtCNN.C4F32(backend=vsscale.Backend.TRT(num_streams=4)).supersample(clip)">trt4 11.5.0.63</span> | `386 / 401 (0.96x)` | `377 / 278 (1.36x)` |
| [ArtCNN, C4F16](https://docs.thefeeltra.in/filters/model/ "core.vsfeel.Model(clip, vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_C4F16&#x27;))") | <span title="vsscale.ArtCNN.C4F16(backend=vsscale.Backend.TRT(num_streams=12)).supersample(clip)">trt12 11.5.0.63</span> | `740 / 753 (0.98x)` | `444 / 326 (1.36x)` |

The columns show the input format. vsfeel and the references always compute in fp16. ArtCNN ran on machines with a Ryzen 5 9600X (`R8F64`, `C4F32`) and a Core Ultra 7 265 (`R16F96`, `C4F16`).

## License

vapoursynth-feel is free software under the [GPL](LICENSE), version 3. Many filters contain code from other projects. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists them with their authors and licenses.
