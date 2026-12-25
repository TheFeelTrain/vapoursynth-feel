# vapoursynth-feel

GPU-accelerated filters in Vulkan for VapourSynth.

Requires VapourSynth R80+ and a Vulkan 1.4-capable GPU.

Filter descriptions, parameters, and examples are in the [documentation](https://thefeeltrain.github.io/vapoursynth-feel/).

```bash
# Filters only
pip install vapoursynth-feel

# With the Python functions (installs vs-jetpack)
pip install vapoursynth-feel[jetpack]
```

## Performance

Frames per second at 1080p on an RTX 5070 Ti, as vsfeel / reference. Hover over a name for its settings.

vs-jetpack and the references with a * run on the CPU, except for `based_aa`'s NNEDI3. Their numbers are all from an Intel Core Ultra 9 285K. More GPUs are in the [docs](https://thefeeltrain.github.io/vapoursynth-feel/performance/).

#### Filters

| Filter | Reference | u16 | f16 | f32 |
|---|---|---:|---:|---:|
| [Bilateral](https://thefeeltrain.github.io/vapoursynth-feel/filters/bilateral/ "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 6648 / 3960   (1.68x)` | ` 6766 / 3958    (1.71x)` | ` 6715 / 3927   (1.71x)` |
| [BM3D](https://thefeeltrain.github.io/vapoursynth-feel/filters/bm3d/ "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1862 / ---    (0.00x)` | ` 1902 / ---     (0.00x)` | ` 1844 / 1469   (1.25x)` |
| [DCTFilter](https://thefeeltrain.github.io/vapoursynth-feel/filters/dctfilter/ "core.vsfeel.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])") | <span title="core.dctf.DCTFilter(clip, factors=[1, 1, 0, 0, 0, 0, 0, 0])">dctf</span> | `54411 / 50728  (1.07x)` | `54460 / 52731   (1.03x)` | `37504 / 38455  (0.98x)` |
| [Deband](https://thefeeltrain.github.io/vapoursynth-feel/filters/deband/ "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `13999 / 9370   (1.49x)` | `13955 / 9677    (1.44x)` | `12445 / 4494   (2.77x)` |
| [Deblock](https://thefeeltrain.github.io/vapoursynth-feel/filters/deblock/ "core.vsfeel.Deblock(clip)") | <span title="core.deblock.Deblock(clip)">deblock</span> | `45190 / 36427  (1.24x)` | `45428 / 36324   (1.25x)` | `34237 / 30053  (1.14x)` |
| [DFTTest](https://thefeeltrain.github.io/vapoursynth-feel/filters/dfttest/ "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 6120 / 3415   (1.79x)` | ` 6206 / ---     (0.00x)` | ` 5404 / 3326   (1.62x)` |
| [EEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/eedi3/ "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 8975 / 1736   (5.17x)` | ` 7334 / 1301    (5.64x)` | ` 7178 / 1599   (4.49x)` |
| [GaussBlur](https://thefeeltrain.github.io/vapoursynth-feel/filters/gaussblur/ "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `45332 / 30766  (1.47x)` | `47470 / 30050   (1.58x)` | `37891 / 30032  (1.26x)` |
| [Hysteresis](https://thefeeltrain.github.io/vapoursynth-feel/filters/hysteresis/ "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `30851 / 2136  (14.44x)` | `29766 / ---     (0.00x)` | `25583 / 1518  (16.85x)` |
| [NLMeans](https://thefeeltrain.github.io/vapoursynth-feel/filters/nlmeans/ "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 3084 / 937    (3.29x)` | ` 3283 / 949     (3.46x)` | ` 2692 / 888    (3.03x)` |
| [NNEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/nnedi3/ "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 7868 / 6672   (1.18x)` | ` 6462 / 5388    (1.20x)` | ` 6363 / 5309   (1.20x)` |
| [Repair](https://thefeeltrain.github.io/vapoursynth-feel/filters/repair/ "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `25755 / 4361   (5.91x)` | `26703 / 93    (286.82x)` | `27102 / 1311  (20.67x)` |
| [WNNM](https://thefeeltrain.github.io/vapoursynth-feel/filters/wnnm/ "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 4289 / ---    (0.00x)` | ` 4263 / ---     (0.00x)` | ` 4357 / 1573   (2.77x)` |

#### vs-jetpack equivalents

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [AWarpSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/awarpsharp/ "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `15988 / 728    (21.95x)` | `17267 / 410  (42.10x)` |
| [BasedAA](https://thefeeltrain.github.io/vapoursynth-feel/filters/basedaa/ "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  586 / 36     (16.31x)` | `  445 / 24   (18.30x)` |
| [ContraSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/contrasharp/ "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `23263 / 249    (93.50x)` | `24893 / 123 (203.04x)` |
| [DebandDetailMask](https://thefeeltrain.github.io/vapoursynth-feel/filters/debanddetailmask/ "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 8872 / 178    (49.79x)` | ` 8522 / 86   (98.98x)` |
| [DeblockQED](https://thefeeltrain.github.io/vapoursynth-feel/filters/deblockqed/ "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `24083 / 444    (54.29x)` | `18862 / 213  (88.72x)` |
| [DehaloAlpha](https://thefeeltrain.github.io/vapoursynth-feel/filters/dehaloalpha/ "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `13475 / 252    (53.39x)` | `10036 / 138  (72.88x)` |
| [EdgeCleaner](https://thefeeltrain.github.io/vapoursynth-feel/filters/edgecleaner/ "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `27560 / 546    (50.44x)` | `27699 / 245 (112.87x)` |
| [FineDehalo](https://thefeeltrain.github.io/vapoursynth-feel/filters/finedehalo/ "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `12225 / 170    (72.08x)` | `12492 / 76  (163.72x)` |
| [FineSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/finesharp/ "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `21136 / 328    (64.42x)` | `23706 / 162 (146.52x)` |
| [Grainer, gauss](https://thefeeltrain.github.io/vapoursynth-feel/filters/grainer/ "core.vsfeel.Grainer(clip, 2, type=&quot;gauss&quot;)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `31882 / 1030   (30.94x)` | `26080 / 489  (53.38x)` |
| [Grainer, fbm_simplex](https://thefeeltrain.github.io/vapoursynth-feel/filters/grainer/ "core.vsfeel.Grainer(clip, 8, type=&quot;fbm_simplex&quot;)") | <span title="vsdeband.Grainer.FBM_SIMPLEX(clip, 8)">Grainer.FBM_SIMPLEX</span> | ` 8028 / 42    (193.45x)` | ` 8273 / 42  (195.57x)` |
| [Grainer, poisson](https://thefeeltrain.github.io/vapoursynth-feel/filters/grainer/ "core.vsfeel.Grainer(clip, 60, type=&quot;poisson&quot;)") | <span title="vsdeband.Grainer.POISSON(clip, 60)">Grainer.POISSON</span> | `29622 / 9    (3366.08x)` | `26370 / ---   (0.00x)` |
| [HQDering](https://thefeeltrain.github.io/vapoursynth-feel/filters/hqdering/ "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `13914 / 260    (53.62x)` | `13076 / 118 (110.81x)` |
| [Unsharpen](https://thefeeltrain.github.io/vapoursynth-feel/filters/unsharpen/ "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `42199 / 1663   (25.38x)` | `26512 / 817  (32.45x)` |

#### Functions

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [feel_aa](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_aa/ "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `434 / 38 (11.46x)` | `303 / 28 (10.93x)` |
| [feel_degrain](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_degrain/ "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `396 / 70  (5.63x)` | `356 / 34 (10.61x)` |

## License

vapoursynth-feel is free software under the [GPL](LICENSE), version 3. Many filters contain code from other projects. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists them with their authors and licenses.
