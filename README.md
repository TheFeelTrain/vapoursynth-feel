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

Measured with 1080p input. Other GPUs are on the [benchmark page](https://thefeeltrain.github.io/vapoursynth-feel/benchmarks/).

#### Filters

| Filter | Reference | u16 | f16 | f32 |
|---|---|---:|---:|---:|
| [Bilateral](https://thefeeltrain.github.io/vapoursynth-feel/filters/bilateral/ "core.vsfeel.Bilateral(clip, fast=1)") | <span title="core.vszip.BilateralDirect(clip)">vszip</span> | ` 6648 / 3960   (1.68x)` | ` 6766 / 3958    (1.71x)` | ` 6715 / 3927   (1.71x)` |
| [BM3D](https://thefeeltrain.github.io/vapoursynth-feel/filters/bm3d/ "core.vsfeel.BM3D(clip, sigma=0.7, radius=2)") | <span title="core.vszip.BM3D(clip, sigma=0.7, radius=2)">vszip</span> | ` 1862 / ---           ` | ` 1902 / ---            ` | ` 1844 / 1469   (1.25x)` |
| [Deband](https://thefeeltrain.github.io/vapoursynth-feel/filters/deband/ "core.vsfeel.Deband(clip, iterations=4, grain=0.0)") | <span title="core.vszip.DebandPlacebo(clip, iterations=4, grain=0.0)">vszip</span> | `13144 / 9359   (1.40x)` | `12874 / 9684    (1.33x)` | ` 9574 / 4492   (2.13x)` |
| [DFTTest](https://thefeeltrain.github.io/vapoursynth-feel/filters/dfttest/ "core.vsfeel.DFTTest(clip)") | <span title="core.vszip.DFTTest(clip)">vszip</span> | ` 6120 / 3415   (1.79x)` | ` 6206 / ---            ` | ` 5404 / 3326   (1.62x)` |
| [EEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/eedi3/ "core.vsfeel.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)") | <span title="core.vszip.EEDI3(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, vthresh1=24.0, mclip=mclip)">vszip</span> | ` 8975 / 1736   (5.17x)` | ` 7334 / 1301    (5.64x)` | ` 7178 / 1599   (4.49x)` |
| [GaussBlur](https://thefeeltrain.github.io/vapoursynth-feel/filters/gaussblur/ "core.vsfeel.GaussBlur(clip, sigma=3.0)") | <span title="core.vszip.GaussBlur(clip, sigma=3.0)">vszip</span> | `45332 / 30766  (1.47x)` | `47470 / 30050   (1.58x)` | `37891 / 30032  (1.26x)` |
| [Hysteresis](https://thefeeltrain.github.io/vapoursynth-feel/filters/hysteresis/ "core.vsfeel.Hysteresis(ref, clip)") | <span title="core.hysteresis.Hysteresis(ref, clip)">hysteresis*</span> | `30851 / 1746  (17.67x)` | `29766 / ---            ` | `25583 / 1199  (21.34x)` |
| [NLMeans](https://thefeeltrain.github.io/vapoursynth-feel/filters/nlmeans/ "core.vsfeel.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)") | <span title="core.vszip.NLMeans(clip, d=2, h=0.2, channels=&#x27;UV&#x27;)">vszip</span> | ` 3084 / 937    (3.29x)` | ` 3283 / 949     (3.46x)` | ` 2692 / 888    (3.03x)` |
| [NNEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/nnedi3/ "core.vsfeel.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)") | <span title="core.vszip.NNEDI3(clip, field=3, nsize=0, nns=4, qual=2, pscrn=4)">vszip</span> | ` 7868 / 6672   (1.18x)` | ` 6462 / 5388    (1.20x)` | ` 6363 / 5309   (1.20x)` |
| [Repair](https://thefeeltrain.github.io/vapoursynth-feel/filters/repair/ "core.vsfeel.Repair(clip, ref, mode=3)") | <span title="core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*</span> | `25755 / 3712   (6.94x)` | `26703 / 57    (470.95x)` | `27102 / 917   (29.54x)` |
| [WNNM](https://thefeeltrain.github.io/vapoursynth-feel/filters/wnnm/ "core.vsfeel.WNNM(clip, sigma=[0, 3, 3], radius=1)") | <span title="core.nss_vk.WNNM(clip, sigma=[0, 3, 3], radius=1)">nss_vk</span> | ` 4289 / ---           ` | ` 4263 / ---            ` | ` 4357 / 1573   (2.77x)` |

<sub>Output of `tools/benchmark.py --readme` with 16 frames in flight (8 for Repair). Frames stay in VRAM, or in RAM for the references with a *, which run on the CPU. Bilateral runs with `fast=1`, the counterpart of vszip's. Hover names for parameters. Measured on NVIDIA GeForce RTX 5070 Ti, driver 620.73.04, Intel Core Ultra 7 265KF (18 of 20 threads).</sub>

#### vs-jetpack replacements

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [AWarpSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/awarpsharp/ "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | `15988 / 578   (27.64x)` | `17267 / 325  (53.06x)` |
| [BasedAA](https://thefeeltrain.github.io/vapoursynth-feel/filters/basedaa/ "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))">based_aa</span> | `  586 / 19    (30.50x)` | `  445 / 16   (27.79x)` |
| [ContraSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/contrasharp/ "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | `23263 / 199  (117.02x)` | `24893 / 98  (255.31x)` |
| [DebandDetailMask](https://thefeeltrain.github.io/vapoursynth-feel/filters/debanddetailmask/ "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | ` 8872 / 138   (64.20x)` | ` 8522 / 70  (122.44x)` |
| [DeblockQED](https://thefeeltrain.github.io/vapoursynth-feel/filters/deblockqed/ "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | `24083 / 363   (66.40x)` | `18862 / 175 (107.97x)` |
| [DehaloAlpha](https://thefeeltrain.github.io/vapoursynth-feel/filters/dehaloalpha/ "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | `13475 / 205   (65.83x)` | `10036 / 113  (89.13x)` |
| [EdgeCleaner](https://thefeeltrain.github.io/vapoursynth-feel/filters/edgecleaner/ "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | `27560 / 434   (63.44x)` | `27699 / 199 (139.33x)` |
| [FineDehalo](https://thefeeltrain.github.io/vapoursynth-feel/filters/finedehalo/ "core.vsfeel.FineDehalo(clip)") | <span title="vsdehalo.fine_dehalo(clip)">fine_dehalo</span> | `12225 / 134   (91.23x)` | `12492 / 62  (201.80x)` |
| [FineSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/finesharp/ "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | `21136 / 262   (80.76x)` | `23706 / 130 (182.08x)` |
| [Grainer](https://thefeeltrain.github.io/vapoursynth-feel/filters/grainer/ "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | `31965 / 826   (38.68x)` | `26179 / 400  (65.48x)` |
| [HQDering](https://thefeeltrain.github.io/vapoursynth-feel/filters/hqdering/ "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | `13914 / 207   (67.35x)` | `13076 / 97  (135.22x)` |
| [Unsharpen](https://thefeeltrain.github.io/vapoursynth-feel/filters/unsharpen/ "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | `42199 / 1342  (31.44x)` | `26512 / 675  (39.29x)` |

<sub>Output of `tools/benchmark_chains.py` with 16 frames in flight (24 for DebandDetailMask). Frames stay in VRAM for vsfeel and in RAM for vs-jetpack, which runs on the CPU except for based_aa's NNEDI3. In an otherwise CPU script, copying every frame to the GPU and back caps throughput at about 1,800 fps for 1080p 16-bit video. Hover names for parameters. Measured on NVIDIA GeForce RTX 5070 Ti, driver 620.73.04, Intel Core Ultra 7 265KF (18 of 20 threads).</sub>

#### Functions

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [feel_aa](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_aa/ "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | `434 / 20 (21.72x)` | `303 / 17 (17.91x)` |
| [feel_degrain](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_degrain/ "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | `396 / 44  (9.05x)` | `356 / 22 (16.13x)` |

<sub>Output of `tools/benchmark_chains.py` with 16 frames in flight. Frames stay in VRAM for vsfeel and in RAM for vs-jetpack, which runs on the CPU. In an otherwise CPU script, copying every frame to the GPU and back caps throughput at about 1,800 fps for 1080p 16-bit video. Hover names for parameters. Measured on NVIDIA GeForce RTX 5070 Ti, driver 620.73.04, Intel Core Ultra 7 265KF (18 of 20 threads).</sub>

## License

vapoursynth-feel is free software under the [GPL](LICENSE), version 3. Many filters contain code from other projects. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists them with their authors and licenses.
