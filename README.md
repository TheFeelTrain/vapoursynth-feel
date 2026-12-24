# vapoursynth-feel

GPU-accelerated filters in Vulkan for VapourSynth.

VapourSynth R80+ and a Vulkan 1.4 capable GPU are required.

What each filter does and all its parameters are in the [documentation](https://thefeeltrain.github.io/vapoursynth-feel/).

```bash
# Filters only
pip install vapoursynth-feel

# With what the Python functions need
pip install vapoursynth-feel[jetpack]
```

## Performance

Measured on a Ryzen 9 7950X + RX 7900 XTX system with 1080p input.

#### Filters

| Filter | Reference | u16                   | f16                    | f32                    |
|---|---|----------------------:|-----------------------:|-----------------------:|
| [Bilateral](https://thefeeltrain.github.io/vapoursynth-feel/filters/bilateral/) | vszipcl   | `2626 / 740  (3.55x)` | `2642 / 754   (3.50x)` | `2616 / 473   (5.53x)` |
| [BM3D](https://thefeeltrain.github.io/vapoursynth-feel/filters/bm3d/) | bm3dvk2   | `1338 / ---  (0.00x)` | `1350 / 1145  (1.18x)` | `1338 / 1122  (1.19x)` |
| [Deband](https://thefeeltrain.github.io/vapoursynth-feel/filters/deband/) | vszipcl   | `4006 / 1938 (2.07x)` | `3960 / 1898  (2.09x)` | `1975 / 989   (2.00x)` |
| [DFTTest](https://thefeeltrain.github.io/vapoursynth-feel/filters/dfttest/) | vszipcl   | `2011 / 854  (2.36x)` | `2019 / ---   (0.00x)` | `1876 / 514   (3.65x)` |
| [EEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/eedi3/) | eedi3vk2  | `2223 / 339  (6.56x)` | `2182 / 236   (9.25x)` | `2140 / 323   (6.62x)` |
| [GaussBlur](https://thefeeltrain.github.io/vapoursynth-feel/filters/gaussblur/) | vszipcl   | `2368 / 896  (2.64x)` | `2369 / 878   (2.70x)` | `1967 / 666   (2.95x)` |
| [Hysteresis](https://thefeeltrain.github.io/vapoursynth-feel/filters/hysteresis/) | hysteresis* | TODO | TODO | TODO |
| [NLMeans](https://thefeeltrain.github.io/vapoursynth-feel/filters/nlmeans/) | knlmvk    | `1197 / 570  (2.10x)` | `1236 / 570   (2.17x)` | `1076 / 561   (1.92x)` |
| [NNEDI3](https://thefeeltrain.github.io/vapoursynth-feel/filters/nnedi3/) | nnedi3vk  | `4666 / 2218 (2.10x)` | `4862 / 2269  (2.14x)` | `3967 / 1207  (3.29x)` |
| [Repair](https://thefeeltrain.github.io/vapoursynth-feel/filters/repair/) | zsmooth*  | `4027 / 1387 (2.90x)` | `3869 / 131  (29.47x)` | `1924 / 664   (2.90x)` |
| [WNNM](https://thefeeltrain.github.io/vapoursynth-feel/filters/wnnm/) | nss_vk    | `1213 / ---  (0.00x)` | `1216 / ---   (0.00x)` | `1180 / 98   (12.08x)` |

<sub>Output of `tools/benchmark.py --format <u16|f16|f32> --download`. zsmooth runs on CPU.</sub>

#### vs-jetpack replacements

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [AWarpSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/awarpsharp/ "core.vsfeel.AWarpSharp(clip)") | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | TODO | TODO |
| [BasedAA](https://thefeeltrain.github.io/vapoursynth-feel/filters/basedaa/ "core.vsfeel.BasedAA(clip)") | <span title="vsaa.based_aa(clip, supersampler=NNEDI3)">based_aa</span> | TODO | TODO |
| [ContraSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/contrasharp/ "core.vsfeel.ContraSharp(denoised, clip, fine=True)") | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | TODO | TODO |
| [DebandDetailMask](https://thefeeltrain.github.io/vapoursynth-feel/filters/debanddetailmask/ "core.vsfeel.DebandDetailMask(clip)") | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | TODO | TODO |
| [DeblockQED](https://thefeeltrain.github.io/vapoursynth-feel/filters/deblockqed/ "core.vsfeel.DeblockQED(clip)") | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | TODO | TODO |
| [DehaloAlpha](https://thefeeltrain.github.io/vapoursynth-feel/filters/dehaloalpha/ "core.vsfeel.DehaloAlpha(clip)") | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | TODO | TODO |
| [EdgeCleaner](https://thefeeltrain.github.io/vapoursynth-feel/filters/edgecleaner/ "core.vsfeel.EdgeCleaner(clip)") | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | TODO | TODO |
| [FineDehalo](https://thefeeltrain.github.io/vapoursynth-feel/filters/finedehalo/ "core.vsfeel.FineDehalo(clip, pre_ss=2)") | <span title="vsdehalo.fine_dehalo(clip, pre_ss=2)">fine_dehalo</span> | TODO | TODO |
| [FineSharp](https://thefeeltrain.github.io/vapoursynth-feel/filters/finesharp/ "core.vsfeel.FineSharp(clip)") | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | TODO | TODO |
| [Grainer](https://thefeeltrain.github.io/vapoursynth-feel/filters/grainer/ "core.vsfeel.Grainer(clip, 2)") | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | TODO | TODO |
| [HQDering](https://thefeeltrain.github.io/vapoursynth-feel/filters/hqdering/ "core.vsfeel.HQDering(clip)") | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | TODO | TODO |
| [Unsharpen](https://thefeeltrain.github.io/vapoursynth-feel/filters/unsharpen/ "core.vsfeel.Unsharpen(clip)") | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | TODO | TODO |

<sub>Output of `tools/benchmark_chains.py`, 16 frames in flight (DebandDetailMask 24). Frames stay where each version works: in video memory for vsfeel, in RAM for vs-jetpack, which runs on the CPU. In a script that otherwise runs on the CPU, copying every frame to the GPU and back limits any of them to about TODO fps at 1080p in 16 bit. Hover names for parameters.</sub>

#### Functions

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| [feel_aa](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_aa/ "vsfeel.feel_aa(clip, supersampler=Point)") | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | TODO | TODO |
| [feel_degrain](https://thefeeltrain.github.io/vapoursynth-feel/functions/feel_degrain/ "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)") | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | TODO | TODO |

<sub>Output of `tools/benchmark_chains.py`, 16 frames in flight. Frames stay where each version works: in video memory for vsfeel, in RAM for vs-jetpack, which runs on the CPU. In a script that otherwise runs on the CPU, copying every frame to the GPU and back limits any of them to about TODO fps at 1080p in 16 bit. Hover names for parameters.</sub>

## License

vapoursynth-feel is free software under the [GPL](LICENSE), version 3. Many filters contain code from other projects. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists them with their authors and licenses.
