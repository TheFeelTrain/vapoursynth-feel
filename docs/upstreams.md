# Upstream Versions

Everything in vsfeel is built to be a drop-in Vulkan/GPU counterpart to existing VapourSynth filters and functions. The table below shows which upstream project and version each filter is modeled after. If you run into any unexpected behaviors or outputs, double check [Known differences](upstreams.md#known-differences) first.

Full attribution is found in [THIRD-PARTY-LICENSES](https://github.com/TheFeelTrain/vapoursynth-feel/blob/main/THIRD-PARTY-LICENSES).

| Filter | Matches |
|---|---|
| [AddNoise](filters/addnoise.md) | [vs-noise](https://github.com/wwww-wwww/vs-noise) 1.3 |
| [Analyse](filters/analyse.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [AnalyseMany](filters/analysemany.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [AWarp](filters/awarp.md) | [VapourSynth-AWarp](https://github.com/HolyWu/VapourSynth-AWarp) 3.1 |
| [AWarpSharp](filters/awarpsharp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [BasedAA](filters/basedaa.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Bilateral](filters/bilateral.md) | [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) 25.0.0 |
| [BM3D](filters/bm3d.md) | [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) 12.0, [VapourSynth-bm3dvk2](https://github.com/HolyWu/VapourSynth-bm3dvk2) 4.0 |
| [Box](filters/box.md) | [vapoursynth-resize2](https://github.com/Jaded-Encoding-Thaumaturgy/vapoursynth-resize2) 0.5.1 |
| [Compensate](filters/compensate.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [ContraDehalo](filters/contradehalo.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [ContraSharp](filters/contrasharp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [DCTFilter](filters/dctfilter.md) | [VapourSynth-DCTFilter](https://github.com/HolyWu/VapourSynth-DCTFilter) 4.0 |
| [Deband](filters/deband.md) | [libplacebo](https://github.com/haasn/libplacebo) 7.387.0, [vs-placebo](https://github.com/Lypheo/vs-placebo) 2.0.4 |
| [DebandDetailMask](filters/debanddetailmask.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Deblock](filters/deblock.md) | [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) 10.0 |
| [DeblockQED](filters/deblockqed.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Degrain](filters/degrain.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [DehaloAlpha](filters/dehaloalpha.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [DFTTest](filters/dfttest.md) | [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) 25.0.0 |
| [EdgeCleaner](filters/edgecleaner.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [EEDI3](filters/eedi3.md) | [VapourSynth-eedi3vk2](https://github.com/HolyWu/VapourSynth-eedi3vk2) 1.0 |
| [EEDI3AA](filters/eedi3aa.md) | [VapourSynth-eedi3vk2](https://github.com/HolyWu/VapourSynth-eedi3vk2) 1.0, [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [feel_aa](functions/feel_aa.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [feel_clamp](functions/feel_clamp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [feel_degrain](functions/feel_degrain.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [FineDehalo](filters/finedehalo.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [FineSharp](filters/finesharp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [GaussBlur](filters/gaussblur.md) | [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) 25.0.0 |
| [Grainer](filters/grainer.md) | [libplacebo](https://github.com/haasn/libplacebo) 7.387.0, [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [HQDering](filters/hqdering.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Hysteresis](filters/hysteresis.md) | [vapoursynth-hysteresis](https://github.com/sgt0/vapoursynth-hysteresis) 1.3.0 |
| [Median](filters/median.md) | [zsmooth](https://github.com/adworacz/zsmooth) 0.20.0 |
| [Model](filters/model.md) | [ArtCNN](https://github.com/Artoriuz/ArtCNN) 1.6.2 |
| [NLMeans](filters/nlmeans.md) | [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) 25.0.0 |
| [NNEDI3](filters/nnedi3.md) | [VapourSynth-nnedi3vk](https://github.com/HolyWu/VapourSynth-nnedi3vk) 1.0 |
| [OcclusionMask](filters/motionmasks.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [prefilter_to_full_range](functions/prefilter_to_full_range.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Recalculate](filters/recalculate.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [RemoveGrain](filters/removegrain.md) | [zsmooth](https://github.com/adworacz/zsmooth) 0.20.0 |
| [Repair](filters/repair.md) | [zsmooth](https://github.com/adworacz/zsmooth) 0.20.0, [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [Retinex](filters/retinex.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [SADMask](filters/motionmasks.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [SCDetection](filters/scdetection.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [Super](filters/super.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [Unsharpen](filters/unsharpen.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) 3.0.0 |
| [VectorLengthMask](filters/motionmasks.md) | [mvutensils](https://github.com/myrsloik/mvutensils) 11 |
| [WNNM](filters/wnnm.md) | [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) 25.0.0 |

## Known differences

These upstream changes are not currently in vsfeel. The "Release" column is the first upstream release with each change. The column is empty if a change is only in the upstream git repo and not a stable release. Updated 2026-12-29.

| Filter | Upstream change | Release | Difference |
|---|---|---|---|
| [BM3D](filters/bm3d.md) | [VapourSynth-bm3dvk2](https://github.com/HolyWu/VapourSynth-bm3dvk2) [`7a5d3b5`](https://github.com/HolyWu/VapourSynth-bm3dvk2/commit/7a5d3b5e99044a5910bd160f92c848aede81d45e) | r4 | bm3dvk2 averages luma down to the size of subsampled chroma, matches blocks on that, and filters the chroma with these groups. BM3D here matches each subsampled chroma plane separately, and `chroma=1` needs a 4:4:4 clip. |
| [ContraDehalo](filters/contradehalo.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`a6619dc`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/a6619dcf2ee507fe798a90de001a8b2e33f1b83c) |  | `contrasharpening_dehalo` no longer has `alpha`, and `level` defaults to 3.5. ContraDehalo still multiplies `level` by `alpha`, and the defaults give 3.486. |
| [ContraSharp](filters/contrasharp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`284f738`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/284f73805c1decfa57293e110bcd50cf94f10397) |  | When the sharpening change and the limit have the same size with opposite signs, `contrasharpening` now uses the limit. ContraSharp still uses the sharpening change. |
| [Deband](filters/deband.md), [Grainer](filters/grainer.md) | [libplacebo](https://github.com/haasn/libplacebo) [`debb22e`](https://github.com/haasn/libplacebo/commit/debb22e78b0279093bd9a5d405dbb840cac90abb) | v7.387.0 | libplacebo now makes random numbers from the 24 high bits and keeps them below 1. Deband and the `placebo` type of Grainer here scale all 32 bits, so the numbers differ by less than one part in ten million and can round up to 1. |
| [DeblockQED](filters/deblockqed.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`4becec0`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/4becec082c1c1990ac4d476bd26df5b1defe8b82) |  | `deblock_qed` no longer multiplies the difference between the clip and the strongly deblocked clip by 1.01. DeblockQED still does. |
| [DehaloAlpha](filters/dehaloalpha.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`3d9f8bf`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/3d9f8bf06c3e80741fd8caaa554b1f29da8620af) |  | `dehalo_alpha` no longer checks for interlaced clips. DehaloAlpha still returns an error for interlaced frames. |
| [feel_aa](functions/feel_aa.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`2b1feb2`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/2b1feb2fc9daeda649b83353839b2d5053ee5c2b) |  | `based_aa` rounds its working size to even numbers. `feel_aa` only rounds to whole numbers, so some sizes with a fractional `rfactor` come out odd. |
| [feel_clamp](functions/feel_clamp.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`3b8e82e`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/3b8e82e873661f88d001d5dfe292c11d61f341d5) |  | `mc_clamp` takes `thscd1` and `thscd2` instead of `thscd`. `feel_clamp` keeps `thscd`. |
| [feel_degrain](functions/feel_degrain.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`3b8e82e`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/3b8e82e873661f88d001d5dfe292c11d61f341d5) |  | `mc_degrain` takes `overlap` in pixels instead of `overlap_div`, and `thscd1` and `thscd2` instead of `thscd`. Its defaults are an overlap of 8 pixels at every block size and padding equal to the block size. `feel_degrain` keeps the old arguments, an overlap of half a block, and padding of 16. vs-jetpack presets put `pel` and `pad` in `super_args` and `chroma` in `analyze_args` and `recalculate_args`. `feel_degrain` ignores them there and reads all three at the top level. |
| [FineDehalo](filters/finedehalo.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`3d9f8bf`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/3d9f8bf06c3e80741fd8caaa554b1f29da8620af) |  | `fine_dehalo` no longer checks for interlaced clips. FineDehalo still returns an error for interlaced frames. |
| [HQDering](filters/hqdering.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`a6619dc`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/a6619dcf2ee507fe798a90de001a8b2e33f1b83c) |  | `contrasharpening_dehalo` no longer multiplies the strength by 2.49, so the `contra` of `hq_dering` sharpens less. HQDering still multiplies `contra` by 2.49. |
| [Model](filters/model.md) | [ArtCNN](https://github.com/Artoriuz/ArtCNN) [`4ce0df6`](https://github.com/Artoriuz/ArtCNN/commit/4ce0df6397e5e1760b6bf2c9ef713b30426f4651) |  | ArtCNN added experimental networks with 128 channels, `ArtCNN_R16F128` and its variants. Model does not support them. |
| [prefilter_to_full_range](functions/prefilter_to_full_range.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`5e30962`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/5e30962dd85ee341d8a8395fe4e5e94e36b3ef26) |  | vs-jetpack now limits chroma in float clips to the range -0.5 to 0.5. `prefilter_to_full_range` here leaves it unchanged. |
