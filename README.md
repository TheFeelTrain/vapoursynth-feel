# vapoursynth-feel

GPU-accelerated filters in Vulkan for VapourSynth.

VapourSynth R80+ and a Vulkan 1.4 capable GPU are required.

```bash
# Filters only
pip install vapoursynth-feel

# Optional dependencies for the vs-jetpack Python functions below
pip install vapoursynth-feel[jetpack]
```

## Performance

Measured on a Ryzen 9 7950X + RX 7900 XTX system with 1080p input.

#### Filters

| Filter     | Reference | u16                   | f16                    | f32                    |
|------------|-----------|----------------------:|-----------------------:|-----------------------:|
| Bilateral  | vszipcl   | `2626 / 740  (3.55x)` | `2642 / 754   (3.50x)` | `2616 / 473   (5.53x)` |
| BM3D       | bm3dvk2   | `1338 / ---  (0.00x)` | `1350 / 1145  (1.18x)` | `1338 / 1122  (1.19x)` |
| Deband     | vszipcl   | `4006 / 1938 (2.07x)` | `3960 / 1898  (2.09x)` | `1975 / 989   (2.00x)` |
| DFTTest    | vszipcl   | `2011 / 854  (2.36x)` | `2019 / ---   (0.00x)` | `1876 / 514   (3.65x)` |
| EEDI3      | eedi3vk2  | `2223 / 339  (6.56x)` | `2182 / 236   (9.25x)` | `2140 / 323   (6.62x)` |
| GaussBlur  | vszipcl   | `2368 / 896  (2.64x)` | `2369 / 878   (2.70x)` | `1967 / 666   (2.95x)` |
| Hysteresis | hysteresis* | TODO | TODO | TODO |
| NLMeans    | knlmvk    | `1197 / 570  (2.10x)` | `1236 / 570   (2.17x)` | `1076 / 561   (1.92x)` |
| NNEDI3     | nnedi3vk  | `4666 / 2218 (2.10x)` | `4862 / 2269  (2.14x)` | `3967 / 1207  (3.29x)` |
| Repair     | zsmooth*  | `4027 / 1387 (2.90x)` | `3869 / 131  (29.47x)` | `1924 / 664   (2.90x)` |
| WNNM       | nss_vk    | `1213 / ---  (0.00x)` | `1216 / ---   (0.00x)` | `1180 / 98   (12.08x)` |

<sub>Output of `tools/benchmark.py --format <u16|f16|f32> --download`. zsmooth runs on CPU.</sub>

#### vs-jetpack replacements

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| <span title="core.vsfeel.AWarpSharp(clip)">AWarpSharp</span> | <span title="vsrgtools.awarpsharp(clip)">awarpsharp</span> | TODO | TODO |
| <span title="core.vsfeel.BasedAA(clip)">BasedAA</span> | <span title="vsaa.based_aa(clip, supersampler=NNEDI3)">based_aa</span> | TODO | TODO |
| <span title="core.vsfeel.ContraSharp(denoised, clip, fine=True)">ContraSharp</span> | <span title="vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)">contrasharpening</span> | TODO | TODO |
| <span title="core.vsfeel.DebandDetailMask(clip)">DebandDetailMask</span> | <span title="vsdeband.deband_detail_mask(clip)">deband_detail_mask</span> | TODO | TODO |
| <span title="core.vsfeel.DeblockQED(clip)">DeblockQED</span> | <span title="vsdenoise.deblock_qed(clip)">deblock_qed</span> | TODO | TODO |
| <span title="core.vsfeel.DehaloAlpha(clip)">DehaloAlpha</span> | <span title="vsdehalo.dehalo_alpha(clip)">dehalo_alpha</span> | TODO | TODO |
| <span title="core.vsfeel.EdgeCleaner(clip)">EdgeCleaner</span> | <span title="vsdehalo.edge_cleaner(clip)">edge_cleaner</span> | TODO | TODO |
| <span title="core.vsfeel.FineDehalo(clip, pre_ss=2)">FineDehalo</span> | <span title="vsdehalo.fine_dehalo(clip, pre_ss=2)">fine_dehalo</span> | TODO | TODO |
| <span title="core.vsfeel.FineSharp(clip)">FineSharp</span> | <span title="vsrgtools.fine_sharp(clip)">fine_sharp</span> | TODO | TODO |
| <span title="core.vsfeel.Grainer(clip, 2)">Grainer</span> | <span title="vsdeband.Grainer.GAUSS(clip, 2)">Grainer.GAUSS</span> | TODO | TODO |
| <span title="core.vsfeel.HQDering(clip)">HQDering</span> | <span title="vsdehalo.hq_dering(clip)">hq_dering</span> | TODO | TODO |
| <span title="core.vsfeel.Unsharpen(clip)">Unsharpen</span> | <span title="vsrgtools.unsharpen(clip)">unsharpen</span> | TODO | TODO |

<sub>Output of `tools/benchmark_chains.py`, 16 frames in flight (DebandDetailMask 24). Frames stay where each version works: in video memory for vsfeel, in RAM for vs-jetpack, which runs on the CPU. In a script that otherwise runs on the CPU, copying every frame to the GPU and back limits any of them to about TODO fps at 1080p in 16 bit. Hover names for parameters.</sub>

#### Functions

| vsfeel | vs-jetpack | u16 | f32 |
|---|---|---:|---:|
| <span title="vsfeel.feel_aa(clip, supersampler=Point)">feel_aa</span> | <span title="vsaa.based_aa(clip, supersampler=Point)">based_aa</span> | TODO | TODO |
| <span title="vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)">feel_degrain</span> | <span title="vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)">mc_degrain</span> | TODO | TODO |

<sub>Output of `tools/benchmark_chains.py`, 16 frames in flight. Frames stay where each version works: in video memory for vsfeel, in RAM for vs-jetpack, which runs on the CPU. In a script that otherwise runs on the CPU, copying every frame to the GPU and back limits any of them to about TODO fps at 1080p in 16 bit. Hover names for parameters.</sub>

## Filters

Unless its section says otherwise, a filter takes 16-bit integer, 16-bit float, or 32-bit float clips and rejects any other depth. Convert other clips first, for example 8-bit 4:2:0:

```python
clip = core.resize.Point(clip, format=vs.YUV420P16)
```

### AWarp

Vulkan version of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu, based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater. Original Avisynth version by SEt.

Moves the picture towards the bright parts of a mask. With a blurred edge mask, lines get thinner and sharper without halos, because no pixel gets a brightness that its neighbors don't have. This is the warp in [AWarpSharp](#awarpsharp) and [EdgeCleaner](#edgecleaner).

```python
core.vsfeel.AWarp(clip clip, clip mask[,
    int[]   depth_h=3,              # per-plane, how far to move sideways, -128 to 127; negative values blur instead
    int[]   depth_v=depth_h,        # the same up and down
    int     mask_first_plane,       # 1 = use the brightness of the mask for all planes; default: 1 for YUV, else 0
    int[]   planes])                # planes to process; default: all
```

It takes integer clips with 8 to 16 bits and float clips with 16 or 32. `mask` needs the format, size, and length of `clip`. `clip` may also be four times as wide and high as `mask`, which makes the result more precise: it then has the size of the mask. For subsampled chroma, depths that are left out are smaller by the subsampling. In 4:4:4 every plane uses its own plane of the mask, as in the original.

For integers the result is the same as the original's, floats differ by rounding only.

### AWarpSharp

Vulkan version of `awarpsharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu. Based on [vapoursynth-awarpsharp2](https://github.com/dubhater/vapoursynth-awarpsharp2) by dubhater, original Avisynth version by SEt.

Makes lines thinner and sharper without halos, by moving the picture towards them. It finds the edges, blurs them, and gives them to the warp of [AWarp](#awarp) as the mask, all in one step.

```python
core.vsfeel.AWarpSharp(clip clip[,
    clip    mask,                   # finished edge mask, instead of the one from the filter's own edge detector
    float   thresh=127.5,           # limit for the filter's own mask, 0 to 255; lower sharpens strong edges less; 0 = no limit
    int     blur=3,                 # how many times to blur the mask, 0 to 30
    int[]   depth_h=3,              # per-plane, how far to move sideways, -128 to 127; negative values blur instead
    int[]   depth_v=depth_h,        # the same up and down
    int     mask_first_plane,       # 1 = use the edges of the brightness for all planes; default: 1 for YUV, else 0
    int[]   planes])                # planes to process; default: all
```

Formats and sizes are those of AWarp, also for `mask`. It is blurred like the filter's own, but `thresh` does not limit it. For another blur than the filter's, give it a blurred `mask` and `blur=0`.

In 4:4:4 the chroma stays as it is by default, which `awarpsharp` does as well: there AWarp takes each plane's own mask, and only the brightness has one. `mask_first_plane=0` gives every plane its own edges. Likewise, only the first plane of a given 4:4:4 `mask` is blurred by default.

For integers the result is the same as the original's, floats differ by rounding only. The exception is `blur=1` with 32-bit float, where the original treats the outermost rows and columns differently.

### BasedAA

Vulkan version of `based_aa` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with NNEDI3 as the upscaler.

BasedAA removes [aliasing](https://en.wikipedia.org/wiki/Jaggies), the stair steps on lines and edges. It finds the edges, enlarges the picture to twice its size with [NNEDI3](#nnedi3), redraws the edges along their direction with [EEDI3](#eedi3), and shrinks the picture again. Everything away from the edges stays exactly as it is.

```python
core.vsfeel.BasedAA(clip clip[,
    clip    mask,                   # your own mask of where to work; default: made from the edges in clip
    int     mask_thr=60,            # how strong an edge has to be to be worked on, 0..255
    float   alpha=0.125,            # these four are EEDI3's: how readily it connects similar places,
    float   beta=0.25,              #   how much it avoids changing the picture,
    float   gamma=40,               #   how straight the lines have to be,
    float[] vthresh=[12, 24, 4],    #   and vthresh0 to vthresh2, how soon it gives up on a direction
    int     postfilter=1,           # 0 = keep the full effect instead of limiting it with a bilateral filter
    int     show_mask=0])           # 1 = return the mask of where it works
```

Only the brightness is processed, the colors stay as they are. All values from 0 to 255 mean the same at every bit depth. `mask` needs the size, length, and bit depth of `clip` and can be gray. It is used as it is, without `mask_thr`. Interlaced clips have to be separated into fields first.

The result is the same as `based_aa(clip, supersampler=NNEDI3)`'s within rounding. On the frames I compared, no pixel differed by a full step of 8-bit video. For another upscaler, `pscale`, or a prefilter, use [`vsfeel.feel_aa`](#replacing-vs-jetpack-calls).

### Bilateral

Vulkan version of [VapourSynth-BilateralGPU](https://github.com/WolframRhodium/VapourSynth-BilateralGPU) by WolframRhodium.

A [Bilateral filter](https://en.wikipedia.org/wiki/Bilateral_filter) is a non-linear, edge-preserving and noise-reducing smoothing filter for images. The intensity value at each pixel in an image is replaced by a weighted average of intensity values from nearby pixels. This weight can be based on a Gaussian distribution.

```python
core.vsfeel.Bilateral(clip clip[,
    float[] sigma_spatial=3.0,      # spatial blur reach; per-plane, chroma default = sigma[0]/sqrt((1<<ssw)*(1<<ssh))
    float[] sigma_color=0.02,       # edge sensitivity: how different pixels may be to blend; depth-normalized
    int[]   radius,                 # per-plane blur window radius; default max(1, round(sigma_spatial*3))
    int     use_shared_memory=1,    # faster on-chip kernel while the window fits; falls back otherwise
    clip    ref,                    # guide clip: weights from ref, values from clip; same format, dimensions and frame count
    int     block_x, int block_y,   # optional keywords: GPU thread-block dims; auto-tuned when unset (32 x 8, x16 when radius > 12)
    int     fast=0])                # 1 = about twice as fast, slightly less exact
```

`fast=1` is about twice as fast. It skips some of the pixels farther away from the one being blurred, matching [vszip](https://github.com/dnjulek/vapoursynth-zip)'s `BilateralDirect` filter. With the default settings, pixels change by less than 0.01% on average and by about 0.5% at most, which is too small to see in most circumstances.

### BM3D

Vulkan version of [VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D) by mawen and HolyWu, with parts of [VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA) by WolframRhodium and [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl) by dnjulek.

[BM3D](https://en.wikipedia.org/wiki/Block-matching_and_3D_filtering) is a block-matching and 3D collaborative filtering denoiser. Groups of similar blocks (across space and time) are stacked into 3D arrays, denoised together with a hard-thresholded 3D transform, and the overlapping estimates are aggregated into the output.

```python
core.vsfeel.BM3D(clip clip[,
    clip    ref,                    # basic-estimate clip for the Wiener (final) pass
    float[] sigma=3.0,              # denoising strength per-plane; below FLT_EPSILON skips the plane
    int[]   block_step=8,           # per-plane block grid spacing, 1..8; smaller = fewer artifacts, slower
    int[]   bm_range=9,             # per-plane spatial search radius in pixels, 1..8192
    int[]   radius=0,               # per-plane temporal search radius in frames, 0..16 (0 = spatial only)
    int[]   ps_num=2,               # motion-predicted candidates seeding each temporal search, 1..8
    int[]   ps_range=4,             # search radius around each predicted candidate, in pixels, 1..8192
    float   th_mse,                 # matching threshold in 8-bit MSE units; default 400+80*sigma,
                                    #   200+10*sigma with a ref clip; 0 = reference block only
    bool    chroma=False,           # True = one joint 4:4:4 entry, whose groups come from luma
    int     extractor_exp=0,        # 8 = exactly the same output on every run (10 for block_step=1); 0 = off, tiny differences
    int     matrix=2])              # color matrix (VapourSynth enum): 2 = by resolution (SD/HDS/UHD),
                                    #   100 = opponent (forced for RGB input)
```
`chroma=True` requires YUV444. RGB input is converted to the opponent color space internally and converted back on output; `matrix` is ignored for RGB.

### Box

Vulkan version of [resize2](https://github.com/Jaded-Encoding-Thaumaturgy/vapoursynth-resize2)'s Box by Jaded Encoding Thaumaturgy.

[Box sampling](https://en.wikipedia.org/wiki/Image_scaling#Box_sampling) treats each output pixel as a box over the source image and averages the source pixels inside it with equal weight, so every input pixel contributes. Downscaling with it gives a clean, smooth result, without the ringing or added sharpness a cubic kernel can introduce. Upscaling with it takes the single source sample its box covers, matching resize2's Box.

```python
core.vsfeel.Box(clip clip[,
    int width,                      # output width; defaults to the input width
    int height])                    # output height; defaults to the input height
```

Omitting one dimension leaves that axis unchanged.

### ContraSharp

Vulkan version of `contrasharpening` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Makes a denoised clip sharper, but gives no pixel more than the denoiser took away around it. So it brings back sharpness without adding halos or noise.

```python
core.vsfeel.ContraSharp(clip flt, clip src[,
    int     radius=1,               # only 1 is supported
    clip    sharp,                  # flt, sharpened by a filter of your choice; default: a mild sharpening of its own
    int[]   mode=3,                 # per-plane, mode of Repair that sets the limit, 0 to 24 or 26 to 28
    int[]   planes=0,               # planes to process; default: only the brightness, [0, 1, 2] for all
    int     fine=0])                # 1 = sharpen flt with FineSharp, faster than as a filter of its own
```

`flt` is the denoised clip and `src` the one it was made from. All clips need the same format, size, and length: integer clips with 8 to 16 bits or float clips with 16 or 32. For integers the result is the same as `contrasharpening`'s, floats differ by rounding only.

### Deband

Vulkan version of [libplacebo](https://github.com/haasn/libplacebo)'s Deband by haasn.

Deband smooths away [color banding](https://en.wikipedia.org/wiki/Colour_banding), the visible steps that appear in smooth gradients like skies when there are not enough colors to blend them seamlessly. It softens those steps while keeping real detail, then adds a touch of grain so what is left blends in.

```python
core.vsfeel.Deband(clip clip[,
    int[]   iterations=1,           # rounds per plane, 0..32; 0 = grain only
    float[] threshold=3.0,          # largest difference the average may move a sample, in 1/1000 of the range
    float[] radius=16.0,            # maximum tap distance for round 1, in pixels; round n uses n*radius
    float[] grain=4.0,              # grain strength in 1/1000 of the range; 0 = no grain
    int[]   planes])                # planes to process; default: all
```

Each setting can be set once for all planes, or separately for each plane.

When porting from vs-placebo, check `planes`. There it is a bit mask that defaults to luma only, so `planes=1` means luma. Here it is a list of plane numbers that defaults to all planes, so on a YUV clip `planes=1` means U and luma only is `planes=0`.

### DebandDetailMask

Vulkan version of `deband_detail_mask` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy.

Debanding smooths soft gradients, but it takes fine texture for banding, too. This mask shows where to leave the picture alone: it is white on edges and on detail, also in dark areas where detail is faint, and black everywhere else. Use it to put the original picture back over the debanded one, as in the [example below](#replacing-vs-jetpack-calls).

```python
core.vsfeel.DebandDetailMask(clip clip[,
    float   sigma=1.0,              # size of the detail to find, above 0 and up to 12
    float[] rxsigma=[50, 200, 350], # blur sizes of the Retinex that brightens faint detail first, see there
    float   pf_sigma=1.0,           # blur against noise before that, up to 12; 0 = none
    float[] brz=[0.038, 0.068],     # how strong detail and edges have to be, 0 to 1; lower = more white
    int     rg_mode=17])            # RemoveGrain mode that cleans up the mask, 0..28
```

It works on the luma only, also accepts 8 to 15-bit clips, and gives a Gray clip of the same bit depth.

### DeblockQED

Vulkan version of [VapourSynth-Deblock](https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, as used in vs-jetpack's `deblock_qed`. Original Avisynth version by Manao and Fizick.

Strongly compressed video falls apart into visible squares of 8x8 pixels. This filter [smooths the edges](https://en.wikipedia.org/wiki/Deblocking_filter) between them where the step is small enough to come from the compression, and leaves larger steps alone, because those are part of the picture. The pixels along the edges are smoothed directly. The inside of a square is only shifted softly to fit its new edges, so detail there is kept.

```python
core.vsfeel.DeblockQED(clip clip[,
    int[]   quant=[24, 26],         # strength at the edges and inside, 0..60
    int[]   alpha=[1, 1],           # added to quant for the largest step to smooth, and for how much a pixel may change
    int[]   beta=[2, 2],            # added to quant for how smooth both sides of an edge must be
    int     chroma_mode=0,          # 0 = chroma like luma, 1 or 2 = plain deblocking with the first or the second strength
    int     interlaced=0,           # 1 = every frame is a single field
    int[]   planes])                # planes to process; default: all
```

Nothing happens where `quant` plus `alpha`, or `quant` plus `beta`, is below 16.

### DehaloAlpha

Vulkan version of `dehalo_alpha` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

DehaloAlpha removes halos, the bright or dark outlines that sharpening leaves around lines. It compares the picture with a blurred copy of itself and takes away what sticks out. Fine detail, which the blur would destroy, is kept.

```python
core.vsfeel.DehaloAlpha(clip clip[,
    float[] blur=1.4,               # how wide the blur is, above 0 and up to 7; more for wider halos
    float[] lowsens=50,             # 0..100; higher removes more, lower keeps more detail
    float[] highsens=50,            # 0..100; higher keeps more detail; lowsens and highsens both -1 = keep none
    float   ss=1.5,                 # 1..4; enlarges the picture for the work, which keeps lines smooth; 1 = off
    float[] darkstr=0,              # how much of a dark halo is removed, 1 = all of it
    float[] brightstr=1,            # how much of a bright halo is removed
    int[]   planes=0,               # planes to process; default: only the brightness
    clip    blurred])               # your own blurred clip instead of blur
```

All arguments but `ss` take a value per plane. The picture is enlarged with Lanczos and Mitchell, as `dehalo_alpha` does by default. Where that takes a tuple for several rounds, call the filter several times.

It also takes RGB clips, where `planes=[0, 1, 2]` means all colors.

For 16-bit clips the result is the same as `dehalo_alpha`'s, except that a few pixels in 10,000 can differ by 1 of 65535, and very rarely by 2, because of rounding. Float clips are the same within rounding.

### DFTTest

Vulkan version of [VapourSynth-DFTTest](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest) by HolyWu, based on the GPU versions in [vs-dfttest2](https://github.com/AmusementClub/vs-dfttest2) by AmusementClub and [vapoursynth-zipcu](https://github.com/dnjulek/vapoursynth-zipcu) by dnjulek. Original Avisynth version by tritical.

DFTTest is a 3D block-wise frequency-domain denoiser. Each 16x16 spatial block is stacked with temporally neighboring frames, transformed to the frequency domain, filtered, and transformed back with overlap-add. It reduces noise while preserving detail, with configurable spatial and temporal windowing and a choice of frequency-domain filter variants.

```python
core.vsfeel.DFTTest(clip clip[,
    int     ftype=0,                # 0 = Wiener: mult by max((psd-sigma)/psd, 0) ** f0beta
                                    # 1 = hard threshold: zero the bin when psd < sigma
                                    # 2 = mult every bin by sigma
                                    # 3 = mult by sigma inside [pmin,pmax], else by sigma2
                                    # 4 = mult by sigma*sqrt(psd*pmax / ((psd+pmin)*(psd+pmax)))
    float   sigma=8.0,              # base denoising strength
    float   sigma2=8.0,             # ftype=3 only: strength outside [pmin,pmax]
    float   pmin=0.0,               # ftype=3/4 only: lower PSD bound
    float   pmax=500.0,             # ftype=3/4 only: upper PSD bound
    int     sbsize=16,              # spatial block size; must be 16 in this backend
    int     sosize=12,              # spatial overlap, 0..15; >50% needs (sbsize-sosize) | sbsize
    int     tbsize=3,               # temporal block size; ODD, 1..7 (1 = spatial only)
    int     swin=0,                 # spatial window, 0..11: 0=hanning 1=hamming 2=blackman
                                    #   3=4-term b-harris 4=kaiser-bessel 5=7-term b-harris
                                    #   6=flat top 7=rectangular 8=bartlett 9=bartlett-hann
                                    #   10=nuttall 11=blackman-nuttall
    int     twin=7,                 # temporal window, the same 0..11 set; default 7=rectangular
    float   sbeta=2.5,              # kaiser-bessel beta (swin=4 only)
    float   tbeta=2.5,              # kaiser-bessel beta (twin=4 only)
    int     zmean=1,                # subtract the windowed mean before filtering
    float   f0beta=1.0,             # ftype=0 exponent, > 0 (1.0 = Wiener, 0.5 = sqrt)
    int     ssystem=0,              # 0 = look sigma up per axis and multiply the three
                                    # 1 = look it up once, at the combined distance from frequency 0
    float[] slocation,              # frequency-dependent sigma: [freq, sigma, freq, sigma, ...]
                                    #   must cover 0.0 to 1.0, as must ssx, ssy, and sst
    float[] ssx,                    # slocation along the X axis only (ssystem=0)
    float[] ssy,                    # slocation along the Y axis only (ssystem=0)
    float[] sst,                    # slocation along time only; ssystem=1 uses it for every axis
    int[]   planes])                # planes to process; default: all
```

### Degrain

Vulkan version of [MVUtensils](https://github.com/myrsloik/mvutensils) by Fredrik Mellbin, which continues [MVTools](https://github.com/dubhater/vapoursynth-mvtools) by Manao, Fizick, dubhater, and others.

Degrain removes noise and grain and keeps the picture sharp. Noise is different in every frame, but the picture behind it hardly changes, so averaging a few frames cancels most of the noise. To keep moving things from smearing, it first finds out where every part of the picture was in the frames before and after ([motion compensation](https://en.wikipedia.org/wiki/Motion_compensation)), and averages the parts that belong together. Parts without a good match are left out, and so are frames behind a scene change.

`vsfeel.feel_degrain` does all of it in one call. It is the GPU version of vs-jetpack's `mc_degrain`, with the same arguments:

```python
import vsfeel

# Use two frames before and after, and look for moving parts of 64x64 pixels, then of 32, 16, and 8
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)

# Or let BM3D do the denoising, with the result above to show it what is picture and what is noise
clip = core.std.GPUUpload(clip)
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=1.5, radius=1)
```

With 16-bit clips the picture is exactly the one `mc_degrain` makes. With float clips a few blocks can come out slightly different.

It is fastest with large blocks, as in the example. With small blocks, like the default of 16, and strong noise, `feel_degrain` can be slower than `mc_degrain` on a fast CPU.

The steps are also filters of their own:

```python
# Averages the parts that belong together.
core.vsfeel.Degrain(clip clip,
    clip    vectors[,               # where everything moves, from AnalyseMany
    int     radius,                 # how many frames before and after to use; default: all that `vectors` has
    int[]   thsad=[400, 400],       # how much a part may differ and still be averaged; brightness, color
    int[]   thsad2=thsad,           # the same for the frames furthest away
    int[]   planes,                 # planes to process; default: all
    float[] limit,                  # largest change of a pixel; brightness, color; default: no limit
    int[]   weights,                # how much each frame counts, from the last one to the first; default: all the same
    int     thscd1=400,             # a part that differs more than this has changed
    float   thscd2=51.0,            # percentage of changed parts that makes a scene change
    clip    center])                # denoise this clip instead, with the frames before and after in `clip`

# Prepares a clip for AnalyseMany. blksize is the size of the parts, overlap how much they share.
core.vsfeel.Super(clip clip, int[] blksize, int[] overlap[,
    int[]   pad=[16, 16],           # how far something may move out of the picture; horizontal, vertical
    int     pel=2, int sharp=2, int rfilter=1,  # as in MVUtensils; only these values so far
    int     onelevel=False])        # leave out what only AnalyseMany needs

# Follows every part of the picture through the frames before and after, so that Degrain can
# average things that move.
core.vsfeel.AnalyseMany(clip super[,
    int     radius=1,               # how many frames before and after to look at
    int     refine=0,               # then halve the parts this many times, to follow small things too
    int[]   blksize,                # size of the parts in pixels: 8, 16, 32 or 64; default: as in Super
    int[]   overlap,                # how much they share; only half of blksize so far; default: as in Super
    int     mvlambda=1000,          # how closely neighboring parts have to move together. Larger = steadier
                                    #   in flat areas and noise, but small things may be missed
    int     satd=False,             # compare patterns instead of single pixels: slower; feel_degrain does it
    int     chroma=True,            # compare the color too
    int     thsad=200,              # with refine: look again where a small part matches worse than this
    int     badsad=10000,           # look much further away where a part matches worse than this,
    int     badrange=24,            #   up to this many pixels
    # The rest is for fine-tuning and works as in MVUtensils.
    int     levels=0, int searchparam=2, int pelsearch=2, int delta=1, int lsad=400, int plevel=1,
    int     globalmv=True, int pnew=25, int pzero=pnew, int pglobal=0, int meander=True,
    int     search=2, int trymany=False])
```

Analyse looks at one other frame only, `delta` frames later, or earlier with a negative number. Recalculate is the `refine` step as a filter of its own: it takes a clip from AnalyseMany and the smaller `blksize`.

Not supported so far:

- Blocks that are not square, and an `overlap` other than half of `blksize` (`overlap_div=2` in `feel_degrain`)
- `pel`, `sharp`, `rfilter`, `search`, and `trymany` with other values than the ones above
- Vectors from other plugins. With `export_globals=True`, `feel_degrain` returns its own as a clip, to pass to another call as `vectors`.

### EdgeCleaner

Vulkan version of `edge_cleaner` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the warp of [AWarp](https://github.com/HolyWu/VapourSynth-AWarp) by HolyWu.

Removes the faint dirt and ringing right beside lines. It pulls the picture around an edge a little towards it, so that the dirt disappears into the line. The strongest edges stay as they are.

```python
core.vsfeel.EdgeCleaner(clip clip[,
    int     strength=5,             # how far it pulls, -128 to 127; higher values also make lines a little thinner
    int     rmode=17,               # mode of Repair that keeps the result close to the source, 0 to 24 or 26 to 28
    int     hot=0,                  # 1 = limit the result once more, where edges come out too strong
    int     smode=0,                # 1 = pull harder (strength + 4, so strength goes up to 123), then put small details back
    clip    edgemask,               # which edges stay as they are; default: found with Prewitt
    int[]   planes=0])              # planes to process; default: only the brightness; [0, 1, 2] = all
```

It takes integer clips with 8 to 16 bits and float clips with 16 or 32. For integers the result is the same as `edge_cleaner`'s. In float clips about 1 in 20,000 pixels can differ, because of rounding.

`edgemask` is a clip with the format, size, and length of `clip` that is bright at edges. Where it is above 32 of 255 the source stays, and the filter softens the border itself. Remove weak edges first, for example with vs-jetpack: `Kirsch().edgemask(clip, lthr=4 / 255)` gives the same picture as `edge_cleaner` with `edgemask=Kirsch`. `smode` always finds its details with Prewitt.

### EEDI3

Vulkan version of [VapourSynth-EEDI3](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-EEDI3) by HolyWu. Original Avisynth version by tritical.

EEDI3 is an [edge-directed interpolator](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation) for deinterlacing, upscaling, and antialiasing. For each missing pixel it searches candidate connection angles between the neighboring lines, picks the one minimizing a cost functional over local neighborhoods, and interpolates along that direction so edges stay sharp instead of stair-stepping.

```python
core.vsfeel.EEDI3(clip clip, int field[,   # and EEDI3H, same args, horizontal
    int     dh=False,               # double the interpolated axis (height for EEDI3, width for
                                    #   EEDI3H), keeping every source line
    int[]   planes,                 # planes to process; default: all
    float   alpha=0.2,              # 0..1 (alpha+beta <= 1): weight given to connecting similar
                                    #   neighborhoods. Larger = more lines/edges connected
    float   beta=0.25,              # 0..1: weight given to the vertical difference created by
                                    #   the interpolation. Larger = fewer edges connected
                                    #   (1.0 = no edge directedness at all)
    float   gamma=20.0,             # >= 0: penalizes changes in interpolation direction.
                                    #   Larger = smoother interpolation field
    int     nrad=2,                 # radius used for neighborhood similarity, 0..3
    int     mdis=20,                # max connection radius, 1..40; larger connects shallower
                                    #   lines, but costs speed and risks artifacts
    int     hp=0,                   # 1 = also search half-pel connections (slower, usually sharper)
    int     vcheck=2,               # 0..3: strength of the vertical-consistency check
    float   vthresh0=32.0,          # vcheck thresholds; all must be > 0 when vcheck > 0
    float   vthresh1=64.0,
    float   vthresh2=4.0,
    clip    sclip,                  # source for the vcheck comparison
    clip    mclip])                 # edge mask; fully-masked spans are skipped
```
`field=0` keeps the bottom field (the odd lines) and interpolates the top one, and `field=1` keeps the top field (the even lines). With `dh=True` every source line is kept, on the odd output lines for 0 and the even ones for 1. EEDI3H does the same with columns.

`field` 2/3 are the double-rate variants (not allowed with `dh=True`). They return two frames per input frame, 2 starting with `field=0` and 3 with `field=1`.

A `_FieldBased` frame property of 1 (bottom field first) or 2 (top field first) overrides `field`, whatever its value: 0 and 1 become the field that comes first, and 2 and 3 start with it.

### EEDI3AA

EEDI3 antialiasing in one call, as used by `vsfeel.feel_aa`.

EEDI3AA runs double-rate EEDI3 and averages each pair of frames, then does the same with EEDI3H. The output matches those separate calls and keeps the size and frame rate of the input.

```python
core.vsfeel.EEDI3AA(clip clip, int field[, ...,  # same args, order, and defaults as EEDI3
    clip    sclip,                  # same format and size as clip, with two frames for each input frame
    clip    mclip])                 # Gray edge mask; same size and frame count as clip
```
`field` must be 2 or 3, and `dh` is not supported. Both values give the same picture (within float rounding) unless the two `sclip` frames of a pair differ. Processed planes need an even width and height.

### FineSharp

Vulkan version of `fine_sharp` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

Sharpens fine detail in a clean source. Small differences and hard edges get less of it than the detail in between, and the wide part of what it added is taken away again, so that edges do not get halos. It sharpens noise and grain as well.

```python
core.vsfeel.FineSharp(clip clip[,
    int     mode=0,                 # 0 or 1; 1 sharpens more
    float   sstr=2.0,               # strength
    float   cstr,                   # how much of the wide part is taken away again; default: fits sstr
    float   xstr=0.19,              # strength of a last, very fine sharpening, 0 to 1
    float   lstr=1.49,              # lower values sharpen everything more
    float   pstr=1.272,             # higher values treat small and large differences more alike
    float   ldmp,                   # protects very small differences; default: sstr + 0.1
    float   hdmp=0.01,              # the same, but milder
    int[]   planes])                # planes to process; default: all
```

It takes integer clips with 8 to 16 bits and float clips with 16 or 32. For integers the result is the same as `fine_sharp`'s, floats differ by rounding only. With a few unusual settings, such as `pstr=0.5`, some 16-bit pixels can be a step or two off. Planes that are not selected are copied, while `fine_sharp` changes them. The filter follows the `_Range` of every frame, `fine_sharp` uses that of the first one for the whole clip.

### FineDehalo

Vulkan version of `fine_dehalo` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by Didée.

FineDehalo is [DehaloAlpha](#dehaloalpha) for only those places where halos can be. It finds the lines and cleans a narrow band around them. The lines themselves and the rest of the picture stay as they are.

```python
core.vsfeel.FineDehalo(clip clip[,
    float[] blur=1.4, float[] lowsens=50, float[] highsens=50,
    float   ss=1.5, float[] darkstr=0, float[] brightstr=1,  # as in DehaloAlpha
    int     rx=2,                   # how far from a line it cleans to the left and right, 0..6
    int     ry=rx,                  # and up and down
    float[] thmi=80,                # edges weaker than this are no lines, 0..255
    float[] thma=128,               # edges stronger than this are lines for sure, between the two it fades
    float[] thlimi=50,              # the same two limits for exclude
    float[] thlima=100,
    int[]   exclude=1,              # 1 = leave places alone where lines are close together, such as text
    int     pre_ss=1,               # 2 or 4 = enlarge the whole picture that much with NNEDI3 first; cleaner, but slower
    int[]   planes=0,               # planes to process; default: only the brightness
    clip    edgemask,               # your own mask of edges; default: made with Robinson3
    clip    dehaloed,               # your own dehaloed clip, which is only put into the band around the lines
    int     show_mask=0])           # 1 = return the mask of where it cleans
```

The result is as close to `fine_dehalo`'s as DehaloAlpha's is to `dehalo_alpha`'s. `edgemask` and `dehaloed` need the size and length of `clip` and its format, but can be gray if only the brightness is processed. They do not go together with `pre_ss`.

Some arguments of `fine_dehalo` are left out. `edgeproc` has no effect in vs-jetpack 3.0. For several rounds, or for `contra`, make the dehaloed clip yourself and pass it as `dehaloed` ([examples](#replacing-vs-jetpack-calls)). `show_mask` replaces `attach_masks`.

### GaussBlur

Vulkan version of [vapoursynth-zipcl](https://github.com/dnjulek/vapoursynth-zipcl)'s GaussBlur by dnjulek.

[Gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur) is a smoothing filter that blends each pixel with its neighbors, weighting nearby pixels more heavily than distant ones according to a bell-shaped (Gaussian) curve. It is commonly used to soften an image or reduce noise.

```python
core.vsfeel.GaussBlur(clip clip[,
    float[] sigma=0.5])             # blur strength; per-plane, chroma default = sigma[0]/sqrt((1<<ssw)*(1<<ssh))
```

### Grainer

Vulkan version of `Grainer` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the noise of [vs-noise](https://github.com/wwww-wwww/vs-noise) by w and of [libplacebo](https://github.com/haasn/libplacebo) by haasn.

Grainer adds [film grain](https://en.wikipedia.org/wiki/Film_grain) or other noise to a clip. It can make the grain coarser, let it change more slowly from frame to frame, and keep it away from black, white, and gray areas.

```python
core.vsfeel.Grainer(clip clip,
    float[] strength[,              # how much grain; one value, or one for the brightness and one for the colors
    string  type="gauss",           # "gauss", "perlin", "simplex", "fbm_simplex", "poisson" or "placebo"
    int     static=0,               # 1 = the same grain in every frame
    float[] size=2,                 # size of the pattern (width, height); for perlin, simplex and fbm_simplex
    int     seed=-1,                # another number gives other grain; not for placebo
    float[] scale=1,                # makes the grain this many times coarser (width, height); 1 or more
    float   sharp,                  # scales with GrainFactory's Bicubic of this sharpness; default: Lanczos
    float[] temporal=[0, 0],        # blends the grain with that of nearby frames: how much (0..1), how many (0..15)
    float[] protect_edges=1,        # no grain where it would go below black or above white; 0 = off,
                                    #   or your own lowest and highest value (for each plane)
    float   protect_edges_blend=0,  # fades the grain out over this range instead of cutting it off
    int     protect_neutral_chroma, # no color grain on gray; default: on for YUV
    float   protect_neutral_chroma_blend, # fades it out over this range; default: 2 of 255
    float   luma_scaling,           # less grain in bright areas, the higher the less; below 0: less in dark areas
    int[]   planes,                 # planes to process; default: all
    int     neutral_out=0,          # 1 = return only the grain, on gray
    int     norm_brightness=0,      # 1 = the grain does not change the brightness of a frame
    float   hcorr=0,                # draws the grain out sideways, 0..1; for gauss
    float   vcorr=0,                # draws the grain out downwards, 0..1; for gauss
    int     every=1])               # changes the grain only every so many frames
```

| `type` | Grain |
|---|---|
| `gauss` | fine and even, like film or a camera sensor |
| `perlin`, `simplex` | soft blobs of one size, set by `size` |
| `fbm_simplex` | blobs of five sizes at once |
| `poisson` | like photons on a camera sensor; here a **higher** `strength` means less grain |
| `placebo` | the grain of libplacebo, each value equally likely |

With the same arguments, `gauss`, `perlin`, `simplex` and `fbm_simplex` give the same picture as in vs-jetpack, apart from rounding. `poisson` looks the same, but the grains sit in other places. `poisson` and `placebo` for float clips and a negative `luma_scaling` work here, but not in vs-jetpack. The range (`_Range`) is read from every frame, there only from the first.

Two things look different from vs-jetpack because vs-noise reads the wrong memory there: with `perlin` 1 in 256 rows of the pattern, and with `perlin`, `simplex` and `fbm_simplex` the green and blue of RGB clips, unless `static=1`.

`gauss` is already fast on the CPU. It pays if the clip is on the GPU anyway. If it is not, copying it there and back can take longer than adding the grain. The other types are faster here in any case.

### HQDering

Vulkan version of `hq_dering` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy. Original Avisynth version by mawen1250.

HQDering removes ringing, the faint ripples that compression and sharpening leave next to lines. It smooths a narrow ring around every line and leaves the lines themselves and the rest of the picture alone.

```python
core.vsfeel.HQDering(clip clip[,
    clip    smooth,                 # your own smoothed clip; default: a light blur and median of clip
    clip    ringmask,               # your own mask of where to smooth; default: made from the lines in clip
    int     mrad=1,                 # how wide the ring around a line is, 0..14
    int     msmooth=1,              # how softly the ring ends, 1..7; mrad and msmooth together at most 15
    int     minp=1,                 # how far the ring reaches into the line, 0..16
    float   mthr=60,                # how strong an edge has to be to count as a line, 0..255
    int     incedge=0,              # 1 = smooth the lines too
    float   contra=1.4,             # sharpens the smoothed clip by this much; 0 = off
    int[]   drrep=24,               # Repair mode that brings detail back, 1..24 or 26..28; good ones: 24, 23, 13, 12, 1
    clip    ref,                    # clip that the limits below compare with; default: clip
    float[] dark_thr=12,            # how much darker a pixel may get, 0..255
    float[] bright_thr=dark_thr/4,  # how much brighter a pixel may get, 0..255
    float[] elast=2,                # a change this many times the limit is undone, in between it fades out
    int[]   planes=0])              # planes to process; default: only the brightness
```

It also takes integer clips with 8 to 15 bits. All values from 0 to 255 mean the same at every bit depth.

A change up to `dark_thr` or `bright_thr` is kept, a larger one is reduced or undone. For stronger cleaning, pass a smoother clip as `smooth`. `smooth` and `ref` need the format and length of `clip`, but can be gray if only the brightness is processed. `ringmask` can always be gray, and then counts for all planes.

For integer clips the result is the same as `hq_dering`'s, for float clips the same within rounding. The one difference is on purpose: each plane is cleaned as if it were the only one. `hq_dering` misses some lines in the colors when it cleans several planes in one call.

When porting from vs-jetpack, check `planes`. There, `planes=None` means all planes. Here that is `planes=[0, 1, 2]`.

### Hysteresis

Vulkan version of [vapoursynth-hysteresis](https://github.com/sgt0/vapoursynth-hysteresis) by sgt.

Hysteresis combines two masks of the same picture, a strict one and a loose one. It keeps every connected area of the loose mask that the strict mask touches, and removes the others. The strict mask alone has only pieces of the lines, the loose one also has noise. Together they give whole lines without the noise.

```python
core.vsfeel.Hysteresis(clip clipa,  # strict mask, which says what to keep
    clip    clipb[,                 # loose mask, whose areas are kept; same format and dimensions
    int[]   planes])                # planes to process; default: all; the others come from clipa
```

Every pixel above 0 belongs to a mask. Pixels that touch at a side or a corner are connected. The result is 0 or white, which is 1.0 for float clips. It takes clips with 8 to 16 bits, and 16-bit and 32-bit float.

The output is the same as the original's, but each plane is processed by itself. The original remembers what it has seen in earlier planes, and can remove areas from later ones by mistake.

### NLMeans

Vulkan version of [KNLMeansCL](https://github.com/Khanattila/KNLMeansCL) by Khanattila.

[Non-local means](https://en.wikipedia.org/wiki/Non-local_means) is a denoising filter that replaces every pixel with a weighted average of pixels across a search window, weighting them by the similarity of their surrounding patches. Searching across space and time suppresses noise while preserving detail.

```python
core.vsfeel.NLMeans(clip clip[,
    int     d=1,                    # temporal radius; 0 = spatial only
    int     a=2,                    # search-window radius, 1..64
    int     s=4,                    # patch radius, 0..8
    float   h=1.2,                  # > 0: filtering strength
    int     wmode=0,                # weighting function of the patch distance x, 0..3:
                                    #   0 = exp(-x) | 1 = max(1-x, 0)
                                    #   2 = max(1-x, 0)**2 | 3 = max(1-x, 0)**8
    float   wref=1.0,               # >= 0: weight of the pixel itself
    string  channels="auto",        # planes to process, jointly for YUV/RGB; auto picks by format
    clip    rclip])                 # weights computed from rclip, values from clip
```
`channels="YUV"` requires 4:4:4 so on subsampled clips run a `"Y"` pass and a `"UV"` pass instead.

### NNEDI3

Vulkan version of [vapoursynth-nnedi3](https://github.com/dubhater/vapoursynth-nnedi3) by dubhater. Original Avisynth version by tritical.

NNEDI3 is a neural-network [edge-directed interpolator](https://en.wikipedia.org/wiki/Image_scaling#Edge-directed_interpolation) for deinterlacing and upscaling. A small neural network predicts each missing pixel from its local neighborhood, while a prescreener network skips pixels that simple cubic interpolation already handles.

```python
core.vsfeel.NNEDI3(clip clip, int field[,
    int     dh=False,               # double-height output keeping every source line (no field extracted)
    int[]   planes,                 # planes to process; default: all
    int     nsize=6,                # predictor neighborhood, 0..6: 0=8x6 1=16x6 2=32x6
                                    #   3=48x6 4=8x4 5=16x4 6=32x4
    int     nns=1,                  # predictor neurons, 0..4: 0=16 1=32 2=64 3=128 4=256
    int     qual=1,                 # 1 or 2: number of predictor passes averaged
    int     etype=0,                # 0 = weights trained on absolute error, 1 = squared error
    int     pscrn=2])               # prescreener, 0..4: 0=off (predict every pixel)
                                    #   1=original, 2..4=new levels 0..2 (higher = fewer pixels
                                    #   left to cubic interpolation: slower, slightly better)
```
`field` means the same as in EEDI3, and 2/3 are the double-rate variants (not allowed with `dh=True`).

Frame properties override it differently from EEDI3. `_FieldBased` only sets which field comes first for `field` 2/3, and never changes 0/1. With `dh=True`, a `_Field` property of 0 acts as `field=1`, and 1 acts as `field=0`.

### Repair

Vulkan version of [zsmooth](https://github.com/adworacz/zsmooth)'s Repair by adworacz. Original Avisynth version by Kassandro.

Repair cleans up stray pixels left by other filters. For each pixel it looks at the 3x3 box around the same pixel in the `repair` clip and limits the filtered value to what it finds there. All of zsmooth's modes are supported, with the same output.

```python
core.vsfeel.Repair(clip clip,
    clip    repair,                 # reference clip; same format, size, and frame count
                                    #   (also accepted as `repairclip`, zsmooth's name)
    int[]   mode=3,                 # per-plane mode, 0..24 (0 = skip the plane)
    int[]   planes))                # planes to process; default: all
```

| `mode` | Limits the pixel to |
|---|---|
| 1-4 | ranked values of the box, from the most extreme toward the middle |
| 5-9 | one pair of opposite neighbors, together with the center: 5 takes the pair that changes the pixel least, 9 the pair with the smallest difference, 6-8 weigh both (2:1, 1:1, and 1:2) |
| 10 | the closest pixel in the box, which replaces it |
| 11-14 | like 1-4, but ranks only the 8 pixels around the center and always allows the center |
| 15, 16, 18 | one pair of opposite neighbors, chosen for the center, and the center itself: 15 and 16 weigh like 5 and 6, 18 takes the pair whose farther pixel is closest |
| 17 | the highest minimum and the lowest maximum of the four pairs, and the center itself |
| 19-21 | the center plus or minus its distance to the closest neighbor (19), the second closest (20), or the closest pair (21) |
| 22-24 | nothing: the output is the center of `repair`, limited to the pixel plus or minus the pixel's distance to the same neighbors as in 19-21 |

### Retinex

Vulkan version of [VapourSynth-Retinex](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Retinex) by mawen, in the faster form of vs-jetpack's `retinex`.

[Retinex](https://en.wikipedia.org/wiki/Color_constancy#Retinex_theory) models how we see the same object alike in bright and in dim light. The filter compares each pixel with the average brightness around it, at several distances, which evens out the lighting and brings out detail in dark areas. It is mostly used to prepare a clip for an edge or detail mask. It works on the luma only, uses the frame's average in place of the largest blur, and gives a full-range Gray clip. Interlaced frames are not supported.

```python
core.vsfeel.Retinex(clip clip[,
    float[] sigma=[25, 80, 250],    # two or more blur sizes to compare with, each at least 1; the largest is the frame's average
    float   lower_thr=0.001,        # share of the darkest pixels to clip to black, 0 to 1
    float   upper_thr=0.001])       # share of the brightest pixels to clip to white, 0 to 1
```

### Unsharpen

Vulkan version of `unsharpen` from [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) by Jaded Encoding Thaumaturgy, with the blur of [GaussBlur](#gaussblur).

Blurs the clip and adds back what the blur took away, so edges and detail stand out more. It sharpens noise and grain as well, and a high strength gives halos.

```python
core.vsfeel.Unsharpen(clip clip[,
    float[] strength=1.0,           # per-plane, how much to add; 0 leaves the plane alone, negative values blur instead
    float[] sigma=1.5,              # per-plane, size of the blur; higher values sharpen larger structures
    clip    blur,                   # finished blurred clip, instead of the filter's own blur
    int[]   planes])                # planes to process; default: all
```

It takes integer clips with 8 to 16 bits and float clips with 16 or 32. `blur` needs the format, size, and length of `clip`, and replaces `sigma`.

The default blur is GaussBlur's, not the one `unsharpen` uses by default. With the default settings, a 16-bit pixel inside the frame differs by up to 55 of 65535 steps on a test clip and by about 140 at most, and more on the outermost rows and columns, because the two blurs treat the frame's edge differently. For the original's picture, pass its blur: `Unsharpen(clip, blur=gauss_blur(clip, 1.5))`. Integer clips are then exactly the same, floats differ by rounding only.

### WNNM

Vulkan version of [VapourSynth-WNNM](https://github.com/WolframRhodium/VapourSynth-WNNM) by WolframRhodium, based on the CPU version in [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip) by dnjulek.

Weighted nuclear norm minimization is a non-local patch denoiser. Similar blocks of the clip are grouped (optionally across neighboring frames), the group's patch matrix is low-rank denoised by singular-value shrinkage, and the per-group estimates are aggregated.

```python
core.vsfeel.WNNM(clip clip[,
    float[] sigma=3.0,              # denoising strength per-plane, 0..255 scale; below FLT_EPSILON skips the plane
    int     block_size=8,           # patch size, 1..64; min(block_size^2, group_size) must be <= 32
    int     block_step,             # block lattice spacing, 1..block_size (default block_size)
    int     group_size=8,           # patches per collaborative group, 1..64
    int     bm_range=7,             # spatial search radius in pixels, 0..4096
    int[]   radius=0,               # temporal search radius in frames per-plane, 0..15 (0 = spatial only)
    int     ps_num=2,               # motion-predicted candidates seeding each temporal search, 1..64
    int     ps_range=4,             # search radius around each predicted candidate, in pixels, 0..4096
    int     residual=0,             # keep the group's mean patch (do not shrink the largest singular value)
    int     adaptive_aggregation=1, # weight each group by 1/kept components
    clip    rclip])                 # optional guide clip for block matching
```

## vs-jetpack integration

The wheel ships a Python module alongside the plugin that adds vsfeel as a backend for the [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) wrappers.

vs-jetpack is an optional dependency, only needed at runtime when you use these backends.

```python
from vsrgtools import bilateral, gauss_blur
from vsdenoise import bm3d, DFTTest, nl_means
from vstools import core, depth

import vsfeel

# Upload first: vsfeel returns clips in GPU memory, and calls such as nl_means on chroma
# fail when they join those with a clip in CPU memory. The bm3d wrapper also needs 32-bit float.
src = core.std.GPUUpload(depth(clip, 32))
ref = core.std.GPUUpload(depth(ref, 32))

# Bilateral
blurred = bilateral(src, ref, 3.0, 0.02, backend=vsfeel.Backend)

# BM3D
denoised = bm3d(src, 0.7, tr=2, profile=bm3d.Profile.NORMAL, ref=ref, planes=0, backend=vsfeel.Backend)

# DFTTest
dft = DFTTest(src, backend=vsfeel.Backend).denoise({0.0: 16.0, 0.5: 8.0, 1.0: 0.0}, tr=1)

# GaussBlur
smooth = gauss_blur(src, 1.5, backend=vsfeel.Backend)

# NLMeans
denoised = nl_means(src, h=0.2, tr=2, a=2, s=4, ref=ref, planes=[1, 2], backend=vsfeel.Backend)
```

To route the *internal* filters vs-jetpack calls on its own (e.g. the bilateral postfilter inside `vsaa.based_aa`), use the backend as a context manager. Here `clip` has to be in CPU memory, because `based_aa` joins it with clips it has brought back to the CPU:

```python
from vsaa import based_aa

with vsfeel.Backend():
    based = based_aa(clip, supersampler=vsfeel.NNEDI3(), antialiaser=vsfeel.EEDI3())
```

### Replacing vs-jetpack calls

Some filters do all that a vs-jetpack function does, with the same arguments and defaults. Output matches within rounding.

```python
# Upload once. The filters below also do that on their own, but MaskedMerge does not.
clip = core.std.GPUUpload(clip)

# aa = vsaa.based_aa(clip, supersampler=NNEDI3)
aa = core.vsfeel.BasedAA(clip)

# deblocked = vsdenoise.deblock_qed(clip, quant=(24, 26))
deblocked = core.vsfeel.DeblockQED(clip, quant=[24, 26])

# mask = vsdeband.deband_detail_mask(clip)  (its pf_sigma=None is pf_sigma=0 here)
# debanded = core.std.MaskedMerge(vsdeband.placebo_deband(clip), clip, mask, first_plane=True)
mask = core.vsfeel.DebandDetailMask(clip)
debanded = core.vsfeel.Deband(clip, iterations=4, grain=0)
debanded = core.std.MaskedMerge(debanded, clip, mask, first_plane=True)

# cleaned = vsdehalo.edge_cleaner(clip, strength=8, hot=True)
cleaned = core.vsfeel.EdgeCleaner(clip, strength=8, hot=True)

# cleaned = vsdehalo.edge_cleaner(clip, edgemask=Kirsch)  (the filter takes the finished mask)
cleaned = core.vsfeel.EdgeCleaner(clip, edgemask=Kirsch().edgemask(clip, lthr=4 / 255))

# warped = vsrgtools.awarpsharp(clip, thresh=100, depth_h=5)
warped = core.vsfeel.AWarpSharp(clip, thresh=100, depth_h=5)

# warped = vsrgtools.awarpsharp(clip, mask=ASobel)  (the filter takes the finished mask)
warped = core.vsfeel.AWarpSharp(clip, ASobel().edgemask(clip, clamp=(0, 32768), planes=0))  # 16-bit YUV or gray

# sharpened = vsrgtools.unsharpen(clip, strength=0.5)  (nearly the same, with GaussBlur's blur)
sharpened = core.vsfeel.Unsharpen(clip, strength=0.5)

# sharpened = vsrgtools.unsharpen(clip, strength=0.5)  (exactly the same, with the original's blur)
sharpened = core.vsfeel.Unsharpen(clip, strength=0.5, blur=gauss_blur(clip, 1.5))

# deringed = vsdehalo.hq_dering(clip, mthr=40)
deringed = core.vsfeel.HQDering(clip, mthr=40)

# deringed = vsdehalo.hq_dering(clip, Prefilter.GAUSS)  (the filter takes the finished clip)
deringed = core.vsfeel.HQDering(clip, Prefilter.GAUSS(clip))

# sharpened = vsrgtools.fine_sharp(clip, sstr=3)
sharpened = core.vsfeel.FineSharp(clip, sstr=3)

# contra = vsrgtools.contrasharpening(denoised, clip)
contra = core.vsfeel.ContraSharp(denoised, clip)

# contra = vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)
contra = core.vsfeel.ContraSharp(denoised, clip, fine=True)

# contra = vsrgtools.contrasharpening(denoised, clip, sharp=partial(fine_sharp, sstr=3))
denoised = core.std.GPUUpload(denoised)  # else it goes to the GPU twice
contra = core.vsfeel.ContraSharp(denoised, clip, sharp=core.vsfeel.FineSharp(denoised, sstr=3))

# dehaloed = vsdehalo.fine_dehalo(clip, pre_ss=2)
dehaloed = core.vsfeel.FineDehalo(clip, pre_ss=2)

# dehaloed = vsdehalo.fine_dehalo(clip, edgemask=Kirsch)  (the filter takes the finished mask)
dehaloed = core.vsfeel.FineDehalo(clip, edgemask=Kirsch().edgemask(clip))

# dehaloed = vsdehalo.fine_dehalo(clip, blur=(1.2, 1.8), contra=0.5)  (one DehaloAlpha per round)
rounds = core.vsfeel.DehaloAlpha(core.vsfeel.DehaloAlpha(clip, blur=1.2), blur=1.8)
rounds = vsrgtools.contrasharpening_dehalo(core.std.GPUDownload(rounds), clip, 0.5)
dehaloed = core.vsfeel.FineDehalo(clip, dehaloed=rounds)

# grained = Grainer.GAUSS(clip, 2, temporal=(0.25, 2), luma_scaling=8)
grained = core.vsfeel.Grainer(clip, 2, temporal=[0.25, 2], luma_scaling=8)

# grained = Grainer.PERLIN(clip, (1.65, 0.65), size=3.0, seed=333)
grained = core.vsfeel.Grainer(clip, [1.65, 0.65], type="perlin", size=3.0, seed=333)
```

Others have a Python function that keeps every step on the GPU:

```python
# based_aa with another upscaler than NNEDI3, here its default, ArtCNN. It needs a model that
# `vsscale onnx download` gets.
aa = vsfeel.feel_aa(clip)

# mc_degrain, with the same picture for 16-bit clips; see Degrain above
denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
```

## License

vapoursynth-feel is free software under the [GPL](LICENSE), version 3. Many filters contain code from other projects. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists them with their authors and licenses.
