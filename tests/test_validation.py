"""Smoke test: one frame per vsfeel filter under the Vulkan validation layers.

The validation layers are the cheapest net for the descriptor / binding /
barrier / device-extension class of defects. ``VK_INSTANCE_LAYERS`` is read by
the loader when the instance is created, so each filter runs in a subprocess
and the process output is scanned for ``Validation Error`` / ``VUID``.

The layer reports to stdout on this loader; both streams are scanned.  A
``VK_LOADER_DEBUG=layer`` marker confirms the layer really was inserted, so the
test cannot pass vacuously on a box without it (the loader silently ignores a
missing ``VK_INSTANCE_LAYERS`` entry).

Run from the repository root:  tools/test.sh tests/test_validation.py -q
"""

import os
import subprocess
import sys
import textwrap

import pytest
import vapoursynth as vs

from artcnn_network import network_file
from conftest import CLIP_PATH

_LAYER = "VK_LAYER_KHRONOS_validation"

# Three frames per filter (0/3/7), exercising the creation path and the frame
# path (temporal / multi-pass filters see more than one window position).
FILTERS = [
    "AWarp",
    "AWarp_u8",
    "AWarp_f16",
    "AWarp_f32",
    "AWarpSharp",
    "AWarpSharp_u8",
    "AWarpSharp_f16",
    "AWarpSharp_f32",
    "Bilateral",
    "Bilateral_u16",
    "Bilateral_f16",
    "Bilateral_f16_plain",
    "Bilateral_x1",
    "Bilateral_fast",
    "GaussBlur",
    "GaussBlurLarge",
    "GaussBlur_f16",
    "GaussBlurLarge_f16",
    "DFTTest",
    "DFTTest_u16",
    "DFTTest_f16",
    "NLMeans",
    "NLMeans_u16",
    "NLMeans_f16",
    "BM3D",
    "BM3D_u16",
    "BM3D_f16",
    "BM3DColor",
    "BM3DColor_f16",
    "BM3DJoint",
    "EEDI3",
    "EEDI3H",
    "EEDI3AA",
    "EEDI3_f16",
    "EEDI3H_f16",
    "EEDI3AA_f16",
    "EEDI3_f16_mask",
    "EEDI3H_f16_mask",
    "NNEDI3",
    "NNEDI3_f16",
    "Model",
    "Model_f16",
    "Model_f32",
    "Model_chroma",
    "Model_sec_cb",
    "Box",
    "Box_f16",
    "Box_f32",
    "Deband",
    "Deband_f16",
    "Deband_f32",
    "Deband_stage",
    "Deband_nograin",
    "Deband_subset",
    "Repair",
    "Repair_f16",
    "Repair_f32",
    "RemoveGrain",
    "RemoveGrain_u8",
    "RemoveGrain_f16",
    "RemoveGrain_f32",
    "Median",
    "Median_u8",
    "Median_f16",
    "Median_f32",
    "Motion",
    "Motion_f16",
    "Motion_f32",
    "Motion_16",
    "Retinex",
    "Retinex_f16",
    "Retinex_f32",
    "DebandDetailMask",
    "DebandDetailMask_u8",
    "DebandDetailMask_f16",
    "DebandDetailMask_f32",
    "DeblockQED",
    "DeblockQED_f16",
    "DeblockQED_f32",
    "Deblock",
    "Deblock_u8",
    "Deblock_f16",
    "Deblock_f32",
    "Deblock_strips",
    "DCTFilter",
    "DCTFilter_u8",
    "DCTFilter_f16",
    "DCTFilter_f32",
    "EdgeCleaner",
    "EdgeCleaner_u8",
    "EdgeCleaner_f16",
    "EdgeCleaner_f32",
    "HQDering",
    "HQDering_u8",
    "HQDering_f16",
    "HQDering_f32",
    "Hysteresis",
    "Hysteresis_u8",
    "Hysteresis_f32",
    "FineSharp",
    "FineSharp_u8",
    "FineSharp_f16",
    "FineSharp_f32",
    "ContraSharp",
    "ContraSharp_u8",
    "ContraSharp_f16",
    "ContraSharp_f32",
    "ContraSharp_fine",
    "ContraDehalo",
    "ContraDehalo_u8",
    "ContraDehalo_f16",
    "ContraDehalo_f32",
    "Unsharpen",
    "Unsharpen_u8",
    "Unsharpen_f16",
    "Unsharpen_f32",
    "Unsharpen_wide",
    "Unsharpen_given",
    "FineDehalo",
    "FineDehalo_f16",
    "FineDehalo_f32",
    "Grainer",
    "Grainer_u8",
    "Grainer_f16",
    "Grainer_f32",
    "AddNoise",
    "AddNoise_u8",
    "AddNoise_f16",
    "AddNoise_f32",
    "BasedAA",
    "BasedAA_f16",
    "BasedAA_f32",
    "WNNM",
    "WNNM_u16",
    "WNNM_f16",
]

_SCRIPT = textwrap.dedent(f"""\
    import os
    import sys
    import vapoursynth as vs

    name = sys.argv[1]
    core = vs.core
    if hasattr(core, "bs"):
        src = core.bs.VideoSource({CLIP_PATH!r})
    else:
        src = core.ffms2.Source({CLIP_PATH!r})
    gs = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                             bits=32, fulls=True, fulld=True)
    g16 = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                             bits=16, fulls=True, fulld=True)
    gh = core.resize.Point(gs, format=vs.GRAYH)

    if name == "Bilateral":
        node = core.vsfeel.Bilateral(gs, sigma_spatial=3.0, sigma_color=0.05)
    elif name == "Bilateral_u16":
        # The u16 SSBOs take the StorageBuffer-class codegen that needs
        # storageBuffer16BitAccess; the SPIR-V 1.0 Uniform+BufferBlock form
        # would need the feature the core does not enable.
        node = core.vsfeel.Bilateral(g16, sigma_spatial=3.0, sigma_color=0.05)
    elif name == "Bilateral_f16":
        # Same StorageBuffer-class codegen for a float16_t element, plus the
        # narrowing store: an OpFConvert that must not declare a Float16
        # capability the logical device has not enabled.
        node = core.vsfeel.Bilateral(gh, sigma_spatial=3.0, sigma_color=0.05)
    elif name == "Bilateral_f16_plain":
        # The plain (non-LDS) half kernel, a separate SPIR-V module.
        node = core.vsfeel.Bilateral(gh, sigma_spatial=3.0, sigma_color=0.05,
                                     use_shared_memory=0)
    elif name == "Bilateral_x1":
        # The one-column shared kernel, a separate module reached only when the
        # two-column tile is rejected (same bindings, same descriptor set).
        # The cap must be in place before the plugin creates its device.
        os.environ["VSFEEL_LIMIT_SHARED_MEMORY"] = "24576"
        node = core.vsfeel.Bilateral(gs, sigma_spatial=8.0, sigma_color=0.15)
    elif name == "Bilateral_fast":
        node = core.vsfeel.Bilateral(g16, sigma_spatial=3.0, sigma_color=0.05, fast=1)
    elif name == "GaussBlur":
        node = core.vsfeel.GaussBlur(gs, sigma=2.0)
    elif name == "GaussBlurLarge":
        # sigma=30 is radius 89, so this is the two-pass path: the vertical and
        # the horizontal kernel, with the scratch and a barrier between them.
        node = core.vsfeel.GaussBlur(g16, sigma=30.0)
    elif name == "GaussBlur_f16":
        # The half variants stage float16_t SSBO elements, the same
        # StorageBuffer-class codegen the u16 case above covers, and the store
        # narrowing is an OpFConvert that must not declare a Float16 capability
        # the logical device has not enabled. The single pass.
        node = core.vsfeel.GaussBlur(gh, sigma=2.0)
    elif name == "GaussBlurLarge_f16":
        # The same half storage on the two-pass path.
        node = core.vsfeel.GaussBlur(gh, sigma=30.0)
    elif name == "DFTTest":
        node = core.vsfeel.DFTTest(gs, tbsize=3)
    elif name == "DFTTest_u16":
        # The integer slice layout in the padded plane and the u16 col2im
        # store: the u16 modules of the same three kernels.
        node = core.vsfeel.DFTTest(g16, tbsize=3)
    elif name == "DFTTest_f16":
        # The half variants stage float16_t slices in the padded plane and
        # narrow the col2im store: separate SPIR-V modules from the u16 pair,
        # with the same StorageBuffer-class codegen GaussBlur_f16 covers.
        node = core.vsfeel.DFTTest(gh, tbsize=3)
    elif name == "NLMeans":
        node = core.vsfeel.NLMeans(gs, d=2)
    elif name == "NLMeans_u16":
        # The integer compose path and the u16 finish store.
        node = core.vsfeel.NLMeans(g16, d=2)
    elif name == "NLMeans_f16":
        # Half storage end to end: the compose pass names the core's planes
        # through a float16_t PhysicalStorageBuffer reference (a capability
        # class no other half variant reaches), the temporal window is half,
        # and the finish store narrows.
        node = core.vsfeel.NLMeans(gh, d=2)
    elif name == "BM3D":
        node = core.vsfeel.BM3D(gs, sigma=0.7, radius=2, bm_range=16,
                                ps_range=7, block_step=4)
    elif name == "BM3D_u16":
        # The integer input path: the copy-and-widen kernel rides the
        # estimation kernel's descriptor set and push-constant block, and the
        # aggregation writes native samples into the output plane.
        node = core.vsfeel.BM3D(g16, sigma=0.7, radius=2, bm_range=16,
                                  ps_range=7, block_step=4)
    elif name == "BM3D_f16":
        # The half input path: the copy kernel widens float16_t on binding 0
        # with no gain or chroma neutral, and the aggregation narrows back to
        # float16_t on its own binding. Both are separate SPIR-V modules from
        # the u16 pair, and the narrowing store must not declare a Float16
        # capability the logical device has not enabled.
        node = core.vsfeel.BM3D(gh, sigma=0.7, radius=2, bm_range=16,
                                  ps_range=7, block_step=4)
    elif name == "BM3DColor":
        # Three per-plane entries live at once: separate source rings, estimate
        # stacks and witness regions, one aggregation dispatch per plane.
        yuv = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
        node = core.vsfeel.BM3D(yuv, sigma=[0.7, 0.5, 0.5], radius=2,
                                bm_range=2, ps_range=1, block_step=4)
    elif name == "BM3DColor_f16":
        # The same three entries on half samples: the 2-byte copy and store
        # paths run for the subsampled chroma planes too.
        yuvh = core.resize.Point(core.fmtc.bitdepth(src, bits=32, fulls=True,
                                                    fulld=True),
                                 format=vs.YUV420PH)
        node = core.vsfeel.BM3D(yuvh, sigma=[0.7, 0.5, 0.5], radius=2,
                                bm_range=2, ps_range=1, block_step=4)
    elif name == "BM3DJoint":
        # The joint 4:4:4 entry: one packed stack holding all three planes.
        yuv444 = core.resize.Bicubic(src, format=vs.YUV444PS)
        node = core.vsfeel.BM3D(yuv444, sigma=[0.7, 0.7, 0.7], radius=2,
                                bm_range=2, ps_range=1, block_step=4, chroma=1)
    elif name == "EEDI3":
        node = core.vsfeel.EEDI3(g16, field=1)
    elif name == "EEDI3H":
        node = core.vsfeel.EEDI3H(g16, field=1)
    elif name == "EEDI3AA":
        node = core.vsfeel.EEDI3AA(g16, field=3)
    elif name == "EEDI3_f16":
        # The half io set: native float16_t pad/transposed copies plus f32
        # arithmetic buffers and an OpFConvert store, without the Float16
        # capability (the sample is only ever a storage type here).
        node = core.vsfeel.EEDI3(gh, field=1)
    elif name == "EEDI3H_f16":
        # The same half pair on the horizontal kernels (xpose/compose), which
        # is a different set of modules from the vertical ones.
        node = core.vsfeel.EEDI3H(gh, field=1)
    elif name == "EEDI3AA_f16":
        # The fused chain's four sub-passes on half planes, including the
        # assemblev merge and the compose fuse.
        node = core.vsfeel.EEDI3AA(gh, field=3)
    elif name == "EEDI3_f16_mask":
        # A native GrayH mclip: the half maskpack/maskdilate modules read a
        # float16_t predicate directly (no conversion node).
        msk = core.resize.Point(core.std.BlankClip(
            format=vs.GRAY8, width=gh.width, height=gh.height,
            length=gh.num_frames), format=vs.GRAYH)
        node = core.vsfeel.EEDI3(gh, field=1, mclip=msk)
    elif name == "EEDI3H_f16_mask":
        # The horizontal half mask pair (maskpack + maskdilate_tr).
        msk = core.resize.Point(core.std.BlankClip(
            format=vs.GRAY8, width=gh.width, height=gh.height,
            length=gh.num_frames), format=vs.GRAYH)
        node = core.vsfeel.EEDI3H(gh, field=1, mclip=msk)
    elif name == "Box":
        node = core.vsfeel.Box(g16, width=630, height=354)
    elif name == "Box_f16":
        node = core.vsfeel.Box(gh, width=630, height=354)
    elif name == "Box_f32":
        node = core.vsfeel.Box(gs, width=630, height=354)
    elif name == "Deband":
        node = core.vsfeel.Deband(g16, iterations=2)
    elif name == "Deband_f16":
        # The half module: float16_t loads widened to f32, RTZ 16-bit stores.
        node = core.vsfeel.Deband(gh, iterations=2)
    elif name == "Deband_f32":
        node = core.vsfeel.Deband(gs, iterations=2)
    elif name == "Deband_stage":
        # The per-frame input copy and its barrier are off on this vendor by
        # default, so force the staging path the layer would otherwise miss.
        os.environ["VSFEEL_DEBAND_STAGE"] = "1"
        node = core.vsfeel.Deband(g16, iterations=2)
    elif name == "Deband_nograin":
        # The exact-load fix-up lives in the grain-off (and 8+ round) kernels.
        node = core.vsfeel.Deband(g16, iterations=2, grain=0)
    elif name == "Deband_subset":
        # A processed subset writes fresh GPU planes while the rest ride along
        # from the source frame (newVideoFrame2 plane sharing).
        yuv = core.resize.Bicubic(src, format=vs.YUV420P16)
        node = core.vsfeel.Deband(yuv, iterations=2, planes=[1, 2])
    elif name.startswith("Repair"):
        # One plane per kind of mode: ranks, opposite pairs and distances, on two
        # different input clips.
        fmt = dict(Repair=vs.YUV420P16, Repair_f16=vs.YUV420PH, Repair_f32=vs.YUV420PS)
        yuv = core.resize.Point(core.resize.Bicubic(src, format=vs.YUV420PS), format=fmt[name])
        node = core.vsfeel.Repair(yuv, core.std.FlipHorizontal(yuv), mode=[3, 8, 20])
    elif name.startswith(("RemoveGrain", "Median")):
        # Ragged, as the last group of a row then ends in its padding.
        fmt = dict(u8=vs.YUV420P8, f16=vs.YUV420PH, f32=vs.YUV420PS)
        fmt = fmt.get(name.partition("_")[2], vs.YUV420P16)
        yuv = core.resize.Point(core.resize.Bicubic(src, format=vs.YUV420PS), format=fmt)
        yuv = core.std.Crop(yuv, right=6, bottom=2)
        if name.startswith("Median"):
            node = core.vsfeel.Median(yuv, radius=[3, 2])
        else:
            node = core.vsfeel.RemoveGrain(yuv, mode=[3, 8, 15])
    elif name.startswith("Motion"):
        # Super, the search with its steps, Degrain, SCDetection, Compensate, and a mask, whose
        # frames ClipToProp asks for. Blocks of 16 have kernels of
        # their own, and refining in a filter of its own reads another clip's vectors.
        fmt = dict(Motion_f16=vs.YUV420PH, Motion_f32=vs.YUV420PS).get(name, vs.YUV420P16)
        yuv = core.resize.Point(core.resize.Bicubic(src, format=vs.YUV420PS), format=fmt)
        blk = 16 if name == "Motion_16" else 64
        sup = core.vsfeel.Super(yuv, blksize=blk, overlap=blk // 2)
        vectors = core.vsfeel.AnalyseMany(sup, radius=1, refine=0 if blk == 16 else 2)
        vectors = core.vsfeel.Recalculate(sup, vectors, blksize=8, overlap=4)
        node = core.vsfeel.SCDetection(core.vsfeel.Degrain(yuv, vectors), vectors)
        node = core.vsfeel.Compensate(node, sup, vectors)
        node = core.std.ClipToProp(node, core.vsfeel.OcclusionMask(vectors)[0])
    elif name.startswith("Retinex"):
        # Every pass once, with counters that the next one reads.
        node = core.vsfeel.Retinex(dict(Retinex=g16, Retinex_f16=gh, Retinex_f32=gs)[name])
    elif name.startswith("DebandDetailMask"):
        # The frame, the planes around the retinex and the marks of the next tile.
        # An 8 bit clip has wider planes in between than at both ends.
        g8 = core.resize.Point(gs, format=vs.GRAY8)
        clips = dict(DebandDetailMask=g16, DebandDetailMask_u8=g8, DebandDetailMask_f16=gh, DebandDetailMask_f32=gs)
        node = core.vsfeel.DebandDetailMask(clips[name])
    elif name.startswith("DeblockQED"):
        # Mixed and plain planes, of a picture that ends inside a block.
        fmt = dict(DeblockQED=vs.YUV420P16, DeblockQED_f16=vs.YUV420PH, DeblockQED_f32=vs.YUV420PS)
        yuv = core.resize.Bicubic(src, 634, 354, format=vs.YUV420PS)
        yuv = core.resize.Point(yuv, format=fmt[name])
        node = core.vsfeel.DeblockQED(yuv, chroma_mode=1)
    elif name.startswith(("Deblock", "DCTFilter")):
        # Luma only, for the reason that HQDering has, and ending inside a block.
        filter, _, io = name.partition("_")
        if io == "strips":  # the kernel for NVIDIA's GPUs
            os.environ["VSFEEL_LIMIT_VENDOR_ID"] = str(0x10DE)
        clip = dict(u8=core.resize.Point(gs, format=vs.GRAY8), f16=gh, f32=gs).get(io, g16)
        clip = core.std.Crop(clip, right=5, bottom=3)
        args = dict(quant=40) if filter == "Deblock" else dict(factors=[1, 1, 0, 0, 0, 0, 0, 0])
        node = getattr(core.vsfeel, filter)(clip, **args)
    elif name.startswith("AWarp"):
        # Luma only, for the reason that HQDering has.
        filter, _, io = name.partition("_")
        clip = dict(u8=core.resize.Point(gs, format=vs.GRAY8), f16=gh, f32=gs).get(io, g16)
        if filter == "AWarp":
            node = core.vsfeel.AWarp(clip, core.std.Sobel(clip), depth_h=60)
        else:
            # Two passes keep their mask for the next, the last one warps.
            node = core.vsfeel.AWarpSharp(clip, blur=4)
    elif name.startswith("EdgeCleaner"):
        # Three planes and every step: the chroma reads what the luma's pass writes.
        fmt = dict(EdgeCleaner=vs.YUV420P16, EdgeCleaner_u8=vs.YUV420P8,
                   EdgeCleaner_f16=vs.YUV420PH, EdgeCleaner_f32=vs.YUV420PS)
        yuv = core.resize.Point(core.resize.Bicubic(src, format=vs.YUV420PS), format=fmt[name])
        node = core.vsfeel.EdgeCleaner(yuv, hot=1, smode=1, planes=[0, 1, 2])
    elif name.startswith("HQDering"):
        # Luma only: with several planes the layer checks the first pass against the
        # buffers that the last one binds, and reports overlaps that are not there.
        g8 = core.resize.Point(gs, format=vs.GRAY8)
        clips = dict(HQDering=g16, HQDering_u8=g8, HQDering_f16=gh, HQDering_f32=gs)
        node = core.vsfeel.HQDering(clips[name])
    elif name.startswith("Hysteresis"):
        # Luma only, for the same reason.
        g8 = core.resize.Point(gs, format=vs.GRAY8)
        edges = core.std.Prewitt(dict(Hysteresis=g16, Hysteresis_u8=g8, Hysteresis_f32=gs)[name])
        node = core.vsfeel.Hysteresis(core.std.Median(edges), edges)
    elif name.startswith("Unsharpen"):
        kind = name.partition("_")[2]
        clip = dict(u8=core.resize.Point(gs, format=vs.GRAY8), f16=gh, f32=gs).get(kind, g16)
        blur = core.std.Convolution(g16, [1] * 9)
        args = dict(wide=dict(sigma=30.0), given=dict(blur=blur)).get(kind, dict())
        node = core.vsfeel.Unsharpen(clip, **args)
    elif name.startswith(("FineSharp", "Contra")):
        fmt = dict(u8=vs.GRAY8, f16=vs.GRAYH, f32=vs.GRAYS).get(name.split("_")[-1], vs.GRAY16)
        gray = core.resize.Point(gs, format=fmt)
        if name.startswith("Fine"):
            node = core.vsfeel.FineSharp(gray)
        else:
            flt = core.std.Convolution(gray, [1] * 9)
            if name.startswith("ContraDehalo"):
                node = core.vsfeel.ContraDehalo(flt, gray)
            else:
                node = core.vsfeel.ContraSharp(flt, gray, fine=name.endswith("fine"))
    elif name.startswith("FineDehalo"):
        clips = dict(FineDehalo=g16, FineDehalo_f16=gh, FineDehalo_f32=gs)
        node = core.vsfeel.FineDehalo(clips[name])
    elif name.startswith("Grainer"):
        # Luma only, for the same reason. Each depth with other kinds and options.
        g8 = core.resize.Point(gs, format=vs.GRAY8)
        clip, kwargs = dict(
            Grainer=(g16, dict(scale=1.7, temporal=[0.3, 1], luma_scaling=8)),
            Grainer_u8=(g8, dict(type="simplex", norm_brightness=1)),
            Grainer_f16=(gh, dict(type="poisson", scale=3, sharp=60)),
            Grainer_f32=(gs, dict(type="perlin", temporal=[0.3, 2])),
        )[name]
        node = core.vsfeel.Grainer(clip, 4, **kwargs)
    elif name.startswith("AddNoise"):
        g8 = core.resize.Point(gs, format=vs.GRAY8)
        clip, kind = dict(
            AddNoise=(g16, 4), AddNoise_u8=(g8, 0), AddNoise_f16=(gh, 4), AddNoise_f32=(gs, 3)
        )[name]
        node = core.vsfeel.AddNoise(clip, var=4, type=kind)
    elif name.startswith("BasedAA"):
        node = core.vsfeel.BasedAA(dict(BasedAA=g16, BasedAA_f16=gh, BasedAA_f32=gs)[name])
    elif name == "WNNM":
        node = core.vsfeel.WNNM(gs, sigma=3.0, radius=0)
    elif name == "WNNM_u16":
        node = core.vsfeel.WNNM(g16, sigma=3.0, radius=0)
    elif name == "WNNM_f16":
        node = core.vsfeel.WNNM(gh, sigma=3.0, radius=0)
    elif name == "NNEDI3":
        node = core.vsfeel.NNEDI3(g16, field=1)
    elif name == "NNEDI3_f16":
        node = core.vsfeel.NNEDI3(gh, field=1)
    elif name == "Model":
        node = core.vsfeel.Model(g16, {network_file("C", 16)!r})
    elif name == "Model_f16":
        node = core.vsfeel.Model(gh, {network_file("C", 32)!r})
    elif name == "Model_f32":
        node = core.vsfeel.Model(gs, {network_file("R", 64)!r})
    elif name == "Model_chroma":
        yuv444 = core.resize.Point(src, format=vs.YUV444P16)
        node = core.vsfeel.Model(yuv444, {network_file("R", 64, 3, 2)!r})
    elif name == "Model_sec_cb":
        os.environ["VSFEEL_ARTCNN_SEC_CB"] = "1"
        os.environ["VSFEEL_ARTCNN_STRIP_H"] = "64"
        node = core.vsfeel.Model(g16, {network_file("C", 32)!r})
    else:
        raise SystemExit("unknown filter %r" % name)

    for n in (0, 3, 7):
        node.get_frame(n)
    print("VALIDATION OK", flush=True)
""")


@pytest.mark.parametrize("filter_name", FILTERS)
def test_validation_layer_smoke(filter_name):
    env = {**os.environ, "VK_INSTANCE_LAYERS": _LAYER, "VK_LOADER_DEBUG": "layer", "MANGOHUD": "0"}
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, filter_name],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    stdout, stderr = proc.stdout, proc.stderr
    tail = "--- stdout tail ---\n%s\n--- stderr tail ---\n%s" % (stdout[-2000:], stderr[-2000:])

    if not any("Insert instance layer" in line and _LAYER in line for line in stderr.splitlines()):
        pytest.skip(f"{_LAYER} is not installed")

    assert proc.returncode == 0 and "VALIDATION OK" in stdout, (
        f"{filter_name} failed to evaluate under the validation layer\n{tail}"
    )

    hits = [
        line
        for line in stdout.splitlines() + stderr.splitlines()
        if "Validation Error" in line or "VUID" in line
    ]
    assert not hits, (
        f"{filter_name}: {len(hits)} validation-layer message(s):\n"
        + "\n".join(hits[:10])
        + "\n"
        + tail
    )


@pytest.mark.parametrize(
    "filter_name,kwargs",
    [
        ("Bilateral", {}),
        ("GaussBlur", {}),
        ("DFTTest", {}),
        ("NLMeans", {}),
        ("BM3D", {}),
        ("EEDI3", {"field": 1}),
        ("EEDI3H", {"field": 1}),
        ("EEDI3AA", {"field": 3}),
        ("NNEDI3", {"field": 1}),
        ("Model", {"network_path": network_file("C", 16)}),
        ("WNNM", {}),
        ("Box", {"width": 32, "height": 16}),
        ("Deband", {}),
        ("Repair", {}),
        ("RemoveGrain", {"mode": 1}),
        ("Median", {}),
        ("Retinex", {}),
        ("DeblockQED", {}),
        ("Deblock", {}),
        ("DCTFilter", {"factors": [1, 1, 0, 0, 0, 0, 0, 0]}),
        ("EdgeCleaner", {}),
        ("HQDering", {}),
        ("Hysteresis", {}),
        ("FineSharp", {}),
        ("FineDehalo", {}),
        ("Grainer", {"strength": 4}),
        ("AddNoise", {}),
        ("BasedAA", {}),
    ],
)
def test_variable_format_clips_are_rejected(filter_name, kwargs):
    """A variable-format clip has no single format to validate at creation.

    Box must name the format, not the bitdepth: its check used to share one
    message with the depth/family test, so a variable clip reported a bitdepth
    problem it did not have.
    """
    core = vs.core
    clip = core.std.Splice(
        [
            core.std.BlankClip(format=vs.GRAYS, width=64, height=64, length=2),
            core.std.BlankClip(format=vs.GRAY16, width=64, height=64, length=2),
        ],
        mismatch=1,
    )
    assert clip.format.color_family == vs.UNDEFINED
    if filter_name in ("Repair", "Hysteresis"):
        kwargs = {"repair" if filter_name == "Repair" else "clipb": clip}
    expected = "constant format" if filter_name == "Box" else "constant format|bitdepth"
    with pytest.raises(vs.Error, match=expected):
        getattr(core.vsfeel, filter_name)(clip, **kwargs)


_LEAK_SCRIPT = textwrap.dedent("""\
    import sys

    import vapoursynth as vs

    core = vs.core
    clip = core.std.BlankClip(width=640, height=360, format=vs.GRAY16, length=2)
    name = sys.argv[1]
    try:
        if name == "EEDI3":
            core.vsfeel.EEDI3(clip, field=1, mdis=5, nrad=1, hp=1)
        elif name == "NNEDI3":
            core.vsfeel.NNEDI3(clip, field=1, nsize=3, nns=3)
        else:
            raise SystemExit("unknown filter %r" % name)
    except vs.Error:
        pass
    else:
        raise SystemExit("creation should have failed under the forced limit")
    print("LEAK OK", flush=True)
""")

# The knob that makes a *later* kernel fail, after the earlier ones were built:
# EEDI3's hpfill is fixed at 256 invocations while its row and vcheck kernels fit
# 128 (a simulated device: no 1.4 driver reports it), and NNEDI3's
# predictor needs 8 KiB after the prescreen, which needs none.
_LEAK_LIMITS = {
    "EEDI3": {"VSFEEL_LIMIT_INVOCATIONS": "128"},
    "NNEDI3": {"VSFEEL_LIMIT_SHARED_MEMORY": "4096"},
}


@pytest.mark.parametrize("filter_name", ["EEDI3", "NNEDI3"])
def test_failed_creation_does_not_leak_pipelines(filter_name):
    """A creation that fails partway must destroy the pipelines it already made.

    Both cases simulate a device no Vulkan 1.4 driver reports: NNEDI3 with 4 KiB
    of workgroup memory loses the predictor after the prescreen was built, and
    EEDI3 with 128 invocations loses hpfill after row and vcheck were.
    Either way an abandoned partial set is exactly the pipelines already
    built -- which the validation layer names at ``vkDestroyDevice``
    (``VUID-vkDestroyDevice-device-05137``).
    """
    env = {
        **os.environ,
        "VK_INSTANCE_LAYERS": _LAYER,
        "VK_LOADER_DEBUG": "layer",
        **_LEAK_LIMITS[filter_name],
        "MANGOHUD": "0",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _LEAK_SCRIPT, filter_name],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    stdout, stderr = proc.stdout, proc.stderr
    tail = "--- stdout tail ---\n%s\n--- stderr tail ---\n%s" % (stdout[-2000:], stderr[-2000:])

    if not any("Insert instance layer" in line and _LAYER in line for line in stderr.splitlines()):
        pytest.skip(f"{_LAYER} is not installed")

    assert proc.returncode == 0 and "LEAK OK" in stdout, (
        f"the failing {filter_name} creation did not reach its own error path\n{tail}"
    )

    hits = [
        line
        for line in stdout.splitlines() + stderr.splitlines()
        if "not been destroyed" in line or "05137" in line
    ]
    assert not hits, (
        f"a failed {filter_name} creation leaked Vulkan objects:\n"
        + "\n".join(hits[:10])
        + "\n"
        + tail
    )
