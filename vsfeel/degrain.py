"""``feel_degrain`` and ``feel_clamp``: ``vsdenoise.mc_degrain`` and ``mc_clamp`` kept on the GPU.

Usage:

    from vsfeel import feel_degrain

    denoised = feel_degrain(clip, tr=2, blksize=64, refine=3)

Same arguments, defaults and output as ``mc_degrain``. ``core.vsfeel.Super``,
``AnalyseMany`` and ``Degrain`` do the work; the clip is uploaded once and stays on
the GPU after that. They are a port of MVUtensils.

``prefilter_to_full_range`` makes the clip that the motion is searched in by default.
"""

# Part of this is from vs-jetpack (https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack),
# Copyright (c) 2020 - 2025 Jaded-Encoding-Thaumaturgy, MIT License. The text is in
# THIRD-PARTY-LICENSES.

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import vapoursynth as vs
    from jetpytools import FuncExcept

__all__ = ["feel_clamp", "feel_degrain", "prefilter_to_full_range"]

import numpy as np
from jetpytools import CustomValueError, KwargsNotNone, fallback, normalize_seq, to_arr
from vsdenoise import MVToolsPreset
from vsdenoise import prefilter_to_full_range as reference
from vsexprtools import ExprOp, ExprVars, combine_expr
from vstools import Planes, check_ref_clip, core, normalize_planes, scale_delta, vs

from ._expr import expr
from .vsaa import ensure_resident

# What mc_degrain takes from a preset, and what AnalyseMany's own refinement steps
# take over from the search.
SUPER = ("sharp", "rfilter", "pelclip")
SHARED = ("mvlambda", "pnew", "satd")
RECALCULATE = (*SHARED, "search", "smooth", "searchparam", "meander")
ANALYZE = (
    *(*SHARED, "search", "searchparam", "pelsearch", "lsad", "plevel", "globalmv"),
    *("pzero", "pglobal"),
    *("badsad", "badrange", "meander", "trymany"),
)


def prefilter_to_full_range(
    clip: vs.VideoNode, slope: float = 2.0, smooth: float = 0.0625, func: FuncExcept | None = None
) -> vs.VideoNode:
    """Same as ``vsdenoise.prefilter_to_full_range``, on the GPU.

    Converts a clip to full range and amplifies its dark areas, so that differences
    count more there when motion is searched in it.

    It changes every sample on its own, so for integers a table of the reference's
    results is exact.

    Args:
        clip: Gray or YUV clip.
        slope: How much the dark areas are amplified. 1 only converts the range.
        smooth: Length of the transition from them to the rest.
        func: Function named in the reference's errors.

    Returns:
        The clip in full range, on the GPU.
    """
    fmt = clip.format
    constant = fmt.id and clip.width and clip.height

    # A table of 32 bits is too large, and neither std.Lut nor std.Expr takes a clip whose
    # size changes. The reference takes such a clip only from the CPU.
    if not constant or (fmt.sample_type is vs.INTEGER and fmt.bits_per_sample > 16):
        node = core.std.GPUDownload(clip) if clip.gpu_resident else clip
        return ensure_resident(reference(node, slope, smooth, func))

    if fmt.sample_type is vs.FLOAT:
        reference(core.std.BlankClip(clip, 8, 8, length=1), slope, smooth, func)  # its checks
        x, k, end = "x 0 max 1 min", (slope - 1) * smooth, 1 + smooth
        luma = f"{k} {end} {end * smooth} {x} {smooth} + / - * {x} {1 - k} * +"
        return expr([ensure_resident(clip)], luma, planes=0).std.SetFrameProps(_Range=1)

    values = np.arange(1 << fmt.bits_per_sample).reshape(-1, 256)

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        f = f.copy()
        for plane in range(fmt.num_planes):
            np.asarray(f[plane])[:] = values
        return f

    full = fmt.replace(subsampling_w=0, subsampling_h=0)
    ramp = core.std.BlankClip(None, *values.shape[::-1], full, 1, keep=True)
    ramp = core.std.CopyFrameProps(core.std.ModifyFrame(ramp, ramp, fill), clip[0])
    clip = ensure_resident(clip)

    with reference(ramp, slope, smooth, func).get_frame(0) as f:
        for plane in range(fmt.num_planes):
            table = np.asarray(f[plane])
            if (table != values).any():
                clip = core.std.Lut(clip, plane, table.ravel().tolist())

    return clip.std.SetFrameProps(_Range=1)


def _super_for(clip: vs.VideoNode, made: list[int], **args: Any) -> vs.VideoNode:
    """The super clip that goes with vectors whose ``FeelVectors`` property is ``made``."""
    return core.vsfeel.Super(
        clip,
        blksize=made[5:7],
        overlap=made[7:9],
        pad=made[9:11],
        pel=made[11],
        onelevel=True,
        **args,
    )


def feel_degrain(
    clip: vs.VideoNode,
    vectors: vs.VideoNode | None = None,
    prefilter: vs.VideoNode | Callable[[vs.VideoNode], vs.VideoNode] | None = None,
    mfilter: vs.VideoNode | Callable[[vs.VideoNode], vs.VideoNode] | None = None,
    preset: Mapping[str, Any] = MVToolsPreset.HQ_SAD,
    tr: int = 1,
    blksize: int | tuple[int, int] = 16,
    overlap_div: int | tuple[int, int] = 2,
    refine: int = 1,
    thsad: int | tuple[int, int] = 400,
    thsad2: int | tuple[int, int] | None = None,
    thsad_recalc: int | None = None,
    limit: float | tuple[float, float] | None = None,
    thscd: int | tuple[int | None, float | None] | None = None,
    export_globals: bool = False,
    planes: Planes = None,
) -> vs.VideoNode | tuple[vs.VideoNode, vs.VideoNode]:
    """Same as ``vsdenoise.mc_degrain``, on the GPU.

    Averages each block of the frame with the blocks it moved from and to in the
    frames before and after, which removes noise and keeps moving detail.

    Args:
        clip: Source clip, 8 to 16 bits or float.
        vectors: Motion vectors from an earlier call with ``export_globals``. The
            search is skipped then.
        prefilter: Clip, or a function that makes one, to search the motion in.
        mfilter: The same for what is used where no good match was found.
        preset: Defaults for the search, as for ``mc_degrain``.
        tr: How many frames before and after are averaged.
        blksize: Block size of the search. Larger blocks are less sensitive to
            noise and faster, but less accurate.
        overlap_div: Which part of a block overlaps the next one: 2 is a half, the
            most there is, and 0 is none.
        refine: How often the vectors are refined with blocks of half the size, down to
            8x8. With ``blksize=8`` it has to be 0.
        thsad: Blocks that differ more than this are not averaged. One value, or
            one for luma and one for chroma.
        thsad2: The same for the frames furthest away. Defaults to ``thsad``.
        thsad_recalc: Blocks that differ more than this are searched again when
            the vectors are refined. Defaults to half of ``thsad``.
        limit: Largest change of a pixel, on the 8-bit scale.
        thscd: How much a block has to differ to count as changed, and the
            percentage of changed blocks that makes a scene change.
        export_globals: Also return the motion vectors, for ``vectors``.
        planes: Planes to process.

    Returns:
        The denoised clip, on the GPU. With ``export_globals`` a tuple of it and the
        motion vectors.
    """
    clip = ensure_resident(clip)
    args = {
        key: dict(preset.get(f"{key}_args") or {})
        for key in ("super", "analyze", "recalculate", "degrain")
    }

    def pick(kind: str, names: tuple[str, ...]) -> dict[str, Any]:
        return KwargsNotNone({name: args[kind].get(name) for name in names})

    if vectors is None:
        search = preset.get("search_clip") if prefilter is None else prefilter

        if callable(search):
            call = partial(search)  # opens up a partial, as in QTGMC's preset
            if call.func is reference:
                call = partial(prefilter_to_full_range, *call.args, **call.keywords)
            search = call(clip)

        search = ensure_resident(clip if search is None else search)
        blocks, divs = normalize_seq(blksize, 2), normalize_seq(overlap_div, 2)
        smallest = min(blocks)
        if smallest >= 8 and refine > (most := smallest.bit_length() - 4):
            raise CustomValueError(
                f'"refine" must be at most {most} with blocks of {smallest}: each step halves '
                "them, and the search stops at 8x8 (mc_degrain goes on to 4x4).",
                feel_degrain,
                refine,
            )
        chroma = preset.get("chroma")
        chroma = True if chroma is None else chroma
        thsad_recalc = round(to_arr(thsad)[0] / 2) if thsad_recalc is None else thsad_recalc

        def grid() -> dict[str, list[int]]:
            overlap = [b // div if div else 0 for b, div in zip(blocks, divs, strict=True)]
            return {"blksize": blocks, "overlap": overlap}

        analyze, again = pick("analyze", ANALYZE), pick("recalculate", RECALCULATE)

        def make_super(onelevel: bool = False) -> vs.VideoNode:
            return core.vsfeel.Super(
                search,
                pad=[fallback(p, 16) for p in normalize_seq(preset.get("pad"), 2)],
                pel=fallback(preset.get("pel"), 2),
                onelevel=onelevel,
                **grid(),
                **pick("super", SUPER),
            )

        sup = make_super()
        halves = divs == [2, 2]
        built_in = (
            halves
            and again.get("smooth", True)
            and again.get("search", 2) == 2
            and again.get("searchparam", 2) == 2
            and all(again.get(k) == analyze.get(k) for k in SHARED)
        )

        vectors = core.vsfeel.AnalyseMany(
            sup,
            radius=tr,
            chroma=chroma,
            refine=refine if built_in else 0,
            thsad=thsad_recalc,
            **grid(),
            **analyze,
        )

        for _ in range(0 if built_in else refine):
            blocks = [b // 2 for b in blocks]
            # As mc_degrain: vectors may lead as far as each step's own super goes.
            sup = make_super(onelevel=True)
            vectors = core.vsfeel.Recalculate(
                sup, vectors, thsad=thsad_recalc, chroma=chroma, **grid(), **again
            )

    limit = args["degrain"].pop("limit", None) if limit is None else limit
    limits = limit and [
        scale_delta(v, 8, clip) if isfinite(v) else v for v in normalize_seq(limit, 2)
    ]
    thscd1, thscd2 = thscd if isinstance(thscd, tuple) else (thscd, None)

    # Degrain takes the moved pictures from a super clip where it cannot make them itself,
    # as with other overlaps than half. It has to fit the vectors.
    with vectors.get_frame(0) as f:
        sup = _super_for(clip, list(f.props["FeelVectors"]), **pick("super", SUPER))

    degrained = core.vsfeel.Degrain(
        clip,
        vectors,
        **args["degrain"]
        | KwargsNotNone(
            radius=tr,
            thsad=thsad,
            thsad2=thsad2,
            planes=normalize_planes(clip, planes),
            limit=limits,
            thscd1=thscd1,
            thscd2=thscd2,
            center=mfilter(clip) if callable(mfilter) else mfilter,
            super=sup,
        ),
    )

    return (degrained, vectors) if export_globals else degrained


def feel_clamp(
    flt: vs.VideoNode,
    src: vs.VideoNode,
    vectors: vs.VideoNode,
    clamp: float | tuple[float, float] = 0,
    tr: int | None = None,
    thsad: int | None = None,
    time: float | None = None,
    thscd: int | tuple[int | None, float | None] | None = None,
) -> vs.VideoNode:
    """Same as ``vsdenoise.mc_clamp``, on the GPU and with vsfeel's motion vectors.

    Limits a filtered clip to the range that the source has at the same position in
    this frame and, moved along with the motion, in the frames around it.

    Args:
        flt: Filtered clip.
        src: Source clip, in the same format.
        vectors: Motion vectors of the source, from ``feel_degrain`` with
            ``export_globals`` or from ``core.vsfeel.AnalyseMany``.
        clamp: How far the result may leave the range, on the 8-bit scale. One value,
            or one for below and one for above.
        tr: How many frames before and after count. Defaults to all in ``vectors``.
        thsad: Blocks that differ more than this are not moved. The source's own block
            counts in their place.
        time: How far blocks are moved, in percent of their motion.
        thscd: How much a block has to differ to count as changed, and the percentage
            of changed blocks that makes a scene change.

    Returns:
        The limited clip, on the GPU.
    """
    check_ref_clip(src, flt, feel_clamp)
    made = None
    if isinstance(vectors, vs.VideoNode):
        with vectors.get_frame(0) as f:
            made = f.props.get("FeelVectors")
    if made is None:
        raise CustomValueError(
            "The vectors must come from feel_degrain(export_globals=True) or core.vsfeel.",
            feel_clamp,
        )

    made = list(made)
    radius = (made[19] + 1) // 2
    tr = radius if tr is None else tr
    if not 1 <= tr <= min(radius, 12):  # std.Expr takes 26 clips
        raise CustomValueError(f"tr must be between 1 and {min(radius, 12)} here.", feel_clamp, tr)

    flt, src = ensure_resident(flt), ensure_resident(src)
    thscd1, thscd2 = thscd if isinstance(thscd, tuple) else (thscd, None)
    moved = core.vsfeel.Compensate(
        src,
        _super_for(src, made, sharp=made[18]),
        vectors,
        interleave=0,
        **KwargsNotNone(thsad=thsad, time=time, thscd1=thscd1, thscd2=thscd2),
    )
    moved = moved[: 2 * tr] if isinstance(moved, list) else [moved]

    names = ExprVars(1, len(moved) + 2)
    low, high = (combine_expr(names, op).to_str() for op in (ExprOp.MIN, ExprOp.MAX))
    under, over = (scale_delta(v, 8, src) for v in normalize_seq(clamp, 2))
    return expr([flt, src, *moved], f"x {high} {over} + min {low} {under} - max")
