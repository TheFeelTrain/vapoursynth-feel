"""``feel_degrain``: ``vsdenoise.mc_degrain`` kept on the GPU.

Usage:

    from vsfeel import feel_degrain

    denoised = feel_degrain(clip, tr=2, blksize=64, refine=3)

Same arguments, defaults and output as ``mc_degrain``. ``core.vsfeel.Super``,
``AnalyseMany`` and ``Degrain`` do the work; the clip is uploaded once and stays on
the GPU after that. They are a port of MVUtensils.
"""

# Part of this is from vs-jetpack (https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack),
# Copyright (c) 2020 - 2025 Jaded-Encoding-Thaumaturgy, MIT License. The text is in
# THIRD-PARTY-LICENSES.

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_degrain"]

import numpy as np
from jetpytools import KwargsNotNone, fallback, normalize_seq, to_arr
from vsdenoise import MVToolsPreset, prefilter_to_full_range
from vstools import Planes, core, normalize_planes, scale_delta, vs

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


def _full_range(clip: vs.VideoNode) -> vs.VideoNode:
    """``prefilter_to_full_range`` on the GPU.

    It changes every sample on its own, so for integers a table of the
    reference's results is exact.
    """
    fmt = clip.format

    if fmt.sample_type is vs.FLOAT:
        x = "x 0 max 1 min"
        luma = f"0.0625 1.0625 0.06640625 {x} 0.0625 + / - * {x} 0.9375 * +"
        return expr([clip], luma, planes=0).std.SetFrameProps(_Range=1)

    values = np.arange(1 << fmt.bits_per_sample).reshape(-1, 256)

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        f = f.copy()
        for plane in range(fmt.num_planes):
            np.asarray(f[plane])[:] = values
        return f

    full = fmt.replace(subsampling_w=0, subsampling_h=0)
    ramp = core.std.BlankClip(None, *values.shape[::-1], full, 1, keep=True)
    ramp = core.std.CopyFrameProps(core.std.ModifyFrame(ramp, ramp, fill), clip[0])

    with prefilter_to_full_range(ramp).get_frame(0) as f:
        for plane in range(fmt.num_planes):
            clip = core.std.Lut(clip, plane, np.asarray(f[plane]).ravel().tolist())

    return clip.std.SetFrameProps(_Range=1)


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

    Averages each block of the picture with the blocks it moved from and to in the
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
        refine: How often the vectors are refined with blocks of half the size.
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

        if search is prefilter_to_full_range:
            search = _full_range(clip)
        elif callable(search):
            search = search(clip)

        search = ensure_resident(clip if search is None else search)
        blocks, divs = normalize_seq(blksize, 2), normalize_seq(overlap_div, 2)
        chroma = preset.get("chroma")
        chroma = True if chroma is None else chroma
        thsad_recalc = round(to_arr(thsad)[0] / 2) if thsad_recalc is None else thsad_recalc

        def grid() -> dict[str, list[int]]:
            overlap = [b // div if div else 0 for b, div in zip(blocks, divs, strict=True)]
            return {"blksize": blocks, "overlap": overlap}

        analyze, again = pick("analyze", ANALYZE), pick("recalculate", RECALCULATE)

        def make_super() -> vs.VideoNode:
            return core.vsfeel.Super(
                search,
                pad=[fallback(p, 16) for p in normalize_seq(preset.get("pad"), 2)],
                pel=fallback(preset.get("pel"), 2),
                **grid(),
                **pick("super", SUPER),
            )

        sup = make_super()
        # With half overlaps one super clip serves every block size.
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
            sup = sup if halves else make_super()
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
        made = list(f.props["FeelVectors"])[5:12]
    sup = core.vsfeel.Super(
        clip,
        blksize=made[:2],
        overlap=made[2:4],
        pad=made[4:6],
        pel=made[6],
        onelevel=True,
        **pick("super", SUPER),
    )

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
