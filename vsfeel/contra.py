"""``feel_contrasharpening`` and ``feel_sharp``: vs-jetpack's contra sharpening on the GPU.

Usage:

    from vsfeel import feel_contrasharpening

    out = feel_contrasharpening(denoised, src, sharp=fine_sharp)

Same parameters as ``vsrgtools.contrasharpening``. Both clips are uploaded once
and every stage after it stays in VRAM. ``sharp=fine_sharp`` recognises
vs-jetpack's sharpener and runs the resident equivalent instead of calling it
(which would come back on the host); pass ``vsfeel.feel_sharp``, a clip, or
any callable that stays on the device to skip that check.

Every stage is a core filter with a compute path -- ``std.Convolution`` for the
binomial blurs, ``std.Median`` for the 3x3 median, ``std.MakeDiff``,
``std.Merge``/``MergeDiff`` and ``std.Expr`` -- except ``repair``, which clamps a
pixel to an order statistic of its reference's 3x3 neighbourhood. ``core.std``
has no rank selection (``std.Median`` only ever yields the middle one), so that
one stage is ``core.vsfeel.Repair``: zsmooth's square order statistics ported to
a compute kernel, mirroring at the frame edge like the reference.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_contrasharpening", "feel_sharp"]

from jetpytools import CustomValueError
from vstools import (
    Planes,
    Range,
    check_ref_clip,
    core,
    get_neutral_value,
    get_peak_value,
    normalize_planes,
    scale_delta,
    vs,
)

from ._expr import expr
from .vsaa import ensure_resident


def _check_format(clip: vs.VideoNode, func: Callable[..., Any]) -> None:
    """The depths the Repair kernel takes, with a message naming the remedy."""
    fmt = clip.format
    supported = (fmt.sample_type is vs.FLOAT and fmt.bits_per_sample in (16, 32)) or (
        fmt.sample_type is vs.INTEGER and fmt.bits_per_sample == 16
    )

    if not supported:
        raise CustomValueError("the resident path runs on u16, f16 and f32 input", func, fmt)


def _repair(clip: vs.VideoNode, ref: vs.VideoNode, mode: Any, planes: Planes) -> vs.VideoNode:
    """``vsrgtools.repair``, through the compute kernel."""
    modes = list(mode) if isinstance(mode, (list, tuple)) else [mode]

    return core.vsfeel.Repair(clip, ref, mode=modes, planes=planes)


def _binom(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """``BlurMatrix.BINOMIAL(radius=1, mode=HV)`` through the GPU convolution."""
    return core.std.Convolution(clip, [1, 2, 1], divisor=0, mode="hv", planes=planes)


def _box_blur(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """``box_blur(radius=1)``: a 3x3 mean in one pass.

    vszip's box blur rounds each of its two passes to the sample type and
    ``std.BoxBlur`` rounds up, so neither is the exact mean; the 3x3
    convolution divides the exact 9-tap sum once and lands within one code of
    the reference (measured 22879 pixels, against 150736 for ``std.BoxBlur``),
    which is the smallest deviation available without a kernel of its own.
    """
    return core.std.Convolution(clip, [1] * 9, divisor=9, mode="s", planes=planes)


def _median(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """``median_blur(radius=1)``: zsmooth's 3x3 median, on the device."""
    return core.std.Median(clip, planes=planes)


def _cstr(sstr: float, cstr: float | None) -> float:
    """``fine_sharp``'s strength curve, the same cubic spline the reference fits."""
    if cstr is not None:
        return float(cstr)

    from scipy import interpolate

    spline = interpolate.CubicSpline(
        (0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 8.0, 255.0),
        (0, 0.1, 0.6, 0.9, 1.0, 1.09, 1.15, 1.19, 1.249, 1.5),
    )

    return float(spline(sstr).item(0))


def _merge_weights(clip: vs.VideoNode, weight: Any, planes: Planes) -> list[float]:
    """One weight per plane: ``weight`` where processed, 0 elsewhere."""
    selected = normalize_planes(clip, planes)

    return [float(weight) if p in selected else 0.0 for p in range(clip.format.num_planes)]


def feel_sharp(
    clip: vs.VideoNode,
    mode: int = 0,
    sstr: float = 2.0,
    cstr: float | None = None,
    xstr: float = 0.19,
    lstr: float = 1.49,
    pstr: float = 1.272,
    ldmp: float | None = None,
    hdmp: float = 0.01,
    planes: Planes = None,
) -> vs.VideoNode:
    """``vsrgtools.fine_sharp`` with every stage on the device.

    ``mode``, ``sstr``, ``cstr``, ``xstr``, ``lstr``, ``pstr``, ``ldmp``, ``hdmp``
    and ``planes`` mean what they mean there. The output matches the reference to
    within two codes on u16, a couple of half steps on f16 and a float ulp on
    f32: vszip's two-pass box blur and this one-pass 3x3 mean round a window
    differently, and nothing else differs.
    """
    _check_format(clip, feel_sharp)

    selected = normalize_planes(clip, planes)
    num = clip.format.num_planes

    if mode not in (0, 1):
        raise NotImplementedError("fine_sharp mode must be 0 or 1")

    if ldmp is None:
        ldmp = sstr + 0.1

    cstr_value = _cstr(sstr, cstr)

    clip = ensure_resident(clip)

    if mode == 0:
        blurred = _median(_binom(clip, selected), selected)
    else:
        blurred = _binom(_median(clip, selected), selected)

    peak = float(get_peak_value(clip, range_in=Range.FULL))
    range_size = peak if clip.format.sample_type is vs.FLOAT else peak + 1.0
    neutral = float(get_neutral_value(clip))

    sharp = clip

    if sstr:
        # The nonlinear sharpen, transcribed term for term from the reference so
        # the string differs only in the substituted tokens.
        sharpen = (
            f"x y = x x x y - {range_size} 256 / / dup dup dup abs {lstr} / {1.0 / pstr} pow "
            f"swap3 abs {hdmp} + / swap dup * dup {ldmp} + / * * {scale_delta(sstr, 8, clip)} * + ?"
        )
        sharp = expr([clip, blurred], [sharpen] * num, selected)

    if cstr_value:
        diff = expr([clip, sharp], [f"x y - {cstr_value} * {neutral} +"] * num, selected)
        sharp = core.std.MergeDiff(sharp, _binom(diff, selected), selected)

    if xstr:
        boxed = _box_blur(sharp, selected)
        xysharp = expr([sharp, boxed], "x x y - 9.9 * +", selected)
        rpsharp = _repair(xysharp, sharp, 12, selected)
        sharp = core.std.Merge(sharp, rpsharp, _merge_weights(sharp, xstr, selected))

    return sharp


def _resident_sharp(sharp: Any) -> Callable[[vs.VideoNode], vs.VideoNode] | None:
    """The resident equivalent of vs-jetpack's ``fine_sharp``, or ``None``.

    ``contrasharpening`` is normally called as ``sharp=fine_sharp``. Calling
    that here would run the whole CPU chain and hand back a host frame, so the
    reference function (and a partial of it) is swapped for the resident copy
    with the caller's arguments.
    """
    try:
        from vsrgtools import fine_sharp as reference
    except ImportError:  # pragma: no cover - vs-jetpack is an optional extra
        return None

    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = {}

    if isinstance(sharp, functools.partial):
        args, kwargs = sharp.args, dict(sharp.keywords or {})
        sharp = sharp.func

    if sharp is not reference:
        return None

    return lambda clip: feel_sharp(clip, *args, **kwargs)


def feel_contrasharpening(
    flt: vs.VideoNode,
    src: vs.VideoNode,
    radius: int = 1,
    sharp: vs.VideoNode | Callable[..., vs.VideoNode] | None = None,
    mode: int = 3,
    planes: Planes = 0,
) -> vs.VideoNode:
    """``vsrgtools.contrasharpening`` with every stage on the device.

    Sharpen ``flt`` but add no more to a pixel than the filtering removed
    locally. ``flt`` and ``src`` are uploaded once; the result stays resident.

    Args:
        flt: Filtered clip.
        src: Source clip; must match ``flt``'s format and dimensions.
        radius: Sharpening radius. The resident path needs ``radius=1``: the
            dampening median is zsmooth's, and ``core.std`` has a 3x3 device
            median only.
        sharp: Pre-sharpened clip, or a callable returning one.
            ``vsrgtools.fine_sharp`` (and a partial of it) is routed to
            ``feel_sharp`` so the call stays on the device; any other
            callable runs as given and its result is uploaded once if it comes
            back on the host.
        mode: Repair mode limiting the difference. The square order statistics
            (1-4 and 11-14) are the modes ``core.vsfeel.Repair`` implements.
        planes: Planes to process. Defaults to luma.

    Returns:
        Contrasharpened clip, GPU resident.
    """
    check_ref_clip(src, flt, feel_contrasharpening)
    _check_format(flt, feel_contrasharpening)

    selected = normalize_planes(flt, planes)

    flt = ensure_resident(flt)
    src = ensure_resident(src)

    if sharp is None:
        if radius != 1:
            raise CustomValueError(
                "the resident path sharpens at radius=1 only: the dampening "
                "median is zsmooth's and core.std has a 3x3 device median only",
                feel_contrasharpening,
                f"radius={radius}",
            )

        damp = expr(
            [flt, _binom(flt, selected), _median(flt, selected)],
            "x y min x y max z min max",
            selected,
        )
        diff_blur = core.std.MakeDiff(damp, _binom(damp, selected), selected)
    else:
        resident = _resident_sharp(sharp)

        if resident is not None:
            sharp = resident(flt)
        elif callable(sharp):
            sharp = sharp(flt)

        sharp = ensure_resident(sharp)
        diff_blur = core.std.MakeDiff(sharp, flt, selected)

    diff_flt = core.std.MakeDiff(src, flt, selected)
    limit = _repair(diff_blur, diff_flt, mode, selected)

    neutral = float(get_neutral_value(flt))

    return expr(
        [flt, limit, diff_blur],
        f"y {neutral} - abs z {neutral} - abs < y {neutral} - z {neutral} - ? x +",
        selected,
    )
