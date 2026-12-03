"""GPU versions of vs-jetpack's contra sharpening.

Usage:

    from vsfeel import feel_contrasharp

    out = feel_contrasharp(denoised, src, sharp=fine_sharp)

Same arguments as ``vsrgtools.contrasharpening``. Both inputs are uploaded once
and everything after that runs on the GPU. Passing ``sharp=fine_sharp`` uses the
GPU copy instead, so the call can stay on the GPU as written.

Repair is the one step with no GPU version in ``core.std``, so it uses
``core.vsfeel.Repair``. The rest are plain core filters (blur, median, diff,
merge, expr).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_contrasharp", "feel_contrasharpening", "feel_sharp"]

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
    """Only these depths have a Repair kernel. Fail early with a clear message."""
    fmt = clip.format
    supported = (fmt.sample_type is vs.FLOAT and fmt.bits_per_sample in (16, 32)) or (
        fmt.sample_type is vs.INTEGER and fmt.bits_per_sample == 16
    )

    if not supported:
        raise CustomValueError("this only runs on u16, f16 and f32 clips", func, fmt)


def _repair(clip: vs.VideoNode, ref: vs.VideoNode, mode: Any, planes: Planes) -> vs.VideoNode:
    """Clamp with the GPU Repair kernel."""
    modes = list(mode) if isinstance(mode, (list, tuple)) else [mode]

    return core.vsfeel.Repair(clip, ref, mode=modes, planes=planes)


def _binom(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """The reference binomial blur, run on the GPU."""
    return core.std.Convolution(clip, [1, 2, 1], divisor=0, mode="hv", planes=planes)


def _box_blur(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """Average the 3x3 box in one pass.

    The reference averages in two passes and rounds between them, so this
    stays within one code of it, the closest a plain core filter gets.
    """
    return core.std.Convolution(clip, [1] * 9, divisor=9, mode="s", planes=planes)


def _median(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """3x3 median on the GPU."""
    return core.std.Median(clip, planes=planes)


def _cstr(sstr: float, cstr: float | None) -> float:
    """Strength curve used by fine_sharp. Same values as the reference."""
    if cstr is not None:
        return float(cstr)

    from scipy import interpolate

    spline = interpolate.CubicSpline(
        (0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 8.0, 255.0),
        (0, 0.1, 0.6, 0.9, 1.0, 1.09, 1.15, 1.19, 1.249, 1.5),
    )

    return float(spline(sstr).item(0))


def _merge_weights(clip: vs.VideoNode, weight: Any, planes: Planes) -> list[float]:
    """Weight for processed planes, 0 elsewhere."""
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
    """Same as ``vsrgtools.fine_sharp`` but every step runs on the GPU.

    ``mode``, ``sstr``, ``cstr``, ``xstr``, ``lstr``, ``pstr``, ``ldmp``, ``hdmp``
    and ``planes`` mean the same as in the reference. Output matches closely:
    up to 2 codes off for 16-bit int, a few steps off for half float, and
    rounding noise for 32-bit float. The gap comes from averaging the 3x3 box
    in one pass instead of two.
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
        # Same nonlinear sharpen as the reference, with values filled in.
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
    """GPU version of vs-jetpack's ``fine_sharp``, or None.

    ``contrasharpening`` is often called with ``sharp=fine_sharp``. Calling
    that directly would run on the CPU, so swap in ``feel_sharp`` with the
    same arguments.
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


def feel_contrasharp(
    flt: vs.VideoNode,
    src: vs.VideoNode,
    radius: int = 1,
    sharp: vs.VideoNode | Callable[..., vs.VideoNode] | None = None,
    mode: int = 3,
    planes: Planes = 0,
) -> vs.VideoNode:
    """Same as ``vsrgtools.contrasharpening`` but every step runs on the GPU.

    Sharpens ``flt`` without adding more to a pixel than filtering took away
    nearby. ``flt`` and ``src`` are uploaded once, and the result stays on
    the GPU.

    Args:
        flt: Filtered clip.
        src: Source clip. Must match ``flt`` in format and size.
        radius: Sharpening radius. Only ``radius=1`` is supported on the GPU,
            which needs a 3x3 median.
        sharp: Pre-sharpened clip, or a function that returns one.
            ``vsrgtools.fine_sharp`` (and a partial of it) runs as
            ``feel_sharp`` so nothing leaves the GPU. Any other function runs
            as given and its result is uploaded if it comes back from the CPU.
        mode: Repair mode that limits the difference. Only the modes that
            ``core.vsfeel.Repair`` supports (1 to 4 and 11 to 14).
        planes: Planes to process. Defaults to luma.

    Returns:
        Sharpened clip, on the GPU.
    """
    check_ref_clip(src, flt, feel_contrasharp)
    _check_format(flt, feel_contrasharp)

    selected = normalize_planes(flt, planes)

    flt = ensure_resident(flt)
    src = ensure_resident(src)

    if sharp is None:
        if radius != 1:
            raise CustomValueError(
                "only radius=1 is supported on the GPU, which needs a 3x3 median",
                feel_contrasharp,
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


# The name v1.5.0 shipped under. Drop it in 2.0.0.
feel_contrasharpening = feel_contrasharp
