"""``feel_deband_mask``: ``vsdeband.deband_detail_mask`` kept on the GPU.

Usage:

    from vsfeel import feel_deband_mask

    mask = feel_deband_mask(clip)
    debanded = core.std.MaskedMerge(core.vsfeel.Deband(clip), clip, mask, first_plane=True)

Same arguments and defaults as ``deband_detail_mask``. The input is uploaded
once and stays on the GPU after that, except for the ``rg_mode`` values named
below. ``core.vsfeel.Retinex`` does the retinex, the rest are core filters and the
EdgeMasks plugin.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_deband_mask"]

import numpy as np
from jetpytools import to_arr
from vsrgtools import remove_grain
from vstools import Range, core, get_peak_value, get_y, scale_mask, vs

from ._expr import expr
from .vsaa import ensure_resident


def _gauss(clip: vs.VideoNode, sigma: float) -> vs.VideoNode:
    """``gauss_blur`` on the GPU.

    zimg gives a kernel of radius r the 2r taps from 1 - r to r, so its blur is
    not quite symmetric. A symmetric one would show in the mask.
    """
    fmt = clip.format
    radius = ceil(sigma * 6 + 1) // 2
    taps = np.exp(-(np.arange(-radius, radius + 1) ** 2) / (2 * sigma**2))
    taps[0] = 0

    if radius <= 12 and fmt.sample_type is vs.INTEGER and fmt.bits_per_sample > 8:
        # Rounds between the passes, as zimg does. The weights are integers up to
        # 1023: take the set that is closest to the real ones, whatever its sum.
        sets = [np.rint(taps * peak) for peak in range(400, 1024)]
        best = min(sets, key=lambda w: np.abs(w / w.sum() - taps / taps.sum()).max())
        return core.std.Convolution(clip, best.tolist(), mode="hv")

    if fmt.id != vs.GRAYS:  # zimg does not round 8 bits in between.
        clip = expr([clip], "x", format=vs.GRAYS)

    if radius <= 12:
        clip = core.std.Convolution(clip, taps.tolist(), mode="hv")
    else:  # Too wide for a convolution. This one is symmetric.
        clip = core.vsfeel.GaussBlur(clip, sigma)

    return clip if fmt.id == vs.GRAYS else expr([clip], "x", format=fmt)


def _closing(clip: vs.VideoNode, radius: int) -> vs.VideoNode:
    """``Morpho.closing`` for a mask of 0 and 255.

    The sum over the window saturates if any sample is set. Less 255 for all
    samples but one, it only passes if every sample is.
    """
    window = [1] * (2 * radius + 1)
    dilated = core.std.Convolution(clip, window, divisor=1, mode="hv")

    return core.std.Convolution(dilated, window, bias=-510 * radius, divisor=1, mode="hv")


def _still(values: np.ndarray, fmt: vs.VideoFormat) -> vs.VideoNode:
    """One frame with these samples."""

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        f = f.copy()
        np.asarray(f[0])[:] = values
        return f

    height, width = values.shape
    blank = core.std.BlankClip(None, width, height, fmt, 1, keep=True)

    return core.std.ModifyFrame(blank, blank, fill)


def _remove_grain(mask: vs.VideoNode, mode: int, fmt: vs.VideoFormat) -> vs.VideoNode:
    """``remove_grain`` for a mask of 0 and 1 in GRAY9, returned in ``fmt``.

    There are only 512 such 3x3 neighbourhoods, so the reference runs once on
    all of them. A convolution then numbers the neighbourhood of each sample and
    a table has its result.
    """
    cells = (np.arange(512)[:, None] >> np.arange(9) & 1).reshape(512, 3, 3)
    pattern = cells.transpose(1, 0, 2).reshape(3, -1) * get_peak_value(fmt, range_in=Range.FULL)
    results = np.asarray(remove_grain(_still(pattern, fmt), mode).get_frame(0)[0])[1, 1::3]

    # The convolution repeats the edge. The reference reads the opposite
    # neighbour instead (up to mode 24), which the table can still look up.
    edges = np.zeros((mask.height, mask.width), int)
    table = np.tile(results, (256, 1))

    if mode <= 24:
        for bit, line, outside, inside in (
            (1, np.s_[:, 0], np.s_[:, :, 0], np.s_[:, :, 2]),
            (2, np.s_[:, -1], np.s_[:, :, 2], np.s_[:, :, 0]),
            (4, np.s_[0], np.s_[:, 0], np.s_[:, 2]),
            (8, np.s_[-1], np.s_[:, 2], np.s_[:, 0]),
        ):
            edges[line] += bit
            mirrored = cells.copy()
            mirrored[outside] = mirrored[inside]
            swap = mirrored.reshape(512, 9) @ (1 << np.arange(9))
            for number in range(16):
                if number & bit:
                    table[number] = table[number ^ bit][swap]

    number = core.std.Convolution(mask, [1 << i for i in range(9)], divisor=1)
    edges = core.std.GPUUpload(_still(edges, core.get_video_format(vs.GRAY8)))

    if fmt.sample_type is vs.INTEGER:
        return core.std.Lut2(number, edges, lut=table.ravel().tolist(), bits=fmt.bits_per_sample)

    out = core.std.Lut2(number, edges, lutf=table.ravel().tolist(), floatout=True)

    return out if fmt.bits_per_sample == 32 else expr([out], "x", format=fmt)


def feel_deband_mask(
    clip: vs.VideoNode,
    sigma: float = 1.0,
    rxsigma: Sequence[int] = (50, 200, 350),
    pf_sigma: float | None = 1.0,
    brz: tuple[float, float] = (0.038, 0.068),
    rg_mode: int | Sequence[int] = remove_grain.Mode.MINMAX_MEDIAN_OPP,
) -> vs.VideoNode:
    """Same as ``vsdeband.deband_detail_mask``, on the GPU.

    White where the clip has detail or edges that debanding would smooth away.

    Args:
        clip: Source clip. Only its luma is used.
        sigma: Blur that separates detail from flat areas.
        rxsigma: Blurs of the retinex that evens out the brightness first.
        pf_sigma: Blur before the retinex, or None for no blur.
        brz: Thresholds for detail and for edges, between 0 and 1.
        rg_mode: ``remove_grain`` mode that cleans up the mask. This step runs on
            the CPU for 13 to 16, and on float clips for all but 0 to 4 and 17.

    Returns:
        Gray mask in the clip's bit depth, on the GPU.
    """
    y = ensure_resident(get_y(clip))
    fmt = y.format
    is_float = fmt.sample_type is vs.FLOAT
    peak = get_peak_value(y, range_in=Range.FULL)
    detail_thr, edge_thr = (scale_mask(x, 32, y) for x in brz)

    ret = y if pf_sigma is None else _gauss(y, pf_sigma)

    if fmt.bits_per_sample >= 16:
        ret = core.vsfeel.Retinex(ret, list(rxsigma), upper_thr=0.005)
    else:  # Retinex takes no less than 16 bits, but has to round to these.
        ret = core.vsfeel.Retinex(expr([ret], "x", format=vs.GRAYS), list(rxsigma), upper_thr=0.005)
        ret = expr([ret], f"x {peak} *", format=fmt)

    detail = core.std.Deflate(expr([_gauss(ret, sigma), ret], "x y -"))
    # vszip.BoxBlur rounds after the horizontal pass. std.BoxBlur rounds up.
    blurred = core.std.Convolution(detail, [1] * 9, mode="h")
    blurred = core.std.Convolution(blurred, [1] * 9, mode="v")
    detail = expr([detail, blurred], f"x y max {detail_thr} >= 255 0 ?", format=vs.GRAY8)

    prewitt = core.std if fmt.id == vs.GRAYH else core.edgemasks
    edges = expr([prewitt.Prewitt(y)], f"x {edge_thr} >= {peak} 0 ?")
    edges = core.std.Inflate(core.std.Deflate(edges))
    edges = expr([edges], f"x {edge_thr} >= 255 0 ?", format=vs.GRAY8)

    masks = [_closing(detail, 3), _closing(edges, 2)]
    mode = to_arr(rg_mode)[0]
    ranks = mode in (0, 1, 2, 3, 4, 17)

    if ranks or not (is_float or mode in (13, 14, 15, 16)):
        binary = core.query_video_format(vs.GRAY, vs.INTEGER, 9).id
        return _remove_grain(expr(masks, "x y max 255 /", format=binary), mode, fmt)

    # These depend on the row, or see that two float masks add up to 2.
    merged = expr(masks, f"x y + 255 / {peak} *", format=fmt)
    cleaned = ensure_resident(remove_grain(core.std.GPUDownload(merged), mode))

    return expr([cleaned], f"x 0 max {peak} min")
