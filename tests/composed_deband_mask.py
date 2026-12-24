"""``deband_detail_mask`` step by step: core filters around ``core.vsfeel.Retinex``.

``vsfeel.feel_deband_mask`` does the same in one plugin function. This is what its
tests compare it with, as both have the same retinex: so nothing may differ. For
sigmas up to 4, a wider blur does not fit in ``std.Convolution``.
"""

from math import ceil

import numpy as np
from vsrgtools import remove_grain
from vstools import Range, core, get_peak_value, get_y, scale_mask, vs

from vsfeel._expr import expr
from vsfeel.vsaa import ensure_resident


def _gauss(clip: vs.VideoNode, sigma: float) -> vs.VideoNode:
    """``gauss_blur`` on the GPU.

    zimg gives a kernel of radius r the 2r taps from 1 - r to r, so its blur is
    not quite symmetric. A symmetric one would show in the mask.
    """
    fmt = clip.format
    radius = ceil(sigma * 6 + 1) // 2
    taps = np.exp(-(np.arange(-radius, radius + 1) ** 2) / (2 * sigma**2))
    taps[0] = 0

    if fmt.sample_type is vs.INTEGER and fmt.bits_per_sample > 8:
        # Rounds between the passes, as zimg does. The weights are integers up to
        # 1023: take the set that is closest to the real ones, whatever its sum.
        sets = [np.rint(taps * peak) for peak in range(400, 1024)]
        best = min(sets, key=lambda w: np.abs(w / w.sum() - taps / taps.sum()).max())
        return core.std.Convolution(clip, best.tolist(), mode="hv")

    if fmt.id != vs.GRAYS:  # zimg does not round 8 bits in between.
        clip = expr([clip], "x", format=vs.GRAYS)

    clip = core.std.Convolution(clip, taps.tolist(), mode="hv")

    return clip if fmt.id == vs.GRAYS else expr([clip], "x", format=fmt)


def _closing(clip: vs.VideoNode, radius: int) -> vs.VideoNode:
    """``Morpho.closing`` for a mask of 0 and 255.

    The sum over the window saturates if any sample is set. Less 255 for all
    samples but one, it only passes if every sample is.
    """
    window = [1] * (2 * radius + 1)
    dilated = core.std.Convolution(clip, window, divisor=1, mode="hv")

    return core.std.Convolution(dilated, window, bias=-510 * radius, divisor=1, mode="hv")


def composed_deband_mask(
    clip: vs.VideoNode,
    sigma: float = 1.0,
    rxsigma: tuple[int, ...] = (50, 200, 350),
    pf_sigma: float | None = 1.0,
    brz: tuple[float, float] = (0.038, 0.068),
    rg_mode: int = 17,
) -> vs.VideoNode:
    """Same arguments as ``feel_deband_mask``."""
    y = ensure_resident(get_y(clip))
    fmt = y.format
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
    merged = expr(masks, f"x y + 255 / {peak} *", format=fmt)
    cleaned = ensure_resident(remove_grain(core.std.GPUDownload(merged), rg_mode))

    return expr([cleaned], f"x 0 max {peak} min")
