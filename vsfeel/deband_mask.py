"""``feel_deband_mask``: ``vsdeband.deband_detail_mask`` on the GPU.

Usage:

    from vsfeel import feel_deband_mask

    mask = feel_deband_mask(clip)
    debanded = core.std.MaskedMerge(core.vsfeel.Deband(clip), clip, mask, first_plane=True)

Same arguments and defaults as ``deband_detail_mask``. One plugin function does
all of it, ``core.vsfeel.DebandMask``. This module computes what that needs: the
weights of the blurs, and a table of what ``remove_grain`` makes of each 3x3
neighbourhood.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_deband_mask"]

import numpy as np
from jetpytools import CustomValueError, to_arr
from vsrgtools import remove_grain
from vstools import Range, core, get_peak_value, get_y, scale_mask, vs

from .vsaa import ensure_resident


def _radius(sigma: float) -> int:
    return ceil(sigma * 6 + 1) // 2


def _weights(sigma: float, fmt: vs.VideoFormat) -> list[float]:
    """The weights of ``gauss_blur``.

    zimg gives a kernel of radius r the 2r taps from 1 - r to r, so its blur is
    not quite symmetric. A symmetric one would show in the mask.
    """
    radius = _radius(sigma)
    taps = np.exp(-(np.arange(1 - radius, radius + 1) ** 2) / (2 * sigma**2))

    if fmt.sample_type is vs.INTEGER and fmt.bits_per_sample > 8:
        # zimg rounds between the passes, so these need whole numbers. Take the
        # set up to 1023 that is closest to the real one, whatever its sum.
        sets = [np.rint(taps * peak) for peak in range(400, 1024)]
        taps = min(sets, key=lambda w: np.abs(w / w.sum() - taps / taps.sum()).max())

    return taps.tolist()


def _remove_grain_table(mode: int, fmt: vs.VideoFormat) -> list[float]:
    """What the reference makes of each 3x3 neighbourhood in a mask.

    Bit 3x + y of a table index is the sample in column x and row y. The first half
    is for even lines, because modes 13 to 16 only change every other line. Two
    float masks add up to 2 where both are set, and most modes make something else
    of that than of 1. For these the next nine bits say where it is.
    """
    peak = get_peak_value(fmt, range_in=Range.FULL)
    bits = 9 if fmt.sample_type is vs.INTEGER or mode in (0, 1, 2, 3, 4, 17) else 18
    number = np.arange(1 << bits)[:, None]
    cells = sum(number >> np.arange(i, i + 9) & 1 for i in range(0, bits, 9))
    rows = cells.reshape(-1, 3, 3).transpose(2, 0, 1).reshape(3, -1) * peak

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        f = f.copy()
        np.asarray(f[0])[:] = np.vstack([rows[:1], rows, rows[2:]])
        return f

    # The wanted line of `rows` is on line 2 here, and on line 1 without line 0.
    blank = core.std.BlankClip(None, rows.shape[1], 5, fmt, 1, keep=True)
    still = core.std.ModifyFrame(blank, blank, fill)
    even = remove_grain(still, mode).get_frame(0)
    odd = remove_grain(still.std.Crop(top=1), mode).get_frame(0)
    table = [np.asarray(even[0])[2, 1::3], np.asarray(odd[0])[1, 1::3]]

    return np.concatenate(table).clip(0, peak).tolist()


def feel_deband_mask(
    clip: vs.VideoNode,
    sigma: float = 1.0,
    rxsigma: Sequence[int] = (50, 200, 350),
    pf_sigma: float | None = 1.0,
    brz: tuple[float, float] = (0.038, 0.068),
    rg_mode: int | Sequence[int] = remove_grain.Mode.MINMAX_MEDIAN_OPP,
) -> vs.VideoNode:
    """Same as ``vsdeband.deband_detail_mask``, on the GPU.

    White where the clip has detail or edges that debanding would smooth away. A
    frame needs at least 15 pixels each way, and 3 more per unit of a larger sigma.

    Args:
        clip: Source clip. Only its luma is used.
        sigma: Blur that separates detail from flat areas, up to 12.
        rxsigma: Blurs of the retinex that evens out the brightness first.
        pf_sigma: Blur before the retinex, up to 12, or None for no blur.
        brz: Thresholds for detail and for edges, between 0 and 1.
        rg_mode: ``remove_grain`` mode that cleans up the mask.

    Returns:
        Gray mask in the clip's bit depth, on the GPU.
    """
    y = get_y(clip)

    for name, value in (("sigma", sigma), ("pf_sigma", pf_sigma)):
        if value is None:
            continue
        if not 0 < value <= 12:
            raise CustomValueError(
                f'"{name}" must be above 0 and at most 12.', feel_deband_mask, value
            )
        if min(y.width, y.height) < _radius(value) + 12:
            raise CustomValueError(
                f'The clip is too small for this "{name}".', feel_deband_mask, (y.width, y.height)
            )
    if len(rxsigma) < 2 or not min(rxsigma) >= 1:
        raise CustomValueError(
            '"rxsigma" must have two values or more, each at least 1.', feel_deband_mask, rxsigma
        )

    y = ensure_resident(y)
    mode = int(to_arr(rg_mode)[0])

    return core.vsfeel.DebandMask(
        y,
        list(rxsigma),
        upper_thr=0.005,
        weights=_weights(sigma, y.format),
        thr=[scale_mask(x, 32, y) for x in brz],
        rg_mode=mode,
        table=_remove_grain_table(mode, y.format),
        pf_weights=[] if pf_sigma is None else _weights(pf_sigma, y.format),
    )
