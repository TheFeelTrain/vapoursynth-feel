"""``feel_deblock``: ``vsdenoise.deblock_qed`` kept on the GPU.

Usage:

    from vsfeel import feel_deblock

    cleaned = feel_deblock(clip)

Same arguments and defaults as ``deblock_qed``. The input is uploaded once and
every step after that stays on the GPU: Deblock (R10), DCTFilter (r4), the
expressions, the Point/Box resizes and the chroma joins.

The 8x8 border mask is a fixed pattern, so it is built once as an 8-bit frame
and uploaded once. The only host work in a ``feel_deblock`` call is that one
mask frame and the final upload of an input that was not already resident.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_deblock"]

from vskernels import Box, Point
from vstools import Planes, core, get_neutral_value, join, vs

from ._expr import expr as _expr
from .vsaa import ensure_resident, scale_on_device

_FACTORS = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _border_mask_frame(clip: vs.VideoNode) -> vs.VideoNode:
    """The 8-bit block-border mask of ``deblock_qed``, built on one frame.

    255 on the first and last row or column of every 8x8 block, 0 inside.
    Coordinates are per plane, so a subsampled chroma plane gets its own size.
    """
    import numpy as np

    fmt = clip.format.replace(sample_type=vs.INTEGER, bits_per_sample=8)
    base = core.std.BlankClip(format=fmt, width=clip.width, height=clip.height, length=1)

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        for p in range(out.format.num_planes):
            arr = np.asarray(out[p])
            ys = np.arange(arr.shape[0])[:, None]
            xs = np.arange(arr.shape[1])[None, :]
            border = (xs % 8 == 0) | (xs % 8 == 7) | (ys % 8 == 0) | (ys % 8 == 7)
            arr[...] = np.where(border, 255, 0)
        return out

    return core.std.ModifyFrame(base, base, fill)


def _border_mask(clip: vs.VideoNode) -> vs.VideoNode:
    """The mask frame uploaded once, for use beside the clip's GPU frames."""
    return core.std.GPUUpload(clip=_border_mask_frame(clip))


def _dct_filter(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """``zsmooth.DCTFilter``'s pad-to-16-and-crop, on the GPU.

    The reference pads the frame to a multiple of 16 with a Point resize before
    the DCT and crops it back afterwards. DCTFilter r4 instead edge-extends a
    partial block, so the pad has to be reproduced to match the reference.
    """
    pad_w = (16 - clip.width % 16) % 16
    pad_h = (16 - clip.height % 16) % 16

    if pad_w or pad_h:
        clip = core.resize.Point(
            clip,
            width=clip.width + pad_w,
            height=clip.height + pad_h,
            src_width=clip.width + pad_w,
            src_height=clip.height + pad_h,
        )

    clip = core.dctf.DCTFilter(clip, _FACTORS, planes)

    if pad_w or pad_h:
        clip = core.std.Crop(clip, right=pad_w, bottom=pad_h)

    return clip


def _box_downscale(clip: vs.VideoNode, height: int) -> vs.VideoNode:
    """Box downscale on the GPU, widening 8-bit input for ``core.vsfeel.Box``.

    Box has no 8-bit kernel, so an 8-bit clip is stretched to the full 16-bit
    range, Box-downscaled and scaled back. The range endpoints are exact, so
    the result matches the reference's 8-bit Box average.
    """
    fmt = clip.format

    if fmt.sample_type is vs.INTEGER and fmt.bits_per_sample == 8:
        wide_fmt = fmt.replace(bits_per_sample=16)
        num = fmt.num_planes
        wide = _expr([clip], ["x 257 *"] * num, None, wide_fmt)
        wide = scale_on_device(Box(), wide, wide.width, height)
        return _expr([wide], ["x 128 + 257 /"] * num, None, fmt)

    return scale_on_device(Box(), clip, clip.width, height)


def feel_deblock(
    clip: vs.VideoNode,
    quant: tuple[int | None, int | None] = (24, 26),
    alpha: tuple[int | None, int | None] = (1, 1),
    beta: tuple[int | None, int | None] = (2, 2),
    chroma_mode: int = 0,
    interlaced: bool = False,
    planes: Planes = None,
) -> vs.VideoNode:
    """A post-processed deblock, equivalent to ``vsdenoise.deblock_qed`` on the GPU.

    Uses full frequencies of Deblock's changes on block borders, but DCT
    low-passed changes on block interiors. The input is uploaded once and the
    result stays on the GPU.

    Args:
        clip: Clip to process.
        quant: Strength of the deblocking. Tuple for (border, interior) values.
        alpha: Both a sensitivity and strength modifier. Tuple for (border,
            interior) values.
        beta: Sensitivity to detect blocking. Tuple for (border, interior)
            values.
        chroma_mode: Chroma deblocking behaviour.

            - 0 = Use proposed method for chroma deblocking.
            - 1 = Directly use chroma deblock from the normal deblock.
            - 2 = Directly use chroma deblock from the strong deblock.

        interlaced: Enable interlaced processing, input is expected to be
            separated fields.
        planes: Planes to process.

    Returns:
        Deblocked clip, on the GPU.
    """
    planes_pp = 0 if chroma_mode else planes
    orig_height = clip.height

    clip = ensure_resident(clip)

    if interlaced:
        clip = scale_on_device(Point(), clip, clip.width, orig_height * 2)

    normal = core.deblock.Deblock(clip, quant[0], alpha[0], beta[0], planes)
    strong = core.deblock.Deblock(clip, quant[1], alpha[1], beta[1], planes)

    mask = _border_mask(clip)
    neutral = get_neutral_value(clip)

    strong_diff = _expr(
        [clip, strong, mask],
        f"z x y - 1.01 * {neutral} + {neutral} ?",
        planes_pp,
    )
    strong_pp = _dct_filter(strong_diff, planes_pp)
    deblocked = _expr(
        [clip, normal, strong_pp, mask],
        f"a y x z {neutral} - - ?",
        planes_pp,
    )

    if clip.format.color_family is not vs.GRAY:
        if chroma_mode == 1:
            deblocked = join(deblocked, normal)
        if chroma_mode == 2:
            deblocked = join(deblocked, strong)

    if interlaced:
        deblocked = _box_downscale(deblocked, orig_height)

    return deblocked
