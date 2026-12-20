"""``feel_deblock``: ``vsdenoise.deblock_qed`` kept on the GPU.

Usage:

    from vsfeel import feel_deblock

    cleaned = feel_deblock(clip)

Same arguments and defaults as ``deblock_qed``. The input is uploaded once
and stays on the GPU after that.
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
    """Mask frame: white on the edges of every 8x8 block, black inside."""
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
    """The mask frame, uploaded once."""
    return core.std.GPUUpload(clip=_border_mask_frame(clip))


def _dct_filter(clip: vs.VideoNode, planes: Planes) -> vs.VideoNode:
    """Run DCTFilter on the GPU, padded to a multiple of 16 first.

    The GPU version handles a part-filled block differently from the
    reference, so padding first keeps the output the same.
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
    """Box downscale on the GPU.

    The GPU Box has no 8-bit version, so 8-bit clips are widened first
    and converted back after.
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
    """Same as ``vsdenoise.deblock_qed`` but every step runs on the GPU.

    Block borders get the full deblocking change. Block insides get a
    smoothed change, so detail there is kept. The input is uploaded once
    and the result stays on the GPU.

    Args:
        clip: Clip to deblock.
        quant: Strength of the deblocking, as (border, inside) values.
        alpha: Sensitivity and strength control, as (border, inside) values.
        beta: Blocking sensitivity, as (border, inside) values.
        chroma_mode: How to deblock the color planes.

            - 0 = Same method as for luma.
            - 1 = Use the normal deblock for the color planes.
            - 2 = Use the strong deblock for the color planes.

        interlaced: Set when each frame holds a single field.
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
