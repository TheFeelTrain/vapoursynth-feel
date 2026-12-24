"""``feel_deblock``: ``vsdenoise.deblock_qed`` as one GPU filter.

Usage:

    from vsfeel import feel_deblock

    cleaned = feel_deblock(clip)

Same arguments and defaults as ``deblock_qed``. The input is uploaded once
and ``core.vsfeel.DeblockQED`` does the rest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["feel_deblock"]

from jetpytools import CustomValueError
from vstools import Planes, core, vs

from .vsaa import ensure_resident


def feel_deblock(
    clip: vs.VideoNode,
    quant: tuple[int | None, int | None] = (24, 26),
    alpha: tuple[int | None, int | None] = (1, 1),
    beta: tuple[int | None, int | None] = (2, 2),
    chroma_mode: int = 0,
    interlaced: bool = False,
    planes: Planes = None,
) -> vs.VideoNode:
    """Same as ``vsdenoise.deblock_qed``, on the GPU.

    Block borders get the full deblocking change. Block insides get a
    smoothed change, so detail there is kept.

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
    if clip.format.sample_type is vs.INTEGER and clip.format.bits_per_sample < 16:
        raise CustomValueError(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 "
            "(16/32-bit float), Gray/YUV/RGB.",
            feel_deblock,
            clip.format,
        )

    # What Deblock takes for a strength of None.
    quant, alpha, beta = (
        [default if v is None else v for v in values]
        for values, default in ((quant, 25), (alpha, 0), (beta, 0))
    )

    return core.vsfeel.DeblockQED(
        ensure_resident(clip),
        quant,
        alpha,
        beta,
        chroma_mode,
        interlaced,
        planes,
    )
