"""``std.Expr`` as the device-resident expression filter.

vs-jetpack's ``norm_expr`` goes through the akarin plugin, which is CPU only and
downloads every operand, so a chain built on it round-trips the bus. ``std.Expr``
has a compute path; it takes one expression per plane and copies the first clip
for an empty one. Its expressions also have no variables (``X!``/``X@`` are an
akarin extension), which is why the rank helper in ``contra`` builds closed-form
min/max expressions instead of a sorting network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["expr"]

from vstools import Planes, core, normalize_planes


def expr(
    clips: list[vs.VideoNode],
    exprs: str | list[str],
    planes: Planes = None,
    format: vs.VideoFormat | None = None,
) -> vs.VideoNode:
    """One expression per processed plane; unprocessed planes copy clip 0."""
    first = clips[0]
    selected = normalize_planes(first, planes)
    num = first.format.num_planes

    if isinstance(exprs, str):
        exprs = [exprs] * num

    return core.std.Expr(
        list(clips), [exprs[p] if p in selected else "" for p in range(num)], format
    )
