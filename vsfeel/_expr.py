"""``std.Expr`` that stays on the GPU.

vs-jetpack's ``norm_expr`` needs the CPU-only akarin plugin, which downloads
each input. ``std.Expr`` has a GPU path. It takes one expression per plane and
copies the first clip for planes with an empty expression. Its expressions have
no variables, so callers write out min/max chains directly.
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
    """Run one expression per plane. Planes outside ``planes`` copy clip 0."""
    first = clips[0]
    selected = normalize_planes(first, planes)
    num = first.format.num_planes

    if isinstance(exprs, str):
        exprs = [exprs] * num

    return core.std.Expr(
        list(clips), [exprs[p] if p in selected else "" for p in range(num)], format
    )
