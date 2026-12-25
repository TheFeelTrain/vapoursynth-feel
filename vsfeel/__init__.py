"""Use vsfeel's GPU filters through vs-jetpack wrappers.

vsfeel ships with a drop-in backend for the ``backend=`` argument of
vs-jetpack filters. Just pass it in:

    import vsfeel

    from vsrgtools import bilateral, gauss_blur
    from vsdenoise import bm3d, DFTTest, nl_means

    blurred = bilateral(clip, ref, 3.0, 0.02, backend=vsfeel.Backend)
    smooth = gauss_blur(clip, 1.5, backend=vsfeel.Backend)
    denoised = nl_means(clip, h=1.2, tr=1, a=2, s=4, backend=vsfeel.Backend)
    clean = bm3d(clip, 0.7, tr=2, profile=bm3d.Profile.FAST, backend=vsfeel.Backend)
    dft = DFTTest(clip, backend=vsfeel.Backend).denoise({0: 16, 0.5: 8, 1.0: 0}, tr=1)

To also route the *internal* filters vs-jetpack calls on its own (e.g. the
bilateral postfilter inside ``vsaa.based_aa``), use the backend as a context
manager:

    from vsaa import based_aa

    with vsfeel.Backend():
        based = based_aa(clip, supersampler=vsfeel.NNEDI3(), antialiaser=vsfeel.EEDI3())

There, a CPU clip gives a CPU clip back, at the cost of a download, so that
vs-jetpack can merge the two.

``based_aa``'s EEDI3 antialiaser runs two EEDI3 calls plus two ``std.Merge``
nodes; ``vsfeel.EEDI3`` is a subclass of ``vsaa``'s antialiaser that replaces
that whole chain with the fused ``core.vsfeel.EEDI3`` call. ``vsfeel.NNEDI3``
is the same idea for the supersampler, running ``core.vsfeel.NNEDI3``.

``vsdenoise.mc_degrain`` gets the same treatment, with the same output:

    denoised = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
"""

from .backend import Backend, FeelBackend

__all__ = [
    "Backend",
    "FeelBackend",
    "EEDI3",
    "NNEDI3",
    "feel_aa",
    "feel_degrain",
]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    if name in ("EEDI3", "NNEDI3", "feel_aa"):
        from . import vsaa

        return getattr(vsaa, name)
    if name == "feel_degrain":
        from .degrain import feel_degrain

        return feel_degrain
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
