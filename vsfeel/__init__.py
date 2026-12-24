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

``based_aa``'s EEDI3 antialiaser runs two EEDI3 calls plus two ``std.Merge``
nodes; ``vsfeel.EEDI3`` is a subclass of ``vsaa``'s antialiaser that replaces
that whole chain with the fused ``core.vsfeel.EEDI3`` call. ``vsfeel.NNEDI3``
is the same idea for the supersampler, running ``core.vsfeel.NNEDI3``.

``vsdehalo.fine_dehalo`` gets the same treatment:

    dehaloed = vsfeel.feel_dehalo(clip, pre_ss=2)

It is the same graph with every stage on the GPU, so only the input upload
and the output download move between CPU and GPU.

So do ``vsrgtools.contrasharpening`` and ``vsrgtools.fine_sharp``:

    contra = vsfeel.feel_contrasharp(denoised, src, sharp=fine_sharp)

If ``sharp`` is ``fine_sharp``, it runs on the GPU too, so nothing moves back to the CPU.

And ``vsdeband.deband_detail_mask``, for merging a GPU deband without a download:

    mask = vsfeel.feel_deband_mask(clip)
"""

from .backend import Backend, FeelBackend

__all__ = [
    "Backend",
    "FeelBackend",
    "EEDI3",
    "NNEDI3",
    "feel_aa",
    "feel_contrasharp",
    "feel_deband_mask",
    "feel_deblock",
    "feel_dehalo",
    "feel_sharp",
]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    if name in ("EEDI3", "NNEDI3", "feel_aa"):
        from . import vsaa

        return getattr(vsaa, name)
    if name == "feel_dehalo":
        from .dehalo import feel_dehalo

        return feel_dehalo
    if name == "feel_deband_mask":
        from .deband_mask import feel_deband_mask

        return feel_deband_mask
    if name == "feel_deblock":
        from .deblock import feel_deblock

        return feel_deblock
    if name in ("feel_contrasharp", "feel_sharp"):
        from . import contra

        return getattr(contra, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
