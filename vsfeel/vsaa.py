"""vsaa support: EEDI3 and NNEDI3 wrappers backed by vsfeel.

Usage:

    from vsaa import based_aa
    import vsfeel

    aa = based_aa(clip, supersampler=vsfeel.NNEDI3(), antialiaser=vsfeel.EEDI3())

``feel_aa`` is the same chain with every step on the GPU (see its docstring).
"""

# Much of this is from vs-jetpack (https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack),
# Copyright (c) 2020 - 2025 Jaded-Encoding-Thaumaturgy, MIT License. The text is in
# THIRD-PARTY-LICENSES.

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["EEDI3", "NNEDI3", "feel_aa"]

from jetpytools import CustomTypeError, CustomValueError, fallback
from vsaa.deinterlacers import EEDI3 as _VsaaEEDI3
from vsaa.deinterlacers import NNEDI3 as _VsaaNNEDI3
from vsaa.deinterlacers import AntiAliaser, Deinterlacer
from vsaa.funcs import BasedAA
from vskernels import (
    Bilinear,
    Box,
    Catrom,
    ComplexScalerLike,
    NoScale,
    Scaler,
    ScalerLike,
    is_noscale_like,
)
from vsmasktools import EdgeDetect, EdgeDetectLike, Morpho, Prewitt
from vsrgtools import bilateral
from vsscale import ArtCNN
from vstools import (
    UnsupportedColorFamilyError,
    VSFunctionAllArgs,
    VSFunctionNoArgs,
    check_ref_clip,
    core,
    get_y,
    join,
    scale_mask,
    vs,
)

from .backend import Backend as _FeelBackend
from .backend import _drop_unsupported

_AADirection = _VsaaEEDI3.AADirection


def _fusable_format(clip: vs.VideoNode) -> bool:
    """Whether EEDI3AA accepts this clip. Same clips as EEDI3 itself."""
    fmt = clip.format
    import vapoursynth as vs

    if fmt is None:
        return False
    if fmt.sample_type == vs.INTEGER:
        return fmt.bits_per_sample == 16
    if fmt.sample_type == vs.FLOAT:
        return fmt.bits_per_sample in (16, 32)
    return False


def _fusable_geometry(clip: vs.VideoNode, planes: Any = None) -> bool:
    """Whether each processed plane has even size.

    ``EEDI3AA`` handles the horizontal size itself and drops the last column
    of odd widths, so odd sizes keep the normal chain, which rejects the same
    clip. ``None`` means every plane.
    """
    fmt = clip.format
    if fmt is None:
        return False
    if planes is None:
        selected: Any = range(fmt.num_planes)
    elif isinstance(planes, int):
        selected = [planes]
    else:
        selected = planes
    for p in selected:
        if not 0 <= p < fmt.num_planes:
            return True  # out of range: let the plugin report it
        ss_w = fmt.subsampling_w if p > 0 and fmt.num_planes > 1 else 0
        ss_h = fmt.subsampling_h if p > 0 and fmt.num_planes > 1 else 0
        if ((clip.width >> ss_w) & 1) or ((clip.height >> ss_h) & 1):
            return False
    return True


class _ResidentScaler(Catrom):
    """``Catrom`` that scales on the GPU.

    Only needed where a scaler object is used directly. vstools wraps scaler
    calls in a way that moves GPU clips back to the CPU first, so the final
    small shift came back to the CPU even when the steps before it stayed on
    the GPU. This keeps that shift on the GPU. Anything beyond a plain shift
    falls back to the normal version.

    Scalers that ``feel_aa`` calls itself do not need this. They go through
    ``scale_on_device``, which calls ``core.resize`` directly.
    """

    def scale(  # type: ignore[override]
        self,
        clip: vs.VideoNode,
        width: int | None = None,
        height: int | None = None,
        shift: tuple[float, float] = (0, 0),
        **kwargs: Any,
    ) -> vs.VideoNode:
        if kwargs.pop("_sar_scale", 1) != 1 or kwargs:
            return super().scale(clip, width, height, shift, **kwargs)

        w, h = self._wh_norm(clip, width, height)
        return scale_on_device(self, clip, w, h, shift)


def scale_on_device(
    scaler: Any, clip: vs.VideoNode, width: int, height: int, shift: tuple[float, float] = (0, 0)
) -> vs.VideoNode:
    """``scaler.scale``, on the GPU where the scaler allows it.

    vstools wraps scaler calls in a way that moves GPU clips back to the CPU
    first, so vskernels' own ``scale`` cannot run on a GPU clip even for
    Point. The scaler still supplies the kernel name and its settings, which
    go straight to ``core.resize`` for the built-in kernels and to
    ``core.vsfeel.Box`` for ``Box``, whose resize2 version is CPU only.

    A scaler with neither (a learned model such as ``ArtCNN``, or a custom
    kernel that is CPU only) falls back to its own ``scale`` and may return a
    CPU frame. That is allowed since it is the only way to use those scalers
    at all. The caller uploads the result once with ``ensure_resident``.
    """
    if isinstance(scaler, Box):
        if shift != (0, 0):
            raise CustomValueError(
                '"shift" must be (0, 0) for Box on the GPU; use a core.resize '
                "kernel (Catrom, Lanczos, Spline36) for shifts.",
                feel_aa,
                f"shift={shift}",
            )
        return core.vsfeel.Box(clip, width=width, height=height)

    name = getattr(getattr(scaler, "scale_function", None), "name", None)
    fn = getattr(core.resize, name, None) if isinstance(name, str) else None

    if fn is not None:
        args = dict(scaler.get_scale_args(clip, shift, width, height))
        args.pop("width", None)
        args.pop("height", None)
        return fn(clip, width, height, **args)

    # A supersampler (NNEDI3) or a custom kernel: its own `scale` is the only
    # way in, so take whatever it returns. A learned model comes back from
    # the CPU. The caller uploads it once.
    return scaler.scale(clip, width, height)


def ensure_resident(node: vs.VideoNode) -> vs.VideoNode:
    """Upload a frame that came back from the CPU, once for all readers.

    Without this, each reader would upload its own copy. The supersampled
    frame is read in three places, so this saves two uploads.
    """
    if node.gpu_resident:
        return node
    return core.std.GPUUpload(clip=node)


@dataclass
class EEDI3(_VsaaEEDI3):
    """``vsaa`` EEDI3 antialiaser backed by one GPU call.

    Only double-rate ``antialias(direction=BOTH)`` uses the fused path. All
    other calls act like plain ``vsaa``.
    """

    alpha: float = 0.125
    gamma: float = 40.0
    vthresh: tuple[float | None, float | None, float | None] | None = (12.0, 24.0, 4.0)
    backend: Any = _FeelBackend

    def antialias(  # type: ignore[override]
        self,
        clip: vs.VideoNode,
        direction: Any = _AADirection.BOTH,
        **kwargs: Any,
    ) -> vs.VideoNode:
        args = self.get_deint_args(**kwargs)
        sclip, mclip = args.pop("sclip", None), args.pop("mclip", None)

        if (
            direction == _AADirection.BOTH
            and self.double_rate
            and not self.transpose_first
            and not isinstance(sclip, Deinterlacer)
            # Only the vsfeel backend uses the fused EEDI3AA call; other
            # backends keep the base two-pass version.
            and getattr(self.backend, "value", None) == _FeelBackend.value
            and _fusable_format(clip)
            and _fusable_geometry(clip, args.get("planes"))
        ):
            if sclip:
                if isinstance(sclip, VSFunctionNoArgs):
                    sclip = sclip(clip)
                # based_aa's double-rate sclip has one frame per output frame.
                # EEDI3AA takes both halves itself, so interleave them like the
                # base class does.
                sclip = core.std.Interleave([sclip, sclip])
            if isinstance(mclip, VSFunctionNoArgs):
                mclip = mclip(clip)

            tff = fallback(args.pop("tff", self.tff), True)

            func = core.vsfeel.EEDI3AA
            return func(
                clip,
                tff + 2,
                dh=False,
                sclip=sclip,
                mclip=mclip,
                **_drop_unsupported(func, args),
            )

        return super().antialias(clip, direction=direction, **kwargs)


@dataclass
class NNEDI3(_VsaaNNEDI3):
    """``vsaa`` NNEDI3 supersampler backed by ``core.vsfeel.NNEDI3``.

    Its output stays on the GPU, so it fits in a GPU chain.
    """

    scaler: ComplexScalerLike = _ResidentScaler

    @property
    def _deinterlacer_function(self) -> VSFunctionAllArgs:
        return core.vsfeel.NNEDI3


def _edge_mask(detector: Any, luma: vs.VideoNode) -> vs.VideoNode:
    """Edge mask, on the GPU where ``core.std`` has it.

    ``core.std`` matches the reference at the border and runs on the GPU, so
    use it when available. Other detectors fall back to vsmasktools, which may
    move frames back to the CPU.
    """
    name = getattr(detector, "__name__", None) or type(detector).__name__
    std_fn = getattr(core.std, name, None)

    if std_fn is not None:
        return std_fn(luma, None, 1.0)

    return EdgeDetect.ensure_obj(detector, feel_aa).edgemask(luma)


def _has_params(func: Callable[..., Any], n: int) -> bool:
    empty = [
        p
        for p in inspect.signature(func).parameters.values()
        if p.default is p.empty and p.kind not in [p.VAR_KEYWORD, p.VAR_POSITIONAL]
    ]
    return len(empty) == n


def feel_aa(
    clip: vs.VideoNode,
    rfactor: float = 2.0,
    mask: vs.VideoNode | EdgeDetectLike | Literal[False] = Prewitt,
    mask_thr: int = 60,
    pscale: float = 0.0,
    downscaler: ScalerLike | None = None,
    supersampler: ScalerLike | Literal[False] = ArtCNN,
    antialiaser: AntiAliaser | type[AntiAliaser] | None = EEDI3,
    prefilter: vs.VideoNode | VSFunctionNoArgs | Literal[False] = False,
    postfilter: Callable[..., vs.VideoNode] | dict[str, Any] | Literal[False] = BasedAA.postfilter,
    show_mask: bool = False,
    **aa_kwargs: Any,
) -> vs.VideoNode:
    """``vsaa.based_aa`` with the chain kept on the GPU.

    The edge mask, antialiasing, downscale and postfilter all run on the GPU,
    so only the input upload and the output download move between CPU and GPU.

    Defaults match ``based_aa``: ``ArtCNN`` supersamples, the downscale uses
    ``Box`` for an exact integer ``rfactor`` and ``Catrom`` otherwise, and the
    rest are ``based_aa``'s. The antialiaser and postfilter default to
    vsfeel's own, the postfilter with ``fast=1``.

    A scaler runs on the GPU when it has a ``core.resize`` version (``Point``,
    ``Bilinear``, ``Bicubic``/``Catrom``/``Mitchell``/``Hermite``,
    ``Lanczos``, ``Spline16/36/64``) or is ``Box``. One that does not, such as
    the default ``ArtCNN``, runs where it can and its result is uploaded once,
    so everything after it stays on the GPU. Input must be 16-bit int or
    16/32-bit float, with even size.
    """
    UnsupportedColorFamilyError.check(clip, (vs.YUV, vs.GRAY), feel_aa)

    if not math.isfinite(rfactor) or rfactor <= 0.0:
        raise CustomValueError('"rfactor" must be finite and > 0.', feel_aa, rfactor)
    if not math.isfinite(pscale):
        raise CustomValueError('"pscale" must be finite.', feel_aa, pscale)

    # The one upload. Everything after this stays on the GPU.
    src = core.std.GPUUpload(clip=clip)
    luma = get_y(src)

    if mask is not False and not isinstance(mask, vs.VideoNode):
        mask = _edge_mask(mask, luma)
        mask = Morpho.binarize_mask(mask, scale_mask(mask_thr, 8, 32))
        # std.BoxBlur, not vsrgtools' box_blur. Same on float, 1 code apart on
        # int, and this one stays on the GPU.
        mask = core.std.BoxBlur(core.std.Maximum(mask), hradius=1, hpasses=1, vradius=1, vpasses=1)

        if show_mask:
            return mask
    elif isinstance(mask, vs.VideoNode):
        mask = get_y(core.std.GPUUpload(clip=mask))

    if supersampler is False or is_noscale_like(supersampler):
        supersampler = downscaler = NoScale[Catrom]()
        rfactor = pscale = 1.0

    aaw, aah = [round(dimension * rfactor) for dimension in (clip.width, clip.height)]
    if aaw < 1 or aah < 1:
        raise CustomValueError(
            '"rfactor" is too small: the supersampled size must be at least 1.',
            feel_aa,
            rfactor,
        )

    if downscaler is None:
        # Same choice as based_aa: Box for exact integer ratios, Catrom
        # otherwise. Box is a plain average and stays on the GPU, while
        # resize2's Custom would move the frame to the CPU.
        downscaler = (
            Box
            if (
                max(aaw, clip.width) % min(aaw, clip.width) == 0
                and max(aah, clip.height) % min(aah, clip.height) == 0
            )
            else Catrom
        )

    supersampler = Scaler.ensure_obj(supersampler, feel_aa)
    downscaler = Scaler.ensure_obj(downscaler, feel_aa)

    if rfactor < 1.0:
        downscaler, supersampler = supersampler, downscaler

    if callable(prefilter):
        ss_clip = prefilter(luma)
    elif isinstance(prefilter, vs.VideoNode):
        check_ref_clip(prefilter, clip, feel_aa)
        ss_clip = get_y(core.std.GPUUpload(clip=prefilter))
    else:
        ss_clip = luma
    # A custom prefilter can return a CPU frame. Upload it once since several
    # steps below read it.
    ss_clip = ensure_resident(ss_clip)

    # A supersampler with no GPU path (like ArtCNN) returns a CPU frame.
    # Upload it once for all readers below.
    ss = ensure_resident(scale_on_device(supersampler, ss_clip, aaw, aah))

    # Make a fresh object per call, so the shared default is never changed.
    if antialiaser is None:
        antialiaser = EEDI3
    if isinstance(antialiaser, type):
        antialiaser = antialiaser()

    if (
        isinstance(antialiaser, _VsaaEEDI3)
        and antialiaser.sclip is None
        and "sclip" not in aa_kwargs
    ):
        aa_kwargs["sclip"] = ss

    if (
        aa_kwargs.pop("use_mclip", True)
        and "mclip" not in aa_kwargs
        and isinstance(antialiaser, _VsaaEEDI3)
        and antialiaser.backend.supports_mclip
        and mask is not False
    ):
        aa_kwargs.update(
            mclip=mask if rfactor == 1 else scale_on_device(Bilinear(), mask, ss.width, ss.height)
        )

    aa = antialiaser.antialias(ss, **aa_kwargs)
    aa = ensure_resident(scale_on_device(downscaler, aa, clip.width, clip.height))

    # pscale blend with std.Expr. The normal path uses the CPU-only akarin
    # plugin, which downloads each input.
    if pscale != 1.0:
        aa = core.std.Expr(
            [
                ss_clip,
                aa,
                ensure_resident(scale_on_device(downscaler, ss, clip.width, clip.height)),
            ],
            f"x z - {1.0 - pscale} * y +",
        )

    if postfilter is BasedAA.postfilter or isinstance(postfilter, dict):
        # based_aa's default postfilter: a three-way median of the result, the
        # source, and a bilateral blur. Uses vsfeel's Bilateral and std.Expr so
        # it stays on the GPU.
        extra = {} if postfilter is BasedAA.postfilter else dict(postfilter)
        extra.setdefault("sigmaS", 2.0)
        extra.setdefault("sigmaR", 1 / 255)
        extra.setdefault("backend", _FeelBackend)
        if getattr(extra["backend"], "value", None) == _FeelBackend.value:
            # The median and the mask leave little of the difference: on real
            # frames 99.9% of the pixels moved by less than 0.13 8-bit steps, and
            # none by more than about one.
            extra.setdefault("fast", 1)
        aa = core.std.Expr([aa, ss_clip, bilateral(aa, luma, **extra)], "x y min x y max z min max")
    elif callable(postfilter):
        if _has_params(postfilter, 3):
            aa = postfilter(aa, ss_clip, luma)
        elif _has_params(postfilter, 1):
            aa = postfilter(aa)
        else:
            raise CustomTypeError(
                '"postfilter" has an unsupported signature.', feel_aa, repr(postfilter)
            )
    elif postfilter is not False:
        aa = BasedAA.postfilter(aa, ss_clip, luma, **postfilter)

    if mask is not False and mask is not None:
        aa = luma.std.MaskedMerge(aa, mask)

    if clip.format.color_family is vs.YUV:
        aa = join(aa, src)

    return aa
