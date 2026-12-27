"""Backend selectors for the vsfeel VapourSynth plugin.

These plug into the ``backend=`` arguments of vs-jetpack functions. See the
package docstring in ``__init__.py`` for usage examples.
"""

# Part of this is from vs-jetpack (https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack),
# Copyright (c) 2020 - 2025 Jaded-Encoding-Thaumaturgy, MIT License. The text is in
# THIRD-PARTY-LICENSES.

from __future__ import annotations

import inspect
import os
import sys
import threading
from collections.abc import Callable, Generator, MutableMapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Self, overload

if TYPE_CHECKING:
    import vapoursynth as vs

__all__ = ["Backend", "FeelBackend"]

# Guards the context manager below. The vsrgtools singletons are global, so two
# threads swapping them at once would restore the wrong values. RLock also
# allows nesting in the same thread.
_backend_lock = threading.RLock()


def _drop_unsupported(func: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop keywords the filter does not accept.

    vs-jetpack passes extra args of its own, and VapourSynth rejects unknown
    names, so filter by the plugin's own signature.
    """
    signature = getattr(func, "__signature__", None)
    if signature is None:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in signature.parameters}


def _check_fp16(fp16: bool | None) -> None:
    """Refuse the one value that vsfeel can't do. ``None`` is the default of vsscale's backends."""
    if fp16 is not None and not fp16:
        raise ValueError(
            "vsfeel.Backend: fp16=False is not supported, ArtCNN always runs in fp16 if the GPU can"
        )


def _cpu_in_cpu_out(func: Callable[..., vs.VideoNode]) -> Callable[..., vs.VideoNode]:
    """Download the result if the clip was in CPU memory. A workaround for vs-jetpack.

    Functions such as ``vsdenoise.decrease_size`` merge what ``bilateral`` or
    ``gauss_blur`` returns with their own CPU clip. vsfeel returns a GPU clip, and
    VapourSynth refuses to merge the two. So each of these calls costs an extra
    download.

    Drop this function and its use in ``FeelBackend.__call__`` when vs-jetpack (3.0.0)
    handles GPU clips there itself. Nothing else depends on it.
    """
    signature = inspect.signature(func)

    @wraps(func)
    def call(*args: Any, **kwargs: Any) -> vs.VideoNode:
        out = func(*args, **kwargs)
        given = signature.bind(*args, **kwargs).arguments
        # With an explicit backend, the caller expects a GPU clip.
        explicit = isinstance(given.get("backend"), FeelBackend)
        if out.gpu_resident and not given["clip"].gpu_resident and not explicit:
            out = out.std.GPUDownload()
        return out

    return call


class _FeelBM3DPlugin:
    """Pretend to be the ``core.vsfeel`` plugin for vs-jetpack.

    Exposes ``core.vsfeel.BM3D`` under the name vs-jetpack looks up. The
    wrapper accepts the extra args other BM3D plugins take and drops what the
    build does not declare.
    """

    def __init__(self, func: Any = None) -> None:
        # Lets tests pass a fake function, for builds without `chroma`.
        self._func = func

    def _target(self) -> Any:
        if self._func is not None:
            return self._func

        import vapoursynth as vs

        # Looked up on the live core each time, never saved. See `BM3D`.
        return vs.core.vsfeel.BM3D

    @property
    def BM3D(self) -> Any:
        """``core.vsfeel.BM3D``, built on the live core.

        A fresh wrapper on each access, since the ``Backend`` object outlives
        the VapourSynth setup. After a vsview reload the old core is gone, so
        a saved function would fail. Looking it up here keeps it working.
        """
        func = self._target()
        native = func.__signature__
        # Forward only what the actual build accepts. Older builds without
        # `chroma` reject it.
        declares_chroma = "chroma" in native.parameters
        sig = native
        if not declares_chroma:
            # Still list it, so this looks like the other BM3D plugins.
            chroma = inspect.Parameter("chroma", inspect.Parameter.KEYWORD_ONLY, default=False)
            sig = native.replace(parameters=[*native.parameters.values(), chroma])

        def bm3d_call(*args: Any, **kwargs: Any) -> vs.VideoNode:
            # vsdenoise derives chroma from the clip and a caller may pass it
            # too, so pop it before re-adding the single forwarded value.
            chroma_value = kwargs.pop("chroma", False)
            forwarded = _drop_unsupported(func, kwargs)
            if declares_chroma:
                forwarded["chroma"] = int(bool(chroma_value))
            return func(*args, **forwarded)

        bm3d_call.__signature__ = sig  # type: ignore[attr-defined]
        return bm3d_call

    # vs-jetpack 2 looked the function up under this name; 3 calls
    # `backend.function` instead. Kept for Python 3.12, which cannot install 3.
    BM3Dv2 = BM3D


@dataclass(init=False, repr=False, eq=False)  # so vsscale can name a keyword it cannot pass on
class FeelBackend:
    """Backend for vs-jetpack's ``backend=`` arguments.

    One instance works for every wrapper, since each wrapper only calls its
    own filter. Method names match the filter names, since vs-jetpack looks
    them up that way and ``_dispatch`` passes them on.
    """

    value = "vsfeel"
    """Plugin name. Read by wrappers that pick the plugin themselves."""

    supports_mclip = True
    """Whether EEDI3 accepts an mclip. Read by vsaa.based_aa."""

    supports_h = True
    """Whether columns can be interpolated directly (EEDI3H)."""

    @property
    def should_h(self) -> bool:
        """Whether to interpolate columns directly.

        vsfeel has ``EEDI3H``, so this is just ``supports_h``.
        """
        return self.supports_h

    @staticmethod
    def transpose(
        clip: vs.VideoNode,
        *,
        sclip: vs.VideoNode | None = None,
        mclip: vs.VideoNode | None = None,
        **kwargs: Any,
    ) -> tuple[vs.VideoNode, MutableMapping[str, vs.VideoNode | None]]:
        """Transpose the clip and its helper clips.

        Fallback for when ``should_h`` is false. vsfeel normally uses
        ``EEDI3H`` directly, so this only runs for subclasses with
        ``supports_h`` turned off.
        """
        import vapoursynth as vs

        if isinstance(sclip, vs.VideoNode):
            sclip = sclip.std.Transpose()

        if isinstance(mclip, vs.VideoNode):
            mclip = mclip.std.Transpose()

        return clip.std.Transpose(), kwargs | {"sclip": sclip, "mclip": mclip}

    def resolve(self) -> Self:
        """Return this backend itself.

        vs-jetpack enums map AUTO to the default this way. A picked backend
        stays as is.
        """
        return self

    def _dispatch(self, func: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> vs.VideoNode:
        plugin_func = getattr(args[0].vsfeel, func)
        return plugin_func(*args[1:], **_drop_unsupported(plugin_func, kwargs))

    def Bilateral(self, clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        return self._dispatch("Bilateral", (clip, *args), kwargs)

    def NLMeans(self, clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        return self._dispatch("NLMeans", (clip, *args), kwargs)

    def DFTTest(self, clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        return self._dispatch("DFTTest", (clip, *args), kwargs)

    def EEDI3(
        self,
        clip: vs.VideoNode,
        field: int,
        *args: Any,
        sclip: vs.VideoNode | None = None,
        mclip: vs.VideoNode | None = None,
        **kwargs: Any,
    ) -> vs.VideoNode:
        """Run ``core.vsfeel.EEDI3``.

        Both helper clips pass through since vsfeel supports ``mclip``.
        ``field`` must be passed by position, like the reference, so keywords
        alone are not enough.
        """
        if self.supports_mclip:
            aux = {"sclip": sclip, "mclip": mclip}
        else:
            aux = {"sclip": sclip}
        return self._dispatch("EEDI3", (clip, field, *args), aux | kwargs)

    def EEDI3H(
        self,
        clip: vs.VideoNode,
        field: int,
        *args: Any,
        sclip: vs.VideoNode | None = None,
        mclip: vs.VideoNode | None = None,
        **kwargs: Any,
    ) -> vs.VideoNode:
        """Run ``core.vsfeel.EEDI3H``.

        Uses ``EEDI3H`` when ``should_h`` holds, else falls back to transpose,
        EEDI3, transpose. The reference CPU backend has no ``EEDI3H`` and
        always falls back.
        """
        if self.should_h:
            if self.supports_mclip:
                tclips = {"sclip": sclip, "mclip": mclip}
            else:
                tclips = {"sclip": sclip}
            return self._dispatch("EEDI3H", (clip, field, *args), tclips | kwargs)
        clip, tclips = self.transpose(clip, sclip=sclip, mclip=mclip, **kwargs)
        return self.EEDI3(clip, field, *args, **tclips).std.Transpose()

    @property
    def __class__(self) -> type:  # type: ignore[override]
        """Also a backend of vsscale, whose ``ArtCNN`` takes nothing else.

        ``isinstance`` asks here, too. vsscale is not imported for it: whoever
        passes this to ``ArtCNN`` has done that.
        """
        base = sys.modules.get("vsscale.mlrt.backend.base")
        return type("FeelBackend", (type(self), base.Backend), {}) if base else type(self)

    def inference(
        self,
        clips: vs.VideoNode | Sequence[vs.VideoNode],
        network_path: str | os.PathLike[str],
        /,
        overlap: tuple[int, int],
        tilesize: tuple[int, int],
        *,
        flexible: bool = False,
        **kwargs: Any,
    ) -> vs.VideoNode | list[vs.VideoNode]:
        """Run ``core.vsfeel.Model``, called by vsscale's ``ArtCNN``.

        With ``flexible``, every output plane is a clip of its own. A CPU clip
        gives CPU clips back: vsscale joins them with CPU planes, and VapourSynth
        refuses to mix the two.
        """
        import vapoursynth as vs

        if flexible:
            kwargs["flexible_output_prop"] = "Plane"
        out = vs.core.vsfeel.Model(clips, network_path, overlap, tilesize, **kwargs)
        planes = [out]
        if flexible:
            planes = [out["clip"].std.PropToClip(f"Plane{i}") for i in range(out["num_planes"])]
        if not (clips if isinstance(clips, vs.VideoNode) else clips[0]).gpu_resident:
            planes = [plane.std.GPUDownload() for plane in planes]
        return planes if flexible else planes[0]

    @property
    def plugin(self) -> _FeelBM3DPlugin:
        """Plugin lookup for wrappers that find the function themselves.

        vs-jetpack 2 reads ``plugin.BM3Dv2`` here. vs-jetpack 3 reads
        ``function`` instead.
        """
        if self._plugin is None:
            self._plugin = _FeelBM3DPlugin()
        return self._plugin

    @property
    def function(self) -> Any:
        """The BM3D entry point ``vsdenoise.bm3d`` calls directly.

        vs-jetpack 3 reads ``backend.function`` and drives it as
        ``function(clip, ref, sigma, **args)``; the wrapper here drops the
        args the installed build does not declare.
        """
        return self.plugin.BM3D

    def __init__(self, *, fp16: bool | None = None) -> None:
        _check_fp16(fp16)
        self._plugin: _FeelBM3DPlugin | None = None

    @overload
    def __call__(
        self, *, bilateral: bool = ..., gauss_blur: bool = ..., fp16: None = ...
    ) -> AbstractContextManager[Self]: ...

    @overload
    def __call__(self, *, fp16: bool) -> Self: ...

    def __call__(
        self, *, bilateral: bool = True, gauss_blur: bool = True, fp16: bool | None = None
    ) -> Self | AbstractContextManager[Self]:
        """Return a context manager, see ``_as_default``, or with ``fp16`` this backend itself.

        ``fp16=True`` changes nothing. It lets ``ArtCNN(backend=Backend.TRT(fp16=True))``
        become ``ArtCNN(backend=vsfeel.Backend(fp16=True))``.
        """
        if fp16 is None:
            return self._as_default(bilateral=bilateral, gauss_blur=gauss_blur)
        _check_fp16(fp16)
        return self

    @contextmanager
    def _as_default(self, *, bilateral: bool, gauss_blur: bool) -> Generator[Self, None, None]:
        """Route the ``backend=`` defaults of vs-jetpack through vsfeel.

        Usage (no vs-jetpack changes needed)::

            with vsfeel.Backend():
                based = based_aa(clip, backend=vsfeel.Backend)

        With no arguments this swaps the default backend of every supported
        wrapper singleton (currently ``vsrgtools.bilateral`` and
        ``vsrgtools.gauss_blur``, the only wrappers with a settable global
        default) for the length of the block, then restores the old defaults.
        Every other wrapper (``nl_means``, ``bm3d``, ``DFTTest``, ``EEDI3``)
        takes its backend per call, so pass ``backend=`` for those. An explicit
        ``backend=`` keyword always wins, and nesting works (each level
        restores its own values).

        Inside the block, both return a CPU clip for a CPU clip, because vs-jetpack
        merges the two. That costs an extra download per call and can go when
        vs-jetpack handles GPU clips there, see ``_cpu_in_cpu_out``. A GPU clip
        still gives a GPU clip, and so does an explicit ``backend=vsfeel.Backend``.

        The singletons check assignments through a ``Backend(value)`` check
        that rejects outside objects, so this writes their ``_backend`` slots
        directly instead of using the setters. A module-level lock keeps
        threads entering the block from mixing up snapshots.
        """
        targets: list[Any] = []
        if bilateral:
            try:
                from vsrgtools import bilateral as _bilateral

                targets.append(_bilateral)
            except ImportError:
                pass
        if gauss_blur:
            try:
                from vsrgtools import gauss_blur as _gauss_blur

                targets.append(_gauss_blur)
            except ImportError:
                pass
        with _backend_lock:
            saved = [(fn._backend, fn._func) for fn in targets]
            for fn in targets:
                fn._backend = self
                fn._func = _cpu_in_cpu_out(fn._func)
            try:
                yield self
            finally:
                for fn, old in zip(targets, saved):
                    fn._backend, fn._func = old


Backend = FeelBackend()
