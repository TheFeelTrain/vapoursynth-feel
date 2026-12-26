import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import vapoursynth as vs

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
CLIP_PATH = os.path.join(TESTS_DIR, "bigbuckbunny_360p_grain.mp4")
CLIP_FRAMES = 24
WIDTH = 640
HEIGHT = 360

# One half step at |v| in [0.5, 1): the most a store that rounds an f32 result
# once to half can move a sample. Shared so the same filter/depth is graded at
# the same bound in every file (a value above the unit peak doubles it; a value
# on a tie can flip one step when the f32 result jitters).
F16_STEP = 4.8828125e-4

# NNEDI3's f16 output against the reference's: one rounded sample (F16_STEP) from
# an f32 result that the reference's half accumulation is itself up to 2.6e-3
# away from. Measured 3.05e-3 at nsize=3. Shared by test_nnedi3 and test_rgb.
F16_REFERENCE_MAX = 3.5e-3


def _source(path, frames=CLIP_FRAMES):
    core = vs.core
    if hasattr(core, "bs"):
        clip = core.bs.VideoSource(path)
    elif hasattr(core, "ffms2"):
        clip = core.ffms2.Source(path)
    else:
        raise RuntimeError("no source plugin available (need bs or ffms2)")
    if frames is not None and clip.num_frames > frames:
        clip = core.std.Trim(clip, first=0, length=frames)
    return clip


def source_clip(frames=CLIP_FRAMES):
    """The committed test clip, trimmed to the fixture length.

    Every clip a test derives from the source must go through here: the file is
    300 frames but the fixtures expose ``CLIP_FRAMES``, and a filter with
    temporal state sees a different window at the 24-frame boundary than at
    frame 24 of the full file.
    """
    return _source(CLIP_PATH, frames)


def _plane_size(frame, plane):
    """Visible width/height of ``plane`` in this frame's format."""
    fmt = frame.format
    ss_w = ss_h = 0
    if plane > 0 and fmt.num_planes > 1:
        # VapourSynth stores the log2 subsampling factor for the chroma planes.
        ss_w = fmt.subsampling_w or 0
        ss_h = fmt.subsampling_h or 0
    w = (frame.width + (1 << ss_w) - 1) >> ss_w
    h = (frame.height + (1 << ss_h) - 1) >> ss_h
    return w, h


def format_dtype(fmt):
    """Numpy dtype for one sample of a VapourSynth format.

    A float format is half when its bit depth is 16 (GRAYH/YUV420PH/RGBH), so
    reading a half plane as float32 would reinterpret its 2-byte samples.
    """
    if fmt.sample_type == vs.FLOAT:
        return np.float16 if fmt.bits_per_sample == 16 else np.float32
    return np.uint16


def dtype_for_bits(bits):
    """Numpy dtype for ``bits``-bit integer output (any non-16 -> float32)."""
    return np.uint16 if bits == 16 else np.float32


def widen_half(clip):
    """The f32 clip carrying ``clip``'s half samples (an exact container
    change, not an independent depth conversion)."""
    return vs.core.resize.Point(clip, format=vs.GRAYS)


def transfers(build):
    """The implicit transfers the core inserted while building this graph.

    The core logs them when the consuming node is *created*, so the handler has
    to wrap the construction, not the frame pull. Returns the built node and
    the insertion messages.
    """
    messages: list[str] = []
    handle = vs.core.add_log_handler(lambda level, msg: messages.append(msg))
    try:
        node = build()
    finally:
        vs.core.remove_log_handler(handle)
    return node, [m for m in messages if "automatically inserted" in m]


def plane_to_ndarray(frame, plane, dtype=np.float32):
    """Copy one *visible* plane of a VapourSynth frame into a fresh ndarray.

    This is stride-aware: each visible row is sliced out of the frame's actual
    row pitch, so cropped / padded planes (where ``stride != width *
    itemsize``) read correctly.  The result is a copy and therefore never
    aliases frame memory, which VapourSynth recycles as soon as the Python
    wrapper of a temporary frame is dropped.
    """
    dt = np.dtype(dtype)
    w, h = _plane_size(frame, plane)
    stride = frame.get_stride(plane)
    raw = np.ctypeslib.as_array(
        ctypes.cast(frame.get_read_ptr(plane), ctypes.POINTER(ctypes.c_uint8)),
        shape=(h, stride),
    )
    return raw[:, : w * dt.itemsize].copy().view(dt).reshape(h, w)


def plane(frame, plane, width=None, height=None, dtype=None):
    """Stride-aware, copying plane read for test call sites.

    The visible geometry is derived from the frame; ``width``/``height``, when
    given, are asserted against it instead of silently ignored. ``dtype=None``
    reads the frame's native sample type (float32 or uint16); pass one
    explicitly to reinterpret, e.g. ``np.uint16`` for whole-code comparisons.
    """
    if dtype is None:
        dtype = format_dtype(frame.format)
    w, h = _plane_size(frame, plane)
    if width is not None:
        assert width == w, f"plane {plane}: width {width} != visible width {w}"
    if height is not None:
        assert height == h, f"plane {plane}: height {height} != visible height {h}"
    return plane_to_ndarray(frame, plane, dtype)


def frame_to_ndarray(frame, dtype=np.float32, plane=0):
    """Plane-0 convenience wrapper around :func:`plane_to_ndarray`."""
    return plane_to_ndarray(frame, plane, dtype)


def plane_to_float64(frame, plane):
    """Visible plane widened to float64 (NaN-safe comparisons)."""
    return plane_to_ndarray(frame, plane, format_dtype(frame.format)).astype(np.float64)


def max_diff(a_node, b_node, planes=None, frames=(0, 11, 23)):
    """Worst absolute difference between two clips' visible planes.

    Finiteness is asserted on both sides first: Python's ``max(0.0, nan) ==
    0.0`` makes a bare ``max()`` over the difference report a perfect 0.0 match
    for any non-finite image, so a NaN would silently pass every comparison.
    ``planes=None`` means every plane of the frame.
    """
    worst = 0.0
    for n in frames:
        fa, fb = a_node.get_frame(n), b_node.get_frame(n)
        sel = range(fa.format.num_planes) if planes is None else planes
        for p in sel:
            x, y = plane_to_float64(fa, p), plane_to_float64(fb, p)
            assert np.isfinite(x).all(), f"non-finite first clip at frame {n} plane {p}"
            assert np.isfinite(y).all(), f"non-finite second clip at frame {n} plane {p}"
            worst = max(worst, float(np.abs(x - y).max()))
    return worst


def assert_all_frames_finite(node, frames=None, plane=0):
    """Every frame's visible plane must be finite (float64 widening)."""
    frames = range(node.num_frames) if frames is None else frames
    for n in frames:
        a = plane_to_float64(node.get_frame(n), plane)
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"


def assert_changes_on_clip(out, src, frames=None, plane=0, what="filter"):
    """Anti-vacuity: ``out`` must alter ``src`` somewhere.

    A finiteness (or uint16 range) assertion alone passes for an identity
    filter, so every such test also has to show the filter did something.
    """
    frames = range(out.num_frames) if frames is None else frames
    worst = 0.0
    for n in frames:
        d = plane_to_float64(out.get_frame(n), plane) - plane_to_float64(src.get_frame(n), plane)
        assert np.isfinite(d).all(), f"non-finite difference at frame {n}"
        worst = max(worst, float(np.abs(d).max()))
    assert worst > 0.0, f"{what} left the noise input unchanged (identity filter)"


def cpu_node(node):
    """A clip whose frames the host can read.

    A GPU-resident frame has no host pointer (``get_read_ptr`` raises), so a
    test that reads pixels has to insert ``std.GPUDownload`` first. Doing it
    here keeps every other test free of residency plumbing, and a CPU node --
    still what every unported filter returns -- passes through untouched.
    """
    if getattr(node, "gpu_resident", False):
        return vs.core.std.GPUDownload(clip=node)
    return node


def eval_parallel(filter_func, clip, plane=0, dtype=None, timeout=180.0, **kwargs):
    """Evaluate every frame of a filter node concurrently, the way vspipe does.

    Sequential ``get_frame`` calls keep at most one frame in flight, so the
    pipelined multi-stream path (parallel ``arAllFramesReady`` invocations,
    reused command buffers and fences across streams) is never exercised.
    Requesting all frames from worker threads at once forces the deep pipeline
    and with it the cross-stream synchronization.

    ``filter_func`` is the module's ``_run`` builder and ``kwargs`` its
    arguments. The join waits at most ``timeout`` in total; a filter that
    deadlocks fails the test with the number of stuck workers instead of
    hanging the suite, and a worker exception is re-reported rather than
    swallowed.
    """
    node = cpu_node(filter_func(clip, **kwargs))
    frames = [None] * node.num_frames
    errors = []

    def worker(n):
        try:
            frames[n] = plane_to_ndarray(
                node.get_frame(n), plane, format_dtype(node.format) if dtype is None else dtype
            )
        except BaseException as exc:  # reported below; must not die silently
            errors.append(f"frame {n}: {type(exc).__name__}: {exc}")

    threads = [
        threading.Thread(target=worker, args=(n,), daemon=True) for n in range(node.num_frames)
    ]
    deadline = time.monotonic() + timeout
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    hung = sum(1 for t in threads if t.is_alive())
    assert not errors, f"parallel load failed: {'; '.join(errors[:4])}"
    assert hung == 0, (
        f"parallel load deadlocked: {hung}/{len(threads)} workers still alive after {timeout:g}s"
    )
    assert all(f is not None for f in frames)
    return frames


def check_all_frames_finite(filter_func, clip, **kwargs):
    """Run a filter and assert every frame is finite GRAYS output."""
    out = filter_func(clip, **kwargs)
    assert_grays(out)
    assert_all_frames_finite(out)
    return out


# ---------------------------------------------------------------------------
# Reference-comparison subprocess protocol
# ---------------------------------------------------------------------------
#
# Reference plugins are crash-prone and a vsfeel bug can segfault too, so a
# comparison runs in a subprocess.  To distinguish "the reference is missing /
# failed" (skip) from "vsfeel failed" (fail), the compare script prints:
#
#     REF ok                       reference frames materialised successfully
#     REF unavailable: <reason>    reference plugin missing or its eval failed
#     VSFEEL fail: <reason>        vsfeel-side failure the script detected
#     RESULT <json>                final comparison payload
#
# The reference frames must be materialised (and copied into numpy) *before*
# the vsfeel node is constructed or read, and `REF ok` printed at that point.


def pytest_addoption(parser):
    parser.addoption(
        "--require-references",
        action="store_true",
        default=False,
        help="fail instead of skipping when a reference plugin is unavailable",
    )


# Set below, before the test files are imported, as some ask for their reference at
# the top.  A missing reference silently deletes the correctness net, so the default
# is to skip but this switch makes it loud.
_REQUIRE_REFERENCES = False


def pytest_configure(config):
    global _REQUIRE_REFERENCES
    _REQUIRE_REFERENCES = config.getoption("--require-references")


class ReferenceUnavailable(RuntimeError):
    """The reference plugin or the reference-side evaluation failed."""


def skip_or_fail_reference(reason):
    """Skip because a reference is unavailable, or fail under
    ``--require-references`` (which exists to keep a missing reference from
    silently deleting the correctness net)."""
    if _REQUIRE_REFERENCES:
        pytest.fail(f"reference required but unavailable (--require-references): {reason}")
    pytest.skip(reason, allow_module_level=True)


def require_optional(module):
    """Import an optional oracle, skipping only in a non-strict run.

    ``pytest.importorskip`` would skip a missing oracle even when the run
    demands every reference be present, which silently deletes its coverage.
    """
    try:
        return __import__(module)
    except ImportError:
        skip_or_fail_reference(f"optional oracle {module} is not installed")


def reference_or_skip(plugin, func=None):
    """Return ``core.<plugin>`` (or ``core.<plugin>.<func>``).

    Skips when the reference plugin is not installed; with
    ``--require-references`` the absence is a failure instead.
    """
    ref = getattr(vs.core, plugin, None)
    name = plugin if func is None else f"{plugin}.{func}"
    if ref is not None and (func is None or hasattr(ref, func)):
        return ref
    skip_or_fail_reference(f"no {name} reference plugin")


_REF_OK = "REF ok"
_REF_UNAVAILABLE = "REF unavailable:"
_VSFEEL_FAIL = "VSFEEL fail:"
_RESULT = "RESULT "


def _as_text(data):
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data


def _tail(text, n=25):
    lines = _as_text(text).splitlines()
    return "\n".join(lines[-n:]) if lines else "(empty)"


def run_compare_subprocess(code, argv=(), timeout=600.0, env=None):
    """Run a comparison script in a subprocess and parse its report.

    Returns the JSON payload printed on the ``RESULT`` line.  ``env`` adds
    overrides to the inherited environment (e.g. a queue-cap knob).

    Raises :class:`ReferenceUnavailable` when the reference could not be
    materialised (missing plugin, its own evaluation failed, or the subprocess
    died/hung before printing ``REF ok``).  Raises :class:`AssertionError`,
    with the captured stdout/stderr tail, when the reference ran but the
    vsfeel side failed (exception, crash, timeout, malformed/missing result).
    """
    argv = [str(a) for a in argv]
    run_env = {**os.environ, **env} if env else None
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
        stdout = _as_text(proc.stdout)
        stderr = _as_text(proc.stderr)
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        stdout = _as_text(exc.stdout)
        stderr = _as_text(exc.stderr)
        returncode = None
        timed_out = True

    ref_ok = False
    ref_reason = None
    vsfeel_reason = None
    payload = None
    for line in stdout.splitlines():
        s = line.strip()
        if s == _REF_OK:
            ref_ok = True
        elif s.startswith(_REF_UNAVAILABLE):
            ref_reason = s[len(_REF_UNAVAILABLE) :].strip()
        elif s.startswith(_VSFEEL_FAIL):
            vsfeel_reason = s[len(_VSFEEL_FAIL) :].strip()
        elif s.startswith(_RESULT):
            payload = s[len(_RESULT) :].strip()

    status = "timed out after %.0fs" % timeout if timed_out else "exited %s" % returncode
    diag = "compare subprocess %s\n--- stdout tail ---\n%s\n--- stderr tail ---\n%s" % (
        status,
        _tail(stdout),
        _tail(stderr),
    )

    if vsfeel_reason is not None:
        raise AssertionError(
            "vsfeel failed in comparison subprocess: %s\n%s"
            % (vsfeel_reason or "unspecified", diag)
        )
    if ref_reason is not None:
        raise ReferenceUnavailable(ref_reason or "unspecified reference failure")
    if timed_out:
        if ref_ok:
            raise AssertionError(
                "comparison subprocess timed out after %.0fs; the reference "
                "materialised, so vsfeel or the comparison hung\n%s" % (timeout, diag)
            )
        raise ReferenceUnavailable(
            "reference subprocess timed out after %.0fs before materialising\n%s" % (timeout, diag)
        )
    if not ref_ok:
        raise ReferenceUnavailable(
            "reference subprocess failed before materialising (exit %s)\n%s" % (returncode, diag)
        )
    if returncode != 0:
        raise AssertionError(
            "comparison subprocess exited %s after the reference materialised\n%s"
            % (returncode, diag)
        )
    if payload is None:
        raise AssertionError("comparison subprocess produced no RESULT line\n%s" % diag)
    try:
        return json.loads(payload)
    except ValueError as exc:
        raise AssertionError(
            "comparison RESULT was not valid JSON: %r\n%s" % (payload, diag)
        ) from exc


def compare_or_skip(code, argv=(), timeout=600.0, env=None):
    """Like :func:`run_compare_subprocess`, but skip on a bad reference."""
    try:
        return run_compare_subprocess(code, argv, timeout, env=env)
    except ReferenceUnavailable as exc:
        skip_or_fail_reference(f"reference unavailable: {exc}")


# Inline prelude for the compare scripts (they run as ``python -c`` subprocesses
# and cannot import this module).  ``read_plane`` is the stride-aware, copying
# reader the subprocess uses for every plane.
COMPARE_PRELUDE = '''\
import ctypes
import numpy as np


def _plane_dims(frame, plane):
    fmt = frame.format
    ss_w = fmt.subsampling_w if plane > 0 and fmt.num_planes > 1 else 0
    ss_h = fmt.subsampling_h if plane > 0 and fmt.num_planes > 1 else 0
    return (((frame.width + (1 << ss_w) - 1) >> ss_w),
            ((frame.height + (1 << ss_h) - 1) >> ss_h))


def read_plane(frame, plane, dtype):
    """Copy one visible plane out of the frame, honouring the row pitch."""
    dt = np.dtype(dtype)
    w, h = _plane_dims(frame, plane)
    raw = np.ctypeslib.as_array(
        ctypes.cast(frame.get_read_ptr(plane), ctypes.POINTER(ctypes.c_uint8)),
        shape=(h, frame.get_stride(plane)))
    return raw[:, :w * dt.itemsize].copy().view(dt).reshape(h, w)


def cpu_node(node):
    """A clip whose frames the host can read (see conftest.cpu_node).

    Inside a comparison subprocess a GPU-resident frame has no host pointer, so
    reading pixels requires std.GPUDownload; a CPU node passes through.
    """
    import vapoursynth as _vs
    return _vs.core.std.GPUDownload(clip=node) if node.gpu_resident else node
'''


# ---------------------------------------------------------------------------
# Generic one-case reference comparison
# ---------------------------------------------------------------------------
#
# Reference plugins are crash-prone, so every reference comparison runs in a
# subprocess (see the protocol above).  A test describes its case with
# :func:`reference_spec` and calls :func:`reference_compare`; the script below
# builds the clip, materialises the reference before touching vsfeel, then
# compares the requested frames/planes.

REFERENCE_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys
import vapoursynth as vs

core = vs.core


def build_clip(spec):
    src = core.bs.VideoSource(spec["source"])
    # The fixtures expose CLIP_FRAMES frames; the subprocess must build the
    # same clip or a temporal filter sees a different window at its last frame.
    nframes = spec.get("nframes")
    if nframes and src.num_frames > nframes:
        src = core.std.Trim(src, first=0, length=nframes)
    gray = lambda: core.std.ShufflePlanes(src, 0, vs.GRAY)
    kind = spec["clip"]
    if kind == "gray8":
        clip = gray()
    elif kind == "gray16":
        clip = core.fmtc.bitdepth(gray(), bits=16, fulls=True, fulld=True)
    elif kind == "grays":
        clip = core.fmtc.bitdepth(gray(), bits=32, fulls=True, fulld=True)
    elif kind == "grays_ties":
        # The low bit of the grain as two exact f32 levels: every block
        # distance is a small multiple of 2^-12, so most candidates tie.
        clip = core.std.Lut(gray(), function=lambda x: x & 1)
        clip = core.std.Expr(clip, "x 64 /", vs.GRAYS)
    elif kind == "grays_strays":
        # Zero, with a sample one 8-bit code off here and there, like flat chroma.
        clip = core.std.Lut(gray(), function=lambda x: x % 41 == 0)
        clip = core.std.Expr(clip, "x 255 /", vs.GRAYS)
    elif kind == "grays_dither_edge":
        # One line of 10-bit dither on a flat that ends at a black bar. The
        # variance of an 8x6 window at (64, 5) is 1.1903e-7.
        flat = lambda w, h, v: core.std.BlankClip(
            width=w, height=h, format=vs.GRAYS, length=nframes, color=v / 1023)
        clip = core.std.StackHorizontal([
            core.std.StackVertical([flat(68, 4, 920), flat(68, 1, 921),
                                    flat(68, 11, 920)]),
            flat(1, 16, 920), flat(59, 16, 0)])
    elif kind == "grayh":
        # a half clip built from the one the f32 tests use, so the two rows of a
        # comparison carry the same content
        clip = core.fmtc.bitdepth(gray(), bits=32, fulls=True, fulld=True)
        clip = core.resize.Point(clip, format=vs.GRAYH)
    elif kind == "yuv420p16_fmtc":
        clip = core.fmtc.bitdepth(src, bits=16, fulls=True, fulld=True)
    elif kind == "yuv420ps":
        clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    elif kind == "yuv420ph":
        clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
        clip = core.resize.Point(clip, format=vs.YUV420PH)
    elif kind == "yuv444ph":
        clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
        clip = core.resize.Point(clip, format=vs.YUV444PH)
    elif kind == "yuv420p16":
        clip = core.resize.Bicubic(src, format=vs.YUV420P16)
    elif kind == "yuv444p16":
        clip = core.resize.Bicubic(src, format=vs.YUV444P16)
    elif kind == "rgbs":
        clip = core.resize.Bicubic(src, format=vs.RGBS, matrix_in_s="709")
    elif kind == "rgbh":
        # the half sibling of `rgbs`, built the way the fixture builds it
        clip = core.resize.Bicubic(src, format=vs.RGBS, matrix_in_s="709")
        clip = core.resize.Point(clip, format=vs.RGBH)
    elif kind == "rgb48":
        clip = core.resize.Bicubic(src, format=vs.RGB48, matrix_in_s="709")
    else:
        raise SystemExit("bad clip kind %r" % kind)
    if spec.get("crop"):
        clip = core.std.Crop(clip, **spec["crop"])
    if spec.get("props"):
        clip = core.std.SetFrameProps(clip, **spec["props"])
    return clip


def build_guide(clip, spec):
    kind = (spec or {}).get("kind", "none")
    if kind == "none":
        return None
    if kind == "same":
        return clip
    if kind == "flipvertical":
        return core.std.FlipVertical(clip)
    if kind == "boxblur":
        return core.std.BoxBlur(clip, hradius=spec.get("hradius", 5),
                                vradius=spec.get("vradius", 5))
    if kind == "resize":
        return core.resize.Bicubic(clip, width=clip.width, height=clip.height,
                                   format=clip.format)
    raise SystemExit("bad guide kind %r" % kind)


spec = json.loads(sys.argv[1])
clip = build_clip(spec)
if spec.get("upload"):
    clip = core.std.GPUUpload(clip)
guide = build_guide(clip, spec.get("guide"))
frames = spec.get("frames", [0, 11, 23])
if clip.format.sample_type == vs.FLOAT:
    dt = np.float16 if clip.format.bits_per_sample == 16 else np.float32
else:
    dt = np.uint16
planes = spec.get("planes") or list(range(clip.format.num_planes))
diff_tol = float(spec.get("diff_tol", 0.0))
kwargs = dict(spec.get("kwargs") or {})
# Arguments the reference understands and vsfeel does not (nnedi3vk's
# coopvec) apply to the reference call only.
ref_kwargs = dict(spec.get("ref_kwargs") or {})
if guide is not None:
    kwargs[spec.get("guide_kwarg", "ref")] = guide

ref_func = getattr(getattr(core, spec["plugin"], None), spec["filter"], None)

# --- reference phase: materialise and copy before touching vsfeel ---
try:
    if ref_func is None:
        raise RuntimeError("no %s.%s reference" % (spec["plugin"], spec["filter"]))
    ref_node = ref_func(clip, **{**kwargs, **ref_kwargs})
    # A GPU-resident reference (knlmvk) has no host pointer, so it is
    # downloaded first; a CPU-resident one passes through untouched.
    ref_node = cpu_node(ref_node)
    ref_frames = [[read_plane(ref_node.get_frame(n), p, dt) for p in planes]
                  for n in frames]
except Exception as exc:
    print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(2)
# A non-finite reference sample makes the comparison meaningless, and reporting
# it as a vsfeel failure has already misled one investigation: treat it as an
# unavailable oracle. (NLMeans wref=0 is the case that does this: the reference
# evaluates 0/0 where vsfeel falls back to a finite centre sample.)
for n, ref_planes in zip(frames, ref_frames):
    for p, b in zip(planes, ref_planes):
        if not np.isfinite(b.astype(np.float64)).all():
            print("REF unavailable: non-finite reference at frame %d plane %d" % (n, p),
                  flush=True)
            raise SystemExit(2)
print("REF ok", flush=True)

# --- vsfeel phase ---
try:
    kwargs.update(spec.get("vsfeel_kwargs") or {})
    my_node = cpu_node(getattr(core.vsfeel, spec.get("vsfeel_filter", spec["filter"]))(clip, **kwargs))
    maxdiff = 0.0
    ndiff = 0
    total = 0
    for n, ref_planes in zip(frames, ref_frames):
        frame = my_node.get_frame(n)
        for p, b in zip(planes, ref_planes):
            a = read_plane(frame, p, dt)
            if not np.isfinite(a.astype(np.float64)).all():
                print("VSFEEL fail: non-finite at frame %d plane %d" % (n, p), flush=True)
                raise SystemExit(3)
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            maxdiff = max(maxdiff, float(d.max()))
            ndiff += int((d > diff_tol).sum())
            total += int(d.size)
except SystemExit:
    raise
except Exception as exc:
    print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("RESULT " + json.dumps({
    "maxdiff": maxdiff,
    "ndiff_frac": (ndiff / total) if total else 0.0,
    "width": my_node.width,
    "height": my_node.height,
    "num_frames": my_node.num_frames,
}), flush=True)
"""
)


def reference_spec(
    plugin,
    filter,
    clip,
    frames=(0, 11, 23),
    planes=None,
    kwargs=None,
    ref_kwargs=None,
    vsfeel_kwargs=None,
    guide=None,
    guide_kwarg="ref",
    crop=None,
    props=None,
    vsfeel_filter=None,
    source=None,
    diff_tol=None,
    upload=False,
):
    """Build the JSON spec consumed by :data:`REFERENCE_SCRIPT`.

    ``clip`` names the input format ("grays", "gray16", "yuv420p16", ...);
    ``ref_kwargs`` go only to the reference call, for an argument the
    reference has and vsfeel does not (e.g. nnedi3vk's ``coopvec``), and
    ``vsfeel_kwargs`` only to vsfeel's;
    ``guide`` is a JSONable description of the joint-filter clip, if any;
    ``props`` are frame properties to set on the clip;
    ``source`` overrides the input file (default: the committed noise clip);
    ``diff_tol`` counts only differences above it in ``ndiff_frac`` (default:
    any nonzero difference); ``upload`` puts the clip in GPU memory, for a
    reference whose CPU path refuses the arguments.
    """
    spec = {
        "source": source or CLIP_PATH,
        "clip": clip,
        "plugin": plugin,
        "filter": filter,
        "nframes": int(CLIP_FRAMES),
        "frames": list(frames),
        "kwargs": dict(kwargs or {}),
    }
    if ref_kwargs is not None:
        spec["ref_kwargs"] = dict(ref_kwargs)
    if vsfeel_kwargs is not None:
        spec["vsfeel_kwargs"] = dict(vsfeel_kwargs)
    if planes is not None:
        spec["planes"] = list(planes)
    if crop is not None:
        spec["crop"] = dict(crop)
    if props is not None:
        spec["props"] = dict(props)
    if guide is not None:
        spec["guide"] = dict(guide)
        spec["guide_kwarg"] = guide_kwarg
    if vsfeel_filter is not None:
        spec["vsfeel_filter"] = vsfeel_filter
    if diff_tol is not None:
        spec["diff_tol"] = float(diff_tol)
    if upload:
        spec["upload"] = True
    return spec


def reference_compare(spec, timeout=600.0, env=None):
    """Run one reference-vs-vsfeel comparison in a subprocess.

    Returns the RESULT payload: ``maxdiff``, ``ndiff_frac`` and the vsfeel
    output geometry.  A missing/crashing reference skips (or fails under
    ``--require-references``); a vsfeel crash, timeout or non-finite result
    fails with the captured subprocess tail.  ``env`` adds overrides to the
    subprocess environment, which is how a test pins a creation-time variant
    (the plugin reads its knobs when the filter is built).
    """
    return compare_or_skip(REFERENCE_SCRIPT, [json.dumps(spec)], timeout=timeout, env=env)


# ---------------------------------------------------------------------------
# Temporal frame-request order
# ---------------------------------------------------------------------------
#
# A filter that caches temporal state must return the same pixels whatever order
# the graph asks for its frames in: vspipe requests frames concurrently and the
# scheduler re-requests in-flight frames (DFTTest's notes prove it), which is the
# only pattern that exposes a cache holder/lifetime bug.  Each ordering runs on
# a *fresh* node under the subprocess timeout, while a single serial run is
# the oracle, so a hang fails the test instead of the suite.
#
# The orders are fixed (no RNG): forward proves the oracle path, reverse and
# "far" request temporally distant neighbours, interleave and scramble thrash
# the frame cache, and "revisit" re-requests frames the node already served.

TEMPORAL_ORDER_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys
from math import gcd

import vapoursynth as vs

spec = json.loads(sys.argv[1])
core = vs.core
core.max_cache_size = spec.get("max_cache_size", 256)

src = core.bs.VideoSource(spec["source"])
# ``clip`` names the input the filter is graded on; the default is the GRAYS
# clip every single-plane filter uses. A filter that processes chroma is graded
# on a color clip instead, so its per-plane caches see the real thing. A
# half-float case grades the same content as its f32 sibling (the fixtures
# build GRAYH/YUV420PH by widening and rounding), and ``dt`` below has to be
# half or the 2-byte samples are reinterpreted.
kind = spec.get("clip", "grays")
if kind == "grays":
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                              bits=32, fulls=True, fulld=True)
elif kind == "grayh":
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                              bits=32, fulls=True, fulld=True)
    clip = core.resize.Point(clip, format=vs.GRAYH)
elif kind == "yuv420ps":
    clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
elif kind == "yuv420ph":
    clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    clip = core.resize.Point(clip, format=vs.YUV420PH)
elif kind == "yuv420p16":
    # Limited range, like a decoded source: the filter reads _Range and widens
    # with the same mapping `depth` would.
    clip = core.resize.Bicubic(src, format=vs.YUV420P16)
elif kind == "yuv444ps":
    clip = core.resize.Bicubic(src, format=vs.YUV444PS)
elif kind == "rgbs":
    clip = core.resize.Bicubic(src, format=vs.RGBS, matrix_in_s="709")
else:
    raise SystemExit("bad clip kind %r" % kind)
dt = (
    np.float16
    if kind.endswith("h")
    else np.uint16
    if kind.endswith("16")
    else np.float32
)
if spec.get("nframes"):
    # Exactly that many frames. `std.Loop(times=N)` *multiplies* the clip's
    # length instead: with `nframes=12` on the 300-frame source it built a
    # 3600-frame clip and the order tests took minutes, and the 1/2-frame
    # short-clip tests never saw a short clip at all.
    want = int(spec["nframes"])
    if want > clip.num_frames:
        clip = core.std.Loop(clip, times=(want + clip.num_frames - 1) // clip.num_frames)
    clip = core.std.Trim(clip, first=0, length=want)

nf = clip.num_frames
plane = spec.get("plane", 0)
kwargs = spec["params"]

# A stride coprime with nf visits every frame exactly once while jumping around;
# keep it deterministic so a failure is reproducible.
key = next(k for k in range(3, 2 * nf + 3, 2) if gcd(k, nf) == 1)
scramble = [(i * key) % nf for i in range(nf)]
far = sorted(range(nf), key=lambda n: (abs(n - nf // 2), n))
interleave = list(range(0, nf, 2)) + [n for n in range(nf) if n % 2][::-1]
# Folded into range so the short-clip cases stay valid (nf can be 1).
revisit = [n % nf for n in [0, 3, 3, 1, 5, 1, nf - 1, 0, nf - 2, 2, nf - 1]]
orders = {
    "forward": list(range(nf)),
    "reverse": list(range(nf))[::-1],
    "far": far,
    "interleave": interleave,
    "scramble": scramble,
    "revisit": revisit,
}


def run(order):
    raw = getattr(core.vsfeel, spec["filter"])(clip, **kwargs)
    # Pixels are read directly, so a GPU-resident node gets downloaded first.
    node = core.std.GPUDownload(clip=raw) if raw.gpu_resident else raw
    return {n: read_plane(node.get_frame(n), plane, dt).copy() for n in order}


try:
    ref = run(orders["forward"])
except Exception as exc:
    print("VSFEEL fail: serial run: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("REF ok", flush=True)

worst = {}
for name, order in orders.items():
    try:
        got = run(order)
    except Exception as exc:
        print("VSFEEL fail: %s: %s: %s" % (name, type(exc).__name__, exc), flush=True)
        raise SystemExit(3)
    w = 0.0
    for n in order:
        a, b = got[n].astype(np.float64), ref[n].astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            print("VSFEEL fail: non-finite, order %s frame %d" % (name, n), flush=True)
            raise SystemExit(3)
        w = max(w, float(np.abs(a - b).max()))
    worst[name] = w

print("RESULT " + json.dumps({"orders": worst, "num_frames": nf}), flush=True)
"""
)


def temporal_order_diff(filter_name, params, nframes=None, plane=0, clip="grays", timeout=600.0):
    """Worst pixel diff per frame-request ordering, against the serial run.

    ``filter_name`` is the ``core.vsfeel`` function; ``params`` its keyword
    arguments (temporal radius/window set by the caller); ``clip`` names the
    input kind (see the script above); ``nframes`` loops the clip to that
    length, which is how the 1- and 2-frame cases are built.  Skips from the
    reference protocol are turned into failures: there is no external reference
    here, so anything that dies before the oracle completes is a vsfeel
    failure, not a missing plugin.
    """
    spec = {
        "source": CLIP_PATH,
        "filter": filter_name,
        "params": params,
        "plane": plane,
        "clip": clip,
        "max_cache_size": 256,
        # Same length as the fixtures: the full 300-frame file makes every
        # order run 12x longer and covers nothing the first 24 frames do not.
        "nframes": int(CLIP_FRAMES if nframes is None else nframes),
    }
    try:
        payload = run_compare_subprocess(TEMPORAL_ORDER_SCRIPT, [json.dumps(spec)], timeout=timeout)
    except ReferenceUnavailable as exc:
        raise AssertionError(
            f"temporal-order subprocess failed before the oracle completed: {exc}"
        ) from exc
    return payload["orders"]


def assert_temporal_order_consistent(
    filter_name, params, tol=1e-5, nframes=None, plane=0, clip="grays", timeout=600.0
):
    """Every request order must reproduce the serial result within ``tol``."""
    worst = temporal_order_diff(
        filter_name, params, nframes=nframes, plane=plane, clip=clip, timeout=timeout
    )
    bad = {name: w for name, w in worst.items() if w > tol}
    assert not bad, (
        f"{filter_name} output depends on frame-request order (tol {tol:g}, params {params}): {bad}"
    )


# ---------------------------------------------------------------------------
# Mask clips and frame-property preservation
# ---------------------------------------------------------------------------
#
# Mask builders were duplicated across the EEDI3 family; both take the mask
# clip's geometry from an argument because mclip is built at the *destination*
# geometry (EEDI3H transposes, so its mask is built at the source height).


def right_half_mask(width, height, length, bits):
    """Gray mask clip: white left half, black right half (drives mclip)."""
    half = width // 2
    black = vs.core.std.BlankClip(
        format=vs.GRAY8, width=half, height=height, length=length, color=[0]
    )
    white = vs.core.std.BlankClip(
        format=vs.GRAY8, width=half, height=height, length=length, color=[255]
    )
    mask8 = vs.core.std.StackHorizontal([white, black])
    return vs.core.fmtc.bitdepth(mask8, bits=bits, fulls=True, fulld=True)


def half_mask(clip, bits, left_white=True):
    """Half-white / half-black Gray mask at ``bits``, at ``clip``'s geometry."""
    half = clip.width // 2
    white = vs.core.std.BlankClip(
        format=vs.GRAY8,
        width=half,
        height=clip.height,
        length=clip.num_frames,
        color=[255 if left_white else 0],
    )
    black = vs.core.std.BlankClip(
        format=vs.GRAY8,
        width=clip.width - half,
        height=clip.height,
        length=clip.num_frames,
        color=[0 if left_white else 255],
    )
    m8 = vs.core.std.StackHorizontal([white, black])
    if bits == 8:
        return m8
    return vs.core.fmtc.bitdepth(m8, bits=bits, fulls=True, fulld=True)


# Tags an output frame must carry through from the source frame. ``_Range`` is
# the surviving equivalent of the deprecated ``_ColorRange`` (remapped by
# SetFrameProps); ``MyTag`` covers arbitrary application metadata.
PROP_TAGS = {"_DurationNum": 1001, "_DurationDen": 24000, "_Range": 0, "MyTag": 7}


def assert_preserves_frame_props(
    filter_func, clip, frames=(0, 11, 23), duration_factor=1, **kwargs
):
    """The output must republish the source frame's properties, tag for tag.

    ``duration_factor`` divides the source duration, matching the reference
    convention for a filter that doubles its frame rate (``muldivRational(num,
    den, 1, factor)``); it defaults to 1 for filters that keep the frame rate.
    The source always carries the base tags; only the expected output is
    scaled, so a filter that fails to halve the duration is caught.
    """
    source = dict(PROP_TAGS)
    want = dict(source)
    if duration_factor != 1:
        num, den = want["_DurationNum"], want["_DurationDen"] * duration_factor
        g = math.gcd(num, den)
        want["_DurationNum"], want["_DurationDen"] = num // g, den // g
    tagged = vs.core.std.SetFrameProps(clip, **source)
    out = filter_func(tagged, **kwargs)
    for n in frames:
        props = out.get_frame(n).props
        for key, expected in want.items():
            got = props.get(key)
            assert got is not None, f"{key} lost at frame {n}"
            if key == "_Range":
                assert int(got) == expected, f"_Range changed at frame {n}: {got}"
            else:
                assert got == expected, f"{key} changed at frame {n}: {got}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def clip_grays():
    """GrayS float32 clip of the test clip."""
    src = _source(CLIP_PATH)
    y = vs.core.std.ShufflePlanes(src, 0, vs.GRAY)
    return vs.core.fmtc.bitdepth(y, bits=32, fulls=True, fulld=True)


@pytest.fixture(scope="session")
def clip_gray8():
    """GRAY8 clip of the same video (for input-validation tests)."""
    src = _source(CLIP_PATH)
    return vs.core.std.ShufflePlanes(src, 0, vs.GRAY)


@pytest.fixture(scope="session")
def clip_gray16():
    """GRAY16 clip of the same video (integer reference comparison)."""
    src = _source(CLIP_PATH)
    y = vs.core.std.ShufflePlanes(src, 0, vs.GRAY)
    return vs.core.fmtc.bitdepth(y, bits=16, fulls=True, fulld=True)


@pytest.fixture(scope="session")
def clip_grayh(clip_gray16):
    """GRAYH (half) clip carrying the GRAY16 fixture's content.

    Built by widening the u16 fixture to f32 and rounding to half (a Point
    resize, so the samples are the exact values the f16 path should see), not
    by an independent depth conversion: an f16 test and its f32/u16 sibling
    then run on the same content.
    """
    f32 = vs.core.fmtc.bitdepth(clip_gray16, bits=32, fulls=True, fulld=True)
    return vs.core.resize.Point(f32, format=vs.GRAYH)


def _resized(fmt, **kwargs):
    return vs.core.resize.Bicubic(_source(CLIP_PATH), format=fmt, **kwargs)


@pytest.fixture(scope="session")
def clip_yuv420ps():
    """YUV420PS (float32) version of the clip (chroma is subsampled)."""
    return vs.core.fmtc.bitdepth(_source(CLIP_PATH), bits=32, fulls=True, fulld=True)


@pytest.fixture(scope="session")
def clip_yuv420p16():
    """YUV420P16 version (subsampled chroma lattice, for the u16 'UV'
    sweep)."""
    return _resized(vs.YUV420P16)


@pytest.fixture(scope="session")
def clip_yuv444p16():
    """YUV444P16 version (for joint 'YUV' processing)."""
    return _resized(vs.YUV444P16)


@pytest.fixture(scope="session")
def clip_yuv422p16():
    """YUV422P16 version (half-width, full-height chroma)."""
    return _resized(vs.YUV422P16)


@pytest.fixture(scope="session")
def clip_yuv422ps():
    """YUV422PS version (half-width, full-height f32 chroma)."""
    return _resized(vs.YUV422PS)


@pytest.fixture(scope="session")
def clip_yuv420ph():
    """YUV420PH (half) version of the clip (subsampled chroma, half samples)."""
    return vs.core.resize.Point(_resized(vs.YUV420PS), format=vs.YUV420PH)


@pytest.fixture(scope="session")
def clip_yuv444ph():
    """YUV444PH (half) version (full chroma, half samples)."""
    return vs.core.resize.Point(_resized(vs.YUV444PS), format=vs.YUV444PH)


@pytest.fixture(scope="session")
def clip_rgbs():
    """RGBS version of the clip."""
    return _resized(vs.RGBS, matrix_in_s="709")


@pytest.fixture(scope="session")
def clip_rgb48():
    """RGB48 (u16) version of the clip."""
    return _resized(vs.RGB48, matrix_in_s="709")


@pytest.fixture(scope="session")
def clip_rgbh():
    """RGBH (half) version of the clip, the same content as the RGBS one."""
    return vs.core.resize.Point(_resized(vs.RGBS, matrix_in_s="709"), format=vs.RGBH)


def assert_grays(clip):
    fmt = clip.format
    assert fmt.color_family == vs.GRAY
    assert fmt.sample_type == vs.FLOAT
    assert fmt.bits_per_sample == 32
    assert clip.width == WIDTH
    assert clip.height == HEIGHT
