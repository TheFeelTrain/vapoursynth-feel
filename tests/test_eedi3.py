"""Unit tests for core.vsfeel.EEDI3.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The vsfeel implementation is a brand-new Vulkan port of the EEDI3
family-A algorithm; the reference oracle is eedi3vk2 (Vulkan, bit-exact on the
shared parameter surface). eedi3m (original CPU implementation) is used only
as a coarse cross-check where useful; it is not an oracle (its default AVX2
float DP flips a handful of argmins vs the GPU family).

Agreement measured on the real-content clip (640x360, interp rows only):

* u16 (GRAY16): vsfeel == eedi3vk2 BIT-EXACT (max diff 0) across every shared
  config tested: field 0/1/2/3, dh, mdis 3..40, nrad 0..3, vcheck 0..3, custom
  alpha/beta/gamma/vthresh, and the full sclip / mclip surface. sclip
  describes the OUTPUT clip: 2N frames under field>1 (based_aa's
  Interleave([s, s])), 2x height under dh. mclip stays at the source N frames
  (Gray8/Gray16/GRAYS masks; vsfeel converts the mask to Gray8 internally,
  eedi3vk2 needs the clip's format - both then agree bit-exactly).
* f32 (GRAYS): the same surface is bit-exact too. The window sums are
  re-summed in the reference's k order and the cost/relax/vcheck/cubic float
  expressions carry the reference's `precise` qualifiers (see
  src/filters/eedi3/eedi3.comp); without them an FMA contraction is an ulp off and flips
  near-tie DP argmins, which on real content was worth up to 4.9e-2 on a few
  pixels. The one exception is alpha=beta=0.5 (remainingWeight 0, so the blend
  is pure): a few pixels per frame land 1..18 ulp out (5.36e-7 max).
* hp (the half-pel search eedi3vk2 and vszip implement; eedi3m only registers
  it): u16 is bit-exact on the whole shared surface too (mdis 1..40, nrad 0..3,
  vcheck 0..3, field 0..3, dh, sclip, and every mclip shape including the long
  masked left tail the row kernel jumps over). f32 is bit-exact except nrad=3
  at mdis >= 25, where the parallel vcheck's Jacobi chain leaves ~1 ulp
  (1.19e-7 measured) on a handful of pixels.
* vsfeel vs eedi3m (the installed CPU reference) diverges on tiny sparse
  flip sets (up to ~1500 px of 115200, max ~3276) that are IDENTICAL to the
  eedi3m-vs-eedi3vk2 flip sets: both GPU implementations share one float-DP
  ordering while eedi3m's differs. Hence eedi3m is only a loose oracle here.

Self-consistency (determinism across streams/runs, multi-stream == single,
parallel load) is exact.

Run from the repository root:  tools/test.sh tests/test_eedi3.py -q
"""

import json
import os
import re
import subprocess
import sys
import textwrap
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    WIDTH,
    HEIGHT,
    CLIP_FRAMES,
    CLIP_PATH,
    COMPARE_PRELUDE,
    assert_changes_on_clip,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    compare_or_skip,
    cpu_node,
    dtype_for_bits as _dtype,
    eval_parallel,
    frame_to_ndarray,
    plane as _plane,
    reference_compare,
    reference_or_skip,
    reference_spec,
    right_half_mask,
    source_clip,
    widen_half as _widen_half,
)
from harness import make_clip, pixels

pytestmark = pytest.mark.usefixtures("clip_grays")

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _run(clip, field=1, **kwargs):
    """EEDI3 as a clip the test can read pixels from (see conftest.cpu_node)."""
    return cpu_node(
        vs.core.vsfeel.EEDI3(
            clip,
            field=field,
            **kwargs,
        )
    )


def _interp_rows(h, n, field):
    """Boolean row mask of the interpolated rows of output frame n.

    Mirrors the host: eff field base = field & 1; under frame doubling
    (field > 1) it is XORed with (n & 1); interp dst rows = eff, eff+2, ...
    """
    fbase = field & 1
    eff = fbase if field <= 1 else ((n & 1) ^ fbase)
    rows = np.zeros(h, dtype=bool)
    rows[eff::2] = True
    return rows


def _itemsize(bits):
    return np.dtype(_dtype(bits)).itemsize


# ---------------------------------------------------------------------------
# mclip / sclip reference comparisons, in a subprocess
# ---------------------------------------------------------------------------
#
# eedi3vk2 is as crash-prone as any Vulkan plugin, so the mask/sclip
# comparisons run in a subprocess like the shared-surface sweep above.  The
# script rebuilds the mask and sclip variants itself (it cannot import this
# module); comparisons are restricted to the interpolated rows, where the two
# implementations share the same maths.

_MC_COMPARE_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys
import vapoursynth as vs

core = vs.core


def right_half_mask(width, height, length, bits):
    half = width // 2
    black = core.std.BlankClip(format=vs.GRAY8, width=half, height=height,
                               length=length, color=[0])
    white = core.std.BlankClip(format=vs.GRAY8, width=half, height=height,
                               length=length, color=[255])
    mask8 = core.std.StackHorizontal([white, black])
    return core.fmtc.bitdepth(mask8, bits=bits, fulls=True, fulld=True)


def left_off_mask(width, height, length, bits):
    # Mask OFF on the left: the first DP column (xmin) sits far right, so the
    # reference walks the masked tail column by column where vsfeel skips it.
    half = width // 2
    black = core.std.BlankClip(format=vs.GRAY8, width=half, height=height,
                               length=length, color=[0])
    white = core.std.BlankClip(format=vs.GRAY8, width=width - half,
                               height=height, length=length, color=[255])
    mask8 = core.std.StackHorizontal([black, white])
    return core.fmtc.bitdepth(mask8, bits=bits, fulls=True, fulld=True)


def runs_mask(width, height, length):
    # One mask sample every 151 columns, one column further on each row: short
    # runs and long gaps that start at every alignment (hence the odd period).
    def mk(n, f):
        out = f.copy()
        y, x = np.mgrid[0:height, 0:width]
        np.asarray(out[0])[:] = np.where((x + y) % 151 == 0, 65535, 0)
        return out

    base = core.std.BlankClip(format=vs.GRAY16, width=width, height=height,
                              length=length)
    return base.std.ModifyFrame(base, mk)


def interp_rows(h, n, field):
    fbase = field & 1
    eff = fbase if field <= 1 else ((n & 1) ^ fbase)
    rows = np.zeros(h, dtype=bool)
    rows[eff::2] = True
    return rows


spec = json.loads(sys.argv[1])
src = core.bs.VideoSource(spec["source"])
# Same length as the fixtures: the file is 300 frames, and a longer source
# changes the output frame count under field>1 and the sclip it has to match.
if src.num_frames > spec["nframes"]:
    src = core.std.Trim(src, first=0, length=spec["nframes"])
bits = spec["bits"]
clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                          bits=bits, fulls=True, fulld=True)
dt = np.uint16 if bits == 16 else np.float32
if spec.get("size"):
    clip = core.std.CropAbs(clip, *spec["size"], left=200, top=100)
frames = spec["frames"]
kwargs = dict(spec["kwargs"])
field = kwargs.get("field", 1)

ref_kw = dict(kwargs)
my_kw = dict(kwargs)
if spec.get("mclip"):
    mask_kind = spec.get("mask", "right")
    if mask_kind == "left":
        mask = left_off_mask(clip.width, clip.height, clip.num_frames, 16)
    elif mask_kind == "runs":
        mask = runs_mask(clip.width, clip.height, clip.num_frames)
    elif mask_kind == "all":
        mask = core.std.BlankClip(format=vs.GRAY16, width=clip.width,
                                  height=clip.height, length=clip.num_frames,
                                  color=[65535])
    else:
        mask = right_half_mask(clip.width, clip.height, clip.num_frames, 16)
    my_kw["mclip"] = mask
    ref_kw["mclip"] = mask if bits == 16 else core.fmtc.bitdepth(
        mask, bits=32, fulls=True, fulld=True)

kind = spec.get("sclip")
if kind == "shift":
    sclip = core.std.Expr(clip, "x 1000 +")
elif kind == "shift2n":
    sclip = core.std.Interleave([core.std.Expr(clip, "x 1000 +")] * 2)
elif kind == "shift_dh":
    sclip = core.resize.Point(core.std.Expr(clip, "x 1000 +"),
                              clip.width, 2 * clip.height)
else:
    sclip = None
if sclip is not None:
    ref_kw["sclip"] = sclip
    my_kw["sclip"] = sclip

# --- reference phase: materialise and copy before touching vsfeel ---
try:
    ref_node = core.eedi3vk2.EEDI3(clip, **ref_kw)
    ref_frames = {n: read_plane(ref_node.get_frame(n), 0, dt) for n in frames}
except Exception as exc:
    print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(2)
# A non-finite reference sample is a broken oracle, not a vsfeel failure.
for n, b in ref_frames.items():
    if not np.isfinite(b.astype(np.float64)).all():
        print("REF unavailable: non-finite reference at frame %d" % n, flush=True)
        raise SystemExit(2)
print("REF ok", flush=True)

# --- vsfeel phase ---
try:
    my_node = core.vsfeel.EEDI3(clip, **my_kw)
    # Pixels are read directly, so a GPU-resident node is downloaded first.
    my_node = core.std.GPUDownload(clip=my_node) if my_node.gpu_resident else my_node
    maxdiff = 0.0
    for n in frames:
        a = read_plane(my_node.get_frame(n), 0, dt)
        b = ref_frames[n]
        if not np.isfinite(a.astype(np.float64)).all():
            print("VSFEEL fail: non-finite at frame %d" % n, flush=True)
            raise SystemExit(3)
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if spec.get("interp_rows", True):
            d = d[interp_rows(a.shape[0], n, field)]
        if d.size:
            maxdiff = max(maxdiff, float(d.max()))
except SystemExit:
    raise
except Exception as exc:
    print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("RESULT " + json.dumps({"maxdiff": maxdiff,
                              "width": my_node.width,
                              "height": my_node.height,
                              "num_frames": my_node.num_frames}), flush=True)
"""
)


def _mc_compare(bits, frames, kwargs, mclip=False, sclip=None, mask="right", size=None):
    """Compare vsfeel against eedi3vk2 for an mclip/sclip case (subprocess)."""
    reference_or_skip("eedi3vk2", "EEDI3")
    spec = {
        "source": CLIP_PATH,
        "nframes": CLIP_FRAMES,
        "bits": bits,
        "frames": list(frames),
        "kwargs": dict(kwargs),
        "mclip": bool(mclip),
        "sclip": sclip,
        "mask": mask,
        "size": size,
    }
    return compare_or_skip(_MC_COMPARE_SCRIPT, [json.dumps(spec)], timeout=600)


# ---------------------------------------------------------------------------
# Determinism / stream count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits,field", [(16, 1), (32, 1)], ids=["u16", "f32"])
def test_eedi3_deterministic(clip_grays, clip_gray16, bits, field):
    """Both paths are deterministic, so repeated runs are bit-identical."""
    clip = clip_gray16 if bits == 16 else clip_grays
    a = _run(clip, field=field)
    b = _run(clip, field=field)
    dtype = _dtype(bits)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        fb = _plane(b.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3_parallel_load_consistent(clip_grays, clip_gray16, bits):
    """Two parallel runs must match the serial path, and each other.

    The request pattern that exposes stale descriptor bindings, fence misuse
    and command-pool reuse violations under load; both paths are deterministic,
    so the match is exact.
    """
    clip = clip_gray16 if bits == 16 else clip_grays
    a = eval_parallel(_run, clip)
    b = eval_parallel(_run, clip)
    ref = _run(clip)
    dtype = _dtype(bits)
    for n in range(clip.num_frames):
        r = _plane(ref.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


FAMILY = [("EEDI3", 1), ("EEDI3H", 1), ("EEDI3AA", 3)]


def _tapped(requests, bad=None):
    """A blank clip that records every frame requested from it, and fails on ``bad``."""
    clip = vs.core.std.BlankClip(format=vs.GRAY16, width=64, height=48, length=100, keep=True)

    def tap(n):
        requests.append(n)
        if n == bad:
            raise ValueError("bad frame")
        return clip

    return vs.core.std.FrameEval(clip, tap)


@pytest.mark.parametrize("name,field", FAMILY)
def test_eedi3_family_batches_only_sequential_access(name, field):
    """A lone seek asks its input for one frame; steady playback asks for whole
    batches, each frame once. Nothing else in the suite sees either."""
    requests = []
    node = getattr(vs.core.vsfeel, name)(_tapped(requests), field=field)
    for n in (70, 30, 90):
        node.get_frame(n)
    assert requests == [70, 30, 90]
    requests.clear()
    for n in range(8, 33):
        node.get_frame(n)
    assert sorted(requests) == list(range(8, 48)), "expected full batches up to 32..47"
    # A step of more than eight frames is a cut, and what it skips may be broken.
    requests.clear()
    node = getattr(vs.core.vsfeel, name)(_tapped(requests), field=field)
    for n in (*range(16), 25):
        node.get_frame(n)
    assert sorted(requests) == [*range(22), 25]


@pytest.mark.parametrize(
    "batch,bad,parts,expected",
    [(8, 27, [(8, 48)], [24, 27]), (4, 24, [(8, 18), (25, 42)], [])],
    ids=["played", "cut-out"],
)
@pytest.mark.parametrize("name,field", FAMILY)
def test_eedi3_family_bad_input_frame_is_contained(
    monkeypatch, name, field, batch, bad, parts, expected
):
    """A failing input frame may cost playback the batch it is in once, and
    nothing when the clip was cut around it."""
    monkeypatch.setenv("VSFEEL_EEDI3_BATCH", str(batch))
    node = getattr(vs.core.vsfeel, name)(_tapped([], bad=bad), field=field)
    node = vs.core.std.Splice([node[a:b] for a, b in parts])
    failed = []
    for n in range(node.num_frames):
        try:
            node.get_frame(n)
        except vs.Error:
            failed.append(n + parts[0][0])
    assert failed == expected


@pytest.mark.parametrize("name,field", [*FAMILY, ("EEDI3", 3)])
def test_eedi3_family_output_is_independent_of_request_order(name, field):
    """Whether a frame is computed alone, in a batch or again must not show."""
    assert_temporal_order_consistent(name, {"field": field}, tol=0.0, clip="yuv420p16")


def _uneven(length, slow, bad=()):
    """Small frames, eight different ones in turn. From the first to the second frame of
    ``slow`` each takes 2 ms to come, and from the third to the fourth. ``bad`` ones there
    fail."""
    core = vs.core
    ramp = core.std.BlankClip(None, 64, 48, vs.GRAY16, length=8, color=0, keep=True)

    def draw(n, f):
        out = f.copy()
        y, x = np.mgrid[0:48, 0:64]
        np.asarray(out[0])[:] = (x * (900 + 250 * n) + y * 2100) % 60000
        return out

    ramp = core.std.ModifyFrame(ramp, ramp, draw)
    core.std.SetVideoCache(ramp, mode=1, fixedsize=1, maxsize=8)
    ramp = core.std.Trim(core.std.Loop(ramp), length=length)

    def slowly(part, start):
        def wait(n, f):
            if start + n in bad:
                raise ValueError("bad frame")
            time.sleep(0.002)
            return f

        return core.std.ModifyFrame(part, part, wait)

    parts = [(ramp[a:b], a) for a, b in pairwise([0, *slow, length])]
    parts = [slowly(*part) if i % 2 else part[0] for i, part in enumerate(parts)]
    return core.std.Splice(parts)


@pytest.mark.parametrize("name,field", FAMILY)
def test_eedi3_family_batches_follow_the_load(monkeypatch, capfd, name, field):
    """Many requests that wait for uploads get smaller batches, and single requests
    bring the full ones back. The picture is the same in any case. Frames that are on
    the card already keep full batches, however slowly they come."""
    monkeypatch.setenv("VSFEEL_EEDI3_TRACE", "1")
    monkeypatch.delenv("VSFEEL_EEDI3_BATCH", raising=False)
    monkeypatch.setattr(vs.core, "num_threads", 16)
    function = getattr(vs.core.vsfeel, name)

    def sizes():
        return [int(n) for n in re.findall(r"batches of (\d+) now", capfd.readouterr().err)]

    capfd.readouterr()
    clip = _uneven(1600, slow=(100, 700))
    node = cpu_node(function(clip, field=field))
    full = int(re.search(r"batch=(\d+)", capfd.readouterr().err)[1])
    if full < 4:
        pytest.skip("the device plans small batches anyway")
    got = [np.asarray(f[0]).copy() for f in node[:700].frames(prefetch=16, close=True)]
    small = sizes()
    # EEDI3 knows an upload by the name of the core's filter. If VapourSynth changes it,
    # nothing goes wrong but the speed, and only this line notices.
    assert small, "no batch got smaller: is the core's upload still called GPUUpload?"
    assert min(small) <= 2, f"never small while uploads were slow: {small}"
    got += [pixels(node, n)[0] for n in range(700, node.num_frames)]
    large = sizes()
    assert large and large[-1] == full, f"not back at {full}: {small} {large}"

    # A Trim is between the upload and the filter.
    node = cpu_node(function(vs.core.std.GPUUpload(clip)[1:700], field=field))
    for f in node.frames(prefetch=16, close=True):
        assert f.width == 64
    assert sizes() == []

    monkeypatch.setenv("VSFEEL_EEDI3_BATCH", "1")
    alone = function(_uneven(8, slow=()), field=field)
    want = [pixels(alone, n)[0] for n in range(8)]
    assert all(np.array_equal(f, want[n % 8]) for n, f in enumerate(got))


@pytest.mark.parametrize("threads", [1, 2, 5, 16])
@pytest.mark.parametrize("name,field", FAMILY)
def test_eedi3_family_survives_changing_load(name, field, threads):
    """Runs, cuts, steps back and repeats over slow, fast and broken inputs, by one to 16
    threads, and a filter that is freed with requests open: every frame is right, only
    those near a broken input fail, and nothing waits forever."""
    core = vs.core
    function = getattr(core.vsfeel, name)
    alone = function(_uneven(8, slow=()), field=field)
    want = [pixels(alone, n)[0] for n in range(8)]
    order = [*range(150), *range(290, 420), 7, 390, 12, 12, 12, *range(120, 90, -1)]
    order += [*range(200, 290), *range(150, 60, -2), *range(400, 600)]
    before = core.num_threads
    core.num_threads = threads
    try:
        node = cpu_node(
            function(_uneven(600, slow=(80, 360, 380, 480), bad={333, 340}), field=field)
        )
        core.std.SetVideoCache(node, mode=0)
        failed, flying = set(), []
        for n in [*order, *[None] * 16]:
            if len(flying) == 16 or n is None and flying:
                m, future = flying.pop(0)
                try:
                    with future.result(timeout=60) as f:
                        assert np.array_equal(np.asarray(f[0]), want[m % 8]), m
                except vs.Error:
                    failed.add(m)
            if n is not None:
                flying.append((n, node.get_frame_async(n)))
        assert {333, 340} <= failed <= set(range(300, 375)), failed
        flying = [node.get_frame_async(n) for n in range(100, 140)]
        del node
        assert np.array_equal(np.asarray(flying[-1].result(timeout=60)[0]), want[139 % 8])
    finally:
        core.num_threads = before


def test_eedi3_parallel_vcheck_matches_serial(clip_gray16, monkeypatch):
    """The shipped parallel vcheck and the serial walk (VSFEEL_EEDI3_VPARA=0,
    the A/B control) must agree exactly on the noise clip."""
    monkeypatch.setenv("VSFEEL_EEDI3_VPARA", "0")
    serial = _run(clip_gray16, field=1)
    monkeypatch.delenv("VSFEEL_EEDI3_VPARA")
    parallel = _run(clip_gray16, field=1)
    for n in (0, 11, 23):
        a = _plane(serial.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        b = _plane(parallel.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        assert np.array_equal(a, b), f"serial/parallel vcheck mismatch at frame {n}"


def test_eedi3_preserves_frame_props(clip_grays):
    """field=1 (no frame doubling) must keep every source property.

    ``_FieldBased`` is set to progressive by the filter; the tagged duration
    and custom metadata must survive unchanged.
    """
    assert_preserves_frame_props(_run, clip_grays, field=1)


# ---------------------------------------------------------------------------
# Pipelined-reader stress (regression)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("io_format", [None, "u16", "f16"], ids=["f32", "u16", "f16"])
def test_eedi3_vspipe_pipelined_no_hang(io_format):
    """vspipe's pipelined reader plus VapourSynth's prefetch drive frame
    requests far ahead of the in-flight frames; a queue stall or a
    resource-pool misuse deadlocks or crashes the whole run. Runs the real
    benchmark as a subprocess so that vspipe's reader drives the requests.
    Times out if the filter hangs."""
    bench = Path(__file__).resolve().parent.parent / "tools" / "benchmark.py"
    cmd = [
        sys.executable,
        str(bench),
        "--synthetic",
        "--seconds",
        "2",
        "--filter",
        "eedi3",
        "vsfeel",
    ]
    if io_format:
        cmd += ["--format", io_format]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "MANGOHUD": "0"},
        )
    except subprocess.TimeoutExpired:
        pytest.fail("benchmark run hung (queue stall / semaphore deadlock)")
    assert result.returncode == 0, (
        f"bench exited {result.returncode}:\n{result.stdout}\n{result.stderr}"
    )
    fps_line = next(
        (line for line in result.stdout.splitlines() if "vsfeel" in line and "fps" in line), None
    )
    assert fps_line, f"no vsfeel fps line:\n{result.stdout}\n{result.stderr}"


# ---------------------------------------------------------------------------
# All frames finite / in range
# ---------------------------------------------------------------------------


def test_eedi3_no_nan_all_frames_f32(clip_grays):
    out = _run(clip_grays)
    for n in range(out.num_frames):
        a = _plane(out.get_frame(n), 0, WIDTH, HEIGHT, np.float32)
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"


def test_eedi3_in_range_all_frames_u16(clip_gray16):
    """The uint16 path must keep the input format and actually filter it.

    ``max <= 65535`` on a uint16 array cannot fail, so the meaningful checks
    are format-id equality (no silent depth/format change) and an anti-vacuity
    assertion that the noise was altered.
    """
    out = _run(clip_gray16)
    assert out.format.id == clip_gray16.format.id
    assert_changes_on_clip(out, clip_gray16, what="EEDI3")


# ---------------------------------------------------------------------------
# Reference comparison: eedi3vk2 (bit-exact oracle on the shared surface)
# ---------------------------------------------------------------------------

# (kwargs, tolerance). Both depths are bit-exact against eedi3vk2 -> 0; the one
# f32 exception is the flat-weight alpha=beta=0.5 corner (see REFERENCE_CASES_F32).
REFERENCE_CASES_U16 = [
    ({"field": 1}, 0),  # defaults
    ({"field": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "mdis": 3, "nrad": 3, "vcheck": 1}, 0),
    ({"field": 1, "mdis": 10, "nrad": 0, "vcheck": 3}, 0),
    ({"field": 1, "mdis": 40, "nrad": 3, "vcheck": 2}, 0),
    ({"field": 0, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "dh": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "dh": 1, "mdis": 20, "nrad": 3, "vcheck": 2}, 0),
    ({"field": 2, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 3, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "alpha": 0.0, "beta": 0.0, "gamma": 5.0}, 0),
    ({"field": 1, "alpha": 0.5, "beta": 0.5}, 0),
    (
        {
            "field": 1,
            "mdis": 5,
            "nrad": 1,
            "vcheck": 2,
            "vthresh0": 128.0,
            "vthresh1": 8.0,
            "vthresh2": 16.0,
        },
        0,
    ),
    # hp (eedi3vk2's half-pel search). mdis 1/3/8/20/40 cover the
    # K = 1/2/3/6 lane splits and the tpitch 33..64 band where full-pel packs
    # its backtrack deltas (hp cannot: its deltas span +-2).
    ({"field": 1, "hp": 1}, 0),
    ({"field": 1, "hp": 1, "mdis": 1, "nrad": 0, "vcheck": 0}, 0),
    ({"field": 1, "hp": 1, "mdis": 3, "nrad": 3, "vcheck": 1}, 0),
    ({"field": 1, "hp": 1, "mdis": 8, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "hp": 1, "mdis": 20, "nrad": 2, "vcheck": 3}, 0),
    ({"field": 1, "hp": 1, "mdis": 40, "nrad": 3, "vcheck": 2}, 0),
    ({"field": 0, "hp": 1, "mdis": 5, "nrad": 1, "vcheck": 2}, 0),
    ({"field": 1, "hp": 1, "dh": 1, "mdis": 5, "nrad": 1, "vcheck": 2}, 0),
    ({"field": 3, "hp": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    (
        {
            "field": 1,
            "hp": 1,
            "mdis": 20,
            "nrad": 3,
            "vcheck": 2,
            "alpha": 0.0,
            "beta": 0.0,
            "gamma": 5.0,
        },
        0,
    ),
]

REFERENCE_CASES_F32 = [
    # The rolling window sums are re-summed in the reference's k order and the
    # cost/relax/vcheck/cubic expressions carry the reference's `precise`
    # qualifiers, so f32 is bit-exact too (measured 0 on every case below).
    # alpha=beta=0.5 is the exception: with remainingWeight == 0 the blend is
    # pure and a handful of pixels per frame land 1..18 ulp out (5.36e-7 max).
    ({"field": 1}, 0),
    ({"field": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "mdis": 3, "nrad": 3, "vcheck": 1}, 0),
    ({"field": 1, "mdis": 10, "nrad": 0, "vcheck": 3}, 0),
    ({"field": 0, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "dh": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "dh": 1, "mdis": 20, "nrad": 3, "vcheck": 2}, 0),
    ({"field": 2, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 3, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "alpha": 0.0, "beta": 0.0, "gamma": 5.0}, 0),
    ({"field": 1, "alpha": 0.5, "beta": 0.5}, 1e-6),
    (
        {
            "field": 1,
            "mdis": 5,
            "nrad": 1,
            "vcheck": 2,
            "vthresh0": 128.0,
            "vthresh1": 8.0,
            "vthresh2": 16.0,
        },
        0,
    ),
    # hp is bit-exact too, except nrad=3 at mdis >= 25: there the parallel
    # vcheck's Jacobi chain leaves ~1 ulp (1.19e-7 measured) on a handful of
    # pixels (the repo's ulp-level float32 tier), so those two use 1e-6.
    ({"field": 1, "hp": 1}, 0),
    ({"field": 1, "hp": 1, "mdis": 1, "nrad": 0, "vcheck": 0}, 0),
    ({"field": 1, "hp": 1, "mdis": 3, "nrad": 3, "vcheck": 1}, 0),
    ({"field": 1, "hp": 1, "mdis": 8, "nrad": 1, "vcheck": 0}, 0),
    ({"field": 1, "hp": 1, "mdis": 20, "nrad": 2, "vcheck": 3}, 0),
    ({"field": 1, "hp": 1, "mdis": 40, "nrad": 3, "vcheck": 2}, 1e-6),
    ({"field": 1, "hp": 1, "mdis": 31, "nrad": 3, "vcheck": 2}, 1e-6),
    ({"field": 0, "hp": 1, "mdis": 5, "nrad": 1, "vcheck": 2}, 0),
    ({"field": 1, "hp": 1, "dh": 1, "mdis": 5, "nrad": 1, "vcheck": 2}, 0),
    ({"field": 3, "hp": 1, "mdis": 5, "nrad": 1, "vcheck": 0}, 0),
    (
        {
            "field": 1,
            "hp": 1,
            "mdis": 20,
            "nrad": 3,
            "vcheck": 2,
            "alpha": 0.0,
            "beta": 0.0,
            "gamma": 5.0,
        },
        0,
    ),
]

_COMPARE_SCRIPT = COMPARE_PRELUDE + textwrap.dedent(f"""\
    import json
    import sys
    import vapoursynth as vs

    bits = int(sys.argv[2])
    cases = json.loads(sys.argv[1])
    core = vs.core
    src = core.bs.VideoSource({CLIP_PATH!r})
    if src.num_frames > {CLIP_FRAMES}:
        src = core.std.Trim(src, first=0, length={CLIP_FRAMES})
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                              bits=bits, fulls=True, fulld=True)
    dt = np.uint16 if bits == 16 else np.float32

    frames = (0, 11, 23)

    def row_mask(h, n, field):
        # interp rows only: kept rows are bit-copies and always equal
        fbase = field & 1
        eff = fbase if field <= 1 else ((n & 1) ^ fbase)
        rows = np.zeros(h, dtype=bool)
        rows[eff::2] = True
        return rows

    # --- reference phase: materialise and copy before touching vsfeel ---
    ref_frames = []
    try:
        for kwargs in cases:
            ref_node = core.eedi3vk2.EEDI3(clip, **kwargs)
            ref_frames.append([read_plane(ref_node.get_frame(n), 0, dt)
                               for n in frames])
    except Exception as exc:
        print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(2)
    # A non-finite reference sample is a broken oracle, not a vsfeel failure.
    for kwargs, rframes in zip(cases, ref_frames):
        for n, b in zip(frames, rframes):
            if not np.isfinite(b.astype(np.float64)).all():
                print("REF unavailable: non-finite reference at frame %d for %s"
                      % (n, kwargs), flush=True)
                raise SystemExit(2)
    print("REF ok", flush=True)

    # --- vsfeel phase ---
    results = []
    try:
        for kwargs, rframes in zip(cases, ref_frames):
            my_node = core.vsfeel.EEDI3(clip, **kwargs)
            # Pixels are read directly, so a GPU-resident node is downloaded.
            my_node = core.std.GPUDownload(clip=my_node) if my_node.gpu_resident else my_node
            dmax = 0.0
            for n, b in zip(frames, rframes):
                a = read_plane(my_node.get_frame(n), 0, dt)
                if not np.isfinite(a.astype(np.float64)).all():
                    print("VSFEEL fail: non-finite at frame %d for %s" % (n, kwargs), flush=True)
                    raise SystemExit(3)
                rows = row_mask(a.shape[0], n, kwargs.get('field', 1))
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))[rows]
                if d.size:
                    dmax = max(dmax, float(d.max()))
            results.append(dmax)
    except SystemExit:
        raise
    except Exception as exc:
        print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(3)
    print("RESULT " + json.dumps(results), flush=True)
""")


def _reference_max_diffs(bits, cases):
    """Run every config against eedi3vk2 in one subprocess.

    A missing/crashing reference skips (via compare_or_skip); a vsfeel crash,
    exception, timeout or non-finite result fails with the captured tail.
    """
    return compare_or_skip(
        _COMPARE_SCRIPT,
        [json.dumps([kw for kw, _ in cases]), str(bits)],
        timeout=600,
    )


@pytest.mark.parametrize(
    "bits,cases",
    [
        (16, REFERENCE_CASES_U16),
        (32, REFERENCE_CASES_F32),
    ],
    ids=["u16", "f32"],
)
def test_eedi3_matches_vk2_reference(bits, cases):
    """vsfeel must closely match eedi3vk2 across the shared parameter surface.

    u16 is bit-exact (tolerance 0). f32 sits at ~1 ulp except a few corners
    (documented in REFERENCE_CASES_F32) where a rounding-order difference
    flips a DP argmin; those use a looser bound.
    """
    reference_or_skip("eedi3vk2", "EEDI3")
    maxdiffs = _reference_max_diffs(bits, cases)
    for (kwargs, tol), maxdiff in zip(cases, maxdiffs):
        assert maxdiff < tol or maxdiff == 0, (
            f"max diff {maxdiff} vs eedi3vk2 for {kwargs} (tol {tol})"
        )


@pytest.mark.parametrize("field,order", [(0, 2), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2)])
def test_eedi3_field_order_matches_reference(field, order):
    """``_FieldBased`` decides which lines stay, whatever ``field`` says."""
    reference_or_skip("eedi3vk2", "EEDI3")
    spec = reference_spec(
        "eedi3vk2",
        "EEDI3",
        "gray16",
        frames=(0, 1),
        kwargs={"field": field},
        props={"_FieldBased": order},
    )
    assert reference_compare(spec)["maxdiff"] == 0


@pytest.mark.parametrize("nrad", [0, 1, 2, 3])
@pytest.mark.parametrize("hp", [0, 1])
@pytest.mark.parametrize("fmt", ["GRAY16", "GRAYS", "GRAYH"])
def test_eedi3_search_width_does_not_matter(fmt, hp, nrad):
    """No path of this clip goes further than 16, so every wider search finds the same.

    How many rows share a subgroup depends on the width: from hp and mdis=24 on it
    is one, which NVIDIA's driver 580 once compiled so that it found no direction.
    """
    clip = make_clip(fmt)[11]

    def picture(mdis):
        out = vs.core.vsfeel.EEDI3(clip, field=1, hp=hp, mdis=mdis, nrad=nrad, vcheck=0)
        return pixels(out, 0)[0]

    first = picture(16)
    for mdis in (20, 24, 33, 40):
        assert np.array_equal(picture(mdis), first), f"mdis={mdis} finds something else"


# ---------------------------------------------------------------------------
# mclip semantics (single Gray mask drives every processed plane)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,size", [("EEDI3", (31, 34)), ("EEDI3H", (34, 31))])
def test_eedi3_writes_no_row_past_the_plane(name, size):
    """A group of 16 rows gets 1 here, and the other 15 have to stay out of the memory
    behind the plane, where other frames are.

    With 31 columns RADV (Mesa 26.2) forgets that the row was tested, see in_plane().
    """
    grey = {"width": size[0], "height": size[1], "format": vs.GRAYS, "length": 1}
    clip = vs.core.std.Splice([vs.core.std.BlankClip(color=n / 64, **grey) for n in range(64)])
    out = getattr(vs.core.vsfeel, name)(vs.core.std.GPUUpload(clip), field=1, mdis=2)
    kept = [out.get_frame(n) for n in range(64)]  # in VRAM until all are finished
    out = vs.core.std.ModifyFrame(out, out, lambda n, f: kept[n])
    changed = [n for n in range(64) if np.any(pixels(out, n)[0] != np.float32(n / 64))]
    assert not changed


def _mask_clip(arr, fmt, length):
    """A Gray mask clip of format ``fmt`` carrying ``arr`` (h, w)."""
    base = vs.core.std.BlankClip(format=fmt, width=arr.shape[1], height=arr.shape[0], length=length)

    def mk(n, f):
        out = f.copy()
        np.asarray(out[0])[:] = arr
        return out

    return base.std.ModifyFrame(base, mk)


def _detailed_chroma(clip, sub_w, sub_h):
    """A YUV clip whose chroma planes are crops of the luma, so they have edges."""
    w, h = clip.width >> sub_w, clip.height >> sub_h
    c = vs.core.std.CropAbs(clip, w, h, (clip.width - w) // 2, (clip.height - h) // 2)
    return vs.core.std.ShufflePlanes([clip, c, c], [0, 0, 0], vs.YUV)


def _sparse_mask():
    """Scattered set pixels in the right half only: a mask read at the wrong
    scale, position or row parity selects visibly different chroma pixels."""
    on = np.random.default_rng(7).random((HEIGHT, WIDTH)) < 0.01
    on[:, : WIDTH // 2] = False
    return on


@pytest.mark.parametrize("sub_h", [1, 0], ids=["420", "422"])
@pytest.mark.parametrize(
    "name,fmt,kw",
    [
        ("EEDI3", vs.GRAY8, dict(field=2)),
        ("EEDI3", vs.GRAYH, dict(field=0, dh=True)),
        ("EEDI3H", vs.GRAY16, dict(field=2)),
        ("EEDI3H", vs.GRAYS, dict(field=0, dh=True)),
        ("EEDI3AA", vs.GRAY16, dict(field=3)),
    ],
    ids=["v-gray8", "v-grayh-dh", "h-gray16", "h-grays-dh", "aa-gray16"],
)
def test_eedi3_family_mclip_subsampled_chroma(clip_gray16, name, fmt, kw, sub_h):
    """Chroma under a luma-sized mclip equals the same plane run as Gray with
    the mask OR-reduced over each chroma pixel's block (exact)."""
    clip = _detailed_chroma(clip_gray16[:2], 1, sub_h)
    on = _sparse_mask()
    # Values just above and just below the predicate's threshold.
    hi, lo = {
        vs.GRAY8: (1, 0),
        vs.GRAY16: (129, 128),
        vs.GRAYH: (0.002, 0.0019),
        vs.GRAYS: (0.00197, 0.00196),
    }[fmt]
    small = on.reshape(HEIGHT >> sub_h, 1 << sub_h, WIDTH // 2, 2).any(axis=(1, 3))
    func = getattr(vs.core.vsfeel, name)
    kw = dict(mdis=5, nrad=1, **kw)
    out = cpu_node(func(clip, mclip=_mask_clip(np.where(on, hi, lo), fmt, 2), **kw))
    chroma = vs.core.std.ShufflePlanes(clip, 1, vs.GRAY)
    ref = cpu_node(func(chroma, mclip=_mask_clip(small * np.uint8(255), vs.GRAY8, 2), **kw))
    for n in range(out.num_frames):
        want = _plane(ref.get_frame(n), 0)
        for p in (1, 2):
            assert np.array_equal(_plane(out.get_frame(n), p), want), f"plane {p}, frame {n}"


@pytest.mark.parametrize("dh", [False, True], ids=["field", "dh"])
@pytest.mark.parametrize("sub_h", [1, 0], ids=["420", "422"])
def test_eedi3_mclip_subsampled_chroma_matches_vszip(clip_gray16, sub_h, dh):
    """The mask selects the same chroma pixels as vszip. The two pick different
    directions, so compare where a mask changes the output, not the values;
    at least 95% of either set is shared (measured), and none with a wrong mask."""
    reference_or_skip("vszip", "EEDI3")
    clip = _detailed_chroma(clip_gray16[:1], 1, sub_h)
    on = _sparse_mask()
    masks = [_mask_clip(m * np.uint8(255), vs.GRAY8, 1) for m in (on, on & False)]

    def selected(plugin):
        a, b = (
            cpu_node(plugin.EEDI3(clip, field=1, dh=dh, mdis=10, vcheck=0, mclip=m)).get_frame(0)
            for m in masks
        )
        return [_plane(a, p) != _plane(b, p) for p in (1, 2)]

    for mine, ref in zip(selected(vs.core.vsfeel), selected(vs.core.vszip), strict=True):
        shared = (mine & ref).sum() / max(mine.sum(), ref.sum(), 1)
        assert ref.any() and shared > 0.9, f"only {shared:.1%} of the selected pixels are shared"


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3_mclip_gray8_matches_vk2_same_format(clip_grays, clip_gray16, bits):
    """vsfeel's Gray8 mask must equal eedi3vk2's same-format mask exactly on
    the shared surface (vk2 requires the clip's own format)."""
    kw = dict(field=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(bits, (0, 11), kw, mclip=True)
    if bits == 16:
        assert payload["maxdiff"] == 0, "mclip mismatch"
    else:
        assert payload["maxdiff"] < 1e-6, "mclip mismatch"


def test_eedi3_mclip_auto_converts_gray16_grays(clip_grays, clip_gray16):
    """Mask Gray16 and GRAYS are auto-converted to Gray8 internally and must
    give the same result as an explicit Gray8 mask."""
    clip = clip_gray16
    kw = dict(field=1, mdis=20, nrad=3, vcheck=2)
    m8 = right_half_mask(WIDTH, HEIGHT, clip.num_frames, 8)
    m16 = right_half_mask(WIDTH, HEIGHT, clip.num_frames, 16)
    ms = right_half_mask(WIDTH, HEIGHT, clip.num_frames, 32)
    base = _run(clip, mclip=m8, **kw)
    for m in (m16, ms):
        o = _run(clip, mclip=m, **kw)
        for n in (0, 11):
            a = _plane(base.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
            b = _plane(o.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
            assert np.array_equal(a, b), f"mask conversion mismatch at frame {n}"


def _mask_boundary_values(width):
    """A row of consecutive float32 values straddling the mask-conversion
    boundary (0.5/255). Only values here can distinguish "v > 0.5/255" from the
    reference conversion's nonzero test -- binary or uniformly random masks
    cannot see an off-by-one-ULP predicate (the round-11 lesson)."""
    mid = np.float32(0.5) / np.float32(255.0)
    vals = []
    v = mid
    for _ in range(width // 2):
        v = np.nextafter(v, np.float32(-1.0), dtype=np.float32)
        vals.append(v)
    vals.reverse()
    vals.append(mid)
    v = mid
    while len(vals) < width:
        v = np.nextafter(v, np.float32(2.0), dtype=np.float32)
        vals.append(v)
    return np.array(vals, dtype=np.float32)


def _float_mask_clip(arr, length):
    """A GrayS (f32) mask clip carrying ``arr`` (h, w)."""
    h, w = arr.shape
    base = vs.core.std.BlankClip(format=vs.GRAYS, width=w, height=h, length=length, color=[0.0])

    def mk(n, f):
        out = f.copy()
        p = np.asarray(out[0])
        p[:h, :w] = arr
        return out

    return base.std.ModifyFrame(base, mk)


@pytest.mark.parametrize("kind", ["ramp", "checker"])
@pytest.mark.parametrize("mdis,nrad", [(5, 1), (20, 3)])
def test_eedi3_mclip_float_native_matches_reference_conversion(clip_gray16, kind, mdis, nrad):
    """A GrayS float mask is now handled natively (no SetFrameProps ->
    resize.Point -> Gray8 node). It must produce exactly what the deleted
    reference conversion produced, including at the predicate boundary.

    The oracle is built in-graph: the same float mask pushed through the
    reference conversion and passed as an explicit Gray8 mask must give a
    bit-identical result to passing the float mask directly. Both distributions
    are concentrated on the two critical floats (the boundary value and the one
    above it), which is the ONLY input class that can see the strict-vs-
    non-strict comparison (verified by mutating ">" to ">=": the ramp and
    checker cases both fail)."""
    clip = clip_gray16
    kw = dict(field=1, mdis=mdis, nrad=nrad, vcheck=0)
    mid = np.float32(0.5) / np.float32(255.0)
    above = np.nextafter(mid, np.float32(2.0), dtype=np.float32)
    if kind == "ramp":
        arr = np.tile(_mask_boundary_values(WIDTH), (HEIGHT, 1))
    else:
        # alternate the boundary value with the first value above it, so a
        # predicate that wrongly includes `mid` flips half the columns
        xs = np.arange(WIDTH)
        arr = np.where((xs % 2 == 0)[None, :], mid, above)
        arr = np.repeat(arr, HEIGHT, axis=0).astype(np.float32)

    mf = _float_mask_clip(arr, clip.num_frames)
    # Exactly the node the filter used to insert.
    mconv = vs.core.resize.Point(vs.core.std.SetFrameProps(mf, _Range=1), format=vs.GRAY8)

    native = _run(clip, mclip=mf, **kw)
    converted = _run(clip, mclip=mconv, **kw)
    for n in (0, 11):
        a = _plane(native.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        b = _plane(converted.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        assert np.array_equal(a, b), (
            f"native float mask != reference conversion ({kind}, mdis={mdis}, "
            f"nrad={nrad}) at frame {n}"
        )


@pytest.mark.parametrize("mdis,nrad", [(5, 1), (20, 3)])
def test_eedi3_mclip_long_mask_off_prefix(clip_gray16, mdis, nrad):
    """A mask that is OFF for a long left prefix puts the first DP column far
    to the right. Every column left of it must still be written (the vertical
    cubic). The backtrack used to `break` out of its tile loop once a whole
    tile sat left of that column, leaving dst stale -- uninitialized on the
    first frame -- which made output nondeterministic and wrong in the prefix.
    (This is the structured-mclip nondeterminism; the
    existing tests missed it because their half/half mask puts the mask ON on
    the left, i.e. first DP column 0.)"""
    clip = clip_gray16
    kw = dict(field=1, mdis=mdis, nrad=nrad, vcheck=0)
    half = WIDTH // 2
    black = vs.core.std.BlankClip(
        format=vs.GRAY8, width=half, height=HEIGHT, length=clip.num_frames, color=[0]
    )
    white = vs.core.std.BlankClip(
        format=vs.GRAY8, width=WIDTH - half, height=HEIGHT, length=clip.num_frames, color=[255]
    )
    m16 = vs.core.fmtc.bitdepth(
        vs.core.std.StackHorizontal([black, white]), bits=16, fulls=True, fulld=True
    )

    outs = [_run(clip, mclip=m16, **kw) for _ in range(3)]
    zero = vs.core.std.BlankClip(
        format=vs.GRAY16, width=WIDTH, height=HEIGHT, length=clip.num_frames, color=[0]
    )
    z = _run(clip, mclip=zero, **kw)
    for n in (0, 11):
        ref = _plane(outs[0].get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        for o in outs[1:]:
            cur = _plane(o.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
            assert np.array_equal(ref, cur), (
                f"nondeterministic with a long mask-off prefix at frame {n}"
            )
        zc = _plane(z.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        # The host dilates the mask by +/-mdis, so the first DP column is
        # half-mdis; everything strictly left of that must be the cubic.
        safe = half - mdis - 2
        assert np.array_equal(ref[:, :safe], zc[:, :safe]), (
            f"mask-off prefix is not the vertical cubic at frame {n}"
        )


def test_eedi3_mclip_masked_region_is_vertical_cubic(clip_gray16):
    """Inside a masked (black) region the interpolated pixel is the vertical
    cubic of the two kept rows; verify on mid-frame interp rows where all four
    taps are interior. The cubic is the reference's integer form,
    ``(9*(p1+n1) - (p3+n3) + 8) >> 4``, and the masked region reproduces it
    exactly (the pre-fix expectation read p3/n3 as the same row)."""
    clip = clip_gray16
    kw = dict(field=1, mdis=5, nrad=1, vcheck=0)
    m16 = right_half_mask(WIDTH, HEIGHT, clip.num_frames, 16)
    out = _run(clip, mclip=m16, **kw)
    src = clip_gray16
    for n in (0,):
        f = out.get_frame(n)
        s = src.get_frame(n)
        d = _plane(f, 0, WIDTH, HEIGHT, np.uint16).astype(np.int64)
        a = _plane(s, 0, WIDTH, HEIGHT, np.uint16).astype(np.int64)
        # mid interp rows: taps at ROW-3, ROW-1, ROW+1, ROW+3 are all interior
        for row in (31, 101, 201):
            for x in (WIDTH * 3 // 4, WIDTH * 3 // 4 + 20, WIDTH - 40):
                cubic = (
                    9 * (int(a[row - 1, x]) + int(a[row + 1, x]))
                    - (int(a[row - 3, x]) + int(a[row + 3, x]))
                    + 8
                ) >> 4
                assert int(d[row, x]) == cubic, f"masked px {row},{x}: {d[row, x]} vs cubic {cubic}"
        # anti-vacuity: the unmasked half is interpolated, not the cubic
        cubic_left = (
            9 * (a[31 - 1, : WIDTH // 2] + a[31 + 1, : WIDTH // 2])
            - (a[31 - 3, : WIDTH // 2] + a[31 + 3, : WIDTH // 2])
            + 8
        ) >> 4
        assert int((d[31, : WIDTH // 2] != cubic_left).sum()) > 0


@pytest.mark.parametrize("field", [2, 3], ids=["field2", "field3"])
def test_eedi3_mclip_field_gt1_matches_vk2(clip_gray16, field):
    """mclip combined with frame doubling: the mask (N frames, one per source
    frame) must drive both output parities exactly like eedi3vk2."""
    n_src = clip_gray16.num_frames
    kw = dict(field=field, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(16, (0, 5, n_src, 2 * n_src - 1), kw, mclip=True)
    assert payload["num_frames"] == 2 * n_src
    assert payload["maxdiff"] == 0, f"mclip field={field} mismatch"


def test_eedi3_mclip_dh_matches_vk2(clip_gray16):
    """mclip combined with dh (doubled height)."""
    kw = dict(field=1, dh=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(16, (0, 11, 23), kw, mclip=True)
    assert payload["height"] == 2 * HEIGHT
    assert payload["maxdiff"] == 0, "mclip dh mismatch"


# ---------------------------------------------------------------------------
# hp (half-pel) reference comparisons on the mask/sclip paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask", ["right", "left", "all"])
@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3_hp_mclip_matches_vk2(bits, mask):
    """hp + mclip on the three mask shapes that select different mask paths:
    right = the DP starts at column 0, left = a long masked left tail, all = the
    mask is on everywhere."""
    kw = dict(field=1, hp=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(bits, (0, 11), kw, mclip=True, mask=mask)
    if bits == 16:
        assert payload["maxdiff"] == 0, f"hp mclip({mask}) mismatch"
    else:
        assert payload["maxdiff"] < 1e-6, f"hp mclip({mask}) mismatch"


@pytest.mark.parametrize("mask,hp", [("left", 1), ("runs", 0), ("runs", 1)])
def test_eedi3_mclip_long_gaps_match_vk2(mask, hp):
    """Masked stretches longer than a table block, whose steps are not stored.

    left = the masked left tail, where the hp fixup lanes and the tail's ramp
    differ most from full-pel; runs = gaps between short runs. A block may only
    be left out when the pixel at its lower end is masked too. One row in 32
    puts the end of a run there.
    """
    kw = dict(field=1, hp=hp, mdis=20, nrad=3, vcheck=2)
    payload = _mc_compare(16, (0, 11), kw, mclip=True, mask=mask)
    assert payload["maxdiff"] == 0, f"mclip {mask} hp={hp} mismatch"


def test_eedi3_hp_mclip_dh_matches_vk2(clip_gray16):
    """hp + mclip + dh (doubled rows with hp rows)."""
    kw = dict(field=1, hp=1, dh=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(16, (0, 11), kw, mclip=True, mask="left")
    assert payload["height"] == 2 * HEIGHT
    assert payload["maxdiff"] == 0, "hp mclip dh mismatch"


def test_eedi3_hp_mclip_field_gt1_matches_vk2(clip_gray16):
    """hp + mclip with frame doubling (one mask frame driving both parities)."""
    n_src = clip_gray16.num_frames
    kw = dict(field=3, hp=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(16, (0, n_src, 2 * n_src - 1), kw, mclip=True)
    assert payload["num_frames"] == 2 * n_src
    assert payload["maxdiff"] == 0, "hp mclip field=3 mismatch"


def test_eedi3_hp_sclip_matches_vk2(clip_gray16):
    """hp + sclip: the vcheck's cint is replaced by the caller's clip, and the
    d2p term halves the direction (hp's a2 measures full-pel units)."""
    kw = dict(field=1, hp=1, mdis=20, nrad=2, vcheck=2)
    payload = _mc_compare(16, (0, 11, 23), kw, sclip="shift")
    assert payload["maxdiff"] == 0, "hp sclip mismatch"


_HP_ONE_COLUMN_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys
import vapoursynth as vs

core = vs.core
base = core.std.BlankClip(width=1, height=4, format=vs.GRAY16, length=2,
                          color=[0])
arr = np.array([[100], [200], [300], [400]], dtype=np.uint16)


def mk(n, f):
    out = f.copy()
    np.asarray(out[0])[:4, :1] = arr
    return out


clip = base.std.ModifyFrame(base, mk)
kwargs = {"field": 1, "hp": 1}
try:
    ref = core.eedi3vk2.EEDI3(clip, **kwargs)
    ref_frames = {n: read_plane(ref.get_frame(n), 0, np.uint16)
                  for n in (0, 1)}
except Exception as exc:
    print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(2)
print("REF ok", flush=True)
try:
    mine = core.std.GPUDownload(clip=core.vsfeel.EEDI3(clip, **kwargs))
    maxdiff = 0.0
    for n in (0, 1):
        a = read_plane(mine.get_frame(n), 0, np.uint16)
        b = ref_frames[n]
        maxdiff = max(maxdiff, float(np.abs(a.astype(np.int64) -
                                            b.astype(np.int64)).max()))
except SystemExit:
    raise
except Exception as exc:
    print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("RESULT " + json.dumps({"maxdiff": maxdiff, "width": mine.width,
                              "height": mine.height}), flush=True)
"""
)


@pytest.mark.parametrize("width,vcheck", [(125, 1), (157, 1), (189, 2), (161, 3)])
def test_eedi3_hp_vcheck_at_odd_widths(width, vcheck):
    """One lane of 32 has one pixel more to check than the others there, which hung RTX 50
    cards, at 161 in another loop of the same function."""
    kw = dict(field=1, hp=1, mdis=20, nrad=2, vcheck=vcheck)
    payload = _mc_compare(16, (0, 11), kw, size=(width, 120))
    assert payload["width"] == width and payload["maxdiff"] == 0, payload


def test_eedi3_hp_one_sample_wide_column_matches_vk2():
    """A one-sample-wide plane makes hp_get's column clamp minVal > maxVal.

    GLSL leaves `clamp(i, 0, WIDTH - 2)` undefined when WIDTH is 1; the old
    expression also addressed the previous half-pel row. eedi3vk2 accepts this
    geometry, so the one defined half-pel position must match it.
    """
    reference_or_skip("eedi3vk2", "EEDI3")
    payload = compare_or_skip(_HP_ONE_COLUMN_SCRIPT)
    assert payload["width"] == 1 and payload["height"] == 4, payload
    assert payload["maxdiff"] == 0, f"1-wide hp mismatch: {payload}"


# ---------------------------------------------------------------------------
# Formats and plane handling
# ---------------------------------------------------------------------------


def test_eedi3_yuv_passthrough_u16(clip_gray16):
    """A full YUV clip is accepted; with planes=[0] the chroma planes must be
    copied through bit-identically and the luma must match the Gray output."""
    core = vs.core
    src = source_clip()
    yuv = core.fmtc.bitdepth(src, bits=16, fulls=True, fulld=True)
    assert yuv.format.color_family == vs.YUV

    out = _run(yuv, planes=[0])
    ref = _run(clip_gray16)

    for n in (0, 11, 23):
        d = _plane(out.get_frame(n), 0, WIDTH, HEIGHT, np.uint16).astype(np.int64) - _plane(
            ref.get_frame(n), 0, WIDTH, HEIGHT, np.uint16
        ).astype(np.int64)
        assert np.abs(d).max() == 0, f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            sh = s.height >> 1
            sw = s.width >> 1
            a = _plane(out.get_frame(n), plane, sw, sh, np.uint16)
            b = _plane(s, plane, sw, sh, np.uint16)
            assert np.array_equal(a, b), f"chroma{plane} changed at frame {n}"


def test_eedi3_yuv_passthrough_f32(clip_grays):
    core = vs.core
    src = source_clip()
    yuv = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    out = _run(yuv, planes=[0])
    ref = _run(clip_grays)
    for n in (0, 11, 23):
        f = out.get_frame(n)
        d = frame_to_ndarray(f) - frame_to_ndarray(ref.get_frame(n))
        assert np.abs(d).max() < 1e-6, f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            sh = s.height >> 1
            sw = s.width >> 1
            a = _plane(f, plane, sw, sh)
            b = _plane(s, plane, sw, sh)
            assert np.array_equal(a, b), f"chroma{plane} changed at frame {n}"


def test_eedi3_dh_doubles_height():
    """dh=True doubles the height and interp parity is the field."""
    clip = noise_u16()
    kw = dict(field=1, dh=1, mdis=5, nrad=1, vcheck=0)
    out = _run(clip, **kw)
    assert out.width == WIDTH
    assert out.height == 2 * HEIGHT
    assert out.num_frames == clip.num_frames


def test_eedi3_field_gt1_doubles_frames():
    """field=3 (top field base + doubling) doubles the frame count and the
    output fps, with kept rows matching the source (progressive)."""
    clip = noise_u16()
    out = _run(clip, field=3, mdis=5, nrad=1, vcheck=0)
    assert out.num_frames == 2 * clip.num_frames
    assert out.fps_num == 2 * clip.fps_num
    assert out.fps_den == clip.fps_den
    src = clip.get_frame(0)
    f0 = out.get_frame(0)  # field base 1 -> interp rows 1,3,..; row0 kept
    a0 = _plane(src, 0, WIDTH, HEIGHT, np.uint16)
    d0 = _plane(f0, 0, WIDTH, HEIGHT, np.uint16)
    assert np.array_equal(d0[0::2], a0[0::2]), "kept rows changed at n=0"
    # field base 0 on n=1 -> interp rows 0,2,..; row1 kept
    f1 = out.get_frame(1)
    d1 = _plane(f1, 0, WIDTH, HEIGHT, np.uint16)
    assert np.array_equal(d1[1::2], a0[1::2]), "kept rows changed at n=1"


def test_eedi3_output_props_progressive_and_duration():
    """Output frames are progressive (_FieldBased=0), drop the input's _Field,
    and under field>1 the duration is halved (fps doubles) -- the standard
    EEDI3 deinterlace props."""
    clip = vs.core.std.SetFrameProp(noise_u16(), prop="_Field", intval=1)
    s0 = clip.get_frame(0).props
    sn, sd = s0.get("_DurationNum"), s0.get("_DurationDen")
    for field, factor in ((1, 1), (3, 2)):
        out = _run(clip, field=field, mdis=5, nrad=1, vcheck=0)
        assert out.num_frames == factor * clip.num_frames
        assert out.fps_num == factor * clip.fps_num
        assert out.fps_den == clip.fps_den
        for n in (0, min(out.num_frames - 1, 5)):
            pr = out.get_frame(n).props
            assert pr.get("_FieldBased") == 0, f"_FieldBased not progressive (n={n})"
            assert "_Field" not in pr, f"stale _Field at n={n}"
            on, od = pr.get("_DurationNum"), pr.get("_DurationDen")
            # duration on/od == (1/factor) * sn/sd, compared without floats
            assert on is not None and od is not None, f"no duration props (n={n})"
            assert on * factor * sd == sn * od, (
                f"duration not scaled by 1/{factor} at n={n}: {on}/{od}"
            )


def noise_u16():
    """The committed clip as GRAY16, for tests that build their own instance."""
    src = source_clip()
    y = vs.core.std.ShufflePlanes(src, 0, vs.GRAY)
    return vs.core.fmtc.bitdepth(y, bits=16, fulls=True, fulld=True)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_eedi3_rejects_8bit(clip_gray8):
    with pytest.raises(vs.Error):
        _run(clip_gray8)


def test_eedi3_rejects_10bit(clip_gray8):
    clip = vs.core.fmtc.bitdepth(clip_gray8, bits=10)
    with pytest.raises(vs.Error):
        _run(clip)


def test_eedi3_rejects_bad_field(clip_gray16):
    for bad in (-1, 4):
        with pytest.raises(vs.Error):
            _run(clip_gray16, field=bad)


def test_eedi3_rejects_dh_with_field_gt1(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, field=2, dh=1)


def test_eedi3_rejects_bad_alpha_beta(clip_gray16):
    for kw in (
        {"alpha": -0.1},
        {"alpha": 1.5},
        {"beta": 1.1},
        {"alpha": 0.7, "beta": 0.7},
        {"beta": -0.1},
    ):
        with pytest.raises(vs.Error):
            _run(clip_gray16, **kw)


def test_eedi3_rejects_bad_gamma(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, gamma=-1.0)


def test_eedi3_rejects_bad_nrad(clip_gray16):
    for bad in (-1, 4):
        with pytest.raises(vs.Error):
            _run(clip_gray16, nrad=bad)


def test_eedi3_rejects_bad_mdis(clip_gray16):
    for bad in (0, 41):
        with pytest.raises(vs.Error):
            _run(clip_gray16, mdis=bad)


def test_eedi3_rejects_bad_vcheck(clip_gray16):
    for bad in (-1, 4):
        with pytest.raises(vs.Error):
            _run(clip_gray16, vcheck=bad)


def test_eedi3_rejects_bad_vthresh(clip_gray16):
    for kw in ({"vthresh0": 0.0}, {"vthresh1": -5.0}, {"vthresh2": 0.0}):
        with pytest.raises(vs.Error):
            _run(clip_gray16, vcheck=2, **kw)
    # vthresh ignored when vcheck == 0
    _run(clip_gray16, vcheck=0, vthresh0=0.0)


def test_eedi3_rejects_bad_planes(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, planes=[0, 0])
    with pytest.raises(vs.Error):
        _run(clip_gray16, planes=[5])


def _yuv420p16():
    core = vs.core
    return core.fmtc.bitdepth(source_clip(), bits=16, fulls=True, fulld=True)


def test_eedi3_rejects_dh_with_a_planes_subset():
    """dh cannot leave a plane unprocessed.

    The kept-plane passthrough points newVideoFrame2 at the source frame, which
    makes the whole output a CPU frame; the GPU output path then fails per
    frame on a plane that is not GPU resident. Both halves of the condition are
    checked so the guard is not just "dh is refused".
    """
    yuv = _yuv420p16()
    for planes in ([0], [1], [1, 2]):
        with pytest.raises(vs.Error):
            _run(yuv, field=1, dh=1, planes=planes)
    _run(yuv, field=1, dh=1)  # every plane under dh is still legal
    _run(yuv, field=1, planes=[0])  # and the subset without dh is too


@pytest.mark.parametrize("name", ["alpha", "beta", "gamma", "vthresh0", "vthresh1", "vthresh2"])
def test_eedi3_rejects_non_finite_params(clip_gray16, name):
    """NaN is false against every range comparison, so it used to reach the
    push constants; +/-inf is only caught by the one-sided gamma/vthresh2
    checks (alpha/beta reject +inf through their upper bound)."""
    for bad in (float("nan"), float("inf")):
        with pytest.raises(vs.Error):
            _run(clip_gray16, **{name: bad})


def test_eedi3_rejects_scratch_over_two_gib():
    """Every scratch region base is an int32 push constant and the kernels
    index with int, so a frame whose per-frame scratch passes 2 GiB must be
    refused at creation (8192x8000 with hp at mdis=40 measures ~5.1 GiB) instead
    of wrapping the addressing."""
    clip = vs.core.std.BlankClip(width=8192, height=8000, format=vs.GRAY16, length=1)
    with pytest.raises(vs.Error):
        vs.core.vsfeel.EEDI3(clip, field=1, mdis=40, hp=1)


def test_eedi3_rejects_mclip_not_gray(clip_gray16):
    src = source_clip()
    yuv = vs.core.fmtc.bitdepth(src, bits=16, fulls=True, fulld=True)
    with pytest.raises(vs.Error):
        _run(clip_gray16, mclip=yuv)


def test_eedi3_rejects_mclip_wrong_dims(clip_gray16):
    core = vs.core
    small = core.std.BlankClip(
        format=vs.GRAY8, width=100, height=100, length=clip_gray16.num_frames, color=[128]
    )
    with pytest.raises(vs.Error):
        _run(clip_gray16, mclip=small)


def test_eedi3_rejects_mclip_wrong_frames(clip_gray16):
    core = vs.core
    short = core.std.BlankClip(format=vs.GRAY8, width=WIDTH, height=HEIGHT, length=1, color=[128])
    with pytest.raises(vs.Error):
        _run(clip_gray16, mclip=short)


def test_eedi3_rejects_sclip_wrong_dims_when_vcheck(clip_gray16):
    """sclip is validated only when vcheck > 0 (eedi3m semantics)."""
    core = vs.core
    small = core.std.BlankClip(
        format=vs.GRAY16, width=100, height=100, length=clip_gray16.num_frames
    )
    with pytest.raises(vs.Error):
        _run(clip_gray16, vcheck=2, sclip=small)
    # ignored (not validated) when vcheck == 0
    _run(clip_gray16, vcheck=0, sclip=small)


def test_eedi3_sclip_requires_2n_frames_under_field_gt1(clip_gray16):
    """sclip describes the OUTPUT: under field>1 the sclip must have 2N frames
    (one per output frame, like based_aa's Interleave([s, s])). N-frame sclips
    are rejected; the 2N one is accepted and bit-exact vs eedi3vk2."""
    clip = clip_gray16
    N = clip.num_frames
    base = dict(field=3, mdis=5, nrad=1, vcheck=2)
    with pytest.raises(vs.Error):
        _run(clip, sclip=clip, **base)  # N-frame: wrong
    # shifted content so sclip != the vertical cubic
    payload = _mc_compare(16, (0, 1, N - 1, N, 2 * N - 1), base, sclip="shift2n")
    assert payload["num_frames"] == 2 * N
    assert payload["maxdiff"] == 0, "field=3 sclip mismatch"


def test_eedi3_sclip_dh_requires_doubled_height(clip_gray16):
    """Under dh the output doubles in height, so sclip must be 2x tall too."""
    clip = clip_gray16
    base = dict(field=1, dh=1, mdis=5, nrad=1, vcheck=2)
    with pytest.raises(vs.Error):
        _run(clip, sclip=clip, **base)  # 1x height: wrong
    payload = _mc_compare(16, (0, 11, 23), base, sclip="shift_dh")
    assert payload["height"] == 2 * HEIGHT
    assert payload["maxdiff"] == 0, "dh sclip mismatch"


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3_hp_differs_from_fullpel(clip_grays, clip_gray16, bits):
    """``hp`` is live: the half-pel search must change the interpolated rows
    (an inert parameter would make the whole hp surface vacuous) and must be as
    deterministic as every other mode."""
    clip = clip_gray16 if bits == 16 else clip_grays
    dtype = _dtype(bits)
    base = dict(field=1, mdis=5, nrad=1, vcheck=2)
    full = _run(clip, **base)
    hp_a = _run(clip, hp=1, **base)
    hp_b = _run(clip, hp=1, **base)
    changed = 0
    for n in (0, 11):
        a = _plane(full.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        b = _plane(hp_a.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        c = _plane(hp_b.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        rows = _interp_rows(HEIGHT, n, 1)
        changed += int((a[rows] != b[rows]).sum())
        if bits == 16:
            assert np.array_equal(b, c), f"hp nondeterministic at frame {n}"
        else:
            assert np.abs(b - c).max() < 1e-6, f"hp nondeterministic at frame {n}"
    assert changed > 0, "hp=True produced the full-pel output (parameter is inert)"


def test_eedi3_sclip_content_matches_vk2(clip_gray16):
    """sclip is the vcheck reference: with vcheck > 0 the output must use the
    sclip content (shifted noise, never equal to the vertical cubic) exactly
    like eedi3vk2 does. Guards the sclip row staging / Interleave parity."""
    clip = clip_gray16
    base = dict(field=1, mdis=5, nrad=1, vcheck=2)
    payload = _mc_compare(16, (0, 11, 23), base, sclip="shift")
    assert payload["maxdiff"] == 0, "sclip mismatch"
    # sclip must actually change the output vs the no-sclip run (sanity that
    # the test content is meaningful)
    shifted = vs.core.std.Expr(clip, "x 1000 +")
    my = _run(clip, sclip=shifted, **base)
    no_sc = _run(clip, **base)
    changed = False
    for n in (0, 11):
        a = _plane(my.get_frame(n), 0, WIDTH, HEIGHT, np.uint16).astype(np.int64)
        b = _plane(no_sc.get_frame(n), 0, WIDTH, HEIGHT, np.uint16).astype(np.int64)
        rows = _interp_rows(HEIGHT, n, 1)
        if (np.abs(a - b)[rows] > 0).any():
            changed = True
    assert changed, "sclip content did not affect the output (test is vacuous)"


# ---------------------------------------------------------------------------
# Host-path probe and the creation-time pipeline set
# ---------------------------------------------------------------------------

_TIMING_SCRIPT = textwrap.dedent("""\
    import sys
    import vapoursynth as vs

    core = vs.core
    src = core.bs.VideoSource(sys.argv[1])
    g16 = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                             bits=16, fulls=True, fulld=True)
    node = core.vsfeel.EEDI3(g16, field=1, mdis=5, nrad=1)
    for n in range(100):
        node.get_frame(n % node.num_frames)
    del node
    core.clear_cache()
    print("TIMING DONE", flush=True)
""")


def test_eedi3_timing_probe_has_an_alloc_stage():
    """VSFEEL_EEDI3_TIMING's `alloc` sample is taken after the frame-setup
    loop, not re-passed as the acquire sample (which made it structurally 0
    and folded all allocation into `record`)."""
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_EEDI3_TIMING": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _TIMING_SCRIPT, str(CLIP_PATH)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0 and "TIMING DONE" in proc.stdout, proc.stderr[-2000:]
    m = re.search(
        r"\[eedi3-timing\] frames=(\d+) per-frame us: "
        r"acquire=\s*([\d.]+)\s+alloc=\s*([\d.]+)",
        proc.stderr,
    )
    assert m, proc.stderr[-2000:]
    assert int(m.group(1)) > 0
    assert float(m.group(3)) > 0.0, "the alloc stage is still zero"


_PIPELINE_SCRIPT = textwrap.dedent("""\
    import sys
    import vapoursynth as vs

    core = vs.core
    src = core.bs.VideoSource(sys.argv[1])
    g16 = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                             bits=16, fulls=True, fulld=True)
    name, mclip, hp = sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
    kw = {"mclip": core.std.ShufflePlanes(src, 0, vs.GRAY)} if mclip else {}
    if hp:
        kw["hp"] = 1
    getattr(core.vsfeel, name)(g16, field=2 if name == "EEDI3AA" else 1,
                               mdis=5, nrad=1, **kw)
""")


def _eedi3_pipeline_tags(name, mclip, hp=False):
    """The `eedi3-*` pipeline tags the variant created, from the debug banner."""
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _PIPELINE_SCRIPT,
            str(CLIP_PATH),
            name,
            "1" if mclip else "0",
            "1" if hp else "0",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return set(re.findall(r"\[vsfeel\] pipeline (eedi3-[a-z-]+)", proc.stderr))


def test_eedi3_creates_only_the_pipelines_a_variant_dispatches():
    """Gate creation on the key's variant, not d->horiz.

    A vertical EEDI3 can never bind xpose/compose/assemble, only one without a
    vcheck binds blit, and only horizontal keys build the transposed mask pair -- creating
    them all for every key paid first-run compile time and VRAM for kernels the
    invocation cannot dispatch. The AA cases are the trap: EEDI3AA has
    horiz == false yet needs xpose/compose for its transposed keys, so the gate
    must read the key's `horiz`.
    """
    v = _eedi3_pipeline_tags("EEDI3", False)
    assert {"eedi3-row", "eedi3-vcheck"} <= v
    assert not v & {
        "eedi3-blit",
        "eedi3-xpose",
        "eedi3-compose",
        "eedi3-assemblev",
        "eedi3-maskpack",
        "eedi3-maskdilate",
        "eedi3-maskdilate-tr",
    }

    h = _eedi3_pipeline_tags("EEDI3H", False)
    assert {"eedi3-row", "eedi3-vcheck", "eedi3-xpose", "eedi3-compose"} <= h
    assert not h & {"eedi3-blit", "eedi3-assemblev", "eedi3-maskdilate"}

    a = _eedi3_pipeline_tags("EEDI3AA", False)
    assert {"eedi3-row", "eedi3-xpose", "eedi3-compose", "eedi3-assemblev"} <= a
    assert "eedi3-blit" not in a

    # The mask pair follows the key's axis: the vertical pass dilates the raw
    # mask row, the horizontal one transposes it into a bit matrix first.
    vm = _eedi3_pipeline_tags("EEDI3", True)
    assert "eedi3-maskdilate" in vm and "eedi3-maskdilate-tr" not in vm
    hm = _eedi3_pipeline_tags("EEDI3H", True)
    assert {"eedi3-maskpack", "eedi3-maskdilate-tr"} <= hm
    assert "eedi3-maskdilate" not in hm
    am = _eedi3_pipeline_tags("EEDI3AA", True)
    assert {"eedi3-maskpack", "eedi3-maskdilate", "eedi3-maskdilate-tr"} <= am


def test_eedi3_creates_the_hpfill_pipeline_only_for_hp():
    """The half-pel precompute exists only when hp is on (it is a full extra
    dispatch per plane), for every variant."""
    for name in ("EEDI3", "EEDI3H", "EEDI3AA"):
        assert "eedi3-hpfill" not in _eedi3_pipeline_tags(name, False)
        assert "eedi3-hpfill" in _eedi3_pipeline_tags(name, False, hp=True)


# ---------------------------------------------------------------------------
# f16 (half): a storage width, not a precision
# ---------------------------------------------------------------------------
#
# The half path keeps only the io frames, the transposed copies and EEDI3AA's
# intermediate planes natively half; every arithmetic buffer stays
# f32 and a half -> float widen is exact, so the f16 result is the f32 result
# rounded once to half. The oracle is therefore the same call on the widened
# clip (a half -> float Point resize is an exact container change). Measured
# exactly 0 on the whole surface below: every sample is the f32 output rounded
# to half, so these are bit-equality assertions, not tolerances.
#
# The AA merge is the one place that needs the chain's per-frame half rounding
# explicitly (see the half_rne comment in src/filters/eedi3/eedi3.comp); EEDI3/EEDI3H do not.


def _half_parity(clip, kwargs, frames=(0, 11, 23)):
    """(worst abs diff, fraction bit-identical) of f16 vs the widened f32 run.

    Both sides are read in their native dtype, so the f32 result is rounded to
    half exactly once and compared by value.
    """
    a = _run(clip, **kwargs)
    b = _run(_widen_half(clip), **kwargs)
    worst = 0.0
    exact = 0
    total = 0
    for n in frames:
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float32)
        assert np.isfinite(fa.astype(np.float64)).all(), f"non-finite f16 at {n}"
        assert np.isfinite(fb).all(), f"non-finite f32 at {n}"
        q = fb.astype(np.float16)
        worst = max(worst, float(np.abs(fa.astype(np.float64) - q.astype(np.float64)).max()))
        exact += int((fa == q).sum())
        total += fa.size
    return worst, exact / total


REFERENCE_CASES_F16 = [kw for kw, _ in REFERENCE_CASES_F32]


@pytest.mark.parametrize(
    "kwargs",
    REFERENCE_CASES_F16,
    ids=[f"case{i}" for i in range(len(REFERENCE_CASES_F16))],
)
def test_eedi3_f16_is_f32_rounded(clip_grayh, kwargs):
    """The half output is the f32 output rounded to half, bit for bit.

    Covers the whole u16/f32 reference surface (field 0..3, dh, mdis 1..40,
    nrad 0..3, vcheck 0..3, alpha/beta/gamma corners, hp) on the half fixture,
    which is the same content as the f32 fixture widened.
    """
    field = kwargs.get("field", 1)
    frames = (0, 11) if field <= 1 else (0, 5, 2 * clip_grayh.num_frames - 1)
    worst, exact = _half_parity(clip_grayh, dict(kwargs), frames)
    assert exact == 1.0, (
        f"only {exact:.6f} of samples are the rounded f32 value for {kwargs} (worst diff {worst})"
    )


def test_eedi3_f16_deterministic(clip_grayh):
    """The half path is bit-identical across runs, like the other depths."""
    a = _run(clip_grayh)
    b = _run(clip_grayh)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"


def test_eedi3_f16_parallel_load_consistent(clip_grayh):
    """f16 mirror of the parallel-load oracle: two parallel runs must match the
    serial path and each other exactly (a half plane is still 2 bytes, so the
    descriptor/buffer reuse is what the request pattern stresses)."""
    a = eval_parallel(_run, clip_grayh, dtype=np.float16)
    b = eval_parallel(_run, clip_grayh, dtype=np.float16)
    ref = _run(clip_grayh)
    for n in range(clip_grayh.num_frames):
        r = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


def test_eedi3_f16_parallel_vcheck_matches_serial(clip_grayh, monkeypatch):
    """VPARA=0 (the A/B control) and the shipped parallel vcheck agree on the
    half clip: both arithmetic buffers are f32, so the only rounding is the io
    store, exactly like the f32 path."""
    monkeypatch.setenv("VSFEEL_EEDI3_VPARA", "0")
    serial = _run(clip_grayh, field=1)
    monkeypatch.delenv("VSFEEL_EEDI3_VPARA")
    parallel = _run(clip_grayh, field=1)
    for n in (0, 11, 23):
        a = _plane(serial.get_frame(n), 0, dtype=np.float16)
        b = _plane(parallel.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a, b), f"serial/parallel vcheck mismatch at frame {n}"


def test_eedi3_f16_no_nan_all_frames(clip_grayh):
    """Every frame finite, and the filter actually changed the noise (a half
    isfinite is meaningful: a half can be inf/nan)."""
    out = _run(clip_grayh)
    assert out.format.id == clip_grayh.format.id
    for n in range(out.num_frames):
        a = _plane(out.get_frame(n), 0, dtype=np.float16)
        assert np.isfinite(a.astype(np.float64)).all(), f"non-finite output at frame {n}"
    assert_changes_on_clip(out, clip_grayh, what="EEDI3 f16")


def test_eedi3_f16_preserves_frame_props(clip_grayh):
    """The half path republishes the source frame's properties."""
    assert_preserves_frame_props(_run, clip_grayh, field=1)


def test_eedi3_f16_yuv_passthrough():
    """A YUV420PH clip: chroma is copied through bit-identically and luma
    matches the GRAYH run exactly, like the u16/f32 mirrors."""
    core = vs.core
    src = source_clip()
    yuv = core.resize.Point(
        core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True), format=vs.YUV420PH
    )
    out = _run(yuv, planes=[0])
    ref = _run(core.std.ShufflePlanes(yuv, 0, vs.GRAY))
    for n in (0, 11, 23):
        a = _plane(out.get_frame(n), 0, dtype=np.float16)
        b = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a, b), f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            ca = _plane(out.get_frame(n), plane, dtype=np.float16)
            cb = _plane(s, plane, dtype=np.float16)
            assert np.array_equal(ca, cb), f"chroma{plane} changed at frame {n}"


def _half_mask_clip(arr, length):
    """A GrayH mask clip carrying ``arr`` (h, w) of half values."""
    h, w = arr.shape
    base = vs.core.std.BlankClip(format=vs.GRAYH, width=w, height=h, length=length, color=[0.0])

    def mk(n, f):
        out = f.copy()
        p = np.asarray(out[0])[:, : w * 2].view(np.float16)
        p[:h, :w] = arr
        return out

    return base.std.ModifyFrame(base, mk)


def _half_right_mask(clip):
    xs = np.arange(clip.width)
    arr = np.where((xs < clip.width // 2)[None, :], np.float16(1.0), np.float16(0.0))
    arr = np.repeat(arr, clip.height, axis=0).astype(np.float16)
    return _half_mask_clip(arr, clip.num_frames)


def test_eedi3_mclip_half_native_matches_reference_conversion(clip_grayh):
    """A GrayH mask is read natively (no SetFrameProps -> Point -> Gray8 node).

    The oracle is built in-graph: the same half mask through the reference
    conversion, passed as an explicit Gray8 mask, must give a bit-identical
    result. Only values at the predicate boundary (0.5/255) can distinguish the
    strict comparison, so the mask is a ramp of half values straddling it
    (binary or uniformly random masks cannot see an off-by-one predicate).
    """
    clip = clip_grayh
    mid = 0.5 / 255.0
    ramp = np.linspace(mid * 0.998, mid * 1.002, WIDTH, dtype=np.float16)
    arr = np.repeat(ramp[None, :], HEIGHT, axis=0).astype(np.float16)
    mf = _half_mask_clip(arr, clip.num_frames)
    kw = dict(field=1, mdis=5, nrad=1, vcheck=0)
    mconv = vs.core.resize.Point(vs.core.std.SetFrameProps(mf, _Range=1), format=vs.GRAY8)
    native = _run(clip, mclip=mf, **kw)
    converted = _run(clip, mclip=mconv, **kw)
    for n in (0, 11):
        a = _plane(native.get_frame(n), 0, dtype=np.float16)
        b = _plane(converted.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a, b), f"native half mask != reference conversion at frame {n}"


@pytest.mark.parametrize("mdis,nrad", [(5, 1), (20, 3)])
def test_eedi3_mclip_half_matches_f32(clip_grayh, mdis, nrad):
    """The native half mask drives exactly the same pixels as the same mask
    widened to f32 (the predicate is the same value test)."""
    clip = clip_grayh
    mh = _half_right_mask(clip)
    mw = vs.core.resize.Point(mh, format=vs.GRAYS)
    kw = dict(field=1, mdis=mdis, nrad=nrad, vcheck=0)
    a = _run(clip, mclip=mh, **kw)
    b = _run(_widen_half(clip), mclip=mw, **kw)
    for n in (0, 11):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float32).astype(np.float16)
        assert np.array_equal(fa, fb), f"half mask parity mismatch at frame {n}"


def test_eedi3_sclip_half(clip_grayh):
    """A half sclip is read natively and the f16 result is the f32 result on
    the widened clip, rounded once."""
    clip = clip_grayh
    sh = core_shift_half(clip)
    sw = vs.core.resize.Point(sh, format=vs.GRAYS)
    kw = dict(field=1, mdis=20, nrad=2, vcheck=2)
    a = _run(clip, sclip=sh, **kw)
    b = _run(_widen_half(clip), sclip=sw, **kw)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float32).astype(np.float16)
        assert np.array_equal(fa, fb), f"half sclip parity mismatch at frame {n}"


def core_shift_half(clip):
    """A GrayH sclip that is not the vertical cubic (adds 0.25 in half)."""
    return vs.core.std.Expr(clip, "x 0.25 +")


def test_eedi3_vk2_f16_loose(clip_grayh):
    """Rough agreement with eedi3vk2's own f16 path (a different numeric
    domain, not an oracle).

    eedi3vk2 computes the f16 path entirely in half (pix_t/calc_t are
    float16_t), so its own f16-vs-f32 gap is ~0.044 on this clip. vsfeel's f16
    is the f32 result rounded once (one half ulp), so the two differ by the
    reference's half-arithmetic loss. This bound only catches gross errors
    (wrong plane, broken half store, a full-fp16 arithmetic path sneaking in).
    Runs in a subprocess so a reference crash cannot take the suite down.
    """
    reference_or_skip("eedi3vk2", "EEDI3")
    spec = {
        "source": CLIP_PATH,
        "nframes": CLIP_FRAMES,
        "bits": 16,
        "half": True,
        "frames": [0, 11],
        "kwargs": dict(field=1, mdis=5, nrad=1, vcheck=2),
        "mclip": False,
        "sclip": None,
        "mask": "right",
    }
    payload = compare_or_skip(_F16_VK2_SCRIPT, [json.dumps(spec)], timeout=600)
    assert payload["maxdiff"] < 0.08, f"vs eedi3vk2 f16 max diff {payload['maxdiff']}"
    assert payload["frac"] < 0.05, f"{payload['frac']:.4f} of pixels differ by > 0.002"


_F16_VK2_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys
import vapoursynth as vs

core = vs.core
spec = json.loads(sys.argv[1])
src = core.bs.VideoSource(spec["source"])
if src.num_frames > spec["nframes"]:
    src = core.std.Trim(src, first=0, length=spec["nframes"])
g32 = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                         bits=32, fulls=True, fulld=True)
clip = core.resize.Point(g32, format=vs.GRAYH)
frames = spec["frames"]
kwargs = spec["kwargs"]
try:
    ref_node = core.eedi3vk2.EEDI3(clip, **kwargs)
    ref = [read_plane(ref_node.get_frame(n), 0, np.float16) for n in frames]
except Exception as exc:
    print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(2)
print("REF ok", flush=True)
try:
    my = core.vsfeel.EEDI3(clip, **kwargs)
    my = core.std.GPUDownload(clip=my)
    worst = 0.0
    frac = 0
    total = 0
    for n, b in zip(frames, ref):
        a = read_plane(my.get_frame(n), 0, np.float16).astype(np.float64)
        b = b.astype(np.float64)
        # max() and comparisons ignore NaN, so a non-finite side would pass
        # both assertions below; fail on it instead (the reference side too,
        # rather than skipping).
        assert np.isfinite(a).all(), f"non-finite vsfeel output at frame {n}"
        assert np.isfinite(b).all(), f"non-finite reference output at frame {n}"
        d = np.abs(a - b)
        worst = max(worst, float(d.max()))
        frac += int((d > 0.002).sum())
        total += d.size
except Exception as exc:
    print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("RESULT " + json.dumps({"maxdiff": worst, "frac": frac / total}), flush=True)
"""
)


_F16_REGION_SCRIPT = textwrap.dedent("""\
    import sys
    import vapoursynth as vs

    core = vs.core
    src = core.bs.VideoSource(sys.argv[1])
    g = core.std.ShufflePlanes(src, 0, vs.GRAY)
    fmt = sys.argv[2]
    if fmt == "u16":
        clip = core.fmtc.bitdepth(g, bits=16, fulls=True, fulld=True)
    elif fmt == "f32":
        clip = core.fmtc.bitdepth(g, bits=32, fulls=True, fulld=True)
    else:
        clip = core.resize.Point(
            core.fmtc.bitdepth(g, bits=32, fulls=True, fulld=True),
            format=vs.GRAYH)
    core.vsfeel.EEDI3H(clip, field=1, mdis=5, nrad=1)
""")


def _eedi3h_scratch_mib(fmt):
    """Scratch MiB from the TRACE banner for one io format."""
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_EEDI3_TRACE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _F16_REGION_SCRIPT, str(CLIP_PATH), fmt],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    m = re.search(r"\[eedi3\] plane \d+ w=\d+ rows=\d+ scratch=([\d.]+) MiB", proc.stderr)
    assert m, proc.stderr[-2000:]
    return float(m.group(1))


def test_eedi3h_f16_uses_half_copies_and_f32_scratch():
    """The f16 storage variant is invisible in the pixels, so pin it from the
    creation banner: the transposed copies are the native half ones (narrower
    than f32's) while the arithmetic scratch stays the f32 one (wider than
    u16's), i.e. the half path did not silently build the f32 or u16 blobs.
    """
    u16, f16, f32 = (_eedi3h_scratch_mib(fmt) for fmt in ("u16", "f16", "f32"))
    assert u16 < f16 < f32, (u16, f16, f32)


def test_eedi3_staged_output_matches_the_direct_path(clip_gray16, clip_grayh, monkeypatch):
    """Output staging is a byte copy, so the visible plane must not move.

    The default is vendor-keyed, so both arms are forced. f16 is included
    because the reverted first attempt only failed on the strict f16 compares.
    """
    params = dict(field=1, mdis=5, nrad=1)
    for clip in (clip_gray16, clip_grayh):
        monkeypatch.setenv("VSFEEL_EEDI3_OSTAGE", "0")
        direct = _run(clip, **params)
        monkeypatch.setenv("VSFEEL_EEDI3_OSTAGE", "1")
        staged = _run(clip, **params)
        for n in (0, 11, 23):
            assert np.array_equal(_plane(direct.get_frame(n), 0), _plane(staged.get_frame(n), 0)), (
                clip.format.name,
                n,
            )
    monkeypatch.delenv("VSFEEL_EEDI3_OSTAGE", raising=False)


def test_eedi3_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The staged clip/sclip planes are byte copies; luma must not move."""
    params = dict(field=1, mdis=5, nrad=1)
    monkeypatch.setenv("VSFEEL_EEDI3_STAGE", "0")
    in_place = _run(clip_gray16, **params)
    monkeypatch.setenv("VSFEEL_EEDI3_STAGE", "1")
    staged = _run(clip_gray16, **params)
    monkeypatch.delenv("VSFEEL_EEDI3_STAGE", raising=False)
    for n in (0, 11, 23):
        assert np.array_equal(_plane(in_place.get_frame(n), 0), _plane(staged.get_frame(n), 0)), n
