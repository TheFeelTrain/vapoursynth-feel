"""Unit tests for core.vsfeel.BM3D.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The noise content exposes the boundary/clamping behaviour of the
temporal pipeline: frames 0..23 must all produce finite output with no NaN
(regression: boundary frames intermittently produced NaN before the atomics
were made visible to the aggregation kernel).

Run from the repository root:  tools/test.sh tests/test_bm3d.py -q
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_FRAMES,
    CLIP_PATH,
    COMPARE_PRELUDE,
    F16_STEP,
    ReferenceUnavailable,
    assert_all_frames_finite,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    check_all_frames_finite,
    eval_parallel,
    frame_to_ndarray,
    plane_to_ndarray,
    run_compare_subprocess,
    skip_or_fail_reference,
    cpu_node,
    source_clip,
)


def BM3D(*args, **kwargs):
    """BM3D as a clip the test can read pixels from (see conftest.cpu_node)."""
    return cpu_node(vs.core.vsfeel.BM3D(*args, **kwargs))


pytestmark = pytest.mark.usefixtures("clip_grays")

SIGMA = 0.7
BM_RANGE = 16
PS_RANGE = 7
BLOCK_STEP = 4


def _run(clip, radius=2, **kwargs):
    return BM3D(
        clip,
        sigma=SIGMA,
        radius=radius,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
        **kwargs,
    )


def _run_with(clip, **kwargs):
    """`_run` with a per-test override of any baseline parameter."""
    params = dict(
        sigma=SIGMA,
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
    )
    params.update(kwargs)
    return BM3D(clip, **params)


def test_bm3d_legacy_bm3dv2_alias(clip_grays):
    """``BM3Dv2`` stays registered as the same filter as ``BM3D``.

    ``extractor_exp=8`` makes the aggregation order-independent, so the two
    entry points must agree bit-exactly, not just approximately.
    """
    assert hasattr(vs.core.vsfeel, "BM3Dv2")
    assert vs.core.vsfeel.BM3Dv2.__signature__ == vs.core.vsfeel.BM3D.__signature__
    kwargs = {"sigma": SIGMA, "radius": 2, "extractor_exp": 8}
    legacy = cpu_node(vs.core.vsfeel.BM3Dv2(clip_grays, **kwargs))
    current = cpu_node(vs.core.vsfeel.BM3D(clip_grays, **kwargs))
    for n in (0, 5):
        a = frame_to_ndarray(legacy.get_frame(n))
        b = frame_to_ndarray(current.get_frame(n))
        assert np.array_equal(a, b), f"alias diverged at frame {n}"


def test_bm3d_v2_errors_use_the_invoked_name(clip_grays):
    """The alias reports BM3Dv2, like EEDI3H reports EEDI3H."""
    with pytest.raises(vs.Error, match=r"BM3Dv2: .*extractor_exp"):
        vs.core.vsfeel.BM3Dv2(clip_grays, sigma=[0.0], extractor_exp=999)


def test_positional_extractor_exp_is_the_documented_slot(clip_grays):
    """clip, ref, sigma, ..., chroma, extractor_exp, as documented.

    An undocumented argument used to sit between chroma and extractor_exp, so a
    documented positional call silently bound the wrong argument.
    """
    args = [clip_grays, None, [0.0], 8, 9, 0, 2, 4, 0.0, 0, 999]
    with pytest.raises(vs.Error, match="extractor_exp"):
        vs.core.vsfeel.BM3D(*args)


def test_bm3d_parallel_load_matches_serial(clip_grays):
    """Parallel request load must produce the same pixel
    values as the serial path.

    This is the request pattern that exposed stale descriptor bindings, fence
    misuse and command pool reuse violations under load on strict drivers
    (black or garbage output only when frames are processed concurrently).
    """
    par = eval_parallel(_run, clip_grays, radius=2)
    ref = _run(clip_grays, radius=2)
    for n in range(clip_grays.num_frames):
        d = par[n] - frame_to_ndarray(ref.get_frame(n))
        assert np.abs(d).max() < 1e-5, f"parallel/serial mismatch at frame {n}"


def test_bm3d_wide_radius_parallel_load_matches_serial(clip_grays):
    """The widest window must survive the deep pipeline like the narrow ones.

    At radius 16 one output frame spans 33 estimate slots and 65 source
    frames, i.e. the instance's whole cache working set at once; a parallel
    request load is what exercises that ring under contention.
    """
    par = eval_parallel(_run, clip_grays, radius=16)
    ref = _run(clip_grays, radius=16)
    for n in range(clip_grays.num_frames):
        d = par[n] - frame_to_ndarray(ref.get_frame(n))
        assert np.abs(d).max() < 1e-5, f"parallel/serial mismatch at frame {n}"


def test_bm3d_parallel_load_deterministic(clip_grays):
    """Two parallel runs must produce identical output.

    A fence attached to two in-flight submissions makes frame results depend
    on the completion order of the streams, which only shows up when many
    frames are in flight at once.
    """
    a = eval_parallel(_run, clip_grays, radius=2)
    b = eval_parallel(_run, clip_grays, radius=2)
    for n in range(clip_grays.num_frames):
        d = a[n] - b[n]
        assert np.abs(d).max() < 1e-5, f"nondeterministic output at frame {n}"


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 4, 16])
def test_bm3d_no_nan_all_frames(clip_grays, radius):
    """Output must be finite on every frame (incl. boundaries) for each radius.

    A brand new filter instance is created per parametrized test.
    """
    check_all_frames_finite(_run, clip_grays, radius=radius)


def test_bm3d_deterministic(clip_grays):
    a = _run(clip_grays, radius=2)
    b = _run(clip_grays, radius=2)
    for n in (0, 11, 23):
        d = frame_to_ndarray(a.get_frame(n)) - frame_to_ndarray(b.get_frame(n))
        # BM3D's aggregation uses float atomics, so two runs differ only by
        # atomic-order rounding (~2e-8 measured); the 1e-5 bound is the
        # established self-consistency bound.
        assert np.abs(d).max() < 1e-5, f"nondeterministic output at frame {n}"


def test_bm3d_staged_output_matches_the_direct_path(clip_grays, monkeypatch):
    """The aggregation's output staging is a byte copy, so only atomics may move.

    Covers the non-rgb private-buffer path the opt-in selects.
    """
    monkeypatch.setenv("VSFEEL_BM3D_OSTAGE", "0")
    direct = _run(clip_grays, radius=2)
    monkeypatch.setenv("VSFEEL_BM3D_OSTAGE", "1")
    staged = _run(clip_grays, radius=2)
    monkeypatch.delenv("VSFEEL_BM3D_OSTAGE", raising=False)
    for n in (0, 11, 23):
        d = frame_to_ndarray(direct.get_frame(n)) - frame_to_ndarray(staged.get_frame(n))
        assert np.abs(d).max() < 1e-5, f"staged output moved at frame {n}"


def test_bm3d_cas_fallback_matches_hardware_atomics(clip_grays, monkeypatch):
    """The CAS arm a device without float32 add atomics gets must match.

    `VSFEEL_BM3D_CAS=1` forces the `-DNO_FLOAT_ATOMICS` kernel the host selects
    when the device has no `shaderBufferFloat32AtomicAdd`; the two arms add in
    a different order, so this is also what bounds that order's effect.
    """
    monkeypatch.delenv("VSFEEL_BM3D_CAS", raising=False)
    hardware = _run(clip_grays, radius=2)
    monkeypatch.setenv("VSFEEL_BM3D_CAS", "1")
    cas = _run(clip_grays, radius=2)
    for n in (0, 11, 23):
        a = frame_to_ndarray(hardware.get_frame(n))
        b = frame_to_ndarray(cas.get_frame(n))
        assert np.isfinite(b).all(), f"non-finite CAS output at frame {n}"
        # same accumulation-order floor as the nondeterminism test above:
        # the arm against itself measures 2.4e-7..3.6e-7 on real content, and
        # cross-arm is 3.0e-7 (frames 0/11/23, |max| ~ 1)
        assert np.abs(a - b).max() < 1e-5, f"CAS vs hardware atomics at frame {n}"


def test_bm3d_cas_fallback_holds_at_small_block_step(clip_grays, monkeypatch):
    """The CAS arm must stay exact where contention is highest.

    One res element receives up to
    `8 * (2*radius + 1) * (ceil((2*bm_range + 8)/block_step) + 1)^2` adds:
    every matched patch of every reference block whose window reaches it,
    from each of the window's `2*radius+1` temporal centres. block_step=1 is
    the worst case (13448 spatial-only retries at bm_range=16), and a bound
    without the temporal factor silently drops addends once a temporal window
    supplies more than that. Pin a narrow radius and the widest one against
    the hardware-atomic arm; the comparison floor is float add order alone.
    """

    def compare(radius, frames):
        def small_step(clip):
            return BM3D(
                clip,
                sigma=SIGMA,
                radius=radius,
                bm_range=BM_RANGE,
                ps_range=PS_RANGE,
                block_step=1,
            )

        monkeypatch.setenv("VSFEEL_BM3D_CAS", "1")
        cas = small_step(clip_grays)
        monkeypatch.delenv("VSFEEL_BM3D_CAS", raising=False)
        hardware = small_step(clip_grays)
        # Both arms add the same set of addends in a scheduler-dependent order,
        # so the comparison floor is the arms' own spread, not exactness
        # (measured 4.2e-7..5.4e-7 at |max| ~ 1). A dropped addend moves an
        # element by a whole fraction of an addend, so 1e-5 of full scale
        # separates the two at both radii; scale, since the arms' own noise
        # was 7e-9 on the old near-black clip.
        for n in frames:
            a = frame_to_ndarray(hardware.get_frame(n))
            b = frame_to_ndarray(cas.get_frame(n))
            assert np.isfinite(b).all(), f"non-finite CAS output at frame {n}"
            scale = max(1.0, float(np.abs(a).max()))
            worst = float(np.abs(a - b).max()) / scale
            assert worst < 1e-5, (
                f"CAS lost an addend at radius={radius}, block_step=1, "
                f"frame {n}: {worst:g} of full scale"
            )

    compare(2, (0, 11))
    compare(16, (0, 1, 11))


def test_bm3d_cas_bound_rejects_oversized_search_range(clip_grays):
    """A CAS retry bound past 2^32 is rejected at creation, not wrapped.

    At block_step=1 the exact temporal bound is
    `8*(2*radius+1)*(ceil((2*bm_range+8)/block_step)+1)^2`: bm_range=8192,
    radius=16 gives 7.1e10 (> UINT32_MAX) and must fail, while bm_range=9,
    radius=16 gives 192456 (< UINT32_MAX) and still creates. The bound is a
    32-bit loop counter on the CAS arm, so wrapping it would make the loop
    give up early and lose addends.
    """
    with pytest.raises(vs.Error, match="CAS retry bound"):
        vs.core.vsfeel.BM3D(
            clip_grays,
            sigma=SIGMA,
            radius=16,
            bm_range=8192,
            ps_range=PS_RANGE,
            block_step=1,
        )
    # The default-sized search window at the same radius still creates.
    assert (
        vs.core.vsfeel.BM3D(
            clip_grays,
            sigma=SIGMA,
            radius=16,
            bm_range=9,
            ps_range=PS_RANGE,
            block_step=1,
        )
        is not None
    )


@pytest.mark.parametrize(
    "split,width,height,final,in_place",
    [
        ("1", 250, 66, False, 1),
        ("1", 250, 66, True, 1),
        ("1", 8, 8, False, 0),
        ("0", 250, 66, False, 1),
        ("0", 250, 66, True, 1),
        ("0", 8, 8, False, 0),
    ],
)
def test_bm3d_in_place_source_matches_the_copy(
    clip_grays, capfd, monkeypatch, split, width, height, final, in_place
):
    """Radius 0 reads a float plane where it is instead of copying it first.

    An input plane has no rows behind its last one, unlike the copy, and either
    kernel has to copy one that is smaller than its matcher's tile anyway.
    Beside a temporal chroma plane a radius 0 luma still goes through the ring.
    """
    clip = clip_grays.std.CropAbs(width=width, height=height)
    yuv = vs.core.std.ShufflePlanes([clip] * 3, [0, 0, 0], vs.YUV)
    monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", split)
    monkeypatch.setenv("VSFEEL_BM3D_VRAM", "1")
    copied = _run(yuv, radius=[0, 1, 1], **(dict(ref=yuv.std.BoxBlur()) if final else {}))
    capfd.readouterr()
    alone = _run(clip, radius=0, **(dict(ref=clip.std.BoxBlur()) if final else {}))
    assert f"in_place={in_place} " in capfd.readouterr().err
    for n in (0, 23):
        a = plane_to_ndarray(copied.get_frame(n), 0, np.float32)
        b = frame_to_ndarray(alone.get_frame(n))
        assert np.abs(a - b).max() < 1e-5, f"in-place source at frame {n}"


def test_bm3d_disjoint_first_estimates_keep_slice_witnesses(clip_grays):
    """Concurrent opposite-end windows must not clear each other's tags."""
    import threading

    clip = clip_grays.std.CropAbs(width=64, height=64)
    kwargs = dict(sigma=SIGMA, radius=2, bm_range=2, ps_range=1, block_step=4)
    reference = BM3D(clip, **kwargs)
    expected = {n: frame_to_ndarray(reference.get_frame(n)) for n in (0, 23)}

    for _ in range(3):
        out = BM3D(clip, **kwargs)
        gate = threading.Barrier(2)
        got, errors = {}, []

        def worker(n):
            try:
                gate.wait()
                got[n] = frame_to_ndarray(out.get_frame(n))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in (0, 23)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, f"concurrent first estimates failed: {errors}"
        for n in (0, 23):
            assert np.abs(got[n] - expected[n]).max() < 1e-5, (
                f"first-use tag clear corrupted frame {n}"
            )


def test_bm3d_radius0_concurrent_first_use_and_fallback(clip_grays, monkeypatch):
    """Concurrent first requests must preserve private tags and fallback input."""
    monkeypatch.setenv("VSFEEL_BM3D_NOESTIMATE", "1")
    actual = eval_parallel(_run, clip_grays, radius=0)
    for n in range(clip_grays.num_frames):
        expected = frame_to_ndarray(clip_grays.get_frame(n))
        assert np.array_equal(actual[n], expected), (
            f"radius-zero fallback read the wrong source slot at frame {n}"
        )


# ---------------------------------------------------------------------------
# Error-path cache handoff and the radius-0 trace
# ---------------------------------------------------------------------------

# Both scripts run the plugin in a subprocess (the trace the filter prints goes
# to stderr, and the error-path test must not hang the suite) and reuse
# conftest's stride-aware readers.
_SUBPROCESS_PRELUDE = r"""
import json
import sys
sys.path.insert(0, sys.argv[1])
from conftest import CLIP_PATH, frame_to_ndarray
import numpy as np
import vapoursynth as vs
from vapoursynth import core


def source():
    if hasattr(core, "bs"):
        return core.bs.VideoSource(CLIP_PATH)
    return core.ffms2.Source(CLIP_PATH)


def grays():
    return core.fmtc.bitdepth(core.std.ShufflePlanes(source(), 0, vs.GRAY),
                              bits=32, fulls=True, fulld=True)
"""

_TRACE_SCRIPT = (
    _SUBPROCESS_PRELUDE
    + r"""
node = core.vsfeel.BM3D(grays(), sigma=0.7, radius=int(sys.argv[2]),
                          bm_range=16, ps_range=7, block_step=4)
for n in range(4):
    node.get_frame(n)
print("TRACE OK")
"""
)

_FAULT_SCRIPT = (
    _SUBPROCESS_PRELUDE
    + r"""
import os

R, FAULT, BROKEN = 2, 5, 20
clip = grays()[:32]


def explode(n, f):
    if n == BROKEN:
        raise RuntimeError("broken source frame")
    return f


def build(src):
    return core.std.GPUDownload(clip=core.vsfeel.BM3D(
        src, sigma=0.7, radius=R, bm_range=9, ps_range=4, block_step=8))


oracle = build(clip)
want = [frame_to_ndarray(oracle.get_frame(n)) for n in range(len(clip))]


def play(node, frames, depth):
    print(f"== {depth}", file=sys.stderr, flush=True)
    failed, worst, queue = [], 0.0, []
    for n in [*frames, *[None] * depth]:
        if n is not None:
            queue.append((n, node.get_frame_async(n)))
        if queue and (n is None or len(queue) >= depth):
            m, future = queue.pop(0)
            try:
                diff = np.abs(frame_to_ndarray(future.result()) - want[m]).max()
                worst = float(np.maximum(worst, diff))  # keeps a NaN
            except vs.Error:
                failed.append(m)
    return {"failed": failed, "worst": worst}


report = {}
broken = core.std.ModifyFrame(clip, clip, explode)
report["broken"] = play(build(broken), range(32), 1)
node = build(broken)
report["broken_queued"] = first = play(node, range(32), 8)
others = [n for n in first["failed"] if abs(n - BROKEN) > 2 * R]
report["broken_again"] = play(node, others, 1)
# Stops at the last frame before the window, with the cursor still there.
node = build(broken)
play(node, range(16), 16)
report["broken_retry"] = play(node, [15], 1)
# A far frame, computed on its own, between frames that follow each other.
report["seek"] = play(build(clip), [*range(5), 31, *range(5, 12)], 16)

os.environ["VSFEEL_BM3D_FAULT"] = str(FAULT)
report["fault"] = play(build(clip), range(12), 1)
report["fault_queued"] = play(build(clip), range(12), 8)
del os.environ["VSFEEL_BM3D_FAULT"]

# Asked for one at a time, but nobody waits for the result: the GPU falls behind.
sources = core.std.GPUUpload(clip=clip[:16])
kept = [sources.get_frame(n) for n in range(16)]
node = core.vsfeel.BM3D(sources, sigma=0.7, radius=R, bm_range=16, ps_range=7, block_step=4)
print("== unread", file=sys.stderr, flush=True)
kept += [node.get_frame(n) for n in range(10)]
print("RESULT " + json.dumps(report))
"""
)


def _result_payload(stdout):
    payload = None
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            payload = json.loads(line[len("RESULT ") :])
    assert payload is not None, stdout[-2000:]
    return payload


def _run_subprocess_script(script, *argv, env=None):
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    run_env = {**os.environ, "MANGOHUD": "0", **(env or {})}
    return subprocess.run(
        [sys.executable, "-c", script, tests_dir, *map(str, argv)],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )


def test_bm3d_radius0_trace_prints_no_false_invariant():
    """A radius-0 trace must not claim the window tables hold frame -1.

    Radius 0 returns before the window-cache phase, so `res_frame`/`res_ready`
    keep their creation values; the invariant block used to print "holds frame
    -1" and "NOT READY" for every radius-0 frame, and read those tables without
    the cache lock the acquire/publish/wait path takes.
    """
    proc = _run_subprocess_script(_TRACE_SCRIPT, 0, env={"VSFEEL_BM3D_TRACE": "1"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "TRACE OK" in proc.stdout, proc.stdout[-2000:]
    assert "NOT READY" not in proc.stderr, proc.stderr[-2000:]
    assert "holds frame -1" not in proc.stderr, proc.stderr[-2000:]
    # The trace really ran (otherwise the two absences above are vacuous).
    assert "submitted" in proc.stderr, proc.stderr[-2000:]


@pytest.mark.parametrize("split", ["0", "1"], ids=["fused", "split"])
def test_bm3d_failed_frame_fails_alone(split):
    """One failed frame must not take later frames with it, or corrupt them.

    `VSFEEL_BM3D_FAULT` abandons a recording after the cursor advanced over its
    copies and scatters; a later frame that trusted those slots would differ
    from the oracle. A broken source frame fails the frames whose window holds
    it. Requests already queued behind those may fail with it once, because they
    asked for the sources of the frames ahead of them, but not when asked again.
    The split also matches the next centre early, from one source frame more:
    while requests queue or the GPU is behind, never for frames read one at a time.
    """
    env = {"VSFEEL_BM3D_SPLIT_KERNEL": split, "VSFEEL_BM3D_TRACE": "1"}
    proc = _run_subprocess_script(_FAULT_SCRIPT, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    payload = _result_payload(proc.stdout)
    window = list(range(16, 25))
    assert payload["broken"]["failed"] == window, payload
    assert set(window) <= set(payload["broken_queued"]["failed"]), payload
    for run in ("broken_again", "broken_retry", "seek"):
        assert payload[run]["failed"] == [], payload
    assert payload["fault"]["failed"] == [5], payload
    # A later request may finish frame 5 before its own recording can fail.
    assert set(payload["fault_queued"]["failed"]) <= {5}, payload
    assert all(run["worst"] < 1e-5 for run in payload.values()), payload
    # The last centre of a frame's window is n + 2: matched ahead of the one behind
    # it, the request had asked for that one's last source, frame n + 5.
    extra = {"1": 0, "8": 0, "16": 0, "unread": 0}
    for run in proc.stderr.split("== ")[1:]:
        for n, centre in re.findall(r"n=(\d+) centre=(\d+) ahead=1", run):
            extra[run.split()[0]] += int(centre) == int(n) + 2 and int(n) + 5 < 32
    assert extra["1"] == 0, extra
    assert (extra["8"] > 0) == (split == "1"), extra
    # A fast GPU may never be behind the frames nobody waits for.
    assert split == "1" or extra["unread"] == 0, extra


_OUT_OF_ORDER_SCRIPT = (
    _SUBPROCESS_PRELUDE
    + r"""
import threading

core.num_threads = 4
clip = grays()[:64]
asked, gate = threading.Event(), threading.Event()


def hold(n, f):
    asked.set()
    gate.wait(60)
    return f


# One source frame is held back: the last one frame 40 asks for, which is one
# more with the split kernel. Frame 43 needs it too, so both become ready when it
# arrives and 43, which was requested first, runs first.
HELD = int(sys.argv[2])
held = core.std.ModifyFrame(clip, clip, hold)
raw = core.vsfeel.BM3D(clip[:HELD] + held[HELD] + clip[HELD + 1:], sigma=0.7, radius=1)
node = core.std.GPUDownload(clip=raw)
node.get_frame(0)
late = node.get_frame_async(43)
assert asked.wait(60)
# Moves the cursor to frame 40 after 43 was given its source range.
for n in (38, 39):
    node.get_frame(n)
waiting = node.get_frame_async(40)
# A second request for frame 43 gets a wider range, which the first one must
# not mistake for its own. Frame 5 is only there to let it arrive.
again = raw.get_frame_async(43)
node.get_frame(5)
gate.set()
got = {43: late.result(), 40: waiting.result(), 60: node.get_frame(60)}
again.result()
oracle = core.std.GPUDownload(clip=core.vsfeel.BM3D(clip, sigma=0.7, radius=1))
print("RESULT " + json.dumps(max(
    float(np.abs(frame_to_ndarray(f) - frame_to_ndarray(oracle.get_frame(n))).max())
    for n, f in got.items()
)))
"""
)


@pytest.mark.parametrize("split,held", [("0", 42), ("1", 43)], ids=["fused", "split"])
def test_bm3d_overtaking_request_does_not_fail_the_node(split, held):
    """A request that runs before an older one must only fetch what it asked for.

    Frame 43 was requested while the cursor was far away, so it asked for its
    own window alone. Finishing the waiting frame 40 on the way needs source
    frame 40, which it never requested; that failed the node for good.
    """
    env = {"VSFEEL_BM3D_SPLIT_KERNEL": split}
    proc = _run_subprocess_script(_OUT_OF_ORDER_SCRIPT, held, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    worst = _result_payload(proc.stdout)
    assert worst < 1e-5, f"out-of-order mismatch: {worst}"


def test_bm3d_nosearch_matches_search_on_constant_clip(monkeypatch):
    """The no-search arm must initialise the shared match tables, or the
    aggregation indexes stale LDS.

    Before the fix a constant clip came out 99.5% NaN; it now matches the
    searched run to one ulp.
    """
    clip = vs.core.std.BlankClip(width=64, height=64, format=vs.GRAYS, length=3, color=0.5)
    monkeypatch.delenv("VSFEEL_BM3D_NOSEARCH", raising=False)
    search = _run(clip, radius=2)
    monkeypatch.setenv("VSFEEL_BM3D_NOSEARCH", "1")
    nosearch = _run(clip, radius=2)
    for n in range(3):
        a = frame_to_ndarray(search.get_frame(n))
        b = frame_to_ndarray(nosearch.get_frame(n))
        assert np.isfinite(b).all(), f"non-finite no-search output at frame {n}"
        # measured 2.98e-8 (one ulp) between the two arms on this input
        assert np.abs(a - b).max() < 1e-6, f"no-search vs search at frame {n}"
        assert np.abs(b - 0.5).max() < 1e-6, f"no-search left the constant at frame {n}"


def test_bm3d_rejects_gray8(clip_gray8):
    with pytest.raises(vs.Error):
        _run(clip_gray8)


def test_bm3d_rejects_radius17(clip_grays):
    """Radius > 16 is unsupported and must be rejected up front."""
    with pytest.raises(vs.Error):
        _run(clip_grays, radius=17)


@pytest.mark.parametrize("radius", [[-1], [0, 17], [0, -1, 2]])
def test_bm3d_rejects_bad_per_plane_radius(clip_grays, radius):
    """Every list entry is validated, even on a clip with fewer planes."""
    with pytest.raises(vs.Error, match="radius"):
        _run(clip_grays, radius=radius)


@pytest.mark.parametrize("radius", [15, 16])
def test_bm3d_accepts_reference_radius_cap(clip_grays, radius):
    """The radius cap must match the references' (vszipcl 16, bm3dvk 15).

    Windows this wide are the end-to-end case for the aggregation's derived
    per-slice table, which replaced the push-constant one.
    """
    out = _run(clip_grays, radius=radius)
    for n in (0, 23):
        a = frame_to_ndarray(out.get_frame(n))
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"


def test_bm3d_rejects_bad_ref_format(clip_grays):
    """A \"ref\" with a different format/size must be rejected up front."""
    bad = clip_grays.std.AddBorders(right=1)
    with pytest.raises(vs.Error):
        _run(clip_grays, ref=bad)


def test_bm3d_ref_final_pass(clip_grays):
    """A basic estimate passed as \"ref\" drives the final (Wiener) pass.

    The final output must be finite on every frame, deterministic between two
    sequential instances, and differ from the basic estimate
    (the Wiener refinement changes the pixels rather than copying them).
    """
    basic = _run(clip_grays, radius=2)
    a = _run(clip_grays, radius=2, ref=basic)
    b = _run(clip_grays, radius=2, ref=basic)
    for n in (0, 11, 23):
        fa = frame_to_ndarray(a.get_frame(n))
        fb = frame_to_ndarray(b.get_frame(n))
        fb_ = frame_to_ndarray(basic.get_frame(n))
        assert np.isfinite(fa).all(), f"non-finite final output at frame {n}"
        assert np.abs(fa - fb).max() < 1e-5, f"nondeterministic final pass at frame {n}"
        assert np.abs(fa - fb_).max() > 1e-4, f"final pass did not refine frame {n}"


# ---------------------------------------------------------------------------
# Input validation (creation time, before GPU resources are allocated)
# ---------------------------------------------------------------------------


def _blank(w, h):
    return vs.core.std.BlankClip(width=w, height=h, format=vs.GRAYS, length=3)


@pytest.mark.parametrize("w,h", [(1, 1), (4, 4), (7, 8), (8, 7)])
def test_bm3d_rejects_dimensions_below_block(w, h):
    """Dimensions smaller than the 8x8 block must be rejected at creation.

    Before the fix a 4x4 clip was accepted and dispatched negative block
    coordinates into the patch loads.
    """
    with pytest.raises(vs.Error):
        BM3D(
            _blank(w, h),
            sigma=SIGMA,
            radius=2,
            bm_range=BM_RANGE,
            ps_range=PS_RANGE,
            block_step=BLOCK_STEP,
        )


def test_bm3d_accepts_exactly_8x8():
    """An 8x8 clip is the smallest supported geometry and must run."""
    out = BM3D(
        _blank(8, 8),
        sigma=SIGMA,
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
    )
    a = frame_to_ndarray(out.get_frame(0))
    assert a.shape == (8, 8)
    assert np.isfinite(a).all()


def test_bm3d_rejects_oversized_ring():
    """A working buffer past the device's storage range is rejected at creation.

    The accumulator ring is one window of 2r+1 frame slots, so the 8K radius-4
    stack that used to overflow 2^31 floats now fits; at radius 16 the 35-slot
    source ring is what the range check catches first.
    """
    with pytest.raises(vs.Error, match="maxStorageBufferRange"):
        BM3D(
            _blank(7680, 4320),
            sigma=SIGMA,
            radius=16,
            bm_range=BM_RANGE,
            ps_range=PS_RANGE,
            block_step=BLOCK_STEP,
        )


def test_bm3d_rejects_oversized_split_handoff(monkeypatch):
    """The split's handoff is one flat array indexed with 32-bit words.

    A 16384x16384 plane at block_step 1 needs 4.56e9 words (one count plus 16
    members per reference block). The word count used to be narrowed to
    uint32, so the allocation could truncate and the matcher write past it;
    the check runs before the probe frame, so the clip is never allocated.
    """
    monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", "1")
    src = vs.core.std.BlankClip(width=16384, height=16384, format=vs.GRAY16, length=3)
    with pytest.raises(vs.Error, match="split match handoff"):
        BM3D(src, sigma=SIGMA, radius=0, block_step=1)


def _jumping(clip):
    """The clip with a jump and another brightness in every frame, so that little matches."""
    return vs.core.std.Splice(
        [
            clip[n]
            .std.CropAbs(clip.width - 64, clip.height - 64, 14 * n % 64, 22 * n % 64)
            .std.Expr([f"x {n % 3 * 1500} +", ""])
            for n in range(clip.num_frames)
        ]
    )


@pytest.mark.parametrize(
    "radius,bm_range,ps_range,jumping",
    [
        (0, BM_RANGE, PS_RANGE, False),
        (2, BM_RANGE, PS_RANGE, False),
        (2, BM_RANGE, PS_RANGE, True),
        (2, 127, 32, False),
    ],
    ids=["spatial", "temporal", "motion", "widest"],
)
def test_bm3d_split_kernel_matches_fused(
    clip_yuv420p16, monkeypatch, radius, bm_range, ps_range, jumping
):
    """The split's handoff must not race across the three YUV groups.

    YUV420 gives one entry per processed plane, and one entry's matcher runs
    beside another's filter; this compares every plane against the fused path.
    The widest ranges are the last ones a place in the fused kernel's lists has
    bits for. With motion many of its blocks need the step that measures what the
    lists left out. Only this test sees a bound there that rules out too much: a
    traced run, as in test_bm3d_matcher.py, does without the one from the means. It
    can't see one that rules out too little, which only takes longer.
    """
    clip = _jumping(clip_yuv420p16) if jumping else clip_yuv420p16
    kwargs = dict(
        sigma=SIGMA, radius=radius, bm_range=bm_range, ps_range=ps_range, block_step=BLOCK_STEP
    )
    monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", "0")
    fused = BM3D(clip, **kwargs)
    monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", "1")
    split = BM3D(clip, **kwargs)
    for n in (0, 5, 23):
        a = fused.get_frame(n)
        b = split.get_frame(n)
        for p in range(3):
            da = plane_to_ndarray(a, p, np.uint16).astype(np.float64)
            db = plane_to_ndarray(b, p, np.uint16).astype(np.float64)
            assert np.abs(da - db).max() <= 1.0, f"split/fused mismatch n={n} p={p} radius={radius}"


def test_bm3d_split_shares_one_handoff_when_the_budget_is_tight(clip_yuv420p16, capfd, monkeypatch):
    """Matching ahead takes two handoffs per plane; without room for them it is
    left out, and a clip that fitted before still runs. Radius 0 takes one per
    plane, unless a small block step makes them large."""
    monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", "1")
    monkeypatch.setenv("VSFEEL_BM3D_VRAM", "1")

    def build(radius=1, step=4):
        node = BM3D(
            clip_yuv420p16, sigma=SIGMA, radius=radius, bm_range=9, ps_range=4, block_step=step
        )
        sizes = re.search(r"handoff=([\d.]+) MiB .*total=([\d.]+) MiB", capfd.readouterr().err)
        return node, *map(float, sizes.groups())

    ahead, two_each, total = build()
    # Three quarters of a luma handoff short of what the first one got.
    monkeypatch.setenv("VSFEEL_LIMIT_VRAM_BUDGET", str(int((total - two_each / 4) * 4 * 2**20)))
    tight, one, _ = build()
    assert one < two_each / 2, (one, two_each)
    assert build(radius=0)[1] == pytest.approx(two_each / 2, abs=0.1)
    assert build(radius=0, step=2)[1] == pytest.approx(4 * one, rel=0.1)
    for n in (0, 5, 23):
        for p in range(3):
            a, b = (
                plane_to_ndarray(c.get_frame(n), p, np.uint16).astype(int) for c in (ahead, tight)
            )
            assert np.abs(a - b).max() <= 1, f"n={n} p={p}"


def test_bm3d_accepts_radius4_within_addressing_limit():
    """The guard must not reject radius 4 when the stack stays addressable."""
    out = BM3D(
        _blank(8, 8),
        sigma=SIGMA,
        radius=4,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
    )
    assert out.num_frames == 3


def test_bm3d_rejects_temporal_rings_over_the_vram_budget(monkeypatch):
    """A temporal configuration that cannot fit the VRAM budget fails at creation.

    The rings are one fixed search window each and cannot shrink like the
    radius-0 depth, so the failure must name the size instead of surfacing as
    an allocator error on the first frame.
    """
    monkeypatch.setenv("VSFEEL_LIMIT_VRAM_BUDGET", str(64 << 20))
    with pytest.raises(vs.Error, match="temporal rings need"):
        BM3D(
            _blank(1024, 1024),
            sigma=SIGMA,
            radius=7,
            bm_range=BM_RANGE,
            ps_range=PS_RANGE,
            block_step=BLOCK_STEP,
        )


_VRAM_BANNER_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=640, height=360, format=vs.GRAYS, length=64)
core.vsfeel.BM3D(clip, sigma=0.7, radius=2, bm_range=16, ps_range=7, block_step=4)
"""


@pytest.mark.parametrize("budget_mib", [None, 192], ids=["default", "small"])
def test_bm3d_vram_banner_reports_budget_and_lazy_scratch(budget_mib):
    """Creation must name the budget, the emitted cap and the lazy source ring.

    The isolated source ring is the private duplicate of the source ring; it is
    no longer in the creation footprint, so the banner has to say it is not
    allocated yet, and a small allowance must lower the emitted cap below its
    count default.
    """
    env = {k: v for k, v in os.environ.items() if k != "VSFEEL_LIMIT_VRAM_BUDGET"}
    env.update({"MANGOHUD": "0", "VSFEEL_BM3D_VRAM": "1"})
    if budget_mib is not None:
        env["VSFEEL_LIMIT_VRAM_BUDGET"] = str(budget_mib << 20)
    proc = subprocess.run(
        [sys.executable, "-c", _VRAM_BANNER_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "iso_src=lazy" in proc.stderr, proc.stderr[-2000:]
    assert re.search(r"budget=\d+ MiB", proc.stderr), proc.stderr[-2000:]
    match = re.search(r"emitted_cap=(\d+)", proc.stderr)
    assert match, proc.stderr[-2000:]
    if budget_mib is None:
        assert int(match.group(1)) == 40, proc.stderr[-2000:]
    else:
        assert 0 < int(match.group(1)) < 40, proc.stderr[-2000:]


_MATRIX_BANNER_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
for width, height in ((640, 360), (1025, 577), (2049, 1537)):
    clip = core.std.BlankClip(width=width, height=height, format=vs.GRAYS,
                              length=1)
    core.vsfeel.BM3D(clip, sigma=0.7)
"""


def test_bm3d_matrix_banner_names_the_resolution_rule():
    """VSFEEL_DEBUG=1 must show the matrix the resolution rule selected.

    The threshold and sigma norms depend on it, so a stale choice would be
    invisible in the output; 640x360 is SD, 1025x577 crosses the HD threshold
    and 2049x1537 the UHD one.
    """
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _MATRIX_BANNER_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [line for line in proc.stderr.splitlines() if "color matrix:" in line]
    assert len(lines) == 3, proc.stderr[-2000:]
    assert "smpte170m" in lines[0] and "0.668555" in lines[0], lines[0]
    assert "bt709" in lines[1] and "0.749615" in lines[1], lines[1]
    assert "bt2020nc" in lines[2] and "0.729528" in lines[2], lines[2]


_POLICY_BANNER_SCRIPT = r"""
import json
import sys

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=320, height=180, format=vs.YUV444P16, length=1)
core.vsfeel.BM3D(clip, sigma=0.7, **json.loads(sys.argv[1]))
"""


def _policy_banner(env=None, **kwargs):
    """stderr of a BM3D creation run with the creation banner on."""
    run_env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _POLICY_BANNER_SCRIPT, json.dumps(kwargs)],
        capture_output=True,
        text=True,
        env=run_env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stderr


def test_bm3d_codegen_policy_comes_from_the_device_table():
    """src/core/vsfeel_devices.h picks the fused or the split kernel.

    It is the only place a measured default lives. The banner names the GPU
    group whose values were used, and the VSFEEL_LIMIT_* identity seam pins any
    group and compiler on one machine.
    """

    def _estimation(stderr):
        found = re.search(r"\[bm3d\] estimation: (.+) \(policy: ([^,]+), driver (\d+)\)", stderr)
        assert found, stderr[-2000:]
        return found.group(1), found.group(2)

    def _row(vendor, device, driver=None):
        env = {
            "VSFEEL_LIMIT_VENDOR_ID": str(vendor),
            "VSFEEL_LIMIT_DEVICE_ID": str(device),
        }
        if driver is not None:
            env["VSFEEL_LIMIT_DRIVER_ID"] = str(driver)
        return _policy_banner(env)

    # AMD on RADV is the 7900 XTX baseline: the fused kernel, where this machine's
    # GPU has the dot product it needs. Driver 3 is RADV.
    amd = _row(4098, 29772, 3)  # NAVI31, RX 7900 XTX
    kernel = "fused match/estimate" if "dot4x8=1" in amd else "match + filter split"
    assert _estimation(amd) == (kernel, "AMD RADV 7900 XTX baseline")

    # The same part on another AMD compiler (driver 1, proprietary) is
    # unmeasured, because the AMD values were measured on RADV.
    amd_prop = _row(4098, 29772, 1)
    assert _estimation(amd_prop) == ("match + filter split", "unmeasured")

    # Every NVIDIA part takes the split.
    nvidia = _row(4318, 0x2B85)
    assert _estimation(nvidia) == ("match + filter split", "NVIDIA")

    # The unforced default is whatever this box identifies as; the banner must
    # name a real group either way.
    default = _policy_banner()
    source = _estimation(default)[1]
    assert source in (
        "unmeasured",
        "AMD RADV 7900 XTX baseline",
        "NVIDIA",
    )

    # The choice can still be forced, and the banner names the knob as the
    # source rather than the GPU group.
    forced = _policy_banner({"VSFEEL_BM3D_SPLIT_KERNEL": "0"})
    assert _estimation(forced) == ("fused match/estimate", "VSFEEL_BM3D_SPLIT_KERNEL")

    # Each plane is searched at its own radius, a joint entry at the widest one. The
    # fused kernel's lists end at windows of 256 origins.
    planes = dict(radius=[6, 2, 2], ps_range=[4, 24, 24])
    fits = _policy_banner({"VSFEEL_BM3D_SPLIT_KERNEL": "0"}, **planes)
    assert _estimation(fits)[0] == "fused match/estimate"
    for wide in (
        dict(radius=[2, 6, 2], ps_range=[4, 24, 24]),
        dict(radius=[2, 6, 2], ps_range=[24, 4, 4], chroma=True),
        dict(ps_num=3),
    ):
        split = _policy_banner({"VSFEEL_BM3D_SPLIT_KERNEL": "0"}, **wide)
        assert _estimation(split) == ("match + filter split", "search beyond the fused kernel")


def test_bm3d_rejects_an_unknown_matrix():
    """A matrix outside the reference enum must fail at creation, not fall back."""
    with pytest.raises(vs.Error, match="matrix"):
        vs.core.vsfeel.BM3D(
            vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True),
            sigma=0.7,
            matrix=3,
        )


def test_bm3d_preserves_gray_frame_props(clip_grays):
    """The grayscale path must keep the source frame's properties.

    ``_ColorRange`` is deprecated in VapourSynth R79 and is remapped by
    ``SetFrameProps``; the surviving equivalent key ``_Range`` is tagged
    instead. ``MyTag`` verifies arbitrary application metadata.
    """
    assert_preserves_frame_props(_run, clip_grays, radius=2)


def test_bm3d_chroma_planes_are_denoised(clip_grays):
    """A YUV clip is denoised on every plane, luma exactly as the Gray path.

    The references denoise each plane independently by default (per-plane
    geometry, parameters and sigma), so a plane left equal to the source is the
    old luma-only passthrough, not a denoised result.
    """
    yuv = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    assert yuv.format.color_family == vs.YUV

    out = _run(yuv, radius=2)
    ref = _run(clip_grays, radius=2)

    for n in (0, 11, 23):
        f = out.get_frame(n)
        # luma is denoised identically to the Gray path (atomic-order floor)
        d = frame_to_ndarray(f) - frame_to_ndarray(ref.get_frame(n))
        assert np.abs(d).max() < 1e-5, f"luma mismatch at frame {n}"
        # every plane moved away from the source
        s = yuv.get_frame(n)
        for plane in range(yuv.format.num_planes):
            a = plane_to_ndarray(f, plane)
            b = plane_to_ndarray(s, plane)
            assert np.isfinite(a).all(), f"non-finite plane {plane} at frame {n}"
            assert float(np.abs(a - b).max()) > 1e-4, (
                f"plane {plane} was left at the source value at frame {n}"
            )


@pytest.mark.parametrize("sigma", [[0.7, 0.0, 0.0], [0.0, 0.7, 0.0]])
def test_bm3d_unprocessed_plane_is_source_copy(sigma):
    """A plane whose sigma is below FLT_EPSILON is a bit-exact source copy,
    while the others are still denoised (the reference's PROC_MASK)."""
    yuv = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    out = BM3D(
        yuv, sigma=sigma, radius=2, bm_range=BM_RANGE, ps_range=PS_RANGE, block_step=BLOCK_STEP
    )
    for n in (0, 11, 23):
        f = out.get_frame(n)
        s = yuv.get_frame(n)
        for plane in range(yuv.format.num_planes):
            a = plane_to_ndarray(f, plane)
            b = plane_to_ndarray(s, plane)
            assert np.isfinite(a).all(), f"non-finite plane {plane} at frame {n}"
            if sigma[plane] == 0.0:
                assert np.array_equal(a, b), f"sigma=0 plane {plane} changed at frame {n}"
            else:
                assert float(np.abs(a - b).max()) > 1e-4, (
                    f"sigma={sigma[plane]} plane {plane} was not denoised at frame {n}"
                )


def test_bm3d_all_planes_below_epsilon_returns_source():
    """Every plane below FLT_EPSILON hands the source clip back unchanged.

    Both references' BM3Dv2 take this shortcut instead of building a filter, so
    the result is bit-exact. The core auto-uploads a CPU clip for the plugin's
    ``vnode:gpu`` argument, so the node it hands back is GPU resident like any
    other BM3D output.
    """
    yuv = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    out = vs.core.vsfeel.BM3D(yuv, sigma=[0.0], radius=2)
    assert out.gpu_resident, "BM3D output must stay GPU resident"
    node = cpu_node(out)
    for n in (0, 11, 23):
        a, b = node.get_frame(n), yuv.get_frame(n)
        for plane in range(yuv.format.num_planes):
            assert np.array_equal(plane_to_ndarray(a, plane), plane_to_ndarray(b, plane)), (
                f"plane {plane} changed at frame {n}"
            )


@pytest.mark.parametrize(
    "changed",
    [
        {"sigma": [0.7, 0.3, 0.7]},
        {"block_step": [4, 8, 4]},
        {"bm_range": [16, 4, 16]},
        {"ps_range": [7, 2, 7]},
        {"ps_num": [2, 5, 2]},
    ],
    ids=["sigma", "block_step", "bm_range", "ps_range", "ps_num"],
)
def test_bm3d_per_plane_parameters_are_honoured(changed):
    """Each per-plane knob is read for its own plane.

    Two runs that differ only in plane 1's value for one knob must differ on
    plane 1 and agree elsewhere; changing several knobs together let a single
    ignored knob pass.
    """
    yuv = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    base = dict(
        sigma=[0.7, 0.7, 0.7],
        radius=2,
        bm_range=[16, 16, 16],
        ps_range=[7, 7, 7],
        block_step=[4, 4, 4],
        ps_num=[2, 2, 2],
    )
    other = dict(base, **changed)
    a = BM3D(yuv, **base)
    b = BM3D(yuv, **other)
    for n in (0, 11, 23):
        for plane in range(3):
            d = float(
                np.abs(
                    plane_to_ndarray(a.get_frame(n), plane)
                    - plane_to_ndarray(b.get_frame(n), plane)
                ).max()
            )
            if plane == 1:
                assert d > 1e-4, f"plane 1's {changed} was ignored at frame {n}"
            else:
                assert d < 1e-5, f"plane {plane} changed with plane 1's {changed}"


def test_bm3d_per_plane_radius_matches_scalar_runs(clip_yuv420ps):
    """Each plane must equal a single-plane run at that plane's radius.

    The reference's radius is one value, so the oracle is the filter itself run
    one plane at a time: a plane's estimate depends only on its own pixels and
    window, which is what per-plane radius relies on. The oracle keeps the color
    clip and matrix, because a Gray run of a chroma plane would scale its sigma
    by the luma-row norm instead of that plane's own. The atomic-ordering floor
    (1e-5) is the only difference allowed between the two.
    """
    src = vs.core.std.Crop(clip_yuv420ps, left=64, top=48)
    cases = [
        ([SIGMA, SIGMA, SIGMA], [2, 0, 1]),
        ([SIGMA, SIGMA, SIGMA], [4, 0, 2]),
        ([SIGMA, SIGMA, SIGMA], [0, 3, 1]),
        ([SIGMA, SIGMA], [1, 2, 0]),
    ]
    # th_mse defaults to 400 + sigma[0]*80, and the single-plane oracle zeroes
    # the other planes' sigma, so pin the same threshold on both runs.
    th = 400.0 + SIGMA * 80.0
    for sigma, radius in cases:
        out = _run_with(src, sigma=sigma, radius=radius, th_mse=th)
        for p in range(3):
            s = sigma[min(p, len(sigma) - 1)]
            r = radius[min(p, len(radius) - 1)]
            only_sigma = [0.0, 0.0, 0.0]
            only_sigma[p] = s
            only_radius = [0, 0, 0]
            only_radius[p] = r
            ref = _run_with(src, sigma=only_sigma, radius=only_radius, th_mse=th)
            for n in (0, 11, 23):
                a = plane_to_ndarray(out.get_frame(n), p)
                b = plane_to_ndarray(ref.get_frame(n), p)
                worst = float(np.abs(a - b).max())
                assert worst < 1e-5, f"plane {p} (radius {r}) at frame {n}: {worst:.3e}"


def test_bm3d_per_plane_radius_repeats_missing_entries(clip_yuv420ps):
    """A short radius list repeats its last entry, like sigma."""
    src = vs.core.std.Crop(clip_yuv420ps, left=64, top=48)
    runs = [
        _run(src, radius=2),
        _run(src, radius=[2]),
        _run(src, radius=[2, 2, 2]),
    ]
    for n in (0, 11, 23):
        for p in range(3):
            base = plane_to_ndarray(runs[0].get_frame(n), p)
            for other in runs[1:]:
                d = float(np.abs(base - plane_to_ndarray(other.get_frame(n), p)).max())
                assert d < 1e-5, f"radius inheritance changed plane {p} at frame {n}"


def test_bm3d_per_plane_radius_ignores_unprocessed_plane(clip_yuv420ps):
    """An unprocessed plane's radius does not drive the shared window."""
    src = vs.core.std.Crop(clip_yuv420ps, left=64, top=48)
    narrow = _run_with(src, sigma=[SIGMA, 0.0, SIGMA], radius=[1, 0, 2])
    wide = _run_with(src, sigma=[SIGMA, 0.0, SIGMA], radius=[1, 16, 2])
    for n in (0, 11, 23):
        for p in (0, 2):
            d = float(
                np.abs(
                    plane_to_ndarray(narrow.get_frame(n), p)
                    - plane_to_ndarray(wide.get_frame(n), p)
                ).max()
            )
            assert d < 1e-5, f"unprocessed plane's radius changed plane {p}"


@pytest.mark.parametrize("split, bm_range", [(False, BM_RANGE), (True, 9)])
def test_bm3d_joint_radius_uses_widest_plane(clip_grays, monkeypatch, split, bm_range):
    """chroma=True shares one window, so it runs at the widest processed
    plane's radius instead of narrowing any plane's request. The split picks its
    matcher by that radius too."""
    if split:
        monkeypatch.setenv("VSFEEL_BM3D_SPLIT_KERNEL", "1")
    yuv444 = vs.core.resize.Bicubic(source_clip(), format=vs.YUV444PS)
    kw = dict(
        sigma=[SIGMA, SIGMA, SIGMA],
        bm_range=bm_range,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
        chroma=1,
    )
    per_plane = _run_with(yuv444, radius=[0, 2, 1], **kw)
    widest = _run_with(yuv444, radius=2, **kw)
    for n in (0, 11, 23):
        for p in range(3):
            d = float(
                np.abs(
                    plane_to_ndarray(per_plane.get_frame(n), p)
                    - plane_to_ndarray(widest.get_frame(n), p)
                ).max()
            )
            assert d < 1e-5, f"joint plane {p} ignored the widest radius"


def test_bm3d_chroma_requires_yuv444():
    """chroma=True is the reference's joint entry and needs 4:4:4 input."""
    yuv420 = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    with pytest.raises(vs.Error, match="YUV444"):
        vs.core.vsfeel.BM3D(yuv420, sigma=0.7, chroma=1)


def test_bm3d_joint_chroma_denoises_every_plane():
    """chroma=True packs the three 4:4:4 planes into one entry; a sigma-zero
    plane of that entry is skipped and comes from the source."""
    yuv444 = vs.core.resize.Bicubic(source_clip(), format=vs.YUV444PS)
    out = BM3D(
        yuv444,
        sigma=[0.7, 0.7, 0.7],
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
        chroma=1,
    )
    for n in (0, 11, 23):
        f, s = out.get_frame(n), yuv444.get_frame(n)
        for plane in range(3):
            a = plane_to_ndarray(f, plane)
            assert np.isfinite(a).all(), f"non-finite plane {plane} at frame {n}"
            assert float(np.abs(a - plane_to_ndarray(s, plane)).max()) > 1e-4, (
                f"joint plane {plane} was not denoised at frame {n}"
            )

    mixed = BM3D(
        yuv444,
        sigma=[0.7, 0.0, 0.7],
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
        chroma=1,
    )
    for n in (0, 11):
        f, s = mixed.get_frame(n), yuv444.get_frame(n)
        assert np.array_equal(plane_to_ndarray(f, 1), plane_to_ndarray(s, 1)), (
            f"joint sigma=0 plane 1 changed at frame {n}"
        )
        assert float(np.abs(plane_to_ndarray(f, 0) - plane_to_ndarray(s, 0)).max()) > 1e-4


def test_bm3d_joint_chroma_shares_luma_groups():
    """Joint mode is not the per-plane mode: its chroma planes are filtered
    with the groups block matching found on luma, so the two differ."""
    yuv444 = vs.core.resize.Bicubic(source_clip(), format=vs.YUV444PS)
    kw = dict(
        sigma=[0.7, 0.7, 0.7], radius=2, bm_range=BM_RANGE, ps_range=PS_RANGE, block_step=BLOCK_STEP
    )
    separate = BM3D(yuv444, **kw)
    joint = BM3D(yuv444, chroma=1, **kw)
    for n in (0, 11, 23):
        for plane in (1, 2):
            d = float(
                np.abs(
                    plane_to_ndarray(joint.get_frame(n), plane)
                    - plane_to_ndarray(separate.get_frame(n), plane)
                ).max()
            )
            assert d > 1e-4, f"plane {plane} is identical in joint and per-plane mode"
        d0 = float(
            np.abs(
                plane_to_ndarray(joint.get_frame(n), 0) - plane_to_ndarray(separate.get_frame(n), 0)
            ).max()
        )
        assert d0 < 1e-5, f"joint mode changed luma at frame {n}"


def test_bm3d_rgb_is_denoised():
    """RGB input runs all three planes in the reference's opponent space.

    The conversion is internal (bm3d_opp.comp), so the output is RGB again;
    the reference's Basic path does the same and is compared by
    test_bm3d_rgb_matches_reference.
    """
    rgb = vs.core.resize.Bicubic(source_clip(), format=vs.RGBS, matrix_in_s="709")
    out = BM3D(
        rgb, sigma=0.7, radius=2, bm_range=BM_RANGE, ps_range=PS_RANGE, block_step=BLOCK_STEP
    )
    for n in (0, 11, 23):
        f, s = out.get_frame(n), rgb.get_frame(n)
        for plane in range(3):
            a = plane_to_ndarray(f, plane)
            assert np.isfinite(a).all(), f"non-finite RGB plane {plane} at frame {n}"
            assert float(np.abs(a - plane_to_ndarray(s, plane)).max()) > 1e-4, (
                f"RGB plane {plane} was not denoised at frame {n}"
            )


def test_bm3d_rgb_matches_reference():
    """RGB pixels must match the reference's internal-OPP spatial path.

    bm3d_opp.comp reproduces the reference's OPP conversion, but vsfeel filters
    the three OPP planes in per-plane mode while the reference groups all three
    on luma's blocks. That grouping difference, not only tie order, is why the
    bound is 8e-3 (measured 0.0057), and why the mean is not checked.
    """
    payload = _reference_compare(
        dict(BASE_KWARGS, radius=0), stage="image", clip="rgbs", check_mean=False
    )
    assert payload["maxdiff"] < 8e-3, f"RGB vs the reference: {payload} (measured 0.0057)"


def test_bm3d_rejects_subsampled_plane_below_block():
    """A processed chroma plane smaller than the 8x8 block must be refused.

    The kernel clamps block origins to (dimension - 8), so an 8-row YUV420 clip
    (4-row chroma) would address before its plane's buffer.
    """
    yuv420 = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    small = vs.core.std.CropAbs(yuv420, width=640, height=8)
    with pytest.raises(vs.Error, match="8x8"):
        vs.core.vsfeel.BM3D(small, sigma=0.7, radius=1)
    # the same clip is fine when only luma is denoised
    ok = vs.core.vsfeel.BM3D(small, sigma=[0.7, 0.0], radius=1)
    assert ok.num_frames == small.num_frames


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma": [0.7, 0.7, 0.7]},
        {"sigma": [0.7], "chroma": 1},
    ],
)
def test_bm3d_accepts_yuv444(kwargs):
    """The per-plane and joint entry points both accept 4:4:4 input."""
    yuv444 = vs.core.resize.Bicubic(source_clip(), format=vs.YUV444PS)
    out = BM3D(yuv444, radius=1, bm_range=2, ps_range=1, block_step=4, **kwargs)
    for n in (0, 5):
        for plane in range(3):
            assert np.isfinite(plane_to_ndarray(out.get_frame(n), plane)).all()


@pytest.mark.parametrize("sigma", [0.0, 1e-9])
@pytest.mark.parametrize("use_ref", [False, True])
def test_bm3d_sigma_below_epsilon_passes_through(clip_grays, sigma, use_ref):
    """A plane whose sigma is below FLT_EPSILON is a bit-exact source copy,
    as in the reference's PROC_MASK. Covers the old sigma=0 + ref 0/0 NaN."""
    basic = None
    if use_ref:
        basic = BM3D(
            clip_grays,
            sigma=SIGMA,
            radius=2,
            bm_range=BM_RANGE,
            ps_range=PS_RANGE,
            block_step=BLOCK_STEP,
        )
        _ = frame_to_ndarray(basic.get_frame(0))
    out = BM3D(
        clip_grays,
        sigma=sigma,
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
        **({"ref": basic} if use_ref else {}),
    )
    for n in (0, 11, 23):
        a = frame_to_ndarray(out.get_frame(n))
        b = frame_to_ndarray(clip_grays.get_frame(n))
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"
        assert np.array_equal(a, b), f"sigma={sigma} plane not passed through at {n}"


# ---------------------------------------------------------------------------
# Seek schedule
# ---------------------------------------------------------------------------

# The modulo-64 writer table used to let a seek schedule mix up which stream
# owned a cached source slot. 0/64/1/65/2 is the minimal collision: frame 64
# overwrites lookup entry 0 while frame 1 still shares frame 0's cache entry.
# The run happens in a subprocess with a timeout so a deadlock fails the test
# instead of hanging the whole suite.
_SEEK_SCRIPT = COMPARE_PRELUDE + textwrap.dedent(f"""\
    import json
    import sys
    import threading
    import vapoursynth as vs
    core = vs.core

    core.max_cache_size = 512
    src = core.bs.VideoSource({CLIP_PATH!r})
    gray = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                              bits=32, fulls=True, fulld=True)
    clip = gray
    kwargs = dict(sigma={SIGMA}, radius=2, bm_range={BM_RANGE},
                  ps_range={PS_RANGE}, block_step={BLOCK_STEP})

    def vsfeel(clip, **kw):
        # Pixels are read directly here, so the GPU-resident node is downloaded.
        node = core.vsfeel.BM3D(clip, **kw)
        return core.std.GPUDownload(clip=node) if node.gpu_resident else node

    order = [0, 64, 1, 65, 2, 13, 79, 40, 95, 3]

    # A serial run is the self-consistency oracle.
    try:
        base = vsfeel(clip, **kwargs)
        ref = {{n: read_plane(base.get_frame(n), 0, np.float32) for n in order}}
    except Exception as exc:
        print("VSFEEL fail: serial run: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(3)
    print("REF ok", flush=True)

    out = vsfeel(clip, **kwargs)
    got = {{}}
    errors = {{}}

    def worker(n):
        try:
            got[n] = read_plane(out.get_frame(n), 0, np.float32)
        except BaseException as exc:
            errors[n] = "%s: %s" % (type(exc).__name__, exc)

    threads = []
    for n in order:
        t = threading.Thread(target=worker, args=(n,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    if errors:
        print("VSFEEL fail: " + json.dumps(errors), flush=True)
        raise SystemExit(3)
    worst = 0.0
    for n in order:
        a, b = got[n], ref[n]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            print("VSFEEL fail: non-finite at frame %d" % n, flush=True)
            raise SystemExit(3)
        worst = max(worst, float(np.abs(a - b).max()))
    print("RESULT " + json.dumps(worst), flush=True)
""")


def test_bm3d_seek_collision_self_consistent():
    """The 0/64/1/65/2 schedule must not deadlock and must match a serial run
    (measured max diff ~2e-8). Every index is under 96, so the 300-frame
    fixture is long enough and no Loop inflation is needed."""
    try:
        worst = run_compare_subprocess(_SEEK_SCRIPT, [], timeout=300)
    except ReferenceUnavailable as exc:
        # There is no external reference here: anything that dies before the
        # serial run completes is a vsfeel failure, not a missing reference.
        raise AssertionError(f"seek-schedule subprocess failed early: {exc}") from exc
    assert worst < 1e-5, f"seek schedule mismatch: {worst}"


def test_bm3d_frame_request_order_matches_serial():
    """forward/reverse/far/interleave/scramble/revisit orders must match the
    serial run.

    The aggregation accumulates with atomicAdd, so the self-consistency floor
    is the ordering rounding of the sums (~3e-8 measured), not exact equality.
    """
    assert_temporal_order_consistent(
        "BM3D",
        {
            "sigma": SIGMA,
            "radius": 2,
            "bm_range": BM_RANGE,
            "ps_range": PS_RANGE,
            "block_step": BLOCK_STEP,
        },
        tol=1e-5,
        timeout=300,
    )


_SEEK_REANCHOR_SCRIPT = (
    _SUBPROCESS_PRELUDE
    + r"""
import os

# The reference instance must not print a trace: isolate it from any inherited
# debug setting, then turn the trace on just for the seek instance.
os.environ.pop("VSFEEL_DEBUG", None)
os.environ.pop("VSFEEL_BM3D_TRACE", None)


def build():
    raw = core.vsfeel.BM3D(grays(), sigma=0.7, radius=2, bm_range=9,
                           ps_range=4, block_step=8)
    return core.std.GPUDownload(clip=raw)


# A fresh instance reads the frames in order, so its cursor never moves out of
# turn: the oracle for what the seek instance must produce.
ref_node = build()
ref = [frame_to_ndarray(ref_node.get_frame(n)) for n in range(68)]

os.environ["VSFEEL_BM3D_TRACE"] = "1"
seek_node = build()
# Forward seek, backward seek, then two positions read in turn.
order = [*range(4), *range(40, 48), *range(10, 25)]
for i in range(0, 8, 2):
    order += [60 + i, 61 + i, 26 + i, 27 + i]
worst = max(
    float(np.abs(frame_to_ndarray(seek_node.get_frame(n)) - ref[n]).max())
    for n in order
)
print("RESULT " + json.dumps(worst))
"""
)


def test_bm3d_seek_moves_the_cursor_with_playback():
    """A seek must move the cursor with it, and two readers must not fight over it.

    A frame the cursor cannot reach is computed in the private one-window ring
    at 2*radius+1 times the work. Playback after a seek may pay that for the
    first frame going forward and the first four going back; of two positions
    read in turn, only the one behind may keep paying it.
    """
    proc = _run_subprocess_script(_SEEK_REANCHOR_SCRIPT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    worst = _result_payload(proc.stdout)
    assert worst < 1e-5, f"seek re-anchor mismatch: {worst}"
    isolated = [int(n) for n in re.findall(r"\[t\] n=(\d+) isolated", proc.stderr)]
    assert isolated == [40, *range(10, 14), 60, *range(26, 34)], proc.stderr[-2000:]


_REVERSE_CACHE_SCRIPT = (
    _SUBPROCESS_PRELUDE
    + r"""
# A clip longer than the emitted cap, requested backwards: every request is
# served by the isolated ring, so the cache must be reaped on that path too.
node = core.std.GPUDownload(clip=core.vsfeel.BM3D(
    core.std.Trim(core.std.Loop(grays(), 3), 0, 63),
    sigma=0.7, radius=2, bm_range=16, ps_range=7, block_step=4))
for n in range(63, -1, -1):
    plane = frame_to_ndarray(node.get_frame(n))
    if not np.isfinite(plane).all():
        raise SystemExit("non-finite output at frame %d" % n)
print("RESULT 64")
"""
)


def test_bm3d_reverse_playback_keeps_the_emitted_cache_bounded():
    """A reverse run must not pin one full frame per request.

    Every frame after the first is served by the isolated ring, which used to
    return before the reap; the trace prints the cache size before the insert,
    so an unbounded cache reaches 63 at the last request while a capped one
    stays at the cap.
    """
    proc = _run_subprocess_script(_REVERSE_CACHE_SCRIPT, env={"VSFEEL_BM3D_TRACE": "1"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert _result_payload(proc.stdout) == 64
    cached = [
        int(m.group(1)) for m in re.finditer(r"\[t\] n=\d+ isolated cached=(\d+)", proc.stderr)
    ]
    # The cursor starts at the first request, so only the 63 frames behind it
    # are isolated; all of them must be traced.
    assert len(cached) == 63, proc.stderr[-2000:]
    assert max(cached) <= 40, f"emitted cache grew to {max(cached)}: {cached}"


def test_bm3d_per_plane_radius_frame_request_order_matches_serial():
    """A spatial plane beside temporal ones must survive every request order.

    The frame is normalized when the widest plane's window is in, so the
    spatial plane's accumulator has to stay live for the whole window.
    """
    assert_temporal_order_consistent(
        "BM3D",
        {
            "sigma": [SIGMA, SIGMA, SIGMA],
            "radius": [2, 0, 1],
            "bm_range": BM_RANGE,
            "ps_range": PS_RANGE,
            "block_step": BLOCK_STEP,
        },
        tol=1e-5,
        nframes=12,
        clip="yuv420ps",
        timeout=300,
    )


@pytest.mark.parametrize("nframes", [1, 2])
def test_bm3d_short_clip_temporal_window(nframes):
    """A clip shorter than 2*radius+1 must still be order-independent."""
    assert_temporal_order_consistent(
        "BM3D",
        {
            "sigma": SIGMA,
            "radius": 2,
            "bm_range": BM_RANGE,
            "ps_range": PS_RANGE,
            "block_step": BLOCK_STEP,
        },
        tol=1e-5,
        nframes=nframes,
        timeout=300,
    )


# ---------------------------------------------------------------------------
# Matching threshold (th_mse), group sizes and temporal real-frame bounds
# ---------------------------------------------------------------------------


def _structured_clip(nframes, seed=5, size=64):
    """A drifting pattern plus noise, so thresholds actually reject candidates.

    The committed noise clip is far too low-amplitude: its sigma-scaled default
    threshold accepts every candidate, which makes every group a full eight and
    hides the retention and length-N contracts entirely.
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    arr = np.zeros((nframes, size, size), dtype=np.float32)
    for f in range(nframes):
        base = 0.5 + 0.3 * np.sin((xs + 3.0 * f) * 0.3) * np.cos(ys * 0.2)
        arr[f] = (base + rng.normal(0, 0.05, (size, size))).astype(np.float32)

    src = vs.core.std.BlankClip(width=size, height=size, format=vs.GRAYS, length=nframes)

    def setter(n, f):
        out = f.copy()
        plane = np.asarray(out[0])
        plane[:] = arr[n][: plane.shape[0], : plane.shape[1]]
        return out

    return vs.core.std.ModifyFrame(src, src, setter), arr


@pytest.mark.parametrize("bad", [-1.0, -1e-9, float("nan"), float("inf"), float("-inf")])
def test_bm3d_rejects_bad_th_mse(clip_grays, bad):
    """A threshold that is negative or not finite has no meaning and must be
    rejected at creation, before any GPU resource exists."""
    with pytest.raises(vs.Error):
        _run(clip_grays, th_mse=bad)


def test_bm3d_accepts_enormous_finite_th_mse(clip_grays):
    """A finite but unrepresentable threshold saturates to the largest float
    instead of narrowing to infinity."""
    out = _run(clip_grays, th_mse=1e300)
    assert np.isfinite(frame_to_ndarray(out.get_frame(0))).all()


def test_bm3d_validates_th_mse_before_the_all_zero_shortcut():
    """BM3D returns the source clip when every sigma is zero; an invalid
    th_mse must still be an error rather than being conditionally accepted."""
    with pytest.raises(vs.Error):
        vs.core.vsfeel.BM3D(_blank(64, 64), sigma=[0.0], th_mse=-1.0)


def test_bm3d_validates_extractor_exp_before_the_all_zero_shortcut():
    """Every zero sigma returns the source clip, but still validates arguments.

    extractor_exp used to be parsed after the shortcut, so an out-of-range value
    was silently accepted; a valid one still takes the shortcut unchanged.
    """
    clip, _ = _structured_clip(3)
    with pytest.raises(vs.Error, match="extractor_exp"):
        vs.core.vsfeel.BM3D(clip, sigma=[0.0], extractor_exp=999)
    out = cpu_node(vs.core.vsfeel.BM3D(clip, sigma=[0.0], extractor_exp=8))
    for n in (0, 2):
        assert np.array_equal(
            frame_to_ndarray(out.get_frame(n)), frame_to_ndarray(clip.get_frame(n))
        ), f"frame {n} changed"


def test_bm3d_th_mse_selects_the_group():
    """A rejecting threshold must produce a different result from a permissive
    one, and zero must behave as the reference-only group."""
    clip, _ = _structured_clip(5)
    kwargs = dict(sigma=[8.0], radius=2, bm_range=9, ps_range=4, block_step=8)
    loose = frame_to_ndarray(BM3D(clip, th_mse=1e6, **kwargs).get_frame(2))
    tight = frame_to_ndarray(BM3D(clip, th_mse=300.0, **kwargs).get_frame(2))
    zero = frame_to_ndarray(BM3D(clip, th_mse=0.0, **kwargs).get_frame(2))
    assert np.isfinite(loose).all() and np.isfinite(tight).all()
    assert np.abs(loose - tight).max() > 1e-3, "the threshold changed nothing"
    assert np.abs(loose - zero).max() > 1e-3
    # The reference-only group cannot grow with the radius: no temporal
    # neighbour enters a group the threshold never lets it into.
    r0 = frame_to_ndarray(
        BM3D(
            clip, sigma=[8.0], th_mse=0.0, radius=0, bm_range=9, ps_range=4, block_step=8
        ).get_frame(2)
    )
    assert np.abs(r0 - zero).max() < 1e-5


@pytest.mark.parametrize(
    "th", [0.0, 50.0, 100.0, 150.0, 200.0, 240.0, 280.0, 300.0, 350.0, 500.0, 1e6]
)
def test_bm3d_length_n_transform_round_trips(th):
    """With a near-zero threshold every coefficient survives, so the forward
    and inverse group transforms of length N must return the input exactly,
    for whatever N each reference block's group happens to have. A wrong
    length-N normalization shows up here as a scaled (8/N) output."""
    clip, arr = _structured_clip(5)
    out = frame_to_ndarray(
        BM3D(
            clip, sigma=[1e-4], radius=2, bm_range=9, ps_range=4, block_step=8, th_mse=th
        ).get_frame(2)
    )
    assert np.isfinite(out).all()
    assert np.abs(out - arr[2]).max() < 1e-5


@pytest.mark.parametrize("nframes,radii", [(1, (0, 16)), (2, (1, 16))])
def test_bm3d_searches_only_real_frames(nframes, radii):
    """A clip with no temporal neighbours must ignore the radius entirely: the
    window must not search, or aggregate, the same endpoint frame once per
    out-of-range window position."""
    clip, _ = _structured_clip(nframes)
    kwargs = dict(sigma=[8.0], bm_range=9, ps_range=4, block_step=8)
    for n in range(nframes):
        a = frame_to_ndarray(BM3D(clip, radius=radii[0], **kwargs).get_frame(n))
        b = frame_to_ndarray(BM3D(clip, radius=radii[1], **kwargs).get_frame(n))
        assert np.abs(a - b).max() < 1e-5, f"frame {n}: radius {radii} disagree"


def test_bm3d_aggregates_only_real_neighbours():
    """An output frame may only depend on the real estimate centres inside the
    clip, so extending the clip beyond n + 2*radius must leave output n alone
    (each of its centres searches no further than m + radius)."""
    short, _ = _structured_clip(9)
    long, _ = _structured_clip(13)
    kwargs = dict(sigma=[8.0], radius=2, bm_range=9, ps_range=4, block_step=8)
    for n in range(5):
        a = frame_to_ndarray(BM3D(short, **kwargs).get_frame(n))
        b = frame_to_ndarray(BM3D(long, **kwargs).get_frame(n))
        assert np.abs(a - b).max() < 1e-5, f"frame {n} depends on the clip's tail"


def test_bm3d_mixed_group_sizes_have_no_nan():
    """Groups of different sizes coexist in one workgroup; every frame of a
    clip whose thresholds span full, partial and reference-only groups must be
    finite and still denoise."""
    clip, arr = _structured_clip(7)
    kwargs = dict(sigma=[8.0], radius=3, bm_range=9, ps_range=4, block_step=4)
    for th in (0.0, 250.0, 320.0, 400.0, 1e6):
        out = BM3D(clip, th_mse=th, **kwargs)
        for n in (0, 3, 6):
            a = frame_to_ndarray(out.get_frame(n))
            assert np.isfinite(a).all(), f"non-finite at frame {n}, th_mse={th}"
        assert np.abs(frame_to_ndarray(out.get_frame(3)) - arr[3]).max() > 1e-4


_DCT_CASE = re.compile(r"case (\d+):(.*?)break;", re.S)
_DCT_SUM = re.compile(r"o(\d) = (.*?);")


def _dct_expr(expr, identity):
    """Evaluate one generated forward row into a length-8 coefficient vector."""
    acc = np.zeros(8, dtype=np.float64)
    while True:
        fma = re.match(r"^fma\((-?[\d.e+-]+)f, v\[(\d)\], (.*)\)$", expr)
        mul = re.match(r"^(-?[\d.e+-]+)f \* v\[(\d)\]$", expr)
        if fma:
            acc += np.float64(np.float32(fma.group(1))) * identity[int(fma.group(2))]
            expr = fma.group(3)
            continue
        if mul:
            acc += np.float64(np.float32(mul.group(1))) * identity[int(mul.group(2))]
            break
        if expr == "0.0f":
            break
        neg = re.match(r"^-v\[(\d)\]$", expr)
        pos = re.match(r"^v\[(\d)\]$", expr)
        assert neg or pos, expr
        acc += (-1.0 if neg else 1.0) * identity[int((neg or pos).group(1))]
        break
    return np.float32(acc)


def _parse_dct(source, name):
    """Read one length-N transform out of the shader as a list of matrices."""
    body = re.search(
        rf"void {name}\(inout float v\[8\], int n\) \{{(.*?)\n\}}", source, re.S
    ).group(1)
    identity = np.eye(8, dtype=np.float32)
    out = {}
    for case in _DCT_CASE.finditer(body):
        mat = np.zeros((8, 8), dtype=np.float32)
        for row in _DCT_SUM.finditer(case.group(2)):
            mat[int(row.group(1))] = _dct_expr(row.group(2).strip(), identity)
        out[int(case.group(1))] = mat
    return out


def test_bm3d_group_dct_tables_are_a_scaled_dct_ii_pair():
    """The generated length-N tables must be a scaled DCT-II with
    A^T A = 2N I and an inverse that is exactly A's transpose: the filtering
    sigma and the 1/(512N) normalization are derived from that gain."""
    source = (
        Path(__file__).resolve().parents[1] / "src" / "filters" / "bm3d" / "bm3d.comp"
    ).read_text()
    fwd = _parse_dct(source, "group_dct_fwd_n")
    inv = _parse_dct(source, "group_dct_inv_n")
    assert sorted(fwd) == list(range(1, 8))
    assert sorted(inv) == list(range(1, 8))
    for n in range(1, 8):
        a = fwd[n][:n, :n]
        assert np.allclose(fwd[n][n:], 0.0) and np.allclose(inv[n][n:], 0.0)
        assert np.allclose(a.T @ a / (2 * n), np.eye(n), atol=1e-6), n
        assert np.allclose(inv[n][:n, :n], a.T), n
        # A_1[0][0] = sqrt(2): a one-member group is not the identity, so the
        # normalization really is 1/(512N) at every N rather than 1/512.
        assert fwd[n][0, 0] == pytest.approx(np.sqrt(2.0), rel=1e-7)


# ---------------------------------------------------------------------------
# Reference comparison: bm3dvk2, HolyWu's Vulkan port of VapourSynth-BM3D
# ---------------------------------------------------------------------------
#
# The filter is a port of mawen's CPU V-BM3D, and bm3dvk2 is HolyWu's Vulkan
# port of that same implementation: it is the same matcher and the same
# filtering conventions, run on the GPU.  Two residuals remain: the tie order
# near `th_mse` and the group cutoff (which can keep a different one of several
# equally-distant blocks), and bm3dvk2's temporal border handling, which differs
# from the CPU/vsfeel by up to ~2.6e-3 at the frame edge even where vsfeel is
# within ~1.3e-3 of the CPU. Interior cases crop `BORDER` edge pixels so that
# boundary residual cannot set their bound; the radius/depth tables and the
# u16/RGB colour cases keep the full frame and cover it.
#
# bm3dvk2 only accepts Gray/RGB 16/32-bit float, so the script adapts:
#   * YUV is split into one Gray clip per plane, with the CPU's per-plane matrix
#     norm folded into sigma and th_mse (`matrix=0` turns its own scaling off).
#     Unprocessed planes are read from the input, which is what both sides copy.
#   * u16 is widened to the exact float32 values vsfeel's copy kernel produces
#     (the gain/neutral of the frame's `_Range`) and compared in the u16
#     output's domain; the reference is clamped the way the integer store is.
#   * f16 is widened with a Point resize, which is exact, so the comparison
#     isolates the half store.
#   * RGB runs through bm3dvk2's own opponent-color path, the same one the CPU
#     plugin uses for RGB input.
#
# The final stage runs both sides on the *same* guide (vsfeel's basic estimate),
# so it isolates the Wiener pass.

_REF_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import ctypes
import json
import math
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
core.max_cache_size = 2048
spec = json.loads(sys.argv[1])
kind = spec["clip"]
feel = dict(spec["kwargs"])
frames = spec["frames"]
stage = spec["stage"]
u16_sample = spec.get("sample") == "u16"
f16_sample = spec.get("sample") == "f16"
# Pixels dropped from every edge of the comparison. bm3dvk2's temporal border
# handling is a different residual from its interior tie order (see the block
# comment above), so interior cases exclude it and the full-frame tables keep
# the boundary covers.
border = int(spec.get("border", 0))

source = core.bs.VideoSource(spec["source"])
if source.num_frames > spec["nframes"]:
    # The fixtures expose CLIP_FRAMES: a temporal filter's last frame must see
    # the same clamped window, not the full file's real neighbours.
    source = core.std.Trim(source, first=0, length=spec["nframes"])
if kind == "grays":
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(source, 0, vs.GRAY), bits=32,
                              fulls=True, fulld=True)
elif kind == "yuv420ps":
    clip = core.fmtc.bitdepth(source, bits=32, fulls=True, fulld=True)
elif kind == "yuv444ps":
    clip = core.resize.Bicubic(source, format=vs.YUV444PS)
elif kind == "rgbs":
    clip = core.resize.Bicubic(source, format=vs.RGBS, matrix_in_s="709")
elif kind == "gray16":
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(source, 0, vs.GRAY), bits=16,
                              fulls=True, fulld=True)
elif kind == "yuv444p16":
    clip = core.resize.Bicubic(source, format=vs.YUV444P16)
else:
    raise SystemExit("bad clip kind %r" % kind)
if u16_sample and spec.get("range") is not None:
    # Both sides read the frame's _Range, so a case can pin full or limited
    # range instead of inheriting the clip's tag.
    clip = core.std.SetFrameProp(clip, prop="_Range", intval=int(spec["range"]))
if f16_sample:
    half_fmt = {vs.GRAY: vs.GRAYH, vs.RGB: vs.RGBH}.get(
        clip.format.color_family, vs.YUV444PH)
    clip = core.resize.Point(clip, format=half_fmt)
feel_clip = clip
planes = list(range(feel_clip.format.num_planes))
# The host's bm3d_full_range: a pinned case says so, otherwise the frame's
# _Range (a missing tag is full on RGB and limited on Gray/YUV). Deriving it
# here rather than defaulting to limited is what keeps the reference's
# widening in the same domain as the filter under test.
if u16_sample:
    if spec.get("range") is not None:
        u16_full = bool(spec["range"])
    else:
        tagged = feel_clip.get_frame(0).props.get("_Range")
        u16_full = (feel_clip.format.color_family == vs.RGB
                    if tagged is None else tagged != 0)
else:
    u16_full = False


def read_all(node, n):
    frame = node.get_frame(n)
    if frame.format.sample_type == vs.FLOAT:
        if frame.format.bits_per_sample == 16:
            return [read_plane(frame, p, np.float16).astype(np.float64)
                    for p in planes]
        return [read_plane(frame, p, np.float32) for p in planes]
    return [read_plane(frame, p, np.uint16).astype(np.float64) / 65535.0
            for p in planes]


def native_plane(clip, n, p):
    # One plane in the same domain read_all returns it in.
    frame = clip.get_frame(n)
    if frame.format.sample_type == vs.FLOAT:
        if frame.format.bits_per_sample == 16:
            return read_plane(frame, p, np.float16).astype(np.float64)
        return read_plane(frame, p, np.float32)
    return read_plane(frame, p, np.uint16).astype(np.float64) / 65535.0


def u16_range(p):
    # The copy kernel's gain and code neutral for one plane.
    full = u16_full
    chroma = p > 0 and feel_clip.format.color_family != vs.RGB
    gain = 1.0 / (65535.0 if full else (57344.0 if chroma else 56064.0))
    neutral = 32768.0 if chroma else (0.0 if full else 4096.0)
    return gain, neutral


def stored_ref(v, p):
    # Map an f32 reference into the u16 output's domain: the integer store's
    # clamp, range scale and rounding, expressed as samples over 65535. A half
    # store only rounds.
    if f16_sample:
        return v.astype(np.float16).astype(np.float64)
    if not u16_sample:
        return v
    gain, neutral = u16_range(p)
    codes = np.floor(np.clip(v.astype(np.float64) / gain + neutral + 0.5,
                             0.0, 65535.0))
    return codes / 65535.0


def widened_plane(clip, p):
    # One plane as f32 Gray: exact for f32, a widen for f16, the copy kernel
    # gain/neutral for u16 (which depends on _Range and luma/chroma).
    gray = (clip if clip.format.color_family == vs.GRAY
            else core.std.ShufflePlanes(clip, p, vs.GRAY))
    if gray.format.sample_type == vs.INTEGER:
        gain, neutral = u16_range(p)
        tmpl = core.resize.Point(gray, format=vs.GRAYS)

        def widen(n, f):
            src, dst = f
            out = dst.copy()
            s = np.ctypeslib.as_array(
                ctypes.cast(src.get_read_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
                shape=(src.height, src.get_stride(0)))
            u = s[:, :src.width * 2].copy().view(np.uint16)
            raw = np.ctypeslib.as_array(
                ctypes.cast(out.get_write_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
                shape=(out.height, out.get_stride(0)))
            raw[:, :out.width * 4].view(np.float32)[:] = (
                u.astype(np.float32) - np.float32(neutral)) * np.float32(gain)
            return out

        return core.std.ModifyFrame(tmpl, [gray, tmpl], widen)
    if gray.format.bits_per_sample == 16:
        return core.resize.Point(gray, format=vs.GRAYS)
    return gray


def vsfeel(clip, **kw):
    node = core.vsfeel.BM3D(clip, **kw)
    return core.std.GPUDownload(clip=node) if node.gpu_resident else node


def download(node):
    return core.std.GPUDownload(clip=node) if node.gpu_resident else node


# Kr, Kg, Kb of the CPU plugin's ColorMatrix_Parameter, and the row norms it
# scales sigma by.  Values 0/1/2 resolve exactly like both implementations do.
_COEFFS = {
    0: (0.0, 1.0, 0.0),
    1: (0.2126, 0.7152, 0.0722),
    4: (0.30, 0.59, 0.11),
    5: (0.299, 0.587, 0.114),
    6: (0.299, 0.587, 0.114),
    7: (0.212, 0.701, 0.087),
    9: (0.2627, 0.6780, 0.0593),
    10: (0.2627, 0.6780, 0.0593),
}


def resolved_matrix(matrix, width, height):
    if matrix != 2:
        return matrix
    if width > 2048 or height > 1536:
        return 9
    if width > 1024 or height > 576:
        return 1
    return 6


def matrix_norms(matrix):
    if matrix == 0:
        return (1.0, 1.0, 1.0)
    kr, kg, kb = _COEFFS[matrix]
    return (
        math.sqrt(kr * kr + kg * kg + kb * kb),
        math.hypot(kr * 0.5 / (1.0 - kb), kg * 0.5 / (1.0 - kb), 0.5),
        math.hypot(0.5, kg * 0.5 / (1.0 - kr), kb * 0.5 / (1.0 - kr)),
    )


feel.setdefault("sigma", [0.7])
feel.setdefault("radius", 2)
feel.setdefault("bm_range", 9)
feel.setdefault("ps_range", 4)
feel.setdefault("ps_num", 2)
feel.setdefault("block_step", 8)
feel.setdefault("matrix", 1)

sigma = feel["sigma"]
if not isinstance(sigma, (list, tuple)):
    sigma = [sigma]
radius = feel["radius"]


def sigma_at(p):
    return sigma[p] if p < len(sigma) else sigma[-1]


if "th_mse" in feel:
    th_mse = float(feel["th_mse"])
else:
    # The CPU plugin's stage defaults, in its user domain.
    th_mse = ((200.0 + sigma[0] * 10.0) if stage == "final"
              else (400.0 + sigma[0] * 80.0))

vk_common = dict(block_size=8, block_step=feel["block_step"], group_size=8,
                 bm_range=feel["bm_range"], bm_step=1)
if stage == "image":
    vk_common["radius"] = 0
else:
    vk_common.update(radius=radius, ps_num=feel["ps_num"],
                     ps_range=feel["ps_range"], ps_step=1)


# The final stage runs both sides on the same guide.
guide = None
if stage == "final":
    try:
        guide = vsfeel(feel_clip, sigma=list(sigma), radius=radius,
                       block_step=feel["block_step"], bm_range=feel["bm_range"],
                       ps_num=feel["ps_num"], ps_range=feel["ps_range"])
        _ = [native_plane(guide, n, p) for n in frames for p in planes]
    except Exception as exc:
        print("VSFEEL fail: basic estimate: %s: %s" % (type(exc).__name__, exc),
              flush=True)
        raise SystemExit(3)


def vk_plane(plane_clip, p, matrix, sigma_scale, th_scale):
    kw = dict(vk_common)
    kw["sigma"] = [sigma_at(p) * sigma_scale]
    kw["th_mse"] = th_mse * th_scale
    if matrix is not None:
        kw["matrix"] = matrix
    if guide is not None:
        kw["ref"] = widened_plane(guide, p)
    return core.bm3dvk2.BM3D(plane_clip, **kw)


try:
    if feel_clip.format.color_family == vs.RGB:
        # bm3dvk2's RGB path is the opponent-space one, like the CPU's Basic.
        rgb_args = dict(vk_common, sigma=list(sigma), th_mse=th_mse)
        if guide is not None:
            rgb_args["ref"] = guide
        node = download(core.bm3dvk2.BM3D(feel_clip, **rgb_args))
        ref_frames = [[stored_ref(read_plane(node.get_frame(n), p, np.float32), p)
                       for p in planes] for n in frames]
    elif feel_clip.format.color_family == vs.GRAY:
        node = download(vk_plane(widened_plane(feel_clip, 0), 0,
                                 feel["matrix"], 1.0, 1.0))
        ref_frames = [[stored_ref(read_plane(node.get_frame(n), 0, np.float32), 0)]
                      for n in frames]
    else:
        matrix = resolved_matrix(feel["matrix"], feel_clip.width, feel_clip.height)
        norms = matrix_norms(matrix)
        ref_frames = [[None] * len(planes) for _ in frames]
        for p in range(len(planes)):
            if sigma_at(p) == 0:
                for i, n in enumerate(frames):
                    ref_frames[i][p] = native_plane(feel_clip, n, p)
                continue
            node = download(vk_plane(widened_plane(feel_clip, p), p, 0,
                                     norms[p], norms[0]))
            for i, n in enumerate(frames):
                ref_frames[i][p] = stored_ref(
                    read_plane(node.get_frame(n), 0, np.float32), p)
except Exception as exc:
    print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(2)
print("REF ok", flush=True)

my_node = vsfeel(feel_clip, **dict(feel, **({"ref": guide} if stage == "final" else {})))
worst = 0.0
per_plane = [0.0] * len(planes)
mean = [0.0] * len(planes)
for i, n in enumerate(frames):
    my_planes = read_all(my_node, n)
    for p, (a, b) in enumerate(zip(my_planes, ref_frames[i])):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            print("VSFEEL fail: non-finite at frame %d plane %d" % (n, p),
                  flush=True)
            raise SystemExit(3)
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if border:
            d = d[border:-border, border:-border]
        mean[p] = max(mean[p], float(d.mean()))
        d = float(d.max())
        per_plane[p] = max(per_plane[p], d)
        worst = max(worst, d)
print("RESULT " + json.dumps({"maxdiff": worst, "per_plane": per_plane, "mean": mean}),
      flush=True)
"""
)

_REFERENCE_AVAILABLE = hasattr(vs.core, "bm3dvk2") and hasattr(vs.core.bm3dvk2, "BM3D")

# Bound on a plane's mean difference, per unit of its sigma. The largest
# difference is one flipped block match, so it hides a wrong strength: with
# sigma 10% low it went down and every case passed. Measured at most 8.4e-5
# (4:4:4 luma) on an RTX 5090 and on lavapipe.
MEAN_PER_SIGMA = 1e-4


def _reference_compare(
    kwargs,
    stage="basic",
    clip="grays",
    frames=(0, 11, 23),
    sample="float",
    range_value=None,
    border=0,
    check_mean=True,
):
    """Worst per-plane diff against bm3dvk2, in a subprocess.

    The mean is checked here, for every caller; the caller bounds the largest.
    """
    if not _REFERENCE_AVAILABLE:
        skip_or_fail_reference("no bm3dvk2 reference plugin")
    spec = {
        "source": CLIP_PATH,
        "nframes": CLIP_FRAMES,
        "clip": clip,
        "frames": list(frames),
        "kwargs": dict(kwargs),
        "stage": stage,
        "sample": sample,
        "range": range_value,
        "border": border,
    }
    payload = run_compare_subprocess(_REF_SCRIPT, [json.dumps(spec)], timeout=1800)
    if check_mean:
        sigma = kwargs["sigma"]
        for p, mean in enumerate(payload["mean"]):
            strength = sigma[min(p, len(sigma) - 1)] if isinstance(sigma, list) else sigma
            assert mean <= MEAN_PER_SIGMA * strength, (
                f"mean diff of plane {p} vs the reference: {payload} (sigma {strength})"
            )
    return payload


BASE_KWARGS = dict(sigma=0.7, radius=2, bm_range=16, ps_range=7, block_step=4)

# Interior comparisons drop one block's worth of edge pixels: bm3dvk2's
# temporal border handling differs from the CPU/vsfeel by up to ~2.6e-3 there,
# which would otherwise set the bound for every configuration. The full-frame
# radius/depth tables below keep the edge covered separately.
BORDER = 8

# Measured on the committed clip (640x360 Big Buck Bunny + grain), frames
# 0/11/23, worst plane, against bm3dvk2 with the same parameters. These tables
# compare the full frame, so their bounds include the boundary band.
RADIUS_CASES = [
    # (radius, stage, bound, measured)
    (0, "image", 4e-3, 0.00144),
    (1, "basic", 4e-3, 0.00225),
    (2, "basic", 4e-3, 0.00262),
    (3, "basic", 4e-3, 0.00234),
    (4, "basic", 4e-3, 0.00213),
    (5, "basic", 4e-3, 0.00212),
    (6, "basic", 4e-3, 0.00213),
]


@pytest.mark.parametrize(
    "radius,stage,bound,measured", RADIUS_CASES, ids=[str(c[0]) for c in RADIUS_CASES]
)
def test_bm3d_matches_reference_radius(clip_grays, radius, stage, bound, measured):
    """Every supported radius must track bm3dvk2."""
    payload = _reference_compare(dict(BASE_KWARGS, radius=radius), stage=stage)
    assert payload["maxdiff"] < bound, (
        f"radius {radius} vs the reference: {payload} (was {measured})"
    )


# Radius 8..16 is where the per-slice aggregation window and the cache sizing
# are widest. Two frames are enough: measured on the committed clip at the
# same parameters as RADIUS_CASES.
WIDE_RADIUS_CASES = [
    # (radius, bound, measured)
    (8, 4e-3, 0.00227),
    (12, 4e-3, 0.00227),
    (16, 4e-3, 0.00227),
]


@pytest.mark.parametrize(
    "radius,bound,measured",
    WIDE_RADIUS_CASES,
    ids=[str(c[0]) for c in WIDE_RADIUS_CASES],
)
def test_bm3d_matches_reference_wide_radius(clip_grays, radius, bound, measured):
    """The wide temporal windows must track the reference too."""
    payload = _reference_compare(dict(BASE_KWARGS, radius=radius), stage="basic", frames=(0, 1))
    assert payload["maxdiff"] < bound, (
        f"radius {radius} vs the reference: {payload} (was {measured})"
    )


# The parameter sweep around the defaults, every entry merged over
# BASE_KWARGS and graded against bm3dvk2. extractor_exp is absent on purpose:
# it is a vsfeel accumulation knob the reference does not have, so it is
# covered by the self-consistency tests instead.
SWEEP_CONFIGS = [
    # (kwargs, bound, measured)
    ({}, 2.5e-3, 0.00192),
    ({"sigma": 0.3}, 1.1e-3, 0.00081),
    ({"sigma": 1.5}, 8.5e-3, 0.00681),
    ({"block_step": 1}, 1.4e-3, 0.00105),
    ({"block_step": 2}, 1.7e-3, 0.00131),
    ({"block_step": 3}, 3.1e-3, 0.00245),
    ({"block_step": 5}, 6.1e-3, 0.00483),
    ({"block_step": 6}, 5.3e-3, 0.00422),
    ({"block_step": 7}, 6.7e-3, 0.00536),
    ({"block_step": 8}, 6.6e-3, 0.00523),
    ({"bm_range": 1}, 2.7e-3, 0.00210),
    ({"bm_range": 4}, 2.7e-3, 0.00210),
    ({"bm_range": 9}, 2.7e-3, 0.00209),
    ({"bm_range": 22}, 2.5e-3, 0.00192),
    ({"bm_range": 32}, 2.6e-3, 0.00206),
    ({"ps_range": 5}, 2.5e-3, 0.00192),
    ({"ps_range": 9}, 2.5e-3, 0.00192),
    ({"ps_num": 1}, 3.1e-3, 0.00245),
    ({"ps_num": 3}, 2.5e-3, 0.00196),
    ({"ps_num": 4}, 2.5e-3, 0.00196),
    ({"ps_num": 5}, 2.5e-3, 0.00196),
    ({"ps_num": 6}, 2.5e-3, 0.00196),
    ({"ps_num": 7}, 2.5e-3, 0.00196),
    ({"ps_num": 8}, 2.5e-3, 0.00196),
]


def _sweep_id(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in cfg.items()) or "empty+BASE_KWARGS"


@pytest.mark.parametrize(
    "cfg,bound,measured", SWEEP_CONFIGS, ids=[_sweep_id(c) for c, _, _ in SWEEP_CONFIGS]
)
def test_bm3d_parameter_sweep_matches_reference(clip_grays, cfg, bound, measured):
    """Parameter grid around the defaults, graded against bm3dvk2."""
    frames = (0, 11) if cfg.get("block_step") == 1 else (0, 11, 23)
    payload = _reference_compare(dict(BASE_KWARGS, **cfg), frames=frames, border=BORDER)
    assert payload["maxdiff"] < bound, (
        f"max diff vs the reference ({cfg}): {payload} (was {measured})"
    )


@pytest.mark.parametrize(
    "kwargs,bound,measured",
    [
        ({"sigma": [0.5, 1.1, 0.3]}, 2.1e-3, 0.00164),
        ({"th_mse": 1200.0}, 2.3e-3, 0.00182),
    ],
    ids=["sigma-array-inherit", "explicit-th-mse"],
)
def test_bm3d_argument_combinations_match_reference(clip_grays, kwargs, bound, measured):
    """Per-plane sigma and explicit-threshold combinations against the reference.

    The empty config and ps_num=5 are covered by the parameter sweep, so they
    are not duplicated here.
    """
    payload = _reference_compare(dict(BASE_KWARGS, **kwargs), border=BORDER)
    assert payload["maxdiff"] < bound, f"max diff vs the reference ({kwargs}): {payload}"


def test_bm3d_th_mse_matches_reference(clip_grays):
    """An explicit th_mse must reproduce the reference's run at the same value.

    The two domains line up exactly (`th_mse` is multiplied by the same
    color-matrix norm on both sides), so a systematic unit error shows up as a
    different group and a large diff."""
    for th in (600.0, 1040.0, 2000.0):
        payload = _reference_compare(dict(BASE_KWARGS, th_mse=th), border=BORDER)
        assert payload["maxdiff"] < 3e-3, f"th_mse={th} vs the reference: {payload}"


def test_bm3d_final_stage_matches_reference(clip_grays):
    """The Wiener pass, with both sides driven by the same guide.

    The guide is vsfeel's basic estimate, so this isolates the final stage's
    matching and Wiener shrinkage from any basic-stage difference. Its
    accumulation order jitters the result by ~2e-5 between processes."""
    payload = _reference_compare(BASE_KWARGS, stage="final", border=BORDER)
    assert payload["maxdiff"] < 1e-3, f"final pass vs the reference: {payload} (was 0.00069)"


def test_bm3d_luma_only_color_matches_reference():
    """A color clip with chroma disabled must match the reference on luma.

    Only the luma plane is comparable here: the chroma planes are not processed,
    so their different norm does not enter. With `sigma=[x, 0, 0]` both sides
    process luma alone. 4:4:4 because the reference refuses subsampled input
    when chroma is processed.
    """
    payload = _reference_compare(
        dict(BASE_KWARGS, sigma=[0.7, 0.0, 0.0]), clip="yuv444ps", border=BORDER
    )
    assert payload["per_plane"][0] < 2.9e-3, f"luma vs the reference: {payload}"


def test_bm3d_per_plane_color_matches_reference():
    """All three planes of a 4:4:4 clip, chroma included.

    Both sides scale each plane's sigma by its own color-matrix norm, so the
    remaining residual is the matcher's tie order. The joint `chroma=True`
    entry has no reference equivalent and is covered by the self-consistency
    tests.
    """
    payload = _reference_compare(BASE_KWARGS, clip="yuv444ps", border=BORDER)
    assert payload["maxdiff"] < 2.9e-3, f"color vs the reference: {payload} (measured 0.00227)"


def test_bm3d_sd_auto_matrix_matches_reference():
    """The default matrix is the reference's resolution rule: 640x360 is SD.

    smpte170m's luma norm is 0.6686 against bt709's 0.7496, so a filter that
    still carried the bt709 constant would denoise ~12% stronger than the
    reference.
    """
    payload = _reference_compare(
        dict(BASE_KWARGS, sigma=3.0, matrix=2), clip="grays", border=BORDER
    )
    assert payload["maxdiff"] < 1.4e-2, (
        f"SD auto luma vs the reference: {payload} (measured 0.0111)"
    )


def test_bm3d_sd_auto_matrix_color_matches_reference():
    """The same SD default on a 4:4:4 clip, luma and chroma.

    The per-plane norms differ (0.6686/0.6231/0.6572), so a norm error shows
    on any plane; the chroma bound is wider because its tie residual is.
    """
    payload = _reference_compare(
        dict(BASE_KWARGS, sigma=3.0, matrix=2), clip="yuv444ps", border=BORDER
    )
    assert payload["per_plane"][0] < 1.5e-2, f"SD auto color luma vs the reference: {payload}"
    assert payload["maxdiff"] < 1.5e-2, (
        f"SD auto color vs the reference: {payload} (measured 0.0120)"
    )


def test_bm3d_pinned_matrix_changes_the_sd_output():
    """`matrix` must reach the norms: bt709 and SD-auto differ at 640x360."""
    clip = vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    kw = dict(BASE_KWARGS, sigma=3.0)
    auto = BM3D(clip, matrix=2, **kw)
    bt709 = BM3D(clip, matrix=1, **kw)
    d = float(
        np.abs(
            plane_to_ndarray(auto.get_frame(0), 0) - plane_to_ndarray(bt709.get_frame(0), 0)
        ).max()
    )
    assert d > 1e-3, f"matrix did not change the SD output (diff {d})"


def test_bm3d_color_ref_pass_matches_reference():
    """The Wiener pass on luma of a color clip, chroma disabled."""
    payload = _reference_compare(
        dict(BASE_KWARGS, sigma=[0.7, 0.0, 0.0]),
        stage="final",
        clip="yuv444ps",
        border=BORDER,
    )
    assert payload["per_plane"][0] < 1e-3, f"color final pass vs the reference: {payload}"


# ---------------------------------------------------------------------------
# u16 input
# ---------------------------------------------------------------------------
#
# The u16 path is the f32 path with a different transport: the source ring and
# the estimate stacks hold float at both depths, an integer clip's samples are
# widened once when the ring is filled (gain 1/65535, plus the 32768 neutral on
# a YUV chroma plane, the reference's Int2Float), and the aggregation rounds its
# result back to native samples (its Float2Int). Nothing about the algorithm
# changes, which is why it is graded against the f32 comparisons' own bounds.
#
# The oracle is bm3dvk2 on the widened f32 counterpart of the integer clip.
# An integer sample enters the float domain as `(sample - neutral) * gain`
# (gain/neutral from the frame's _Range, and 32768 on a YUV chroma plane), and
# the aggregation maps the result back through the same scale and clamps; the
# reference frames are put through that store, so the comparison is in the u16
# output's own sample domain.

U16_BASE = BASE_KWARGS


def _std_args(**kwargs):
    """The module's standard test arguments, with `kwargs` overriding them."""
    args = dict(
        sigma=SIGMA,
        radius=2,
        bm_range=BM_RANGE,
        ps_range=PS_RANGE,
        block_step=BLOCK_STEP,
    )
    args.update(kwargs)
    return args


def _run_u16(clip, **kwargs):
    """BM3D at the standard test arguments (depth-agnostic: the f32 arm of
    the equivalence test below uses it too, on a widened clip)."""
    return BM3D(clip, **_std_args(**kwargs))


def _u16_compare(kwargs, stage="basic", clip="gray16", frames=(0, 11, 23), full=None, border=0):
    return _reference_compare(
        dict(U16_BASE, **kwargs),
        stage=stage,
        clip=clip,
        frames=frames,
        sample="u16",
        range_value=None if full is None else int(full),
        border=border,
    )


# Measured like RADIUS_CASES above, on the same clip and frames, with the
# u16 arm in place of the f32 one: the residual is the reference's tie order,
# the same one the f32 comparisons carry, plus at most one output code. These
# cases compare the full frame; the sweep below crops BORDER.
U16_CASES = [
    # (radius, stage, bound, measured)
    (0, "image", 4e-3, 0.00139),
    (1, "basic", 4e-3, 0.00224),
    (2, "basic", 4e-3, 0.00261),
    (4, "basic", 4e-3, 0.00212),
]


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
@pytest.mark.parametrize(
    "radius,stage,bound,measured", U16_CASES, ids=[f"r{c[0]}" for c in U16_CASES]
)
def test_bm3d_u16_matches_reference(clip_gray16, radius, stage, bound, measured, full):
    """Every supported radius must track the reference's u16 transport."""
    payload = _u16_compare(dict(radius=radius), stage=stage, full=full)
    assert payload["maxdiff"] < bound, (
        f"u16 radius {radius} ({'full' if full else 'limited'}) vs the reference: "
        f"{payload} (was {measured})"
    )


def test_bm3d_rgb_range_tag_is_honored(clip_grays):
    """The RGB arm of `_Range` must use the reference's limited-range mapping.

    The opponent conversion applies the same 16..235 Int2Float gain/neutral as
    the copy kernel, so a limited RGB48 clip must equal the float conversion of
    the same limited content after the filter's own OPP round trip. The
    integer arm's widening happens inside the OPP kernel and rounds one ulp
    away from Point's conversion, so a few matcher ties flip: the bound is the
    0.002 full-scale tie band (measured 47 codes), far below a wrong mapping.
    """
    rgb = vs.core.std.ShufflePlanes([clip_grays, clip_grays, clip_grays], [0, 0, 0], vs.RGB)
    rgb16 = vs.core.resize.Bicubic(rgb, format=vs.RGB48)
    full = vs.core.std.SetFrameProp(rgb16, prop="_Range", intval=1)
    limited = vs.core.std.SetFrameProp(rgb16, prop="_Range", intval=0)
    kwargs = dict(
        sigma=SIGMA, radius=0, bm_range=BM_RANGE, ps_range=PS_RANGE, block_step=BLOCK_STEP
    )
    a = BM3D(full, **kwargs)
    b = BM3D(limited, **kwargs)
    # Point honours the tag, so this clip holds the limited codes widened by
    # the same 16..235 mapping the integer path must invert.
    float_limited = vs.core.resize.Point(limited, format=vs.RGBS)
    c = BM3D(float_limited, **kwargs)
    for n in (0, 5):
        fa = plane_to_ndarray(a.get_frame(n), 0, np.uint16)
        fb = plane_to_ndarray(b.get_frame(n), 0, np.uint16)
        fc = plane_to_ndarray(c.get_frame(n), 0).astype(np.float64)
        assert np.abs(fa.astype(np.int32) - fb.astype(np.int32)).max() > 1
        mapped = np.clip(fc * (219 * 256) + 16 * 256, 0, 65535)
        assert np.abs(fb.astype(np.float64) - mapped).max() <= 0.002 * 65535, (
            f"limited RGB48 is not the float conversion's inverse at n={n}"
        )


U16_SWEEP = [
    # (kwargs, bound, measured)
    ({}, 2.7e-3, 0.00214),
    ({"sigma": 1.5}, 8.5e-3, 0.00681),
    ({"sigma": 0.3}, 1.1e-3, 0.00081),
    ({"block_step": 1}, 1.4e-3, 0.00105),
    ({"block_step": 8}, 6.6e-3, 0.00523),
    ({"bm_range": 4}, 2.7e-3, 0.00209),
    ({"ps_range": 9}, 2.7e-3, 0.00214),
    ({"ps_num": 5}, 2.7e-3, 0.00214),
    ({"th_mse": 1200.0}, 2.3e-3, 0.00182),
]


@pytest.mark.parametrize(
    "cfg,bound,measured", U16_SWEEP, ids=[_sweep_id(c) for c, _, _ in U16_SWEEP]
)
def test_bm3d_u16_parameter_sweep_matches_reference(clip_gray16, cfg, bound, measured):
    """The parameter grid around the defaults, on an integer clip."""
    frames = (0, 11) if cfg.get("block_step") == 1 else (0, 11, 23)
    payload = _u16_compare(cfg, frames=frames, border=BORDER)
    assert payload["maxdiff"] < bound, (
        f"u16 max diff vs the reference ({cfg}): {payload} (was {measured})"
    )


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
def test_bm3d_u16_final_stage_matches_reference(clip_gray16, full):
    """The Wiener pass on an integer clip, both sides driven by the same guide.

    The guide is vsfeel's own u16 basic estimate, so this isolates the final
    stage's matching and shrinkage from any basic-stage difference -- and it
    also exercises the second ring section (the `ref` clip is widened by the
    same copy kernel as the source)."""
    payload = _u16_compare({}, stage="final", full=full, border=BORDER)
    assert payload["maxdiff"] < 1e-3, f"u16 final pass vs the reference: {payload} (was 0.00069)"


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
def test_bm3d_u16_color_matches_reference(full):
    """All three planes of an integer 4:4:4 clip, in per-plane mode.

    bm3dvk2 takes one Gray clip, so it cannot express the joint `chroma=True`
    entry; that mode is covered by the self-consistency tests. Both sides scale
    each plane's sigma by its own matrix norm, and the residual is the matcher's
    tie order (measured 0.00259 on the full arm)."""
    payload = _u16_compare({"sigma": [0.7, 0.7, 0.7]}, clip="yuv444p16", full=full)
    assert payload["maxdiff"] < 3.5e-3, f"u16 color vs the reference: {payload}"


def _u16_gain_neutral(full, chroma):
    """The f32 gain and code neutral of the copy kernel for one plane.

    These reproduce the host's float32 expressions exactly: the gain is one
    float32 division of the same operands, so the widening below sees the same
    rounded value the shader does.
    """
    one = np.float32(1.0)
    if chroma:
        gain = one / np.float32(65535.0 if full else 57344.0)
        return gain, np.float32(32768.0)
    gain = one / np.float32(65535.0 if full else 56064.0)
    return gain, np.float32(0.0 if full else 4096.0)


def _u16_out_scale(gain):
    """The normalize store's reciprocal of the copy gain, as float32."""
    return np.float32(1.0) / gain


def _widen_to_floats(clip_u16, full):
    """The exact floats the ring copy produces for each luma sample.

    The integer arm writes `(sample - neutral) * gain`; reproducing it in numpy
    (float32 subtraction and multiply of the same operands) is what makes the
    f32 arm below see bit-identical data, and therefore what makes the equality
    assertion meaningful rather than a tolerance.
    """
    gain, neutral = _u16_gain_neutral(full, False)
    base = clip_u16.resize.Point(format=vs.GRAYS)

    def widen(n, f):
        src, tmpl = f
        out = tmpl.copy()
        raw = np.ctypeslib.as_array(
            ctypes.cast(out.get_write_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
            shape=(out.height, out.get_stride(0)),
        )
        s = np.ctypeslib.as_array(
            ctypes.cast(src.get_read_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
            shape=(src.height, src.get_stride(0)),
        )
        u = s[:, : src.width * 2].copy().view(np.uint16)
        raw[:, : out.width * 4].view(np.float32)[:] = (u.astype(np.float32) - neutral) * gain
        return out

    return vs.core.std.ModifyFrame(base, [clip_u16, base], widen)


def _u16_path_is_the_f32_path(clip_u16, full, frames=(0, 11, 23), **kwargs):
    """u16 output vs the f32 output on widened input, in whole codes."""
    tagged = vs.core.std.SetFrameProp(clip_u16, prop="_Range", intval=int(full))
    u16_out = _run_u16(tagged, **kwargs)
    f32_out = BM3D(_widen_to_floats(tagged, full), **_std_args(**kwargs))
    gain, neutral = _u16_gain_neutral(full, False)
    scale = _u16_out_scale(gain)
    worst = 0
    for n in frames:
        a = plane_to_ndarray(u16_out.get_frame(n), 0, np.uint16).astype(np.int32)
        v = plane_to_ndarray(f32_out.get_frame(n), 0, np.float32)
        b = np.floor(
            np.clip(
                v * scale + neutral + np.float32(0.5),
                np.float32(0.0),
                np.float32(65535.0),
            )
        ).astype(np.int32)
        worst = max(worst, int(np.abs(a - b).max()))
    return worst


def _widen_yuv444_to_floats(clip_u16, full):
    """The exact floats the ring copy produces for a YUV444 integer clip.

    The gain and neutral are per plane, and the range comes from the frame's
    tag so a limited chroma plane uses 1/57344 around 32768; feeding the f32 arm
    these exact floats is what makes the comparison an equality in whole codes.
    """
    base = clip_u16.resize.Point(format=vs.YUV444PS)

    def widen(n, f):
        src, tmpl = f
        out = tmpl.copy()
        for p in range(3):
            gain, neutral = _u16_gain_neutral(full, p > 0)
            v = plane_to_ndarray(src, p, np.uint16).astype(np.float32)
            v = (v - neutral) * gain
            raw = np.ctypeslib.as_array(
                ctypes.cast(out.get_write_ptr(p), ctypes.POINTER(ctypes.c_uint8)),
                shape=(out.height, out.get_stride(p)),
            )
            raw[:, : out.width * 4].view(np.float32)[:] = v
        return out

    return vs.core.std.ModifyFrame(base, [clip_u16, base], widen)


def _u16_yuv_path_is_the_f32_path(clip_u16, full, **kwargs):
    """Worst whole-code u16 vs f32 difference over the three planes."""
    tagged = vs.core.std.SetFrameProp(clip_u16, prop="_Range", intval=int(full))
    u16_out = _run_u16(tagged, **kwargs)
    f32_out = BM3D(_widen_yuv444_to_floats(tagged, full), **_std_args(**kwargs))
    worst = 0
    for n in (0, 11, 23):
        for p in range(3):
            gain, neutral = _u16_gain_neutral(full, p > 0)
            scale = _u16_out_scale(gain)
            a = plane_to_ndarray(u16_out.get_frame(n), p, np.uint16).astype(np.int32)
            v = plane_to_ndarray(f32_out.get_frame(n), p, np.float32)
            b = np.floor(
                np.clip(
                    v * scale + neutral + np.float32(0.5),
                    np.float32(0.0),
                    np.float32(65535.0),
                )
            ).astype(np.int32)
            worst = max(worst, int(np.abs(a - b).max()))
    return worst


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"sigma": [0.0, 0.7, 0.7]}, {"sigma": [0.0, 0.7, 0.7], "chroma": 1}],
    ids=["all-planes", "chroma-only", "chroma-only-joint"],
)
def test_bm3d_u16_color_is_the_f32_path_with_a_rounded_store(kwargs, full):
    """Chrominance crosses depths like luma: the 32768 neutral is transport.

    In the f32 arm a chroma plane is centred on zero; the integer arm must
    remove the neutral code on the copy and put it back on the store, or it
    filters a plane offset by 0.5 and disagrees with the f32 arm by tens of
    codes on the DC term. The chroma-only cases also cover plane 0 being
    unprocessed, which leaves the estimation kernel's unused destination
    binding without a plane-0 buffer.
    """
    clip_u16 = vs.core.resize.Bicubic(source_clip(), format=vs.YUV444P16)
    worst = _u16_yuv_path_is_the_f32_path(clip_u16, full, **kwargs)
    assert worst <= 1, f"u16 color output is not the f32 result rounded ({kwargs}): {worst} codes"


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"sigma": 1.5}, {"radius": 0}, {"block_step": 1}, {"extractor_exp": 1}],
    ids=["default", "sigma1.5", "radius0", "block_step1", "extractor"],
)
def test_bm3d_u16_is_the_f32_path_with_a_rounded_store(clip_gray16, kwargs, full):
    """The u16 output must be the f32 result, rounded to native samples.

    Both arms run the same estimation kernel over bit-identical floats (the
    f32 arm is fed exactly what the copy kernel widens the integer clip to),
    so the only admissible difference is the store's rounding plus the
    aggregation's accumulation order -- and the latter is already known to
    jitter by one code between runs (the f32 self-consistency tests carry
    it). Measured: 1 code at every configuration here, which this pins: a
    wrong gain, offset, clamp or rounding would show up as thousands.
    """
    frames = (0, 11) if kwargs.get("block_step") == 1 else (0, 11, 23)
    worst = _u16_path_is_the_f32_path(clip_gray16, full, frames=frames, **kwargs)
    assert worst <= 1, f"u16 output is not the f32 result rounded ({kwargs}): {worst} codes"


def test_bm3d_u16_output_is_16_bit_and_keeps_props(clip_gray16):
    """An integer clip stays integer, keeps its frame properties, and changes."""
    out = _run_u16(clip_gray16)
    fmt = out.format
    assert fmt.sample_type == vs.INTEGER and fmt.bits_per_sample == 16
    assert_all_frames_finite(out)
    src = plane_to_ndarray(clip_gray16.get_frame(11), 0, np.uint16).astype(np.int32)
    got = plane_to_ndarray(out.get_frame(11), 0, np.uint16).astype(np.int32)
    assert np.abs(got - src).max() > 8, "the u16 path did not denoise"
    assert_preserves_frame_props(_run_u16, clip_gray16, radius=2)


def test_bm3d_u16_parallel_load_matches_serial(clip_gray16):
    """The parallel request load must agree with the serial one, in codes."""
    par = eval_parallel(_run_u16, clip_gray16, radius=2, dtype=np.uint16)
    ref = _run_u16(clip_gray16, radius=2)
    for n in range(clip_gray16.num_frames):
        d = par[n].astype(np.int32) - plane_to_ndarray(ref.get_frame(n), 0, np.uint16).astype(
            np.int32
        )
        assert np.abs(d).max() <= 1, f"u16 parallel/serial mismatch at frame {n}"


def test_bm3d_u16_deterministic(clip_gray16):
    """Two runs must agree within the aggregation's one-code jitter."""
    a = eval_parallel(_run_u16, clip_gray16, radius=2, dtype=np.uint16)
    b = eval_parallel(_run_u16, clip_gray16, radius=2, dtype=np.uint16)
    for n in range(clip_gray16.num_frames):
        d = np.abs(a[n].astype(np.int32) - b[n].astype(np.int32))
        assert d.max() <= 1, f"u16 nondeterministic output at frame {n}"


def test_bm3d_u16_cas_fallback_matches_hardware_atomics(clip_gray16, monkeypatch):
    """The no-float-atomics accumulation must agree on an integer clip too."""
    monkeypatch.setenv("VSFEEL_BM3D_CAS", "1")
    a = _run_u16(clip_gray16, radius=2)
    monkeypatch.delenv("VSFEEL_BM3D_CAS")
    b = _run_u16(clip_gray16, radius=2)
    for n in (0, 11, 23):
        d = np.abs(
            plane_to_ndarray(a.get_frame(n), 0, np.uint16).astype(np.int32)
            - plane_to_ndarray(b.get_frame(n), 0, np.uint16).astype(np.int32)
        )
        assert d.max() <= 1, f"u16 CAS vs hardware atomics at frame {n}"


def test_bm3d_u16_rejects_a_float_ref(clip_gray16, clip_grays):
    """A \"ref\" of the other depth must be rejected up front."""
    with pytest.raises(vs.Error):
        _run_u16(clip_gray16, ref=_run(clip_grays, radius=2))


def test_bm3d_u16_zero_sigma_returns_the_source(clip_gray16):
    """All planes below epsilon hand the integer clip straight back."""
    out = cpu_node(vs.core.vsfeel.BM3D(clip_gray16, sigma=0.0))
    assert out.format.id == clip_gray16.format.id
    a = plane_to_ndarray(out.get_frame(3), 0, np.uint16)
    b = plane_to_ndarray(cpu_node(clip_gray16).get_frame(3), 0, np.uint16)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# f16 input
# ---------------------------------------------------------------------------
#
# A half clip is the u16 path's transport with an exact conversion: the ring and
# the estimate stacks stay float, an integer sample is widened by gain 1/65535
# (plus the chroma neutral) while a half sample is already in the float domain
# and only needs an OpFConvert, and the aggregation narrows its result back to
# half with the SPIR-V default round-to-nearest-even. Nothing about the
# algorithm changes, which is why it is graded against the f32 comparisons' own
# bounds, plus at most one half store step.
#
# The comparison runs the reference on the widened copy of the half clip:
# half -> float is exact, so both sides see the same sample values and the
# comparison isolates the half store.


def _run_f16(clip, **kwargs):
    """BM3D at the standard test arguments on a half clip.

    The same call as the integer arm: the input depth is a property of the clip,
    not of the arguments.
    """
    return _run_u16(clip, **kwargs)


def _f16_compare(kwargs, stage="basic", clip="grays", frames=(0, 11, 23), border=0):
    return _reference_compare(
        dict(U16_BASE, **kwargs),
        stage=stage,
        clip=clip,
        frames=frames,
        sample="f16",
        border=border,
    )


# Measured like the u16 table above, on the same content, with the half arm in
# place of the integer one: the residual is the f32 comparison's own (the
# reference's tie order plus one SSD ulp) with at most one half store step
# (4.88e-4 at 1.0) on top. These compare the full frame; the sweep crops BORDER.
F16_CASES = [
    # (radius, stage, bound, measured)
    (0, "image", 4e-3, 0.00049),
    (1, "basic", 4e-3, 0.00231),
    (2, "basic", 4e-3, 0.00250),
    (4, "basic", 4e-3, 0.00202),
]


@pytest.mark.parametrize(
    "radius,stage,bound,measured", F16_CASES, ids=[f"r{c[0]}" for c in F16_CASES]
)
def test_bm3d_f16_matches_reference(clip_grayh, radius, stage, bound, measured):
    """Every supported radius must track the reference's result on a half clip."""
    payload = _f16_compare(dict(radius=radius), stage=stage)
    assert payload["maxdiff"] < bound, (
        f"f16 radius {radius} vs the reference: {payload} (was {measured})"
    )


F16_SWEEP = [
    # (kwargs, bound, measured)
    ({}, 2.4e-3, 0.00191),
    ({"sigma": 1.5}, 7.6e-3, 0.00609),
    ({"sigma": 0.3}, 1.3e-3, 0.00098),
    ({"block_step": 1}, 1.4e-3, 0.00107),
    ({"block_step": 8}, 6.4e-3, 0.00507),
    ({"bm_range": 4}, 2.7e-3, 0.00211),
    ({"ps_range": 9}, 2.4e-3, 0.00191),
    ({"ps_num": 5}, 2.6e-3, 0.00203),
    ({"th_mse": 1200.0}, 2.2e-3, 0.00175),
]


@pytest.mark.parametrize(
    "cfg,bound,measured", F16_SWEEP, ids=[_sweep_id(c) for c, _, _ in F16_SWEEP]
)
def test_bm3d_f16_parameter_sweep_matches_reference(clip_grayh, cfg, bound, measured):
    """The parameter grid around the defaults, on a half clip."""
    payload = _f16_compare(cfg, border=BORDER)
    assert payload["maxdiff"] < bound, (
        f"f16 max diff vs the reference ({cfg}): {payload} (was {measured})"
    )


def test_bm3d_f16_final_stage_matches_reference(clip_grayh):
    """The Wiener pass on a half clip, both sides driven by the same guide.

    The guide is vsfeel's own half basic estimate and the reference's is the
    widened copy of it, so this isolates the final stage's matching and
    shrinkage -- and it also exercises the second ring section (the `ref` clip
    is widened by the same copy kernel as the source)."""
    payload = _f16_compare({}, stage="final", border=BORDER)
    assert payload["maxdiff"] < 1.2e-3, f"f16 final pass vs the reference: {payload} (was 0.00086)"


def test_bm3d_f16_color_matches_reference():
    """All three planes of a half 4:4:4 clip, chroma included.

    Same close-but-not-exact chroma domain as the f32 color test: each plane's
    sigma is scaled by its own matrix norm."""
    payload = _f16_compare({"sigma": [0.7, 0.7, 0.7]}, clip="yuv444ps", border=BORDER)
    assert payload["maxdiff"] < 3e-3, f"f16 color vs the reference: {payload} (was 0.00235)"


# One half store step is F16_STEP at the unit peak. Measured worst over this
# sweep: 2.85e-4 (gray, radius 2). The aggregation's ~3e-8 ordering jitter can
# flip a value that sits on a half tie, which moves it by one step, so this is
# a bound, not an equality: a half path that ever grew half arithmetic of its
# own would blow past it.
F16_STORE_TOL = F16_STEP


def _widened_f32(clip_h):
    """The half clip in f32: a Point resize is a container change, exact."""
    fmt = vs.GRAYS if clip_h.format.color_family == vs.GRAY else vs.YUV444PS
    return vs.core.resize.Point(clip_h, format=fmt)


def _f16_path_is_the_f32_path(clip_h, **kwargs):
    """Worst |half output - f32 output| over the widened input's planes."""
    f32_in = _widened_f32(clip_h)
    out16 = _run_f16(clip_h, **kwargs)
    out32 = BM3D(f32_in, **_std_args(**kwargs))
    worst = 0.0
    for n in (0, 11, 23):
        fa, fb = out16.get_frame(n), out32.get_frame(n)
        for p in range(fa.format.num_planes):
            a = plane_to_ndarray(fa, p, np.float16).astype(np.float64)
            b = plane_to_ndarray(fb, p, np.float32).astype(np.float64)
            worst = max(worst, float(np.abs(a - b).max()))
    return worst


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"sigma": 1.5}, {"radius": 0}, {"block_step": 1}, {"extractor_exp": 1}],
    ids=["default", "sigma1.5", "radius0", "block_step1", "extractor"],
)
def test_bm3d_f16_is_the_f32_path_with_a_narrowed_store(clip_grayh, kwargs):
    """The half output must be the f32 result to within its one store rounding.

    Both arms run the same estimation kernel over bit-identical floats (a
    GRAYH -> GRAYS Point resize is exact, so the f32 arm is fed exactly what the
    copy kernel widens the half clip to), so the only admissible difference is
    the store's rounding plus the aggregation's accumulation order -- and the
    latter is already known to jitter the f32 result by ~3e-8 between runs. A
    wrong conversion, gain, chroma neutral or element width would show up orders
    of magnitude above the half step."""
    worst = _f16_path_is_the_f32_path(clip_grayh, **kwargs)
    assert worst <= F16_STORE_TOL, f"f16 output is not the f32 result rounded ({kwargs}): {worst}"


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"sigma": [0.0, 0.7, 0.7]}, {"sigma": [0.0, 0.7, 0.7], "chroma": 1}],
    ids=["all-planes", "chroma-only", "chroma-only-joint"],
)
def test_bm3d_f16_color_is_the_f32_path_with_a_narrowed_store(kwargs):
    """Chrominance crosses depths like luma, with no neutral to remove.

    In the f32 domain a YUV chroma plane is a plain float plane; the integer arm
    has to remove its 32768 neutral and put it back, the half arm has nothing to
    undo. Feeding the f32 arm the exact widened values is what makes this an
    equality in half steps rather than a tolerance. The chroma-only cases also
    cover plane 0 being unprocessed, which leaves the estimation kernel's unused
    destination binding without a plane-0 buffer."""
    clip_h = vs.core.resize.Point(source_clip(), format=vs.YUV444PH)
    worst = _f16_path_is_the_f32_path(clip_h, **kwargs)
    assert worst <= F16_STORE_TOL, (
        f"f16 color output is not the f32 result rounded ({kwargs}): {worst}"
    )


@pytest.mark.parametrize("right", [10, 15], ids=["w630", "w625"])
def test_bm3d_f16_cropped_pitch_is_the_f32_path(clip_grayh, right):
    """A cropped half plane must cross depths like the rest of the frame.

    The copy and the store index the plane by element, trusting the core's own
    stride, so a cropped plane (whose pitch the allocator pads per format) is
    where a hard-coded row width or a 4-byte-aligned index would show; the
    widened f32 arm has its own pitch, so agreement rules one out."""
    cropped = vs.core.std.Crop(clip_grayh, right=right)
    worst = _f16_path_is_the_f32_path(cropped)
    assert worst <= F16_STORE_TOL, f"f16 cropped pitch (right={right}): {worst}"


def test_bm3d_f16_output_is_half_and_keeps_props(clip_grayh):
    """A half clip stays half, keeps its frame properties, and changes."""
    out = _run_f16(clip_grayh)
    fmt = out.format
    assert fmt.sample_type == vs.FLOAT and fmt.bits_per_sample == 16
    assert_all_frames_finite(out)
    src = plane_to_ndarray(clip_grayh.get_frame(11), 0, np.float16)
    got = plane_to_ndarray(out.get_frame(11), 0, np.float16)
    assert np.abs(got.astype(np.float64) - src.astype(np.float64)).max() > 1e-3, (
        "the f16 path did not denoise"
    )
    assert_preserves_frame_props(_run_f16, clip_grayh, radius=2)


def test_bm3d_f16_parallel_load_matches_serial(clip_grayh):
    """The parallel request load must agree with the serial one."""
    par = eval_parallel(_run_f16, clip_grayh, radius=2, dtype=np.float16)
    ref = _run_f16(clip_grayh, radius=2)
    for n in range(clip_grayh.num_frames):
        a = par[n].astype(np.float64)
        b = plane_to_ndarray(ref.get_frame(n), 0, np.float16).astype(np.float64)
        assert np.abs(a - b).max() <= F16_STORE_TOL, f"f16 parallel/serial mismatch at frame {n}"


def test_bm3d_f16_deterministic(clip_grayh):
    """Two runs must agree within the aggregation's one-half-step jitter."""
    a = eval_parallel(_run_f16, clip_grayh, radius=2, dtype=np.float16)
    b = eval_parallel(_run_f16, clip_grayh, radius=2, dtype=np.float16)
    for n in range(clip_grayh.num_frames):
        d = np.abs(a[n].astype(np.float64) - b[n].astype(np.float64))
        assert d.max() <= F16_STORE_TOL, f"f16 nondeterministic output at frame {n}"


def test_bm3d_f16_cas_fallback_matches_hardware_atomics(clip_grayh, monkeypatch):
    """The no-float-atomics accumulation must agree on a half clip too."""
    monkeypatch.setenv("VSFEEL_BM3D_CAS", "1")
    a = _run_f16(clip_grayh, radius=2)
    monkeypatch.delenv("VSFEEL_BM3D_CAS")
    b = _run_f16(clip_grayh, radius=2)
    for n in (0, 11, 23):
        d = np.abs(
            plane_to_ndarray(a.get_frame(n), 0, np.float16).astype(np.float64)
            - plane_to_ndarray(b.get_frame(n), 0, np.float16).astype(np.float64)
        )
        assert d.max() <= F16_STORE_TOL, f"f16 CAS vs hardware atomics at frame {n}"


def test_bm3d_f16_rejects_a_float_ref(clip_grayh, clip_gray16, clip_grays):
    """A \"ref\" of another depth must be rejected up front."""
    with pytest.raises(vs.Error):
        _run_f16(clip_grayh, ref=_run(clip_grays, radius=2))
    with pytest.raises(vs.Error):
        _run_f16(clip_grayh, ref=_run(clip_gray16, radius=2))


def test_bm3d_f16_zero_sigma_returns_the_source(clip_grayh):
    """All planes below epsilon hand the half clip straight back."""
    out = cpu_node(vs.core.vsfeel.BM3D(clip_grayh, sigma=0.0))
    assert out.format.id == clip_grayh.format.id
    a = plane_to_ndarray(out.get_frame(3), 0, np.float16)
    b = plane_to_ndarray(cpu_node(clip_grayh).get_frame(3), 0, np.float16)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# Multi-plane self-consistency
# ---------------------------------------------------------------------------
#
# The per-entry caches (source ring, estimate stacks, witnesses) are separate
# tables now, so the request-order and parallel-load oracles are re-run on a
# color clip where three entries are live at once.


def _yuv420_clip():
    return vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)


def test_bm3d_color_parallel_load_matches_serial():
    """Three live entries must survive the deep parallel pipeline."""
    clip = _yuv420_clip()
    kwargs = dict(sigma=0.7, radius=2, bm_range=2, ps_range=1, block_step=4)
    par = eval_parallel(BM3D, clip, plane=1, **kwargs)
    ref = BM3D(clip, **kwargs)
    for n in range(clip.num_frames):
        d = par[n] - plane_to_ndarray(ref.get_frame(n), 1)
        assert np.abs(d).max() < 1e-5, f"parallel/serial chroma mismatch at frame {n}"


def test_bm3d_rgb_parallel_load_matches_serial():
    """RGB radius 0 runs fmParallel, so each frame needs its own OPP scratch.

    A shared three-plane scratch would be overwritten by a neighbour's
    aggregation between the writes and the output conversion.
    """
    clip = vs.core.resize.Bicubic(source_clip(), format=vs.RGBS, matrix_in_s="709")
    kwargs = dict(sigma=0.7, radius=0, bm_range=2, ps_range=1, block_step=4)
    ref = BM3D(clip, **kwargs)
    for plane in range(3):
        par = eval_parallel(BM3D, clip, plane=plane, dtype=np.float32, **kwargs)
        for n in range(clip.num_frames):
            serial = plane_to_ndarray(ref.get_frame(n), plane)
            d = par[n] - serial
            assert np.abs(d).max() < 1e-5, (
                f"parallel/serial RGB plane {plane} mismatch at frame {n}"
            )


def test_bm3d_color_parallel_load_repeated():
    """The per-entry reservation is atomic, so concurrent neighbours must drain.

    Reserving one entry at a time deadlocked roughly 40% of concurrent
    three-entry runs (see notes/BM3D.md): a frame could hold entry 0's slots
    while waiting for entry 1's, against the mirror image. Each round is a fresh
    node under eval_parallel's worker timeout, so a regression fails with a
    stuck-worker report instead of hanging the suite.
    """
    clip = _yuv420_clip().std.CropAbs(width=320, height=180)
    kwargs = dict(sigma=0.7, radius=2, bm_range=2, ps_range=1, block_step=4)
    for round_ in range(3):
        frames = eval_parallel(BM3D, clip, plane=2, timeout=120.0, **kwargs)
        assert all(np.isfinite(f).all() for f in frames), f"non-finite round {round_}"


def test_bm3d_color_deterministic():
    """Two runs must agree per plane (the atomic-order floor, ~3e-8)."""
    clip = _yuv420_clip()
    kwargs = dict(sigma=0.7, radius=2, bm_range=2, ps_range=1, block_step=4)
    a, b = BM3D(clip, **kwargs), BM3D(clip, **kwargs)
    for n in (0, 11, 23):
        for plane in range(3):
            d = plane_to_ndarray(a.get_frame(n), plane) - plane_to_ndarray(b.get_frame(n), plane)
            assert np.abs(d).max() < 1e-5, f"nondeterministic plane {plane} at frame {n}"


@pytest.mark.parametrize("clip", ["yuv420ps", "yuv444ps", "rgbs"])
def test_bm3d_color_frame_request_order_matches_serial(clip):
    """Every request order must reproduce the serial run on a color clip."""
    assert_temporal_order_consistent(
        "BM3D",
        {"sigma": 0.7, "radius": 2, "bm_range": 2, "ps_range": 1, "block_step": 4},
        tol=1e-5,
        nframes=12,
        clip=clip,
        timeout=300,
    )


def test_bm3d_joint_frame_request_order_matches_serial():
    """The joint entry's three planes share one slot and one witness table."""
    assert_temporal_order_consistent(
        "BM3D",
        {
            "sigma": [0.7, 0.7, 0.7],
            "radius": 2,
            "bm_range": 2,
            "ps_range": 1,
            "block_step": 4,
            "chroma": 1,
        },
        tol=1e-5,
        nframes=12,
        clip="yuv444ps",
        timeout=300,
    )


def test_bm3d_short_per_plane_arrays_repeat_the_last_entry(clip_gray16):
    """A one-element per-plane array must equal the fully spelled-out one."""
    short = BM3D(
        clip_gray16,
        sigma=[0.7],
        block_step=[4],
        bm_range=[16],
        ps_num=[2],
        ps_range=[7],
        radius=0,
    )
    full = BM3D(
        clip_gray16,
        sigma=[0.7, 0.7, 0.7],
        block_step=[4, 4, 4],
        bm_range=[16, 16, 16],
        ps_num=[2, 2, 2],
        ps_range=[7, 7, 7],
        radius=0,
    )
    for n in (0, 11):
        a = plane_to_ndarray(short.get_frame(n), 0, np.uint16).astype(np.int32)
        b = plane_to_ndarray(full.get_frame(n), 0, np.uint16).astype(np.int32)
        assert np.abs(a - b).max() <= 1, f"short array changed frame {n}"


def test_bm3d_chroma_requires_color_input(clip_gray16):
    """chroma=True is the reference's joint entry and needs YUV444, not Gray."""
    with pytest.raises(vs.Error, match="YUV444"):
        vs.core.vsfeel.BM3D(clip_gray16, sigma=0.7, chroma=1)


@pytest.mark.parametrize("value", [-1, 128])
def test_bm3d_rejects_extractor_exp_outside_range(clip_grays, value):
    with pytest.raises(vs.Error, match="extractor_exp"):
        vs.core.vsfeel.BM3D(clip_grays, sigma=0.7, extractor_exp=value)
