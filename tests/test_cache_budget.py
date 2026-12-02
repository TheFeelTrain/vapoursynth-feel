"""The cache capacity BM3D, WNNM and DFTTest share within one graph.

Each of them keeps an optional persistent cache and sizes it against a fraction
of the core's VRAM allowance, which bounds one instance and not a graph. The
optional caches draw on one shared capacity (three quarters of the allowance,
`VSFEEL_CACHE_BUDGET` lowers it), so several cached filters in one graph plan a
smaller cache instead of adding up.

The regressions pinned here are the ones the per-filter sizing cannot catch: an
instance that plans exactly as it would alone while a sibling holds the same
capacity (the ledger not consulted), a claim that is not released when its
filter is destroyed (every later graph in the process plans smaller), and a
dropped cache that changes output (a cache is a performance structure, not part
of the result).

Run from the repository root:  tools/test.sh tests/test_cache_budget.py -q
"""

import os
import re
import subprocess
import sys

import numpy as np

from conftest import CLIP_PATH, CLIP_FRAMES

# One 1080p16 4:2:0 frame is ~5.9 MiB, so BM3D's forty finished frames want
# ~236 MiB: this covers the first instance and forces the ones after it to give
# way, on any card whose allowance is above a gigabyte.
_TIGHT = 320 << 20

_PLAN_SCRIPT = r"""
import sys

import vapoursynth as vs

core = vs.core
count = int(sys.argv[1])
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=1)
node = clip
for _ in range(count):
    node = core.vsfeel.BM3D(node, radius=3)
node.get_frame(0)
"""

_RELEASE_SCRIPT = r"""
import gc

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=1)


def build():
    node = core.vsfeel.BM3D(clip, radius=3)
    node.get_frame(0)
    return node


first = build()
del first
gc.collect()
second = build()
second.get_frame(0)
"""

# DFTTest's staged-source ring is a copy cache, so it is the one optional cache
# whose removal must be invisible in the output.
_RING_SCRIPT = r"""
import ctypes
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
clip = core.bs.VideoSource(sys.argv[1])
clip = core.std.Trim(clip, first=0, length=int(sys.argv[2]))
clip = core.resize.Bicubic(clip, format=vs.YUV420P16)
node = core.vsfeel.DFTTest(clip, tbsize=3, sigma=10.0)
node = core.std.GPUDownload(clip=node)
frame = node.get_frame(0)
planes = {}
for p in range(frame.format.num_planes):
    w, h = frame.width, frame.height
    if p:
        w, h = (w + 1) // 2, (h + 1) // 2
    view = np.ctypeslib.as_array(
        ctypes.cast(frame.get_read_ptr(p), ctypes.POINTER(ctypes.c_uint8)),
        shape=(h, frame.get_stride(p)),
    )
    planes[f"p{p}"] = view[:, : w * 2].copy()
np.savez(sys.argv[3], **planes)
"""

# One of each filter in creation order: exercises the cross-filter ledger and
# the WNNM true-up (the centre ring hands its halved excess to the rings
# claimed after it) rather than three copies of the same claim size.
_MIXED_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1280, height=720, format=vs.YUV420P16, length=5)
node = core.vsfeel.BM3D(clip, radius=1)
node = core.vsfeel.WNNM(node, radius=2)
node = core.vsfeel.DFTTest(node, tbsize=3, sigma=5.0)
node.get_frame(0)
"""

# WNNM's caches are performance structures like DFTTest's ring: dropping them
# must leave the frame bit-identical.
_WNNM_RING_SCRIPT = r"""
import ctypes
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
clip = core.bs.VideoSource(sys.argv[1])
clip = core.std.Trim(clip, first=0, length=8)
clip = core.resize.Bicubic(clip, format=vs.YUV420P16)
node = core.vsfeel.WNNM(clip, sigma=3.0, radius=2)
node = core.std.GPUDownload(clip=node)
frame = node.get_frame(4)
planes = {}
for p in range(frame.format.num_planes):
    w, h = frame.width, frame.height
    if p:
        w, h = (w + 1) // 2, (h + 1) // 2
    view = np.ctypeslib.as_array(
        ctypes.cast(frame.get_read_ptr(p), ctypes.POINTER(ctypes.c_uint8)),
        shape=(h, frame.get_stride(p)),
    )
    planes[f"p{p}"] = view[:, : w * 2].copy()
np.savez(sys.argv[2], **planes)
"""

_TEN_DFTTEST_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
# Small frames on purpose: the assertion is about ring counts under a roomy
# capacity, so keep the footprint (~3 MiB per ring) fittable on a small card.
clip = core.std.BlankClip(width=640, height=360, format=vs.YUV420P16, length=5)
node = clip
for _ in range(10):
    node = core.vsfeel.DFTTest(node, tbsize=3, sigma=5.0)
node.get_frame(0)
"""

_ZERO_GRANT_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=1)
node = core.vsfeel.BM3D(clip, radius=3)
node.get_frame(0)
"""

# The MATCHTRACE range check runs after the finished-frame cache is claimed,
# so a bad trace fails creation with capacity held: the release path is what
# hands it back to the next graph in the process.
_FAILED_CREATE_SCRIPT = r"""
import os
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=1)
os.environ["VSFEEL_BM3D_MATCHTRACE"] = "99999,0,0"
try:
    node = core.vsfeel.BM3D(clip, radius=3)
    node.get_frame(0)
    print("UNEXPECTED_SUCCESS")
except vs.Error:
    print("EXPECTED_FAILURE")
del os.environ["VSFEEL_BM3D_MATCHTRACE"]
node = core.vsfeel.BM3D(clip, radius=3)
node.get_frame(0)
"""


def _run(script, *args, env=None):
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        env={**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **(env or {})},
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stderr


def _emitted_caps(stderr, count):
    """The finished-frame cache depth each BM3D instance planned, in order."""
    caps = [int(m) for m in re.findall(r"\(budget=[^)]*emitted_cap=(\d+)\)", stderr)]
    assert len(caps) == count, stderr[-2000:]
    return caps


def _wnnm_caches(stderr):
    """The (centre, estimate) cache flags each WNNM instance planned, in order."""
    return [
        (int(m[0]), int(m[1]))
        for m in re.findall(r"cache=(\d) ring=\d+ ring=[\d.]+ MiB; est=(\d)", stderr)
    ]


def _dfttest_rings(stderr):
    """The staged-source ring slot counts, in creation order."""
    return [int(m) for m in re.findall(r"staged-source ring: (\d+) slots", stderr)]


def test_later_instances_plan_smaller_than_they_would_alone():
    """Three cached instances under a shared capacity must not each take a full
    per-instance plan."""
    alone = _emitted_caps(_run(_PLAN_SCRIPT, "3"), 3)
    shared = _emitted_caps(_run(_PLAN_SCRIPT, "3", env={"VSFEEL_CACHE_BUDGET": str(_TIGHT)}), 3)
    # With the capacity to themselves the three plan identically: nothing else
    # bounds them.
    assert len(set(alone)) == 1, alone
    # Under the shared capacity the earlier instances keep their plan and the
    # later ones give way to them, in order.
    assert shared == sorted(shared, reverse=True), (alone, shared)
    assert shared[0] > shared[2], (alone, shared)
    assert sum(shared) < sum(alone), (alone, shared)


def test_a_claim_is_released_with_its_filter():
    """A destroyed filter must give its capacity back: a second build in the
    same process has to plan what the first one did."""
    caps = _emitted_caps(_run(_RELEASE_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(_TIGHT)}), 2)
    assert caps[0] == caps[1], caps


def test_a_dropped_cache_does_not_change_output(tmp_path):
    """A cache the graph cannot afford must leave the frame bit-identical, and
    the arm that lost it must be the one that took the fallback."""
    ring = {}
    for name, budget in (("roomy", None), ("tight", 1 << 20)):
        env = {"VSFEEL_DFT_STAGE": "1", "VSFEEL_DFTTEST_TRACE": "1"}
        if budget is not None:
            env["VSFEEL_CACHE_BUDGET"] = str(budget)
        out = tmp_path / f"{name}.npz"
        stderr = _run(_RING_SCRIPT, CLIP_PATH, str(CLIP_FRAMES), str(out), env=env)
        ring[name] = bool(re.search(r"staged-source ring: \d+ slots", stderr))
        with np.load(out) as saved:
            frames = {key: saved[key] for key in saved.files}
        if name == "roomy":
            roomy = frames
        else:
            assert roomy.keys() == frames.keys()
            for key, a in roomy.items():
                assert np.array_equal(a, frames[key]), key

    assert ring["roomy"], "the roomy arm did not use the staged-source ring"
    assert not ring["tight"], "the tight arm did not fall back"


def test_mixed_graph_shares_one_capacity():
    """BM3D, WNNM and DFTTest in one graph draw on the same capacity."""
    env = {"VSFEEL_DFT_STAGE": "1", "VSFEEL_DFTTEST_TRACE": "1"}
    roomy = _run(_MIXED_SCRIPT, env=env)
    env_tight = dict(env, VSFEEL_CACHE_BUDGET=str(_TIGHT))
    tight = _run(_MIXED_SCRIPT, env=env_tight)
    # The roomy graph fits everything: full BM3D cache, both WNNM caches and
    # the DFTTest ring.
    assert _emitted_caps(roomy, 1) == [40], roomy[-2000:]
    assert _wnnm_caches(roomy) == [(1, 1)], roomy[-2000:]
    assert len(_dfttest_rings(roomy)) == 1, roomy[-2000:]
    # The tight graph still builds, and at least one cache gives way. The
    # WNNM true-up matters here: the centre ring's halved excess is what the
    # source and estimate rings claimed after it are sized against.
    assert _emitted_caps(tight, 1)[0] <= 40, tight[-2000:]
    tight_caches = _wnnm_caches(tight)
    assert len(tight_caches) == 1, tight[-2000:]
    assert (
        _emitted_caps(tight, 1)[0] < 40 or tight_caches[0] != (1, 1) or not _dfttest_rings(tight)
    ), tight[-2000:]


def test_wnnm_dropped_caches_do_not_change_output(tmp_path):
    """WNNM with no affordable cache must match the cached frame to a code.

    Unlike DFTTest's staged-source ring (a pure copy cache), the WNNM rings
    memoize solved values the fallback recomputes in a different regrouping,
    so the suite's usual one-code bound applies, not bit-identity.
    """
    ring = {}
    for name, budget in (("roomy", None), ("tight", 1 << 20)):
        env = {}
        if budget is not None:
            env["VSFEEL_CACHE_BUDGET"] = str(budget)
        out = tmp_path / f"wnnm-{name}.npz"
        stderr = _run(_WNNM_RING_SCRIPT, CLIP_PATH, str(out), env=env)
        caches = _wnnm_caches(stderr)
        assert len(caches) == 1, stderr[-2000:]
        ring[name] = caches[0]
        with np.load(out) as saved:
            frames = {key: saved[key].astype(np.int32) for key in saved.files}
        if name == "roomy":
            roomy = frames
        else:
            assert roomy.keys() == frames.keys()
            for key, a in roomy.items():
                worst = int(abs(a - frames[key]).max())
                assert worst <= 1, (key, worst)
    assert ring["roomy"] == (1, 1), ring
    assert ring["tight"] == (0, 0), ring


def test_ten_dfttest_keep_their_rings_when_roomy():
    """The user's 8-10 instance case: roomy capacity changes nothing."""
    env = {"VSFEEL_DFT_STAGE": "1", "VSFEEL_DFTTEST_TRACE": "1"}
    stderr = _run(_TEN_DFTTEST_SCRIPT, env=env)
    assert len(_dfttest_rings(stderr)) == 10, stderr[-2000:]


def test_zero_grant_disables_the_cache_but_stays_correct():
    """A 1 MiB capacity leaves no room for a 1080p finished frame: the cache
    goes to zero instead of failing creation."""
    env = {"VSFEEL_CACHE_BUDGET": str(1 << 20)}
    stderr = _run(_ZERO_GRANT_SCRIPT, env=env)
    assert _emitted_caps(stderr, 1) == [0], stderr[-2000:]


def test_failed_creation_hands_capacity_back():
    """A creation failure after the claim must release it: the next build in
    the same process plans as if the failure never happened."""
    proc = subprocess.run(
        [sys.executable, "-c", _FAILED_CREATE_SCRIPT],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "MANGOHUD": "0",
            "VSFEEL_DEBUG": "1",
            "VSFEEL_CACHE_BUDGET": str(_TIGHT),
        },
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "EXPECTED_FAILURE" in proc.stdout, (proc.stdout, proc.stderr[-2000:])
    assert "UNEXPECTED_SUCCESS" not in proc.stdout
    assert _emitted_caps(proc.stderr, 1) == [40], proc.stderr[-2000:]
