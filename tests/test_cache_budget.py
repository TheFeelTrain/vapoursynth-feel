"""The cache capacity BM3D, WNNM and DFTTest share within one graph.

Each of them keeps an optional persistent cache and sizes it against a fraction
of the core's VRAM allowance, which bounds one instance and not a graph. The
optional caches draw on one shared capacity (three quarters of the currently
available allowance, `VSFEEL_CACHE_BUDGET` lowers it), so several cached filters
in one graph plan a smaller cache instead of adding up.

How the file works: every script runs in a fresh interpreter, because the
ledger is process-global and a claim is made at filter creation, so most
scripts only build nodes and the few that assert pixels render frames.
`VSFEEL_DEBUG=1` (set by `_run`) turns on the creation banners the parsers
below read; the per-filter `*_TRACE` flags turn on the frame-path lines a
pressure test counts.

The regressions pinned here are the ones the per-filter sizing cannot catch: an
instance that plans exactly as it would alone while a sibling holds the same
capacity (the ledger not consulted), a claim that is not released when its
filter is destroyed (every later graph in the process plans smaller), and a
dropped cache that changes output (a cache is a performance structure, not part
of the result). They also cover the cache depth each filter claims: a spatial
BM3D has no finished-frame cache, a short clip cannot fill the full depth, a
grant that is not a whole number of frames hands the remainder back, a ring
planned smaller than its grant hands the difference to the next claim, and a
claim that departs stops constraining the graph. A creation that fails after
claiming must hand the capacity back, and a grant of zero must disable the
cache instead of failing creation. Last, a running cache must respond to a
lowered allowance: it shrinks under pressure, ignores drift, and regrows
after the cooldown, while a copy cache is retired without changing a sample.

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
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=64)
nodes = []
for _ in range(3):
    nodes.append(core.vsfeel.BM3D(clip, radius=3))
"""

# The second build shares the tight capacity with a live first one; the third
# is built after the first is destroyed, so it sees the released bytes.
_RELEASE_SCRIPT = r"""
import gc

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=64)


def build():
    return core.vsfeel.BM3D(clip, radius=3)


first = build()
second = build()
del first
gc.collect()
third = build()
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
        ctypes.cast(frame.get_read_ptr(p), ctypes.POINTER(ctypes.c_uint16)),
        shape=(h, frame.get_stride(p) // 2),
    )
    planes[f"p{p}"] = view[:, :w].copy()
np.savez(sys.argv[3], **planes)
"""

# One of each filter in creation order: exercises the cross-filter ledger
# rather than three copies of the same claim size.
_MIXED_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1280, height=720, format=vs.YUV420P16, length=5)
node = core.vsfeel.BM3D(clip, radius=1)
node = core.vsfeel.WNNM(node, radius=2)
node = core.vsfeel.DFTTest(node, tbsize=3, sigma=5.0)
node.get_frame(0)
"""

# 105 MiB funds the 22.4 MiB centre ring and leaves 82.6 MiB, too little for the
# 89.6 MiB estimate cache: the 10.5 MiB DFTTest ring behind them fits only because
# the ring handed back the difference between its grant and its bytes.
_TRUEUP_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1280, height=720, format=vs.YUV420P16, length=5)
node = core.vsfeel.WNNM(clip, sigma=3.0, radius=2)
node = core.vsfeel.DFTTest(node, tbsize=3, sigma=5.0)
"""

# WNNM's caches are performance structures like DFTTest's ring, but the
# fallback regroups the same arithmetic: dropping them must match to a code.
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
        ctypes.cast(frame.get_read_ptr(p), ctypes.POINTER(ctypes.c_uint16)),
        shape=(h, frame.get_stride(p) // 2),
    )
    planes[f"p{p}"] = view[:, :w].copy()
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
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=64)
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
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=64)
os.environ["VSFEEL_BM3D_MATCHTRACE"] = "99999,0,0"
try:
    node = core.vsfeel.BM3D(clip, radius=3)
    print("UNEXPECTED_SUCCESS")
except vs.Error:
    print("EXPECTED_FAILURE")
del os.environ["VSFEEL_BM3D_MATCHTRACE"]
node = core.vsfeel.BM3D(clip, radius=3)
"""

# 1080p16 4:2:0 luma plus both chroma planes, the unit BM3D's finished-frame
# cache is counted in (the stride probe reports unpadded strides here).
_FRAME_1080P16 = 1920 * 1080 * 2 + 2 * (960 * 540 * 2)

# A spatial instance never stores a finished frame, and four frames cannot fill
# a forty-frame cap: nothing here should take capacity from the temporal one.
_SPATIAL_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=4)
spatial = [core.vsfeel.BM3D(clip, radius=0) for _ in range(2)]
temporal = core.vsfeel.BM3D(clip, radius=3)
"""

# The large clip's grant is 9.5 frames; the surplus must reach the small clip,
# whose whole 16-frame cache is under one tenth of it.
_REMAINDER_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
big = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=16)
small = core.std.BlankClip(width=320, height=180, format=vs.YUV420P16, length=16)
first = core.vsfeel.BM3D(big, radius=3)
second = core.vsfeel.BM3D(small, radius=3)
"""

# The first instance is built while the allowance is low, the second after it is
# restored, and the third after the first is destroyed.
_DEPARTED_SCRIPT = r"""
import gc
import os
import sys

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=12)
os.environ["VSFEEL_CACHE_BUDGET"] = sys.argv[1]
first = core.vsfeel.BM3D(clip, radius=3)
del os.environ["VSFEEL_CACHE_BUDGET"]
second = core.vsfeel.BM3D(clip, radius=3)
del first
gc.collect()
third = core.vsfeel.BM3D(clip, radius=3)
"""

# A 12-frame plan is ~71 MiB. Dropping the allowance by 1.5% is drift and must
# not resize; 16 MiB is material. Restoring it regrows only after the cooldown.
_PRESSURE_SCRIPT = r"""
import os
import sys
import time

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=12)
node = core.vsfeel.BM3D(clip, radius=3)
node.get_frame(0)
os.environ["VSFEEL_CACHE_BUDGET"] = str(70 << 20)
for f in (1, 2):
    node.get_frame(f)
os.environ["VSFEEL_CACHE_BUDGET"] = sys.argv[1]
for f in (3, 4):
    node.get_frame(f)
del os.environ["VSFEEL_CACHE_BUDGET"]
time.sleep(1.1)
node.get_frame(5)
"""

# The other pressure input: the core itself filling the allowance.
_ALLOCATION_PRESSURE_SCRIPT = r"""
import os

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420P16, length=12)
node = core.vsfeel.BM3D(clip, radius=3)
node.get_frame(0)
os.environ["VSFEEL_CACHE_ALLOCATED"] = str(1 << 40)
node.get_frame(1)
"""

# The staged-source ring is a pure copy cache: retiring it under pressure must
# leave every sample unchanged.
_DFT_PRESSURE_SCRIPT = r"""
import ctypes
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
clip = core.bs.VideoSource(sys.argv[1])
clip = core.std.Trim(clip, first=0, length=6)
clip = core.resize.Bicubic(clip, width=320, height=180, format=vs.YUV420P16)
node = core.std.GPUDownload(clip=core.vsfeel.DFTTest(clip, tbsize=3, sigma=10.0))
planes = {}
for f in range(4):
    if f == 1 and len(sys.argv) > 3 and sys.argv[3]:
        os.environ["VSFEEL_CACHE_BUDGET"] = sys.argv[3]
    frame = node.get_frame(f)
    for p in range(frame.format.num_planes):
        w, h = frame.width, frame.height
        if p:
            w, h = (w + 1) // 2, (h + 1) // 2
        view = np.ctypeslib.as_array(
            ctypes.cast(frame.get_read_ptr(p), ctypes.POINTER(ctypes.c_uint16)),
            shape=(h, frame.get_stride(p) // 2),
        )
        planes[f"f{f}p{p}"] = view[:, :w].copy()
np.savez(sys.argv[2], **planes)
"""

# WNNM's f32 source ring only exists on the staged f32 path, and like DFTTest's
# ring it holds copies: its retirement must not move a sample beyond atomics.
_WNNM_PRESSURE_SCRIPT = r"""
import ctypes
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
clip = core.bs.VideoSource(sys.argv[1])
clip = core.std.Trim(clip, first=0, length=6)
clip = core.resize.Bicubic(clip, width=320, height=180, format=vs.GRAYS)
node = core.std.GPUDownload(clip=core.vsfeel.WNNM(clip, sigma=3.0, radius=2))
planes = {}
for f in range(5):
    if f == 1 and len(sys.argv) > 3 and sys.argv[3]:
        os.environ["VSFEEL_CACHE_BUDGET"] = sys.argv[3]
    frame = node.get_frame(f)
    view = np.ctypeslib.as_array(
        ctypes.cast(frame.get_read_ptr(0), ctypes.POINTER(ctypes.c_float)),
        shape=(frame.height, frame.get_stride(0) // 4),
    )
    planes[f"f{f}"] = view[:, : frame.width].copy()
np.savez(sys.argv[2], **planes)
# The budget recovers while the first instance lives: a new one gets its ring.
os.environ.pop("VSFEEL_CACHE_BUDGET", None)
core.vsfeel.WNNM(clip, sigma=3.0, radius=2)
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
    alone = _emitted_caps(_run(_PLAN_SCRIPT), 3)
    shared = _emitted_caps(_run(_PLAN_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(_TIGHT)}), 3)
    # With the capacity to themselves the three plan identically: nothing else
    # bounds them.
    assert len(set(alone)) == 1, alone
    # Under the shared capacity the earlier instances keep their plan and the
    # later ones give way to them, in order.
    assert shared == sorted(shared, reverse=True), (alone, shared)
    assert shared[0] > shared[2], (alone, shared)
    assert sum(shared) < sum(alone), (alone, shared)


def test_a_claim_is_released_with_its_filter():
    """A live claim must bound the next build, and destroying it must hand the
    capacity back: the third build plans as if the first never existed."""
    caps = _emitted_caps(_run(_RELEASE_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(_TIGHT)}), 3)
    assert caps[1] < caps[0], caps
    assert caps[2] == caps[0], caps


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
    env_tight = dict(env, VSFEEL_CACHE_BUDGET=str(100 << 20))
    tight = _run(_MIXED_SCRIPT, env=env_tight)
    # The roomy graph fits everything: full BM3D cache, both WNNM caches and
    # the DFTTest ring.
    assert _emitted_caps(roomy, 1) == [5], roomy[-2000:]
    assert _wnnm_caches(roomy) == [(1, 1)], roomy[-2000:]
    assert len(_dfttest_rings(roomy)) == 1, roomy[-2000:]
    # The tight graph still builds, and at least one of the caches behind
    # BM3D gives way (which one depends on the ring sizes). BM3D claims first
    # and its five frames fit, so it keeps its plan.
    assert _emitted_caps(tight, 1) == [5], tight[-2000:]
    tight_caches = _wnnm_caches(tight)
    assert len(tight_caches) == 1, tight[-2000:]
    assert tight_caches[0] != (1, 1) or not _dfttest_rings(tight), tight[-2000:]


def test_a_claim_sized_under_its_grant_funds_the_next_filter():
    """A ring planned smaller than its grant must hand the difference back,
    and one that plans nothing must release: otherwise every filter created
    after them is starved."""
    env = {
        "VSFEEL_DFT_STAGE": "1",
        "VSFEEL_DFTTEST_TRACE": "1",
        "VSFEEL_CACHE_BUDGET": str(105 << 20),
    }
    stderr = _run(_TRUEUP_SCRIPT, env=env)
    # The centre ring fits and keeps the cache; the estimate cache does not and
    # releases its grant, which is what leaves the DFTTest ring its 10.5 MiB.
    assert _wnnm_caches(stderr) == [(1, 0)], stderr[-2000:]
    assert len(_dfttest_rings(stderr)) == 1, stderr[-2000:]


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


def test_a_zero_grant_disables_the_cache_without_failing_creation():
    """A 1 MiB capacity leaves no room for a 1080p finished frame: the cache
    goes to zero instead of failing creation, and the frame path runs at cap
    zero. That the missing cache does not change output is test_bm3d's job:
    its request-order test serves revisited frames from this cache."""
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
    # The script prints exactly one line naming which build happened.
    assert proc.stdout.strip() == "EXPECTED_FAILURE", (proc.stdout, proc.stderr[-2000:])
    assert _emitted_caps(proc.stderr, 1) == [40], proc.stderr[-2000:]


def _emitted_changes(stderr):
    """The finished-frame cap changes the frame path reported, as (new, old)."""
    return [
        (int(new), int(old)) for new, old in re.findall(r"emitted_cap=(\d+) \(was (\d+)\)", stderr)
    ]


def test_spatial_and_short_clips_claim_only_what_they_use():
    """A spatial BM3D has no finished-frame cache to fill, and a four-frame clip
    cannot fill a forty-frame cap: neither may reserve capacity a later temporal
    instance could use."""
    stderr = _run(_SPATIAL_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(64 << 20)})
    assert _emitted_caps(stderr, 3) == [0, 0, 4], stderr[-2000:]


def test_a_whole_frame_grant_hands_back_the_remainder():
    """A budget of 9.5 frames must give the unused half frame to the next claim:
    rounding the grant down to whole frames without returning the difference
    starves a smaller filter built afterwards."""
    budget = 9 * _FRAME_1080P16 + _FRAME_1080P16 // 2
    stderr = _run(_REMAINDER_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(budget)})
    assert _emitted_caps(stderr, 2) == [9, 16], stderr[-2000:]


def test_a_departed_instance_stops_constraining_the_graph():
    """A filter built while the allowance was low must not keep the capacity low
    for the filters that stay live: destroying it restores their plan."""
    stderr = _run(_DEPARTED_SCRIPT, str(80 << 20))
    caps = _emitted_caps(stderr, 3)
    assert caps[0] == 12, caps
    assert caps[1] < caps[0], caps
    assert caps[2] == caps[0], caps


def test_a_zero_grant_instance_stops_pinning_capacity_after_release():
    """A request that receives nothing still participates in the ledger, so that
    destroying it hands its allowance back instead of pinning the graph."""
    stderr = _run(_DEPARTED_SCRIPT, str(1 << 20))
    caps = _emitted_caps(stderr, 3)
    assert caps[:2] == [0, 0], caps
    assert caps[2] == 12, caps


def test_a_running_cache_shrinks_and_regrows_under_pressure():
    """A lowered allowance must resize an existing cache, drift within the
    hysteresis band must not, and the cap must regrow after the cooldown."""
    env = {"VSFEEL_CACHE_POLL_MS": "0", "VSFEEL_BM3D_TRACE": "1"}
    stderr = _run(_PRESSURE_SCRIPT, str(16 << 20), env=env)
    assert _emitted_changes(stderr) == [(2, 12), (12, 2)], stderr[-2000:]


def test_a_cache_responds_to_the_cores_own_allocation():
    """A graph that has already allocated the allowance (another filter, or
    another process's driver budget) must retire an existing cache too."""
    env = {"VSFEEL_CACHE_POLL_MS": "0", "VSFEEL_BM3D_TRACE": "1"}
    stderr = _run(_ALLOCATION_PRESSURE_SCRIPT, env=env)
    assert _emitted_changes(stderr) == [(0, 12)], stderr[-2000:]


def test_retiring_the_dfttest_ring_does_not_change_output(tmp_path):
    """The staged-source ring is a copy cache, so a pressure retirement must
    leave every sample bit-identical to the run that kept it."""
    frames = {}
    retired = {}
    env = {
        "VSFEEL_CACHE_POLL_MS": "0",
        "VSFEEL_DFT_STAGE": "1",
        "VSFEEL_DFTTEST_TRACE": "1",
    }
    for name, budget in (("roomy", ""), ("tight", str(64 << 10))):
        out = tmp_path / f"dft-pressure-{name}.npz"
        stderr = _run(_DFT_PRESSURE_SCRIPT, CLIP_PATH, str(out), budget, env=env)
        retired[name] = "retired under memory pressure" in stderr
        with np.load(out) as saved:
            frames[name] = {key: saved[key] for key in saved.files}
    assert not retired["roomy"], "the roomy arm retired its ring"
    assert retired["tight"], "the tight arm did not retire its ring"
    assert frames["roomy"].keys() == frames["tight"].keys()
    for key, roomy in frames["roomy"].items():
        assert np.array_equal(roomy, frames["tight"][key]), key


def test_retiring_the_wnnm_source_ring_does_not_change_output(tmp_path):
    """WNNM's f32 source ring is a copy cache too: dropping it under pressure
    must stay inside the suite's float tolerance for the same computation."""
    frames = {}
    retired = {}
    env = {
        "VSFEEL_CACHE_POLL_MS": "0",
        "VSFEEL_WNNM_STAGE": "1",
        "VSFEEL_WNNM_STAGECACHE": "1",
    }
    for name, budget in (("roomy", ""), ("tight", str(64 << 10))):
        out = tmp_path / f"wnnm-pressure-{name}.npz"
        stderr = _run(_WNNM_PRESSURE_SCRIPT, CLIP_PATH, str(out), budget, env=env)
        retired[name] = "source slot ring retired" in stderr
        assert "src ring=0.0" not in stderr, stderr
        with np.load(out) as saved:
            frames[name] = {key: saved[key] for key in saved.files}
    assert not retired["roomy"], "the roomy arm retired its ring"
    assert retired["tight"], "the tight arm did not retire its ring"
    assert frames["roomy"].keys() == frames["tight"].keys()
    for key, roomy in frames["roomy"].items():
        worst = float(np.abs(roomy.astype(np.float64) - frames["tight"][key]).max())
        assert worst <= 1e-6, (key, worst)
