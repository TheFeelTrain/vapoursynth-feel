"""The cache capacity BM3D and WNNM share within one graph.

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
after the cooldown.

Run from the repository root:  tools/test.sh tests/test_cache_budget.py -q
"""

import os
import re
import subprocess
import sys

import numpy as np

from conftest import CLIP_PATH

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

# Two filters in creation order: exercises the cross-filter ledger rather than
# copies of the same claim size.
_MIXED_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1280, height=720, format=vs.YUV420P16, length=5)
node = core.vsfeel.BM3D(clip, radius=1)
node = core.vsfeel.WNNM(node, radius=2)
node.get_frame(0)
"""

# WNNM's ring takes 10.5 MiB a frame here: under 90 MiB it plans eight frames, and
# BM3D's 3.3 MiB behind it fit only because it handed back the difference between
# its grant and its bytes.
_TRUEUP_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1280, height=720, format=vs.YUV420P16, length=5)
node = core.vsfeel.WNNM(clip, sigma=3.0, radius=2)
node = core.std.CropAbs(node, 640, 360)
node = core.vsfeel.BM3D(node, radius=1)
"""

# WNNM's ring is a performance structure, but a shorter one adds the same patches
# in another order: that must match to a code.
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


def _wnnm_rings(stderr):
    """The frames of temporal sums each WNNM instance keeps, in creation order."""
    return [int(m) for m in re.findall(r"; ring=(\d+) ring=", stderr)]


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


def test_mixed_graph_shares_one_capacity():
    """BM3D and WNNM in one graph draw on the same capacity."""
    roomy = _run(_MIXED_SCRIPT)
    tight = _run(_MIXED_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(100 << 20)})
    # The roomy graph fits everything: full BM3D cache and WNNM's whole ring.
    assert _emitted_caps(roomy, 1) == [5], roomy[-2000:]
    assert _wnnm_rings(roomy) == [9], roomy[-2000:]
    # The tight graph still builds, and WNNM's ring gives way. BM3D claims first
    # and its five frames fit, so it keeps its plan.
    assert _emitted_caps(tight, 1) == [5], tight[-2000:]
    assert _wnnm_rings(tight) == [8], tight[-2000:]


def test_a_claim_sized_under_its_grant_funds_the_next_filter():
    """A ring planned smaller than its grant must hand the difference back,
    otherwise every filter created after it is starved."""
    stderr = _run(_TRUEUP_SCRIPT, env={"VSFEEL_CACHE_BUDGET": str(90 << 20)})
    assert _wnnm_rings(stderr) == [8], stderr[-2000:]
    assert _emitted_caps(stderr, 1) == [5], stderr[-2000:]


def test_wnnm_short_ring_does_not_change_output(tmp_path):
    """WNNM with room for one frame's sums must match the full ring to a code: it
    adds the same patches in another order, so bit-identity does not apply."""
    ring = {}
    for name, budget in (("roomy", None), ("tight", 1 << 20)):
        env = {}
        if budget is not None:
            env["VSFEEL_CACHE_BUDGET"] = str(budget)
        out = tmp_path / f"wnnm-{name}.npz"
        stderr = _run(_WNNM_RING_SCRIPT, CLIP_PATH, str(out), env=env)
        rings = _wnnm_rings(stderr)
        assert len(rings) == 1, stderr[-2000:]
        ring[name] = rings[0]
        with np.load(out) as saved:
            frames = {key: saved[key].astype(np.int32) for key in saved.files}
        if name == "roomy":
            roomy = frames
        else:
            assert roomy.keys() == frames.keys()
            for key, a in roomy.items():
                worst = int(abs(a - frames[key]).max())
                assert worst <= 1, (key, worst)
    assert ring == {"roomy": 9, "tight": 1}


def test_env_flag_false_is_disabled():
    """`VAR=false` must disable a flag like an unset one, not enable it."""
    for value, ring in (("false", 9), ("1", 1)):
        stderr = _run(_MIXED_SCRIPT, env={"VSFEEL_WNNM_NOCACHE": value})
        assert _wnnm_rings(stderr) == [ring], (value, stderr[-2000:])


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
