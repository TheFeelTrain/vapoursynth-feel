"""Device capability checks: workgroup memory and the VRAM budget.

The plugin requires Vulkan 1.4, which guarantees 256 invocations per compute
workgroup (Roapmap 2022: `maxComputeWorkGroupInvocations` 256 and
`maxComputeWorkGroupSize` 256x256x64, where core Vulkan only requires 128), but
only 16 KiB of workgroup memory, while several kernels ask for up to 18 KiB.
Every pipeline is therefore measured against the device before it is created,
and a device that cannot host one gets an error naming the kernel rather than a
failure out of vkCreateComputePipelines.

The allocation targets that *are* tuning (EEDI3's batch, DFTTest's ring) are
the values measured on the RX 7900 XTX, each capped by the core's VRAM eviction
limit, so a device with a smaller allowance gets smaller allocations instead of
the tuned ones.

No GPU in the test box is that small, so the checks are exercised by forcing the
device limits down through the knobs the plugin reads (VSFEEL_LIMIT_SHARED_MEMORY,
VSFEEL_LIMIT_STORAGE_RANGE, VSFEEL_LIMIT_VRAM_BUDGET). Those are read once per
process when the core's device is brought up, so each case runs in its own
subprocess. `VSFEEL_LIMIT_INVOCATIONS` is not one of them: the 256-invocation
floor is a Vulkan 1.4 guarantee, so a smaller value would test a device no
supported driver reports.

Run from the repository root:  tools/test.sh tests/test_device_limits.py -q
"""

import json
import os
import re
import subprocess
import sys

import pytest

from conftest import COMPARE_PRELUDE, CLIP_PATH, run_compare_subprocess

# Every filter the limit cases build, including the ones a 16 KiB or a
# 128-invocation device can still host.
_LIMITS_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import hashlib
import json
import sys

import vapoursynth as vs

core = vs.core
spec = json.loads(sys.argv[1])
src = core.bs.VideoSource(spec["source"])
clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                          bits=32, fulls=True, fulld=True)
clip_large = core.resize.Bicubic(clip, width=1920, height=1080,
                                 format=vs.GRAYS)
clip16 = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                            bits=16, fulls=True, fulld=True)
clip10 = core.resize.Bicubic(core.std.Trim(src, first=0, length=8),
                             format=vs.YUV420P10)


def build(name, params):
    if name == "nnedi3":
        return core.vsfeel.NNEDI3(clip, field=1, **params)
    if name == "nnedi3_large":
        return core.vsfeel.NNEDI3(clip_large, field=1, **params)
    if name == "eedi3":
        return core.vsfeel.EEDI3(clip, field=1, **params)
    if name == "eedi3h":
        return core.vsfeel.EEDI3H(clip, field=1, **params)
    if name == "eedi3aa":
        # AA runs a vertical and a transposed horizontal pass; both have their own
        # plane geometry and therefore their own folded grids.
        return core.vsfeel.EEDI3AA(clip, field=2, **params)
    if name == "bm3d":
        return core.vsfeel.BM3D(clip, **params)
    if name == "dfttest":
        return core.vsfeel.DFTTest(clip, **params)
    if name == "nlmeans":
        return core.vsfeel.NLMeans(clip, **params)
    if name == "bilateral":
        kwargs = {"sigma_spatial": 6.0, "sigma_color": 0.1}
        kwargs.update(params)
        return core.vsfeel.Bilateral(clip, **kwargs)
    if name == "gaussblur":
        return core.vsfeel.GaussBlur(clip, sigma=2.0)
    if name == "wnnm_u16":
        return core.vsfeel.WNNM(clip16, sigma=3.0, radius=0)
    if name == "wnnm":
        return core.vsfeel.WNNM(clip, sigma=3.0, radius=0, **params)
    if name == "box":
        return core.vsfeel.Box(clip)
    if name == "retinex":
        return core.vsfeel.Retinex(clip)
    if name == "deblock":
        # NVIDIA's groups are 992 columns wide
        return core.vsfeel.Deblock(core.std.StackHorizontal([clip] * 4))
    if name == "dctfilter":
        return core.vsfeel.DCTFilter(clip, [1, 1, 0, 0, 0, 0, 0, 0])
    if name == "deblock_qed":
        return core.vsfeel.DeblockQED(clip)
    if name == "awarp":
        return core.vsfeel.AWarp(clip, clip)
    if name == "awarp_sharp":
        return core.vsfeel.AWarpSharp(clip)
    if name == "awarp_chroma":
        yuv = core.resize.Bicubic(src, format=vs.YUV420PS)
        return core.vsfeel.AWarp(yuv, yuv, planes=[1, 2])
    if name == "edging":
        return core.vsfeel.EdgeCleaner(clip)
    if name == "dering":
        return core.vsfeel.HQDering(clip)
    if name == "hysteresis":
        return core.vsfeel.Hysteresis(clip, clip)
    if name == "dehalo":
        return core.vsfeel.FineDehalo(clip)
    if name == "sharp":
        return core.vsfeel.FineSharp(clip)
    if name == "unsharpen":
        return core.vsfeel.Unsharpen(clip)
    if name == "unsharpen_given":
        return core.vsfeel.Unsharpen(clip, blur=clip)
    if name == "grainer":
        return core.vsfeel.Grainer(clip, 4)
    if name == "basedaa":
        return core.vsfeel.BasedAA(clip)
    if name == "analyse_many":
        return core.vsfeel.AnalyseMany(
            core.vsfeel.Super(clip10.std.GPUUpload(), blksize=16, overlap=8),
            radius=2)
    if name == "recalculate":
        sup = core.vsfeel.Super(clip10.std.GPUUpload(), blksize=32, overlap=16)
        return core.vsfeel.Recalculate(
            sup, core.vsfeel.AnalyseMany(sup, radius=2), blksize=16, overlap=8)
    if name == "analyse_many_refine":
        return core.vsfeel.AnalyseMany(
            core.vsfeel.Super(clip10.std.GPUUpload(), blksize=64, overlap=32),
            radius=2, refine=3, blksize=64, overlap=32)
    raise SystemExit("unknown filter %r" % name)


out = {}
for case in spec["cases"]:
    label = case["label"]
    try:
        node = cpu_node(build(case["filter"], case.get("params") or {}))
        frame = node.get_frame(spec.get("frame", 2))
        dtype = np.uint16 if frame.format.sample_type == vs.INTEGER else np.float32
        plane = read_plane(frame, 0, dtype)
        out[label] = {"sha1": hashlib.sha1(plane.tobytes()).hexdigest(),
                      "finite": bool(np.isfinite(plane.astype(np.float64)).all())}
    except Exception as exc:
        out[label] = {"error": "%s: %s" % (type(exc).__name__, exc)}
print("REF ok", flush=True)
print("RESULT " + json.dumps(out), flush=True)
"""
)

# Every filter the default-shape smoke test builds: one per entry point, with
# the formats each supports.
_DEFAULT_CASES = [
    "dfttest",
    "nlmeans",
    "eedi3",
    "eedi3h",
    "eedi3aa",
    "nnedi3",
    "bm3d",
    "wnnm_u16",
    "gaussblur",
    "bilateral",
]


def _run_limits(cases, env=None):
    """Run every case in a fresh process, optionally under a limit override."""
    spec = {"source": CLIP_PATH, "cases": cases}
    return run_compare_subprocess(_LIMITS_SCRIPT, [json.dumps(spec)], env=env or {})


def test_default_shapes_are_used_when_the_device_allows_them():
    """Every filter must create and produce a frame with no limit forced.

    `VSFEEL_LIMIT_INVOCATIONS` no longer has a case here: the plugin needs
    Vulkan 1.4, which guarantees the 256-invocation workgroups the remaining
    kernels use, so faking a 128-invocation device would only test a
    configuration no supported driver reports.
    """
    cases = [{"label": name, "filter": name} for name in _DEFAULT_CASES]
    res = _run_limits(cases)
    for case in cases:
        assert res[case["label"]].get("finite") is True, res[case["label"]]


# ---------------------------------------------------------------------------
# Tuned allocation targets vs the VRAM budget
# ---------------------------------------------------------------------------
#
# EEDI3's batch and DFTTest's ring are sized from targets measured on the
# RX 7900 XTX, and each is capped by the core's VRAM eviction limit. Both print
# what they chose under their own trace flag, so the cap is checked by running
# the same creation twice: once on the device's real budget, once with the knob
# forcing a smaller one. Creation only -- no frame is evaluated.

_BUDGET_SCRIPT = r"""
import sys

import vapoursynth as vs

core = vs.core
if sys.argv[1] == "eedi3":
    # 1080p with the graded mdis: one frame's scratch is tens of MiB, so a
    # forced budget smaller than that has to change the batch.
    clip = core.std.BlankClip(width=1920, height=1080, format=vs.GRAYS, length=3)
    core.vsfeel.EEDI3(clip, field=1, mdis=20)
elif sys.argv[1] == "eedi3_4k":
    # The geometry the batch knees were swept on: 2x2160p, luma only.
    clip = core.std.BlankClip(width=3840, height=2160, format=vs.GRAY16, length=3)
    core.vsfeel.EEDI3(clip, field=1, mdis=20)
elif sys.argv[1] == "eedi3aa":
    clip = core.std.BlankClip(width=1920, height=1080, format=vs.GRAYS, length=3)
    core.vsfeel.EEDI3AA(clip, field=3, mdis=20)
elif sys.argv[1] == "eedi3aa_4k":
    clip = core.std.BlankClip(width=3840, height=2160, format=vs.GRAY16, length=3)
    core.vsfeel.EEDI3AA(clip, field=3, mdis=20)
elif sys.argv[1] == "dfttest":
    # 1080p: the ring is capped by the frame's block rows at the default budget,
    # so the plan can only change if the budget does.
    clip = core.std.BlankClip(width=1920, height=1080, format=vs.GRAYS, length=3)
    core.vsfeel.DFTTest(clip)
"""


def _trace(which, env=None):
    """stderr of a creation run, with that filter's trace flag turned on."""
    if which in ("eedi3", "eedi3_4k", "eedi3aa", "eedi3aa_4k"):
        trace_flag = "VSFEEL_EEDI3_TRACE"
    else:
        trace_flag = "VSFEEL_DFTTEST_TRACE"
    run_env = {**os.environ, "MANGOHUD": "0", trace_flag: "1", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _BUDGET_SCRIPT, which],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stderr


def _planned_batch(cap, scratch):
    """The plan from the trace's own numbers: what the cap holds, up to 16."""
    return max(1, min(16, int(cap // scratch)))


def _eedi3_batch(stderr):
    """(cap MiB, scratch MiB, batch, cap source) from the batch plan line."""
    plan = re.search(
        r"batch cap=([\d.]+) MiB \(([^)]+)\) scratch=([\d.]+) MiB batch=(\d+)",
        stderr,
    )
    assert plan, stderr[-2000:]
    return (
        float(plan.group(1)),
        float(plan.group(3)),
        int(plan.group(4)),
        plan.group(2),
    )


def _dft_plan(stderr):
    """(target MiB, ring patch rows, stripes) from the creation plan line."""
    p = re.search(
        r"target ([\d.]+) MiB, ring (\d+) of \d+ patch rows "
        r"\([\d.]+ MiB\), (\d+) stripes",
        stderr,
    )
    assert p, stderr[-2000:]
    return float(p.group(1)), int(p.group(2)), int(p.group(3))


def test_dfttest_stripe_budget_is_bounded_by_the_vram():
    """A smaller budget means a smaller ring and more stripes, never other pixels."""
    target, ring, stripes = _dft_plan(_trace("dfttest"))
    assert target == 24.0, target

    half_target, half_ring, half_stripes = _dft_plan(
        _trace("dfttest", {"VSFEEL_DFTTEST_L2_TARGET": str(12 << 20)})
    )
    assert half_target == 12.0, half_target
    assert half_ring < ring, (ring, half_ring)
    assert half_stripes > stripes, (stripes, half_stripes)

    # A sixteenth of the VRAM allowance bounds it too.
    vram_target, vram_ring, vram_stripes = _dft_plan(
        _trace("dfttest", {"VSFEEL_LIMIT_VRAM_BUDGET": str(6 * 16 << 20)})
    )
    assert vram_target == 6.0, vram_target
    assert vram_ring < half_ring, (half_ring, vram_ring)
    assert vram_stripes > half_stripes, (half_stripes, vram_stripes)

    # A 640x360 plane is one stripe under any of those, so use a 2 MiB target
    # there to force three, and compare the frame.
    case = {"label": "dfttest", "filter": "dfttest"}
    default = _run_limits([case])
    small = _run_limits([case], {"VSFEEL_DFTTEST_L2_TARGET": str(2 << 20)})
    assert default["dfttest"].get("finite") is True, default["dfttest"]
    assert small["dfttest"].get("finite") is True, small["dfttest"]
    assert small["dfttest"]["sha1"] == default["dfttest"]["sha1"], (
        "the stripe budget changed pixels"
    )


def test_dfttest_ring_fits_a_small_storage_range():
    """A device whose buffer range is below the tuned plan runs a smaller ring.

    The ring is one buffer, so the budget is clamped by maxStorageBufferRange:
    before that clamp a device with a small range rejected the whole filter with
    "reduce the frame size" even though a plan with more stripes fits.
    """
    case = {"label": "dfttest", "filter": "dfttest"}
    default = _run_limits([case])
    tight = _run_limits([case], {"VSFEEL_LIMIT_STORAGE_RANGE": str(2 << 20)})
    assert tight["dfttest"].get("finite") is True, tight["dfttest"]
    assert tight["dfttest"]["sha1"] == default["dfttest"]["sha1"], (
        "the range-clamped plan changed pixels"
    )


def test_eedi3_batch_is_capped_by_the_vram_budget():
    """The batch is what the VRAM cap holds, never more, and one when nothing fits.

    The plan used to be a byte target (256 MiB) floored at two frames, which
    planned two frames at 2160p and six at 1080p f32; both are slower than what
    the cap holds. A cap that cannot host two frames must still run one frame per
    submission rather than overshoot.
    """
    cap, scratch, batch, source = _eedi3_batch(_trace("eedi3"))
    assert source in ("vram/12", "tuned"), source
    assert batch == _planned_batch(cap, scratch), (batch, cap, scratch)

    # Half a frame of cap: one frame per submission, not two.
    tiny = _eedi3_batch(_trace("eedi3", {"VSFEEL_EEDI3_SCRATCH_MB": str(int(scratch * 1.5))}))
    assert tiny[2] == 1, tiny
    assert tiny[0] == int(scratch * 1.5), tiny


@pytest.mark.parametrize("which, most", [("eedi3_4k", 448), ("eedi3aa_4k", 640)])
def test_eedi3_batch_is_smaller_on_an_rtx_4090(which, most):
    """That card gets much slower with more scratch memory in a batch."""
    card = {"VSFEEL_LIMIT_VENDOR_ID": str(0x10DE), "VSFEEL_LIMIT_COMPUTE_UNITS": "128"}
    cap, scratch, batch, _ = _eedi3_batch(_trace(which, card))
    assert 0 < cap <= most, cap
    assert batch == _planned_batch(cap, scratch), (batch, cap, scratch)


@pytest.mark.parametrize("which", ["eedi3_4k", "eedi3aa_4k"], ids=["eedi3", "eedi3aa"])
def test_batch_plan_follows_a_small_allowance(which):
    """A small allowance plans the frames its cap holds, not the clamp.

    The cap is at most a twelfth of the allowance, so 5 GiB hold eight 2160p
    EEDI3 frames less one (53.4 MiB each) but only three 2160p EEDI3AA ones
    (117 MiB): the plan has to follow the scratch, which is what a fixed target could
    not do. The core's own limit also moves with memory pressure, so the cap is
    an upper bound rather than an equality.
    """
    cap, scratch, batch, source = _eedi3_batch(
        _trace(which, {"VSFEEL_LIMIT_VRAM_BUDGET": str(5 << 30)})
    )
    assert source == "vram/12", source
    assert 0 < cap <= 5120 / 12 + 0.1, cap
    assert batch == _planned_batch(cap, scratch), (batch, cap, scratch)
    assert batch < 8, (batch, cap, scratch)


def test_eedi3aa_batch_scales_with_its_own_scratch():
    """EEDI3AA plans from its own frame size, not the single-stage one.

    AA's four sub-passes make its 2160p scratch 2x the vertical filter's, so at
    the same geometry and cap it must plan fewer frames. A plan that reused
    EEDI3's numbers would land on the same count here, which is the regression
    the old untested AA branch allowed. The cap is pinned with the scratch knob
    because the live allowance moves with memory pressure and can round both
    plans to the same batch.
    """
    fixed = {"VSFEEL_EEDI3_SCRATCH_MB": "300"}
    e_cap, e_scratch, e_batch, _ = _eedi3_batch(_trace("eedi3_4k", fixed))
    a_cap, a_scratch, a_batch, _ = _eedi3_batch(_trace("eedi3aa_4k", fixed))
    assert a_scratch > e_scratch, (a_scratch, e_scratch)
    assert a_batch == _planned_batch(a_cap, a_scratch), (a_batch, a_cap, a_scratch)
    assert a_batch < e_batch, (a_batch, e_batch, a_scratch, e_scratch)


def test_eedi3_scratch_budget_knob_moves_the_plan():
    """VSFEEL_EEDI3_SCRATCH_MB overrides the batch's scratch cap.

    The plan's only input is the cap, so the knob is the cap: a 40 MiB budget
    plans two of the 1080p f32 frames (15.3 MiB each) and 20 MiB plans one, which
    is how a sweep asks what a smaller device would choose.
    """
    cap, scratch, batch, _ = _eedi3_batch(_trace("eedi3"))
    assert batch == _planned_batch(cap, scratch), (batch, cap, scratch)

    cap, scratch, batch, source = _eedi3_batch(_trace("eedi3", {"VSFEEL_EEDI3_SCRATCH_MB": "40"}))
    assert source == "knob", source
    assert cap == 40.0, cap
    assert batch == _planned_batch(cap, scratch), (batch, cap, scratch)
    assert batch == 2, (batch, cap, scratch)

    _, _, lowered, _ = _eedi3_batch(_trace("eedi3", {"VSFEEL_EEDI3_SCRATCH_MB": "20"}))
    assert lowered == 1, lowered


def test_bilateral_auto_lds_gate_falls_back_to_the_plain_kernel():
    """The automatic LDS gate must drop to the plain kernel when even the
    smallest shared tile is over budget, exactly as an explicit
    use_shared_memory=False does.

    sigma_spatial=8 derives radius 24. The auto 32x16 block gives a
    (2*24+2*32)*(2*24+16)*4 = 28672 B two-column tile and a 20480 B one-column
    one; the shape search's floor is 4x8, whose one-column tile is
    (48+4)*(48+8)*4 = 11648 B. An 8192-byte limit admits none of them, so both
    runs below use the plain kernel and must agree bit-for-bit.
    """
    params = {"sigma_spatial": 8.0, "sigma_color": 0.15}
    auto = _run_limits(
        [{"label": "auto", "filter": "bilateral", "params": params}],
        {"VSFEEL_LIMIT_SHARED_MEMORY": "8192"},
    )
    plain = _run_limits(
        [
            {
                "label": "plain",
                "filter": "bilateral",
                "params": {**params, "use_shared_memory": False},
            }
        ],
        {"VSFEEL_LIMIT_SHARED_MEMORY": "8192"},
    )
    assert auto["auto"].get("finite") is True, auto["auto"]
    assert plain["plain"].get("finite") is True, plain["plain"]
    assert auto["auto"]["sha1"] == plain["plain"]["sha1"], (
        "the auto LDS gate did not select the plain kernel"
    )

    # Anti-vacuity: on the unconstrained device the same config takes the
    # shared kernel, whose wide-radius output differs from the plain one, so a
    # forced limit that changed nothing would leave these hashes equal.
    shared = _run_limits([{"label": "shared", "filter": "bilateral", "params": params}])
    assert shared["shared"].get("finite") is True, shared["shared"]
    assert shared["shared"]["sha1"] != plain["plain"]["sha1"], (
        "the forced LDS limit did not change the selected kernel"
    )


_BILATERAL_LDS_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=640, height=360, format=vs.GRAYS, length=3)
core.vsfeel.Bilateral(clip, sigma_spatial=8.0, sigma_color=0.15).get_frame(0)
"""


def _bilateral_lds(env=None):
    """The `lds=` of every bilateral pipeline that creation created.

    One pipeline per unique plane config, so the single number here names the
    kernel the gate selected: the two-column shared tile, the one-column one,
    or 0 for the plain gather.
    """
    run_env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _BILATERAL_LDS_SCRIPT],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [int(m) for m in re.findall(r"pipeline bilateral .* lds=(\d+)", proc.stderr)]


def test_bilateral_lds_gate_has_four_ordered_tiers():
    """R=24 with the auto 32x16 block pins every tier the gate can select.

    The two-column shared tile is 28672 B, the one-column one 20480 B, and the
    shape search's 4x8 floor gives 11648 B, so limits between them walk the
    tiers down instead of jumping to the ~4x slower plain kernel. Only a limit
    under the floor reaches plain: the tier no longer depends on vszipcl's own
    budget, since the clipped-border build serves the planes it filters plain.
    The pipeline's `lds=` is where the choice is observable, and the two-column
    kernel is worth ~16% (measured), so a silent regression to the fallback must
    fail here rather than only show up in the benchmark.
    """
    assert _bilateral_lds() == [28672], "the two-column tile is not the default"
    assert _bilateral_lds({"VSFEEL_LIMIT_SHARED_MEMORY": "24576"}) == [20480], (
        "a limit over the one-column tile but under the two-column one must "
        "select the one-column shared kernel"
    )
    assert _bilateral_lds({"VSFEEL_LIMIT_SHARED_MEMORY": "12288"}) == [11648], (
        "a limit under the auto shapes must halve the block to 4x8, not go plain"
    )
    assert _bilateral_lds({"VSFEEL_LIMIT_SHARED_MEMORY": "8192"}) == [0], (
        "a budget under every shared tile must select the plain kernel"
    )


# ---------------------------------------------------------------------------
# GaussBlur: the single pass' tile vs the guaranteed workgroup memory
# ---------------------------------------------------------------------------

_GAUSS_SCRIPT = r"""
import sys

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=int(sys.argv[2]), height=360, format=vs.GRAYS, length=3)
core.vsfeel.GaussBlur(clip, sigma=float(sys.argv[1]))
"""


def _gauss_lds(sigma, limit, width=640):
    """The `lds=` of every gaussblur pipeline that creation created.

    The single pass is one pipeline. Two passes are two, and the first of them
    uses no shared memory.
    """
    run_env = {
        **os.environ,
        "MANGOHUD": "0",
        "VSFEEL_DEBUG": "1",
        "VSFEEL_LIMIT_SHARED_MEMORY": str(limit),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _GAUSS_SCRIPT, str(sigma), str(width)],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [int(m) for m in re.findall(r"pipeline gaussblur .* lds=(\d+)", proc.stderr)]


def test_gaussblur_takes_two_passes_where_its_tile_does_not_fit():
    """The single pass wants up to 32 KiB; Vulkan guarantees 16.

    There only a narrow plane still fits. Anything else gets the two passes,
    with a horizontal tile that gives up rows and then lanes until it fits:
    sigma 50 under 8 KiB stands in for the widest kernels, which need both.
    """
    assert len(_gauss_lds(1.4, 16384, width=64)) == 1
    for sigma, limit in ((1.4, 16384), (20.0, 16384), (50.0, 16384), (50.0, 8192)):
        lds = sorted(_gauss_lds(sigma, limit))  # both compile at the same time
        assert len(lds) == 2 and lds[0] == 0, (sigma, limit, lds)
        assert 0 < lds[1] <= limit, (sigma, limit, lds)


# ---------------------------------------------------------------------------
# Dispatch grids and resource limits
# ---------------------------------------------------------------------------


def test_dispatch_grids_fold_into_y_when_x_is_small():
    """A grid wider than the device's X count must still cover every element.

    Vulkan guarantees only 65535 workgroups per dimension, and this box reports
    exactly that in Y while X is 2^32-1; the kernels fold a 1D grid into
    `ID.y * NumWorkGroups.x + ID.x` and the host (or the compaction, for the
    indirect predictor) sizes X and Y to match. Forcing X to 4 exercises both
    paths; anything the fold drops is a pixel the kernel never writes, so the
    digests have to match the unconstrained run exactly.
    """
    cases = [
        {"label": "nnedi3-direct", "filter": "nnedi3", "params": {"pscrn": 0}},
        {"label": "nnedi3-indirect", "filter": "nnedi3", "params": {"pscrn": 2}},
        {"label": "eedi3", "filter": "eedi3"},
        {"label": "eedi3h", "filter": "eedi3h"},
        {"label": "eedi3aa", "filter": "eedi3aa"},
    ]
    default = _run_limits(cases)
    folded = _run_limits(cases, {"VSFEEL_LIMIT_GRID_X": "4"})
    for case in cases:
        label = case["label"]
        assert default[label].get("finite") is True, default[label]
        assert folded[label].get("finite") is True, folded[label]
        assert folded[label]["sha1"] == default[label]["sha1"], label


def test_dispatch_grid_overflow_is_reported():
    """An element count that cannot fit X and Y must fail naming the kernel."""
    cases = [
        {"label": "nnedi3", "filter": "nnedi3", "params": {"pscrn": 0}},
        {"label": "eedi3", "filter": "eedi3"},
    ]
    res = _run_limits(cases, {"VSFEEL_LIMIT_GRID_X": "1", "VSFEEL_LIMIT_GRID_Y": "1"})
    for case in cases:
        err = res[case["label"]].get("error", "")
        assert "workgroups" in err and "1x1" in err, res[case["label"]]


def test_motion_search_dispatch_counts_match_the_paths_it_runs():
    """The check must count the lists Analyse and Recalculate really dispatch.

    Analyse works its lists off one head for every direction, 8 blocks a group;
    Recalculate's refine steps have a list per direction. The old count divided
    by Layout.blocks() instead, so it refused 640x360 radius 2 at 1500 groups
    even though no dispatch needs more than 1,738, and for blocks of 8 it
    counted half the groups a list can need. At 1500 groups and at 4,500 KiB
    the AnalyseMany batch also has to shrink, and the pixels must not change.
    """
    cases = [
        {"label": "analyse_many", "filter": "analyse_many"},
        {"label": "recalculate", "filter": "recalculate"},
        {"label": "analyse_many_refine", "filter": "analyse_many_refine"},
    ]
    default = _run_limits(cases)
    for case in cases:
        assert default[case["label"]].get("finite") is True, default[case["label"]]
    for env in (
        {"VSFEEL_LIMIT_GRID_X": "1500"},
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(4500 << 10)},
    ):
        limited = _run_limits(cases, env)
        for case in cases:
            label = case["label"]
            assert limited[label].get("finite") is True, limited[label]
            assert limited[label]["sha1"] == default[label]["sha1"], label
    # Four directions cannot fit even one at a time here: shrinking must stop
    # at one and report the real limit rather than loop or pass.
    too_low = _run_limits(
        [{"label": "analyse_many", "filter": "analyse_many"}],
        {"VSFEEL_LIMIT_GRID_X": "400"},
    )
    err = too_low["analyse_many"].get("error", "")
    assert "more than this device can dispatch" in err, too_low["analyse_many"]


def test_storage_buffer_range_limit_is_reported():
    """Every binding is VK_WHOLE_SIZE, so maxStorageBufferRange caps the buffer.

    BM3D's estimate cache is the filter that reaches it first (190 MiB at 1080p,
    over the 128 MiB core minimum), so a small forced range must come back as the
    buffer's size against the limit rather than a driver failure.
    """
    res = _run_limits(
        [{"label": "bm3d", "filter": "bm3d"}], {"VSFEEL_LIMIT_STORAGE_RANGE": str(1 << 20)}
    )
    err = res["bm3d"].get("error", "")
    assert "maxStorageBufferRange" in err and str(1 << 20) in err, res["bm3d"]


def test_dfttest_scratch_range_is_a_creation_error():
    """The planes and the block ring are checked before the first frame.

    The frame path rejects a plane it cannot bind too, but that would happen on
    every frame; creation must name the plane and the limit.
    """
    res = _run_limits(
        [{"label": "dfttest", "filter": "dfttest"}],
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(1 << 18)},
    )
    err = res["dfttest"].get("error", "")
    assert "plane 0" in err and "maxStorageBufferRange" in err, res["dfttest"]
    assert str(1 << 18) in err, res["dfttest"]


def test_awarp_mask_range_is_a_creation_error():
    """The chroma alone reads the mask's luma too, which is larger than all else."""
    res = _run_limits(
        [{"label": "awarp", "filter": "awarp_chroma"}],
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(512 << 10)},
    )
    err = res["awarp"].get("error", "")
    assert "the mask" in err and "maxStorageBufferRange" in err, res["awarp"]


def test_nnedi3_scratch_range_is_a_creation_error():
    """The list/indirect scratch is checked before the first frame.

    A 1080p field needs ~0.99 MiB; 512 KiB leaves the weight buffers (32 KiB at
    the default network) room and makes the per-frame scratch the first thing
    over the limit.
    """
    res = _run_limits(
        [{"label": "nnedi3", "filter": "nnedi3_large"}],
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(512 << 10)},
    )
    err = res["nnedi3"].get("error", "")
    assert "per-frame scratch" in err and "maxStorageBufferRange" in err, res["nnedi3"]
    assert str(512 << 10) in err, res["nnedi3"]


def test_nnedi3_scratch_is_budgeted_against_the_vram_allowance():
    """The list scratch must also fit an eighth of the VRAM allowance.

    1080p f32 at field=1 is a 540-row field: 480 * 540 * 4 = 0.99 MiB of list
    per in-flight frame, which the eighth of a 6 MiB allowance (768 KiB) cannot
    host. The range check passes there, so this is the allowance's own error and
    the same clip still renders at the device's real allowance.
    """
    case = [{"label": "nnedi3", "filter": "nnedi3_large"}]
    res = _run_limits(case, {"VSFEEL_LIMIT_VRAM_BUDGET": str(6 << 20)})
    err = res["nnedi3"].get("error", "")
    assert "per-frame scratch" in err and "VRAM allowance" in err, res["nnedi3"]
    assert "eighth" in err, res["nnedi3"]

    ok = _run_limits(case)
    assert ok["nnedi3"].get("finite") is True, ok["nnedi3"]


def test_nnedi3_output_plane_range_is_a_creation_error():
    """A doubled output plane no buffer can hold fails on the constructor.

    1080p f32 at field=1 writes a 1920x1080 output (8.29 MB) from a 1.04 MB
    scratch, so a 6 MiB range accepts the weights and the scratch and rejects
    the plane the predictor would write: the alternative is an allocation error
    on every get_frame.
    """
    res = _run_limits(
        [{"label": "nnedi3", "filter": "nnedi3_large"}],
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(6 << 20)},
    )
    err = res["nnedi3"].get("error", "")
    assert "output" in err and "maxStorageBufferRange" in err, res["nnedi3"]
    assert str(6 << 20) in err, res["nnedi3"]


# ---------------------------------------------------------------------------
# Per-frame scratch vs maxStorageBufferRange at creation
# ---------------------------------------------------------------------------
#
# These filters size one scratch buffer per frame. A device whose storage range
# cannot bind it used to create the filter and then fail every get_frame; the
# cases below only build, so the error has to come from the constructor.

_SCRATCH_RANGE_SCRIPT = r"""
import json
import sys

import vapoursynth as vs

core = vs.core


def build(case):
    clip = core.std.BlankClip(
        width=case["w"], height=case["h"], format=getattr(vs, case["format"]),
        length=1,
    )
    kwargs = dict(case.get("kwargs") or {})
    name = case["filter"]
    if name == "eedi3":
        core.vsfeel.EEDI3(clip, **kwargs)
    elif name == "eedi3aa":
        core.vsfeel.EEDI3AA(clip, **kwargs)
    elif name == "gaussblur":
        core.vsfeel.GaussBlur(clip, **kwargs)
    elif name == "nlmeans":
        core.vsfeel.NLMeans(clip, **kwargs)
    elif name == "motion":
        up = clip.std.GPUUpload()
        call = case["call"]
        if call == "analyse_many":
            core.vsfeel.AnalyseMany(
                core.vsfeel.Super(up, blksize=16, overlap=8),
                radius=case.get("radius", 4), refine=case.get("refine", 0))
        elif call == "analyse_many_refine":
            core.vsfeel.AnalyseMany(
                core.vsfeel.Super(up, blksize=64, overlap=32),
                radius=2, refine=3, blksize=64, overlap=32)
        elif call == "recalculate":
            sup = core.vsfeel.Super(up, blksize=32, overlap=16)
            core.vsfeel.Recalculate(
                sup, core.vsfeel.AnalyseMany(sup, radius=2),
                blksize=16, overlap=8)
        elif call == "analyse":
            core.vsfeel.Analyse(
                core.vsfeel.Super(up, blksize=16, overlap=8),
                blksize=8, overlap=4)
        else:
            raise SystemExit("unknown motion call %r" % call)
    else:
        raise SystemExit("unknown filter %r" % name)


out = {}
for case in json.loads(sys.argv[1])["cases"]:
    try:
        build(case)
        out[case["label"]] = {"result": "created"}
    except Exception as exc:
        out[case["label"]] = {"error": "%s: %s" % (type(exc).__name__, exc)}
print("RESULT " + json.dumps(out))
"""


def _scratch_range(cases, env=None):
    """Create every case in a fresh process; return {label: result/error}."""
    run_env = {**os.environ, "MANGOHUD": "0", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _SCRATCH_RANGE_SCRIPT, json.dumps({"cases": cases})],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(proc.stdout[-2000:])


def test_eedi3_family_scratch_range_is_a_creation_error():
    """A 4K scratch over the storage range is refused by the constructor.

    EEDI3's 4K f32 scratch (61.3 MiB) and EEDI3AA's 4K u16 scratch (117.0 MiB)
    exceed a 60 MiB range; EEDI3's 4K u16 scratch (53.4 MiB) must still create,
    or the check would reject what the device can run.
    """
    cases = [
        {
            "label": "eedi3-f32",
            "filter": "eedi3",
            "w": 3840,
            "h": 2160,
            "format": "GRAYS",
            "kwargs": {"field": 1, "mdis": 20},
        },
        {
            "label": "eedi3-u16",
            "filter": "eedi3",
            "w": 3840,
            "h": 2160,
            "format": "GRAY16",
            "kwargs": {"field": 1, "mdis": 20},
        },
        {
            "label": "eedi3aa-u16",
            "filter": "eedi3aa",
            "w": 3840,
            "h": 2160,
            "format": "GRAY16",
            "kwargs": {"field": 3, "mdis": 20},
        },
    ]
    res = _scratch_range(cases, {"VSFEEL_LIMIT_STORAGE_RANGE": str(60 << 20)})
    assert res["eedi3-u16"].get("result") == "created", res["eedi3-u16"]
    for label, size in (("eedi3-f32", 64282688), ("eedi3aa-u16", 122666880)):
        err = res[label].get("error", "")
        assert "per-frame scratch" in err, res[label]
        assert str(60 << 20) in err and str(size) in err, res[label]


def test_gaussblur_scratch_range_is_a_creation_error():
    """sigma=40 takes the two-pass path: the scratch is a creation error.

    The 640x360 u16 plane (460 800 B) fits a 512 KiB range and the 921 600-byte
    two-pass scratch does not.
    """
    res = _scratch_range(
        [
            {
                "label": "gaussblur",
                "filter": "gaussblur",
                "w": 640,
                "h": 360,
                "format": "GRAY16",
                "kwargs": {"sigma": 40.0},
            }
        ],
        {"VSFEEL_LIMIT_STORAGE_RANGE": str(512 << 10)},
    )
    err = res["gaussblur"].get("error", "")
    assert "two-pass scratch" in err and "921600" in err, res["gaussblur"]
    assert str(512 << 10) in err, res["gaussblur"]


def test_nlmeans_plane_range_error_names_the_uv_plane():
    """channels="UV" checks plane 1, so the error must say so."""
    res = _scratch_range(
        [
            {
                "label": "uv",
                "filter": "nlmeans",
                "w": 640,
                "h": 360,
                "format": "YUV420PS",
                "kwargs": {"d": 2, "channels": "UV"},
            }
        ],
        {"VSFEEL_LIMIT_STORAGE_RANGE": "200000"},
    )
    err = res["uv"].get("error", "")
    assert "plane 1" in err and "200000" in err, res["uv"]


def test_motion_search_creates_4k_under_llvmpipe_limits():
    """4K runs on a device limited to 65,535 groups per axis.

    The check counted more groups than any dispatch used, so AnalyseMany,
    Recalculate and AnalyseMany's refine steps were refused at 3840x1600 and
    3840x2160. Where a batch really did not fit, by its shared list's groups or
    by a scratch buffer over maxStorageBufferRange, fewer directions at once
    must let it create.
    """

    def case(label, call, w, h, **extra):
        return {
            "label": label,
            "filter": "motion",
            "call": call,
            "w": w,
            "h": h,
            "format": "YUV420P10",
            **extra,
        }

    sizes = ((1920, 1080), (3840, 1600), (3840, 2160))
    cases = []
    for w, h in sizes:
        cases += [
            case(f"analyse_many {w}x{h}", "analyse_many", w, h),
            case(f"recalculate {w}x{h}", "recalculate", w, h),
            case(f"analyse_many_refine {w}x{h}", "analyse_many_refine", w, h),
        ]
    # Six directions in one batch need 71,491 groups for the shared list.
    cases.append(case("analyse_many radius3 3840x1600", "analyse_many", 3840, 1600, radius=3))

    group = _scratch_range(cases, {"VSFEEL_LIMIT_GRID_X": "65535"})
    for item in cases:
        result = group[item["label"]]
        assert result.get("result") == "created", (item["label"], result)
    llvmpipe = _scratch_range(
        cases,
        {
            "VSFEEL_LIMIT_GRID_X": "65535",
            "VSFEEL_LIMIT_STORAGE_RANGE": str(128 << 20),
        },
    )
    for item in cases:
        result = llvmpipe[item["label"]]
        assert result.get("result") == "created", (item["label"], result)

    # Blocks of 8 at 4096x2160 need 68,925 groups for one direction's shared
    # list. The old count divided by 16 and let creation through.
    big = case("analyse blksize8 4096x2160", "analyse", 4096, 2160)
    res = _scratch_range([big], {"VSFEEL_LIMIT_GRID_X": "65535"})
    err = res[big["label"]].get("error", "")
    assert "more than this device can dispatch" in err, res[big["label"]]


def test_vector_frame_over_the_storage_range_is_a_creation_error():
    """The whole vector frame is one binding, not just a batch's scratch.

    At 4K, AnalyseMany with radius=25 and refine=1 produces a 1920x26950 Gray32
    vector plane (197.4 MiB) over a 128 MiB range, even though batching keeps the
    per-batch scratch inside the limit. Creation must refuse it up front, as
    SuperCreate already does for the super frame.
    """
    case = {
        "label": "radius25_refine",
        "filter": "motion",
        "call": "analyse_many",
        "w": 3840,
        "h": 2160,
        "format": "YUV420P10",
        "radius": 25,
        "refine": 1,
    }
    res = _scratch_range([case], {"VSFEEL_LIMIT_STORAGE_RANGE": str(128 << 20)})
    err = res[case["label"]].get("error", "")
    assert "vector frame" in err and "maxStorageBufferRange" in err, res[case["label"]]
    assert str(128 << 20) in err, res[case["label"]]


def test_wnnm_estimate_grid_overflow_is_reported():
    """WNNM's 1D estimate cannot fold into Y, so creation must reject it.

    With X forced to 4 the matcher's grid still folds, but the estimate's does
    not; leaving it to dispatch would silently leave work unwritten.
    """
    res = _run_limits(
        [{"label": "wnnm", "filter": "wnnm"}],
        {"VSFEEL_LIMIT_GRID_X": "4"},
    )
    err = res["wnnm"].get("error", "")
    assert "WNNM estimate" in err and "workgroups" in err, res["wnnm"]


def test_push_descriptor_limit_is_reported():
    """The binding count is bounded by maxPushDescriptors, checked explicitly."""
    res = _run_limits(
        [{"label": "dfttest", "filter": "dfttest"}], {"VSFEEL_LIMIT_PUSH_DESCRIPTORS": "4"}
    )
    err = res["dfttest"].get("error", "")
    assert "push descriptors" in err and "4" in err, res["dfttest"]


def test_bilateral_clamps_an_oversized_explicit_block():
    """A block over the device's invocation budget must clamp, not error.

    The clamp keeps every dimension the device accepts and halves the larger
    axis until the product fits, so a request no device can launch still
    creates and renders (it lands on 32x32 on the target). 64x64 is 4096
    invocations, over the target's 1024 budget and over the 256 Vulkan 1.4
    guarantees.
    The block shape is a tiling choice, so its pixels must equal the auto
    shape's; the old fallback replaced both dimensions with 16x16 and lost the
    requested one.
    """
    cases = [
        {
            "label": "explicit",
            "filter": "bilateral",
            "params": {"block_x": 64, "block_y": 64},
        },
        {"label": "auto", "filter": "bilateral"},
    ]
    res = _run_limits(cases)
    assert res["auto"].get("finite") is True, res["auto"]
    out = res["explicit"]
    assert out.get("finite") is True, out
    assert out["sha1"] == res["auto"]["sha1"], "block shape changed pixels"


def test_two_dimensional_grid_overflow_is_reported():
    """A 2D tiling kernel cannot fold an over-wide plane into Y.

    AWarp, AWarpSharp, Bilateral, GaussBlur, Box, DFTTest, Retinex, DeblockQED, Deblock,
    DCTFilter, EdgeCleaner, HQDering, Hysteresis, FineSharp, Unsharpen, FineDehalo,
    Grainer and BasedAA address their output as (ID.x, ID.y), so a width past the
    device's X group limit has nowhere to go: it must fail with the grid and the limits
    rather than dispatch a clamped grid that leaves the tail unwritten.
    """
    cases = [
        {"label": "bilateral", "filter": "bilateral"},
        {"label": "gaussblur", "filter": "gaussblur"},
        {"label": "box", "filter": "box"},
        {"label": "dfttest", "filter": "dfttest"},
        {"label": "retinex", "filter": "retinex"},
        {"label": "deblock_qed", "filter": "deblock_qed"},
        {"label": "deblock", "filter": "deblock"},
        {"label": "dctfilter", "filter": "dctfilter"},
        {"label": "awarp", "filter": "awarp"},
        {"label": "awarp_sharp", "filter": "awarp_sharp"},
        {"label": "edging", "filter": "edging"},
        {"label": "dering", "filter": "dering"},
        {"label": "hysteresis", "filter": "hysteresis"},
        {"label": "sharp", "filter": "sharp"},
        {"label": "unsharpen", "filter": "unsharpen"},
        {"label": "unsharpen_given", "filter": "unsharpen_given"},
        {"label": "dehalo", "filter": "dehalo"},
        {"label": "grainer", "filter": "grainer"},
        {"label": "basedaa", "filter": "basedaa"},
    ]
    res = _run_limits(cases, {"VSFEEL_LIMIT_GRID_X": "2"})
    for case in cases:
        err = res[case["label"]].get("error", "")
        assert "workgroup grid" in err and "2x" in err, res[case["label"]]

    # The same config must still evaluate when the device advertises enough X.
    default = _run_limits([{"label": "dfttest", "filter": "dfttest"}])
    assert default["dfttest"].get("finite") is True, default["dfttest"]


def _device_subgroup_size():
    """The device's default subgroup size, from the debug banner."""
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _BUDGET_SCRIPT, "dfttest"],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    match = re.search(r"subgroup (\d+) \[", proc.stderr)
    assert match, proc.stderr[-2000:]
    return int(match.group(1))


def test_subgroup_size_requests_require_compute_stage_support():
    """A required-size mask without COMPUTE must degrade, not break.

    Requesting requiredSubgroupSize for a stage outside
    requiredSubgroupSizeStages is invalid usage, so with the mask cleared the
    filters whose default width already fits (DFTTest, NLMeans, BM3D, NNEDI3)
    must run unchanged. EEDI3 and BasedAA need exactly 32 lanes: the resolver falls back to
    the driver's default when it cannot request that size, so a 32-lane device
    runs it unchanged, and a device with another default must say "32-lane
    subgroups" instead of handing the driver an invalid required size.
    """
    labels = ["dfttest", "nlmeans", "nnedi3", "bm3d"]
    cases = [{"label": name, "filter": name} for name in labels]
    # One NNEDI3 predictor throughout, in BasedAA too: NVIDIA's own needs the pinned size.
    env = {"VSFEEL_NNEDI3_PER_NEURON": "0"}
    default = _run_limits(cases, env)
    env["VSFEEL_LIMIT_SUBGROUP_STAGES"] = "0"
    cleared = _run_limits(cases, env)
    for label in labels:
        assert default[label].get("finite") is True, default[label]
        assert cleared[label].get("finite") is True, cleared[label]
    # RADV can run a device that reports 64 lanes at 32, as an unpinned SPIR-V
    # 1.6 module may; elsewhere the variable does nothing.
    varied = _run_limits(cases[2:3], {**env, "RADV_PERFTEST": "cswave32"})
    assert varied["nnedi3"]["sha1"] == default["nnedi3"]["sha1"], varied["nnedi3"]
    # BM3D aggregates with atomicAdd, so its last bits differ run to run and a
    # digest cannot be compared across processes; the others are exact.
    for label in ("dfttest", "nlmeans", "nnedi3"):
        assert cleared[label]["sha1"] == default[label]["sha1"], label

    strict = [{"label": name, "filter": name} for name in ("eedi3", "basedaa")]
    strict_cleared = _run_limits(strict, env)
    if _device_subgroup_size() == 32:
        # The driver's default is already the required width, which is the
        # documented fallback: nothing changes, pixels included.
        del env["VSFEEL_LIMIT_SUBGROUP_STAGES"]
        strict_default = _run_limits(strict, env)
        for case in strict:
            label = case["label"]
            assert strict_cleared[label].get("finite") is True, strict_cleared[label]
            assert strict_cleared[label]["sha1"] == strict_default[label]["sha1"], label
    else:
        for case in strict:
            err = strict_cleared[case["label"]].get("error", "")
            assert "32-lane subgroups" in err, strict_cleared[case["label"]]
