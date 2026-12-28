"""Unit tests for core.vsfeel.Deband.

The oracle is ``placebo.Deband``, whose libplacebo shader this filter ports
formula for formula. Two things keep the comparison from being exact, and both
are measured rather than assumed:

* The reference samples its four taps through a rasterizer: the interpolated
  position jitters slightly below the exact texel coordinate, so on a fraction of
  iterations a tap lands on a neighbouring texel. That divergence is the
  reference's, it scales with ``iterations``, and it is what the published
  per-parameter bounds below are set from.
* The reference's UNORM16 render target rounds the exact product with 65535 to a
  code, a true midpoint to the even one. The store in
  src/filters/deband/deband.comp does the same: with exact loads the two-round
  grain-off row produced ties whose reference value was always the even one, and
  it now differs only where a tap flips. The grain-off pipelines therefore use an
  exact load, as do the 8+-round pipelines, where the reciprocal's one-ulp error
  compounds through the rounds. The low-round grain-on pipelines keep the plain
  reciprocal, whose error the grain hides. The grain-only row (grain on, no
  rounds) shows it: 0.0059% of samples, every difference one code.

NVIDIA rounds a UNORM16 render target its own way: 3% of the reference's samples are one
code off there, 6% without grain, where many results are ties. A tap also flips 4 to 10
times as often. So on NVIDIA one code is allowed against the reference, for a limited
share of the samples. ``test_u16_matches_the_model`` holds the filter's own output to the
same numbers on every GPU.

The half store is pinned device-independently as well: the f16 path widens
exactly and runs the same f32 arithmetic as the f32 path, so its output must
equal the f32 path's output rounded toward zero once, saturating at half's
largest finite value (``test_f16_store_saturates_at_half_max``).

The reference also seeds its PRNG from libplacebo's dispatch index, which counts
*planes dispatched*, not frames: frame ``n`` gets ``(n * planes + rank) & 0xFF``
only when the frames are pulled in order from zero. Every reference comparison
below therefore requests consecutive frames starting at frame 0, which is also
what vspipe does.

Run from the repository root:  tools/test.sh tests/test_deband.py -q
"""

import os
import re
import subprocess
import sys

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_FRAMES,
    WIDTH,
    assert_preserves_frame_props,
    cpu_node,
    eval_parallel,
    plane as _plane,
    reference_compare,
    reference_spec,
    widen_half,
)

# (kwargs, bound on the fraction of samples that differ)
#
# Measured against placebo.Deband over frames 0-2 of the committed 640x360
# fixture (GRAY16), as the share of samples differing from the reference by any
# amount. Each bound is a round number ~4x its measurement, so the reference's
# own rasterizer jitter does not trip it while a structural break (a wrong seed,
# tap or rounding order moves ~50-100% of samples) does. The exact measurements
# are in notes/DEBAND.md.
#
#   defaults          0.0061%      iterations=8   0.0130%     iterations=32  0.0256%
#   iterations=2      0.021%
#   iterations=3      0.027%
#   grain only        0.0059%
#   2 rounds, grain=0 0.0039%  (exact load; pins the store's even rule)
U16_CASES = [
    ({}, 3e-4),
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 1e-3),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 1.2e-3),
    ({"iterations": 0, "threshold": 3.0, "radius": 16.0, "grain": 20.0}, 3e-4),
    # 8+ rounds take the exact load: the reciprocal's 1-code error compounds
    # through the feedback (0.70%/0.91% before, 0.013%/0.026% after).
    ({"iterations": 8, "threshold": 50.0, "radius": 48.0, "grain": 16.0}, 5e-4),
    ({"iterations": 32, "threshold": 100.0, "radius": 64.0, "grain": 32.0}, 1e-3),
    # GRAIN_ON=0 is a separate specialization: its load is exact and this is
    # where exact store ties are frequent. With the old ties-down store this row
    # measured 0.0286%; the even rule leaves only tap flips (0.0039%). The bound
    # is ~4x that, and it fails if either the exact load or the tie rule goes.
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 0.0}, 1.5e-4),
]

# Half and float are graded the same way, in fractions of the peak. Measured
# 0.0075% / 0.0004% at the defaults, 0.010% / 0.0039% at two rounds, and
# 0.012% / 0.0056% at three.
F16_CASES = [
    ({}, 3e-4),
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 4e-4),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 5e-4),
]
F32_CASES = [
    ({}, 2e-5),  # 1e-4 on NVIDIA, see _compare
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 1.5e-4),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 2.5e-4),
]

# Consecutive frames from zero: the reference's dispatch-index seed (module
# docstring) only lines up with the frame number when nothing is skipped.
FRAMES = (0, 1, 2)

# The colour sweep: every supported colour family at every storage width.
# Bounds are ~4x the measurements in notes/DEBAND.md.
COLOR_CASES = [
    ("yuv420p16", "clip_yuv420p16", "u16", 7e-4),
    ("yuv420ps", "clip_yuv420ps", "f32", 1.5e-4),
    ("yuv420ph", "clip_yuv420ph", "f16", 4e-4),
]
RGB_CASES = [
    ("rgbs", "clip_rgbs", "f32", 1.5e-4),
    ("rgbh", "clip_rgbh", "f16", 4e-4),
    ("rgb48", "clip_rgb48", "u16", 7e-4),
]

# 2 rounds, 10/16/4: the case every colour and geometry row uses.
COLOR_KWARGS = {"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}


def _run(clip, **kwargs):
    """Deband as a clip the test can read pixels from.

    Under the R80 GPU API the filter takes and returns ``vnode:gpu`` frames, so a
    CPU clip is auto-uploaded by the core and the output downloaded before the
    host reads it (see conftest.cpu_node).
    """
    return cpu_node(vs.core.vsfeel.Deband(clip, **kwargs))


def _px(node, p=0, n=0, dtype=np.uint16):
    return _plane(node.get_frame(n), p, dtype=dtype)


def _on_nvidia():
    return vs.core.vulkan_device_info["name"].startswith("NVIDIA")


def _ref_planes(clip):
    """placebo's plane argument is a bit mask, vsfeel's a list."""
    return (1 << clip.format.num_planes) - 1


def _compare(
    clip, kwargs, bound, planes=None, kind="gray16", ref_planes=None, crop=None, width=None
):
    """Fraction of samples differing from placebo.Deband, against ``bound``.

    ``ref_planes`` overrides the mask the reference is given, for a case that
    processes a different plane set from vsfeel's (the reference's dispatch seed
    counts processed planes, so the two sides must agree on the count to make
    the grain line up). ``crop`` is applied to both sides by the comparison
    script; ``width`` asserts the crop really happened.

    On NVIDIA the bound is for differences of more than one code, and up to 5% of the
    samples may be one code off (measured 3.1%), 9% without grain (5.9%). The defaults
    in f32, with 3 flipped taps elsewhere, have 30 there.
    """
    u16 = kind.endswith("16") or kind.endswith("48")
    spec = reference_spec(
        "placebo",
        "Deband",
        kind,
        frames=FRAMES,
        kwargs=dict(kwargs),
        ref_kwargs={"planes": _ref_planes(clip) if ref_planes is None else ref_planes},
        planes=planes,
        crop=crop,
    )
    payload = reference_compare(spec)
    if width is not None:
        assert payload["width"] == width, payload
    if _on_nvidia() and u16:
        off = 0.05 if kwargs.get("grain", 4.0) > 0 else 0.09
        assert payload["ndiff_frac"] <= off, f"{kwargs}: {payload}"
        payload = reference_compare(spec | {"diff_tol": 1.0})
    elif _on_nvidia() and kind == "grays":
        bound = max(bound, 1e-4)
    assert payload["ndiff_frac"] <= bound, f"{kwargs}: {payload}"


# ---------------------------------------------------------------------------
# Reference comparison
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs,bound", U16_CASES, ids=[f"u16-{i}" for i in range(len(U16_CASES))])
def test_agrees_with_placebo_u16(clip_gray16, kwargs, bound):
    """The u16 path reproduces placebo on the fixture's real grain."""
    _compare(clip_gray16, kwargs, bound)


@pytest.mark.parametrize("kwargs,bound", F16_CASES, ids=[f"f16-{i}" for i in range(len(F16_CASES))])
def test_agrees_with_placebo_f16(clip_grayh, kwargs, bound):
    """The half path widens exactly, computes in f32 and truncates on store."""
    _compare(clip_grayh, kwargs, bound, kind="grayh")


@pytest.mark.parametrize("kwargs,bound", F32_CASES, ids=[f"f32-{i}" for i in range(len(F32_CASES))])
def test_agrees_with_placebo_f32(clip_grays, kwargs, bound):
    """The f32 path is the reference's own float pipeline."""
    _compare(clip_grays, kwargs, bound, kind="grays")


def _model(codes, seed, iterations, threshold, radius=16.0, grain=4.0):
    """deband.comp in NumPy: f32 throughout, every operation rounded once."""
    f32, u32 = np.float32, np.uint32
    h, w = codes.shape
    y, x = np.indices((h, w))
    state = [x.astype(u32), y.astype(u32), np.full((h, w), seed, u32)]

    def rand():
        v = [c * u32(1664525) + u32(1013904223) for c in state]
        for shift in (True, False):
            v[0] = v[0] + v[1] * v[2]
            v[1] = v[1] + v[2] * v[0]
            v[2] = v[2] + v[0] * v[1]
            if shift:
                v = [c ^ (c >> u32(16)) for c in v]
        state[:] = v
        return [c.astype(f32) * f32(2**-32) for c in v]

    value = codes.astype(f32) * (f32(1) / f32(65535))
    res = value
    for i in range(1, iterations + 1):
        r = rand()
        dist, theta = r[0] * (f32(i) * f32(radius)), r[1] * f32(6.283185)
        dx, dy = dist * np.cos(theta), dist * np.sin(theta)

        def tap(ox, oy):
            cx = (x.astype(f32) + f32(0.5) + ox).astype(int).clip(0, w - 1)
            return value[(y.astype(f32) + f32(0.5) + oy).astype(int).clip(0, h - 1), cx]

        avg = (tap(dx, dy) + tap(-dx, dy) + tap(-dx, -dy) + tap(dx, -dy)) * f32(0.25)
        res = np.where(np.abs(res - avg) > f32(threshold) / f32(1000) / f32(i), res, avg)
    noise = np.minimum(np.abs(res), f32(grain) / f32(1000)) * (rand()[0] - f32(0.5))
    return np.rint(np.clip(res + noise, 0, 1) * 65535.0)


# (share of samples off at all, off by more than one code). Measured 0.11%, 0.18% from 8
# rounds on, and 3.2% without grain, where NumPy decides ties otherwise; more than one code
# in 0.0007%, 0.074% from 8 rounds on. The same on RTX 20 and 30 and on a Radeon.
@pytest.mark.parametrize("kwargs", [k for k, _ in U16_CASES], ids=str)
def test_u16_matches_the_model(clip_gray16, kwargs):
    """The reference's rounding is the driver's, the filter's is not: its output has to be
    the same on every GPU."""
    node = _run(clip_gray16, **kwargs)
    full = {"iterations": 1, "threshold": 3.0, "radius": 16.0, "grain": 4.0} | kwargs
    diff = []
    for n in FRAMES:
        codes = _plane(clip_gray16.get_frame(n), 0, dtype=np.uint16)
        diff.append(np.abs(_px(node, n=n) - _model(codes, n, **full)))
    diff = np.stack(diff)
    assert np.mean(diff > 0) <= (3e-3 if full["grain"] > 0 else 5e-2), np.mean(diff > 0)
    assert np.mean(diff > 1) <= (1.5e-3 if full["iterations"] >= 8 else 3e-5), np.mean(diff > 1)


@pytest.mark.parametrize("iterations", [1, 2, 4])
def test_threshold_on_a_step_of_8bit_material(clip_gray8, iterations):
    """8 bits raised to 16 put many differences right on such a threshold. A driver
    that merges the rounding of two operations then decides otherwise, up to 1.3% of
    the samples. Apart from that, a sine can move a tap to the next pixel."""
    clip = vs.core.std.Expr(clip_gray8, "x 257 *", vs.GRAY16)
    threshold = 1000 / 255
    got = _px(_run(clip, iterations=iterations, threshold=threshold), n=1)
    want = _model(_plane(clip.get_frame(1), 0, dtype=np.uint16), 1, iterations, threshold)
    assert np.mean(np.abs(got - want) > 40) <= 1e-4


def test_grain_only_agrees_to_one_code(clip_gray16):
    """With no rounds the output is the sample plus grain: a tight pin.

    This is the one configuration where nothing feeds back through a tap, so
    every difference from the reference must be the UNORM conversion itself,
    which is worth at most one code.
    """
    kwargs = {"iterations": 0, "grain": 20.0}
    spec = reference_spec(
        "placebo",
        "Deband",
        "gray16",
        frames=FRAMES,
        kwargs=kwargs,
        ref_kwargs={"planes": 1},
        diff_tol=0.5,
    )
    payload = reference_compare(spec)
    assert payload["maxdiff"] <= 1.0, payload


@pytest.mark.parametrize("kind,fixture,label,bound", COLOR_CASES, ids=[c[2] for c in COLOR_CASES])
def test_agrees_with_placebo_color(request, kind, fixture, label, bound):
    """Every plane at every storage width, on its own lattice (chroma too)."""
    clip = request.getfixturevalue(fixture)
    _compare(clip, COLOR_KWARGS, bound, kind=kind)


@pytest.mark.parametrize("kind,fixture,label,bound", RGB_CASES, ids=[c[2] for c in RGB_CASES])
def test_agrees_with_placebo_rgb(request, kind, fixture, label, bound):
    """RGB planes are three independent full-size planes, not a joint filter."""
    clip = request.getfixturevalue(fixture)
    _compare(clip, COLOR_KWARGS, bound, kind=kind)


@pytest.mark.parametrize(
    "kind,fixture,label",
    [("gray16", "clip_gray16", "u16"), ("yuv420p16", "clip_yuv420p16", "yuv-u16")],
    ids=["u16", "yuv-u16"],
)
def test_agrees_with_placebo_cropped(request, kind, fixture, label):
    """A crop leaves the pitch wider than the visible width.

    The kernel addresses each plane through the probed stride, so a 630-pixel
    frame whose rows are 1280 bytes must read the same pixels the reference
    does; a width*height assumption would read the padding.
    """
    clip = request.getfixturevalue(fixture)
    _compare(
        clip,
        COLOR_KWARGS,
        1e-3 if kind == "gray16" else 7e-4,
        kind=kind,
        crop={"right": WIDTH - 630},
        width=630,
    )


def test_large_radius_matches_placebo(clip_gray16):
    """The largest admitted radius must still match the sampler.

    The host admits any radius whose round-count reach fits the kernel's 32-bit
    coordinate; at 1e6 nearly every draw is past the frame, so both sides must
    agree on the clamped edge samples (the few near-centre draws are tap flips).
    """
    kwargs = {"iterations": 2, "threshold": 10.0, "radius": 1e6, "grain": 0.0}
    _compare(clip_gray16, kwargs, 1e-4)


def test_processed_plane_subset_matches_placebo(clip_yuv420p16):
    """A subset of planes is processed on its own rank and the rest copied.

    The reference gets the same mask, so it dispatches two planes per frame:
    its seed counter then matches vsfeel's ``n * 2 + rank`` and the grain lines
    up. Plane 0 rides along from the source frame.
    """
    kwargs = dict(COLOR_KWARGS, planes=[1, 2])
    _compare(
        clip_yuv420p16,
        kwargs,
        1.5e-3,
        planes=[1, 2],
        kind="yuv420p16",
        ref_planes=0b110,
    )


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_zero_rounds_and_grain_is_a_copy(request, fixture, dtype):
    """iterations=0, grain=0 has nothing to blend: the plane must be untouched."""
    clip = request.getfixturevalue(fixture)
    out = _run(clip, iterations=0, threshold=0.0, radius=0.0, grain=0.0)
    for n in (0, 11):
        assert np.array_equal(_px(out, 0, n, dtype), _px(clip, 0, n, dtype)), f"{fixture} frame {n}"


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_zero_radius_with_rounds_is_a_copy(request, fixture, dtype):
    """radius=0 puts every tap on the centre, so rounds with grain off copy.

    A distinct path from iterations=0: the loop runs and the four fetches all
    land on the centre sample, so the select must keep it.
    """
    clip = request.getfixturevalue(fixture)
    out = _run(clip, iterations=5, threshold=10.0, radius=0.0, grain=0.0)
    for n in (0, 11):
        assert np.array_equal(_px(out, 0, n, dtype), _px(clip, 0, n, dtype)), f"{fixture} frame {n}"


# The banner probe has to be a subprocess: vsfeel_device_info_enabled() latches
# its answer on first use, which another test in this process will already have
# done, so an in-process VSFEEL_DEBUG cannot turn it on here.
_BANNER_PROBE = r"""
import vapoursynth as vs

clip = vs.core.std.BlankClip(width=64, height=64, format=vs.GRAY16, length=2)
vs.core.vsfeel.Deband(clip, iterations=0, grain=0)
vs.core.vsfeel.Deband(clip, iterations=5, radius=0.0, grain=0.0)
vs.core.vsfeel.Deband(clip, iterations=2, grain=4.0)
"""


def test_identity_configurations_build_no_kernel():
    """A plane that cannot change is shared, so it builds no pipeline at all.

    The identity tests above only read pixels, which a full dispatch reproduces;
    the creation banner is where the skipped dispatch is visible.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _BANNER_PROBE],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    counts = re.findall(r"\[deband\] depth=\S+ planes=\d+ kernels=(\d+)", proc.stderr)
    assert [int(c) for c in counts] == [0, 0, 1], proc.stderr[-2000:]


def test_every_u16_code_survives_the_round_trip():
    """A full 0..65535 ramp must come back bit-identical.

    The load is exact, so the store sees exactly c/65535 and must return c,
    which pins the 65535 scale on both conversions across the whole range. One
    round with a sub-pixel radius keeps all four taps on the centre sample, so
    the kernel really runs over every code instead of a shared plane.
    """
    codes = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    base = vs.core.std.BlankClip(width=256, height=256, format=vs.GRAY16, length=1, color=0)

    def fill(n, f):
        out = f.copy()
        np.asarray(out[0])[:] = codes
        return out

    ramp = vs.core.std.ModifyFrame(base, base, fill)
    out = _run(ramp, iterations=1, threshold=3.0, radius=0.4, grain=0.0)
    assert np.array_equal(_px(out, 0, 0), codes)


def test_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The per-frame staging copy may not move a sample.

    It is off by default, so only a test that forces it runs it; both arms are
    pinned here.
    """
    monkeypatch.setenv("VSFEEL_DEBAND_STAGE", "0")
    in_place = _run(clip_gray16, iterations=2, threshold=10.0)
    monkeypatch.setenv("VSFEEL_DEBAND_STAGE", "1")
    staged = _run(clip_gray16, iterations=2, threshold=10.0)
    monkeypatch.delenv("VSFEEL_DEBAND_STAGE", raising=False)
    for n in (0, 11):
        assert np.array_equal(_px(in_place, 0, n), _px(staged, 0, n)), f"frame {n}"


# What picks a GPU's row in the device table: vendor, driver (3 is RADV), warps per SM.
_GPUS = {
    "unmeasured": (0, 0, 0),
    "AMD": (0x1002, 3, 0),
    "NVIDIA": (0x10DE, 4, 48),
    "Turing": (0x10DE, 4, 32),
}


def _gpu_env(gpu):
    names = ("VENDOR_ID", "DRIVER_ID", "WARPS_PER_SM")
    return {f"VSFEEL_LIMIT_{n}": str(v) for n, v in zip(names, _GPUS[gpu])}


@pytest.mark.parametrize(
    "fixture,dtype",
    [("clip_gray16", np.uint16), ("clip_grayh", np.float16), ("clip_grays", np.float32)],
    ids=["u16", "f16", "f32"],
)
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"iterations": 2, "radius": 8.0}, {"iterations": 4}, {"iterations": 5}],
    ids=["defaults", "2x8", "4 rounds", "5 rounds"],
)
def test_every_gpu_family_gives_the_same_pixels(request, monkeypatch, fixture, dtype, kwargs):
    """A GPU's workgroup and its shared tile decide the speed only.

    The size of the picture is no multiple of any of them.
    """
    clip = request.getfixturevalue(fixture).std.Crop(right=11, bottom=7)
    outs = {}
    for gpu in _GPUS:
        for name, value in _gpu_env(gpu).items():
            monkeypatch.setenv(name, value)
        outs[gpu] = _px(_run(clip, threshold=10.0, **kwargs), 0, 0, dtype)
    for gpu, out in outs.items():
        assert np.array_equal(out, outs["unmeasured"]), gpu


_TILE_PROBE = r"""
import sys
import vapoursynth as vs

clip = vs.core.std.BlankClip(width=64, height=64, format=getattr(vs, sys.argv[1]), length=1)
for radius in (3.9, 4.0, 9.9, 10.0, 16.0, 16.1):
    vs.core.vsfeel.Deband(clip, radius=radius)
"""


@pytest.mark.parametrize(
    "gpu,fmt,used",
    [
        ("unmeasured", "GRAY16", "000000"),
        ("AMD", "GRAY16", "000000"),
        ("AMD", "GRAYS", "000110"),
        ("NVIDIA", "GRAY16", "000110"),
        ("NVIDIA", "GRAYS", "000000"),
        ("Turing", "GRAY16", "011110"),
        ("Turing", "GRAYS", "011110"),
    ],
)
def test_the_tile_is_used_where_it_is_faster(gpu, fmt, used):
    """And never where a tap can lie outside of it, more than 16 samples away."""
    proc = subprocess.run(
        [sys.executable, "-c", _TILE_PROBE, fmt],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **_gpu_env(gpu)},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "".join(re.findall(r" tile=(\d)", proc.stderr)) == used, proc.stderr[-2000:]


def test_unprocessed_planes_are_copied_verbatim(clip_yuv420p16):
    """Planes outside ``planes`` ride along from the source frame unchanged."""
    out = _run(clip_yuv420p16, planes=[1])
    for p in (0, 2):
        for n in (0, 7):
            assert np.array_equal(_px(out, p, n), _px(clip_yuv420p16, p, n)), f"plane {p} frame {n}"


def test_short_parameter_arrays_repeat_the_previous_plane(clip_yuv420p16):
    """A missing per-plane entry repeats the previous one, as vszipcu documents.

    One element must therefore equal the fully spelled-out three-element array,
    on every plane and with grain on (so the seed also has to line up).
    """
    short = _run(
        clip_yuv420p16,
        iterations=[2],
        threshold=[10.0],
        radius=[16.0],
        grain=[4.0],
    )
    full = _run(
        clip_yuv420p16,
        iterations=[2, 2, 2],
        threshold=[10.0, 10.0, 10.0],
        radius=[16.0, 16.0, 16.0],
        grain=[4.0, 4.0, 4.0],
    )
    for n in (0, 7):
        for p in range(3):
            assert np.array_equal(_px(short, p, n), _px(full, p, n)), f"plane {p} frame {n}"


def test_grain_moves_with_the_frame(clip_gray16):
    """The seed advances per frame, so the grain pattern is not frozen.

    The reference seeds this from its dispatch index ((frame * planes + rank) &
    0xFF); a filter that dropped the frame term would make every frame's grain
    identical, which is invisible in a single-frame comparison.
    """
    out = _run(clip_gray16, iterations=0, grain=400.0)
    a = _px(out, 0, 0).astype(np.int64)
    b = _px(out, 0, 1).astype(np.int64)
    src = _px(clip_gray16, 0, 0).astype(np.int64)
    assert not np.array_equal(a, b), "grain is identical on consecutive frames"
    # Neither frame is rescaled: grain 400 means +-0.2 of the peak either way.
    assert np.abs(a - src).max() <= 13108


def test_per_plane_parameters_are_independent(clip_yuv420p16):
    """Each plane's rounds and grain apply to that plane alone.

    The references take one value for all planes, so this is self-consistency:
    planes 0 and 2 ask for zero rounds and zero grain, which is exactly a copy,
    while plane 1 is debanded.
    """
    out = _run(
        clip_yuv420p16,
        iterations=[0, 2, 0],
        threshold=[3.0, 30.0, 3.0],
        radius=[16.0, 32.0, 16.0],
        grain=[0.0, 0.0, 0.0],
    )
    for p in (0, 2):
        assert np.array_equal(_px(out, p, 0), _px(clip_yuv420p16, p, 0)), (
            f"plane {p} should be a copy"
        )
    assert not np.array_equal(_px(out, 1, 0), _px(clip_yuv420p16, 1, 0)), "plane 1 was not debanded"


def test_a_copied_plane_keeps_its_seed_slot(clip_yuv420p16):
    """Skipping an identity plane must not shift the seed of the planes after it.

    The reference's PRNG seed counts planes dispatched, so a copied plane still
    takes its slot. Plane 1 has the same parameters and rank in both nodes;
    only plane 0 differs (an identity copy against two real rounds).
    """
    kwargs = dict(
        planes=[0, 1],
        threshold=[3.0, 10.0],
        radius=[16.0, 16.0],
        grain=[0.0, 4.0],
    )
    skipped = _run(clip_yuv420p16, iterations=[0, 2], **kwargs)
    processed = _run(clip_yuv420p16, iterations=[2, 2], **kwargs)
    for n in (0, 7):
        assert np.array_equal(_px(skipped, 1, n), _px(processed, 1, n)), f"frame {n}"


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_parallel_load_matches_serial(request, fixture, dtype):
    """The pipelined path (every frame in flight) matches a serial pull."""
    clip = request.getfixturevalue(fixture)
    par = eval_parallel(_run, clip, dtype=dtype)
    ref = _run(clip)
    for n in range(clip.num_frames):
        assert np.array_equal(par[n], _px(ref, 0, n, dtype)), f"frame {n}"


def test_output_is_gpu_resident(clip_gray16):
    """ffGPUOutput: the core must not insert a download for a GPU consumer."""
    node = vs.core.vsfeel.Deband(clip_gray16)
    assert node.gpu_resident


def test_preserves_frame_props(clip_gray16):
    """Frame properties survive the filter, along with the frame count."""
    assert_preserves_frame_props(_run, clip_gray16, frames=(0, 11))
    assert _run(clip_gray16).num_frames == CLIP_FRAMES


# ---------------------------------------------------------------------------
# The half store, device-independently
# ---------------------------------------------------------------------------


def _rtz_half(values):
    """Round f32 samples to half toward zero, the way the R16F target does.

    numpy's conversion rounds to nearest, so one nextafter toward zero fixes
    every sample it rounded away from zero. A value past half's range overflows
    to inf, and the step back lands on 65504, which is the target's saturation.
    Independent of the shader's bit-level f16_rtz, which is what makes it a
    useful second opinion.
    """
    x = np.asarray(values, dtype=np.float32)
    with np.errstate(over="ignore"):
        h = x.astype(np.float16)
    rounded_away = np.abs(h.astype(np.float32)) > np.abs(x)
    return np.where(rounded_away, np.nextafter(h, np.float16(0)), h)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"iterations": 3, "threshold": 100.0, "radius": 64.0, "grain": 32.0},
    ],
    ids=["defaults", "extreme"],
)
@pytest.mark.parametrize("right", [0, 1], ids=["even", "odd"])
def test_f16_is_the_f32_result_rounded_toward_zero(clip_grayh, kwargs, right):
    """Half is a storage width here: same kernel, same f32 arithmetic.

    Widening the half fixture is exact, so the f32 path computes the very value
    the f16 path stores; the f16 output must therefore be that value rounded
    once, toward zero. This catches a store that rounds to nearest or clamps.
    The two formats can also differ in how many samples a thread computes and in
    whether it taps a shared tile, so the last column of an odd width counts.
    """
    clip = clip_grayh.std.Crop(right=right)
    half = _run(clip, **kwargs)
    wide = _run(widen_half(clip), **kwargs)
    for n in (0, 1, 11):
        got = _px(half, 0, n, np.float16)
        want = _rtz_half(_px(wide, 0, n, np.float32))
        assert np.array_equal(got, want), f"{kwargs}: frame {n}"


def test_f16_store_saturates_at_half_max():
    """A finite result past 65504 clamps to the largest half, as the R16F target does.

    A flat 65504 plane with grain 1e6 (strength 1000) puts most of its samples
    over that, and truncating alone would turn them into inf; no tap feeds back,
    so the f32 path is the exact oracle.
    """
    flat = vs.core.std.BlankClip(width=256, height=256, format=vs.GRAYH, length=1, color=65504)
    half = _run(flat, iterations=0, grain=1e6)
    wide = _run(widen_half(flat), iterations=0, grain=1e6)
    got = _px(half, 0, 0, np.float16)
    assert np.isfinite(got).all(), "the half store produced a non-finite sample"
    assert np.array_equal(got, _rtz_half(_px(wide, 0, 0, np.float32)))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_rejects_8bit_and_10bit(clip_gray8):
    with pytest.raises(vs.Error, match="bitdepth"):
        _run(clip_gray8)
    with pytest.raises(vs.Error, match="bitdepth"):
        _run(vs.core.fmtc.bitdepth(clip_gray8, bits=10))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"iterations": 33}, "iterations"),
        ({"iterations": -1}, "iterations"),
        ({"threshold": -1.0}, "threshold"),
        ({"radius": -1.0}, "radius"),
        ({"grain": -1.0}, "grain"),
        ({"threshold": float("inf")}, "threshold"),
        ({"radius": float("nan")}, "radius"),
        ({"radius": 1e8}, "radius"),
        ({"radius": 1e38}, "radius"),
        ({"planes": [0, 3]}, "plane index out of range"),
        ({"planes": [0, 0]}, "plane specified twice"),
    ],
)
def test_rejects_bad_arguments(clip_gray16, kwargs, match):
    with pytest.raises(vs.Error, match=match):
        vs.core.vsfeel.Deband(clip_gray16, **kwargs)


def test_rejects_a_bad_entry_on_a_plane_the_clip_has(clip_yuv420p16):
    """The second array entry is validated on a clip that has a second plane."""
    with pytest.raises(vs.Error, match="iterations"):
        vs.core.vsfeel.Deband(clip_yuv420p16, iterations=[1, 40, 1])


def test_ignores_entries_for_planes_the_clip_lacks(clip_gray16):
    """A Gray clip reads only the first entry, so a junk trailing one changes nothing.

    A script that writes one value per hypothetical plane still runs; the same
    list is rejected on a YUV clip, whose second plane does read it.
    """
    ignored = _run(clip_gray16, iterations=[1, 40, 1], threshold=[3.0, -1.0, 3.0])
    plain = _run(clip_gray16, iterations=1, threshold=3.0)
    for n in (0, 7):
        assert np.array_equal(_px(ignored, 0, n), _px(plain, 0, n)), f"frame {n}"
