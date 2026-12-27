"""Unit tests for core.vsfeel.Box.

The oracle is ``vskernels.Box`` (resize2's ``resize2.Custom`` with the box
kernel), which is also what ``vsaa.based_aa`` uses for an integer ``rfactor``.
Every depth (u16, f16, f32) and every color family are compared on the committed
bigbuckbunny_360p_grain.mp4 clip, whose grain exercises every tap window.
Downscales average their tap window; upscales are a single-tap gather (zimg's
box is one source pixel wide there) and are compared just as strictly.

Run from the repository root:  tools/test.sh tests/test_box.py -q
"""

# The optional oracles are imported through require_optional, which must run
# before the imports it guards.
# ruff: noqa: E402

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    F16_STEP,
    assert_preserves_frame_props,
    cpu_node,
    eval_parallel,
    plane_to_ndarray,
    plane as _plane,
    require_optional,
    transfers as _transfers,
)

require_optional("vskernels")
from vskernels import Box

# Agreement with resize2, by the ratio (input / output size), measured on the clip:
#
#   u16: exact where every tap count is a power of two, also at fractional ratios that only
#        ever pair one or two source pixels. Tap counts of 3, 5, 6 and 7 move a handful of
#        codes, by 2 at most, as resize2 rounds 1/count to float32.
#   f32: within 1 or 2 ulp of the peak. At ratio 6 it is 1 to 4 ulp on most samples (1.8e-7
#        on RADV, 2.4e-7 on NVIDIA, whose compilers divide differently).
#   f16: exact, or one half step where the f32 division falls on the other side of a tie.
#
# An upscale takes one source pixel, so it is exact at every depth.
CASES = [
    # (clip, ratio, largest difference: u16 in codes, floats as a share of the peak)
    ("grays", 2, 0),
    ("grays", 4, 1.2e-7),
    ("grays", 8, 1.2e-7),
    ("grays", 1.5, 0),
    ("grays", 1.25, 0),
    ("grays", 1.75, 0),
    ("grays", 1.1, 0),
    ("grays", 4 / 3, 0),
    ("grays", 3, 2.4e-7),
    ("grays", 2.5, 2.4e-7),
    ("grays", 3.5, 2.4e-7),
    ("grays", 5, 2.4e-7),
    ("grays", 6, 3.0e-7),
    ("grays", 20, 2.4e-7),  # four rows and four groups at once
    ("gray16", 2, 0),
    ("gray16", 1.1, 0),
    ("gray16", 3.5, 1),
    ("gray16", 6, 1),
    ("gray16", 8, 0),
    ("gray16", 20, 1),
    ("grayh", 4, 0),
    ("grayh", 8, F16_STEP),
    ("grayh", 1.75, 0),
    ("grayh", 3, F16_STEP),
    # Subsampled planes use other tables.
    ("yuv420p16", 4, 0),
    ("yuv422ps", 2, 0),
    ("yuv420ph", 4, 0),
    ("yuv444p16", 1.5, 0),
    ("yuv444ph", 1.5, 0),  # chroma, where the smallest halves are
    ("rgbs", 4, 1.2e-7),
    ("grays", 0.25, 0),
    ("grays", 2 / 3, 0),
    ("grays", 0.8, 0),
    ("grays", 4 / 7, 0),
    ("gray16", 0.5, 0),
    ("gray16", 0.4, 0),
    ("gray16", 0.125, 0),
    ("grayh", 2 / 7, 0),
    ("yuv422p16", 0.5, 0),
    ("yuv420ph", 0.5, 0),
]


def _box(clip, width, height):
    return vs.core.vsfeel.Box(clip, width=width, height=height)


def _ref(clip, width, height):
    return Box().scale(clip, width, height, (0, 0))


def _target(clip, ratio):
    return round(clip.width / ratio), round(clip.height / ratio)


def _worst(a, b, frames=(0,), planes=None):
    """The largest difference, in codes for u16 and as a share of the peak for floats."""
    assert (a.format.id, a.width, a.height) == (b.format.id, b.width, b.height)
    worst = 0.0
    for n in frames:
        fa, fb = cpu_node(a).get_frame(n), cpu_node(b).get_frame(n)
        for p in range(a.format.num_planes) if planes is None else planes:
            x, y = _plane(fa, p).astype(np.float64), _plane(fb, p).astype(np.float64)
            assert np.isfinite(x).all() and np.isfinite(y).all(), f"frame {n}, plane {p}"
            peak = 1.0 if a.format.sample_type == vs.INTEGER else max(1.0, np.abs(y).max())
            worst = max(worst, np.abs(x - y).max() / peak)
    return worst


@pytest.mark.parametrize("fmt,ratio,bound", CASES)
def test_agrees_with_resize2(request, fmt, ratio, bound):
    clip = request.getfixturevalue(f"clip_{fmt}")
    size = _target(clip, ratio)
    # Frame 0 stands for the others, but where nothing is allowed to differ.
    frames = (0, 11, 23) if ratio == 2 else (0,)
    worst = _worst(_box(clip, *size), _ref(clip, *size), frames)
    assert worst <= bound, f"{ratio}: {worst}"


def test_mixed_axis_directions_match_resize2(clip_gray16, clip_grays, clip_grayh):
    """One axis up, the other down: the exact gather commutes with the average.

    The upscaled pass is a copy, so it does not matter on which side of the
    rounded intermediate resize2 puts it.
    """
    for clip, size in (
        (clip_gray16, (1280, 180)),
        (clip_gray16, (320, 720)),
        (clip_grays, (1280, 180)),
        (clip_grayh, (320, 720)),
    ):
        assert _worst(_box(clip, *size), _ref(clip, *size)) == 0, (clip.format.name, size)


# zimg's WORD path multiplies by 14-bit integer coefficients whose row sum is
# exactly 16384 and rounds with (acc + 8192) >> 14, while this filter computes
# the exact equal-weight mean in f32. The two part wherever 1/count does not fit
# an integer coefficient, and by how much depends on the content: the 640x360
# fixture (real, band-limited) never moves more than 2 codes, while a full-range
# pseudo-random plane reaches these bounds (measured at 192x64).
HIGH_CONTRAST_BOUNDS = {3: 2, 7: 4}


def _pseudo_random_gray16(width=192, height=64):
    """A deterministic full-range 16-bit plane: 8830 distinct values."""
    rows = (
        (
            np.add.outer(
                np.arange(height, dtype=np.uint64) * 2654435761,
                np.arange(width, dtype=np.uint64) * 40503,
            )
            + 12345
        )
        >> 7
    ) & 0xFFFF
    rows = rows.astype(np.uint16)
    blank = vs.core.std.BlankClip(width=width, height=height, format=vs.GRAY16, color=0)

    def fill(n, f):
        out = f.copy()
        stride = out.get_stride(0)
        buf = np.ctypeslib.as_array(
            ctypes.cast(out.get_write_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
            shape=(height, stride),
        )
        buf[:, : width * 2] = rows.view(np.uint8).reshape(height, width * 2)
        return out

    return blank.std.ModifyFrame(blank, fill)


@pytest.mark.parametrize("ratio", sorted(HIGH_CONTRAST_BOUNDS))
def test_u16_residual_is_the_reference_coefficient_quantization(ratio):
    """On adversarial content the u16 residual is the reference's coefficients.

    resize2 rounds each output from a 14-bit integer weighted sum, this filter
    from the exact f32 mean, so the two differ by a few codes wherever the tap
    count's reciprocal is not an integer coefficient, and by nothing at all where
    it is (the power-of-two ratios). The number is content-dependent: the
    fixture's real content stays within 2 codes, a full-range plane reaches the
    bounds below. Pinned so the residual is a known quantity rather than a
    tolerance nobody re-measures, and so a switch to an integer coefficient path
    has to update it deliberately.
    """
    clip = _pseudo_random_gray16()
    width, height = _target(clip, ratio)
    worst = _worst(_box(clip, width, height), _ref(clip, width, height))
    assert worst <= HIGH_CONTRAST_BOUNDS[ratio], f"{ratio}: max|d|={worst}"


@pytest.mark.parametrize(
    "fmt,width,height",
    [
        ("420p16", 48, 24),
        ("420p16", 960, 480),
        ("422p16", 48, 96),
        ("440p16", 288, 144),
        ("411p16", 960, 480),
        ("420ph", 288, 144),
        ("420ph", 48, 96),
        ("420ps", 48, 96),
    ],
)
def test_chroma_siting_matches_resize2(clip_yuv444p16, fmt, width, height):
    """Subsampled chroma follows ``_ChromaLocation``, which can change per frame.

    The fixtures are all centre-sited, where the plane scales like a gray clip.
    Frame 0 has no property (resize2 assumes left). At 4x down and 5x up the
    shifted window crosses the plane's edge, on either side for top and bottom.
    """
    subsampling = {"420": (1, 1), "422": (1, 0), "440": (0, 1), "411": (2, 0)}[fmt[:3]]
    kind = {"p16": (vs.INTEGER, 16), "ph": (vs.FLOAT, 16), "ps": (vs.FLOAT, 32)}[fmt[3:]]
    target = vs.core.query_video_format(vs.YUV, *kind, *subsampling)
    clip = clip_yuv444p16.std.CropAbs(192, 96, 200, 100)[0].resize.Bicubic(format=target.id)
    clip = vs.core.std.Splice(
        [clip.std.RemoveFrameProps("_ChromaLocation")]
        + [clip.std.SetFrameProps(_ChromaLocation=loc) for loc in range(6)]
    )
    out, ref = _box(clip, width, height), _ref(clip, width, height)
    assert _worst(out, ref, range(7), (1, 2)) <= (1.2e-7 if fmt[3:] == "ps" else 0)


def test_rejects_unknown_chroma_location(clip_yuv420p16):
    """A value outside the six sitings is a frame error, as in resize2."""
    clip = clip_yuv420p16.std.SetFrameProps(_ChromaLocation=6)
    with pytest.raises(vs.Error, match="_ChromaLocation"):
        _box(clip, 320, 180).get_frame(0)


# resize2's tap set is decided by zimg's coordinate loop, not by a cell formula. At a
# boundary that lands exactly on a sample centre the two disagree, which odd source sizes
# make common (613 -> 306, 613 -> 612) and the uncropped clip never has.
@pytest.mark.parametrize(
    "fmt,crop,size,bound",
    [
        # A 3-tap run at the edge can move a code or two; the old formula moved thousands.
        ("gray16", {"right": 27}, (306, 180), 2),
        ("gray16", {"right": 27}, (612, 180), 2),
        ("gray16", {"right": 27}, (920, 180), 0),
        ("grayh", {"right": 1}, (319, 180), F16_STEP),
        ("grays", {"bottom": 7}, (640, 176), 1.2e-7),
    ],
)
def test_odd_sizes_match_resize2(request, fmt, crop, size, bound):
    clip = request.getfixturevalue(f"clip_{fmt}").std.Crop(**crop)
    assert _worst(_box(clip, *size), _ref(clip, *size)) <= bound


def test_one_axis_omitted_matches_resize2(clip_gray16):
    """An axis that keeps its size takes the source's and passes through."""
    clip = clip_gray16
    for kwargs in ({"width": 320}, {"height": 180}, {"width": 1280}, {"height": 720}):
        size = kwargs.get("width", clip.width), kwargs.get("height", clip.height)
        assert _worst(vs.core.vsfeel.Box(clip, **kwargs), _ref(clip, *size)) <= 1, kwargs


def test_tiny_subsampled_target(clip_yuv420p16):
    """A legal small target (chroma 2x2/1x1) must match resize2 on every plane."""
    small = clip_yuv420p16.std.Crop(right=632, bottom=352)  # 8x8 luma
    for size in ((4, 4), (2, 2)):
        assert _worst(_box(small, *size), _ref(small, *size)) <= 1, size


def test_identity(clip_gray16, clip_grayh, clip_grays):
    """Omitting the size, or asking for the input size, copies the plane."""
    for clip in (clip_gray16, clip_grayh, clip_grays):
        for node in (_box(clip, 640, 360), vs.core.vsfeel.Box(clip)):
            assert _worst(node, clip) == 0


def test_stays_on_the_gpu_and_keeps_props(clip_gray16):
    resident = vs.core.std.GPUUpload(clip=clip_gray16)
    node, transfers = _transfers(lambda: _box(resident, 320, 180))
    assert node.gpu_resident and not transfers, transfers
    assert_preserves_frame_props(lambda clip: _box(clip, 320, 180), clip_gray16)


def test_rejects_8bit(clip_gray8):
    with pytest.raises(Exception, match="bitdepth"):
        _box(clip_gray8, clip_gray8.width // 2, clip_gray8.height)


def test_rejects_non_positive(clip_grays):
    with pytest.raises(Exception, match="positive"):
        _box(clip_grays, 0, clip_grays.height)


_BAD_DIM_SCRIPT = """
import sys
import vapoursynth as vs

core = vs.core
fmt = getattr(vs, sys.argv[1])
clip = core.std.BlankClip(width=8, height=8, format=fmt, length=2)
try:
    core.vsfeel.Box(clip, width=int(sys.argv[2]), height=int(sys.argv[3]))
except vs.Error as exc:
    print("rejected: %s" % exc)
    raise SystemExit(0)
print("accepted")
raise SystemExit(1)
"""


def test_rejects_illegal_subsampled_output_dimensions():
    """An output size the format cannot store must be a vs.Error, not a crash.

    The output-stride probe frame is created at the requested size, and
    VapourSynth treats an illegal subsampled size as a fatal error (printing
    and terminating the process). This has to run in a subprocess because the
    pre-fix behaviour aborts the interpreter.
    """
    cases = (
        ("YUV420P16", 5, 4),
        ("YUV420P16", 4, 3),
        ("YUV422P16", 5, 4),
        ("YUV420PH", 5, 4),
    )
    for fmt, width, height in cases:
        proc = subprocess.run(
            [sys.executable, "-c", _BAD_DIM_SCRIPT, fmt, str(width), str(height)],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "MANGOHUD": "0"},
        )
        assert proc.returncode == 0, (
            f"{fmt} {width}x{height} did not return a normal error: "
            f"exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )
        assert "rejected:" in proc.stdout, proc.stdout
        assert "multiple of" in proc.stdout, proc.stdout


def test_box_parallel_load_matches_serial(clip_grays):
    """The pipelined multi-frame request path must match sequential requests."""
    par = eval_parallel(lambda c: _box(c, 320, 180), clip_grays, dtype=np.float32)
    ref = cpu_node(_box(clip_grays, 320, 180))
    for n in range(clip_grays.num_frames):
        seq = plane_to_ndarray(ref.get_frame(n), 0, np.float32)
        assert np.array_equal(par[n], seq), f"parallel/serial mismatch at frame {n}"
