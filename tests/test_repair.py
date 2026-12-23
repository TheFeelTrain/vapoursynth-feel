"""Tests for ``core.vsfeel.Repair`` against ``zsmooth.Repair``.

Every mode here is checked against zsmooth over the full frame, edges included.
The kernel mirrors edges like zsmooth does. Plain core filters would repeat the
edge pixel instead, so they would not match there.

Run from the repository root:  tools/test.sh tests/test_repair.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import eval_parallel, plane, transfers as _transfers

# Modes with a GPU kernel.
RANK_MODES = [1, 2, 3, 4, 11, 12, 13, 14]


def _dtype(fmt):
    """Numpy type for one sample."""
    if fmt.sample_type == vs.FLOAT:
        return np.float16 if fmt.bits_per_sample == 16 else np.float32
    return np.uint16


def _read(node, n=0, p=0):
    """One plane as float64. Downloads from the GPU first if needed."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    return plane(node.get_frame(n), p, dtype=_dtype(node.format)).astype(np.float64)


def _guide(clip):
    """A second input that is not the first.

    With the same clip twice, modes 1 and 11-14 return their input by
    definition and swapped inputs go unnoticed.
    """
    return vs.core.std.FlipHorizontal(clip)


def _run(clip, mode=3, planes=None):
    up, guide = (vs.core.std.GPUUpload(clip=c) for c in (clip, _guide(clip)))
    return vs.core.vsfeel.Repair(up, guide, mode=mode, planes=planes)


@pytest.mark.parametrize("mode", RANK_MODES)
def test_repair_matches_zsmooth(clip_gray16, mode):
    """Each mode matches zsmooth exactly, edges included."""
    ref = vs.core.zsmooth.Repair(clip_gray16, _guide(clip_gray16), [mode])
    out = _run(clip_gray16, mode)

    assert out.gpu_resident
    for n in (0, 7, 23):
        assert np.array_equal(_read(out, n), _read(ref, n)), (mode, n)


@pytest.mark.parametrize(
    "clip_name",
    [
        "clip_grays",
        "clip_grayh",
        "clip_yuv420p16",
        "clip_rgbs",
        "clip_rgbh",
        "clip_rgb48",
    ],
)
def test_repair_matches_zsmooth_depths(request, clip_name):
    """Each depth's kernel, on Gray, on subsampled chroma and on RGB planes."""
    clip = request.getfixturevalue(clip_name)
    num_planes = clip.format.num_planes

    for mode in RANK_MODES:
        ref = vs.core.zsmooth.Repair(clip, _guide(clip), [mode])
        out = _run(clip, mode)
        for p in range(num_planes):
            assert np.array_equal(_read(out, 0, p), _read(ref, 0, p)), (
                clip_name,
                mode,
                p,
            )


def test_repair_is_resident(clip_gray16):
    """Nothing runs on the CPU. Only the Repair step runs."""
    out, insertions = _transfers(lambda: _run(clip_gray16))

    assert out.gpu_resident
    assert insertions == []


def test_repair_per_plane_modes(clip_yuv420p16):
    """A list of modes picks one mode per plane, like the reference."""
    modes = [3, 12, 12]

    ref = vs.core.zsmooth.Repair(clip_yuv420p16, _guide(clip_yuv420p16), modes)
    out = _run(clip_yuv420p16, modes)

    for p in range(3):
        assert np.array_equal(_read(out, 0, p), _read(ref, 0, p)), p


@pytest.mark.parametrize("mode", [3, 12])
def test_repair_matches_zsmooth_on_a_pitched_crop(clip_yuv420p16, mode):
    """A cropped frame reads by the live stride, which is wider than its rows."""
    cropped = vs.core.std.Crop(clip_yuv420p16, right=10, bottom=2)
    assert (cropped.width, cropped.height) == (630, 358)

    ref = vs.core.zsmooth.Repair(cropped, _guide(cropped), [mode])
    out = _run(cropped, mode)
    for p in range(3):
        for n in (0, 11):
            assert np.array_equal(_read(out, n, p), _read(ref, n, p)), (mode, p, n)


def test_repair_zero_mode_skips_one_plane(clip_yuv420p16):
    """A 0 entry leaves its plane alone while the other two still run."""
    modes = [0, 3, 12]

    ref = vs.core.zsmooth.Repair(clip_yuv420p16, _guide(clip_yuv420p16), modes)
    out = _run(clip_yuv420p16, modes)

    for p in range(3):
        assert np.array_equal(_read(out, 0, p), _read(ref, 0, p)), p


def test_repair_planes_passthrough(clip_yuv420p16):
    """Skipped planes are left alone, bit for bit."""
    out = vs.core.std.GPUDownload(clip=_run(clip_yuv420p16, 3, [0]))

    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(out.get_frame(0), p, dtype=np.uint16),
        )


def test_repair_all_zero_modes_is_the_source_frame(clip_yuv420p16):
    """A frame with no processed plane is the source frame itself.

    This is the early-out path: no output frame is allocated and no command
    buffer is submitted, unlike the per-plane sharing a mode-0 entry uses.
    """
    out = vs.core.std.GPUDownload(clip=_run(clip_yuv420p16, [0, 0, 0]))
    src_frame, dst_frame = clip_yuv420p16.get_frame(0), out.get_frame(0)

    for p in range(3):
        assert np.array_equal(
            plane(src_frame, p, dtype=np.uint16), plane(dst_frame, p, dtype=np.uint16)
        ), p


def test_repair_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The per-frame staging copy may not move a sample.

    Staging defaults on for NVIDIA and off elsewhere, so on this box the copy is
    only exercised when a test forces it. Both input shapes are pinned: two
    distinct planes, and `Repair(clip, clip)`, where one copy is bound twice.
    """
    up = vs.core.std.GPUUpload(clip=clip_gray16)
    # Any second clip gives the two inputs distinct buffers.
    blurred = vs.core.std.GPUUpload(
        clip=vs.core.std.Convolution(clip_gray16, [1, 1, 1, 1, 1, 1, 1, 1, 1])
    )

    for name, ref in (("distinct", blurred), ("aliased", up)):
        monkeypatch.setenv("VSFEEL_REPAIR_STAGE", "0")
        direct = vs.core.vsfeel.Repair(up, ref, mode=[3])
        monkeypatch.setenv("VSFEEL_REPAIR_STAGE", "1")
        staged = vs.core.vsfeel.Repair(up, ref, mode=[3])
        for n in (0, 7, 23):
            assert np.array_equal(_read(direct, n), _read(staged, n)), (name, n)
    monkeypatch.delenv("VSFEEL_REPAIR_STAGE", raising=False)


@pytest.mark.parametrize(
    "clip_name,size,mode",
    [("clip_gray16", (1, 1), 3), ("clip_yuv420p16", (2, 2), 12)],
)
def test_repair_tiny_planes_are_the_input(request, clip_name, size, mode):
    """A one-sample plane comes back unchanged in both kernel shapes.

    zsmooth's fold underflows here and reads past the plane; the clamp in the
    neighbour step is what keeps the same call in bounds, so there is no
    reference to compare against.
    """
    src = request.getfixturevalue(clip_name)
    clip = vs.core.std.Crop(src, right=src.width - size[0], bottom=src.height - size[1])
    out = vs.core.std.GPUDownload(clip=vs.core.vsfeel.Repair(clip, clip, mode=mode))
    src_frame, dst_frame = clip.get_frame(0), out.get_frame(0)
    dtype = _dtype(clip.format)

    for p in range(clip.format.num_planes):
        assert np.array_equal(plane(src_frame, p, dtype=dtype), plane(dst_frame, p, dtype=dtype)), p


def test_repair_accepts_the_reference_argument_name(clip_gray16):
    """`repairclip=` works like `repair=`, and the mode defaults to 3."""
    up = vs.core.std.GPUUpload(clip=clip_gray16)
    guide = _guide(clip_gray16)
    ref = _read(vs.core.zsmooth.Repair(clip_gray16, guide, [3]))

    for kwargs in ({"repair": guide}, {"repairclip": guide}):
        assert np.array_equal(_read(vs.core.vsfeel.Repair(up, **kwargs)), ref), kwargs

    with pytest.raises(Exception, match="repairclip"):
        vs.core.vsfeel.Repair(up)


def test_repair_ignores_modes_for_planes_the_clip_lacks(clip_gray16, clip_yuv420p16):
    """A Gray clip reads only the first entry, so a junk trailing one is inert.

    The same list is read on a YUV clip, whose second plane makes it an error.
    """
    assert np.array_equal(_read(_run(clip_gray16, [3, 5])), _read(_run(clip_gray16)))

    up = vs.core.std.GPUUpload(clip=clip_yuv420p16)
    with pytest.raises(Exception, match="no GPU kernel"):
        vs.core.vsfeel.Repair(up, up, mode=[3, 5])


def test_repair_validation(clip_gray16):
    """Bad modes and mismatched clips fail at creation."""
    up = vs.core.std.GPUUpload(clip=clip_gray16)
    with pytest.raises(Exception, match="no GPU kernel"):
        vs.core.vsfeel.Repair(up, up, mode=[5])

    other = vs.core.std.BlankClip(width=64, height=32, format=vs.GRAY16)
    with pytest.raises(Exception, match="must match"):
        vs.core.vsfeel.Repair(up, other, mode=[3])

    eight = vs.core.std.BlankClip(width=64, height=32, format=vs.GRAY8)
    with pytest.raises(Exception, match="bitdepth"):
        vs.core.vsfeel.Repair(eight, eight, mode=[3])


def test_repair_parallel_load(clip_gray16):
    """Frames processed together match frames processed one by one."""
    serial = _run(clip_gray16, 4)
    frames = eval_parallel(_run, clip_gray16, mode=4)

    for n, frame in enumerate(frames):
        assert np.array_equal(frame, _read(serial, n)), n
