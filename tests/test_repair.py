"""Unit tests for ``core.vsfeel.Repair``, the device-side ``zsmooth.Repair``.

The oracle is zsmooth's own plugin. Every mode this kernel implements is one of
its square order statistics, so the comparison is exact over the whole frame,
border ring included: the kernel mirrors at the edge the way zsmooth does,
where ``std.Convolution`` (and the ``std.Minimum``/``std.Maximum`` shortcut)
would replicate.

Run from the repository root:  tools/test.sh tests/test_repair.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import eval_parallel, plane, transfers as _transfers

# The modes with a kernel: zsmooth's square order statistics.
RANK_MODES = [1, 2, 3, 4, 11, 12, 13, 14]


def _dtype(fmt):
    """The numpy dtype of one sample (conftest's helper stops at 16-bit ints)."""
    if fmt.sample_type == vs.FLOAT:
        return np.float16 if fmt.bits_per_sample == 16 else np.float32
    return np.uint16


def _read(node, n=0, p=0):
    """One visible plane as float64, downloading a resident frame explicitly."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    return plane(node.get_frame(n), p, dtype=_dtype(node.format)).astype(np.float64)


def _run(clip, mode=3, planes=None):
    up = vs.core.std.GPUUpload(clip=clip)
    return vs.core.vsfeel.Repair(up, up, mode=mode, planes=planes)


@pytest.mark.parametrize("mode", RANK_MODES)
def test_repair_matches_zsmooth(clip_gray16, mode):
    """Every ported mode is bit-exact against zsmooth, edges included."""
    ref = vs.core.zsmooth.Repair(clip_gray16, clip_gray16, [mode])
    out = _run(clip_gray16, mode)

    assert out.gpu_resident
    for n in (0, 7, 23):
        assert np.array_equal(_read(out, n), _read(ref, n)), (mode, n)


@pytest.mark.parametrize("clip_name", ["clip_grays", "clip_grayh"])
def test_repair_matches_zsmooth_depths(request, clip_name):
    """f32 and f16 sample storage select their own kernels, same selection."""
    clip = request.getfixturevalue(clip_name)

    for mode in RANK_MODES:
        ref = vs.core.zsmooth.Repair(clip, clip, [mode])
        out = _run(clip, mode)
        assert np.array_equal(_read(out), _read(ref)), (clip_name, mode)


def test_repair_is_resident(clip_gray16):
    """No host frame anywhere in the graph: the kernel is the only stage."""
    out, insertions = _transfers(lambda: _run(clip_gray16))

    assert out.gpu_resident
    assert insertions == []


def test_repair_per_plane_modes(clip_yuv420p16):
    """A per-plane mode list picks a kernel per plane, as the reference does."""
    modes = [3, 12, 12]

    ref = vs.core.zsmooth.Repair(clip_yuv420p16, clip_yuv420p16, modes)
    out = _run(clip_yuv420p16, modes)

    for p in range(3):
        assert np.array_equal(_read(out, 0, p), _read(ref, 0, p)), p


def test_repair_planes_passthrough(clip_yuv420p16):
    """An unselected plane is the source's, bit for bit."""
    out = vs.core.std.GPUDownload(clip=_run(clip_yuv420p16, 3, [0]))

    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(out.get_frame(0), p, dtype=np.uint16),
        )


def test_repair_validation(clip_gray16):
    """Modes without a kernel and mismatched clips are creation errors."""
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
    """Concurrent frames through the exec pool agree with the serial run."""
    serial = _read(_run(clip_gray16, 4), 0)
    frames = eval_parallel(lambda clip, **kw: _run(clip, **kw), clip_gray16, mode=4)

    assert np.array_equal(frames[0], serial)
    assert all(np.isfinite(f).all() for f in frames)
