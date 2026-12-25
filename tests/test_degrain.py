"""``core.vsfeel.Super`` and ``core.vsfeel.Degrain`` against MVUtensils.

Degrain gets MVUtensils' own vectors, so a wrong search cannot hide or cause an
error here. Integers must be identical. MVUtensils' floats depend on the CPU: ours are
those of its build without fused multiply-add, the others round some sums once less.

Noise is the hardest clip: its vectors point everywhere, by half pixels and into
the padding, and high thresholds keep all of them.

Run from the repository root:  tools/test.sh tests/test_degrain.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import cpu_node, reference_or_skip, transfers
from harness import assert_same, make_clip, pixels

reference_or_skip("mvu", "Super")

from mv_reference import (
    feel_super_planes,
    mvu_super_planes,
    super_geometry,
    vectors_from_mvu,
)

core = vs.core
FLOAT_TOL = 5e-7
ALL = {"thsad": 16000, "thscd1": 16000}  # keeps every vector of a noise clip


def noise(fmt, size, frames=6):
    blank = core.std.BlankClip(None, *size, getattr(vs, fmt), frames, keep=True)

    def fill(n, f):
        f, rng = f.copy(), np.random.default_rng(n)
        top = 1 << f.format.bits_per_sample
        for p in range(f.format.num_planes):
            a = np.asarray(f[p])
            a[:] = rng.random(a.shape) if a.dtype.kind == "f" else rng.integers(0, top, a.shape)
        return f

    clip = core.std.ModifyFrame(blank, blank, fill)
    core.std.SetVideoCache(clip, mode=1, fixedsize=1, maxsize=frames)
    return clip


def cuts(fmt, size):
    """Two frames, then two of their negative, and so on."""
    clip = make_clip(fmt, size)[:8]
    return core.std.FrameEval(clip, lambda n: clip if n % 4 < 2 else clip.std.Invert())


def blocks(blksize):
    w, h = blksize if isinstance(blksize, tuple) else (blksize, blksize)
    return {"blksize": [w, h], "overlap": [w // 2, h // 2]}


@pytest.mark.parametrize(
    "fmt,size,args",
    [
        ("YUV420P16", (330, 190), blocks(64)),
        ("YUV420P16", (200, 120), {**blocks(8), "onelevel": 1}),
        ("YUV420P16", (200, 120), {**blocks(8), "pad": [10, 32]}),
        ("YUV422P16", (202, 117), {"blksize": [16, 8], "overlap": [4, 0]}),
        ("YUV444P16", (201, 121), {**blocks(8), "pad": [7, 3]}),  # rows start in mid-word
        ("GRAY16", (201, 117), blocks(16)),
        ("GRAY16", (1, 1), blocks(8)),
        ("YUV420PS", (202, 122), {**blocks(16), "pad": 4}),
        ("YUV420P8", (330, 190), blocks(16)),
        ("YUV444P8", (201, 121), {**blocks(8), "pad": [7, 3]}),
        ("YUV422P10", (202, 117), blocks(8)),
        ("YUV420P16", (202, 122), {**blocks(8), "pel": 1, "pad": 2}),
        ("YUV420P16", (202, 122), {**blocks(8), "rfilter": 0}),
        ("YUV444P8", (201, 121), {**blocks(8), "rfilter": 2, "pad": 1}),
        ("YUV420PS", (202, 122), {**blocks(8), "rfilter": 0}),
        ("YUV420PS", (202, 122), {**blocks(8), "rfilter": 2, "pad": 2}),
        ("YUV420P16", (202, 122), {**blocks(8), "sharp": 0}),
        ("YUV444P8", (201, 121), {**blocks(8), "sharp": 1, "pad": 1}),
        ("YUV420PS", (202, 122), {**blocks(8), "sharp": 0}),
        ("YUV420PS", (202, 122), {**blocks(8), "sharp": 1}),
    ],
    ids=str,
)
def test_super_matches_reference(fmt, size, args):
    """Every plane of every level, padding included."""
    clip = noise(fmt, size, 2)
    want, got = core.mvu.Super(clip, **args), cpu_node(core.vsfeel.Super(clip, **args))
    want, got = want.get_frame(1), got.get_frame(1)
    assert super_geometry(got) == {**super_geometry(want), "Sharp": args.get("sharp", 2)}
    expected = mvu_super_planes(want)
    for level, planes in enumerate(feel_super_planes(got, expected)):
        for p, (a, b) in enumerate(zip(planes, expected[level], strict=True)):
            worst = np.abs(a.astype(np.float64) - b).max()
            assert worst <= (FLOAT_TOL if fmt.endswith("S") else 0), f"level {level}, plane {p}"


def search(clip, tr, blksize, **args):
    grid = blocks(blksize)
    grid["overlap"] = args.pop("overlap", grid["overlap"])
    sup = core.mvu.Super(clip, **grid, **args)
    return sup, core.mvu.AnalyseMany(sup, radius=tr, mvlambda=100, **grid)


def compare(clip, tr, blksize, tmp_path, general=False, **args):
    made = {key: args.pop(key) for key in ("overlap", "pel", "pad", "sharp") if key in args}
    sup, vectors = search(clip, tr, blksize, **made)
    actual = core.vsfeel.Degrain(
        clip,
        vectors_from_mvu(vectors),
        super=core.vsfeel.Super(clip, **blocks(blksize) | made, onelevel=1) if general else None,
        **args,
    )
    expected = core.mvu.Degrain(clip, sup, vectors, **args)
    tol = FLOAT_TOL if clip.format.sample_type is vs.FLOAT else 0.0
    changed = False
    for n in range(clip.num_frames):  # the first and last ones have fewer references
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"frame {n}", tol, float(tol > 0))
        changed |= any(not np.array_equal(x, y) for x, y in zip(b, pixels(clip, n), strict=True))
    assert changed, "the reference did nothing"


@pytest.mark.parametrize(
    "fmt,size,tr,blksize,args",
    [
        ("YUV420P16", (200, 120), 2, 8, ALL),
        ("YUV420P16", (330, 190), 1, 16, ALL),
        ("YUV420P16", (330, 190), 2, 64, ALL),
        ("YUV420P16", (200, 120), 3, 8, {**ALL, "thsad2": 9000}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "limit": [300.0, 999.4]}),
        ("YUV420P16", (200, 120), 2, 8, {**ALL, "thsad": [16000, 9000]}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "planes": [2]}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "weights": [1, 2, 1]}),
        ("YUV420P16", (200, 120), 2, 8, {**ALL, "weights": [98, 0, 49, 1677721, 3]}),
        ("YUV422P16", (202, 117), 1, 8, ALL),
        ("YUV440P16", (201, 118), 1, (16, 8), ALL),
        ("YUV444P16", (133, 101), 1, 8, ALL),
        ("GRAY16", (201, 117), 1, 32, ALL),
        ("GRAY16", (30, 10), 1, 16, ALL),  # a single row of blocks
        ("GRAY16", (6, 34), 1, 8, ALL),  # and a single column
        ("YUV420PS", (200, 120), 2, 8, ALL),
        ("YUV420PS", (202, 122), 1, 16, {**ALL, "limit": [0.01, 0.02]}),
        ("YUV420P16", (394, 262), 2, 128, ALL),
        ("YUV444P16", (260, 134), 1, (128, 64), {**ALL, "limit": 300.0}),
        ("YUV420PS", (394, 262), 1, 128, ALL),
        ("YUV420P16", (202, 122), 2, (16, 8), ALL),
        ("YUV420PS", (202, 122), 1, (32, 16), ALL),
        ("YUV420P16", (330, 190), 1, (64, 32), ALL),
        ("YUV420P8", (330, 190), 2, 16, ALL),
        ("YUV420P8", (201 * 2, 117 * 2), 1, 8, {**ALL, "limit": [3.0, 5.4]}),
        ("YUV444P8", (133, 101), 1, 8, ALL),
        ("YUV422P10", (202, 117), 1, 16, {**ALL, "limit": 20.0}),
        ("YUV420P16", (202, 122), 2, 8, {**ALL, "pel": 1, "pad": 2}),
        ("YUV444P8", (133, 101), 1, 16, {**ALL, "pel": 1}),
        ("YUV420PS", (202, 122), 1, 8, {**ALL, "pel": 1}),
    ],
    ids=str,
)
def test_degrain_matches_reference(fmt, size, tr, blksize, args, tmp_path):
    compare(noise(fmt, size), tr, blksize, tmp_path, **args)


@pytest.mark.parametrize(
    "fmt,size,tr,blksize,args",
    [
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "overlap": 4}),
        ("YUV420P16", (202, 122), 2, 8, {**ALL, "overlap": 2}),  # 3 samples apart in chroma
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "overlap": 0}),
        ("GRAY16", (201, 117), 1, (32, 16), {**ALL, "overlap": [5, 0]}),
        ("GRAY16", (30, 10), 1, 16, {**ALL, "overlap": 3}),
        ("GRAY16", (6, 34), 1, 8, {**ALL, "overlap": 3}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "pad": 2, "limit": [300.0, 99.4]}),
        ("YUV444P16", (101, 61), 1, 4, ALL),
        ("YUV420P16", (202, 122), 2, (8, 4), ALL),
        ("YUV420PS", (202, 122), 1, (8, 4), {**ALL, "overlap": [2, 0]}),
        ("YUV420P16", (202, 122), 1, (16, 8), {**ALL, "overlap": [4, 2]}),
        ("YUV420P16", (394, 262), 1, 128, {**ALL, "overlap": 32}),
        ("YUV420P16", (202, 122), 2, 16, {**ALL, "sharp": 0}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "sharp": 1, "planes": [2]}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "pel": 1, "overlap": 2}),
        ("YUV420P8", (202, 122), 2, 16, {**ALL, "overlap": 4, "limit": 9.0}),
        ("YUV422P10", (202, 117), 1, 8, {**ALL, "sharp": 1, "thsad": [16000, 9000]}),
        ("YUV420PS", (202, 122), 2, 16, {**ALL, "overlap": 4}),
        ("YUV420PS", (202, 122), 1, 8, {**ALL, "sharp": 1, "limit": 0.02}),
    ],
    ids=str,
)
def test_general_kernel_matches_reference(fmt, size, tr, blksize, args, tmp_path):
    """What takes the references from a super clip."""
    compare(noise(fmt, size), tr, blksize, tmp_path, general=True, **args)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420PS"])
def test_a_super_changes_nothing(fmt, tmp_path):
    """Which kernel runs depends on the options alone."""
    clip = noise(fmt, (202, 122))
    vectors = vectors_from_mvu(search(clip, 2, 8)[1])
    sup = core.vsfeel.Super(clip, **blocks(8))
    a, b = (core.vsfeel.Degrain(clip, vectors, super=s, **ALL) for s in (None, sup))
    assert_same(pixels(a, 2), pixels(b, 2), tmp_path, "with and without a super")


@pytest.mark.parametrize("args", [{}, {"thscd1": 100, "thscd2": 20.0, "thsad": 900}], ids=str)
def test_scene_changes(args, tmp_path):
    """References behind a cut are left out, and which ones depends on both thresholds."""
    compare(cuts("YUV420P16", (320, 180)), 2, 8, tmp_path, **args)


def test_radius_takes_the_nearest_vectors(tmp_path):
    clip = noise("GRAY16", (200, 120))
    sup, vectors = search(clip, 3, 8)
    actual = core.vsfeel.Degrain(clip, vectors_from_mvu(vectors), radius=1, **ALL)
    expected = core.mvu.Degrain(clip, sup, vectors[:2], **ALL)
    assert_same(pixels(actual, 3), pixels(expected, 3), tmp_path, "radius=1 of 3")


def test_center(tmp_path):
    """The clip that is averaged can differ from the one its references come from."""
    clip = make_clip("YUV420P16", (320, 180))[:4]
    center = core.std.BoxBlur(clip)
    sup, vectors = search(clip, 1, 8)
    args = {"thsad": 900, "limit": 200.0}
    actual = core.vsfeel.Degrain(clip, vectors_from_mvu(vectors), center=center, **args)
    expected = core.mvu.Degrain(
        clip, sup, vectors, centersuper=core.mvu.Super(center, **blocks(8)), **args
    )
    assert_same(pixels(actual, 1), pixels(expected, 1), tmp_path, "center")


def test_half_is_rounded_float(tmp_path):
    """MVUtensils has no f16: the output is the f32 output, rounded once."""
    half = make_clip("YUV420PH", (320, 180))[:3]
    full = core.resize.Point(half, format=vs.YUV420PS)
    vectors = vectors_from_mvu(search(full, 1, 8)[1])
    actual, expected = (pixels(core.vsfeel.Degrain(c, vectors), 1) for c in (half, full))
    assert_same(actual, [p.astype(np.float16) for p in expected], tmp_path, "f16")


def test_simultaneous_requests_on_the_gpu(tmp_path):
    clip = core.std.GPUUpload(core.std.SetFrameProps(make_clip("YUV420P16", (320, 180)), MyTag=7))
    vectors = vectors_from_mvu(search(cpu_node(clip), 2, 8)[1])
    core.std.SetVideoCache(vectors, mode=1, fixedsize=1, maxsize=clip.num_frames)
    out, inserted = transfers(lambda: core.vsfeel.Degrain(clip, vectors))
    assert out.gpu_resident and not inserted, inserted
    serial = [pixels(core.vsfeel.Degrain(clip, vectors), n) for n in range(clip.num_frames)]
    node = cpu_node(out)
    for n, future in enumerate([node.get_frame_async(n) for n in range(clip.num_frames)]):
        with future.result(timeout=120) as f:
            assert f.props["MyTag"] == 7
            assert_same([np.asarray(p).copy() for p in f], serial[n], tmp_path, f"frame {n}")


@pytest.mark.parametrize(
    "fmt,args,message",
    [
        ("GRAY32", {}, "8 to 16-bit"),
        ("RGB48", {}, "8 to 16-bit"),
        ("GRAY16", {"pel": 4}, "pel"),
        ("GRAY16", {"sharp": 3}, "sharp"),
        ("GRAY16", {"rfilter": 3}, "rfilter"),
        ("GRAY16", {"blksize": 12}, "power of two"),
        ("GRAY16", {"overlap": 6}, "overlap"),
        ("YUV420P16", {"pad": 5}, "pad"),
    ],
)
def test_super_rejects(fmt, args, message):
    clip = core.std.BlankClip(format=getattr(vs, fmt), width=64, height=64, length=1)
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Super(clip, **{"blksize": 8, "overlap": 4, **args})


@pytest.mark.parametrize(
    "grid,args,message",
    [
        ({}, {"radius": 2}, "radius"),
        ({}, {"thsad": -1}, "thsad"),
        ({}, {"thsad2": 1 << 30}, "thsad"),
        ({}, {"thsad": [1, 2, 3]}, "one value"),
        ({}, {"limit": 0.0}, "limit"),
        ({}, {"weights": [1, 1]}, "3 values"),
        ({}, {"weights": [1, 1, -1]}, "weights"),
        ({}, {"thscd1": 16321}, "thscd1"),
        ({}, {"thscd2": 101.0}, "thscd2"),
        ({"overlap": 2}, {}, r"blksize=\[8, 8\], overlap=\[2, 2\]"),
        ({"blksize": 4, "overlap": 2}, {}, "need super="),
        ({"pad": 8}, {}, r"pad=\[8, 8\], pel=2, sharp=2, onelevel=1"),
        ({"pel": 4}, {}, "pel"),
    ],
    ids=str,
)
def test_degrain_rejects(grid, args, message):
    clip = core.std.BlankClip(format=vs.YUV420P16, width=64, height=64, length=2)
    grid = {"blksize": 8, "overlap": 4, **grid}
    sup = core.mvu.Super(clip, **grid)
    grid = {key: grid[key] for key in ("blksize", "overlap")}
    vectors = vectors_from_mvu(core.mvu.AnalyseMany(sup, **grid))
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Degrain(clip, vectors, **args)


def test_degrain_rejects_other_clips():
    clip = core.std.BlankClip(format=vs.GRAY16, width=64, height=64, length=2)
    vectors = vectors_from_mvu(search(clip, 1, 8)[1])
    with pytest.raises(vs.Error, match="another size"):
        core.vsfeel.Degrain(core.std.CropAbs(clip, 32, 64), vectors)
    with pytest.raises(vs.Error, match="AnalyseMany"):
        core.vsfeel.Degrain(clip, clip)
    spliced = core.std.Splice([vectors, core.std.BlankClip(vectors, 640)], mismatch=True)
    with pytest.raises(vs.Error, match="constant"):
        core.vsfeel.Degrain(clip, spliced)
    with pytest.raises(vs.Error, match="center"):
        core.vsfeel.Degrain(clip, vectors, center=clip[0])
