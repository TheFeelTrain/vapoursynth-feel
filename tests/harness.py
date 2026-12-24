"""Shared checks for table-driven filter tests.

A filter's file is one `FilterTests` subclass: names, a table of reference cases
and a table of rejected calls. The test methods are inherited, so a new case is
one row. What only one filter does stays in its own file as a plain test.

A mismatch saves both frames and says where they differ. Nothing is retried: a
frame that is wrong once is a bug.
"""

from dataclasses import dataclass

import numpy as np
import pytest
import vapoursynth as vs

from conftest import CLIP_FRAMES, F16_STEP, cpu_node, reference_or_skip, source_clip, transfers

# Every check that needs no reference runs on these: one per sample type, each
# with subsampled chroma.
FORMATS = ("YUV420P16", "YUV420PH", "YUV420PS")

# A half store may land one step away where the f32 result sits on a rounding
# tie. That is a handful of samples per frame, so the share is bounded too: a
# store that truncates also stays within one step, but moves half the picture.
HALF_TIES = {"tol": F16_STEP, "share": 1e-3}


@dataclass(frozen=True)
class Case:
    """One comparison with the reference plugin."""

    fmt: str
    args: dict
    size: tuple | None = None  # crop to (width, height)
    poke: float | None = None  # written to the centre sample of plane 0
    tol: float = 0.0  # largest difference allowed
    share: float = 0.0  # fraction of samples allowed to differ at all

    def __str__(self):
        parts = [self.fmt, *(f"{k}={v}" for k, v in self.args.items())]
        if self.size:
            parts.append("%dx%d" % self.size)
        if self.poke is not None:
            parts.append(str(self.poke))
        return "-".join(parts).replace(" ", "")


def make_clip(fmt, size=None, poke=None):
    """The test clip in ``fmt``. A half clip is the f32 clip rounded once."""
    core = vs.core
    target = core.get_video_format(getattr(vs, fmt))
    clip = source_clip()
    if target.color_family == vs.GRAY:
        clip = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    matrix = {"matrix_in_s": "709"} if target.color_family == vs.RGB else {}
    if target.sample_type == vs.FLOAT:
        clip = core.resize.Bicubic(clip, format=target.replace(bits_per_sample=32).id, **matrix)
        clip = core.resize.Point(clip, format=target.id)
    else:
        clip = core.resize.Bicubic(clip, format=target.id, **matrix)
    if size:
        clip = core.std.CropAbs(clip, *size)
    if poke is not None:

        def write(n, f):
            out = f.copy()
            np.asarray(out[0])[f.height // 2, f.width // 2] = poke
            return out

        clip = core.std.ModifyFrame(clip, clip, write)
    return clip


def pixels(node, n):
    """A copy of every plane of frame ``n``."""
    with cpu_node(node).get_frame(n) as f:
        return [np.asarray(plane).copy() for plane in f]


def assert_same(actual, expected, tmp_path, what, tol=0.0, share=0.0):
    """Fail with the location unless every plane agrees, after saving both frames.

    Two non-finite samples agree; a finite and a non-finite one are infinitely
    far apart.
    """
    __tracebackhide__ = True
    for p, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert (a.shape, a.dtype) == (b.shape, b.dtype), f"{what}, plane {p}"
        x, y = a.astype(np.float64), b.astype(np.float64)
        finite_x, finite_y = np.isfinite(x), np.isfinite(y)
        diff = np.zeros(x.shape)
        np.subtract(x, y, out=diff, where=finite_x & finite_y)
        diff = np.abs(diff)
        diff[finite_x != finite_y] = np.inf
        worst, moved = diff.max(), np.count_nonzero(diff)
        if worst <= tol and moved <= share * diff.size:
            continue
        saved = tmp_path / "mismatch.npz"
        np.savez(
            saved,
            **{f"actual{i}": v for i, v in enumerate(actual)},
            **{f"expected{i}": v for i, v in enumerate(expected)},
        )
        row, col = np.unravel_index(diff.argmax(), diff.shape)
        rows, cols = np.nonzero(diff)
        pytest.fail(
            f"{what}, plane {p}: {moved} of {diff.size} samples differ "
            f"(allowed: {share:.2%}, by {tol:g}), all inside "
            f"x {cols.min()}..{cols.max()}, y {rows.min()}..{rows.max()}. Largest at "
            f"x={col}, y={row}: {a[row, col]} instead of {b[row, col]}. Both frames: {saved}",
            pytrace=False,
        )


class FilterTests:
    """Inherit this, name the class ``Test...`` and fill in the attributes."""

    name: str  # the function, in vsfeel and in the reference
    reference: str  # the reference plugin's namespace
    args: dict  # reaches every kernel and changes every plane of a YUV clip
    skip_luma: dict  # like args, but leaves plane 0 alone
    second_input: str | None = None  # this argument gets the clip mirrored
    switches: tuple = ()  # VSFEEL_* variables that may not change a sample
    half: dict = {}  # tolerance of the f16 output against the rounded f32 output
    cases: list  # of Case
    rejects: list  # of (format, args, error message)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not cls.switches:  # an empty list would leave three skipped tests
            cls.test_switch_changes_nothing = None

    def pytest_generate_tests(self, metafunc):
        tables = {
            "case": self.cases,
            "reject": self.rejects,
            "fmt": FORMATS,
            "switch": self.switches,
        }
        for argument, rows in tables.items():
            if argument in metafunc.fixturenames:
                metafunc.parametrize(argument, rows, ids=str)

    def call(self, plugin, clip, args):
        if self.second_input:
            args = {self.second_input: vs.core.std.FlipHorizontal(clip), **args}
        return getattr(plugin, self.name)(clip, **args)

    def run(self, clip, args=None):
        return self.call(vs.core.vsfeel, clip, self.args if args is None else args)

    def test_matches_reference(self, case, tmp_path):
        plugin = reference_or_skip(self.reference, self.name)
        clip = make_clip(case.fmt, case.size, case.poke)
        expected, actual = self.call(plugin, clip, case.args), self.run(clip, case.args)
        for n in (0, 11, 23):
            what = f"{self.name} against {self.reference}, {case}, frame {n}"
            assert_same(
                pixels(actual, n), pixels(expected, n), tmp_path, what, case.tol, case.share
            )

    def test_request_order(self, fmt, tmp_path):
        """Reversed, seeking and simultaneous requests give the frames a fresh filter gives."""
        clip = make_clip(fmt)
        expected = [pixels(self.run(clip), n) for n in range(CLIP_FRAMES)]
        orders = {
            "reversed": range(CLIP_FRAMES)[::-1],
            "seeking": (0, 20, 3, 3, 21, 1, 12, 23, 0, 11),
        }
        for order, frames in orders.items():
            node = self.run(clip)
            for n in frames:
                assert_same(pixels(node, n), expected[n], tmp_path, f"{order}, frame {n}")
        node = cpu_node(self.run(clip))
        for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
            with future.result(timeout=120) as f:
                actual = [np.asarray(plane).copy() for plane in f]
            assert_same(actual, expected[n], tmp_path, f"simultaneous, frame {n}")

    def test_output_frame(self, fmt):
        """Every plane changes, the properties survive, and the frame stays on the GPU."""
        tags = {"_DurationNum": 1001, "_DurationDen": 24000, "_Range": 0, "MyTag": 7}
        clip = vs.core.std.GPUUpload(clip=vs.core.std.SetFrameProps(make_clip(fmt), **tags))
        out, inserted = transfers(lambda: self.run(clip))
        assert out.gpu_resident and not inserted, inserted
        assert (out.format, out.num_frames) == (clip.format, clip.num_frames)
        for p, (a, b) in enumerate(zip(pixels(out, 5), pixels(clip, 5), strict=True)):
            assert not np.array_equal(a, b), f"plane {p} is the input"
        for n in (0, 11, 23):
            props = out.get_frame(n).props
            assert {key: props.get(key) for key in tags} == tags, f"frame {n}"

    def test_switch_changes_nothing(self, switch, fmt, tmp_path, monkeypatch):
        """The default follows the device, so both settings are forced."""
        clip = make_clip(fmt)
        nodes = []
        for value in "01":
            monkeypatch.setenv(switch, value)
            nodes.append(self.run(clip))
        for n in (0, 7, 23):
            off, on = (pixels(node, n) for node in nodes)
            assert_same(on, off, tmp_path, f"{switch}=1 against 0, frame {n}")

    def test_skipped_luma(self, fmt):
        """A skipped plane is a copy while the others are still processed."""
        clip = make_clip(fmt)
        node = self.run(clip, self.skip_luma)
        for n in (0, 11, 23):
            out, source = pixels(node, n), pixels(clip, n)
            assert np.array_equal(out[0], source[0]), f"luma changed at frame {n}"
            for p in (1, 2):
                assert not np.array_equal(out[p], source[p]), f"plane {p} skipped at frame {n}"

    def test_half_is_rounded_float(self, tmp_path):
        """f16 is a storage width: its output is the f32 output rounded once."""
        clip = make_clip("YUV420PH")
        half = self.run(clip)
        full = self.run(vs.core.resize.Point(clip, format=vs.YUV420PS))
        for n in (0, 11, 23):
            expected = [plane.astype(np.float16) for plane in pixels(full, n)]
            assert_same(pixels(half, n), expected, tmp_path, f"f16, frame {n}", **self.half)

    def test_rejects(self, reject):
        fmt, args, message = reject
        clip = vs.core.std.BlankClip(format=getattr(vs, fmt), width=64, height=64, length=2)
        with pytest.raises(vs.Error, match=message):
            self.run(clip, args)
