"""Tests of core.vsfeel.Model, which runs ArtCNN's networks from ONNX files.

The tests write small networks with random weights and compare the filter with the same
network computed in numpy. ArtCNN's own files are tested where vs-jetpack has them.
"""

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from artcnn_network import Network, network_file
from conftest import COMPARE_PRELUDE

core = vs.core

# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------


def _codes(fmt, full):
    """Scale and offset of 16-bit luma and chroma for 0..1, or None for floats."""
    if core.get_video_format(fmt).sample_type == vs.FLOAT:
        return None
    luma, chroma = (65535, 0), (65535, 0.5)
    if not full:
        luma, chroma = (56064, 4096), (57344, 4096)
    return [luma] * 3 if fmt == vs.RGB48 else [luma, chroma, chroma]


def _clip(pictures: np.ndarray, fmt: int, full: bool | None = None) -> vs.VideoNode:
    """A clip from pictures in 0..1, [frame][plane][y][x], marked with `full` as _Range."""
    codes = _codes(fmt, full if full is not None else fmt == vs.RGB48)

    def fill(n, f):
        out = f.copy()
        for p, plane in enumerate(pictures[n]):
            if codes:
                plane = np.round(plane * codes[p][0] + codes[p][1]).clip(0, 65535)
            np.asarray(out[p])[:] = plane
        if full is not None:
            out.props["_Range"] = int(full)
        return out

    count, _, height, width = pictures.shape
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=count)
    return blank.std.ModifyFrame(blank, fill)


def _planes(node: vs.VideoNode, n: int = 0) -> np.ndarray:
    with node.std.GPUDownload().get_frame(n) as frame:
        return np.stack([np.asarray(plane).copy() for plane in frame])


def _picture(planes: int, width: int = 67, height: int = 53, frames: int = 1) -> np.ndarray:
    """Noise above, hard edges below."""
    out = np.random.default_rng(3).random((frames, planes, height, width))
    y, x = np.mgrid[:height, :width]
    edges = [(x // 3 + y // 4) % 2, (x > y * 1.4) ^ (x % 17 == 0), (x // 9) % 2]
    out[:, :, height // 2 :] = np.stack(edges[:planes])[:, height // 2 :]
    return out


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

# Half floats inside cost at most this much; measured 0.0047.
LIMIT = 0.01

GRAY = (vs.GRAYS, vs.GRAYH, vs.GRAY16)
YUV = (vs.YUV444PS, vs.YUV444PH, vs.YUV444P16)
RGB = (vs.RGBS, vs.RGBH, vs.RGB48)


@pytest.mark.parametrize(
    "layout,width,planes_in,planes_out,formats",
    [
        ("C", 16, 1, 4, GRAY),
        ("C", 32, 1, 4, GRAY),
        ("R", 64, 1, 4, GRAY),
        ("R", 96, 1, 4, GRAY),
        ("R", 64, 1, 1, GRAY),
        ("R", 64, 3, 2, YUV),
        ("R", 64, 3, 3, YUV),
        ("R", 64, 3, 3, RGB),
        ("C", 16, 3, 3, RGB),
        ("C", 32, 3, 2, YUV),
        ("R", 96, 3, 3, RGB),
        ("R", 16, 1, 4, GRAY[:1]),
        ("C", 64, 1, 4, GRAY[:1]),
    ],
)
def test_pictures_match_numpy(tmp_path, layout, width, planes_in, planes_out, formats):
    """Every pair of first and last kernel, both layouts, and every depth and range."""
    network = Network(layout, width, planes_in, planes_out)
    path = network.write(tmp_path)
    picture = _picture(planes_in)
    want = network.run(picture[0])
    for fmt in formats:
        ranges = (None,) if core.get_video_format(fmt).sample_type == vs.FLOAT else (None, 0, 1)
        for full in ranges:
            source = _clip(picture, fmt, full)
            got = _planes(core.vsfeel.Model(source, path)).astype(np.float64)
            codes = _codes(fmt, full if full is not None else fmt == vs.RGB48)
            if codes:
                got = np.stack([(p - off) / scale for p, (scale, off) in zip(got, codes)])
            if planes_out == 2:  # planes 1 and 2
                got = got[1:]
            assert got.shape == want.shape
            assert np.abs(got - want).max() <= LIMIT, (fmt.name, full)


@pytest.mark.parametrize("half", [False, True], ids=["float32", "float16"])
def test_weights_in_both_types(tmp_path, half):
    """vs-jetpack converts files to half floats for its other backends."""
    network = Network("R", 16)
    picture = _picture(1)
    got = _planes(core.vsfeel.Model(_clip(picture, vs.GRAYS), network.write(tmp_path, half=half)))
    assert np.abs(got - network.run(picture[0])).max() <= LIMIT


@pytest.mark.parametrize("planes_in,planes_out", [(1, 4), (3, 2), (3, 3)])
def test_flexible_output(tmp_path, planes_in, planes_out):
    """vs-mlrt's way to return any number of planes, without leaving the GPU."""
    path = Network("C", 16, planes_in, planes_out).write(tmp_path)
    clip = _clip(_picture(planes_in), vs.GRAYS if planes_in == 1 else vs.YUV444PS)
    clip = clip.std.SetFrameProps(_DurationNum=1001, Tag=42)
    whole = core.vsfeel.Model(clip, path)
    out = core.vsfeel.Model(clip, path, flexible_output_prop="Plane")
    count = {4: 1, 2: 2, 3: 3}[planes_out]
    assert out["num_planes"] == count
    planes = [out["clip"].std.PropToClip(f"Plane{i}") for i in range(count)]
    assert all(x.gpu_resident and x.format.id == vs.GRAYS for x in planes)
    want = _planes(whole)
    if planes_out == 2:
        np.testing.assert_array_equal(want[0], _planes(clip.std.GPUUpload())[0])
        want = want[1:]
    np.testing.assert_array_equal(np.concatenate([_planes(x) for x in planes]), want)
    for node in (whole, *planes):
        props = node.get_frame(0).props
        assert (props["_DurationNum"], props["Tag"]) == (1001, 42)


@pytest.mark.parametrize("width,height", [(126, 74), (67, 53)])
@pytest.mark.parametrize(
    "layout,channels,planes_in,planes_out,fmt",
    [
        ("C", 16, 1, 4, vs.GRAYS),
        ("C", 32, 1, 4, vs.GRAY16),
        ("R", 64, 1, 4, vs.GRAYH),
        ("R", 96, 1, 4, vs.GRAYS),
        ("R", 64, 3, 2, vs.YUV444P16),
        ("R", 64, 3, 3, vs.RGBS),
    ],
)
def test_strips_and_kernels(
    monkeypatch, tmp_path, layout, channels, planes_in, planes_out, fmt, width, height
):
    """The picture doesn't depend on the strips, the kernel, or how it is recorded."""
    path = Network(layout, channels, planes_in, planes_out).write(tmp_path)
    clip = _clip(_picture(planes_in, width, height), fmt).std.GPUUpload()
    monkeypatch.setenv("VSFEEL_ARTCNN_COOPMAT", "0")

    def render(strip, tiles, recorded):
        monkeypatch.setenv("VSFEEL_ARTCNN_STRIP_H", str(strip))
        monkeypatch.setenv("VSFEEL_ARTCNN_TILES", str(tiles))
        monkeypatch.setenv("VSFEEL_ARTCNN_SEC_CB", str(recorded))
        return _planes(core.vsfeel.Model(clip, path))

    whole = render(0, 1, 0)
    settings = [(32, 1, 0), (32, 2, 0), (32, 1, 1)] + [(32, 4, 1)] * (channels == 32)
    for setting in settings:
        np.testing.assert_array_equal(render(*setting), whole, err_msg=str(setting))


@pytest.mark.parametrize("planes_in,planes_out,fmt", [(1, 4, vs.GRAYS), (3, 2, vs.YUV444P16)])
@pytest.mark.parametrize("flexible", [False, True])
def test_frames_at_once(monkeypatch, tmp_path, planes_in, planes_out, fmt, flexible):
    """Frames requested together share the scratch memory and are what each is alone."""
    count = 8
    clip = _clip(_picture(planes_in, frames=count), fmt).std.GPUUpload()
    path = Network("R", 32, planes_in, planes_out).write(tmp_path)
    monkeypatch.setenv("VSFEEL_ARTCNN_STRIP_H", "32")
    monkeypatch.setenv("VSFEEL_ARTCNN_SEC_CB", "1")

    def make():
        if not flexible:
            return core.vsfeel.Model(clip, path)
        out = core.vsfeel.Model(clip, path, flexible_output_prop="Plane")["clip"]
        return out.std.PropToClip("Plane0")

    alone, together = make(), make()
    start = threading.Barrier(count)

    def fetch(n):
        start.wait()
        return _planes(together, n)

    with ThreadPoolExecutor(count) as pool:
        got = list(pool.map(fetch, range(count)))
    for n in range(count):
        np.testing.assert_array_equal(got[n], _planes(alone, n))


@pytest.mark.parametrize("layout,width", [("C", 16), ("C", 32), ("R", 64)])
def test_matrices_of_32_lanes(monkeypatch, layout, width):
    """NVIDIA's kernels for matrix units. A Radeon takes them when its own are switched off, and
    a GPU without matrix units calculates the same in another way."""
    monkeypatch.setenv("VSFEEL_ARTCNN_COOPMAT", "1")
    monkeypatch.setenv("VSFEEL_ARTCNN_COOPMAT_AMD", "0")
    picture = _picture(1)
    got = _planes(core.vsfeel.Model(_clip(picture, vs.GRAYS), network_file(layout, width)))
    assert np.abs(got - Network(layout, width).run(picture[0])).max() <= LIMIT


def test_without_half_float_arithmetic():
    """NVIDIA's GPUs before Turing have none, and get kernels that calculate in 32 bits."""
    code = (
        COMPARE_PRELUDE
        + """
from artcnn_network import Network, network_file
from test_artcnn import LIMIT, _clip, _picture, _planes, core, vs
for layout, width in (("C", 16), ("C", 32), ("R", 64), ("R", 96)):
    picture = _picture(1)
    got = core.vsfeel.Model(_clip(picture, vs.GRAYS), network_file(layout, width))
    got, expected = _keep(_planes(got)), _keep(Network(layout, width).run(picture[0]))
    assert np.abs(got - expected).max() <= LIMIT, width
"""
    )
    env = {**os.environ, "VSFEEL_LIMIT_FLOAT16": "0"}
    subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent, env=env, check=True, timeout=300
    )


def test_turing_driver_gate():
    """Turing refuses matrices below driver 615 (even with the switch) and allows them from 615."""
    script = f"""
import vapoursynth as vs
clip = vs.core.std.BlankClip(format=vs.GRAYS, length=1)
vs.core.vsfeel.Model(clip, {network_file("C", 32)!r})
"""
    base = os.environ | {"VSFEEL_ARTCNN_COOPMAT": "1", "VSFEEL_DEBUG": "1"}
    turing = {"VSFEEL_LIMIT_VENDOR_ID": str(0x10DE), "VSFEEL_LIMIT_WARPS_PER_SM": "32"}
    probe_env = base | {"VSFEEL_LIMIT_DRIVER_MAJOR": "615"}
    probe = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=probe_env
    )
    assert probe.returncode == 0, probe.stderr[-2000:]
    host_has_cm = " foreign=1 coopmat=1 " in probe.stderr

    for major in ("595", "614"):
        env = base | turing | {"VSFEEL_LIMIT_DRIVER_MAJOR": major}
        run = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env
        )
        assert run.returncode == 0 and " foreign=0 coopmat=0 " in run.stderr, run.stderr[-2000:]

    env_ok = base | turing | {"VSFEEL_LIMIT_DRIVER_MAJOR": "615"}
    run_ok = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env_ok
    )
    assert run_ok.returncode == 0, run_ok.stderr[-2000:]
    want = " foreign=1 coopmat=1 " if host_has_cm else " foreign=0 coopmat=0 "
    assert want in run_ok.stderr, run_ok.stderr[-2000:]


def test_foreign_device_fallback(tmp_path):
    """Disabling the foreign device falls back cleanly to the core at creation."""
    net = Network("C", 32, 1, 4)
    path = net.write(tmp_path)
    script = f"""
import numpy as np, vapoursynth as vs
core = vs.core
clip = core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=1, color=0.25)
out = core.vsfeel.Model(clip, {path!r}).std.GPUDownload()
arr = np.asarray(out.get_frame(0)[0])
assert arr.shape == (96, 128) and np.isfinite(arr).all()
"""
    env = os.environ | {
        "VSFEEL_ARTCNN_COOPMAT": "1",
        "VSFEEL_FOREIGN_DEVICE": "0",
        "VSFEEL_DEBUG": "1",
    }
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert run.returncode == 0 and " foreign=0 coopmat=0 " in run.stderr, run.stderr[-2000:]


def test_foreign_device_shared_and_chroma(tmp_path):
    """Shared foreign device across models, chroma Y pass-through, and flexible_output_prop."""
    d_luma = tmp_path / "luma"
    d_chroma = tmp_path / "chroma"
    d_luma.mkdir()
    d_chroma.mkdir()
    p_luma = Network("C", 32, 1, 4).write(d_luma)
    p_chroma = Network("R", 64, 3, 2).write(d_chroma)
    script = f"""
import numpy as np, vapoursynth as vs
core = vs.core
g = core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=6, color=0.3).std.GPUUpload()
y = core.std.BlankClip(width=64, height=48, format=vs.YUV444P16, length=6, color=[30000, 32768, 32768]).std.GPUUpload()
a = core.vsfeel.Model(g, {p_luma!r}).std.GPUDownload()
b = core.vsfeel.Model(y, {p_chroma!r}).std.GPUDownload()
c = core.vsfeel.Model(y, {p_chroma!r}, flexible_output_prop="P")
c0 = c["clip"].std.PropToClip("P0").std.GPUDownload()
c1 = c["clip"].std.PropToClip("P1").std.GPUDownload()
for n in range(6):
    fa = np.asarray(a.get_frame(n)[0])
    fb = b.get_frame(n)
    assert np.isfinite(fa).all()
    assert (np.asarray(fb[0]) == 30000).all()
    np.testing.assert_array_equal(np.asarray(fb[1]), np.asarray(c0.get_frame(n)[0]))
    np.testing.assert_array_equal(np.asarray(fb[2]), np.asarray(c1.get_frame(n)[0]))
"""
    env = os.environ | {
        "VSFEEL_ARTCNN_COOPMAT": "1",
        "VSFEEL_FOREIGN_IMPORT_CACHE": "4",
        "VSFEEL_ARTCNN_STRIP_H": "24",
        "VSFEEL_ARTCNN_SEC_CB": "1",
        "VSFEEL_DEBUG": "1",
    }
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    if " foreign=1 coopmat=1 " in run.stderr:
        assert run.stderr.count("[vsfeel] foreign VkDevice on ") == 1, run.stderr[-2000:]


def test_coopmat_f96(tmp_path):
    """96-channel networks match numpy on the cooperative-matrix path across strips and depths."""
    d_luma = tmp_path / "luma96"
    d_rgb = tmp_path / "rgb96"
    d_luma.mkdir()
    d_rgb.mkdir()
    net_luma = Network("R", 96, 1, 4, blocks=2)
    net_rgb = Network("R", 96, 3, 3, blocks=1)
    p_luma = net_luma.write(d_luma)
    p_rgb = net_rgb.write(d_rgb)
    pic_luma = _picture(1, 67, 53)
    pic_rgb = _picture(3, 67, 53)
    want_luma = net_luma.run(pic_luma[0])
    want_rgb = net_rgb.run(pic_rgb[0])
    np.save(tmp_path / "pic_luma.npy", pic_luma)
    np.save(tmp_path / "want_luma.npy", want_luma)
    np.save(tmp_path / "pic_rgb.npy", pic_rgb)
    np.save(tmp_path / "want_rgb.npy", want_rgb)
    script = f"""
import numpy as np, vapoursynth as vs
core = vs.core
pic_luma = np.load({str(tmp_path / "pic_luma.npy")!r})
want_luma = np.load({str(tmp_path / "want_luma.npy")!r})
pic_rgb = np.load({str(tmp_path / "pic_rgb.npy")!r})
want_rgb = np.load({str(tmp_path / "want_rgb.npy")!r})

def run_clip(pic, fmt, path):
    blank = core.std.BlankClip(width=pic.shape[3], height=pic.shape[2], format=fmt, length=1)
    def fill(n, f):
        out = f.copy()
        for p, plane in enumerate(pic[0]):
            if fmt == vs.GRAY16:
                plane = np.round(plane * 65535).clip(0, 65535)
            np.asarray(out[p])[:] = plane
        if fmt == vs.GRAY16:
            out.props["_Range"] = 1
        return out
    src = blank.std.ModifyFrame(blank, fill).std.GPUUpload()
    out = core.vsfeel.Model(src, path).std.GPUDownload()
    with out.get_frame(0) as frame:
        got = np.stack([np.asarray(plane).copy() for plane in frame]).astype(np.float64)
    if fmt == vs.GRAY16:
        got /= 65535.0
    return got

for fmt in (vs.GRAYS, vs.GRAYH, vs.GRAY16):
    got = run_clip(pic_luma, fmt, {p_luma!r})
    assert got.shape == want_luma.shape and np.isfinite(got).all()
    assert np.abs(got - want_luma).max() <= {LIMIT}, (fmt.name, float(np.abs(got - want_luma).max()))

got_rgb = run_clip(pic_rgb, vs.RGBS, {p_rgb!r})
assert got_rgb.shape == want_rgb.shape and np.isfinite(got_rgb).all()
assert np.abs(got_rgb - want_rgb).max() <= {LIMIT}, float(np.abs(got_rgb - want_rgb).max())
"""
    env = os.environ | {
        "VSFEEL_ARTCNN_COOPMAT": "1",
        "VSFEEL_ARTCNN_STRIP_H": "24",
        "VSFEEL_ARTCNN_SEC_CB": "1",
        "VSFEEL_DEBUG": "1",
    }
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    if " foreign=1 coopmat=1 " in run.stderr:
        assert run.stderr.count(" F=96 ") == 4, run.stderr[-2000:]
        expected = " cm_amd=1 " if " cm_amd=1 " in run.stderr else " cm_amd=0 "
        assert run.stderr.count(f" foreign=1 coopmat=1{expected}") == 4, run.stderr[-2000:]

    # Default env: AMD uses cm_amd=1 for 96-channel networks just like F<=64.
    p_f64 = Network("C", 64, 1, 4, blocks=1).write(tmp_path)
    default_script = f"""
import vapoursynth as vs
core = vs.core
g = core.std.BlankClip(width=32, height=32, format=vs.GRAYS, length=1).std.GPUUpload()
core.vsfeel.Model(g, {p_f64!r})
core.vsfeel.Model(g, {p_luma!r})
"""
    default_env = {k: v for k, v in os.environ.items() if not k.startswith("VSFEEL_ARTCNN_COOPMAT")}
    default_env["VSFEEL_DEBUG"] = "1"
    run_def = subprocess.run(
        [sys.executable, "-c", default_script], capture_output=True, text=True, env=default_env
    )
    assert run_def.returncode == 0, run_def.stderr[-2000:]
    if " F=64 " in run_def.stderr and " cm_amd=1 " in run_def.stderr:
        f96_lines = [line for line in run_def.stderr.splitlines() if " F=96 " in line]
        assert f96_lines and all(" foreign=1 coopmat=1 cm_amd=1 " in line for line in f96_lines), (
            run_def.stderr[-2000:]
        )


def test_foreign_device_reload_and_two_cores(tmp_path):
    """Two concurrent cores and a reload each destroy their foreign VkDevice cleanly."""
    path = Network("C", 16, 1, 4).write(tmp_path)
    script = f"""
import gc, numpy as np, vapoursynth as vs

class MultiPolicy(vs.EnvironmentPolicy):
    def on_policy_registered(self, api):
        self.api, self.cur = api, None
    def on_policy_cleared(self):
        pass
    def get_current_environment(self):
        return self.cur
    def set_environment(self, env):
        old, self.cur = self.cur, env
        return old
    def is_alive(self, env):
        return env is not None

p = MultiPolicy()
vs.register_policy(p)

def make_env():
    env = p.api.create_environment()
    p.set_environment(env)
    c = vs.core.core
    src = c.std.BlankClip(width=64, height=48, format=vs.GRAYH, length=3, color=0.25)
    out = c.vsfeel.Model(src, {path!r}).std.GPUDownload()
    return env, c, src, out

e1, c1, s1, m1 = make_env()
e2, c2, s2, m2 = make_env()
assert c1 is not c2
assert np.isfinite(np.asarray(m1.get_frame(0)[0])).all()
assert np.isfinite(np.asarray(m2.get_frame(0)[0])).all()
del m1, s1, c1
gc.collect()
p.api.destroy_environment(e1)
# Core 2 stays usable after Core 1 (and its foreign VkDevice) is destroyed.
assert np.isfinite(np.asarray(m2.get_frame(1)[0])).all()
del m2, s2, c2
gc.collect()
p.api.destroy_environment(e2)
# Reload: a fresh core after teardown creates and tears down a new foreign VkDevice.
e3, c3, s3, m3 = make_env()
assert np.isfinite(np.asarray(m3.get_frame(0)[0])).all()
del m3, s3, c3
gc.collect()
p.api.destroy_environment(e3)
"""
    env = os.environ | {"VSFEEL_ARTCNN_COOPMAT": "1", "VSFEEL_DEBUG": "1"}
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    if " foreign=1 coopmat=1 " in run.stderr:
        assert run.stderr.count("[vsfeel] foreign VkDevice on ") == 3, run.stderr[-2000:]


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------


def _node(network, op, nth=0):
    return [node for node in network.nodes if node[0] == op][nth]


def _set(op, nth=0, **attributes):
    return lambda network: _node(network, op, nth)[3].update(attributes)


def _rewire(op, position, name, nth=0):
    def change(network):
        _node(network, op, nth)[1][position] = name

    return change


def _weight(name, value):
    return lambda network: network.weights.update({name: value})


def _add_node(network):
    network.nodes.append(["Identity", [network.nodes[-1][2]], "extra", {}])


def _swap_relu(network):
    _node(network, "Relu")[0] = "LeakyRelu"


@pytest.mark.parametrize(
    "network,change,match",
    [
        (("C", 16), _set("Conv", strides=[2, 2]), "'Conv' .* unsupported 'strides'"),
        (("C", 16), _set("Conv", 1, dilations=[2, 2]), "unsupported 'dilations'"),
        (("C", 16), _set("Conv", group=16), "unsupported 'group'"),
        (("C", 16), _set("Conv", auto_pad="VALID"), "unsupported 'auto_pad'"),
        (("C", 16), _set("Conv", auto_pad="NOTSET"), "has no padding"),
        (("C", 16), _set("DepthToSpace", mode="CRD"), "unsupported 'mode'"),
        (("C", 16), _set("DepthToSpace", blocksize=4), "unsupported 'blocksize'"),
        (("C", 16), _swap_relu, "'LeakyRelu' .* where a block of ArtCNN belongs"),
        (("C", 16), _add_node, "'Identity' .* where the end of the network belongs"),
        (("C", 16), _rewire("Add", 1, "Relu_2"), "'Add' .* does not have the inputs"),
        (("R", 16), _rewire("Add", 1, "input"), "'Add' .* does not have the inputs"),
        (("R", 16), _rewire("Mul", 0, "input"), "'Mul' .* does not have the inputs"),
        (("R", 16), _rewire("Conv", 0, "Conv_0", 2), "'Conv' .* does not have the inputs"),
        (("C", 16), _rewire("Conv", 1, "gone"), "needs a constant from the file as input 1"),
        (("C", 16), _weight("one", np.float32(6)), "does not limit to 0 and 1"),
        (("C", 16), _weight("b1", np.zeros(8, "f4")), "a bias of the wrong shape"),
        (("C", 16), _weight("b1", np.zeros(16)), "'b1' is neither float32 nor float16"),
        (("C", 16), _weight("b1", np.full(16, np.nan, "f4")), "'b1' has infinite values"),
        (("C", 16), _weight("w1", np.zeros((16, 16, 5, 5), "f4")), "not a 3x3 convolution"),
        (("C", 128), lambda network: None, "from 1 to 128 channels"),
        (("R", 16, 3, 4), lambda network: None, "from 3 to 4 with DepthToSpace"),
        (("R", 16, 1, 3), lambda network: None, "from 1 to 3 without DepthToSpace"),
    ],
)
def test_other_networks_are_refused(tmp_path, network, change, match):
    """By their wiring, not only by the names of their nodes, and with the reason."""
    network = Network(*network)
    change(network)
    with pytest.raises(vs.Error, match=match):
        core.vsfeel.Model(core.std.BlankClip(format=vs.GRAYS), network.write(tmp_path))


def test_damaged_files_are_refused(tmp_path):
    """Any file cut short or with one bit changed gives an error or a picture, no crash."""
    path = tmp_path / "network.onnx"
    clip = core.std.BlankClip(format=vs.GRAYS, width=32, height=32, length=1)
    data = Network("R", 16, blocks=1).file()
    rng = np.random.default_rng(5)
    for size in rng.integers(0, len(data), 100):
        path.write_bytes(data[:size])
        with pytest.raises(vs.Error, match="can't run"):
            core.vsfeel.Model(clip, str(path))
    # The last bytes hold the nodes' names and the shapes, the others mostly weights.
    refused = 0
    for bit in rng.integers(0, 8 * 1200, 200):
        changed = bytearray(data)
        changed[bit // 8] ^= 1 << bit % 8
        path.write_bytes(changed)
        try:
            core.vsfeel.Model(clip, str(path))
        except vs.Error as error:
            assert "can't run" in str(error)
            refused += 1
    assert refused > 100
    with pytest.raises(vs.Error, match="no such file"):
        core.vsfeel.Model(clip, str(tmp_path))


@pytest.mark.parametrize(
    "planes,fmt,kwargs,match",
    [
        ((1, 4), vs.GRAY8, {}, "16-bit integer, half float, and 32-bit float"),
        ((1, 4), vs.GRAY10, {}, "16-bit integer, half float, and 32-bit float"),
        ((1, 4), vs.YUV444P16, {}, "needs a GRAY clip"),
        ((3, 2), vs.GRAYS, {}, "needs a YUV444 clip"),
        ((3, 2), vs.YUV420P16, {}, "needs a YUV444 clip"),
        ((3, 2), vs.RGBS, {}, "needs a YUV444 clip"),
        ((3, 3), vs.YUV422PS, {}, "needs an RGB or YUV444 clip"),
        ((1, 4), vs.GRAYS, {"tilesize": [64, 48], "overlap": [32, 0]}, "tilesize must be"),
        ((1, 4), vs.GRAYS, {"tilesize": 65}, "tilesize must be"),
    ],
)
def test_wrong_clips_and_arguments(tmp_path, planes, fmt, kwargs, match):
    path = Network("C", 16, *planes).write(tmp_path)
    clip = core.std.BlankClip(width=64, height=48, format=fmt, length=1)
    with pytest.raises(vs.Error, match=match):
        core.vsfeel.Model(clip, path, **kwargs)
    with pytest.raises(vs.Error, match="exactly one clip"):
        core.vsfeel.Model([clip, clip], path)


# ---------------------------------------------------------------------------
# Through vs-jetpack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gpu", [False, True])
def test_vsscale_backend(monkeypatch, tmp_path, gpu):
    """vsscale's own scalers with our backend: their range, planes, and frames' place."""
    onnx = pytest.importorskip("vsscale.onnx")
    from vsfeel import Backend

    luma = Network("C", 16)
    chroma = Network("C", 16, 3, 2)
    files = {"C4F16": luma.write(tmp_path)}
    (tmp_path / "chroma").mkdir()
    files["R8F64_Chroma"] = chroma.write(tmp_path / "chroma")
    monkeypatch.setattr(onnx, "_get_onnx_model", lambda _, name, func: files[name[7:]])
    picture = _picture(3)
    clip = core.akarin.Expr(_clip(picture, vs.YUV444PS), ["", "x 0.5 -"])
    if gpu:
        clip = clip.std.GPUUpload()

    # tiles make no seams here
    scaler = onnx.ArtCNN.C4F16(backend=Backend, tiles=2)
    doubled = scaler.supersample(clip.std.ShufflePlanes(0, vs.GRAY))
    assert np.abs(_planes(doubled) - luma.run(picture[0, :1])).max() <= LIMIT
    assert onnx.ArtCNN.C4F16(backend=Backend).supersample(clip).format.id == vs.YUV444PS

    better = onnx.ArtCNN.R8F64_Chroma(backend=Backend).scale(clip)
    want = np.concatenate([picture[0, :1], chroma.run(picture[0]) - 0.5])
    assert np.abs(_planes(better) - want).max() <= LIMIT

    gray = clip.std.ShufflePlanes(0, vs.GRAY)
    direct = Backend.inference(gray, files["C4F16"], (0, 0), (gray.width, gray.height))
    assert direct.gpu_resident == gpu
    with pytest.raises(TypeError, match="unexpected keyword argument 'num_streams'"):
        onnx.ArtCNN.C4F16(backend=Backend, num_streams=2)

    # like vsscale's backends, in both ways to pass it
    for scaler in (
        onnx.ArtCNN.C4F16(backend=Backend(fp16=True)),
        onnx.ArtCNN.C4F16(backend=Backend, fp16=True),
    ):
        np.testing.assert_array_equal(_planes(scaler.supersample(gray)), _planes(doubled))
    with pytest.raises(ValueError, match="fp16=False is not supported"):
        Backend(fp16=False)


def _released():
    """ArtCNN's own files, where vs-jetpack has downloaded them for all scripts."""
    try:
        from vsscale import get_model_folder

        return sorted(get_model_folder("ArtCNN", global_=True).glob("*.onnx"))
    except (ImportError, FileExistsError):  # its name for a missing folder
        return []


@pytest.mark.skipif(not _released(), reason="vsscale onnx download ArtCNN --global")
@pytest.mark.parametrize("path", _released(), ids=lambda path: path.stem)
def test_released_networks_run(path):
    """That no released file is refused; the small networks above check the pictures."""
    for fmt in (vs.GRAYS, vs.YUV444PS):
        try:
            node = core.vsfeel.Model(core.std.BlankClip(format=fmt, length=1), str(path))
        except vs.Error as error:
            assert "needs a" in str(error)
        else:
            assert np.isfinite(_planes(node)).all()
            return
    pytest.fail(f"{path.name} takes neither gray nor YUV444")
