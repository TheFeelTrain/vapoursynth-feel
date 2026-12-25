"""Filters in a row on the GPU give the same picture as one at a time.

Every filter has a file of its own. This one is about what lies between them: a frame
that one filter still writes when the next one reads it, a clip that several filters
use, and frames requested out of order.
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import cpu_node, transfers
from harness import assert_same, make_clip

core = vs.core


def restored(clip, step):
    v, grid = core.vsfeel, {"blksize": [16, 16], "overlap": [8, 8]}
    search = step(v.Super(step(v.DFTTest(clip, sigma=16, tbsize=1)), **grid))
    ref = step(v.Degrain(clip, step(v.AnalyseMany(search, radius=1, **grid)), radius=1))
    luma = step(v.BM3D(clip, ref=ref, sigma=[2, 0, 0], radius=1, extractor_exp=10))
    chroma = step(v.Bilateral(luma, sigma_spatial=[0, 2], sigma_color=[0, 0.02], ref=ref))
    clean = step(v.NLMeans(chroma, h=0.4, channels="UV", rclip=ref))
    return step(v.EdgeCleaner(step(v.ContraSharp(clean, clip))))


def smoothed(clip, step):
    v = core.vsfeel
    clean = step(v.FineDehalo(step(v.HQDering(step(v.DeblockQED(clip))))))
    lines = step(v.AWarpSharp(step(v.BasedAA(clean))))
    double = step(v.NNEDI3(lines, field=1, dh=1))
    lines = step(v.Box(step(v.Repair(step(v.EEDI3AA(double, field=3)), double)), 320, 180))
    flat, mask = step(v.Deband(lines)), step(v.DebandDetailMask(lines))
    clips = [core.std.GPUUpload(c) for c in (flat, lines, mask)]
    return step(v.Grainer(step(core.std.MaskedMerge(*clips, first_plane=True)), 2, seed=1))


def alone(node):
    """The clip with all its frames computed one by one and held in RAM."""
    frames = list(cpu_node(node).frames(prefetch=1))
    blank = core.std.BlankClip(None, node.width, node.height, node.format, len(frames), keep=True)
    return core.std.ModifyFrame(blank, blank, lambda n, f: frames[n])


@pytest.mark.parametrize("fmt", ["YUV420P16", "YUV420PS"])
@pytest.mark.parametrize("chain", [restored, smoothed])
def test_a_chain_equals_its_filters_one_at_a_time(chain, fmt, tmp_path):
    plain = make_clip(fmt).std.CropAbs(320, 180, 160, 90)
    clip = core.std.FrameEval(plain, lambda n: plain.std.SetFrameProps(Mine=n))
    expected = chain(clip, alone)
    node, moved = transfers(lambda: chain(core.std.GPUUpload(clip), lambda step: step))
    assert not moved and node.gpu_resident

    order = np.random.default_rng(1).permutation(clip.num_frames).tolist()
    node = cpu_node(node)
    for n, future in [(n, node.get_frame_async(n)) for n in order]:
        with future.result(timeout=120) as f, expected.get_frame(n) as g:
            assert_same([*map(np.asarray, f)], [*map(np.asarray, g)], tmp_path, f"frame {n}")
            assert dict(f.props) == dict(g.props) and f.props["Mine"] == n
