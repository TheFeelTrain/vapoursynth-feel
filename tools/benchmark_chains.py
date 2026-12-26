#!/usr/bin/env uv run
"""Benchmark vsfeel against the vs-jetpack functions it replaces.

EQUIVALENTS are the filters that do a whole vs-jetpack function by themselves, FUNCTIONS
vsfeel's Python functions. A new filter is one line in EQUIVALENTS.

No row pays for copying frames: vsfeel gets them in video memory and leaves the result there,
vs-jetpack, which runs on the CPU unless a call says otherwise, gets them in RAM.

Usage:
    uv run tools/benchmark_chains.py
    uv run tools/benchmark_chains.py --format u16
    uv run tools/benchmark_chains.py --chain DeblockQED EdgeCleaner
    uv run tools/benchmark_chains.py --clip /path/to/input.mkv

The runs are laid out as in tools/benchmark.py: three short ones each, and three more
when those disagree. tools/benchmark_page.py measures the same rows for the docs.
"""

import argparse
import math
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B

FALLBACK_CLIP = B.REPO_ROOT / "tests" / "bigbuckbunny_360p_grain.mp4"
ARMS = ("vsfeel", "vs-jetpack")
FORMATS = ("u16", "f32")
CACHE_FRAMES = 100  # more only fill the VRAM, which slows some filters down


@dataclass(frozen=True)
class Row:
    """A vsfeel call and the vs-jetpack call it replaces, as the docs show them."""

    vsfeel: str
    jetpack: str
    # Frames in flight. Other than 16 only where the vs-jetpack function is faster that way.
    requests: int = 16
    formats: tuple[str, ...] = FORMATS  # that vs-jetpack's call works with
    on_gpu: bool = False  # vs-jetpack's call, too


# All types with grain of about the same strength, a deviation of 1.3 to 1.5 on an 8-bit scale.
# On floats, vs-noise's poisson leaves the memory as it was and vs-placebo adds nothing.
GRAINER = tuple(
    Row(
        f'core.vsfeel.Grainer(clip, {strength}, type="{kind}")',
        f"vsdeband.Grainer.{kind.upper()}(clip, {strength})",
        requests=requests,
        formats=("u16",) if kind in ("poisson", "placebo") else FORMATS,
        on_gpu=kind == "placebo",
    )
    for kind, strength, requests in (
        ("gauss", 2, 16),
        ("perlin", 5, 24),
        ("simplex", 5, 24),
        ("fbm_simplex", 8, 24),
        ("poisson", 60, 8),
        ("placebo", 20, 16),
    )
)
EQUIVALENTS = (
    Row("core.vsfeel.AWarpSharp(clip)", "vsrgtools.awarpsharp(clip)"),
    Row("core.vsfeel.BasedAA(clip)", "vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))"),
    Row(
        "core.vsfeel.ContraDehalo(denoised, clip)",
        "vsrgtools.contrasharpening_dehalo(denoised, clip)",
    ),
    Row(
        "core.vsfeel.ContraSharp(denoised, clip, fine=True)",
        "vsrgtools.contrasharpening(denoised, clip, sharp=fine_sharp)",
    ),
    Row("core.vsfeel.DebandDetailMask(clip)", "vsdeband.deband_detail_mask(clip)", 24),
    Row("core.vsfeel.DeblockQED(clip)", "vsdenoise.deblock_qed(clip)"),
    Row("core.vsfeel.DehaloAlpha(clip)", "vsdehalo.dehalo_alpha(clip)"),
    Row("core.vsfeel.EdgeCleaner(clip)", "vsdehalo.edge_cleaner(clip)"),
    Row("core.vsfeel.FineDehalo(clip)", "vsdehalo.fine_dehalo(clip)"),
    Row("core.vsfeel.FineSharp(clip)", "vsrgtools.fine_sharp(clip)"),
    *GRAINER,
    Row("core.vsfeel.HQDering(clip)", "vsdehalo.hq_dering(clip)"),
    Row("core.vsfeel.Unsharpen(clip)", "vsrgtools.unsharpen(clip)"),
)
FUNCTIONS = (
    Row("vsfeel.feel_aa(clip, supersampler=Point)", "vsaa.based_aa(clip, supersampler=Point)"),
    Row(
        "vsfeel.feel_clamp(denoised, clip, vectors, clamp=1)",
        "vsdenoise.mc_clamp(denoised, clip, mv, clamp=1)",
        24,
    ),
    Row(
        "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)",
        "vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)",
    ),
)
TABLES = {"Equivalents to vs-jetpack": EQUIVALENTS, "Functions": FUNCTIONS}

# The names the calls use beside `clip` and the modules.
IMPORTS = f"""\
import sys
sys.path.insert(0, {str(B.REPO_ROOT)!r})  # for vsfeel, the venv only has the plugin
from vsaa import NNEDI3
from vskernels import Point
from vsrgtools import fine_sharp
"""
# contrasharpening's first clip, made before the timing starts and kept where `clip` is
DENOISED = """\
_denoised = core.std.BoxBlur(_served, hradius=1, hpasses=2, vradius=1, vpasses=2)
if on_gpu:
    _denoised = core.std.GPUUpload(_denoised)
_denoised = _pin_cache(_denoised, m)
_denoised_warm = [_denoised.get_frame(n) for n in range(m)]
denoised = (_denoised * -(-clip.num_frames // m)).std.Trim(0, clip.num_frames - 1)
"""
# feel_clamp's motion vectors, made before the timing starts: the search has its own row
_SEARCH = "tr=2, blksize=64, refine=3, export_globals=True"
_KEEP = """\
def _keep(node):
    node = _pin_cache(node, m)
    _kept.append(list(node.frames(close=False)))
    return (node * -(-clip.num_frames // m)).std.Trim(0, clip.num_frames - 1)
_kept = []
"""
VECTORS = (
    _KEEP
    + f"""\
vectors = _keep(vsfeel.feel_degrain(_gpu_src if on_gpu else _served, {_SEARCH})[1])
"""
)
MV = (
    _KEEP
    + f"""\
mv = vsdenoise.mc_degrain(_served, {_SEARCH})[1]
for _found in mv.vectors.values():
    for _delta in _found:
        _found[_delta] = _keep(_found[_delta])
"""
)
# vs-jetpack 3.0.0 calls vszip.Bilateral in based_aa's default postfilter, and vszip 25
# renamed that to BilateralRecursive. This is the same postfilter with the new name; drop it
# once a vs-jetpack release does so.
BASED_AA = """\
import functools
from vsrgtools import MeanMode
def _postfilter(aa, ss, luma):
    blur = aa.vszip.BilateralRecursive(luma, sigmaS=2.0, sigmaR=1 / 255)
    return MeanMode.MEDIAN(aa, ss, blur)
vsaa.based_aa = functools.partial(vsaa.based_aa, postfilter=_postfilter)
"""


def _name(call: str) -> str:
    """The name of a call without its module, with the type of a Grainer."""
    name, _, args = call.partition("(")
    kind = re.search(r'type="(\w+)"', args)
    return re.sub(r"^(core\.)?vs\w+\.", "", name) + (f", {kind[1]}" if kind else "")


def _setup(call: str) -> str:
    """The script lines a call needs before it."""
    modules = sorted(set(re.findall(r"(?<![.\w])(vs\w+)\.", call)))
    lines = IMPORTS + "".join(f"import {module}\n" for module in modules)
    return lines + (BASED_AA if "vsaa.based_aa" in call else "")


def run_call(
    call: str,
    fmt: str,
    on_gpu: bool,
    requests: int,
    seconds: float,
    ns: argparse.Namespace,
    extra: str = "",
    download: bool = False,
    **vpy: Any,
) -> B.Timing | None:
    """Time one call, its clips in video memory or in RAM, and its result left there or
    downloaded. ``extra`` lines come before it, and ``vpy`` goes to ``make_vpy``."""
    vpy = B.make_vpy(
        clip=ns.clip,
        extra=f"on_gpu = {on_gpu}\n"
        + ("clip = clip_gpu\n" if on_gpu else "")
        + _setup(call)
        + (DENOISED if "denoised" in call else "")
        + (VECTORS if "vectors" in call else MV if ", mv," in call else "")
        + extra,
        chain=call,
        frames=B.TIME_RUN_FRAMES,
        synth_format=None,
        cache_frames=CACHE_FRAMES,
        cache_conv=B._depth_expr("clip", fmt),
        gpu_cache=on_gpu,
        gpu_cache_mb=B.default_cache_mb(),
        threads=ns.threads,
        **vpy,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{_name(call)}.vpy"
        path.write_text(vpy)
        return B.run_vspipe(path, seconds, ns.timeout, not download, requests)


def bench_row(
    row: Row, fmt: str, ns: argparse.Namespace, schedule: B.RunSchedule, arms: Sequence[str] = ARMS
) -> dict[str, float]:
    """The median fps of a row's calls, without those that failed."""
    calls = dict(zip(ARMS, (row.vsfeel, row.jetpack)))
    arms = [arm for arm in arms if arm == "vsfeel" or fmt in row.formats]

    def run_one(arm: str, seconds: float) -> B.Timing | None:
        return run_call(calls[arm], fmt, arm == "vsfeel", row.requests, seconds, ns)

    print(f"{fmt} | {row.requests} frames in flight | {' | '.join(calls[arm] for arm in arms)}\n")
    fps = B.measure_arms(list(arms), [], schedule, True, run_one)
    if len(fps) == 2:
        print(f"  ratio: {fps['vsfeel'] / fps['vs-jetpack']:.3f}x\n")
    return fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    names = [_name(row.vsfeel) for rows in TABLES.values() for row in rows]
    parser.add_argument(
        "--chain",
        "-f",
        nargs="+",
        choices=names,
        default=names,
        metavar="NAME",
        help=f"rows to run (default: all): {', '.join(names)}",
    )
    parser.add_argument(
        "--clip",
        default=B.DEFAULT_CLIP,
        help="input clip path (default: clip.mkv at the repo root; the "
        "committed 640x360 test clip when it is absent)",
    )
    parser.add_argument("--format", choices=FORMATS, help="only this format (default: both)")
    parser.add_argument(
        "--seconds",
        type=float,
        help=f"time every run for this long instead (default with --repeat: {B.DEFAULT_SECONDS:g})",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        help=f"runs of each call instead (default with --seconds: {B.DEFAULT_REPEAT})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=B.DEFAULT_TIMEOUT,
        help="kill a vspipe run after this many seconds (default: %(default)g)",
    )
    return parser.parse_args()


def main() -> None:
    ns = parse_args()
    if ns.clip == B.DEFAULT_CLIP and not Path(ns.clip).exists():
        print(
            f"note: {ns.clip} not found; using {FALLBACK_CLIP.name}. Its frames are 640x360, so "
            "the numbers don't compare with the docs'.",
            file=sys.stderr,
        )
        ns.clip = str(FALLBACK_CLIP)
    ns.clip = str(Path(ns.clip).expanduser().resolve())
    if not Path(ns.clip).is_file():
        sys.exit(f"--clip not found: {ns.clip}")
    if ns.repeat is not None and ns.repeat < 1:
        sys.exit(f"--repeat must be >= 1, got {ns.repeat}")
    if ns.seconds is not None and (not math.isfinite(ns.seconds) or ns.seconds <= 0):
        sys.exit(f"--seconds must be finite and > 0, got {ns.seconds:g}")
    ns.spread = B.ADAPTIVE_SPREAD_PCT
    schedule = B._make_schedule(ns)
    if not math.isfinite(ns.timeout) or ns.timeout <= schedule.longest:
        sys.exit(f"--timeout ({ns.timeout:g}) must exceed the longest run ({schedule.longest:g})")
    ns.threads = B._even_threads(B._effective_cpu_limit())
    rows = [row for table in TABLES.values() for row in table if _name(row.vsfeel) in ns.chain]
    failed = [
        f"{_name(row.vsfeel)} ({fmt})"
        for fmt in ([ns.format] if ns.format else FORMATS)
        for row in rows
        if len(bench_row(row, fmt, ns, schedule)) < 1 + (fmt in row.formats)
    ]
    if failed:
        sys.exit(f"a call failed in: {', '.join(failed)}")


if __name__ == "__main__":
    main()
