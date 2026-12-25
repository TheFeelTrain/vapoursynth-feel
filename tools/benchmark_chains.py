#!/usr/bin/env uv run
"""Benchmark vsfeel against the vs-jetpack functions it replaces, for the README.

Prints two finished tables: REPLACEMENTS, the filters that do a whole vs-jetpack function
by themselves, and FUNCTIONS, vsfeel's Python functions. A new filter is one line in
REPLACEMENTS.

No row pays for copying frames: vsfeel gets them in video memory and leaves the result there,
vs-jetpack, which runs on the CPU unless a call says otherwise, gets them in RAM. The copy to
the GPU and back is timed by itself, and the line below each table says how fast a filter can
get with it.

Usage:
    uv run tools/benchmark_chains.py
    uv run tools/benchmark_chains.py --format u16
    uv run tools/benchmark_chains.py --chain DeblockQED EdgeCleaner
    uv run tools/benchmark_chains.py --clip /path/to/input.mkv

The runs are laid out as in tools/benchmark.py: three short ones each, and three more
when those disagree.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B

FALLBACK_CLIP = B.REPO_ROOT / "tests" / "bigbuckbunny_360p_grain.mp4"
FORMATS = ("u16", "f32")


@dataclass(frozen=True)
class Row:
    """A vsfeel call and the vs-jetpack call it replaces, as the README shows them."""

    vsfeel: str
    jetpack: str
    # Frames in flight. Other than 16 only where the vs-jetpack function is faster that way.
    requests: int = 16


REPLACEMENTS = (
    Row("core.vsfeel.AWarpSharp(clip)", "vsrgtools.awarpsharp(clip)"),
    Row("core.vsfeel.BasedAA(clip)", "vsaa.based_aa(clip, supersampler=NNEDI3(gpu=True))"),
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
    Row("core.vsfeel.Grainer(clip, 2)", "vsdeband.Grainer.GAUSS(clip, 2)"),
    Row("core.vsfeel.HQDering(clip)", "vsdehalo.hq_dering(clip)"),
    Row("core.vsfeel.Unsharpen(clip)", "vsrgtools.unsharpen(clip)"),
)
FUNCTIONS = (
    Row("vsfeel.feel_aa(clip, supersampler=Point)", "vsaa.based_aa(clip, supersampler=Point)"),
    Row(
        "vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)",
        "vsdenoise.mc_degrain(clip, tr=2, blksize=64, refine=3)",
    ),
)
TABLES = {"vs-jetpack replacements": REPLACEMENTS, "Functions": FUNCTIONS}

# The names the calls use beside `clip` and the modules.
IMPORTS = """\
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
    """The name of a call without its module."""
    return re.sub(r"^(core\.)?vs\w+\.", "", call.partition("(")[0])


def _setup(call: str) -> str:
    """The script lines a call needs before it."""
    modules = sorted(set(re.findall(r"(?<![.\w])(vs\w+)\.", call)))
    lines = IMPORTS + "".join(f"import {module}\n" for module in modules)
    return lines + (BASED_AA if "vsaa.based_aa" in call else "")


def _probe(rows: list[Row], clip: str) -> tuple[int, dict[str, str]]:
    """The clip's height, and the rows the installed vsfeel can't run, with the reason.

    Tries every vsfeel call in one ``vspipe --info`` run, so it sees what the timed runs see.
    """
    calls = {_name(row.vsfeel): (_setup(row.vsfeel), row.vsfeel) for row in rows}
    with tempfile.TemporaryDirectory() as tmp:
        found = Path(tmp) / "found.json"
        script = Path(tmp) / "probe.vpy"
        script.write_text(
            "import json\n"
            "import vapoursynth as vs\n"
            "from vssource import BestSource\n"
            "core = vs.core\n"
            f"source = BestSource(cachepath=None).source({clip!r}, 32)\n"
            "clip = core.std.BlankClip(format=vs.YUV420P16, width=640, height=360, length=9)\n"
            "missing = {}\n"
            f"for name, (setup, call) in {calls!r}.items():\n"
            "    names = {'vs': vs, 'core': core, 'clip': clip, 'denoised': clip}\n"
            "    try:\n"
            "        exec(setup, names)\n"
            "        eval(call, names)\n"
            "    except Exception as error:\n"
            "        missing[name] = str(error)\n"
            f"with open({str(found)!r}, 'w') as file:\n"
            "    json.dump([source.height, missing], file)\n"
            "source.set_output()\n"
        )
        result = subprocess.run(
            [B.vspipe_binary(), "--info", str(script), "-"],
            capture_output=True,
            text=True,
            timeout=120,
            env=B.vspipe_env(),
        )
        if result.returncode != 0:
            sys.exit(f"vspipe failed:\n{result.stderr}")
        height, missing = json.loads(found.read_text())
        return height, missing


def run_call(
    call: str, fmt: str, on_gpu: bool, requests: int, seconds: float, ns: argparse.Namespace
) -> B.Timing | None:
    """Time one call, its clips in video memory or in RAM, and its result left there."""
    vpy = B.make_vpy(
        clip=ns.clip,
        extra=f"on_gpu = {on_gpu}\n"
        + ("clip = clip_gpu\n" if on_gpu else "")
        + _setup(call)
        + (DENOISED if "denoised" in call else ""),
        chain=call,
        frames=B.TIME_RUN_FRAMES,
        synth_format=None,
        cache_frames=B.README_CACHE_FRAMES,
        cache_conv=B._depth_expr("clip", fmt),
        gpu_cache=on_gpu,
        gpu_cache_mb=B.default_cache_mb(),
        threads=ns.threads,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{_name(call)}.vpy"
        path.write_text(vpy)
        return B.run_vspipe(path, seconds, ns.timeout, True, requests)


def bench_copy(ns: argparse.Namespace, schedule: B.RunSchedule) -> float:
    """The median fps of copying every 16-bit frame to the GPU and back, without a filter."""
    print("u16 | 16 frames in flight | copy to the GPU and back, no filter\n")
    call = "core.std.GPUDownload(core.std.GPUUpload(clip))"
    return B.measure_arms(
        ["copy"], [], schedule, True, lambda _, sec: run_call(call, "u16", False, 16, sec, ns)
    ).get("copy", 0.0)


def bench_row(
    row: Row, fmt: str, ns: argparse.Namespace, schedule: B.RunSchedule
) -> tuple[float, float]:
    """The median fps of a row's vsfeel and vs-jetpack call, 0 for a failed one."""
    calls = {"vsfeel": row.vsfeel, "vs-jetpack": row.jetpack}

    def run_one(arm: str, seconds: float) -> B.Timing | None:
        return run_call(calls[arm], fmt, arm == "vsfeel", row.requests, seconds, ns)

    print(f"{fmt} | {row.requests} frames in flight | {row.vsfeel} | {row.jetpack}\n")
    fps = B.measure_arms(list(calls), [], schedule, True, run_one)
    feel, jetpack = (fps.get(arm, 0.0) for arm in calls)
    if feel and jetpack:
        print(f"  ratio: {feel / jetpack:.3f}x\n")
    return feel, jetpack


def print_table(rows: Sequence[Row], fps: dict, note: str) -> None:
    """Print one of the README's tables from the results in ``fps``."""
    names = {
        _name(row.vsfeel): [B.readme_name(_name(call), call) for call in (row.vsfeel, row.jetpack)]
        for row in rows
    }
    B.print_readme_table("| vsfeel | vs-jetpack |", names, fps, note)


def _note(rows: Sequence[Row], data: dict, height: int) -> str:
    fewer = " and ".join(f"{r.requests} for {_name(r.vsfeel)}" for r in rows if r.requests != 16)
    cpu = ", which runs on the CPU"
    if any("gpu=True" in row.jetpack for row in rows):
        cpu += " except for based_aa's NNEDI3"
    return (
        "<sub>Output of `tools/benchmark_chains.py` with 16 frames in flight"
        f"{f' ({fewer})' if fewer else ''}. Frames stay in VRAM for vsfeel and in RAM for "
        f"vs-jetpack{cpu}. In an otherwise CPU script, copying every frame to the GPU and back "
        f"caps throughput at about {float(f'{data["copy"]:.2g}'):,.0f} fps for {height}p 16-bit "
        f"video. Hover names for parameters.{B.system_note(data)}</sub>"
    )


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
    B.add_json_args(parser)
    return parser.parse_args()


def main() -> None:
    ns = parse_args()
    if ns.clip == B.DEFAULT_CLIP and not Path(ns.clip).exists():
        if ns.json:
            sys.exit(B.NO_CLIP)
        print(
            f"note: {ns.clip} not found; using {FALLBACK_CLIP.name}. Its frames are 640x360, so "
            "the numbers don't compare with the README's.",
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
    # The venv has the plugin but not the vsfeel package, and vspipe doesn't search the
    # current directory.
    path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(B.REPO_ROOT) + (os.pathsep + path if path else "")

    wanted = [row for rows in TABLES.values() for row in rows if _name(row.vsfeel) in ns.chain]
    height, missing = _probe(wanted, ns.clip)
    for name, reason in missing.items():
        print(f"note: {name} is skipped: {reason}", file=sys.stderr)
    wanted = [row for row in wanted if _name(row.vsfeel) not in missing]
    if not wanted:
        sys.exit("nothing to run")
    data = B.add_results(ns, {})
    if not data.get("copy"):
        data = B.add_results(ns, {"copy": round(bench_copy(ns, schedule), 1)})
    if not data["copy"]:
        sys.exit("copying frames to the GPU and back failed")
    formats = [ns.format] if ns.format else list(FORMATS)
    fps: dict[str, dict[str, list[float]]] = {}
    for fmt in formats:
        for row in wanted:
            pair = [round(x, 1) for x in bench_row(row, fmt, ns, schedule)]
            fps.setdefault(_name(row.vsfeel), {})[fmt] = pair
            data = B.add_results(ns, {"copy": data["copy"], "fps": fps})
    for title, table in TABLES.items():
        rows = [row for row in table if _name(row.vsfeel) in data["fps"]]
        if rows:
            print(f"#### {title}\n")
            print_table(rows, data["fps"], _note(rows, data, height))
            print()
    failed = [f"{row} ({fmt})" for row in fps for fmt, pair in fps[row].items() if not all(pair)]
    if failed:
        sys.exit(f"a call failed in: {', '.join(failed)}")


if __name__ == "__main__":
    main()
