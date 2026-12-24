#!/usr/bin/env uv run
"""Benchmark the feel_* end-to-end chains against their CPU references.

Table 1 (tools/benchmark.py) grades single core filters filter-only:
device-resident frames, output kept on the GPU. That is the right regime
for a kernel, but Repair alone will always read as a 5-digit fps there:
it is a 3x3 sort, bandwidth-bound, and nobody runs it outside a chain.

This tool grades what people actually call: the feel_* python wrappers,
which upload once and keep every step on the GPU, against the CPU chains
they replace. The regime is the honest end-to-end one: real cached frames
in RAM (decode preloaded before timing, so this is not a decode
benchmark), CPU-fed input (the feel arm pays its one upload), output
written to /dev/null (the feel arm pays its final download). One upload
and one download per chain, amortised the way a real script amortises
them.

Usage:
    uv run tools/benchmark_chains.py
    uv run tools/benchmark_chains.py --chain based_aa
    uv run tools/benchmark_chains.py --chain fine_sharp --format f32
    uv run tools/benchmark_chains.py --chain contrasharpening --repeat 5
    uv run tools/benchmark_chains.py --clip /path/to/input.mkv

Each arm runs for --seconds (default 5) per repeat and the median is
reported with min/max/spread; the arm order alternates between repeats
so clock/thermal drift hits both arms equally. Never shrink --seconds to
iterate faster: the clock ramp lives inside the window.
"""

import argparse
import math
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B

REPO_ROOT = Path(__file__).resolve().parent.parent
FALLBACK_CLIP = REPO_ROOT / "tests" / "bigbuckbunny_360p_grain.mp4"


@dataclass
class ChainSpec:
    """One feel_* chain and the CPU chain it replaces (same arguments)."""

    title: str
    feel_extra: str
    feel_chain: str
    ref_extra: str
    ref_chain: str
    # Extra (name, expr) inputs preloaded next to `clip`, `clip` naming the
    # converted source. Evaluated outside the timed window, so setup both arms
    # share (contrasharpening's denoised clip) is not billed per frame.
    cached_inputs: tuple[tuple[str, str], ...] = ()


CHAINS: dict[str, ChainSpec] = {
    "contrasharpening": ChainSpec(
        title="contrasharpening (sharp=fine_sharp)",
        feel_extra="import vsfeel\nimport vsrgtools",
        feel_chain="vsfeel.feel_contrasharp(denoised, clip, sharp=vsrgtools.fine_sharp)",
        ref_extra="import vsrgtools",
        ref_chain="vsrgtools.contrasharpening(denoised, clip, sharp=vsrgtools.fine_sharp)",
        cached_inputs=(
            (
                "denoised",
                "core.std.BoxBlur(clip, hradius=1, hpasses=2, vradius=1, vpasses=2)",
            ),
        ),
    ),
    "fine_sharp": ChainSpec(
        title="fine_sharp",
        feel_extra="import vsfeel",
        feel_chain="vsfeel.feel_sharp(clip)",
        ref_extra="import vsrgtools",
        ref_chain="vsrgtools.fine_sharp(clip)",
    ),
    "fine_dehalo": ChainSpec(
        title="fine_dehalo (pre_ss=2)",
        feel_extra="import vsfeel",
        feel_chain="vsfeel.feel_dehalo(clip, pre_ss=2)",
        ref_extra="import vsdehalo",
        ref_chain="vsdehalo.fine_dehalo(clip, pre_ss=2)",
    ),
    "deblock_qed": ChainSpec(
        title="deblock_qed",
        feel_extra="",
        feel_chain="core.vsfeel.DeblockQED(clip)",
        ref_extra="import vsdenoise",
        ref_chain="vsdenoise.deblock_qed(clip)",
    ),
    "edge_cleaner": ChainSpec(
        title="edge_cleaner",
        feel_extra="",
        feel_chain="core.vsfeel.EdgeCleaner(clip)",
        ref_extra="import vsdehalo",
        ref_chain="vsdehalo.edge_cleaner(clip)",
    ),
    "hq_dering": ChainSpec(
        title="hq_dering",
        feel_extra="",
        feel_chain="core.vsfeel.HQDering(clip)",
        ref_extra="import vsdehalo",
        ref_chain="vsdehalo.hq_dering(clip)",
    ),
    "deband_detail_mask": ChainSpec(
        title="deband_detail_mask",
        feel_extra="",
        feel_chain="core.vsfeel.DebandMask(clip)",
        ref_extra="import vsdeband",
        ref_chain="vsdeband.deband_detail_mask(clip)",
    ),
    "based_aa": ChainSpec(
        title="based_aa (supersampler=Point)",
        feel_extra="import vsfeel\nfrom vskernels import Point",
        feel_chain="vsfeel.feel_aa(clip, supersampler=Point())",
        # vs-jetpack 3.0.0 calls vszip.Bilateral in based_aa's default postfilter,
        # and vszip 25 renamed that to BilateralRecursive. This is the same
        # postfilter with the new name; drop it once a vs-jetpack release does so.
        ref_extra=(
            "import vsaa\n"
            "from vskernels import Point\n"
            "from vsrgtools import MeanMode\n"
            "def _postfilter(aa, ss, luma):\n"
            "    blur = aa.vszip.BilateralRecursive(luma, sigmaS=2.0, sigmaR=1 / 255)\n"
            "    return MeanMode.MEDIAN(aa, ss, blur)"
        ),
        ref_chain="vsaa.based_aa(clip, supersampler=Point(), postfilter=_postfilter)",
    ),
}


def _ensure_child_path() -> None:
    """Put the repo root on PYTHONPATH so vspipe children find `vsfeel`.

    `[tool.uv]` sets `package = false`, so the dev venv only carries the
    plugin, never the `vsfeel` python package, and a vspipe child does not
    get the cwd on sys.path: without this every timed script dies at
    `import vsfeel`.
    """
    repo = str(REPO_ROOT)
    cur = os.environ.get("PYTHONPATH", "")
    if repo not in cur.split(os.pathsep):
        os.environ["PYTHONPATH"] = repo + (os.pathsep + cur if cur else "")


def _fmt_stats(values: list[B.Timing]) -> str:
    if len(values) == 1:
        return f"{values[0].fps:9.2f} fps"
    med = statistics.median(v.fps for v in values)
    lo = min(v.fps for v in values)
    hi = max(v.fps for v in values)
    spread = 100.0 * (hi - lo) / med if med else 0.0
    return f"{med:9.2f} fps  [min {lo:8.2f} max {hi:8.2f} spread {spread:4.1f}%] n={len(values)}"


def _make_chain_vpy(
    clip: str,
    extra: str,
    chain: str,
    cache_conv: str,
    cached_inputs: tuple[tuple[str, str], ...],
    cache_frames: int,
    cache_mb: int | None = None,
    vs_cache_mb: int = B.DEFAULT_HOST_CACHE_MB,
) -> str:
    """CPU-fed cached vpy: real frames in RAM, decoded before timing.

    `clip` is decoded and converted by `cache_conv`; then `clip` plus every
    (name, expr) in `cached_inputs` (with `clip` naming the converted source)
    is preloaded and looped for the timed window. The preload runs while
    vspipe evaluates the script, before its progress reports start, so the
    window measures the chain only. `extra`/`chain` run per timed frame.
    """
    if cache_mb is None:
        cache_mb = B.default_cache_mb()
    frames = B.TIME_RUN_FRAMES
    divisor = 1 + len(cached_inputs)  # the RAM budget covers every cached node
    serve = ""
    for name, expr in cached_inputs:
        full = B._input_on(expr, "_src")
        serve += (
            f"_{name}_full = {full}\n"
            f"_{name}_frames = [_{name}_full.get_frame(n) for n in range(m)]\n"
            f"def _serve_{name}(n, f):\n"
            f"    return _{name}_frames[n % m]\n"
            f"_blank_{name} = _{name}_full.std.BlankClip(length=1) * m\n"
            f"_{name}_served = _blank_{name}.std.ModifyFrame(_blank_{name}, _serve_{name})\n"
            f"_{name}_served = _pin_cache(_{name}_served, m)\n"
            f"{name} = (_{name}_served * -(-{frames} // m)).std.Trim(0, {frames - 1})\n"
        )
    return f"""\
from vssource import BestSource
from vstools import core, depth, get_y
import sys
import vapoursynth as vs

def _pin_cache(node, budget):
    # Pin a fixed-size frame cache on the node serving the pre-decoded
    # frames (see the _pin_cache comment in benchmark.make_vpy).
    core.std.SetVideoCache(node, mode=1, fixedsize=1, maxsize=budget)
    return node

core.max_cache_size = {vs_cache_mb}
try:
    _vi = core.vulkan_device_info
    print(
        "[bench] vram "
        f"budget={{_vi['budget'] >> 20}} MiB allocated={{_vi['allocated'] >> 20}} MiB "
        f"limit={{_vi['limit'] >> 20}} MiB host_cache={{str(core.max_cache_size)}} MiB",
        file=sys.stderr,
    )
except Exception:
    pass

clip = BestSource(cachepath=None).source({clip!r}, 32)
_src = {cache_conv}
_fbytes = sum(
    (_src.width >> (_src.format.subsampling_w if p else 0))
    * (_src.height >> (_src.format.subsampling_h if p else 0))
    for p in range(_src.format.num_planes)
) * _src.format.bytes_per_sample
_bud = {cache_mb} * 1024 * 1024 // {divisor}
_cap = max(1, _bud // _fbytes)
m = min({cache_frames}, _cap, _src.num_frames)
_src_frames = [_src.get_frame(n) for n in range(m)]
def _serve_src(n, f):
    return _src_frames[n % m]
_blank_src = _src.std.BlankClip(length=1) * m
_src_served = _blank_src.std.ModifyFrame(_blank_src, _serve_src)
_src_served = _pin_cache(_src_served, m)
clip = (_src_served * -(-{frames} // m)).std.Trim(0, {frames - 1})
{serve}{extra}

{chain}.set_output()
"""


def _run_arm(
    extra: str,
    chain: str,
    ns: argparse.Namespace,
    cached_inputs: tuple[tuple[str, str], ...] = (),
) -> B.Timing | None:
    vpy = _make_chain_vpy(
        clip=ns.clip,
        extra=extra,
        chain=chain,
        cache_conv=B._depth_expr("clip", ns.format),
        cached_inputs=cached_inputs,
        cache_frames=ns.cache_frames,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench_chain.vpy"
        path.write_text(vpy)
        # to /dev/null: the feel arm pays its final download, like a script
        # whose result is consumed on the CPU (e.g. by an encoder).
        return B.run_vspipe(path, ns.seconds, ns.timeout, False)


def bench_chain(name: str, ns: argparse.Namespace) -> bool:
    spec = CHAINS[name]
    print(f"{spec.title} | {ns.seconds:g}s per run | clip: {ns.clip} | format: {ns.format}")
    if spec.cached_inputs:
        preloaded = ", ".join(n for n, _ in spec.cached_inputs)
        print(f"preload (outside timed window): {preloaded}")
    print()
    runs: dict[str, list[B.Timing]] = {"vsfeel": [], "ref": []}
    arms = [
        ("vsfeel", spec.feel_extra, spec.feel_chain),
        ("ref", spec.ref_extra, spec.ref_chain),
    ]
    for r in range(ns.repeat):
        order = arms if r % 2 == 0 else list(reversed(arms))
        for arm, extra, chain in order:
            timing = _run_arm(extra, chain, ns, spec.cached_inputs)
            if timing is not None:
                runs[arm].append(timing)
    width = max(len(spec.feel_chain), len(spec.ref_chain))
    for arm, chain in (("vsfeel", spec.feel_chain), ("ref", spec.ref_chain)):
        if runs[arm]:
            print(f"  {chain:<{width}}  {_fmt_stats(runs[arm])}")
        else:
            print(f"  {chain:<{width}}  unavailable / failed")
    print()
    if runs["vsfeel"] and runs["ref"]:
        med_feel = statistics.median(v.fps for v in runs["vsfeel"])
        med_ref = statistics.median(v.fps for v in runs["ref"])
        print(f"  ratio: {med_feel / med_ref:.3f}x")
        print()
    return bool(runs["vsfeel"] or runs["ref"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chain",
        "-f",
        choices=[*CHAINS, "all"],
        default="all",
        help="chain to benchmark (default: all)",
    )
    parser.add_argument(
        "--clip",
        default=B.DEFAULT_CLIP,
        help="input clip path (default: clip.mkv at the repo root; the "
        "committed 640x360 test clip when it is absent)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=B.DEFAULT_SECONDS,
        help="time each run for this many seconds (default: %(default)g)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="timed runs per arm; the median is reported (default: %(default)d)",
    )
    parser.add_argument(
        "--cache-frames",
        type=int,
        default=400,
        help="leading frames to preload into RAM before timing (default: %(default)d)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=B.DEFAULT_TIMEOUT,
        help="kill a vspipe run after this many seconds (default: %(default)g)",
    )
    parser.add_argument(
        "--format",
        choices=["u16", "f16", "f32"],
        default="u16",
        help="cached-frame depth: u16 int, f16 or f32 float (default: %(default)s)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="forward the generated scripts' [bench] regime lines",
    )
    return parser.parse_args()


def main() -> None:
    ns = parse_args()
    B._BENCH_VERBOSE = bool(ns.verbose)
    _ensure_child_path()
    if ns.clip == B.DEFAULT_CLIP and not Path(ns.clip).exists():
        if FALLBACK_CLIP.exists():
            print(
                f"note: default clip {ns.clip!r} not found; "
                f"using repo clip {FALLBACK_CLIP} instead",
                file=sys.stderr,
            )
            print(
                f"note: {FALLBACK_CLIP.name} is 640x360, so the per-frame "
                "upload/download and submit round trip dominates the timed "
                "window; its ratios are much lower than a 1080p run's and are "
                "not comparable to the 1080p scoreboard.",
                file=sys.stderr,
            )
            ns.clip = str(FALLBACK_CLIP)
        else:
            sys.exit(f"--clip not found: {ns.clip}")
    ns.clip = str(Path(ns.clip).expanduser().resolve())
    if not Path(ns.clip).is_file():
        sys.exit(f"--clip not found: {ns.clip}")
    if not ns.repeat >= 1:
        sys.exit(f"--repeat must be >= 1, got {ns.repeat}")
    if not ns.cache_frames >= 1:
        # Unlike benchmark.py's 0 ("no cache"), this tool has no live-decode
        # path: m=0 makes the generated `Loop` count zero, which fails each
        # arm with a vspipe "Loop count must be one or bigger" after the run.
        sys.exit(f"--cache-frames must be >= 1, got {ns.cache_frames}")
    if not math.isfinite(ns.seconds) or ns.seconds <= 0:
        sys.exit(f"--seconds must be finite and > 0, got {ns.seconds:g}")
    if not math.isfinite(ns.timeout) or ns.timeout <= ns.seconds:
        sys.exit(f"--timeout ({ns.timeout:g}) must exceed --seconds ({ns.seconds:g})")
    if ns.seconds < 2:
        print(
            f"warning: --seconds {ns.seconds:g} is short enough that the clock ramp and "
            "run-to-run swing dominate the fps; the default is 5.",
            file=sys.stderr,
        )
    chains = list(CHAINS) if ns.chain == "all" else [ns.chain]
    failed = [name for name in chains if not bench_chain(name, ns)]
    if failed:
        sys.exit(f"no arm produced a timing for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
