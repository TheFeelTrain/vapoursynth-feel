#!/usr/bin/env uv run
"""Dump per-kernel GPU timings for every vsfeel filter into one text file.

Each filter runs its benchmark-default vsfeel call for a short window with its
measurement probes on (host ``*_TIMING`` split, ``*_GPUTRACE`` kernel
timestamps where the filter has them) and the run's stderr is collected. The
probes only observe, but they are not free, so never benchmark such a run;
this is a debugging dump, not a benchmark.

Usage:
    uv run tools/dump_kernel_timings.py                     # all filters
    uv run tools/dump_kernel_timings.py --filter bm3d       # one filter
    uv run tools/dump_kernel_timings.py --filter eedi3 --format f32
    uv run tools/dump_kernel_timings.py -o /tmp/timings-3060.txt

The output starts with a digest (one line per probe summary) and then the
full stderr of every filter's run. A filter with no ``[*-gpu]`` lines either
has no timestamp probe (bilateral, deband, box, repair) or ran on a queue
family without timestamp support.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B

# Filter -> probe env. The GPUTRACE value is the first traced frame (the
# single-frame probes trace that one frame; gauss traces FIRST..FIRST+SPAN).
PROBES: dict[str, dict[str, str]] = {
    "gaussblur": {
        "VSFEEL_GAUSS_TIMING": "1",
        "VSFEEL_GAUSS_GPUTRACE": "{first}",
        "VSFEEL_GAUSS_GPUTRACE_RANGE": "{span}",
    },
    "bilateral": {"VSFEEL_BILAT_TIMING": "1"},
    "bm3d": {"VSFEEL_BM3D_TIMING": "1", "VSFEEL_BM3D_PROFILE": "1"},
    "dfttest": {"VSFEEL_DFTTEST_TIMING": "1", "VSFEEL_DFTTEST_GPUTRACE": "{first}"},
    "nlmeans": {"VSFEEL_NLMEANS_TIMING": "1", "VSFEEL_NLMEANS_GPUTRACE": "{first}"},
    "wnnm": {"VSFEEL_WNNM_TIMING": "1", "VSFEEL_WNNM_GPUTRACE": "{first}"},
    "eedi3": {"VSFEEL_EEDI3_TIMING": "1", "VSFEEL_EEDI3_GPUTRACE": "1"},
    "eedi3h": {"VSFEEL_EEDI3_TIMING": "1", "VSFEEL_EEDI3_GPUTRACE": "1"},
    "eedi3aa": {"VSFEEL_EEDI3_TIMING": "1", "VSFEEL_EEDI3_GPUTRACE": "1"},
    "nnedi3": {"VSFEEL_NNEDI3_TIMING": "1", "VSFEEL_NNEDI3_GPUTRACE": "{first}"},
    "deband": {},
    "box": {},
    "repair": {},
}

AA_FILTERS = {"eedi3", "eedi3h", "eedi3aa"}


def _digest_line(line: str) -> bool:
    """Whether a stderr line belongs in the top digest (probe summaries)."""
    if not line.startswith("["):
        return False
    head = line.split("]")[0].lower()
    # [bm3d] one-shot banners (policy, workgroup, vram); the per-frame
    # [bm3d-trace]/[d]/[t] lines have different tags and stay out.
    return "timing" in head or "gpu" in head or head in ("[box", "[deband", "[repair", "[bm3d")


def _gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "unknown"


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=Path(__file__).resolve().parent.parent,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _base_ns(args: argparse.Namespace) -> argparse.Namespace:
    """A benchmark namespace with defaults; _prepare_filter fills the rest."""
    return argparse.Namespace(
        plugins=["vsfeel"],
        format=args.format,
        synthetic=args.synthetic,
        cached=False,
        cache_frames=0,
        gpu_cache=True,
        adaptive_cache=False,
        no_download=True,
        clip=str(args.clip),
        scale=1.0,
        vs_cache_mb=B.DEFAULT_HOST_CACHE_MB,
        gpu_limit_mb=None,
        aa_cache_mb=B.default_cache_mb(),
        gpu_cache_mb=B.default_cache_mb(),
    )


def _vpy_for(fname: str, ns: argparse.Namespace, frames: int) -> str:
    """The benchmark's own vpy for one filter's vsfeel arm, shortened."""
    spec = B.FILTERS[fname]
    plan = B._prepare_filter(fname, ns)
    chain = plan.calls["vsfeel"]
    if spec.aa:
        return B.make_aa_vpy(
            clip=ns.clip,
            extra="",
            chain=chain,
            frames=frames,
            cache_frames=None,
            eedi3_field=getattr(ns, "eedi3_field", 3),
            io_format=ns.format or B.AA_MASK_FORMAT,
            cache_bytes=None,
            gpu_cache=True,
            download_inputs=False,
            upscale=spec.aa_scale == 2,
            scale=1.0,
            vs_cache_mb=ns.vs_cache_mb,
            gpu_limit_mb=None,
        )
    return B.make_vpy(
        clip=ns.clip,
        extra="",
        chain=chain,
        frames=frames,
        synth_format=plan.synth,
        cache_frames=None,
        cache_conv=plan.cache_conv,
        gpu_cache=True,
        gpu_cache_mb=ns.gpu_cache_mb,
        scale=1.0,
        vs_cache_mb=ns.vs_cache_mb,
        gpu_limit_mb=None,
    )


def _run_filter(fname: str, args: argparse.Namespace, env: dict[str, str]) -> tuple[str, str]:
    """Run one filter to completion; return (returncode, stderr)."""
    ns = _base_ns(args)
    if fname in AA_FILTERS:
        ns.synthetic = False
    vpy = _vpy_for(fname, ns, args.frames)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"probe_{fname}.vpy"
        path.write_text(vpy)
        try:
            proc = subprocess.run(
                [B.vspipe_binary(), str(path), "--"],
                capture_output=True,
                text=True,
                timeout=args.timeout,
                env=env,
            )
            return f"exit {proc.returncode}", proc.stderr
        except subprocess.TimeoutExpired:
            return "TIMEOUT", ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filter",
        "-f",
        choices=["all", *B.FILTERS],
        default="all",
        help="filter to probe (default: all)",
    )
    parser.add_argument(
        "--clip",
        default=str(
            Path(__file__).resolve().parent.parent / "tests" / "bigbuckbunny_360p_grain.mp4"
        ),
        help="real clip for the EEDI3 family (everything else probes a synthetic BlankClip)",
    )
    parser.add_argument(
        "--format",
        choices=tuple(B.FORMAT_TYPES),
        default=None,
        help="probe the u16, f16 or f32 input path (default: each filter's configured format)",
    )
    parser.add_argument(
        "--synthetic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="probe non-AA filters on a synthetic BlankClip (default: true)",
    )
    parser.add_argument("--frames", type=int, default=60, help="frames per filter (default: 60)")
    parser.add_argument("--first", type=int, default=20, help="first traced frame (default: 20)")
    parser.add_argument(
        "--span",
        type=int,
        default=20,
        help="traced span for window probes like gauss (default: 20)",
    )
    parser.add_argument(
        "--timeout", type=float, default=900, help="seconds per filter (default: 900)"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="kernel_timings.txt",
        help="output text file (default: kernel_timings.txt)",
    )
    args = parser.parse_args()

    if not args.frames > args.first:
        sys.exit("--frames must exceed --first so the traced frame is reached")

    fnames = list(B.FILTERS) if args.filter == "all" else [args.filter]
    base_env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"}
    if "RADV_EXPERIMENTAL" not in base_env:
        base_env["RADV_EXPERIMENTAL"] = "transfer_queue"

    digest: list[str] = []
    sections: list[str] = []
    failures: list[str] = []
    for fname in fnames:
        env = dict(base_env)
        shown: list[str] = []
        for key, value in PROBES[fname].items():
            formatted = value.format(first=args.first, span=args.span)
            env[key] = formatted
            shown.append(f"{key}={formatted}")
        print(f"probing {fname} ...", flush=True)
        rc, err = _run_filter(fname, args, env)
        if rc != "exit 0":
            failures.append(f"{fname} ({rc})")
        lines = err.splitlines()
        probe_lines: list[str] = []
        in_profile = False
        for line in lines:
            # bm3dvk2-layout profile table: a header plus indented rows.
            if line.startswith("Information: ") and line.rstrip().endswith("profile:"):
                in_profile = True
                probe_lines.append(line)
            elif in_profile:
                if line.startswith(" ") and line.strip():
                    probe_lines.append(line)
                else:
                    in_profile = False
                    if _digest_line(line):
                        probe_lines.append(line)
            elif _digest_line(line):
                probe_lines.append(line)
        if not any("gpu" in line or "profile" in line for line in probe_lines):
            if rc != "exit 0":
                probe_lines.append(f"NOTE: run failed ({rc}); see the section below")
            else:
                probe_lines.append(
                    "NOTE: no [*-gpu] lines; no timestamp probe on this filter or queue"
                )
        digest.append(f"### {fname} ({rc})")
        digest.extend(f"[{fname}] {line}" for line in probe_lines)
        sections.append(f"## {fname} ({rc})\n# env: {' '.join(shown)}\n")
        sections.extend(lines)
        sections.append("")

    header = [
        "# vsfeel kernel timings",
        f"# host gpu: {_gpu_name()}",
        f"# git rev: {_git_rev()}",
        f"# clip: {args.clip}",
        f"# frames: {args.frames} first: {args.first} span: {args.span}",
        "",
        "## DIGEST",
        *digest,
        "",
    ]
    Path(args.output).write_text("\n".join(header + sections))
    if failures:
        print(
            f"warning: {len(failures)} filter(s) did not complete: {', '.join(failures)}",
            file=sys.stderr,
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
