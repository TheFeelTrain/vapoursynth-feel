#!/usr/bin/env python3
"""Clone and keep the reference implementations in sync.

`reference/` is gitignored: it is a local reading library, not part of this
repo, so a fresh checkout has none of it. This script is its catalogue: the
CATALOGUE table below names every checkout's directory under reference/, its
upstream URL, the branch to track, and what it is the reference for. There
are no pins: every entry tracks the latest tip of its branch.

    uv run python tools/reference_sync.py knlmeansvk # one entry by directory or alias
    uv run python tools/reference_sync.py --all      # every entry (network traffic; opt-in)
    uv run python tools/reference_sync.py --check    # offline: present? on branch? clean?
    uv run python tools/reference_sync.py --status   # fetch (tags/prune) and report drift
    uv run python tools/reference_sync.py --adopt    # register an existing clone in place

Syncing is opt-in per entry: with no names and no --all the tool does nothing
but print how to ask, so an accidental run generates no traffic. --check and
--status without names (or --all) cover every entry, because they are
read-only apart from --status's fetch. An update fetches and fast-forwards
the tracked branch (checking it out first if needed), then updates nested
submodules. Nothing here modifies a dirty checkout: a sync refuses to touch
one and reports it instead — for the local-only branches (zsmooth's zoom),
rebase by hand inside reference/, which stays read-only for everything else,
then sync again. `--depth N` is passed to fresh clones only.
"""

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = ROOT / "reference"


@dataclass(frozen=True)
class Entry:
    """One reference checkout: directory, upstream, tracked branch, purpose."""

    name: str  # directory under reference/
    url: str
    branch: str  # upstream branch to track at its latest tip
    purpose: str  # what it is the reference for


# The catalogue. Adding a reference is one row here.
CATALOGUE = (
    Entry(
        "vapoursynth",
        "https://github.com/vapoursynth/vapoursynth",
        "master",
        "VapourSynth core; the R80 GPU API contract (include/VSVulkan4.h, doc/gpufilters.rst)",
    ),
    Entry(
        "vapoursynth-zipcl",
        "https://github.com/dnjulek/vapoursynth-zipcl",
        "main",
        "vszipcl: OpenCL references for Bilateral, BM3D, Deband, DFTTest, EEDI3, GaussBlur, NLMeans",
    ),
    Entry(
        "vapoursynth-zipcu",
        "https://github.com/dnjulek/vapoursynth-zipcu",
        "main",
        "vszipcu: CUDA counterparts of the vszipcl filters (NVIDIA reference)",
    ),
    Entry(
        "vapoursynth-zip",
        "https://github.com/dnjulek/vapoursynth-zip",
        "main",
        "vszip: CPU references, DebandPlacebo, EEDI3",
    ),
    Entry(
        "VapourSynth-BilateralGPU",
        "https://github.com/WolframRhodium/VapourSynth-BilateralGPU",
        "master",
        "BilateralGPU: the CUDA Bilateral",
    ),
    Entry(
        "libplacebo",
        "https://github.com/haasn/libplacebo",
        "master",
        "libplacebo: Deband (pl_shader_deband) and resampling references",
    ),
    Entry(
        "vs-placebo",
        "https://github.com/Lypheo/vs-placebo",
        "master",
        "vs-placebo: the VapourSynth binding for libplacebo",
    ),
    Entry(
        "VapourSynth-BM3D",
        "https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D",
        "master",
        "BM3D: the original CPU reference",
    ),
    Entry(
        "VapourSynth-BM3DCUDA",
        "https://github.com/WolframRhodium/VapourSynth-BM3DCUDA",
        "main",
        "BM3DCUDA: the CUDA reference",
    ),
    Entry(
        "Vapoursynth-BM3Dvk",
        "https://github.com/myrsloik/Vapoursynth-BM3Dvk",
        "main",
        "BM3Dvk: the first Vulkan BM3D",
    ),
    Entry(
        "VapourSynth-bm3dvk2",
        "https://github.com/HolyWu/VapourSynth-bm3dvk2",
        "main",
        "bm3dvk2: the maintained Vulkan BM3D",
    ),
    Entry(
        "VapourSynth-DFTTest",
        "https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest",
        "master",
        "DFTTest: the original CPU reference",
    ),
    Entry(
        "vs-dfttest2",
        "https://github.com/AmusementClub/vs-dfttest2",
        "master",
        "vs-dfttest2: the CUDA/CPU DFTTest reimplementation",
    ),
    Entry(
        "VapourSynth-DCTFilter",
        "https://github.com/HolyWu/VapourSynth-DCTFilter",
        "master",
        "DCTFilter: DCT-domain reference filters",
    ),
    Entry(
        "VapourSynth-Deblock",
        "https://github.com/HolyWu/VapourSynth-Deblock",
        "master",
        "Deblock: deblocking reference",
    ),
    Entry(
        "VapourSynth-EdgeMasks",
        "https://github.com/HolyWu/VapourSynth-EdgeMasks",
        "main",
        "EdgeMasks: edge-mask references",
    ),
    Entry(
        "VapourSynth-AWarp",
        "https://github.com/HolyWu/VapourSynth-AWarp",
        "main",
        "AWarp: the warp of AWarp, AWarpSharp and EdgeCleaner",
    ),
    Entry(
        "VapourSynth-EEDI3",
        "https://github.com/HolyWu/VapourSynth-EEDI3",
        "master",
        "EEDI3: the CPU reference",
    ),
    Entry(
        "VapourSynth-eedi3vk2",
        "https://github.com/HolyWu/VapourSynth-eedi3vk2",
        "main",
        "eedi3vk2: the Vulkan EEDI3 reference",
    ),
    Entry(
        "VapourSynth-nnedi3vk",
        "https://github.com/HolyWu/VapourSynth-nnedi3vk",
        "main",
        "nnedi3vk: the Vulkan NNEDI3 reference",
    ),
    Entry(
        "vapoursynth-nnedi3",
        "https://github.com/dubhater/vapoursynth-nnedi3",
        "master",
        "nnedi3: the original CPU reference, with the weights",
    ),
    Entry(
        "vapoursynth-knlmeansvk",
        "https://github.com/myrsloik/vapoursynth-knlmeansvk",
        "master",
        "knlmeansvk: the Vulkan KNLMeans reference",
    ),
    Entry(
        "KNLMeansCL",
        "https://github.com/Khanattila/KNLMeansCL",
        "master",
        "KNLMeansCL: the original NLMeans on the GPU",
    ),
    Entry(
        "vapoursynth-nssfactory",
        "https://github.com/AmusementClub/vapoursynth-nssfactory",
        "master",
        "nssfactory: WNNM and related denoiser references",
    ),
    Entry(
        "VapourSynth-WNNM",
        "https://github.com/WolframRhodium/VapourSynth-WNNM",
        "master",
        "WNNM: the CPU reference",
    ),
    Entry(
        "vapoursynth-hysteresis",
        "https://github.com/sgt0/vapoursynth-hysteresis",
        "main",
        "hysteresis: edge-directed hysteresis reference",
    ),
    Entry(
        "zsmooth",
        "https://github.com/TheFeelTrain/zsmooth",
        "zoom",
        "zsmooth (fork): Repair and the CPU filter family vsfeel ports",
    ),
    Entry(
        "zsmooth-upstream",
        "https://github.com/adworacz/zsmooth",
        "master",
        "zsmooth without the fork's changes: Repair, RemoveGrain, Median, DCTFilter",
    ),
    Entry(
        "MVUtensils",
        "https://github.com/myrsloik/mvutensils",
        "master",
        "MVUtensils: the motion filters",
    ),
    Entry(
        "vs-noise",
        "https://github.com/wwww-wwww/vs-noise",
        "master",
        "vs-noise: AddNoise and Grainer",
    ),
    Entry(
        "akarin-vapoursynth-plugin",
        "https://github.com/Jaded-Encoding-Thaumaturgy/akarin-vapoursynth-plugin",
        "master",
        "akarin: the power function of its Expr, for FineSharp and ContraSharp",
    ),
    Entry(
        "zimg",
        "https://github.com/sekrit-twc/zimg",
        "master",
        "zimg: the resizers inside of filters",
    ),
    Entry(
        "vapoursynth-resize2",
        "https://github.com/Jaded-Encoding-Thaumaturgy/vapoursynth-resize2",
        "master",
        "resize2: the CPU reference of Box",
    ),
    Entry(
        "ArtCNN",
        "https://github.com/Artoriuz/ArtCNN",
        "main",
        "ArtCNN: the networks that Model runs",
    ),
    Entry(
        "ArtHIP",
        "https://github.com/TheFeelTrain/ArtHIP",
        "main",
        "ArtHIP: the Winograd convolution of Model",
    ),
    Entry(
        "lvsfunc",
        "https://github.com/Jaded-Encoding-Thaumaturgy/lvsfunc",
        "master",
        "lvsfunc: Python helpers (sharpening, masking)",
    ),
    Entry(
        "vs-jetpack",
        "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
        "main",
        "vs-jetpack: the Python function library behind the test chains",
    ),
)


def run(args, cwd=None):
    """Run a command, returning (returncode, stdout+stderr). Never raises."""
    proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def git(path, *args):
    return run(["git", "-C", str(path), *args])


# Short aliases: the name people actually type for a few entries.
ALIASES = {
    "vszipcl": "vapoursynth-zipcl",
    "vszipcu": "vapoursynth-zipcu",
    "vszip": "vapoursynth-zip",
    "knlmeansvk": "vapoursynth-knlmeansvk",
    "knlmmeansvk": "vapoursynth-knlmeansvk",
    "hysteresis": "vapoursynth-hysteresis",
    "bm3dvk": "Vapoursynth-BM3Dvk",
    "bm3dvk2": "VapourSynth-bm3dvk2",
    "bm3dcuda": "VapourSynth-BM3DCUDA",
    "eedi3vk2": "VapourSynth-eedi3vk2",
    "nnedi3vk": "VapourSynth-nnedi3vk",
    "dfttest2": "vs-dfttest2",
    "dfttest": "VapourSynth-DFTTest",
}


def select(names):
    """Resolve positional names (directory, alias, or URL basename) to entries."""
    if not names:
        return list(CATALOGUE)
    picked = []
    for name in names:
        name = ALIASES.get(name.lower(), name)
        # The directory first: zsmooth is the fork, though another entry's URL ends in it too.
        matches = [e for e in CATALOGUE if e.name.lower() == name.lower()] or [
            e for e in CATALOGUE if e.url.rstrip("/").split("/")[-1].removesuffix(".git") == name
        ]
        if not matches:
            print(
                f"unknown reference {name!r}; known: {', '.join(e.name for e in CATALOGUE)}",
                file=sys.stderr,
            )
            return None
        picked.extend(matches)
    # De-duplicate, preserving order.
    seen, out = set(), []
    for entry in picked:
        if entry.name not in seen:
            seen.add(entry.name)
            out.append(entry)
    return out


# Untracked scratch that does not count as "modified" for the read-only rule:
# build output of the reference itself, and the parent session's own bookkeeping
# files that land in a checkout when it is used as a nested workspace. Tracked
# modifications always count; an untracked source file always counts.
IGNORED_UNTRACKED = (
    "zig-out/",
    ".zig-cache/",
    "target/",
    "build/",
    ".scratch/",
    ".vsjet/",
    ".dsh-managed-access.json",
    "tmp/",
)


def is_dirty(path):
    """True when a tracked file is modified, or an untracked file is not scratch.

    Untracked build output (zig-out/, .zig-cache/, target/) and session
    bookkeeping (.dsh-managed-access.json, .scratch/) would make every built
    reference look dirty forever, so they are ignored; everything else --
    a modified tracked file, a new source file -- is reported.
    """
    _, status = git(path, "status", "--porcelain")
    for line in status.splitlines():
        if not line.strip():
            continue
        code, rest = line[:2], line[3:] if len(line) > 3 else ""
        if code == "??" and rest.startswith(IGNORED_UNTRACKED):
            continue
        return True
    return False


def head(path):
    _, out = git(path, "rev-parse", "HEAD")
    return out.splitlines()[0] if out else ""


def current_branch(path):
    _, out = git(path, "rev-parse", "--abbrev-ref", "HEAD")
    return out


def remote_url(path):
    _, out = git(path, "remote", "get-url", "origin")
    return out


def normalize(url):
    """Compare URLs across https/ssh spellings."""
    url = url.strip().removesuffix(".git")
    url = re.sub(r"^git@([^:]+):", r"ssh://git@\1/", url)
    if url.startswith("ssh://"):
        url = "https://" + url[len("ssh://git@") :]
    return url.rstrip("/").lower()


def fetch(path, prune=True):
    # An explicit refspec: a clone whose origin fetch spec was mangled (or one
    # created by hand with only a tags spec, as zipcu's was) would otherwise
    # fetch nothing and the merge below would fail on a missing origin/<branch>.
    args = ["fetch", "--tags"]
    if prune:
        args.append("--prune")
    args += ["origin", "+refs/heads/*:refs/remotes/origin/*"]
    return git(path, *args)


def checkout_branch(path, entry):
    """Put a clean checkout on its tracked branch at the fetched tip.

    A fast-forward, never a reset: local commits are never lost, and a
    checkout that has diverged from upstream fails loudly instead of being
    overwritten (rebase it by hand inside reference/, then sync again).
    """
    rc, out = git(path, "checkout", entry.branch)
    if rc != 0:
        return rc, out
    return git(path, "merge", "--ff-only", f"origin/{entry.branch}")


def sync_submodules(path):
    if not (path / ".gitmodules").is_file():
        return 0, ""
    return git(path, "submodule", "update", "--init", "--recursive")


def do_update(entries, depth=0):
    failed = 0
    for entry in entries:
        path = REFERENCE_DIR / entry.name
        if not path.exists():
            print(f"{entry.name}: cloning {entry.url}")
            REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
            args = ["git", "clone", "--progress", "--branch", entry.branch]
            if depth > 0:
                args += ["--depth", str(depth)]
            rc, out = run(args + [entry.url, str(path)])
            if rc != 0:
                print(f"{entry.name}: CLONE FAILED\n{out}", file=sys.stderr)
                failed = 1
                continue
        elif not (path / ".git").exists() and not (path / ".git").is_file():
            print(
                f"{entry.name}: present but not a git checkout; leaving alone "
                f"(use --adopt to convert it, or delete and re-clone)",
                file=sys.stderr,
            )
            failed = 1
            continue
        else:
            # Adopt the catalogue URL for this entry (existing clones may use
            # the ssh spelling); the URL in the catalogue is canonical https.
            if normalize(remote_url(path)) != normalize(entry.url):
                git(path, "remote", "set-url", "origin", entry.url)
            rc, out = fetch(path)
            if rc != 0:
                print(f"{entry.name}: FETCH FAILED\n{out}", file=sys.stderr)
                failed = 1
                continue
        if is_dirty(path):
            print(f"{entry.name}: SKIPPED, checkout is dirty (reference/ is read-only)")
            failed = 1
            continue
        rc, out = checkout_branch(path, entry)
        if rc != 0:
            print(f"{entry.name}: CHECKOUT FAILED\n{out}", file=sys.stderr)
            failed = 1
            continue
        rc, out = sync_submodules(path)
        if rc != 0:
            print(f"{entry.name}: SUBMODULES FAILED\n{out}", file=sys.stderr)
            failed = 1
            continue
        print(f"{entry.name}: ok at {head(path)[:12]} ({entry.branch})")
    return failed


def do_status(entries):
    failed = 0
    for entry in entries:
        path = REFERENCE_DIR / entry.name
        if not path.exists():
            print(f"{entry.name}: MISSING ({entry.url})")
            failed = 1
            continue
        if not (path / ".git").exists():
            print(f"{entry.name}: SNAPSHOT, not a git checkout")
            failed = 1
            continue
        fetch(path)
        now, branch_now = head(path), current_branch(path)
        parts = [f"{entry.name}: {branch_now}@{now[:12]}"]
        if branch_now != entry.branch:
            parts.append(f"not on {entry.branch}")
        _, behind = git(path, "rev-list", "--count", f"{now}..origin/{entry.branch}")
        parts.append(f"{behind.strip() or '0'} behind origin/{entry.branch}")
        if is_dirty(path):
            parts.append("DIRTY")
            failed = 1
        print(" | ".join(parts))
    return failed


def do_check(entries):
    """Offline check: present, on the tracked branch, and clean."""
    problems = []
    for entry in entries:
        path = REFERENCE_DIR / entry.name
        if not path.exists():
            problems.append(
                f"{entry.name}: missing (clone with tools/reference_sync.py {entry.name})"
            )
            continue
        if not (path / ".git").exists():
            problems.append(f"{entry.name}: not a git checkout (use --adopt)")
            continue
        branch_now = current_branch(path)
        if branch_now != entry.branch:
            problems.append(f"{entry.name}: on {branch_now!r}, catalogue tracks {entry.branch!r}")
        if is_dirty(path):
            problems.append(f"{entry.name}: dirty checkout (reference/ is read-only)")
        if normalize(remote_url(path)) != normalize(entry.url):
            problems.append(
                f"{entry.name}: origin is {remote_url(path)!r}, catalogue says {entry.url!r}"
            )
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"reference/: {len(entries)} entries present, on their branches, and clean")
    return 1 if problems else 0


def do_adopt(entries):
    """Register an existing clone in place (sets origin, no fetch).

    A snapshot directory (no .git) is adopted too: git init + origin + fetch
    + checkout of the tracked branch. That converts a snapshot in place
    without losing its (upstream-identical) tree; local build output shows
    up as untracked and is left alone. The dirty check in sync/check ignores
    the usual build dirs for this reason.
    """
    for entry in entries:
        path = REFERENCE_DIR / entry.name
        if not path.exists():
            print(f"{entry.name}: MISSING, nothing to adopt")
            continue
        if not (path / ".git").exists():
            print(f"{entry.name}: snapshot; init + fetch + checkout {entry.branch}")
            rc, out = git(ROOT, "init", str(path))
            if rc != 0:
                print(f"{entry.name}: INIT FAILED\n{out}", file=sys.stderr)
                continue
            git(path, "remote", "add", "origin", entry.url)
            rc, out = fetch(path)
            if rc != 0:
                print(f"{entry.name}: FETCH FAILED\n{out}", file=sys.stderr)
                continue
            rc, out = git(path, "checkout", "-B", entry.branch, f"origin/{entry.branch}")
            if rc != 0:
                print(f"{entry.name}: CHECKOUT FAILED\n{out}", file=sys.stderr)
                continue
            print(f"{entry.name}: adopted at {head(path)[:12]} ({entry.branch})")
            continue
        if normalize(remote_url(path)) != normalize(entry.url):
            git(path, "remote", "set-url", "origin", entry.url)
            print(f"{entry.name}: origin set to {entry.url}")
        print(f"{entry.name}: adopted at {head(path)[:12]} on {current_branch(path)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--all",
        action="store_true",
        help="act on every catalogue entry (required to sync without naming entries)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="offline: every entry present, on its branch, clean",
    )
    mode.add_argument(
        "--status",
        action="store_true",
        help="fetch (tags, prune) and report drift from upstream",
    )
    mode.add_argument(
        "--adopt",
        action="store_true",
        help="register existing clones in place (sets origin, keeps local branches)",
    )
    ap.add_argument(
        "--update",
        action="store_true",
        help="clone missing / update present for the named entries (or --all)",
    )
    ap.add_argument(
        "--depth", type=int, default=0, help="shallow-clone depth for fresh clones (0 = full)"
    )
    ap.add_argument("names", nargs="*", help="entries to act on (directory name or URL basename)")
    args = ap.parse_args()

    if args.check:
        return do_check(select(args.names if args.names else None) or [])
    if args.status:
        return do_status(select(args.names if args.names else None) or [])
    if args.adopt:
        return do_adopt(select(args.names if args.names else None) or [])

    # Syncing is deliberately opt-in: naming entries or passing --all is the
    # ask. Without either, do nothing (and generate no traffic) beyond saying so.
    if not args.names and not args.all:
        print(
            "nothing to sync: name an entry (e.g. knlmeansvk, vszipcl), "
            "or pass --all for every reference"
        )
        return 0
    entries = select(args.names if args.names else None)
    if entries is None:
        return 2
    return do_update(entries, depth=args.depth)


if __name__ == "__main__":
    sys.exit(main())
