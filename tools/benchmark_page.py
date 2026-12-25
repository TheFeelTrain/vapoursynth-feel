#!/usr/bin/env uv run
"""Measure a GPU for the docs, and write docs/performance.md and the tables of the README and of
docs/vram.md.

    uv run tools/benchmark_page.py rx-7900-xtx                # measure this GPU, write all
    uv run tools/benchmark_page.py cpu                        # measure this CPU, write all
    uv run tools/benchmark_page.py rx-7900-xtx --rows Deband  # measure only this row again
    uv run tools/benchmark_page.py vram                       # measure the VRAM use, write all
    uv run tools/benchmark_page.py                            # only write all

For a new machine, run the first two, in any order. Without the second, the GPU's tables
compare with DEFAULT_CPU instead of the machine's own CPU.

Nothing else should run meanwhile, unless it's `vram`. The results are in docs/benchmarks/, a
file per GPU and per CPU, which has the references that run there and their versions. Every row
is one of FILTERS below, or of the tables in tools/benchmark_chains.py.
"""

import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Callable, Iterable
from importlib import metadata
from itertools import zip_longest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import benchmark_chains as C

DOCS = B.REPO_ROOT / "docs"
README = B.REPO_ROOT / "README.md"
VRAM = DOCS / "vram.md"
README_GPU = "rtx-5070-ti"
DEFAULT_CPU = "Intel Core Ultra 9 285K"
NOT_IN_README = ("Grainer, perlin", "Grainer, simplex", "Grainer, placebo")
RADEON = "The Radeon 8060S was measured only once, on a shared machine."
VRAM_LIMIT = 5000  # MB, what VapourSynth takes of a GPU with 8 GB
# Rows beside those of the Performance page.
VRAM_ROWS = {
    name: f"core.vsfeel.{name}(clip, field=3, alpha=0.125, gamma=40.0, vthresh0=12.0, "
    f"vthresh1=24.0, mclip=mclip)"
    for name in ("EEDI3AA", "EEDI3H")
}
# For a script: keep a note of the most VRAM it has used so far.
VRAM_WATCH = """\
from threading import Thread
from time import sleep
def _watch(core, sleep, open, peak=0):
    while True:
        if (used := core.vulkan_device_info["allocated"]) > peak:
            peak = used
            with open({!r}, "w") as note:
                note.write(str(peak))
        sleep(0.003)
Thread(target=_watch, args=[core.core, sleep, open], daemon=True).start()
mclip = core.std.BlankClip(clip, format=vs.GRAY8, color=255, keep=True)
"""
CELL = r"(?<=\| )`(.+?)`(?= \|)"  # of a table, with numbers
DOCS_URL = "https://docs.thefeeltra.in/"
CLIP_URL = "https://thefeeltra.in/clip.mkv"
CLIP_SHA256 = "b402bc5f79c3d09f9b8bd058d27280b0b1eb5527987156e07983739ac7b60ef5"

# The filters and what they are compared with: the fastest plugin that does the same work, on
# the GPU where there is one.
FILTERS = {
    "bilateral": "vszip",
    "bm3d": "vszip",
    "dctfilter": "dctf",
    "deband": "vszip",
    "deblock": "deblock",
    "dfttest": "vszip",
    "eedi3": "vszip",
    "gaussblur": "vszip",
    "hysteresis": "hysteresis",
    "nlmeans": "vszip",
    "nnedi3": "vszip",
    "repair": "zsmooth",
    "wnnm": "nss_vk",
}
ON_CPU = ("hysteresis", "zsmooth")
NOT_TAKEN = {  # formats that the reference of a filter doesn't support
    "bm3d": ("u16", "f16"),
    "dfttest": ("f16",),
    "hysteresis": ("f16",),
    "wnnm": ("u16", "f16"),
}
PACKAGES = {  # else vapoursynth-<name>
    "dctf": "vapoursynth-dctfilter",
    "nss_vk": "vapoursynth-nssfactory",
    "vs-jetpack": "vsjetpack",
}
ARGS = {"bilateral": "fast=1"}  # the counterpart of vszip's, see _bilateral_build
REQUESTS = {"repair": 8}  # frames in flight, else 16: zsmooth gets slower with more
# Arguments the calls pass that are the defaults anyway, so the hover text leaves them out.
DEFAULTS = {
    "bilateral": "sigma_spatial=3.0, sigma_color=0.02",
    "bm3d": "bm_range=9, ps_range=4, block_step=8",
    "deband": "threshold=3.0, radius=16.0",
    "deblock": "quant=25",
    "dfttest": "ftype=0, sigma=8.0, sigma2=8.0, pmin=0.0, pmax=500.0, sbsize=16, sosize=12, "
    "tbsize=3, swin=0, twin=7, sbeta=2.5, tbeta=2.5, zmean=1, f0beta=1.0",
    "eedi3": "mdis=20, nrad=2, beta=0.25, vcheck=2, vthresh2=4.0",
    "nlmeans": "a=2, s=4, wmode=0, wref=1.0",
    "nnedi3": "dh=0, etype=0",
    "wnnm": "block_size=8, block_step=8, group_size=8, bm_range=7, ps_num=2, ps_range=4",
}


def installed(kind: str) -> str:
    """The name of this machine's ``cpu`` or ``gpu``."""
    if kind == "cpu":
        name = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
        return re.sub(r"\((R|TM)\)", "", name)
    probe = "import vapoursynth as vs; print(vs.core.vulkan_device_info['name'])"
    return subprocess.check_output([sys.executable, "-c", probe], text=True).strip()


def versions() -> dict[str, str]:
    """The references with their installed versions."""
    names = {*FILTERS.values(), "vs-jetpack"}
    return {x: f"{x} {metadata.version(PACKAGES.get(x, f'vapoursynth-{x}'))}" for x in names}


def measure(name: str, wanted: list[str]) -> None:
    """Add the fps of the ``wanted`` rows, or of all, to the file of a GPU or of this CPU."""
    clip = Path(B.DEFAULT_CLIP)
    if not clip.exists() or hashlib.sha256(clip.read_bytes()).hexdigest() != CLIP_SHA256:
        sys.exit(f"all results are from the same clip: curl -fL {CLIP_URL} -o {clip}")
    kind = "cpu" if name == "cpu" else "gpu"
    this = installed(kind)
    if kind == "cpu":
        name = "-".join(["cpu", *short(this).lower().split()])
    path = DOCS / "benchmarks" / f"{name}.json"
    data = json.loads(path.read_text()) if path.exists() else {"fps": {}}
    if data.setdefault(kind, this) != this:
        sys.exit(f"{path.name} has the results of another {kind.upper()}: {data[kind]}")
    data["cpu"] = installed("cpu")

    ns = B.parse_args([])
    ns.threads = B._even_threads(B._effective_cpu_limit())
    ns.adaptive_cache = True  # no arm pays a transfer
    ns.cache_frames = C.CACHE_FRAMES
    schedule = B._make_schedule(ns)
    used = versions()
    failed = []

    def add(
        row: str,
        fmt: str,
        reference: str,
        taken: bool,
        on_cpu: bool,
        run: Callable[[list[str]], dict],
    ) -> None:
        arms = ["vsfeel"] * (kind == "gpu") + [reference] * (on_cpu == (kind == "cpu"))
        if not arms or wanted and row not in wanted:
            return
        got = run(arms)
        fps = [round(got.get(arm, 0.0), 1) for arm in arms]
        # Only a reference may have no fps, in a format it doesn't take.
        if any(not now and (taken or arm == "vsfeel") for arm, now in zip(arms, fps)):
            failed.append(f"{row} ({fmt})")
            return
        entry = data["fps"].setdefault(row, {})
        if reference in arms:
            if entry.get("reference", used[reference]) != used[reference]:
                entry.clear()  # the other formats were measured with another version
            entry["reference"] = used[reference]
        entry[fmt] = fps
        text = json.dumps(data, indent=1)
        text = re.sub(r"\[\s+([^]]*?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", text)
        path.write_text(text + "\n")

    for ns.format in B.FORMAT_TYPES:
        for fname, reference in FILTERS.items():
            ns.requests = REQUESTS.get(fname, 16)
            setattr(ns, f"{fname}_args", ARGS.get(fname))

            def run(arms: list[str], fname: str = fname) -> dict[str, float]:
                ns.plugins = arms
                return B.bench_filter(fname, ns, schedule)

            taken = ns.format not in NOT_TAKEN.get(fname, ())
            add(B.FILTERS[fname].title, ns.format, reference, taken, reference in ON_CPU, run)
        for row in (row for table in C.TABLES.values() for row in table if ns.format in C.FORMATS):
            add(
                C._name(row.vsfeel),
                ns.format,
                "vs-jetpack",
                ns.format in row.formats,
                not row.on_gpu,
                lambda arms, row=row: C.bench_row(row, ns.format, ns, schedule, arms),
            )
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


def link(name: str, call: str, defaults: str = "") -> str:
    """``name`` with the call behind it as hover text, and vsfeel's own linked to its page."""
    call = re.sub(r"\(core\.std\.Trim.*\)\)", "ref", call)  # Repair's second clip
    call = re.sub(r"\[(\w+)\]", r"\1", call)  # one value for all planes
    first, *rest = re.split(r", (?=\w+=)", call.removesuffix(")"))
    shown = [arg for arg in rest if arg not in defaults.split(", ")]
    call = html.escape(f"{', '.join([first, *shown])})")  # a quote ends the hover text
    if match := re.match(r"(core\.)?vsfeel\.(\w+)", call):
        folder = "filters" if match[1] else "functions"
        return f'[{name}]({folder}/{match[2].lower()}.md "{call}")'
    return f'<span title="{call}">{name}</span>'


def measure_vram(wanted: list[str]) -> None:
    """The most VRAM in GB that a script with only this call used in three runs, 1080p and 2160p."""
    path = DOCS / "benchmarks" / "vram.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    calls = {B.FILTERS[x].title: calls["vsfeel"] for x, calls in filter_calls().items()}
    for row in (row for table in C.TABLES.values() for row in table):
        calls.setdefault(C._name(row.vsfeel).partition(",")[0], row.vsfeel)  # one Grainer
    calls |= VRAM_ROWS
    ns = B.parse_args(["--threads", "16"])
    for row, call in calls.items():
        if wanted and row not in {x.partition(",")[0] for x in wanted}:
            continue
        data[row] = []
        for scale in (1, 2):
            peaks = []
            for _ in range(3):  # it differs a little from run to run
                with tempfile.NamedTemporaryFile("r") as note:
                    extra = VRAM_WATCH.format(note.name)
                    vpy = {"scale": scale, "gpu_limit_mb": VRAM_LIMIT}
                    C.run_call(call, "u16", False, 16, 3, ns, extra, True, **vpy)
                    peaks.append(int(note.read()))
            data[row].append(round(max(peaks) / 2**30, 1))
        print(row, *data[row], flush=True)
        path.write_text(json.dumps(data).replace("], ", "],\n ") + "\n")


def filter_calls() -> dict[str, dict[str, str]]:
    """The calls of every row in FILTERS, by plugin."""
    ns = B.parse_args([])
    calls = {}
    for fname, reference in FILTERS.items():
        spec = B.FILTERS[fname]
        ns.plugins = ["vsfeel", reference]
        setattr(ns, f"{fname}_args", ARGS.get(fname))
        B._apply_filter_args(ns, fname, spec)
        calls[fname] = spec.build(ns, "clip", spec)
    return calls


def names() -> dict[str, dict[str, str]]:
    """The first two cells of every row, by table."""
    filters = {}
    for fname, calls in filter_calls().items():
        title, reference = B.FILTERS[fname].title, FILTERS[fname]
        shown = {title: "vsfeel", f"{reference}{'*' * (reference in ON_CPU)}": reference}
        filters[title] = " | ".join(
            link(name, calls[plugin], DEFAULTS.get(fname, "")) for name, plugin in shown.items()
        )
    return {"Filters": filters} | {
        title: {
            C._name(row.vsfeel): " | ".join(link(C._name(x), x) for x in (row.vsfeel, row.jetpack))
            for row in rows
        }
        for title, rows in C.TABLES.items()
    }


def version(reference: str) -> str:
    """The version in ``reference``, the way its releases are named, after a no-break space."""
    if not reference:  # not measured
        return ""
    name, number = reference.split()
    if name == "nss_vk":
        number = "r" + re.sub(r"(\.0)+$", "", number)
    elif name != "vs-jetpack":
        number = re.sub(r"(\.\d+)\.0$", r"\1", number)
    return f"\N{NO-BREAK SPACE}{number}"


def table(
    title: str,
    rows: dict[str, str],
    gpu: dict[str, Any],
    cpu: dict[str, Any],
    formats: Iterable[str],
) -> str:
    """One table of a GPU: vsfeel's fps, the reference's and the ratio, per row and format."""
    rows = {row: cells for row, cells in rows.items() if row in gpu["fps"]}
    used = {
        row: version((cpu["fps"].get(row, {}) | gpu["fps"][row]).get("reference", ""))
        for row in rows
    }
    head = "Filter | Reference" if title == "Filters" else "vsfeel | vs-jetpack"
    if title != "Filters" and len({*used.values()}) == 1:
        head += next(iter(used.values()))
    else:
        rows = {
            row: re.sub(r"(\*?)</span>$", rf"{used[row]}\1</span>", cells)
            for row, cells in rows.items()
        }
    lines = [f"| {head} | {' | '.join(formats)} |", "|---|---|" + "---:|" * len(formats)]
    columns = []
    for fmt in formats:
        cells = []
        for row in rows:
            fps = gpu["fps"][row].get(fmt)
            if not fps:  # not measured
                cells.append(("---", "", ""))
                continue
            feel, reference = (*fps, *cpu["fps"].get(row, {}).get(fmt, []), 0)[:2]
            # no reference: it doesn't take this format
            ratio = feel / reference if reference else 0
            cells.append(
                (f"{feel:.0f}", f"/ {reference:.0f}" if reference else "/ ---", f"({ratio:.2f}x)")
            )
        a, b, c = (max(map(len, part)) for part in zip(*cells))
        columns.append([f"`{x:>{a}} {y:<{b}} {z:>{c}}`" for x, y, z in cells])
    lines += [f"| {' | '.join(row)} |" for row in zip(rows.values(), *columns)]
    return "\n".join(lines)


def short(name: str) -> str:
    """The name of a GPU or CPU as people say it."""
    return re.sub(
        r"^NVIDIA GeForce |^AMD |^Intel | Graphics| \(.*| CPU.*| \d+-Core.*| w/.*", "", name
    )


def pages() -> dict[Path, str]:
    """The text of docs/performance.md, of docs/vram.md, and of the README."""
    gpus = {p.stem: json.loads(p.read_text()) for p in (DOCS / "benchmarks").glob("*.json")}
    vram = gpus.pop("vram", {})
    cpus = {x["cpu"]: x for x in [gpus.pop(name) for name in [*gpus] if name.startswith("cpu-")]}

    def cpu_for(gpu: dict[str, Any]) -> dict[str, Any]:
        """The CPU of the machine the GPU was measured in, if it has been measured as well."""
        return cpus.get(gpu.get("cpu"), cpus[DEFAULT_CPU])

    def intro(gpu: dict[str, Any]) -> str:
        cpu = cpu_for(gpu)["cpu"]
        machine = (short(gpu["gpu"]), f"{cpu.split()[0]} {short(cpu)}")
        both = " and ".join(f"{'an' if re.match('[AEIO]|R[TX]', x) else 'a'} {x}" for x in machine)
        return f"FPS measured at 1080p on {both} (vsfeel / reference).\n"

    rows = names()
    hover = "Hover over a name for its settings."
    on_cpu = "vs-jetpack and references marked * run on the CPU, except `based_aa`'s NNEDI3"
    page = ["---\nhide:\n  - toc\n---\n\n# Performance\n"]  # the tables need the width
    speed = {
        gpu["gpu"]: sum(x.get("u16", [0])[0] for x in gpu["fps"].values()) for gpu in gpus.values()
    }
    for gpu in sorted(gpus.values(), key=lambda gpu: -speed[gpu["gpu"]]):
        page += [f'=== "{short(gpu["gpu"])}"\n', textwrap.indent(intro(gpu), "    ")]
        for title in rows:
            if not gpu["fps"].keys() & rows[title].keys():  # nothing measured
                continue
            formats = B.FORMAT_TYPES if title == "Filters" else C.FORMATS
            text = f"**{title}**\n\n{table(title, rows[title], gpu, cpu_for(gpu), formats)}\n"
            page.append(textwrap.indent(text, "    "))
    page.append(f"{hover} {on_cpu} and `Grainer.PLACEBO`. {RADEON}\n")

    gpu = gpus[README_GPU]
    own = [
        intro(gpu),
        f"{hover} See the [Performance page](performance.md) for f16 and more GPUs.\n",
    ]
    for row in NOT_IN_README:
        gpu["fps"].pop(row, None)
    # GitHub's page is narrower: without f16, and a cell never wraps.
    for title in rows:
        text = table(title, rows[title], gpu, cpu_for(gpu), C.FORMATS)
        text = re.sub(CELL, lambda m: m[0].replace(" ", "\N{NO-BREAK SPACE}"), text)
        own.append(f"#### {title}\n\n{text}\n")
    own.append(f"{on_cpu}.\n")
    text = re.sub(r"\]\(([\w/]+)\.md", rf"]({DOCS_URL}\1/", "\n".join(own))
    cells = {row: x.split(" | ")[0] for table in rows.values() for row, x in table.items()}
    cells["Grainer"] = cells["Grainer, gauss"].replace(", gauss", "", 1)
    for row, call in VRAM_ROWS.items():
        cells[row] = link(row, call).replace("/eedi3h.md", "/eedi3.md")
    # Two halves side by side, the first in the left one.
    vram = sorted(vram.items(), key=lambda x: x[0].lower())
    vram = [f"{cells[row]} | {hd:.1f} GB | {uhd:.1f} GB" for row, (hd, uhd) in vram]
    half = (len(vram) + 1) // 2
    lines = ["| Filter | 1080p | 2160p " * 2 + "|", "|---|---:|---:" * 2 + "|"]
    for left, right in zip_longest(vram[:half], vram[half:], fillvalue=" |  | "):
        lines.append(f"| {left} | {right} |")
    before, rest = README.read_text().split("## Performance\n\n")
    after = rest[rest.index("## License") :]
    return {
        # Only the first table, the text around it is written by hand.
        DOCS / "vram.md": re.sub(
            r"(^\|.*\n)+", "\n".join(lines) + "\n", VRAM.read_text(), count=1, flags=re.MULTILINE
        ),
        # In backticks, the docs would lose the spaces a cell starts with.
        DOCS / "performance.md": re.sub(CELL, r"<code>\1</code>", "\n".join(page)),
        README: f"{before}## Performance\n\n{text}\n{after}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "gpu", nargs="?", help="measure this GPU for that file, or `cpu`, or `vram`"
    )
    parser.add_argument("--rows", nargs="+", default=[], metavar="NAME", help="only these rows")
    ns = parser.parse_args()
    known = {row for rows in names().values() for row in rows} | set(VRAM_ROWS)
    if unknown := set(ns.rows) - known:
        sys.exit(f"no such row: {', '.join(sorted(unknown))}")
    try:
        if ns.gpu == "vram":
            measure_vram(ns.rows)
        elif ns.gpu:
            measure(ns.gpu, ns.rows)
    finally:
        for path, text in pages().items():
            path.write_text(text)


if __name__ == "__main__":
    main()
