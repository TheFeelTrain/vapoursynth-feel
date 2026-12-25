#!/usr/bin/env uv run
"""Write docs/benchmarks.md from the results of all systems in docs/benchmarks/.

To add a system, run this in the repository's root with nothing else running. All results are
from the same clip, others don't compare:

    curl -fLO https://thefeeltra.in/clip.mkv
    uv run tools/benchmark.py --readme --json docs/benchmarks/rx-7900-xtx.json --driver "Mesa 26.3"
    uv run tools/benchmark_chains.py --json docs/benchmarks/rx-7900-xtx.json
    uv run tools/benchmark_page.py

--filter and --chain measure single rows again.
"""

import argparse
import contextlib
import io
import json
import re
import textwrap

import benchmark as B
import benchmark_chains as C

DOCS = B.REPO_ROOT / "docs"
INTRO = """\
# Benchmarks

Frames per second at 1080p. The number in brackets is how many times as fast vsfeel is as the \
reference on the same system. vszip and nss_vk run on the GPU, the references with a * on the CPU. \
vs-jetpack runs on the CPU too, except for the NNEDI3 in `based_aa`.

Frames stay where each version works: in video memory on the GPU, in RAM on the CPU. In a script \
that otherwise runs on the CPU, no filter can be faster than copying every frame to the GPU and \
back, which is the last column of this table.

| GPU | Driver | CPU | Copy, fps |
|---|---|---|---:|"""
NOTE = """
Where the brackets are missing, there is no fair comparison: the reference doesn't take the format, \
or it runs on the CPU and the system could use less than 80% of its threads.

The fastest filters often wait for the CPU that feeds the GPU. That's why Repair is no faster on \
the RTX 5090 than on the RTX 5070, and why the RTX 3060's highest numbers are too low."""
END = """
Output of `tools/benchmark.py --readme` and `tools/benchmark_chains.py` with the first 100 frames \
of [this clip](https://thefeeltra.in/clip.mkv) in a loop, 16 frames in flight (Repair 8, \
DebandDetailMask 24). Bilateral runs with `fast=1`, the counterpart of vszip's.

vs-jetpack can also run EEDI3 on the GPU, with `backend=EEDI3.Backend.VULKAN`. On the RTX 5070 Ti, \
that makes `based_aa` 1.9 times as fast with 16-bit integer clips and 1.4 times with 32-bit float. \
BasedAA is still 16 and 20 times as fast as that.

The Radeon 8060S's numbers come from one pass on a shared machine. On the RTX 5070 Ti, AWarpSharp \
gets about 6% slower after a few seconds. The numbers here are from the first seconds. DehaloAlpha, \
BM3D, and DFTTest stay within 3% of them over 30 seconds.
"""


def tables(ns: argparse.Namespace, title: str, fps: dict) -> str:
    """The README's table ``title`` from ``fps``, with links that work inside the docs."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        if title == "Filters":
            B.print_filter_table(ns, fps, "")
        else:
            C.print_table(C.TABLES[title], fps, "")
    return re.sub(re.escape(B.DOCS_URL) + r"(\w+/\w+)/", r"\1.md", out.getvalue()).strip()


def cell(fps: float, reference: float) -> str:
    ratio = fps / reference if reference else 0
    return (f"{fps:,.0f}" if fps else "---") + (
        f" ({ratio:.{1 if ratio >= 10 else 2}f}x)" if ratio else ""
    )


def main() -> None:
    ns = B.parse_args()
    kinds = {"Filters": [B.FILTERS[name].title for name in B.README_ROWS]}
    kinds |= {title: [C._name(row.vsfeel) for row in rows] for title, rows in C.TABLES.items()}
    systems = [json.loads(path.read_text()) for path in (DOCS / "benchmarks").glob("*.json")]
    on_cpu = {B.FILTERS[name].title for name, ref in B.README_ROWS.items() if ref in B.ON_CPU}
    on_cpu |= {row for title in C.TABLES for row in kinds[title]}
    for data in systems:  # rows that weren't measured show ---
        data["fps"] = {row: data["fps"].get(row, {}) for rows in kinds.values() for row in rows}
        if data["threads"][0] < 0.8 * data["threads"][1]:  # no fair reference with part of a CPU
            for row in on_cpu:
                data["fps"][row] = {fmt: [x[0], 0] for fmt, x in data["fps"][row].items()}
    systems.sort(
        key=lambda data: -sum(row["u16"][0] for row in data["fps"].values() if "u16" in row)
    )
    cards = [re.sub(r"^NVIDIA GeForce |^AMD | Graphics| \(.*", "", data["gpu"]) for data in systems]
    page, tabs = [INTRO], ["\n## By card"]
    for card, data in zip(cards, systems):
        page.append(f"| {card} | {data['driver']} | {B.cpu_name(data)} | {data['copy']:,.0f} |")
        tabs.append(f'\n=== "{card}"')
        for title in kinds:
            table = textwrap.indent(tables(ns, title, data["fps"]), "    ")
            tabs.append(f"\n    **{title}**\n\n{table}")
    page.append(NOTE)
    for title, rows in kinds.items():
        page.append(f"\n## {title}\n\n16-bit integer clips.\n\n| | {' | '.join(cards)} |")
        page.append("|---|" + "---:|" * len(cards))
        names = [x.split(" | ")[0] for x in tables(ns, title, systems[0]["fps"]).splitlines()[2:]]
        for name, row in zip(names, rows):
            cells = [cell(*data["fps"][row].get("u16", (0, 0))) for data in systems]
            page.append(" | ".join([name, *cells]) + " |")
    (DOCS / "benchmarks.md").write_text("\n".join([*page, *tabs, END]))


if __name__ == "__main__":
    main()
