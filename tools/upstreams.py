#!/usr/bin/env python3
"""Track which upstream version every filter was ported from, and what changed there since.

upstreams.toml has the facts, its header explains the fields. Projects are named after their
entry in the CATALOGUE of tools/reference_sync.py.

    uv run python tools/upstreams.py            # write docs/upstreams.md from upstreams.toml
    uv run python tools/upstreams.py --changes  # look for upstream changes (network traffic)
    uv run python tools/upstreams.py --changes vs-jetpack vszip

`--changes` prints Markdown. It lists the commits after `reviewed` that touch a port's files, and
the known differences that an upstream release has by now, except those with `keep = true`. It
prints nothing if there are none. A workflow runs it every week and keeps the result in an issue.
Work through a commit like this:

  * no effect on the filter: move `reviewed` past it;
  * the filter should do the same, now or after the next release: add it to `differences`, and
    move `reviewed`. With `keep = true` if it stays different on purpose;
  * ported: move `ported` and `reviewed`, and remove it from `differences`.
"""

import argparse
import re
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import reference_sync

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "upstreams.toml"
PAGE = ROOT / "docs" / "upstreams.md"
NOT_PORTED = {"Backend"}
PROJECTS = {entry.name: entry for entry in reference_sync.CATALOGUE}


def ports():
    return tomllib.loads(DATA.read_text(encoding="utf-8"))["port"]


def documented():
    """The page of every filter and function, from the lists in docs/index.md."""
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    return dict(re.findall(r"\[(\w+)\]\(((?:filters|functions)/\w+\.md)\)", index))


def commit_link(project, commit):
    return f"[`{commit[:7]}`]({PROJECTS[project].url}/commit/{commit})"


def page():
    """docs/upstreams.md: the text around the two tables is written by hand."""
    links = documented()
    rows, changes = [], []
    for port in ports():
        name = port["project"]
        url = PROJECTS[name].url
        project = f"[{url.split('/')[-1]}]({url})"
        ported = commit_link(name, port["ported"]) + "*" * (port["source"] != "recorded")
        for x in port["filters"]:
            rows.append(f"| [{x}]({links[x]}) | {project} | {port.get('release', '')} | {ported} |")
        filters = ", ".join(f"[{x}]({links[x]})" for x in port["filters"])
        for change in port.get("differences", []):
            commit = commit_link(name, change["commit"])
            cells = [filters, f"{project} {commit}", change.get("release", ""), change["text"]]
            changes.append(f"| {' | '.join(cells)} |")
    tables = iter(
        "\n".join([head, "|" + "---|" * (head.count("|") - 1), *sorted(lines, key=str.lower)])
        for head, lines in (
            ("| Filter | Upstream | Release | Ported from |", rows),
            ("| Filter | Upstream change | Release | Difference |", changes),
        )
    )
    text = PAGE.read_text(encoding="utf-8")
    return re.sub(r"(^\|.*\n)+", lambda _: next(tables) + "\n", text, flags=re.MULTILINE)


def git(path, *args):
    """Like reference_sync.git, but a failure ends the run: no result must not look like none."""
    code, out = reference_sync.git(path, *args)
    if code:
        raise RuntimeError(f"{path.name}: git {' '.join(args)}\n{out}")
    return out


def release(path, commit):
    """The first release that has the commit, or None."""
    tags = git(path, "tag", "--contains", commit, "--sort=creatordate").splitlines()
    return tags[0] if tags else None


def changes(name, folder):
    """The Markdown for one project."""
    path = Path(folder) / name
    entry = PROJECTS[name]
    code, out = reference_sync.run(
        ["git", "clone", "--quiet", "--bare", "--filter=blob:none", entry.url, str(path)]
    )
    if code:
        raise RuntimeError(f"{name}: {out}")
    lines = []
    for port in ports():
        if port["project"] != name:
            continue
        found = []
        tip = entry.branch
        git(path, "merge-base", "--is-ancestor", port["reviewed"], tip)
        for file in port["files"]:
            if not git(path, "ls-tree", "--name-only", tip, "--", file):
                found.append(f"`{file}` is no longer there, `files` has to name the new one")
        # --show-pulls: without it, a merge that brings back an older version is left out.
        new = ["--show-pulls", f"{port['reviewed']}..{tip}", "--", *port["files"]]
        log = git(path, "log", "--format=%H %cs %s", *new)
        for line in log.splitlines():
            commit, date, title = line.split(" ", 2)
            state = release(path, commit) or "not released yet"
            # In backticks, as a title can have @names or #numbers of the other project.
            title = title.replace("`", "'")
            found.append(f"{commit_link(name, commit)} {date} `{title}` ({state})")
        for change in port.get("differences", []):
            if not change.get("keep") and (tag := release(path, change["commit"])):
                found.append(
                    f"{commit_link(name, change['commit'])} is in {tag} now. {change['text']}"
                )
        if found:
            lines += [f"**{', '.join(port['filters'])}**", "", *(f"- {x}" for x in found), ""]
    return "\n".join([f"### [{name}]({entry.url})", "", *lines]) if lines else ""


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--changes", action="store_true", help="look for changes in the upstreams")
    ap.add_argument("projects", nargs="*", help="only these (names or aliases of reference_sync)")
    args = ap.parse_args()
    if not args.changes:
        PAGE.write_text(page(), encoding="utf-8")
        return 0
    picked = reference_sync.select(args.projects)
    if picked is None:
        return 2
    used = {port["project"] for port in ports()}
    names = [entry.name for entry in picked if entry.name in used]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(8) as pool:
        for text in pool.map(lambda name: changes(name, folder), names):
            if text:
                print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
