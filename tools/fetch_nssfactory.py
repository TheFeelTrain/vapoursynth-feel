#!/usr/bin/env python3
"""Fetch the pinned nssfactory r4 binaries into a wheel staging tree.

nssfactory ships no Python wheels, only GitHub release archives holding one
plugin library each. `uv sync` can only install Python distributions, so
tools/nssfactory/ repackages these downloads as a wheel; this script is the
download half of that, shared with tools/vast_setup.sh (which installs into a
venv that has no uv lock of its own).

    uv run python tools/fetch_nssfactory.py <staging-dir>   # wheels: <dir>/vapoursynth/plugins/
    uv run python tools/fetch_nssfactory.py <plugin-dir> --flat
        # vast_setup: the .so/.dll land directly in the plugin directory

The r4 tag and the archive sha256s are pinned here: a checksum mismatch is a
hard failure, never a silent substitution. Archives are cached under
.scratch/nssfactory-r4/ so a repeat run needs no network.
"""

import argparse
import hashlib
import io
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

TAG = "r4"
BASE = f"https://github.com/AmusementClub/vapoursynth-nssfactory/releases/download/{TAG}"
CACHE = Path(__file__).resolve().parent.parent / ".scratch" / f"nssfactory-{TAG}"

# kind -> {(os, arch): (archive filename, sha256, library filename)}
# Windows ships .zip, Linux .tar.gz; the library is libnss_<kind>.so/.dll.
RELEASES = {
    "vk": {
        ("linux", "x86_64"): (
            f"nssfactory-{TAG}-linux-x86_64-vk.tar.gz",
            "4cebee2bb9a277ed8e69abda98c3aaf954d585eaf73a42a3b6c71ad3d807cf43",
            "libnss_vk.so",
        ),
        ("windows", "x86_64"): (
            f"nssfactory-{TAG}-windows-x86_64-vk.zip",
            "6c59c72e21ab1e68eaf3a49ea2a0bcaa771c928eafdac7c23fe5353cddc58b2b",
            "nss_vk.dll",
        ),
    },
    "cuda": {
        ("linux", "x86_64"): (
            f"nssfactory-{TAG}-linux-x86_64-cuda.tar.gz",
            "f3565458da9cf44e80b4658a2692e0d16e30f96050b8ebd6594e8b9e38a6a1e3",
            "libnss_cuda.so",
        ),
        ("windows", "x86_64"): (
            f"nssfactory-{TAG}-windows-x86_64-cuda.zip",
            "9860521f6a971ce8636e2157b43f24c42b1d4fb79ed2493b6c5cefd5ed9b9b9b",
            "nss_cuda.dll",
        ),
    },
}


def host_key():
    import platform

    os_name = {"linux": "linux", "win32": "windows"}.get(sys.platform)
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    if os_name is None or arch != "x86_64":
        raise SystemExit(f"nssfactory {TAG} ships no build for {sys.platform}/{arch}")
    return (os_name, arch)


def download(archive, sha256):
    """Return the cached archive bytes, downloading and verifying on a miss."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / archive
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path.read_bytes()
    url = f"{BASE}/{archive}"
    print(f"fetching {url}")
    with urllib.request.urlopen(url) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{archive}: sha256 {digest} != pinned {sha256}; refusing to use it")
    path.write_bytes(data)
    return data


def extract_library(data, archive, library):
    """Pull the single plugin library out of a .tar.gz or .zip release archive."""
    wanted = library

    def base(name):
        return name.rsplit("/", 1)[-1]

    if archive.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                if base(name) == wanted:
                    return zf.read(name)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and base(member.name) == wanted:
                    return tf.extractfile(member).read()
    raise SystemExit(f"{archive} did not contain {library}")


def fetch_all(dest):
    """Install both r4 libraries into dest (created if needed)."""
    key = host_key()
    dest.mkdir(parents=True, exist_ok=True)
    for kind in ("vk", "cuda"):
        archive, sha256, library = RELEASES[kind][key]
        data = download(archive, sha256)
        blob = extract_library(data, archive, library)
        (dest / library).write_bytes(blob)
        print(f"installed {library} ({len(blob)} bytes) -> {dest}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dest", type=Path, help="directory to install the libraries into")
    ap.add_argument(
        "--flat",
        action="store_true",
        help="dest is the plugin directory itself (vast_setup); otherwise dest is a "
        "wheel staging tree and libraries go under vapoursynth/plugins/",
    )
    args = ap.parse_args()
    dest = args.dest if args.flat else args.dest / "vapoursynth" / "plugins"
    return fetch_all(dest)


if __name__ == "__main__":
    sys.exit(main())
