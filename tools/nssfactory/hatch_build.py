"""Stage the pinned nssfactory r4 binaries into the wheel.

nssfactory ships no wheels, only release archives with one plugin library
each, so the wheel payload is whatever tools/fetch_nssfactory.py downloads
for this host (sha256-pinned there). The libraries land flat in
vapoursynth/plugins/, which is how the current hand-installed nss_vk loads.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomHook(BuildHookInterface[Any]):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        project = Path(__file__).resolve().parent
        root = project.parent.parent
        staging = project / "vapoursynth" / "plugins"
        staging.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(root / "tools" / "fetch_nssfactory.py"), str(project)],
            check=True,
        )
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{'win_amd64' if sys.platform == 'win32' else 'linux_x86_64'}"
        build_data["dependencies"] = []
