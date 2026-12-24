import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# Linux (x86-64 and arm64), macOS (x86-64 and arm64) and Windows
# (x86-64 only). The host code needs a POSIX or Win32 process/cache API,
# x86-64 additionally gets AVX2, and the NNEDI3 weights are embedded with
# an RC resource on Windows and the assembler's .incbin everywhere else.
_SUPPORTED_PLATFORMS = {
    ("linux", "x86_64"),
    ("linux", "amd64"),
    ("linux", "aarch64"),
    ("darwin", "x86_64"),
    ("darwin", "arm64"),
    ("win32", "x86_64"),
    ("win32", "amd64"),
}

# Per-platform plugin library filename and the extension CMake installs.
_LIBRARY_NAMES = {
    "win32": ("vsfeel.dll", ".dll"),
    "darwin": ("libvsfeel.dylib", ".dylib"),
}
_LIBRARY_NAMES_DEFAULT = ("libvsfeel.so", ".so")


def plugin_library_name(platform_name: str | None = None) -> str:
    """Plugin library filename CMake produces for ``platform_name``."""
    platform_name = sys.platform if platform_name is None else platform_name
    return _LIBRARY_NAMES.get(platform_name, _LIBRARY_NAMES_DEFAULT)[0]


def platform_tag() -> str:
    """Wheel platform tag for the library this build produces.

    macOS is derived from MACOSX_DEPLOYMENT_TARGET, which is what the compiler is
    given too, rather than from sysconfig or packaging: both report the
    *interpreter's* own build target, which can be newer than what this build
    targets, and a wheel claiming a newer floor than its binary needs only fails
    on the user's machine. Without the variable the running macOS version is used.
    """
    if sys.platform == "darwin":
        target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or platform.mac_ver()[0]
        # Only the first two components: the tag spells 26.0.1 as macosx_26_0.
        major, minor = (target.split(".") + ["0"])[:2]
        return f"macosx_{major}_{minor or 0}_{platform.machine()}"
    # linux_x86_64 / linux_aarch64 / win_amd64; CI retags the Linux one to
    # manylinux with auditwheel.
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def find_staged_library(staged: Path, platform_name: str | None = None) -> Path:
    """The plugin library CMake installed into ``staged`` for this platform.

    Derived from the platform rather than picked as the first ``.so``, ``.dylib``
    or ``.dll`` under ``install/``: a stale or foreign-platform file must fail the
    build instead of being silently staged into the wheel.
    """
    platform_name = sys.platform if platform_name is None else platform_name
    suffix = _LIBRARY_NAMES.get(platform_name, _LIBRARY_NAMES_DEFAULT)[1]
    want = staged / plugin_library_name(platform_name)
    libs = sorted(p for p in staged.glob(f"*{suffix}") if p.is_file())
    if libs != [want]:
        raise RuntimeError(
            f"expected exactly {want.name} in {staged}/, got "
            f"{[p.name for p in libs] or 'nothing'} — CMake install did not "
            f"produce this platform's ({platform_name}) plugin library."
        )
    return want


def find_tool(name: str) -> str:
    """Locate a build tool, preferring PATH.

    cmake is a declared build requirement, but pip does not guarantee the build
    environment's scripts directory is on PATH, so fall back to the interpreter's
    own scripts directory (which is that environment when isolated).
    """
    found = shutil.which(name)
    if found is not None:
        return found
    suffix = ".exe" if sys.platform == "win32" else ""
    candidate = Path(sysconfig.get_path("scripts")) / f"{name}{suffix}"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError(f"{name} not found on PATH or in {candidate.parent}")


def vapoursynth_include_dir() -> str | None:
    """VapourSynth headers as seen by the interpreter running this hook.

    vapoursynth is a build requirement, so this environment has the headers even
    though whichever interpreter CMake's FindPython3 picks may not.
    """
    spec = importlib.util.find_spec("vapoursynth")
    if spec is None or spec.origin is None:
        return None
    include = Path(spec.origin).parent / "include"
    return str(include) if (include / "VapourSynth4.h").is_file() else None


# Deliberately not parameterized: hatchling's BuildHookInterface gained a second
# generic parameter in 1.32, so any explicit subscript breaks one version or the
# other.
class CustomHook(BuildHookInterface):
    """Compile the plugin with CMake and stage it into the wheel's plugin dir."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if (sys.platform, platform.machine().lower()) not in _SUPPORTED_PLATFORMS:
            raise RuntimeError(
                "vapoursynth-feel builds only on Linux and macOS x86-64/arm64 "
                "and Windows x86-64 "
                f"(got {sys.platform}/{platform.machine()})."
            )

        # Root-relative: the wheel's include list is root-relative, so staging
        # must not depend on the process CWD.
        root = Path(self.root).resolve()
        self.target_dir = root / "vapoursynth/plugins/vsfeel"
        self.build_dir = root / "build/pack"  # scratch configure/build tree (gitignored)
        self.install_dir = root / "install"  # cmake --install staging prefix
        # install/ is gitignored and reused checkouts keep it around, so a stale
        # (possibly foreign-platform) library must not survive into this build.
        shutil.rmtree(self.install_dir, ignore_errors=True)
        # find_staged_library only validates install/, so a stale library left
        # in the wheel's include tree by an earlier failed build has to go too.
        shutil.rmtree(self.target_dir, ignore_errors=True)

        build_data["pure_python"] = False
        # A `py3-none-<platform>` wheel: the payload is a VapourSynth plugin, not
        # a CPython extension, so no python/abi tag is involved.
        build_data["tag"] = f"py3-none-{platform_tag()}"

        cmake = find_tool("cmake")
        cmake_args = [
            cmake,
            "-S",
            str(root),
            "-B",
            str(self.build_dir),
            "-D",
            "CMAKE_BUILD_TYPE=Release",
            # hatch-vcs is the single version source; embed the version it
            # resolved for this build instead of letting CMake guess one
            "-D",
            f"VSFEEL_VERSION={version}",
            # stage into install/<target_dir> instead of the live VapourSynth
            # plugin directory (which is an absolute path when vapoursynth is
            # importable, and cmake --install ignores --prefix for those).
            # Relative on purpose: an absolute DESTINATION would bypass the
            # --prefix under which finalize cleans up.
            "-D",
            f"VSFEEL_INSTALL_DIR={self.target_dir.relative_to(root)}",
            # The build environment's interpreter, so CMake does not have to
            # find one on PATH (it generates the SPIR-V header at build time).
            "-D",
            f"Python3_EXECUTABLE={sys.executable}",
            # The wheel tag (linux_x86_64/win_amd64/manylinux) cannot express
            # an AVX2 floor, so shipped binaries must run on any x86-64 CPU.
            # Local tools/install.sh builds keep the default (ON).
            "-D",
            "VSFEEL_AVX2=OFF",
        ]
        # Passed explicitly rather than left to CMake's env-var pickup: the
        # cached value in a reused build tree would otherwise win, and the tag
        # above and the binaries' LC_BUILD_VERSION have to agree.
        if sys.platform == "darwin" and os.environ.get("MACOSX_DEPLOYMENT_TARGET"):
            cmake_args += [
                "-D",
                f"CMAKE_OSX_DEPLOYMENT_TARGET={os.environ['MACOSX_DEPLOYMENT_TARGET']}",
            ]
        include_dir = vapoursynth_include_dir()
        if include_dir is not None:
            cmake_args += ["-D", f"VS_INCLUDE_DIR={include_dir}"]
        subprocess.run(cmake_args, check=True, cwd=root)
        # With a number: make takes a bare --parallel as no limit at all and starts
        # hundreds of shader compilers at once, more than a CI runner's memory holds.
        jobs = str(os.cpu_count() or 1)
        subprocess.run(
            [cmake, "--build", str(self.build_dir), "--config", "Release", "--parallel", jobs],
            check=True,
            cwd=root,
        )
        subprocess.run(
            [
                cmake,
                "--install",
                str(self.build_dir),
                "--config",
                "Release",  # multi-config generators (Visual Studio)
                "--prefix",
                str(self.install_dir),
            ],
            check=True,
            cwd=root,
        )

        # Copy exactly the library and manifest CMake just installed for this
        # platform. The library path is derived, not globbed over install/, so a
        # stale or foreign-platform file can never be staged.
        staged = self.install_dir / self.target_dir.relative_to(root)
        lib = find_staged_library(staged)
        manifest = staged / "manifest.vs"
        if not manifest.is_file():
            raise RuntimeError(f"CMake install produced no manifest.vs under {staged}/.")

        self.target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lib, self.target_dir)
        shutil.copy2(manifest, self.target_dir)

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        # The wheel is already assembled here; drop the staged tree (vapoursynth/…)
        # so the source checkout stays clean. parents[1] is "vapoursynth/"
        # (parents[0] is ".../plugins").
        shutil.rmtree(self.target_dir.parents[1], ignore_errors=True)
