#!/usr/bin/env bash
#
# Build the plugin library (libvsfeel.so / .dylib / vsfeel.dll), install it into
# VapourSynth's plugin directory, and prove the installed copy is byte-identical
# to the build. Use this instead of copying by hand: a failed compile used to be
# indistinguishable from a successful one, and the notes record a phantom bug
# traced to a stale .spv shipped that way.
#
# Run `uv sync` first: the plugin is built against the project venv's VapourSynth
# headers and installed into that venv's plugin directory.
#
# Usage: tools/install.sh [-b BUILD_DIR] [-p PLUGIN_DIR] [-c BUILD_TYPE]
#
# VSFEEL_AVX2=ON/OFF forces the AVX2 host-code flag; otherwise it follows the
# host CPU (OFF where the CPU has no AVX2, so the binary cannot die with
# SIGILL on hosts like some Vast.ai boxes).
#
set -euo pipefail

die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd -- "$script_dir/.." && pwd)
# shellcheck source=tools/venv.sh
. "$script_dir/venv.sh"

build_dir=${VSFEEL_BUILD_DIR:-$root_dir/build}
plugin_dir=${VSFEEL_PLUGIN_DIR:-}
build_type=Release

# The CMake default is AVX2 on x86-64, but a binary built with -mavx2 crashes
# with "Illegal instruction" on a host CPU without it. The build runs on the
# host it will run on, so probe the host CPU once here. An explicit
# VSFEEL_AVX2=ON/OFF always wins over the probe.
host_has_avx2() {
    case "$(uname -s)" in
        Linux)
            [[ -f /proc/cpuinfo ]] && grep -qwi avx2 /proc/cpuinfo 2>/dev/null
            ;;
        Darwin)
            local feats leaf7
            feats=$(sysctl -n machdep.cpu.features 2>/dev/null || true)
            leaf7=$(sysctl -n machdep.cpu.leaf7_features 2>/dev/null || true)
            case "$feats $leaf7" in
                *[Aa][Vv][Xx]2*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        *) return 0 ;; # assume present elsewhere (previous behavior)
    esac
}

avx2_opt=()
if [[ -n ${VSFEEL_AVX2:-} ]]; then
    case "$VSFEEL_AVX2" in
        [Oo][Nn]|1) avx2_opt=(-DVSFEEL_AVX2=ON) ;;
        [Oo][Ff][Ff]|0) avx2_opt=(-DVSFEEL_AVX2=OFF) ;;
        *) die "VSFEEL_AVX2 must be ON or OFF, got '$VSFEEL_AVX2'" ;;
    esac
elif ! host_has_avx2; then
    printf 'install.sh: host CPU has no AVX2; configuring with -DVSFEEL_AVX2=OFF (override with VSFEEL_AVX2=ON)\n' >&2
    avx2_opt=(-DVSFEEL_AVX2=OFF)
fi

# The uv venv (`uv sync`) supplies the VapourSynth the plugin is built against
# and installed into: its headers pin the API level, and get_plugin_dir() is the
# venv's own plugin directory, so a build never lands in the system tree or
# links against a different VapourSynth release. VSFEEL_PYTHON overrides it.
py=${VSFEEL_PYTHON:-}
if [[ -z $py ]]; then
    if ! py=$(vsfeel_venv_python "$root_dir"); then
        if ! py=$(vsfeel_system_python); then
            die "no Python interpreter found (run \`uv sync\` first)"
        fi
        printf 'install.sh: no .venv; falling back to %s (run `uv sync` first)\n' \
            "$py" >&2
    fi
fi

usage() {
    cat <<EOF
usage: tools/install.sh [-b DIR] [-p DIR] [-c TYPE]
  -b DIR   build directory (default: $build_dir; env VSFEEL_BUILD_DIR)
  -p DIR   VapourSynth plugin root (default: autodetected; env VSFEEL_PLUGIN_DIR)
  -c TYPE  CMake build type (default: $build_type)
  interpreter: $py (env VSFEEL_PYTHON; default: the project .venv)
EOF
}

while getopts ':b:p:c:h' opt; do
    case $opt in
        b) build_dir=$OPTARG ;;
        p) plugin_dir=$OPTARG ;;
        c) build_type=$OPTARG ;;
        h) usage; exit 0 ;;
        :) die "option -$OPTARG needs an argument" ;;
        \?) die "unknown option -$OPTARG (try -h)" ;;
    esac
done

# Ask the module that will actually load the plugin where its plugins live, so a
# venv or a differently-versioned Python cannot install into the wrong tree.
if [[ -z $plugin_dir ]]; then
    plugin_dir=$("$py" -c 'import vapoursynth as vs; print(vs.get_plugin_dir())') \
        || die "cannot import vapoursynth from $py; pass -p DIR or set VSFEEL_PLUGIN_DIR"
fi
[[ -n $plugin_dir ]] || die "autodetected an empty plugin directory"

# The same interpreter's headers, passed explicitly so CMake cannot pick up a
# distribution pkg-config file instead (see the VS_INCLUDE_DIR branch there).
vs_include=$("$py" -c 'import os, vapoursynth as vs; print(os.path.join(os.path.dirname(vs.__file__), "include"))') \
    || die "cannot locate VapourSynth headers from $py"
[[ -f $vs_include/VapourSynth4.h ]] || die "no VapourSynth4.h under $vs_include"

# CMake spells the library per platform (libvsfeel.so / libvsfeel.dylib /
# vsfeel.dll); the manifest names it without an extension, so only the file
# names differ here.
case "$(uname -s)" in
    Darwin) lib_name=libvsfeel.dylib ;;
    MINGW*|MSYS*|CYGWIN*) lib_name=vsfeel.dll ;;
    *)      lib_name=libvsfeel.so ;;
esac

# Multi-config generators (Visual Studio) put the DLL in a per-config subdir;
# single-config generators put it at the build root. Prefer the per-config path
# when it exists: with a stale root Release library, a `-c Debug` build must
# install the Debug output, never the old Release one.
if [[ -f $build_dir/$build_type/$lib_name ]]; then
    build_lib=$build_dir/$build_type/$lib_name
else
    build_lib=$build_dir/$lib_name
fi
install_subdir=$plugin_dir/vsfeel
install_lib=$install_subdir/$lib_name

hash_file() {
    [[ -f $1 ]] || die "expected a file at $1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$1" | cut -d' ' -f1
    else
        shasum -a 256 -- "$1" | cut -d' ' -f1
    fi
}

echo "==> configure $root_dir in $build_dir ($build_type)"
# CMAKE_EXPORT_COMPILE_COMMANDS stays on: tools/lint.sh's tidy/cppcheck gates
# read build/compile_commands.json, and this script is the documented remedy
# when it is missing. Python3_EXECUTABLE and VS_INCLUDE_DIR pin the build to the
# venv interpreter and its VapourSynth headers rather than whatever CMake and
# pkg-config find on PATH.
cmake -S "$root_dir" -B "$build_dir" -D "CMAKE_BUILD_TYPE=$build_type" \
    -D CMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -D "Python3_EXECUTABLE=$py" \
    -D "VS_INCLUDE_DIR=$vs_include" \
    "${avx2_opt[@]}"

echo "==> build"
cmake --build "$build_dir" --config "$build_type"

[[ -f $build_lib ]] || die "build produced no $build_lib"

build_hash=$(hash_file "$build_lib")

mkdir -p "$install_subdir"

# Copy to a unique temp file, verify it, then rename over the target. An
# interrupt or a bad copy leaves the previous file in place instead of a
# truncated one, and the rename is atomic.
tmp_file=
cleanup() {
    if [[ -n $tmp_file && -e $tmp_file ]]; then
        rm -f -- "$tmp_file"
    fi
}
trap cleanup EXIT

install_file() {
    local src=$1 dst=$2 label=$3
    local src_hash dst_hash
    src_hash=$(hash_file "$src")
    if [[ -f $dst ]] && [[ $(hash_file "$dst") == "$src_hash" ]]; then
        echo "==> install: $label already up to date, copy skipped"
        return
    fi
    tmp_file=$(mktemp "$(dirname -- "$dst")/.vsfeel-install.XXXXXX") \
        || die "cannot create a temporary file next to $dst"
    cp -f -- "$src" "$tmp_file"
    dst_hash=$(hash_file "$tmp_file")
    if [[ $src_hash != "$dst_hash" ]]; then
        die "$label copy does not match its source; left $dst untouched"
    fi
    # Flush before the rename so a crash cannot leave the new name pointing at
    # unwritten data.
    sync
    mv -f -- "$tmp_file" "$dst"
    tmp_file=
    printf '==> install: copied %s -> %s\n' "$src" "$dst"
}

install_file "$build_lib" "$install_lib" "plugin library"

manifest_src=$build_dir/vk/manifest.vs
manifest_dst=$install_subdir/manifest.vs
[[ -f $manifest_src ]] || die "build produced no $manifest_src"
install_file "$manifest_src" "$manifest_dst" "manifest"

install_hash=$(hash_file "$install_lib")

printf 'build     sha256 %s  %s\n' "$build_hash" "$build_lib"
printf 'installed sha256 %s  %s\n' "$install_hash" "$install_lib"

if [[ $build_hash != "$install_hash" ]]; then
    die "installed copy does not match the build; the plugin directory is stale"
fi
echo "==> ok: installed plugin matches the build"
