#!/usr/bin/env bash
#
# Run the test files that cover the current working-tree changes.
#
# This is the iteration loop, not the completion gate: it maps changed sources
# and tests to their filter's unit tests, so a one-line edit does not pay for
# the whole suite. Run tools/test.sh --all once before hand-off.
#
# The mapping is deliberately conservative. A change to shared plumbing
# (src/core/, tests/conftest.py, CMakeLists.txt, the environment or build files)
# has no narrow test set, so it runs the full gate. A filter's directory maps
# to its own test file, so the same edit is cheap either way.
# An unrecognised path does the same rather than silently testing nothing.
#
# Usage: tools/test_changed.sh [--list] [--path PATH ...] [--all]
#        tools/test_changed.sh --list             show the selection
#        tools/test_changed.sh --path src/filters/bm3d/bm3d.cpp --list
#        tools/test_changed.sh --all              bypass the map, run the gate
#
# By default the changes are `git diff` plus staged and untracked files.
#
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd -- "$script_dir/.." && pwd)

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

list_only=0
force_all=0
paths=()
while [ "$#" -gt 0 ]; do
    case $1 in
        --list) list_only=1 ;;
        --all) force_all=1 ;;
        --path)
            shift
            if [ "$#" -eq 0 ]; then
                printf 'test_changed.sh: --path needs a path\n' >&2
                exit 2
            fi
            paths+=("$1")
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'test_changed.sh: unknown argument %s (see --help)\n' "$1" >&2
            exit 2
            ;;
    esac
    shift
done

if [ "$force_all" -eq 1 ]; then
    if [ "$list_only" -eq 1 ]; then
        printf 'tools/test.sh --all\n'
        exit 0
    fi
    exec "$script_dir/test.sh" --all
fi

cd -- "$root_dir"

if [ "${#paths[@]}" -eq 0 ]; then
    while IFS= read -r path; do
        paths+=("$path")
    done < <(
        {
            git diff --name-only
            git diff --cached --name-only
            git ls-files --others --exclude-standard
        } | sort -u
    )
fi

selected_file=$(mktemp)
trap 'rm -f "$selected_file"' EXIT

add_test() {
    if [ -f "$1" ]; then
        printf '%s\n' "$1" >> "$selected_file"
    fi
}

shared_reason=
unknown_reason=
add_shared() {
    shared_reason=${shared_reason:-$1}
}

for path in "${paths[@]}"; do
    case $path in
        .scratch/*|reports/*|notes/*|*.html)
            continue ;;
        tests/test_*.py)
            add_test "$path" ;;
        tests/conftest.py|tests/bigbuckbunny_360p_grain.mp4)
            add_shared "$path" ;;
        tests/harness.py)
            add_test tests/test_gaussblur.py
            add_test tests/test_repair.py
            add_test tests/test_retinex.py
            add_test tests/test_deband_mask.py
            add_test tests/test_deblock.py
            add_test tests/test_edging.py
            add_test tests/test_dering.py
            add_test tests/test_hysteresis.py
            add_test tests/test_awarp.py
            add_test tests/test_sharp.py
            add_test tests/test_unsharpen.py
            add_test tests/test_dehalo.py
            add_test tests/test_grainer.py
            add_test tests/test_basedaa.py ;;
        tests/composed_deband_mask.py)
            add_test tests/test_deband_mask.py ;;
        tests/bm3d_oracle.py)
            add_test tests/test_bm3d_matcher.py ;;
        src/core/config.h.in)
            add_test tests/test_build.py ;;
        src/core/resize.h)
            add_test tests/test_dehalo.py
            add_test tests/test_grainer.py ;;
        src/core/*)
            add_shared "$path" ;;
        src/filters/*)
            filter=${path#src/filters/}
            filter=${filter%%/*}
            case $filter in
                awarp)
                    add_test tests/test_awarp.py
                    add_test tests/test_edging.py ;;
                bm3d)
                    add_test tests/test_bm3d.py
                    add_test tests/test_bm3d_matcher.py ;;
                eedi3)
                    add_test tests/test_eedi3.py
                    add_test tests/test_eedi3aa.py
                    add_test tests/test_eedi3h.py
                    add_test tests/test_basedaa.py ;;
                bilateral|box|dering|nnedi3)
                    add_test "tests/test_${filter}.py"
                    add_test tests/test_basedaa.py ;;
                gaussblur)
                    add_test tests/test_gaussblur.py
                    add_test tests/test_unsharpen.py ;;
                retinex)
                    add_test tests/test_retinex.py
                    add_test tests/test_deband_mask.py ;;
                deband)
                    add_test tests/test_deband.py
                    add_test tests/test_grainer.py ;;
                hysteresis)
                    add_test tests/test_hysteresis.py
                    add_test tests/test_dering.py ;;
                mvtools)
                    add_test tests/test_motion_search.py
                    add_test tests/test_degrain.py
                    add_test tests/test_feel_degrain.py ;;
                repair)
                    add_test tests/test_repair.py
                    add_test tests/test_edging.py
                    add_test tests/test_awarp.py
                    add_test tests/test_dering.py
                    add_test tests/test_sharp.py ;;
                edging)
                    add_test tests/test_edging.py
                    add_test tests/test_awarp.py ;;
                *)
                    add_test "tests/test_${filter}.py" ;;
            esac ;;
        src/*)
            add_shared "$path" ;;
        tools/*|hatch_build.py|.github/*|README.md|docs/performance.md|docs/vram.md|docs/benchmarks/*)
            add_test tests/test_build.py ;;
        pyproject.toml|uv.lock|.python-version|CMakeLists.txt)
            add_shared "$path" ;;
        tests/mv_reference.py)
            add_test tests/test_motion_search.py
            add_test tests/test_degrain.py ;;
        vsfeel/degrain.py)
            add_test tests/test_feel_degrain.py ;;
        vsfeel/vsaa.py)
            add_test tests/test_vsaa.py ;;
        vsfeel/backend.py|vsfeel/__init__.py)
            add_test tests/test_python_backend.py
            add_test tests/test_vsaa.py ;;
        vsfeel/*)
            add_test tests/test_python_backend.py ;;
        AGENTS.md|CHANGELOG.md|LICENSE|THIRD-PARTY-LICENSES|docs/*|zensical.toml)
            continue ;;
        .clang-format|.clang-tidy|.editorconfig|.gitignore|.gitattributes)
            continue ;;
        *)
            unknown_reason=${unknown_reason:-$path} ;;
    esac
done

if [ -n "$shared_reason" ] || [ -n "$unknown_reason" ]; then
    reason=${shared_reason:-$unknown_reason}
    if [ -n "$shared_reason" ]; then
        printf 'test_changed.sh: %s is shared plumbing; running the full gate\n' "$reason" >&2
    else
        printf 'test_changed.sh: no test mapping for %s; running the full gate\n' "$reason" >&2
    fi
    if [ "$list_only" -eq 1 ]; then
        printf 'tools/test.sh --all\n'
        exit 0
    fi
    exec "$script_dir/test.sh" --all
fi

sort -u "$selected_file" -o "$selected_file"
tests=()
while IFS= read -r test; do
    tests+=("$test")
done < "$selected_file"

if [ "${#tests[@]}" -eq 0 ]; then
    printf 'test_changed.sh: no test-relevant changes\n' >&2
    exit 0
fi

if [ "$list_only" -eq 1 ]; then
    printf '%s\n' "${tests[@]}"
    exit 0
fi

printf 'test_changed.sh: %d changed path(s) -> %d test file(s)\n' \
    "${#paths[@]}" "${#tests[@]}" >&2
printf '  %s\n' "${tests[@]}" >&2
exec "$script_dir/test.sh" "${tests[@]}"
