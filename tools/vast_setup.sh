#!/usr/bin/env bash
#
# One-command provisioning for a fresh vast.ai GPU instance: Vulkan 1.4 SDK
# and loader, OpenCL user space, the uv venv, the benchmark clip, the VSScript
# registration, and the built/installed vsfeel plugin.
#
# Usage: tools/vast_setup.sh [--skip-build] [--skip-clip] [--force]
#
#   --skip-build   stop after the environment and the clip (no plugin build)
#   --skip-clip    leave clip.mkv alone
#   --force        reinstall the Vulkan loader and tool links even when a 1.4
#                  install is already detected
#
# Environment:
#   VULKAN_SDK_VERSION  SDK release (default: 1.4.363.1; "latest" is accepted
#                       only while the latest release is still 1.4.x)
#   VULKAN_SDK_DIR      SDK install root (default: /opt/vulkan-sdk)
#   CLIP_URL            benchmark clip URL (default: https://thefeeltra.in/clip.mkv)
#
# Ubuntu 24.04 ships a Vulkan 1.3 loader (libvulkan1 1.3.275), but VapourSynth
# R80's GPU API creates a Vulkan 1.4 instance, so the SDK's loader is installed
# into /usr/local/lib and ldconfig refreshed. The plugin itself links no Vulkan
# library: the core supplies the dispatch table (see AGENTS.md).
#
# OpenCL comes from the distro's ICD loader plus the vendor ICD the NVIDIA
# driver installs; this script installs the loader and headers and checks that
# clinfo sees a platform, but the driver's ICD is not something it can supply.
#
set -euo pipefail

die() { printf 'vast_setup.sh: %s\n' "$*" >&2; exit 1; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd -- "$script_dir/.." && pwd)
scratch_dir=$root_dir/.scratch

sdk_version=${VULKAN_SDK_VERSION:-1.4.363.1}
sdk_root=${VULKAN_SDK_DIR:-/opt/vulkan-sdk}
clip_url=${CLIP_URL:-https://thefeeltra.in/clip.mkv}

# nssfactory's nss_vk/nss_cuda are WNNM's benchmark oracles and ship only as
# GitHub release tarballs. Each archive holds one .so plus docs under a
# versioned directory, so the plugin directory keeps only the library.
NSSFACTORY_TAG=${NSSFACTORY_TAG:-r4}
NSSFACTORY_BASE=https://github.com/AmusementClub/vapoursynth-nssfactory/releases/download

skip_build=0
skip_clip=0
force=0

usage() {
    cat <<EOF
usage: tools/vast_setup.sh [--skip-build] [--skip-clip] [--force]

  --skip-build   stop after the environment and the clip (no plugin build)
  --skip-clip    leave clip.mkv alone
  --force        reinstall the Vulkan loader and tool links when a 1.4
                 install is already detected
  -h, --help     show this help
EOF
}

while (($#)); do
    case $1 in
        --skip-build) skip_build=1 ;;
        --skip-clip) skip_clip=1 ;;
        --force) force=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown argument: $1" ;;
    esac
    shift
done

# apt-get and the system loader/tool installs need root; sudo is only a
# convenience for images that log in as a user.
if [[ ${EUID:-$(id -u)} -eq 0 ]]; then
    as_root=()
else
    command -v sudo >/dev/null 2>&1 || die 'run as root (or install sudo)'
    as_root=(sudo)
fi
command -v apt-get >/dev/null 2>&1 || die 'this script targets Debian/Ubuntu (apt-get not found)'

case ":$PATH:" in
    *:/usr/local/bin:*) ;;
    *) PATH=/usr/local/bin:$PATH ;;
esac
export PATH
mkdir -p "$scratch_dir"

# --- sshd banner -----------------------------------------------------------
# vast.ai's image sets "Banner /etc/banner", so every SSH session (and every
# agent tool call) opens with the same welcome text. sshd re-reads the file per
# connection, so emptying it stops the noise without touching sshd_config.
if [[ -s /etc/banner ]]; then
    echo '==> silencing the sshd banner'
    "${as_root[@]}" cp -a /etc/banner /etc/banner.vast-disabled
    "${as_root[@]}" truncate -s 0 /etc/banner
fi

# --- distro packages -------------------------------------------------------
echo '==> system packages'
packages=(
    build-essential ca-certificates clinfo cmake curl git
    ocl-icd-libopencl1 ocl-icd-opencl-dev opencl-headers wget xz-utils
)
missing=()
for package in "${packages[@]}"; do
    dpkg -s "$package" >/dev/null 2>&1 || missing+=("$package")
done
if ((${#missing[@]})); then
    "${as_root[@]}" apt-get update
    "${as_root[@]}" env DEBIAN_FRONTEND=noninteractive \
        apt-get install -y --no-install-recommends "${missing[@]}"
else
    echo '    already installed'
fi

# --- OpenCL ----------------------------------------------------------------
echo '==> OpenCL'
clinfo_platforms=$(clinfo -l 2>/dev/null || true)
if [[ -n $clinfo_platforms ]]; then
    printf '%s\n' "$clinfo_platforms" | sed 's/^/    /'
else
    printf '    warning: clinfo sees no OpenCL platform; the NVIDIA driver normally installs\n' >&2
    printf '    /etc/OpenCL/vendors/nvidia.icd, so check the driver first\n' >&2
fi

# --- Vulkan 1.4 ------------------------------------------------------------
vulkan_version() {
    vulkaninfo --summary 2>/dev/null | sed -n 's/^Vulkan Instance Version: //p' | head -1 || true
}

version_ge() { # true when $1 >= $2
    [[ $(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1) == "$2" ]]
}

# Some images inject only the compute half of the NVIDIA driver (libcuda,
# OpenCL, NVML) and leave out the graphics libraries that register the Vulkan
# ICD. Extract the matching libnvidia-gl package instead of installing it: the
# injected driver files are read-only bind mounts, so dpkg cannot replace them.
ensure_nvidia_vulkan_icd() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    command -v dpkg-deb >/dev/null 2>&1 || return 0
    local driver_version major pkg tmp stage deb version base listing files file preferred
    local release_id rel src dst target
    local -a versions=()
    driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
        | head -n 1 | tr -d '[:space:]' || true)
    [[ -n $driver_version ]] || return 0
    major=${driver_version%%.*}
    pkg=libnvidia-gl-$major

    # The package must match the running kernel driver exactly: a newer
    # userspace build rejects the injected driver during ICD initialization.
    # apt's candidate has often moved ahead by the time an image is launched,
    # so collect every exact build in the apt lists, then fall back to Ubuntu's
    # archive pool for builds that have already been superseded.
    apt_versions() {
        {
            apt-cache madison "$pkg" 2>/dev/null \
                | awk -v prefix="$driver_version-" 'index($3, prefix) == 1 { print $3 }'
            apt-cache policy "$pkg" 2>/dev/null \
                | awk '/Candidate:/ { print $2; exit }' \
                | awk -v prefix="$driver_version-" 'index($0, prefix) == 1 { print }'
        } | sort -Vr
    }
    mapfile -t versions < <(apt_versions)
    if ((${#versions[@]} == 0)); then
        echo "    refreshing apt lists for $pkg $driver_version"
        "${as_root[@]}" apt-get update >/dev/null 2>&1 \
            || printf '    warning: apt-get update failed; trying the Ubuntu archive\n' >&2
        mapfile -t versions < <(apt_versions)
    fi

    tmp=$(mktemp -d "$scratch_dir/nvidia-gl.XXXXXX")
    deb=
    for version in "${versions[@]}"; do
        deb=
        rm -f "$tmp"/*.deb
        if (cd "$tmp" && apt-get download "$pkg=$version") >/dev/null 2>&1; then
            deb=$(find "$tmp" -maxdepth 1 -name "$pkg*.deb" -print | head -n 1)
            [[ -n $deb ]] && break
        fi
    done
    if [[ -z $deb || ! -s $deb ]]; then
        release_id=
        if [[ -r /etc/os-release ]]; then
            release_id=$(sed -n 's/^VERSION_ID="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' /etc/os-release | head -n 1)
        fi
        for base in http://archive.ubuntu.com/ubuntu https://archive.ubuntu.com/ubuntu \
            http://security.ubuntu.com/ubuntu https://security.ubuntu.com/ubuntu; do
            listing=$(curl -fsSL --retry 3 --retry-delay 2 --max-time 30 \
                "$base/pool/restricted/n/nvidia-graphics-drivers-$major/" 2>/dev/null) || continue
            files=$(printf '%s\n' "$listing" \
                | grep -oE "${pkg}_[^\"< ]+_amd64[.]deb" \
                | grep -F "_${driver_version}-" \
                | sort -u || true)
            [[ -n $files ]] || continue
            if [[ -n $release_id ]]; then
                preferred=$(printf '%s\n' "$files" \
                    | grep -F "_${driver_version}-0ubuntu0.${release_id}" || true)
                [[ -z $preferred ]] || files=$preferred
            fi
            file=$(printf '%s\n' "$files" | sort -V | tail -n 1)
            rel=pool/restricted/n/nvidia-graphics-drivers-$major/$file
            echo "    downloading $pkg $driver_version"
            deb=$tmp/$file
            if ! curl -fL --retry 3 --retry-delay 2 --progress-bar \
                -o "$deb" "https://archive.ubuntu.com/ubuntu/$rel" \
                && ! curl -fL --retry 3 --retry-delay 2 --progress-bar \
                -o "$deb" "https://security.ubuntu.com/ubuntu/$rel" \
                && ! curl -fL --retry 3 --retry-delay 2 --progress-bar \
                -o "$deb" "http://archive.ubuntu.com/ubuntu/$rel"; then
                deb=
            fi
            [[ -n $deb ]] && break
        done
    fi
    if [[ -z $deb || ! -s $deb ]]; then
        rm -rf "$tmp"
        printf '    warning: no %s package matches driver %s in apt or Ubuntu archive\n' \
            "$pkg" "$driver_version" >&2
        return 0
    fi
    version=$(dpkg-deb -f "$deb" Version 2>/dev/null || true)
    if [[ $version != "$driver_version"-* ]]; then
        printf '    warning: downloaded %s %s does not match driver %s\n' \
            "$pkg" "$version" "$driver_version" >&2
        rm -rf "$tmp"
        return 0
    fi
    stage=$tmp/stage
    mkdir -p "$stage"
    if ! dpkg-deb -x "$deb" "$stage"; then
        printf '    warning: could not unpack %s=%s\n' "$pkg" "$version" >&2
        rm -rf "$tmp"
        return 0
    fi
    if [[ ! -f $stage/usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
        printf '    warning: %s=%s has no GLVND EGL vendor manifest; the Vulkan ICD will not initialize\n' \
            "$pkg" "$version" >&2
    fi

    echo "    extracting $pkg $version (Vulkan ICD and GLVND libraries)"
    while IFS= read -r -d '' src; do
        rel=${src#"$stage"}
        dst=/$rel
        if [[ -L $src ]]; then
            target=$(readlink "$src")
            [[ -L $dst && $(readlink "$dst") == "$target" ]] && continue
            "${as_root[@]}" mkdir -p "$(dirname "$dst")"
            "${as_root[@]}" ln -sfn "$target" "$dst" 2>/dev/null ||
                printf '    warning: could not link %s\n' "$dst" >&2
        elif [[ -f $src ]]; then
            cmp -s "$src" "$dst" 2>/dev/null && continue
            "${as_root[@]}" mkdir -p "$(dirname "$dst")"
            "${as_root[@]}" install -m "$(stat -c %a "$src")" "$src" "$dst" 2>/dev/null ||
                printf '    warning: could not install %s\n' "$dst" >&2
        fi
    done < <(find "$stage" \( -type f -o -type l \) -print0)
    "${as_root[@]}" ldconfig
    rm -rf "$tmp"
}

need_vulkan=1
if ((!force)) && command -v glslc >/dev/null 2>&1 \
    && command -v vulkaninfo >/dev/null 2>&1; then
    current=$(vulkan_version)
    if version_ge "$current" 1.4.0 && glslc --help 2>&1 | grep -q 'vulkan1\.4'; then
        need_vulkan=0
    fi
fi

if ((need_vulkan)); then
    if [[ $sdk_version == latest ]]; then
        sdk_version=$(curl -fsSL --retry 3 https://vulkan.lunarg.com/sdk/latest/linux.txt | tr -d '[:space:]')
    fi
    [[ $sdk_version == 1.4.* ]] || die "vsfeel needs a 1.4.x Vulkan SDK, got '$sdk_version'"
    sdk_arch=$sdk_root/$sdk_version/x86_64

    echo "==> Vulkan $sdk_version SDK"
    tarball=$scratch_dir/vulkansdk-linux-x86_64-$sdk_version.tar.xz
    if [[ ! -x $sdk_arch/bin/glslc ]]; then
        mkdir -p "$scratch_dir" "$sdk_root"
        free_kb=$(df -Pk "$sdk_root" 2>/dev/null | awk 'NR == 2 { print $4 }' || true)
        if [[ -n $free_kb ]] && ((free_kb < 3 * 1024 * 1024)); then
            die "need at least 3 GiB free under $sdk_root for the Vulkan SDK"
        fi
        if [[ ! -s $tarball ]] || ! tar -tJf "$tarball" >/dev/null 2>&1; then
            url=https://sdk.lunarg.com/sdk/download/$sdk_version/linux/vulkansdk-linux-x86_64-$sdk_version.tar.xz
            echo "    downloading $url"
            curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$tarball.part" "$url"
            mv -f "$tarball.part" "$tarball"
        else
            echo "    using cached $tarball"
        fi
        echo "    extracting into $sdk_root"
        extract_dir=$(mktemp -d "$sdk_root/.extract.XXXXXX")
        tar -xJf "$tarball" -C "$extract_dir"
        rm -rf "${sdk_root:?}/$sdk_version"
        mv "$extract_dir/$sdk_version" "$sdk_root/$sdk_version"
        rmdir "$extract_dir"
    else
        echo "    SDK already extracted in $sdk_arch"
    fi

    loader=$(find "$sdk_arch/lib/VulkanLoader/lib" -maxdepth 1 -type f \
        -name 'libvulkan.so.1.*' -print 2>/dev/null | sort -V | tail -1 || true)
    [[ -n $loader ]] || die "no Vulkan loader under $sdk_arch"
    loader_name=$(basename "$loader")

    for tool in glslc glslangValidator spirv-as spirv-dis spirv-opt spirv-val vulkaninfo; do
        if [[ -x $sdk_arch/bin/$tool ]]; then
            ln -sfn "$sdk_arch/bin/$tool" "/usr/local/bin/$tool"
        fi
    done

    echo "    installing $loader_name into /usr/local/lib"
    install -D -m 755 "$loader" "/usr/local/lib/$loader_name"
    ln -sfn "$loader_name" /usr/local/lib/libvulkan.so.1
    ln -sfn libvulkan.so.1 /usr/local/lib/libvulkan.so
    printf '%s\n' /usr/local/lib > /etc/ld.so.conf.d/vsfeel-vulkan.conf
    ldconfig

    # The runtime loader takes the first ld.so.cache match, and ldconfig orders
    # the cache by ld.so.conf.d file order, so /usr/local/lib alone is not
    # enough: vast.ai's image ships a 00-nvcr-*.conf naming /usr/lib/x86_64-linux-gnu
    # ahead of libc.conf, and the distro 1.3 loader won from there with the SDK
    # loader installed. A versioned copy in the winning directory wins that
    # directory's own version sort, so the ordering stops mattering.
    cached_loader() {
        ldconfig -p | awk '$1 == "libvulkan.so.1" { print $NF; exit }'
    }
    cached=$(cached_loader)
    if [[ -n $cached && $cached != /usr/local/lib/libvulkan.so.1 ]]; then
        echo "    copying $loader_name into $(dirname "$cached")"
        install -m 755 "$loader" "$(dirname "$cached")/$loader_name"
        ldconfig
        current=$(vulkan_version)
        if [[ -n $current ]] && ! version_ge "$current" 1.4.0; then
            # Some layouts keep the real file under the soname itself, where the
            # version sort cannot help and only a replacement of that path wins.
            echo "    replacing $cached with the SDK loader"
            if [[ ! -e $cached.distro && ! -L $cached.distro ]]; then
                cp -a "$cached" "$cached.distro"
            fi
            rm -f "$cached"
            install -m 755 "$loader" "$cached"
            ldconfig
        fi
    fi

    cat > /etc/profile.d/vsfeel-vulkan.sh <<EOF
export VULKAN_SDK="$sdk_arch"
export PATH="\$VULKAN_SDK/bin:\$PATH"
export LD_LIBRARY_PATH="/usr/local/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
    chmod 644 /etc/profile.d/vsfeel-vulkan.sh

    if ! vulkaninfo --summary >/dev/null 2>&1; then
        echo '    no Vulkan ICD is registered; checking for NVIDIA userspace'
        ensure_nvidia_vulkan_icd || true
        if ! vulkaninfo --summary >/dev/null 2>&1; then
            vulkaninfo --summary 2>&1 | tail -n 12 | sed 's/^/      /' >&2 || true
            die 'vulkaninfo cannot enumerate a Vulkan instance after installing the SDK (diagnostics above)'
        fi
    fi

    current=$(vulkan_version)
    [[ -n $current ]] || die 'vulkaninfo cannot enumerate the instance after installing the SDK'
    version_ge "$current" 1.4.0 \
        || die "Vulkan loader reports $current from $(cached_loader); expected $loader_name"
    echo "    loader reports Vulkan $current"
else
    echo "==> Vulkan $(vulkan_version) already installed"
fi

# --- uv venv ---------------------------------------------------------------
echo '==> uv sync'
if ! command -v uv >/dev/null 2>&1; then
    echo '    installing uv'
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH=$HOME/.local/bin:$PATH
    export PATH
fi
command -v uv >/dev/null 2>&1 || die 'uv installation failed'
(cd "$root_dir" && uv sync)

# VSScript's libpython autodetection cannot find uv's statically linked CPython;
# this registration is what makes the benchmark and the vspipe hang tests work.
echo '==> register the venv Python with VSScript'
venv_bin=$root_dir/.venv/bin
[[ -x $venv_bin/vapoursynth ]] || die 'uv sync did not install the vapoursynth entry point'
"$venv_bin/vapoursynth" config

# --- benchmark clip --------------------------------------------------------
clip=$root_dir/clip.mkv
if ((skip_clip)); then
    echo '==> skipping clip.mkv (--skip-clip)'
elif [[ -s $clip ]]; then
    echo "==> clip.mkv already present ($(stat -c %s "$clip") bytes)"
else
    echo '==> benchmark clip'
    curl -fL --retry 3 --retry-delay 2 -o "$scratch_dir/clip.mkv.part" "$clip_url"
    [[ -s $scratch_dir/clip.mkv.part ]] || die 'clip download produced an empty file'
    mv -f "$scratch_dir/clip.mkv.part" "$clip"
    echo "    $(stat -c %s "$clip") bytes"
fi

# --- build + install -------------------------------------------------------
if ((skip_build)); then
    echo '==> skipping the plugin build (--skip-build)'
else
    echo '==> build + install the plugin'
    if ! "$root_dir/tools/install.sh"; then
        echo '    install.sh failed; retrying once (the Vulkan-Headers fetch is occasionally flaky)' >&2
        "$root_dir/tools/install.sh"
    fi
fi

# --- nssfactory (WNNM oracles) ---------------------------------------------
# nss_vk and nss_cuda are the benchmark's WNNM reference arms and are on no
# package index, so they come from the pinned release tarballs. Each archive
# carries the library plus docs under a versioned directory; only the .so goes
# into the plugin tree, because VapourSynth loads a plugin by namespace.
plugin_dir=$("$venv_bin/python" -c 'import vapoursynth as vs; print(vs.get_plugin_dir())')

install_nss() {
    local kind=$1 lib="libnss_$1.so" archive member target
    target=$plugin_dir/nss_$kind
    if [[ -f $target/$lib ]]; then
        echo "==> nss_$kind already installed"
        return 0
    fi
    archive=$scratch_dir/nssfactory-$NSSFACTORY_TAG-linux-x86_64-$kind.tar.gz
    member=nssfactory-$NSSFACTORY_TAG-linux-x86_64-$kind/$lib
    if [[ ! -s $archive ]] || ! tar tzf "$archive" >/dev/null 2>&1; then
        echo "==> nssfactory $kind ($NSSFACTORY_TAG)"
        curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$archive.part" \
            "$NSSFACTORY_BASE/$NSSFACTORY_TAG/nssfactory-$NSSFACTORY_TAG-linux-x86_64-$kind.tar.gz"
        mv -f "$archive.part" "$archive"
    fi
    mkdir -p "$target"
    # --wildcards: the member lives under a directory, so a bare name misses.
    tar xzf "$archive" -C "$target" --strip-components=1 --wildcards "*/$lib" \
        || die "nssfactory-$kind archive did not contain $lib"
    [[ -f $target/$lib ]] || die "nss_$kind: $lib was not extracted"
    echo "    installed $target/$lib"
}

install_nss vk
install_nss cuda

# --- smoke test ------------------------------------------------------------
if [[ -f $plugin_dir/vsfeel/libvsfeel.so ]]; then
    echo '==> smoke test (Vulkan 1.4 device + vsfeel)'
    smoke=$(mktemp --tmpdir="$scratch_dir" vsfeel-smoke.XXXXXX.vpy)
    cat > "$smoke" <<'EOF'
import vapoursynth as vs

core = vs.core
assert hasattr(core, "vsfeel"), "vsfeel plugin not loaded"
src = core.std.BlankClip(width=320, height=240, format=vs.GRAY16, length=2)
out = core.vsfeel.GaussBlur(src, sigma=1.0)
out.set_output()
EOF
    if ! MANGOHUD=0 "$venv_bin/vspipe" --info "$smoke" >/dev/null; then
        rm -f "$smoke"
        die 'the smoke test failed: the plugin did not create a Vulkan device'
    fi
    rm -f "$smoke"
else
    echo '==> plugin not installed; skipping the smoke test'
fi

# The WNNM oracles are a separate load path from vsfeel, so check them here
# rather than leaving a benchmark arm to fail silently as "unavailable".
echo '==> plugin load check'
load_check=$("$venv_bin/python" - <<'PY'
import vapoursynth as vs

for name in ("vsfeel", "nss_vk", "nss_cuda"):
    print(f"{name}={'ok' if hasattr(vs.core, name) else 'MISSING'}")
PY
) || true
printf '%s\n' "$load_check" | sed 's/^/    /'
# --- summary ---------------------------------------------------------------
echo
echo '==> ready'
printf '    Vulkan:      %s\n' "$(vulkan_version)"
printf '    glslc:       %s\n' "$(glslc --version 2>/dev/null | head -1)"
if [[ -n $clinfo_platforms ]]; then
    printf '    OpenCL #0:   %s\n' "$(printf '%s\n' "$clinfo_platforms" | sed -n 's/^Platform #0: //p')"
fi
printf '    VapourSynth: %s\n' "$("$venv_bin/python" -c 'import vapoursynth as vs; print(vs.__version__)')"
if [[ -f $clip ]]; then
    printf '    clip:        %s\n' "$clip"
fi
