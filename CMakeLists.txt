cmake_minimum_required(VERSION 3.21)

project(vapoursynth-feel LANGUAGES C CXX)

# The NNEDI3 weight blob is linked in as an RCDATA resource on Windows, where
# no toolchain ships objcopy, and with the assembler's .incbin elsewhere.
if(WIN32)
    enable_language(RC)
endif()

# Vulkan types and enums come from the pinned Vulkan-Headers; nothing links
# libvulkan, because the R80 GPU API hands the plugin the core's dispatch table
# (VSVulkanFunctions) and no vk* function is called directly. That is what lets
# the Linux wheel be manylinux (no manylinux policy whitelists libvulkan.so.1)
# and the Windows DLL need no import library. The headers are pinned by hash
# rather than taken from a Vulkan SDK so a bare container can build the plugin;
# a release tarball is used instead of a git clone because it is an order of
# magnitude smaller and needs no git.
include(FetchContent)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # the plugin is a shared library
FetchContent_Declare(vulkan_headers
    URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.357.0.tar.gz
    URL_HASH SHA256=e87dce08116151f6b6d7de6b6faf41498e87e6cf848ff16fa3bd5402190ad4a3
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(vulkan_headers)

find_program(VK_GLSLC glslc)
if(VK_GLSLC)
    # The compiler version is part of every variant's stamp: a new glslc must
    # rebuild the modules even when no flag changed.
    execute_process(COMMAND "${VK_GLSLC}" --version
        OUTPUT_VARIABLE VK_GLSLC_VERSION
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
# Optional: validates each variant's SPIR-V against the environment glslc was
# given. Not every toolchain that ships glslc ships SPIRV-Tools, so a build
# without it skips validation instead of failing.
find_program(VK_SPIRV_VAL spirv-val)
# Every shader targets vulkan1.4 (SPIR-V 1.6), the core's R80 device baseline.
# Named once because the two tools spell the flag differently.
set(VK_SPV_ENV vulkan1.4)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Git QUIET)

# ---------------------------------------------------------------------------
# Version: hatch-vcs (pyproject.toml) is the single source of truth. A
# packaging build passes the version in; a bare CMake build resolves it via
# the same setuptools_scm entry point and only then falls back to git describe.
# The result lands in config.h and reaches the runtime as VSFEEL_VERSION.
# ---------------------------------------------------------------------------
# A build that passes a *label* instead of a version (an umbrella packaging flow
# has been seen passing "standard") would otherwise bake that into the binary,
# where it identifies nothing and cannot be told from any other build. Only
# accept something that looks like a version; resolve a real one otherwise.
if(VSFEEL_VERSION AND NOT VSFEEL_VERSION MATCHES "^[0-9]")
    message(WARNING
        "vapoursynth-feel: ignoring VSFEEL_VERSION='${VSFEEL_VERSION}' "
        "(not a version); resolving one from git instead")
    unset(VSFEEL_VERSION)
    unset(VSFEEL_VERSION CACHE)
endif()
if(NOT VSFEEL_VERSION)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
            "from setuptools_scm import get_version; print(get_version())"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE _scm_version
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _scm_status
        ERROR_VARIABLE _scm_error
    )
    if(_scm_status EQUAL 0 AND _scm_version)
        set(VSFEEL_VERSION "${_scm_version}")
    endif()
endif()

if(NOT VSFEEL_VERSION AND GIT_FOUND)
    # `--always` is deliberately absent: it makes describe succeed with a bare
    # hash even when no version tag is reachable, which is what previously hid
    # the failure. Check the status and fall back explicitly instead.
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --long
                --match "[0-9]*" --match "v[0-9]*" --dirty
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE _git_describe
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _git_status
        ERROR_QUIET
    )
    if(_git_status EQUAL 0)
        string(REGEX REPLACE "^v" "" VSFEEL_VERSION "${_git_describe}")
    else()
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_VARIABLE _git_hash
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _hash_status
        )
        if(_hash_status EQUAL 0 AND _git_hash)
            set(VSFEEL_VERSION "0.0.dev0+g${_git_hash}")
        endif()
    endif()
endif()

if(NOT VSFEEL_VERSION)
    set(VSFEEL_VERSION "unknown")
    message(WARNING
        "vapoursynth-feel: no version could be determined "
        "(setuptools_scm: ${_scm_error}; git describe status: ${_git_status})")
endif()
message(STATUS "vapoursynth-feel ${VSFEEL_VERSION}")

# The commit the binary was built from, reported next to the version. A
# packaging or umbrella build may pass its own VSFEEL_VERSION (observed:
# "standard"), which identifies nothing, so this is resolved from git
# independently of it and survives any -D override.
set(VSFEEL_COMMIT "unknown")
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE _commit_hash
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _commit_status
        ERROR_QUIET
    )
    if(_commit_status EQUAL 0 AND _commit_hash)
        set(VSFEEL_COMMIT "${_commit_hash}")
        # dirty only matters for a checkout; a tarball build has no git state
        execute_process(
            COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_VARIABLE _commit_dirty
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _dirty_status
        )
        if(_dirty_status EQUAL 0 AND _commit_dirty)
            string(APPEND VSFEEL_COMMIT "-dirty")
        endif()
    endif()
endif()
message(STATUS "vapoursynth-feel commit ${VSFEEL_COMMIT}")

# Helpers
# Source roots: src/core is the shared plumbing, one directory per filter under
# src/filters, and tools/ holds the scripts the build itself invokes.
set(VSFEEL_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(VSFEEL_TOOLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools")

function(configure_common target)
    # CXX_STANDARD + REQUIRED, not just the cxx_std_20 feature: a compiler whose
    # default already satisfies the feature (GCC 16 defaults to C++20) leaves
    # CMake free to drop the -std flag, so the tree was built with the compiler's
    # default and with extensions on despite CXX_EXTENSIONS OFF. Clang defaults
    # to C++17, where the tree does not compile. Pin it.
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
endfunction()

# Manifest
if(WIN32)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vk/manifest.vs" "[VapourSynth Manifest V1]\nvsfeel\n")
else()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vk/manifest.vs" "[VapourSynth Manifest V1]\nlibvsfeel\n")
endif()

# SPIR-V: compile the GLSL kernels with glslc when available.
# Each filter lists its own io variants in the VK_*_VARIANTS tables below
# (BM3D and WNNM run f32 kernels only).

# --- shader variant table -----------------------------------------------------
# One "|"-separated "<out>|<source>|<defs>" entry per .spv (pipes, not
# semicolons: a ";" would split a quoted entry into three separate list
# elements). The table is the only place a variant is declared: entry point, io
# type, radius and every other -D live in the <defs> field, so adding a variant
# is one line and there is no entry-name -> -D ladder to extend in several
# places. add_spv_variant() below turns an entry into the glslc rule.
#
# The <defs> fields are quoted so that entries stay one CMake list element even
# when they carry spaces; separate_arguments() splits them back into arguments.
#
# Every variant compiles for vulkan1.4 (SPIR-V 1.6), the R80 core's device
# baseline, so no entry names a --target-env. That target is what puts a 16-bit
# SSBO in the StorageBuffer class (SPIR-V 1.0 emitted Uniform + BufferBlock,
# needing uniformAndStorageBuffer16BitAccess, which the baseline lacks) and
# covers the subgroup ops (1.3+), buffer references and Vulkan memory model the
# kernels rely on.

# Bilateral: one entry point per file, per io variant (u16, f16, f32). Its io
# list is local for the same reason GaussBlur's is: the other filters' kernels
# would fall through to their u16 branch under an -DIO_F16 name. The shared
# kernel is built twice: the default one computes two output columns per thread
# (-DCOLS2, the two windows share each tile read) and the _x1 one is the
# fallback for a plane whose two-column tile is too wide.
set(VK_BILATERAL_IO_TYPES "u16" "f16" "f32")
set(VK_BILATERAL_VARIANTS)
foreach(io IN LISTS VK_BILATERAL_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_BILATERAL_VARIANTS
        "bilateral_shared_${io}|filters/bilateral/bilateral_shared.comp|-DIO_${io_define} -DCOLS2"
        "bilateral_shared_${io}_x1|filters/bilateral/bilateral_shared.comp|-DIO_${io_define}"
        # The clipped-border pair: the same tiles, but a group whose window
        # leaves the plane gathers the reference's clipped window instead, so a
        # plane the reference filters plain can still run this kernel.
        "bilateral_shared_${io}_clip|filters/bilateral/bilateral_shared.comp|-DIO_${io_define} -DCOLS2 -DCLIP_BORDERS"
        "bilateral_shared_${io}_clip_x1|filters/bilateral/bilateral_shared.comp|-DIO_${io_define} -DCLIP_BORDERS"
        "bilateral_plain_${io}|filters/bilateral/bilateral_plain.comp|-DIO_${io_define}")
endforeach()

# BM3D: an estimation kernel (float ring and float estimate stacks at every
# input depth, so no io variant), an aggregation kernel per destination sample
# type (u16, f16, f32), a copy-and-widen kernel per 2-byte input type, and a
# _cas estimation variant with the accumulation on atomicCompSwap for devices
# without buffer float atomics; see src/filters/bm3d/bm3d.comp.
set(VK_BM3D_VARIANTS
    "bm3d|filters/bm3d/bm3d.comp|"
    "bm3d_1plane|filters/bm3d/bm3d.comp|-DONE_PLANE"
    "bm3d_lds|filters/bm3d/bm3d.comp|-DPATCH_LDS"
    "bm3d_lds_1plane|filters/bm3d/bm3d.comp|-DPATCH_LDS -DONE_PLANE"
    "bm3d_cas|filters/bm3d/bm3d.comp|-DNO_FLOAT_ATOMICS"
    "bm3d_cas_1plane|filters/bm3d/bm3d.comp|-DNO_FLOAT_ATOMICS -DONE_PLANE"
    "bm3d_cas_lds|filters/bm3d/bm3d.comp|-DNO_FLOAT_ATOMICS -DPATCH_LDS"
    "bm3d_cas_lds_1plane|filters/bm3d/bm3d.comp|-DNO_FLOAT_ATOMICS -DPATCH_LDS -DONE_PLANE"
    # The match/filter split (VSFEEL_BM3D_SPLIT_KERNEL): the search half writes
    # each group to a buffer and the filter half reads it. The matcher needs
    # neither ONE_PLANE nor the atomics arm (it touches no estimate stack) and
    # the filter needs no PATCH_LDS (it reads no reference patch), so the pair
    # costs six variants rather than sixteen.
    "bm3d_match|filters/bm3d/bm3d.comp|-DSPLIT_MATCH"
    "bm3d_match_lds|filters/bm3d/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS"
    # The four-candidate window shape (GR4_ROW in src/filters/bm3d/bm3d.comp)
    # needs the shared reference patch, so it costs one variant per arm rather
    # than a flag.
    "bm3d_match_lds_m4|filters/bm3d/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS -DMATCH_GRP4"
    # The warp-per-block search (VSFEEL_BM3D_MATCH_WARP): one 32-lane warp per
    # reference block. Only the split search build has it, because the estimate
    # half is still eight lanes per group.
    "bm3d_match_lds_w|filters/bm3d/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS -DMATCH_WARP"
    "bm3d_lds_m4|filters/bm3d/bm3d.comp|-DPATCH_LDS -DMATCH_GRP4"
    "bm3d_lds_m4_1plane|filters/bm3d/bm3d.comp|-DPATCH_LDS -DMATCH_GRP4 -DONE_PLANE"
    "bm3d_filter|filters/bm3d/bm3d.comp|-DSPLIT_FILTER"
    "bm3d_filter_1plane|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DONE_PLANE"
    # The estimate group staged in shared memory (VSFEEL_BM3D_EST_LDS).
    "bm3d_filter_lds|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DEST_LDS"
    "bm3d_filter_lds_1plane|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DONE_PLANE"
    # Without a Wiener guide the reference group is dead weight, and dropping it
    # halves the group's shared memory (6 -> 12 CTAs per SM): the basic stage
    # always takes this one.
    "bm3d_filter_lds_nw|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DEST_NO_WIENER"
    "bm3d_filter_lds_nw_1plane|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DEST_NO_WIENER -DONE_PLANE"
    "bm3d_filter_cas|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DNO_FLOAT_ATOMICS"
    "bm3d_filter_cas_1plane|filters/bm3d/bm3d.comp|-DSPLIT_FILTER -DNO_FLOAT_ATOMICS -DONE_PLANE"
    "bm3d_agg_f32|filters/bm3d/bm3d_agg.comp|-DIO_F32"
    "bm3d_agg_u16|filters/bm3d/bm3d_agg.comp|-DIO_U16"
    "bm3d_agg_f16|filters/bm3d/bm3d_agg.comp|-DIO_F16"
    "bm3d_copy_u16|filters/bm3d/bm3d_copy.comp|-DIO_U16"
    "bm3d_copy_f16|filters/bm3d/bm3d_copy.comp|-DIO_F16"
    # RGB is filtered in mawen's opponent space, like the references: the input
    # conversion writes one OPP plane into the ring, the output one writes an
    # RGB plane from the three normalized OPP planes.
    "bm3d_opp_in_u16|filters/bm3d/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_U16"
    "bm3d_opp_in_f16|filters/bm3d/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_F16"
    "bm3d_opp_in_f32|filters/bm3d/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_F32"
    "bm3d_opp_out_u16|filters/bm3d/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_U16"
    "bm3d_opp_out_f16|filters/bm3d/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_F16"
    "bm3d_opp_out_f32|filters/bm3d/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_F32")

# GaussBlur: one kernel with three entry points (fused small path + the two
# large-path passes), per io variant (u16, f16, f32). Each pass carries its
# own workgroup shape and outputs per thread, so those are per-entry defines
# here rather than one set for all three; the numbers behind them are in
# notes/GAUSSBLUR.md, and tools/shader_limits.py --check compares the compiled
# local size against the host launch in src/filters/gaussblur/gaussblur.cpp.
set(VK_GAUSS_ENTRIES gauss vert horiz)
# The fused path's block and output rows per thread live here so the shader's
# -D values and the host's launch/tile math (VSFEEL_GAUSS_BLK_X/_BLK_Y/_VRT)
# cannot drift. 64x2 is the measured winner: its 1.09x halo at radius 3 beats the
# 16x8 block by 7-25% on the fused path, and 32x4 is noise.
set(VSFEEL_GAUSS_BLK_X 64 CACHE STRING "GaussBlur fused block width")
set(VSFEEL_GAUSS_BLK_Y 2 CACHE STRING "GaussBlur fused block height")
set(VSFEEL_GAUSS_VRT 3 CACHE STRING "GaussBlur fused output rows per thread")
set(VK_GAUSS_ENTRY_DEFS
    "-DENTRY_GAUSS -DBLK_X=${VSFEEL_GAUSS_BLK_X} -DBLK_Y=${VSFEEL_GAUSS_BLK_Y} -DVRT=${VSFEEL_GAUSS_VRT}"
    "-DENTRY_VERT -DBLK_X=32 -DBLK_Y=4 -DR=16"
    "-DENTRY_HORIZ -DBLK_X=16 -DBLK_Y=8 -DR=8")
# GaussBlur's io list is local, like the other io-list filters': a half clip
# is staged as its real sample type, i.e. half the bytes per load and store.
set(VK_GAUSS_IO_TYPES "u16" "f16" "f32")
set(VK_GAUSS_VARIANTS)
foreach(io IN LISTS VK_GAUSS_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_GAUSS_ENTRIES ${entry_i} entry)
        list(GET VK_GAUSS_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_GAUSS_VARIANTS
            "gaussblur_${io}_${entry}|filters/gaussblur/gaussblur.comp|-DIO_${io_define} ${entry_def}")
    endforeach()
endforeach()

# Box: one variant per pass per io type. The tap window is a host-computed
# table (resize2's box filter is not an area average at fractional ratios), so
# nothing else varies; the workgroup shape lives in the shader and is compared
# against the host launch by tools/shader_limits.py --check. Its io list is
# local like GaussBlur's: the other filters' kernels would fall through to
# their u16 branch under an -DIO_F16 name.
set(VK_BOX_IO_TYPES "u16" "f16" "f32")
set(VK_BOX_ENTRIES vert horiz)
set(VK_BOX_ENTRY_DEFS -DENTRY_VERT -DENTRY_HORIZ)
set(VK_BOX_VARIANTS)
foreach(io IN LISTS VK_BOX_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 1)
        list(GET VK_BOX_ENTRIES ${entry_i} entry)
        list(GET VK_BOX_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_BOX_VARIANTS
            "box_${io}_${entry}|filters/box/box.comp|-DIO_${io_define} ${entry_def} -DBLK_X=16 -DBLK_Y=8"
            "box_${io}_${entry}_w64|filters/box/box.comp|-DIO_${io_define} ${entry_def} -DBLK_X=64 -DBLK_Y=4")
    endforeach()
endforeach()

# DFTTest: col2im plus pad and fused kernels per io variant (u16, f16, f32);
# pad and fused are additionally compiled per temporal radius (pad writes every
# slice in one dispatch, so its slice count is baked in like the fused loops)
# (0..3, i.e. tbsize 1/3/5/7) so its loops unroll and the working array
# stays in registers (the reference does the same via `#define RADIUS`).
# The fused kernel uses subgroup barriers instead of workgroup barriers
# (each 16-lane block lives entirely in one subgroup, which the host enforces by
# requiring a subgroup size that is a multiple of 16), so SPIR-V 1.3+ is
# required. The io list is local because the other filters' kernels would fall
# through to their u16 branch under an -DIO_F16 name.
set(VK_DFT_IO_TYPES "u16" "f16" "f32")
set(VK_DFT_VARIANTS)
foreach(io IN LISTS VK_DFT_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_DFT_VARIANTS
        "dfttest_${io}_col2im|filters/dfttest/dfttest.comp|-DIO_${io_define} -DENTRY_COL2IM"
        # The specialized col2im: BLOCK_STEP as a constant instead of the push
        # value. Measured 6-13% at block_step 8..16 and a 3.5% loss at 4, so the
        # host picks this one only when the step is 8 or more.
        "dfttest_${io}_col2im_cbs|filters/dfttest/dfttest.comp|-DIO_${io_define} -DENTRY_COL2IM -DBLOCK_STEP_CONST")
    foreach(radius RANGE 0 3)
        list(APPEND VK_DFT_VARIANTS
            "dfttest_${io}_pad_r${radius}|filters/dfttest/dfttest.comp|-DIO_${io_define} -DENTRY_PAD -DRADIUS=${radius}"
            "dfttest_${io}_fused_r${radius}|filters/dfttest/dfttest.comp|-DIO_${io_define} -DENTRY_FUSED -DRADIUS=${radius}")
    endforeach()
endforeach()

# NLMeans: compose / weight / accumulation entry points per io variant (u16,
# f16, f32); everything else is a specialization constant. Its io list is local
# like the others' half paths: a kernel without an f16 branch would fall through
# to its u16 branch under an -DIO_F16 name. The compose
# pass names the core's GPU frame planes through buffer references
# (PhysicalStorageBuffer).
set(VK_NLM_IO_TYPES "u16" "f16" "f32")
set(VK_NLM_ENTRIES compose weight acc)
set(VK_NLM_ENTRY_DEFS -DENTRY_COMPOSE -DENTRY_WEIGHT -DENTRY_ACC)
set(VK_NLM_VARIANTS)
foreach(io IN LISTS VK_NLM_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_NLM_ENTRIES ${entry_i} entry)
        list(GET VK_NLM_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_NLM_VARIANTS
            "nlmeans_${io}_${entry}|filters/nlmeans/nlmeans.comp|-DIO_${io_define} ${entry_def}")
        # Two-pixels-per-thread accumulation kernel (ENTRY_ACC only).
        if(entry STREQUAL "acc")
            list(APPEND VK_NLM_VARIANTS
                "nlmeans_${io}_px2_acc|filters/nlmeans/nlmeans.comp|-DIO_${io_define} ${entry_def} -DPAIR_X2")
        endif()
    endforeach()
endforeach()
# Interleaved UV pair tiles: 16-bit io only (see the NLM_PAIR block in
# src/filters/nlmeans/nlmeans.comp).
foreach(io IN ITEMS u16 f16)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_NLM_ENTRIES ${entry_i} entry)
        list(GET VK_NLM_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_NLM_VARIANTS
            "nlmeans_${io}_pair_${entry}|filters/nlmeans/nlmeans.comp|-DIO_${io_define} -DNLM_PAIR ${entry_def}")
        if(entry STREQUAL "acc")
            list(APPEND VK_NLM_VARIANTS
                "nlmeans_${io}_pair_px2_acc|filters/nlmeans/nlmeans.comp|-DIO_${io_define} -DNLM_PAIR ${entry_def} -DPAIR_X2")
        endif()
    endforeach()
endforeach()

# EEDI3: row kernel (one 32-lane WG per interp row, subgroup-register DP
# with shuffles) + vcheck kernel (single WG serial row walk), per io
# variant (u16, f16, f32). The row kernel needs subgroup ops + the
# Vulkan memory model, so SPIR-V 1.3+ is required.
# PROBE and MAXW are cache variables: PROBE is a diagnostics-only ablation
# level, MAXW is the max plane width the vcheck LDS ping-pong can hold, kept in
# step with the host's fit check (EEDI3_MAXW_LDS) so the two cannot drift into a
# pipeline whose static LDS exceeds the device. The io list is local because the
# other filters' kernels would fall through to their u16 branch under -DIO_F16.
set(EEDI3_PROBE "0" CACHE STRING "EEDI3 diagnostics-only shader ablation level")
set(EEDI3_MAXW "4096" CACHE STRING "EEDI3 vcheck LDS max plane width")
set(VK_EEDI3_IO_TYPES "u16" "f16" "f32")
set(VK_EEDI3_VARIANTS)
foreach(io IN LISTS VK_EEDI3_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_EEDI3_VARIANTS
        "eedi3_${io}_row|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_ROW"
        "eedi3_${io}_vcheck|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK"
        "eedi3_${io}_vcheck_lds|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_LDS=1"
        "eedi3_${io}_vcheck_para|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=1"
        "eedi3_${io}_vcheck_para_j1|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=2"
        "eedi3_${io}_vcheck_para_j2|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=3"
        "eedi3_${io}_vcheck_para_j3|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=4"
        "eedi3_${io}_vcheck_para_j4|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=5"
        "eedi3_${io}_vcheck_para_j5|filters/eedi3/eedi3.comp|-DIO_${io_define} -DPROBE=${EEDI3_PROBE} -DMAXW=${EEDI3_MAXW} -DENTRY_VCHECK -DVCHECK_PARA=6"
        # upload kernels: mirror-pad builder + hp's half-pel precompute +
        # empty-row vcheck copy and the assemble/transpose passes (plain 1D
        # kernels, fixed local size, no subgroup ops).
        "eedi3_${io}_pad|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_PAD"
        "eedi3_${io}_hpfill|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_HPFILL"
        "eedi3_${io}_vcopy|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_VCOPY"
        "eedi3_${io}_blit|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_BLIT"
        "eedi3_${io}_xpose|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_XPOSE"
        "eedi3_${io}_compose|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_COMPOSE"
        "eedi3_${io}_assemblev|filters/eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_ASSEMBLEV")
endforeach()

# EEDI3 mask preparation: one variant per mask element format (the mask plane is
# read straight out of the core's GPU frame, so its type is compile-time), and
# per source layout for the dilate kernel (raw plane vs the packed transposed
# predicate matrix ENTRY_MASKPACK writes). These do not depend on the io depth.
foreach(mbits IN ITEMS 8 16 32)
    list(APPEND VK_EEDI3_VARIANTS
        "eedi3_maskpack_${mbits}|filters/eedi3/eedi3.comp|-DENTRY_MASKPACK -DMASK_BITS=${mbits}"
        "eedi3_maskdilate_${mbits}_raw|filters/eedi3/eedi3.comp|-DENTRY_MASKDILATE -DMASK_BITS=${mbits} -DMASK_TRANS=0"
        "eedi3_maskdilate_${mbits}_tr|filters/eedi3/eedi3.comp|-DENTRY_MASKDILATE -DMASK_BITS=${mbits} -DMASK_TRANS=1")
endforeach()
# A half mask is a float mask: the same nonzero predicate as f32, read from a
# native float16_t element so no conversion node is inserted.
list(APPEND VK_EEDI3_VARIANTS
    "eedi3_maskpack_f16|filters/eedi3/eedi3.comp|-DENTRY_MASKPACK -DMASK_HALF=1"
    "eedi3_maskdilate_f16_raw|filters/eedi3/eedi3.comp|-DENTRY_MASKDILATE -DMASK_HALF=1 -DMASK_TRANS=0"
    "eedi3_maskdilate_f16_tr|filters/eedi3/eedi3.comp|-DENTRY_MASKDILATE -DMASK_HALF=1 -DMASK_TRANS=1")

# NNEDI3: prescreener + cooperative predictor + the kept-row writer. Three
# predictor variants for the shipped PXP selection: PXP=8 needs a 256-vec4
# shared stride, wide networks (PXP=4) the 288 one, and FS<=64 the 64-stride
# small tile (4KB LDS instead of 16/18KB). SHSTRIDE is always a -D so the
# array dimension and the addressing cannot disagree. dh is a specialization
# constant, so the kept-row writer needs one variant per io type. The
# predictor needs subgroup ops + the Vulkan memory model, so SPIR-V 1.3+. The
# io list is local for the usual reason: the other filters' kernels would
# build their u16 branch under an -DIO_F16 name.
set(VK_NNEDI3_IO_TYPES "u16" "f16" "f32")
set(VK_NNEDI3_VARIANTS)
foreach(io IN LISTS VK_NNEDI3_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_NNEDI3_VARIANTS
        "nnedi3_${io}_prescreen|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_PRESCREEN"
        "nnedi3_${io}_predict|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DSHSTRIDE=256u"
        "nnedi3_${io}_predict_n4|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=288u"
        "nnedi3_${io}_predict_n4m|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=192u"
        "nnedi3_${io}_predict_n4s|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=64u"
        "nnedi3_${io}_keep|filters/nnedi3/nnedi3.comp|-DIO_${io_define} -DENTRY_KEEP")
endforeach()
# The packed half predictor (needs shaderFloat16, chosen at creation when the
# device reports it): one predict module at PXP=4 and the matching prescreen,
# whose indirect group size is the predictor's 4 pixels per subgroup. Its
# f16vec4 tile is 4 x 288 x 8 B = 9 KiB, which covers every network.
list(APPEND VK_NNEDI3_VARIANTS
    "nnedi3_f16_prescreen16|filters/nnedi3/nnedi3.comp|-DIO_F16 -DPRED16=1 -DENTRY_PRESCREEN"
    "nnedi3_f16_predict16|filters/nnedi3/nnedi3.comp|-DIO_F16 -DPRED16=1 -DENTRY_PREDICT -DSHSTRIDE=288u")

# WNNM: one group kernel per LDS eigen-workspace size (q = min(bs^2, gs) picks
# 8/16/32), per eigen precision (f64 as the reference, f32 for devices without
# shaderFloat64) and per matcher workgroup width, plus the flat num/den finish
# kernel. NO_FLOAT_ATOMICS is a second arm of the group kernel for devices
# without buffer float atomics. The group kernel owns one reference block per
# workgroup: 32 threads (one RDNA3 wave, the measured configuration) or 64 with
# one candidate per lane (a 64-lane device, where 32 would leave half a wave
# idle), so TFULL doubles with the width.
set(VK_WNNM_QMAX 8 16 32)
set(VK_WNNM_VARIANTS)
foreach(qmax IN LISTS VK_WNNM_QMAX)
    list(APPEND VK_WNNM_VARIANTS
        "wnnm_group_q${qmax}_wg32|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=32"
        "wnnm_group_q${qmax}_wg32_cas|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=32 -DNO_FLOAT_ATOMICS"
        "wnnm_group_q${qmax}_wg64|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=64 -DTFULL=64"
        "wnnm_group_q${qmax}_wg64_cas|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=64 -DTFULL=64 -DNO_FLOAT_ATOMICS")
endforeach()
# The finish kernel sums the BS x BS block window around each pixel from a
# shared window sized for the largest block this variant accepts (-DBSMAX); the
# host picks the class from block_size (finish_bsmax in
# src/filters/wnnm/wnnm.cpp), so the common 8x8 block keeps the small window.
# The finish store is the only
# depth-specific kernel: -DIO_U16/-DIO_F16 store the clip's sample type, and
# the copy kernel widens a 2-byte plane into the f32 conversion ring.
set(VK_WNNM_BSMAX 8 16 32 64)
foreach(bsmax IN LISTS VK_WNNM_BSMAX)
    list(APPEND VK_WNNM_VARIANTS
        "wnnm_finish${bsmax}|filters/wnnm/wnnm.comp|-DENTRY_FINISH -DBSMAX=${bsmax}"
        "wnnm_finish${bsmax}_u16|filters/wnnm/wnnm.comp|-DENTRY_FINISH -DIO_U16 -DBSMAX=${bsmax}"
        "wnnm_finish${bsmax}_f16|filters/wnnm/wnnm.comp|-DENTRY_FINISH -DIO_F16 -DBSMAX=${bsmax}")
endforeach()
list(APPEND VK_WNNM_VARIANTS
    # The temporal matcher: the fused kernel up to the selection, which it
    # publishes for the split estimate instead of estimating inline.
    "wnnm_group_q8_mo|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=8 -DMATCH_ONLY -DWG=32"
    "wnnm_group_q8_mo64|filters/wnnm/wnnm.comp|-DENTRY_GROUP -DQMAX=8 -DMATCH_ONLY -DWG=64 -DTFULL=64"
    # The split estimate (radius 0, group_size <= 8): Gram, eigen step, scatter.
    "wnnm_gram|filters/wnnm/wnnm.comp|-DENTRY_GRAM -DQMAX=8 -DWG=128"
    "wnnm_solve|filters/wnnm/wnnm.comp|-DENTRY_SOLVE -DQMAX=8 -DWG=256"
    "wnnm_apply|filters/wnnm/wnnm.comp|-DENTRY_APPLY -DQMAX=8 -DWG=128"
    "wnnm_apply_cas|filters/wnnm/wnnm.comp|-DENTRY_APPLY -DQMAX=8 -DWG=128 -DNO_FLOAT_ATOMICS"
    # The split matching (radius 0): every candidate's SSD, then the selection.
    "wnnm_dist|filters/wnnm/wnnm.comp|-DENTRY_DIST -DQMAX=8"
    "wnnm_select|filters/wnnm/wnnm.comp|-DENTRY_SELECT -DQMAX=8"
    "wnnm_copy_u16|filters/wnnm/wnnm_copy.comp|-DIO_U16"
    "wnnm_copy_f16|filters/wnnm/wnnm_copy.comp|-DIO_F16")

# Repair: one module per element type and per neighbourhood shape (with and
# without the centre cell). The rank is a specialization constant, so the four
# order statistics each shape serves need no extra module.
set(VK_REPAIR_IO_TYPES "u16" "f16" "f32")
set(VK_REPAIR_VARIANTS)
foreach(io IN LISTS VK_REPAIR_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_REPAIR_VARIANTS
        "repair_${io}|filters/repair/repair.comp|-DIO_${io_define} -DINCLUDE_CENTER"
        "repair_${io}_nocenter|filters/repair/repair.comp|-DIO_${io_define}")
endforeach()

# Deband: one kernel per io variant. The round count and the grain switch are
# specialization constants (the reference bakes both into its generated GLSL, so
# a compile-time trip count is what keeps the loop unrolled), which makes one
# module per element type enough for every per-plane parameter set.
set(VK_DEBAND_IO_TYPES "u16" "f16" "f32")
set(VK_DEBAND_VARIANTS)
foreach(io IN LISTS VK_DEBAND_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_DEBAND_VARIANTS
        "deband_${io}|filters/deband/deband.comp|-DIO_${io_define}")
endforeach()

set(VK_VARIANTS
    ${VK_WNNM_VARIANTS}
    ${VK_DEBAND_VARIANTS}
    ${VK_BILATERAL_VARIANTS}
    ${VK_BM3D_VARIANTS}
    ${VK_BOX_VARIANTS}
    ${VK_GAUSS_VARIANTS}
    ${VK_DFT_VARIANTS}
    ${VK_NLM_VARIANTS}
    ${VK_EEDI3_VARIANTS}
    ${VK_NNEDI3_VARIANTS}
    ${VK_REPAIR_VARIANTS})

# --- the glslc rule -----------------------------------------------------------

# One .spv per table entry. <defs> is a single string so the rule stays one
# command; it is split back into arguments here.
#
# Each rule also DEPENDS on a per-variant command stamp. Ninja tracks the
# command line itself, but the default Unix Makefiles generator does not:
# without the stamp a -D, a PROBE/MAXW cache change, a different target env, a
# new glslc or a changed fixed flag leaves a stale .spv behind and silently
# ships the old kernel. The stamp holds the complete command (compiler and
# version, fixed flags, variant flags, source), and is written with
# file(GENERATE) so only a real command change touches it.
function(add_spv_variant out source defs)
    separate_arguments(flags UNIX_COMMAND "${defs}")

    set(spv "${VK_SPV_DIR}/${out}.spv")
    set(stamp "${VK_SPV_DIR}/${out}.spv.flags")
    set(command
        "${VK_GLSLC} ${VK_GLSLC_VERSION} -O -Werror --target-env=${VK_SPV_ENV} -fshader-stage=compute ${flags} -o ${spv} ${source} | ${Python3_EXECUTABLE} ${VSFEEL_TOOLS_DIR}/spirv_rte_half.py ${spv}")
    file(GENERATE OUTPUT "${stamp}" CONTENT "${command}\n")

    # -Werror: every variant is warning-free today, so a glslang warning is a
    # real signal rather than noise to scroll past.
    #
    # The post-step declares RoundingModeRTE 16 for the entry point of every
    # module that narrows to half: glslang emits a bare OpFConvert, which NVIDIA
    # lowers to a truncating conversion, and half output must round like the
    # references.
    add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${VK_SPV_DIR}"
        COMMAND "${VK_GLSLC}" -O -Werror --target-env=${VK_SPV_ENV} -fshader-stage=compute ${flags} -o "${spv}" "${source}"
        COMMAND "${Python3_EXECUTABLE}" "${VSFEEL_TOOLS_DIR}/spirv_rte_half.py" "${spv}"
        DEPENDS "${source}" "${stamp}" "${VK_GLSLC}"
                "${VSFEEL_TOOLS_DIR}/spirv_rte_half.py"
        VERBATIM)
    set(VK_SPV_OUTPUTS ${VK_SPV_OUTPUTS} "${spv}" PARENT_SCOPE)

    # Validate the module the compiler actually emitted, not the GLSL: it is the
    # only step that sees the capability / memory-model / type rules a driver may
    # enforce (spirv-val here rejects a 16-bit constant under a 16-bit-storage
    # module, which glslc accepts and RADV runs anyway).
    if(VK_SPIRV_VAL)
        set(val_stamp "${VK_SPV_DIR}/${out}.spv.validated")
        add_custom_command(
            OUTPUT "${val_stamp}"
            COMMAND "${VK_SPIRV_VAL}" --target-env ${VK_SPV_ENV} "${spv}"
            COMMAND "${CMAKE_COMMAND}" -E touch "${val_stamp}"
            DEPENDS "${spv}"
            VERBATIM)
        set(VK_SPV_VALIDATED ${VK_SPV_VALIDATED} "${val_stamp}" PARENT_SCOPE)
    endif()
endfunction()

if(VK_GLSLC)
    set(VK_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/vk_spv")
    set(VK_SPV_OUTPUTS)
    set(VK_SPV_VALIDATED)
    foreach(variant IN LISTS VK_VARIANTS)
        string(REPLACE "|" ";" variant_fields "${variant}")
        list(LENGTH variant_fields field_count)
        if(field_count LESS 2)
            message(FATAL_ERROR "malformed shader variant entry: ${variant}")
        endif()
        list(GET variant_fields 0 out)
        list(GET variant_fields 1 source)
        list(SUBLIST variant_fields 2 -1 defs)
        if(NOT EXISTS "${VSFEEL_SRC_DIR}/${source}")
            message(FATAL_ERROR "shader variant ${out}: missing src/${source}")
        endif()
        add_spv_variant("${out}" "${VSFEEL_SRC_DIR}/${source}" "${defs}")
    endforeach()

    # Part of the default build, so an invalid module cannot be compiled, linked
    # and tested before anyone notices. Skipped (not failed) without spirv-val.
    if(VK_SPIRV_VAL)
        message(STATUS "Shader SPIR-V validated with ${VK_SPIRV_VAL}")
    else()
        message(STATUS "spirv-val not found: shader SPIR-V validation disabled")
    endif()
else()
    message(FATAL_ERROR "glslc not found")
endif()

# spirv_binaries.h is a source of the plugin, so hanging the .spv and
# .validated rules off it keeps every shader rule in one target's build.make.
# A second target depending on the same .spv files (as shader-validate used to)
# made the Makefiles generator duplicate each glslc rule into both targets'
# sub-makes: `cmake --build --parallel` then ran glslc twice on one output, and
# spirv-val could read a half-written module ("Invalid SPIR-V magic number").
# The header waits on the validation stamps, which wait on the modules, so
# validation still gates the plugin build.
if(VK_SPIRV_VAL)
    set(VK_SPV_HEADER_DEPS ${VK_SPV_VALIDATED})
else()
    set(VK_SPV_HEADER_DEPS ${VK_SPV_OUTPUTS})
endif()
# Removing a variant changes the header's command line (the list shrinks), and
# Makefiles does not track that: stamp the argument list so the header is
# regenerated, not left with the removed variant's arrays.
set(VK_SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/spirv_binaries.h")
set(VK_SPV_HASH "${CMAKE_CURRENT_BINARY_DIR}/spirv_hash.h")
set(VK_SPV_HEADER_STAMP "${VK_SPV_HEADER}.args")
file(GENERATE OUTPUT "${VK_SPV_HEADER_STAMP}" CONTENT "${VK_SPV_OUTPUTS}\n")
add_custom_command(
    OUTPUT "${VK_SPV_HEADER}" "${VK_SPV_HASH}"
    COMMAND ${Python3_EXECUTABLE} "${VSFEEL_TOOLS_DIR}/gen_spirv_header.py"
            --out "${VK_SPV_HEADER}"
            --hash-out "${VK_SPV_HASH}"
            ${VK_SPV_OUTPUTS}
    DEPENDS ${VK_SPV_HEADER_DEPS}
            "${VK_SPV_HEADER_STAMP}"
            "${VSFEEL_TOOLS_DIR}/gen_spirv_header.py"
    VERBATIM)
set_source_files_properties("${VK_SPV_HEADER}" "${VK_SPV_HASH}"
    PROPERTIES GENERATED TRUE)

# NNEDI3 weights: link the raw blob straight into the binary so the 13.5 MB
# never passes through the compiler, and the wheel stays self-contained
# (reference/ is not shipped). Windows embeds it as an RCDATA resource that
# nnedi3.cpp reads with FindResource (see weights_blob()); everywhere else a
# generated assembly stub pulls the same file into read-only data with the
# assembler's .incbin. That needs no objcopy, which is what makes it work on
# macOS, and it is the assembler of the target toolchain, so the object's
# architecture follows the build without an objcopy target name to keep in step.
if(WIN32)
    configure_file("${VSFEEL_SRC_DIR}/filters/nnedi3/nnedi3_weights.bin"
                   "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin" COPYONLY)
    # Bare filename: the resource compiler runs with the build dir as its CWD.
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.rc"
         "NNEDI3_WEIGHTS RCDATA \"nnedi3_weights.bin\"\n")
    set(VSFEEL_WEIGHTS_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.rc")
else()
    enable_language(ASM)
    configure_file("${VSFEEL_SRC_DIR}/filters/nnedi3/nnedi3_weights.bin"
                   "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin" COPYONLY)
    # The labels spell the C symbols nnedi3.cpp declares: Mach-O prefixes a
    # leading underscore, ELF does not. .private_extern / .hidden keep the
    # 13.5 MB out of the shared library's dynamic symbol table.
    if(APPLE)
        set(VSFEEL_WEIGHTS_SECTION ".section __DATA,__const\n")
        set(VSFEEL_WEIGHTS_LABEL "_nnedi3_weights_bin_")
        set(VSFEEL_WEIGHTS_VISIBILITY ".private_extern")
    else()
        set(VSFEEL_WEIGHTS_SECTION ".section .rodata\n")
        set(VSFEEL_WEIGHTS_LABEL "nnedi3_weights_bin_")
        set(VSFEEL_WEIGHTS_VISIBILITY ".hidden")
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.S"
        "${VSFEEL_WEIGHTS_SECTION}"
        ".globl ${VSFEEL_WEIGHTS_LABEL}start\n"
        "${VSFEEL_WEIGHTS_VISIBILITY} ${VSFEEL_WEIGHTS_LABEL}start\n"
        "${VSFEEL_WEIGHTS_LABEL}start:\n"
        ".incbin \"${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin\"\n"
        ".globl ${VSFEEL_WEIGHTS_LABEL}end\n"
        "${VSFEEL_WEIGHTS_VISIBILITY} ${VSFEEL_WEIGHTS_LABEL}end\n"
        "${VSFEEL_WEIGHTS_LABEL}end:\n")
    # The stub only references the blob; the assembler reads it, so the build
    # system has to be told the dependency explicitly.
    set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.S"
        PROPERTIES GENERATED TRUE
                   OBJECT_DEPENDS "${VSFEEL_SRC_DIR}/filters/nnedi3/nnedi3_weights.bin")
    set(VSFEEL_WEIGHTS_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.S")
endif()

# Plugin
add_library(vsfeel SHARED
    src/core/vsfeel.cpp
    src/filters/bilateral/bilateral.cpp
    src/filters/bm3d/bm3d.cpp
    src/filters/box/box.cpp
    src/filters/deband/deband.cpp
    src/filters/gaussblur/gaussblur.cpp
    src/filters/dfttest/dfttest.cpp
    src/filters/nlmeans/nlmeans.cpp
    src/filters/wnnm/wnnm.cpp
    src/filters/eedi3/eedi3.cpp
    src/filters/nnedi3/nnedi3.cpp
    src/filters/repair/repair.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/spirv_binaries.h"
    "${CMAKE_CURRENT_BINARY_DIR}/spirv_hash.h"
    ${VSFEEL_WEIGHTS_SOURCE})
configure_common(vsfeel)

# Target-level alias for tools/lint.sh: the shader rules live in the plugin
# target (see the spirv_binaries.h comment above), so this only orders the two
# and never re-declares a .spv output.
if(VK_SPIRV_VAL)
    add_custom_target(shader-validate)
    add_dependencies(shader-validate vsfeel)
endif()

if(WIN32)
    # The manifest above names the plugin "vsfeel", so the file must be
    # vsfeel.dll: MinGW would otherwise emit libvsfeel.dll and the host would
    # never find it.
    set_target_properties(vsfeel PROPERTIES PREFIX "")
endif()
# AVX2 is x86-only, and nothing here uses its intrinsics, so an ARM target
# builds the portable code instead. On by default for local builds (every other
# processor this builds for is x86-64, and an unrecognized CMAKE_SYSTEM_PROCESSOR
# on MinGW must not silently drop the flag); the wheel hook passes this OFF
# because the wheel tag cannot express an AVX2 requirement.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" VSFEEL_PROCESSOR)
option(VSFEEL_AVX2 "Compile the host code with AVX2 (x86-64 only)" ON)
if(VSFEEL_PROCESSOR MATCHES "^(arm|aarch64)")
    set(VSFEEL_AVX2 OFF)
endif()
message(STATUS "AVX2 host code: ${VSFEEL_AVX2}")

if(MSVC)
    # The sources are UTF-8 with non-ASCII punctuation in comments and messages.
    target_compile_options(vsfeel PRIVATE /utf-8 /EHsc)
    if(VSFEEL_AVX2)
        target_compile_options(vsfeel PRIVATE /arch:AVX2)
    endif()
else()
    if(VSFEEL_AVX2)
        target_compile_options(vsfeel PRIVATE -mavx2)
    endif()
    # Keep everything internal; the plugin only needs to export
    # VapourSynthPluginInit2 (VS_EXTERNAL_API marks it).
    target_compile_options(vsfeel PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif()
# Build the plugin with a real warning baseline so defects do not accumulate.
# -Wmissing-field-initializers is deliberately excluded: vsfeel.h silences it
# for the Vulkan/VapourSynth designated-initializer convention.
# The tree is warning-free today; VSFEEL_WERROR turns the baseline into a gate
# for CI, where a new warning should stop the job rather than scroll past. Off
# by default so a compiler upgrade does not break a local build mid-edit.
option(VSFEEL_WERROR "Treat host compiler warnings as errors" OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vsfeel PRIVATE
        -Wall -Wextra -Wshadow -Wno-missing-field-initializers)
    if(VSFEEL_WERROR)
        target_compile_options(vsfeel PRIVATE -Werror)
    endif()
endif()
# Keep the host's EEDI3 vcheck LDS fit check in step with the -DMAXW the shader
# was compiled with (defined above, in the EEDI3 shader block), and the host's
# GaussBlur small-path tile math in step with the fused kernel's -DVRT.
target_compile_definitions(vsfeel PRIVATE EEDI3_MAXW_LDS=${EEDI3_MAXW}
    VSFEEL_GAUSS_BLK_X=${VSFEEL_GAUSS_BLK_X}
    VSFEEL_GAUSS_BLK_Y=${VSFEEL_GAUSS_BLK_Y}
    VSFEEL_GAUSS_VRT=${VSFEEL_GAUSS_VRT})
# The core's Vulkan device is reached through VSAPI::getVulkanAPI, which exists
# only from API 4.3 on (R80). Defined for every TU so no include order can
# silently drop the plugin back to API 4.0.
target_compile_definitions(vsfeel PRIVATE VS_USE_API_43)
if(WIN32 AND NOT MSVC)
    # Link the MinGW runtime statically: a plugin that needs libstdc++-6.dll,
    # libgcc_s_seh-1.dll and libwinpthread-1.dll is not loadable by a stock
    # VapourSynth install. -s drops the symbol table from the release DLL.
    target_link_options(vsfeel PRIVATE -static-libgcc -static-libstdc++ -static -s)
    # fesetenv.o (libmingwex) now refers to __mingw_fe_dfl_env, which
    # libmingw32's embedded CRT_fp10.o defines. GNU ld scans libmingw32 before
    # libmingwex pulls fesetenv.o and never rescans it, so a shared library has
    # to ask for the symbol up front.
    target_link_options(vsfeel PRIVATE -Wl,--undefined=__mingw_fe_dfl_env)
endif()
target_link_libraries(vsfeel PRIVATE Vulkan::Headers)
# The filters reach the shared plumbing and device data with a bare
# #include "vsfeel.h", so the core directory is the include root.
target_include_directories(vsfeel PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core")

# Config header
configure_file(src/core/config.h.in config.h)
include_directories(${CMAKE_CURRENT_BINARY_DIR})

# VapourSynth discovery & installation
find_package(PkgConfig QUIET MODULE)

# Packaging override: when set (e.g. by hatch_build.py), artifacts are
# installed to this relative directory instead of the live VapourSynth
# plugin directory, regardless of whether vapoursynth is importable.
# STRING, not PATH: PATH cache entries are canonicalized to absolute,
# which would bypass CMAKE_INSTALL_PREFIX at install time.
set(VSFEEL_INSTALL_DIR "" CACHE STRING "Relative plugin staging directory")

set(VS_PLUGIN_DIR "")

# An explicit -DVS_INCLUDE_DIR wins over discovery. A dev venv ships the headers
# of the VapourSynth the plugin will actually run under, and pkg-config would
# otherwise silently pin the build to the distribution's copy instead (a
# different release, since the venv installs its own vapoursynth wheel).
set(VS_INCLUDE_DIR "" CACHE PATH "Path to VapourSynth headers (containing VapourSynth4.h)")

if(VS_INCLUDE_DIR)
    message(STATUS "Using VapourSynth headers from ${VS_INCLUDE_DIR} (explicit)")
    target_include_directories(vsfeel PRIVATE "${VS_INCLUDE_DIR}")
else()
    if(PKG_CONFIG_FOUND)
        pkg_search_module(VS vapoursynth)
    endif()

    if(VS_FOUND)
        message(STATUS "Found VapourSynth R${VS_VERSION}")
        target_include_directories(vsfeel PRIVATE ${VS_INCLUDE_DIRS})
    else()
        # No pkg-config, which is the norm on Windows and in manylinux build
        # containers. The vapoursynth package ships its own CLI that knows where
        # its headers are, and it is on PATH in an isolated build environment.
        execute_process(
            COMMAND vapoursynth get-include
            OUTPUT_VARIABLE _vs_cli_include
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_vs_cli_include AND EXISTS "${_vs_cli_include}/VapourSynth4.h")
            set(VS_INCLUDE_DIR "${_vs_cli_include}" CACHE PATH
                "Path to VapourSynth headers (containing VapourSynth4.h)" FORCE)
        endif()
        if(NOT VS_INCLUDE_DIR)
            # Fallback for when that CLI is not on PATH: ask the interpreter CMake
            # found, though it may not be the one the build environment installed
            # the headers into.
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                    "import os, vapoursynth; print(os.path.join(os.path.dirname(vapoursynth.__file__), 'include'))"
                OUTPUT_VARIABLE _vs_py_include
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(_vs_py_include AND EXISTS "${_vs_py_include}/VapourSynth4.h")
                set(VS_INCLUDE_DIR "${_vs_py_include}" CACHE PATH
                    "Path to VapourSynth headers (containing VapourSynth4.h)" FORCE)
            endif()
        endif()
        if(NOT VS_INCLUDE_DIR)
            message(FATAL_ERROR
                "VapourSynth headers not found. Install the vapoursynth Python "
                "package or configure with -DVS_INCLUDE_DIR=<dir containing VapourSynth4.h>")
        endif()
        message(STATUS "Using VapourSynth headers from ${VS_INCLUDE_DIR}")
        target_include_directories(vsfeel PRIVATE "${VS_INCLUDE_DIR}")
    endif()
endif()

# Where the running VapourSynth loads plugins from. Skipped when the packaging
# override is set: that staging directory is relative on purpose, so it has to
# go through CMAKE_INSTALL_PREFIX.
if(NOT VSFEEL_INSTALL_DIR)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import vapoursynth; print(vapoursynth.get_plugin_dir())"
        OUTPUT_VARIABLE VS_PLUGIN_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    string(STRIP "${VS_PLUGIN_DIR}" VS_PLUGIN_DIR)
endif()

# The packaging override wins over the live plugin directory, and RUNTIME is
# what installs the DLL on Windows (LIBRARY alone installs nothing there).
if(VSFEEL_INSTALL_DIR)
    set(_vsfeel_install_dir "${VSFEEL_INSTALL_DIR}")
elseif(VS_PLUGIN_DIR)
    set(_vsfeel_install_dir "${VS_PLUGIN_DIR}/vsfeel")
else()
    set(_vsfeel_install_dir "")
endif()

if(_vsfeel_install_dir)
    install(TARGETS vsfeel
            LIBRARY DESTINATION "${_vsfeel_install_dir}"
            RUNTIME DESTINATION "${_vsfeel_install_dir}")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vk/manifest.vs" DESTINATION "${_vsfeel_install_dir}")
else()
    # Isolated build environments (pip/pdm-build) can import no vapoursynth
    # module; stage into <prefix>/lib|bin with the manifest beside the library
    # so packaging hooks can collect the pair.
    if(WIN32)
        set(_vsfeel_fallback_dest bin)
    else()
        set(_vsfeel_fallback_dest lib)
    endif()
    install(TARGETS vsfeel LIBRARY DESTINATION "${_vsfeel_fallback_dest}"
            RUNTIME DESTINATION "${_vsfeel_fallback_dest}")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vk/manifest.vs"
            DESTINATION "${_vsfeel_fallback_dest}")
endif()
