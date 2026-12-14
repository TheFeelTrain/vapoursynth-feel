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
foreach(io IN LISTS VK_GAUSS_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_GAUSS_ENTRIES ${entry_i} entry)
        list(GET VK_GAUSS_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_VARIANTS
            "gaussblur_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/gaussblur.comp|-DIO_${io_define} ${entry_def}")
    endforeach()
endforeach()
