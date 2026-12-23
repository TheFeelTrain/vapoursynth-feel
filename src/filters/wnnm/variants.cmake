# WNNM. Kernels that accumulate have a second arm, NO_FLOAT_ATOMICS, for devices
# without buffer float atomics.
foreach(arm "" "_cas")
    set(cas "")
    if(arm)
        set(cas " -DNO_FLOAT_ATOMICS")
    endif()
    list(APPEND VK_VARIANTS
        "wnnm_apply${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_APPLY -DWG=128${cas}"
        # Groups above 8, one thread per matrix row: in one 32-lane subgroup, or
        # through shared memory on a device that has none.
        "wnnm_rows${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_ROWS -DWG=32${cas}"
        "wnnm_rows_shared${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_ROWS -DSHARED_ROWS -DWG=32${cas}")
endforeach()
# The finish kernel sums the BS x BS block window around each pixel from a
# shared window sized for the largest block this variant accepts (-DBSMAX); the
# host picks the class from block_size (finish_bsmax in
# src/filters/wnnm/wnnm.cpp), so the common 8x8 block keeps the small window.
# The finish store is the only depth-specific kernel: -DIO_U16/-DIO_F16 store
# the clip's sample type, and the copy kernel widens a 2-byte plane into the
# f32 conversion ring.
set(VK_WNNM_BSMAX 8 16 32 64)
foreach(bsmax IN LISTS VK_WNNM_BSMAX)
    list(APPEND VK_VARIANTS
        "wnnm_finish${bsmax}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH -DBSMAX=${bsmax}"
        "wnnm_finish${bsmax}_u16|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH -DIO_U16 -DBSMAX=${bsmax}"
        "wnnm_finish${bsmax}_f16|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH -DIO_F16 -DBSMAX=${bsmax}")
endforeach()
list(APPEND VK_VARIANTS
    # The temporal matcher owns one reference block per workgroup: 32 threads
    # (one RDNA3 wave, the measured configuration), 64 with one candidate per
    # lane on a 64-lane device, or four blocks as 32-lane subgroups.
    "wnnm_match_wg32|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_MATCH -DWG=32"
    "wnnm_match_wg64|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_MATCH -DWG=64 -DTFULL=64"
    "wnnm_match_coh4|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_MATCH -DWG=128 -DCOH=4"
    # The split estimate (group_size <= 8): Gram and eigen step, with the apply
    # above.
    "wnnm_gram|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GRAM -DWG=128"
    "wnnm_solve|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SOLVE -DWG=256"
    # The spatial matcher (radius 0): one 32-lane subgroup per group, 128
    # threads of any subgroup width sharing one staged window, and the same
    # reading the plane for a window that does not fit in shared memory.
    "wnnm_spatial|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DWG=32"
    "wnnm_spatial_wide|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DWG=128"
    "wnnm_spatial_far|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DWG=128 -DNO_WINDOW"
    "wnnm_copy_u16|${CMAKE_CURRENT_LIST_DIR}/wnnm_copy.comp|-DIO_U16"
    "wnnm_copy_f16|${CMAKE_CURRENT_LIST_DIR}/wnnm_copy.comp|-DIO_F16")

# The tiled spatial matcher for overlapping blocks: G is the tile side in
# pixels, R the block side in tiles and S the reference step in tiles. Only
# combinations with a shared tile grid (G divides block and step, R and S in
# the supported register shapes, and the step at most half the block) are built.
foreach(g 2 3 4)
    foreach(r 2 3 4)
        math(EXPR last_s "${r} / 2")
        foreach(s RANGE 1 ${last_s})
            list(APPEND VK_VARIANTS
                "wnnm_tile_g${g}_r${r}_s${s}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_TILE -DTILE_G=${g} -DTILE_R=${r} -DTILE_S=${s} -DWG=256")
        endforeach()
    endforeach()
endforeach()
