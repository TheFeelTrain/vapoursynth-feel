# WNNM. Kernels that accumulate have a second arm, NO_FLOAT_ATOMICS, for devices
# without buffer float atomics.
foreach(arm "" "_cas")
    set(cas "")
    if(arm)
        set(cas " -DNO_FLOAT_ATOMICS")
    endif()
    list(APPEND VK_VARIANTS
        # Groups of up to SIZE patches, SHARE lanes each.
        "wnnm_group8${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm_group.comp|-DSIZE=8 -DSHARE=4${cas}"
        "wnnm_group8_wide${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm_group.comp|-DSIZE=8 -DSHARE=8${cas}"
        "wnnm_group16${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm_group.comp|-DSIZE=16 -DSHARE=8${cas}"
        # Groups above 8, one thread per matrix row: in one 32-lane subgroup, or
        # through shared memory on a device that has none.
        "wnnm_rows${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_ROWS -DWG=32${cas}"
        "wnnm_rows_shared${arm}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_ROWS -DSHARED_ROWS -DWG=32${cas}")
endforeach()
# The finish store is the only depth-specific kernel: -DIO_U16/-DIO_F16 store
# the clip's sample type, and the copy kernel widens a 2-byte plane into the
# f32 conversion ring.
list(APPEND VK_VARIANTS
    "wnnm_finish|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH"
    "wnnm_finish_u16|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH -DIO_U16"
    "wnnm_finish_f16|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_FINISH -DIO_F16")
list(APPEND VK_VARIANTS
    # Blocks up to 8x8 and groups up to 8 or 16, a block per 32-lane subgroup.
    "wnnm_match8|${CMAKE_CURRENT_LIST_DIR}/wnnm_match.comp|-DKEEP=8"
    "wnnm_match16|${CMAKE_CURRENT_LIST_DIR}/wnnm_match.comp|-DKEEP=16"
    # The temporal matcher for the rest: a block per workgroup of 32 threads, or
    # 64 with one candidate per lane on a 64-lane device.
    "wnnm_match_wg32|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_MATCH -DWG=32"
    "wnnm_match_wg64|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_MATCH -DWG=64 -DTFULL=64"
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
            # A block of 8 with a step of 4, which G 4 takes.
            if(g EQUAL 2 AND s EQUAL 2)
                continue()
            endif()
            list(APPEND VK_VARIANTS
                "wnnm_tile_g${g}_r${r}_s${s}|${CMAKE_CURRENT_LIST_DIR}/wnnm_match.comp|-DTILE_G=${g} -DTILE_R=${r} -DTILE_S=${s}")
        endforeach()
    endforeach()
endforeach()
