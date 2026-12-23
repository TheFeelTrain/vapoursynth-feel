# WNNM: one group kernel per LDS eigen-workspace size (q = min(bs^2, gs) picks
# 8/16/32), per eigen precision (f64 as the reference, f32 for devices without
# shaderFloat64) and per matcher workgroup width, plus the flat num/den finish
# kernel. NO_FLOAT_ATOMICS is a second arm of the group kernel for devices
# without buffer float atomics. The group kernel owns one reference block per
# workgroup: 32 threads (one RDNA3 wave, the measured configuration) or 64 with
# one candidate per lane (a 64-lane device, where 32 would leave half a wave
# idle), so TFULL doubles with the width.
set(VK_WNNM_QMAX 8 16 32)
foreach(qmax IN LISTS VK_WNNM_QMAX)
    list(APPEND VK_VARIANTS
        "wnnm_group_q${qmax}_wg32|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=32"
        "wnnm_group_q${qmax}_wg32_cas|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=32 -DNO_FLOAT_ATOMICS"
        # A group too wide for the split estimate still reads its matches from
        # the per-centre record (NOMATCH), so the matcher can be cached for it.
        "wnnm_group_q${qmax}_wg32_nm|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DNOMATCH -DWG=32"
        "wnnm_group_q${qmax}_wg32_nm_cas|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DNOMATCH -DWG=32 -DNO_FLOAT_ATOMICS"
        "wnnm_group_q${qmax}_wg64|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=64 -DTFULL=64"
        "wnnm_group_q${qmax}_wg64_cas|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DWG=64 -DTFULL=64 -DNO_FLOAT_ATOMICS"
        "wnnm_group_q${qmax}_wg64_nm|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DNOMATCH -DWG=64 -DTFULL=64"
        "wnnm_group_q${qmax}_wg64_nm_cas|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=${qmax} -DNOMATCH -DWG=64 -DTFULL=64 -DNO_FLOAT_ATOMICS")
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
    # The temporal matcher: the fused kernel up to the selection, which it
    # publishes for the split estimate instead of estimating inline.
    "wnnm_group_q8_mo|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=8 -DMATCH_ONLY -DWG=32"
    "wnnm_group_q8_mo64|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=8 -DMATCH_ONLY -DWG=64 -DTFULL=64"
    "wnnm_group_q8_mo4|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GROUP -DQMAX=8 -DMATCH_ONLY -DWG=128 -DCOH=4"
    # The split estimate (radius 0, group_size <= 8): Gram, eigen step, scatter.
    "wnnm_gram|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_GRAM -DQMAX=8 -DWG=128"
    "wnnm_solve|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SOLVE -DQMAX=8 -DWG=256"
    "wnnm_apply|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_APPLY -DQMAX=8 -DWG=128"
    "wnnm_apply_cas|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_APPLY -DQMAX=8 -DWG=128 -DNO_FLOAT_ATOMICS"
    # The fused spatial matcher (radius 0): one 32-lane subgroup per group, 128
    # threads of any subgroup width sharing one staged window, and the same
    # reading the plane for a window that does not fit in shared memory.
    "wnnm_spatial|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DQMAX=8 -DWG=32"
    "wnnm_spatial_wide|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DQMAX=8 -DWG=128"
    "wnnm_spatial_far|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_SPATIAL -DQMAX=8 -DWG=128 -DNO_WINDOW"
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
                "wnnm_tile_g${g}_r${r}_s${s}|${CMAKE_CURRENT_LIST_DIR}/wnnm.comp|-DENTRY_TILE -DQMAX=8 -DTILE_G=${g} -DTILE_R=${r} -DTILE_S=${s} -DWG=256")
        endforeach()
    endforeach()
endforeach()
