# BM3D: an estimation kernel (float ring and float estimate stacks at every
# input depth, so no io variant), an aggregation kernel per destination sample
# type (u16, f16, f32), a copy-and-widen kernel per 2-byte input type, and a
# _cas estimation variant with the accumulation on atomicCompSwap for devices
# without buffer float atomics; see src/filters/bm3d/bm3d.comp.
list(APPEND VK_VARIANTS
    "bm3d|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|"
    "bm3d_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DONE_PLANE"
    "bm3d_cas|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS"
    "bm3d_cas_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS -DONE_PLANE"
    # The split (VSFEEL_BM3D_SPLIT_KERNEL): the matcher writes each group to a
    # buffer and the filter build of bm3d.comp reads it. The matcher touches no
    # accumulator, so it only varies in how many origins it measures side by side.
    "bm3d_match|${CMAKE_CURRENT_LIST_DIR}/bm3d_match.comp|"
    "bm3d_match_14|${CMAKE_CURRENT_LIST_DIR}/bm3d_match.comp|-DTILE=14"
    "bm3d_match_18|${CMAKE_CURRENT_LIST_DIR}/bm3d_match.comp|-DTILE=18"
    "bm3d_filter|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER"
    "bm3d_filter_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DONE_PLANE"
    "bm3d_filter_cas|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DNO_FLOAT_ATOMICS"
    "bm3d_filter_cas_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DNO_FLOAT_ATOMICS -DONE_PLANE"
    "bm3d_agg_f32|${CMAKE_CURRENT_LIST_DIR}/bm3d_agg.comp|-DIO_F32"
    "bm3d_agg_u16|${CMAKE_CURRENT_LIST_DIR}/bm3d_agg.comp|-DIO_U16"
    "bm3d_agg_f16|${CMAKE_CURRENT_LIST_DIR}/bm3d_agg.comp|-DIO_F16"
    "bm3d_copy_u16|${CMAKE_CURRENT_LIST_DIR}/bm3d_copy.comp|-DIO_U16"
    "bm3d_copy_f16|${CMAKE_CURRENT_LIST_DIR}/bm3d_copy.comp|-DIO_F16"
    # RGB is filtered in mawen's opponent space, like the references: the input
    # conversion writes one OPP plane into the ring, the output one writes an
    # RGB plane from the three normalized OPP planes.
    "bm3d_opp_in_u16|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_U16"
    "bm3d_opp_in_f16|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_F16"
    "bm3d_opp_in_f32|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_RGB2OPP -DIO_F32"
    "bm3d_opp_out_u16|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_U16"
    "bm3d_opp_out_f16|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_F16"
    "bm3d_opp_out_f32|${CMAKE_CURRENT_LIST_DIR}/bm3d_opp.comp|-DENTRY_OPP2RGB -DIO_F32")
