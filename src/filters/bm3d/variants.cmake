# BM3D: an estimation kernel (float ring and float estimate stacks at every
# input depth, so no io variant), an aggregation kernel per destination sample
# type (u16, f16, f32), a copy-and-widen kernel per 2-byte input type, and a
# _cas estimation variant with the accumulation on atomicCompSwap for devices
# without buffer float atomics; see src/filters/bm3d/bm3d.comp.
list(APPEND VK_VARIANTS
    "bm3d|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|"
    "bm3d_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DONE_PLANE"
    "bm3d_lds|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DPATCH_LDS"
    "bm3d_lds_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DPATCH_LDS -DONE_PLANE"
    "bm3d_cas|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS"
    "bm3d_cas_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS -DONE_PLANE"
    "bm3d_cas_lds|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS -DPATCH_LDS"
    "bm3d_cas_lds_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DNO_FLOAT_ATOMICS -DPATCH_LDS -DONE_PLANE"
    # The match/filter split (VSFEEL_BM3D_SPLIT_KERNEL): the search half writes
    # each group to a buffer and the filter half reads it. The matcher needs
    # neither ONE_PLANE nor the atomics arm (it touches no estimate stack) and
    # the filter needs no PATCH_LDS (it reads no reference patch), so the pair
    # costs six variants rather than sixteen.
    "bm3d_match|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_MATCH"
    "bm3d_match_lds|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS"
    # The four-candidate window shape (GR4_ROW in src/filters/bm3d/bm3d.comp)
    # builds with either reference patch arm.
    "bm3d_match_lds_m4|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS -DMATCH_GRP4"
    "bm3d_match_m4|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_MATCH -DMATCH_GRP4"
    # The warp-per-block search (VSFEEL_BM3D_MATCH_WARP): one 32-lane warp per
    # reference block. Only the split search build has it, because the estimate
    # half is still eight lanes per group.
    "bm3d_match_lds_w|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_MATCH -DPATCH_LDS -DMATCH_WARP"
    "bm3d_lds_m4|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DPATCH_LDS -DMATCH_GRP4"
    "bm3d_lds_m4_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DPATCH_LDS -DMATCH_GRP4 -DONE_PLANE"
    "bm3d_m4|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DMATCH_GRP4"
    "bm3d_m4_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DMATCH_GRP4 -DONE_PLANE"
    "bm3d_filter|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER"
    "bm3d_filter_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DONE_PLANE"
    # The estimate group staged in shared memory (VSFEEL_BM3D_EST_LDS).
    "bm3d_filter_lds|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DEST_LDS"
    "bm3d_filter_lds_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DONE_PLANE"
    # Without a Wiener guide the reference group is dead weight, and dropping it
    # halves the group's shared memory (6 -> 12 CTAs per SM): the basic stage
    # always takes this one.
    "bm3d_filter_lds_nw|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DEST_NO_WIENER"
    "bm3d_filter_lds_nw_1plane|${CMAKE_CURRENT_LIST_DIR}/bm3d.comp|-DSPLIT_FILTER -DEST_LDS -DEST_NO_WIENER -DONE_PLANE"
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
