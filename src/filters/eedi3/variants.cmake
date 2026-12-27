# EEDI3: row kernel (one 32-lane WG per interp row, subgroup-register DP
# with shuffles) + vcheck kernels (a WG per row, or a single one that walks
# down the rows, for the tests), per io
# variant (u16, f16, f32). The row kernel needs subgroup ops + the
# Vulkan memory model, so SPIR-V 1.3+ is required.
# The io list is local because the other filters' kernels would fall through to their u16
# branch under -DIO_F16.
set(VK_EEDI3_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_EEDI3_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "eedi3_${io}_row|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_ROW"
        "eedi3_${io}_vcheck|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_VCHECK"
        "eedi3_${io}_vcheck_para|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_VCHECK -DVCHECK_PARA"
        # helper kernels: hp's half-pel precompute, the empty-row vcheck copy and
        # the assemble/transpose passes (fixed local size, no subgroup ops).
        "eedi3_${io}_hpfill|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_HPFILL"
        "eedi3_${io}_vcopy|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_VCOPY"
        "eedi3_${io}_blit|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_BLIT"
        "eedi3_${io}_xpose|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_XPOSE"
        "eedi3_${io}_compose|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_COMPOSE"
        "eedi3_${io}_assemblev|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DIO_${io_define} -DENTRY_ASSEMBLEV")
endforeach()

# EEDI3 mask preparation: one variant per mask element format (the mask plane is
# read straight out of the core's GPU frame, so its type is compile-time), and
# per source layout for the dilate kernel (raw plane vs the packed transposed
# predicate matrix ENTRY_MASKPACK writes). These do not depend on the io depth.
foreach(mbits IN ITEMS 8 16 32)
    list(APPEND VK_VARIANTS
        "eedi3_maskpack_${mbits}|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKPACK -DMASK_BITS=${mbits}"
        "eedi3_maskdilate_${mbits}_raw|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKDILATE -DMASK_BITS=${mbits} -DMASK_TRANS=0"
        "eedi3_maskdilate_${mbits}_tr|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKDILATE -DMASK_BITS=${mbits} -DMASK_TRANS=1")
endforeach()
# A half mask is a float mask: the same nonzero predicate as f32, read from a
# native float16_t element so no conversion node is inserted.
list(APPEND VK_VARIANTS
    "eedi3_maskpack_f16|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKPACK -DMASK_HALF=1"
    "eedi3_maskdilate_f16_raw|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKDILATE -DMASK_HALF=1 -DMASK_TRANS=0"
    "eedi3_maskdilate_f16_tr|${CMAKE_CURRENT_LIST_DIR}/eedi3.comp|-DENTRY_MASKDILATE -DMASK_HALF=1 -DMASK_TRANS=1")
