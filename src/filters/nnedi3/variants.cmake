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
foreach(io IN LISTS VK_NNEDI3_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "nnedi3_${io}_prescreen|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PRESCREEN"
        "nnedi3_${io}_predict|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DSHSTRIDE=256u"
        "nnedi3_${io}_predict_n4|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=288u"
        "nnedi3_${io}_predict_n4m|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=192u"
        "nnedi3_${io}_predict_n4s|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPXP=4 -DSHSTRIDE=64u"
        "nnedi3_${io}_keep|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_KEEP")
endforeach()
# The packed half predictor (needs shaderFloat16, chosen at creation when the
# device reports it): one predict module at PXP=4 and the matching prescreen,
# whose indirect group size is the predictor's 4 pixels per subgroup. Its
# f16vec4 tile is 4 x 288 x 8 B = 9 KiB, which covers every network.
list(APPEND VK_VARIANTS
    "nnedi3_f16_prescreen16|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_F16 -DPRED16=1 -DENTRY_PRESCREEN"
    "nnedi3_f16_predict16|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_F16 -DPRED16=1 -DENTRY_PREDICT -DSHSTRIDE=288u")
