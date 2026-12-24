# EdgeCleaner: one module per element type, and one that shrinks the warp's mask for
# the chroma. Everything else is a specialization constant.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "edging_${io}|${CMAKE_CURRENT_LIST_DIR}/edging.comp|-DIO_${io_define}")
endforeach()
list(APPEND VK_VARIANTS
    "edging_shrink|${CMAKE_CURRENT_LIST_DIR}/edging.comp|-DIO_U16 -DENTRY_SHRINK"
    "edging_shrink_float|${CMAKE_CURRENT_LIST_DIR}/edging.comp|-DIO_F32 -DENTRY_SHRINK")
