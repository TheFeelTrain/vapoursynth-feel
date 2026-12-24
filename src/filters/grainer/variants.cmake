# Grainer: per element type, one pass for a grain layer of the clip's size, one that
# scales it, and one for the average of the luma.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "grainer_${io}|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define}"
        "grainer_${io}_scaled|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DSCALED"
        "grainer_${io}_average|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DENTRY_AVERAGE")
endforeach()
