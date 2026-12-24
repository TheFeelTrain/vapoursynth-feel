# AWarp and AWarpSharp: a module per element type for each of awarp.comp's entry points.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "awarp_${io}|${CMAKE_CURRENT_LIST_DIR}/awarp.comp|-DIO_${io_define}"
        "awarp_shrink_${io}|${CMAKE_CURRENT_LIST_DIR}/awarp.comp|-DIO_${io_define} -DENTRY_SHRINK"
        "awarp_sharp_${io}|${CMAKE_CURRENT_LIST_DIR}/awarp.comp|-DIO_${io_define} -DENTRY_SHARP")
endforeach()
