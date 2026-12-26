# Repair: one module per element type. The mode is a specialization constant.
set(VK_REPAIR_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_REPAIR_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "repair_${io}|${CMAKE_CURRENT_LIST_DIR}/repair.comp|-DIO_${io_define}")
endforeach()
# RemoveGrain is the same kernel with other modes.
foreach(io "u8" "u16" "f16" "f32")
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "repair_${io}_grain|${CMAKE_CURRENT_LIST_DIR}/repair.comp|-DIO_${io_define} -DREMOVE_GRAIN")
endforeach()
# Median with a radius of 1 is a mode of RemoveGrain.
foreach(io "u8" "u16" "f16" "f32")
    string(TOUPPER "${io}" io_define)
    foreach(radius 2 3)
        list(APPEND VK_VARIANTS
            "repair_${io}_median${radius}|${CMAKE_CURRENT_LIST_DIR}/median.comp|-DIO_${io_define} -DRADIUS=${radius}")
    endforeach()
endforeach()
