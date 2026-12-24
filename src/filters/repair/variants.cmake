# Repair: one module per element type. The mode is a specialization constant.
set(VK_REPAIR_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_REPAIR_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "repair_${io}|${CMAKE_CURRENT_LIST_DIR}/repair.comp|-DIO_${io_define}")
endforeach()
