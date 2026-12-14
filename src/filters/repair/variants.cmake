# Repair: one module per element type and per neighbourhood shape (with and
# without the centre cell). The rank is a specialization constant, so the four
# order statistics each shape serves need no extra module.
set(VK_REPAIR_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_REPAIR_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "repair_${io}|${CMAKE_CURRENT_LIST_DIR}/repair.comp|-DIO_${io_define} -DINCLUDE_CENTER"
        "repair_${io}_nocenter|${CMAKE_CURRENT_LIST_DIR}/repair.comp|-DIO_${io_define}")
endforeach()
