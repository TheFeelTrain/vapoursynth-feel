# DeblockQED: one kernel per sample type; see src/filters/deblock/deblock.comp.
foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "deblock_${io}|${CMAKE_CURRENT_LIST_DIR}/deblock.comp|-DIO_${io_define}")
endforeach()
