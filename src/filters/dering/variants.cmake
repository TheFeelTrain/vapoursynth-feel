# Dering: the passes that read or write a frame plane exist per element type.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(entry mask filter)
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "dering_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/dering.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
endforeach()
list(APPEND VK_VARIANTS
    "dering_join|${CMAKE_CURRENT_LIST_DIR}/dering.comp|-DIO_U16 -DENTRY_JOIN")
