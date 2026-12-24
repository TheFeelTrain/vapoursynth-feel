# Retinex: the passes that read or write a frame plane exist per element type,
# the ones between the filter's own buffers once.
foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(entry stat coarse fine apply)
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "retinex_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/retinex.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
endforeach()
foreach(entry fold small rows reduce select)
    string(TOUPPER "${entry}" entry_define)
    list(APPEND VK_VARIANTS
        "retinex_${entry}|${CMAKE_CURRENT_LIST_DIR}/retinex.comp|-DIO_F32 -DENTRY_${entry_define}")
endforeach()
