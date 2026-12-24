foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(entry halo mask clamp)
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "dehalo_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/dehalo.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
endforeach()
