# Hysteresis: the passes that read or write a frame plane exist per sample size.
foreach(bits 8 16 32)
    foreach(entry mark write)
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "hysteresis_${bits}_${entry}|${CMAKE_CURRENT_LIST_DIR}/hysteresis.comp|-DIO_BITS=${bits} -DENTRY_${entry_define}")
    endforeach()
endforeach()
list(APPEND VK_VARIANTS
    "hysteresis_join|${CMAKE_CURRENT_LIST_DIR}/hysteresis.comp|-DIO_BITS=8 -DENTRY_JOIN")
