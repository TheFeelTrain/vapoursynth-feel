# Motion filters. The plane layout and the arguments are specialization constants.
#
# Degrain's render kernel exists per sample type and tile: 4x4
# samples, or 2x2 where half a block of the plane is only 2 wide or high.
foreach(entry count weight)
    string(TOUPPER "${entry}" entry_define)
    list(APPEND VK_VARIANTS
        "degrain_${entry}|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_${entry_define}")
endforeach()
foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(tile 4 2)
        list(APPEND VK_VARIANTS
            "degrain_${io}_${tile}x${tile}|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_RENDER -DIO_${io_define} -DTILE=${tile}")
    endforeach()
endforeach()
# Super: the half-pel planes of luma, of U and V together, and a coarser level.
foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "super_${io}_luma|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_PLANES -DIO_${io_define} -DTILE=4"
        "super_${io}_chroma|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_PLANES -DIO_${io_define} -DTILE=2"
        "super_${io}_level|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_LEVEL -DIO_${io_define}")
endforeach()
