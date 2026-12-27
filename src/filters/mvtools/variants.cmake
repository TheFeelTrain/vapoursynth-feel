# Motion filters: one module per step and sample type. The grid, the plane layout
# and the arguments are specialization constants.
set(VK_MOTION_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_MOTION_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry "check" "refine" "predict" "global" "search" "finish")
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "motion_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/analyse.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
    foreach(entry "window" "settle" "rows")
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "motion_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/analyse_small.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
    list(APPEND VK_VARIANTS
        "motion_${io}_settle_coarse|${CMAKE_CURRENT_LIST_DIR}/analyse_small.comp|-DIO_${io_define} -DENTRY_SETTLE -DCOARSE")
endforeach()
# Degrain's render kernel exists per sample type and tile: 4x4
# samples, or 2x2 where half a block of the plane is only 2 wide or high. The general
# one does what they cannot, and Compensate is a variant of it.
foreach(entry count weight)
    string(TOUPPER "${entry}" entry_define)
    list(APPEND VK_VARIANTS
        "degrain_${entry}|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_${entry_define}")
endforeach()
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(tile 4 2)
        list(APPEND VK_VARIANTS
            "degrain_${io}_${tile}x${tile}|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_RENDER -DIO_${io_define} -DTILE=${tile}")
    endforeach()
    list(APPEND VK_VARIANTS
        "degrain_${io}_general|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_GENERAL -DIO_${io_define} -DTILE=4"
        "compensate_${io}|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_COMPENSATE -DIO_${io_define} -DTILE=4")
endforeach()
# Super: the half-pel planes of luma, of U and V together, and a coarser level, which
# is u16 for 8 bits, too.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "super_${io}_luma|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_PLANES -DIO_${io_define} -DTILE=4"
        "super_${io}_chroma|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_PLANES -DIO_${io_define} -DTILE=2")
    if(NOT io STREQUAL "u8")
        list(APPEND VK_VARIANTS
            "super_${io}_level|${CMAKE_CURRENT_LIST_DIR}/degrain.comp|-DENTRY_LEVEL -DIO_${io_define}")
    endif()
endforeach()
# The masks: a value per block, then the frame per sample type.
list(APPEND VK_VARIANTS
    "mask_blocks|${CMAKE_CURRENT_LIST_DIR}/mask.comp|-DENTRY_BLOCKS")
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "mask_${io}|${CMAKE_CURRENT_LIST_DIR}/mask.comp|-DIO_${io_define}")
endforeach()
