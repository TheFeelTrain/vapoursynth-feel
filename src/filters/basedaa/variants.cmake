# BasedAA: its own passes, EEDI3's kernels in the form that stores only what a direction
# was found for, and the fast bilateral filter with what comes before and after it.
foreach(io u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(entry edge shift search)
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "basedaa_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/basedaa.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
    list(APPEND VK_VARIANTS
        "basedaa_${io}_row|${CMAKE_CURRENT_LIST_DIR}/../eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_ROW -DFOUND_ONLY"
        "basedaa_${io}_vcheck|${CMAKE_CURRENT_LIST_DIR}/../eedi3/eedi3.comp|-DIO_${io_define} -DENTRY_VCHECK -DVCHECK_PARA=6 -DFOUND_ONLY"
        "basedaa_${io}_last|${CMAKE_CURRENT_LIST_DIR}/../bilateral/bilateral_fast.comp|-DIO_${io_define} -DBASED_AA")
endforeach()
