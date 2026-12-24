# GaussBlur: the single pass and the two passes of the wide kernels, each per io
# variant (u16, f16, f32). The numbers behind their shapes are in
# notes/GAUSSBLUR.md, and tools/shader_limits.py --check compares the compiled
# local size against the host launch in src/filters/gaussblur/gaussblur.cpp.
foreach(io "u16" "f16" "f32")
    string(TOUPPER "${io}" io_define)
    foreach(entry "gauss" "vert" "horiz")
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "gaussblur_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/gaussblur.comp|-DIO_${io_define} -DENTRY_${entry_define}")
    endforeach()
endforeach()
# Unsharpen: the entries that store, with one more step there. The vertical pass is
# GaussBlur's, which has none for 8 bits.
foreach(io "u8" "u16" "f16" "f32")
    string(TOUPPER "${io}" io_define)
    foreach(entry "gauss" "horiz" "given")
        string(TOUPPER "${entry}" entry_define)
        list(APPEND VK_VARIANTS
            "unsharpen_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/gaussblur.comp|-DIO_${io_define} -DENTRY_${entry_define} -DSHARPEN")
    endforeach()
endforeach()
list(APPEND VK_VARIANTS
    "unsharpen_u8_vert|${CMAKE_CURRENT_LIST_DIR}/gaussblur.comp|-DIO_U8 -DENTRY_VERT")
