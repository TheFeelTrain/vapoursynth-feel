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
