# DFTTest: col2im and the fused kernel per io variant (u16, f16, f32). The
# fused kernel is additionally compiled per temporal radius (0..3, i.e. tbsize
# 1/3/5/7) so its loops unroll and the working array stays in registers (the
# reference does the same via `#define RADIUS`). The io
# list is local because the other filters' kernels would fall through to their
# u16 branch under an -DIO_F16 name.
set(VK_DFT_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_DFT_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "dfttest_${io}_col2im|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_COL2IM")
    foreach(radius RANGE 0 3)
        list(APPEND VK_VARIANTS
            "dfttest_${io}_fused_r${radius}|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_FUSED -DRADIUS=${radius}")
    endforeach()
endforeach()
