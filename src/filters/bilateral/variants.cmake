# Bilateral: one entry point per file, per io variant (u16, f16, f32). Its io
# list is local for the same reason GaussBlur's is: the other filters' kernels
# would fall through to their u16 branch under an -DIO_F16 name. The shared
# kernel is built twice: the default one computes two output columns per thread
# (-DCOLS2, the two windows share each tile read) and the _x1 one is the
# fallback for a plane whose two-column tile is too wide.
set(VK_BILATERAL_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_BILATERAL_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "bilateral_shared_${io}|${CMAKE_CURRENT_LIST_DIR}/bilateral_shared.comp|-DIO_${io_define} -DCOLS2"
        "bilateral_shared_${io}_x1|${CMAKE_CURRENT_LIST_DIR}/bilateral_shared.comp|-DIO_${io_define}"
        # The clipped-border pair: the same tiles, but a group whose window
        # leaves the plane gathers the reference's clipped window instead, so a
        # plane the reference filters plain can still run this kernel.
        "bilateral_shared_${io}_clip|${CMAKE_CURRENT_LIST_DIR}/bilateral_shared.comp|-DIO_${io_define} -DCOLS2 -DCLIP_BORDERS"
        "bilateral_shared_${io}_clip_x1|${CMAKE_CURRENT_LIST_DIR}/bilateral_shared.comp|-DIO_${io_define} -DCLIP_BORDERS"
        "bilateral_plain_${io}|${CMAKE_CURRENT_LIST_DIR}/bilateral_plain.comp|-DIO_${io_define}"
        # fast=1, tiled or not
        "bilateral_fast_${io}|${CMAKE_CURRENT_LIST_DIR}/bilateral_fast.comp|-DIO_${io_define}")
endforeach()
