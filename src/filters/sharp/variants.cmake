# FineSharp, ContraSharp and ContraDehalo: a module per element type for each. Everything else is a
# specialization constant.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "sharp_fine_${io}|${CMAKE_CURRENT_LIST_DIR}/sharp.comp|-DIO_${io_define} -DSHARP_FINE"
        "sharp_contra_${io}|${CMAKE_CURRENT_LIST_DIR}/sharp.comp|-DIO_${io_define}"
        "sharp_dehalo_${io}|${CMAKE_CURRENT_LIST_DIR}/sharp.comp|-DIO_${io_define} -DSHARP_DEHALO")
endforeach()
