# DeblockQED and Deblock, Deblock for NVIDIA's GPUs, and DCTFilter: a kernel per sample
# type. DeblockQED does not take 8 bits, but its kernel does Deblock elsewhere.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    foreach(kernel deblock deblock_strips dctfilter)
        list(APPEND VK_VARIANTS
            "${kernel}_${io}|${CMAKE_CURRENT_LIST_DIR}/${kernel}.comp|-DIO_${io_define}")
    endforeach()
endforeach()
