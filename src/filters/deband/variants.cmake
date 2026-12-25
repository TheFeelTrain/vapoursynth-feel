# Deband: one kernel per io variant, with and without shared memory. The round count and
# the grain switch are specialization constants (the reference bakes both into its
# generated GLSL, so a compile-time trip count is what keeps the loop unrolled), which
# makes that enough for every per-plane parameter set.
set(VK_DEBAND_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_DEBAND_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "deband_${io}|${CMAKE_CURRENT_LIST_DIR}/deband.comp|-DIO_${io_define}"
        "deband_shared_${io}|${CMAKE_CURRENT_LIST_DIR}/deband.comp|-DIO_${io_define} -DSHARED")
endforeach()
