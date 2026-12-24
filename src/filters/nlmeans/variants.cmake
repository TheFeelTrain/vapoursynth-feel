# NLMeans: one kernel per sample type; everything else is a specialization
# constant.
foreach(io IN ITEMS u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "nlmeans_${io}|${CMAKE_CURRENT_LIST_DIR}/nlmeans.comp|-DIO_${io_define}")
endforeach()
