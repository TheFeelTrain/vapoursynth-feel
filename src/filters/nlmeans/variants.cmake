# NLMeans: compose / weight / accumulation entry points per io variant (u16,
# f16, f32); everything else is a specialization constant. Its io list is local
# like the others' half paths: a kernel without an f16 branch would fall through
# to its u16 branch under an -DIO_F16 name. The compose
# pass names the core's GPU frame planes through buffer references
# (PhysicalStorageBuffer).
set(VK_NLM_IO_TYPES "u16" "f16" "f32")
set(VK_NLM_ENTRIES compose weight acc)
set(VK_NLM_ENTRY_DEFS -DENTRY_COMPOSE -DENTRY_WEIGHT -DENTRY_ACC)
foreach(io IN LISTS VK_NLM_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_NLM_ENTRIES ${entry_i} entry)
        list(GET VK_NLM_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_VARIANTS
            "nlmeans_${io}_${entry}|${CMAKE_CURRENT_LIST_DIR}/nlmeans.comp|-DIO_${io_define} ${entry_def}")
        # Two-pixels-per-thread accumulation kernel (ENTRY_ACC only).
        if(entry STREQUAL "acc")
            list(APPEND VK_VARIANTS
                "nlmeans_${io}_px2_acc|${CMAKE_CURRENT_LIST_DIR}/nlmeans.comp|-DIO_${io_define} ${entry_def} -DPAIR_X2")
        endif()
    endforeach()
endforeach()
# Interleaved UV pair tiles: 16-bit io only (see the NLM_PAIR block in
# src/filters/nlmeans/nlmeans.comp).
foreach(io IN ITEMS u16 f16)
    string(TOUPPER "${io}" io_define)
    foreach(entry_i RANGE 0 2)
        list(GET VK_NLM_ENTRIES ${entry_i} entry)
        list(GET VK_NLM_ENTRY_DEFS ${entry_i} entry_def)
        list(APPEND VK_VARIANTS
            "nlmeans_${io}_pair_${entry}|${CMAKE_CURRENT_LIST_DIR}/nlmeans.comp|-DIO_${io_define} -DNLM_PAIR ${entry_def}")
        if(entry STREQUAL "acc")
            list(APPEND VK_VARIANTS
                "nlmeans_${io}_pair_px2_acc|${CMAKE_CURRENT_LIST_DIR}/nlmeans.comp|-DIO_${io_define} -DNLM_PAIR ${entry_def} -DPAIR_X2")
        endif()
    endforeach()
endforeach()
