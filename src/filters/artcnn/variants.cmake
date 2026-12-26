# ArtCNN: first conv (1 or 3 planes -> F), Winograd F(2x2,3x3) internal conv
# (F->F, fp32 fallback and fp16 accumulators, plain/T2/T4/coopmat), and tail conv
# (F->4 + DepthToSpace + Clip, or F -> up to 3 planes + Clip at 1x).
set(VK_ARTCNN_IO_TYPES "u16" "f16" "f32")
set(VK_ARTCNN_WIDTHS "16" "32" "64" "96")

foreach(f IN LISTS VK_ARTCNN_WIDTHS)
    list(APPEND VK_VARIANTS
        "artcnn_wino_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO -DF=${f}"
        "artcnn_wino_f${f}_fp16|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO -DF=${f} -DFP16_ACC"
        "artcnn_wino_t2_f${f}_fp16|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO_T2 -DF=${f} -DFP16_ACC")
    if(f EQUAL 32)
        list(APPEND VK_VARIANTS
            "artcnn_wino_t4_f32_fp16|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO_T4 -DF=32 -DFP16_ACC")
    endif()
    if(NOT f EQUAL 96)
        list(APPEND VK_VARIANTS
            "artcnn_wino_cm_f${f}_fp16|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO_COOPMAT -DF=${f} -DFP16_ACC"
            "artcnn_wino_cm_amd_f${f}_fp16|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DENTRY_WINO_COOPMAT_AMD -DF=${f} -DFP16_ACC")
    endif()
    foreach(io IN LISTS VK_ARTCNN_IO_TYPES)
        string(TOUPPER "${io}" io_define)
        list(APPEND VK_VARIANTS
            "artcnn_${io}_first_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DIO_${io_define} -DENTRY_FIRST -DF=${f}"
            "artcnn_${io}_first_chroma_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DIO_${io_define} -DENTRY_FIRST_CHROMA -DF=${f}"
            "artcnn_${io}_tail_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DIO_${io_define} -DENTRY_TAIL -DF=${f}"
            "artcnn_${io}_tail_chroma_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DIO_${io_define} -DENTRY_TAIL_CHROMA -DF=${f}")
        if(NOT f EQUAL 96)
            list(APPEND VK_VARIANTS
                "artcnn_${io}_tail_cm_f${f}|${CMAKE_CURRENT_LIST_DIR}/artcnn.comp|-DIO_${io_define} -DENTRY_TAIL_COOPMAT -DF=${f}")
        endif()
    endforeach()
endforeach()
