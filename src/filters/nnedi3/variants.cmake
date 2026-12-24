# NNEDI3: the prescreener, which also copies the kept rows, and the predictor in
# its three forms, four modules per io type. The network's shape, dh and the
# prescreener are specialization constants. The io list is local for the usual reason: the
# other filters' kernels would build their u16 branch under an -DIO_F16 name.
set(VK_NNEDI3_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_NNEDI3_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "nnedi3_${io}_prescreen|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PRESCREEN"
        "nnedi3_${io}_predict|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT"
        "nnedi3_${io}_predict_per_neuron|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DPER_NEURON"
        "nnedi3_${io}_predict_coopvec|${CMAKE_CURRENT_LIST_DIR}/nnedi3.comp|-DIO_${io_define} -DENTRY_PREDICT -DCOOPVEC")
endforeach()
