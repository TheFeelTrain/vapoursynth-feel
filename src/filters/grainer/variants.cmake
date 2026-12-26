# Grainer: per element type, one pass for a grain layer of the clip's size, one that
# scales up a smaller one, one for a layer that is larger along an axis, and one for the
# average of the luma. AddNoise has the first one with its own rules for the ends of the
# range and for poisson.
foreach(io u8 u16 f16 f32)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "grainer_${io}|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define}"
        "grainer_${io}_scaled|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DSCALED"
        "grainer_${io}_shrunk|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DSCALED -DSHRUNK"
        "grainer_${io}_average|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DENTRY_AVERAGE"
        "grainer_${io}_add|${CMAKE_CURRENT_LIST_DIR}/grainer.comp|-DIO_${io_define} -DADD_NOISE")
endforeach()
