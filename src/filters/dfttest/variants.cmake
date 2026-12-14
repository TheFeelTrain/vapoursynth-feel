# DFTTest: col2im plus pad and fused kernels per io variant (u16, f16, f32);
# pad and fused are additionally compiled per temporal radius (pad writes every
# slice in one dispatch, so its slice count is baked in like the fused loops)
# (0..3, i.e. tbsize 1/3/5/7) so its loops unroll and the working array
# stays in registers (the reference does the same via `#define RADIUS`).
# The fused kernel uses subgroup barriers instead of workgroup barriers
# (each 16-lane block lives entirely in one subgroup, which the host enforces by
# requiring a subgroup size that is a multiple of 16), so SPIR-V 1.3+ is
# required. The io list is local because the other filters' kernels would fall
# through to their u16 branch under an -DIO_F16 name.
set(VK_DFT_IO_TYPES "u16" "f16" "f32")
foreach(io IN LISTS VK_DFT_IO_TYPES)
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "dfttest_${io}_col2im|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_COL2IM"
        # The specialized col2im: BLOCK_STEP as a constant instead of the push
        # value. Measured 6-13% at block_step 8..16 and a 3.5% loss at 4, so the
        # host picks this one only when the step is 8 or more.
        "dfttest_${io}_col2im_cbs|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_COL2IM -DBLOCK_STEP_CONST")
    foreach(radius RANGE 0 3)
        list(APPEND VK_VARIANTS
            "dfttest_${io}_pad_r${radius}|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_PAD -DRADIUS=${radius}"
            "dfttest_${io}_fused_r${radius}|${CMAKE_CURRENT_LIST_DIR}/dfttest.comp|-DIO_${io_define} -DENTRY_FUSED -DRADIUS=${radius}")
    endforeach()
endforeach()
