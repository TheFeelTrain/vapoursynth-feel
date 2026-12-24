# Box: one module per io type. The tap window is a host-computed table (resize2's
# box filter is not an area average at fractional ratios), so nothing else
# varies; tools/shader_limits.py --check compares the workgroup with the host.
foreach(io "u16" "f16" "f32")
    string(TOUPPER "${io}" io_define)
    list(APPEND VK_VARIANTS
        "box_${io}|${CMAKE_CURRENT_LIST_DIR}/box.comp|-DIO_${io_define}")
endforeach()
