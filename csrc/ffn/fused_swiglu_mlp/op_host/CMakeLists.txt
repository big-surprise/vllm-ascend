if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR BUILD_OPS_RTY_KERNEL)
    return()
endif()

add_op_to_compiled_list()
include(${CMAKE_CURRENT_LIST_DIR}/dependencies.cmake)
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE fused_swiglu_mlp_def.cpp)
endif()

set(mega_moe ${swiglu_transformer}/mc2/mega_moe/op_kernel)
set(tensor_include ${swiglu_ops_tensor}/include)
add_ops_compile_options(
    OP_NAME FusedSwigluMlp
    COMPUTE_UNIT ascend950
    OPTIONS --cce-auto-sync=on
            -DASC_DEVKIT_MAJOR=9
            -Wno-error
            -I${mega_moe}
            -I${swiglu_transformer}/mc2/common/op_kernel
            -I${swiglu_transformer}/common/inc
            -I${swiglu_opbase}/include/op_common
            -I${swiglu_opbase}/include
            -I${tensor_include}
            -I${tensor_include}/tensor_api/include
            -I${tensor_include}/tensor_api
            -I${tensor_include}/tensor_api/impl
)
add_ops_tiling_keys(OP_NAME FusedSwigluMlp COMPUTE_UNIT ascend950 TILING_KEYS 0)
add_modules_sources(OPTYPE fused_swiglu_mlp ACLNNTYPE aclnn)
