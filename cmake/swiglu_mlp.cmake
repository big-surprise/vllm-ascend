# The packed A5 MLP reuses the BF16 tensor API implementation from ops-transformer.
if(NOT SOC_VERSION MATCHES "^ascend950")
    return()
endif()

set(OPS_TRANSFORMER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../ops-transformer"
    CACHE PATH "Path to the ops-transformer source tree with prepared dependencies")
set(swiglu_ops_tensor "${OPS_TRANSFORMER_ROOT}/third_party/ops-tensor/include")
set(swiglu_opbase "${OPS_TRANSFORMER_ROOT}/third_party/opbase/include")
set(swiglu_mega_moe "${OPS_TRANSFORMER_ROOT}/mc2/mega_moe/op_kernel")
if(NOT EXISTS "${swiglu_mega_moe}/arch35/stage/mega_moe_gmm_bf16.h" OR
   NOT EXISTS "${swiglu_ops_tensor}/blaze/gemm/block/block_mmad_matmul_basic.h" OR
   NOT EXISTS "${swiglu_opbase}/op_common/op_kernel/math_util.h" OR
   NOT EXISTS "${ASCEND_HOME_PATH}/bin/bisheng" OR
   NOT EXISTS "${ASCEND_HOME_PATH}/aarch64-linux/asc/include")
    message(STATUS "A5 fused SwiGLU MLP unavailable (requires CANN and a prepared OPS_TRANSFORMER_ROOT)")
    return()
endif()

set(swiglu_cann "${ASCEND_HOME_PATH}/aarch64-linux")
set(swiglu_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/ffn/swiglu_mlp/fused_swiglu_mlp.asc")
set(swiglu_library "${CMAKE_CURRENT_BINARY_DIR}/libvllm_ascend_swiglu_mlp.so")
# Bisheng compiles separate host, Cube and Vector passes with different include
# graphs. Track the external header trees shared by these passes on all generators.
file(GLOB_RECURSE swiglu_headers CONFIGURE_DEPENDS
    "${swiglu_ops_tensor}/*.h" "${swiglu_ops_tensor}/*.hpp"
    "${swiglu_opbase}/*.h" "${swiglu_opbase}/*.hpp"
    "${swiglu_mega_moe}/*.h" "${swiglu_mega_moe}/*.hpp"
    "${OPS_TRANSFORMER_ROOT}/mc2/common/op_kernel/*.h"
    "${OPS_TRANSFORMER_ROOT}/common/inc/*.h")
add_custom_command(
    OUTPUT "${swiglu_library}"
    COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -xasc --npu-arch=dav-3510
            -DASC_DEVKIT_MAJOR=9 -O3 -fPIC -shared
            "-I${swiglu_ops_tensor}"
            -iquote "${swiglu_ops_tensor}/tensor_api/include"
            -iquote "${swiglu_ops_tensor}/tensor_api"
            -iquote "${swiglu_ops_tensor}/tensor_api/impl"
            "-I${swiglu_ops_tensor}/tensor_api/include"
            "-I${swiglu_ops_tensor}/tensor_api"
            "-I${swiglu_ops_tensor}/tensor_api/impl"
            "-I${swiglu_mega_moe}"
            "-I${OPS_TRANSFORMER_ROOT}/mc2/common/op_kernel"
            "-I${OPS_TRANSFORMER_ROOT}/common/inc"
            "-I${swiglu_opbase}/op_common"
            "-I${swiglu_opbase}"
            "-I${swiglu_cann}/asc/include"
            "-I${swiglu_cann}/asc/include/basic_api"
            "-I${swiglu_cann}/asc/include/interface"
            "-I${swiglu_cann}/asc/include/tiling"
            "-I${swiglu_cann}/ascendc/include/highlevel_api"
            "-I${swiglu_cann}/include"
            "-I${ASCEND_HOME_PATH}/pkg_inc"
            "${swiglu_source}" "-L${swiglu_cann}/lib64"
            -lascendc_runtime -lacl_rt -lruntime
            -Wl,-soname,libvllm_ascend_swiglu_mlp.so -o "${swiglu_library}"
    DEPENDS "${swiglu_source}" ${swiglu_headers}
    VERBATIM)
add_custom_target(vllm_ascend_swiglu_mlp DEPENDS "${swiglu_library}")
add_dependencies(vllm_ascend_C vllm_ascend_swiglu_mlp)
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_SWIGLU_MLP)
target_link_libraries(vllm_ascend_C PRIVATE "${swiglu_library}")
install(FILES "${swiglu_library}" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
