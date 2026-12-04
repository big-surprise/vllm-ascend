# Revisions validated together for the A5 fused kernel. Offline builds can
# populate the same Git repositories in CANN_3RD_LIB_PATH.
include(FetchContent)
find_package(Git REQUIRED)
function(swiglu_dependency output name repository revision)
    set(source "${CANN_3RD_LIB_PATH}/${name}")
    if(NOT EXISTS "${source}")
        FetchContent_Declare("swiglu_${output}"
            GIT_REPOSITORY "${repository}"
            GIT_TAG "${revision}"
            GIT_CONFIG "remote.origin.fetch=+${revision}:refs/vllm-ascend/swiglu"
            SOURCE_DIR "${source}"
        )
        FetchContent_Populate("swiglu_${output}")
    endif()
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${source}" rev-parse HEAD
        RESULT_VARIABLE status
        OUTPUT_VARIABLE head
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT status EQUAL 0 OR NOT head STREQUAL revision)
        message(FATAL_ERROR "FusedSwigluMlp needs ${name} at ${revision} in ${source}; found ${head}")
    endif()
    set("swiglu_${output}" "${source}" PARENT_SCOPE)
endfunction()

swiglu_dependency(transformer ops-transformer https://gitcode.com/cann/ops-transformer.git
    ee028483bbb6c5ab2d200a151fe73a9729d9a6fc)
swiglu_dependency(opbase opbase https://atomgit.com/cann/opbase.git
    9227e12f116df3cc4433a7c84ddac6550b90aa03)
swiglu_dependency(ops_tensor ops-tensor https://atomgit.com/cann/ops-tensor.git
    95ad33a53b85748ec012d34c4fcdb5277a2d9bae)

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${swiglu_ops_tensor}" submodule status --recursive
    RESULT_VARIABLE status
    OUTPUT_VARIABLE submodules
)
if(NOT status EQUAL 0 OR submodules MATCHES "(^|\n)[+U]")
    message(FATAL_ERROR "FusedSwigluMlp needs the pinned ops-tensor submodules in ${swiglu_ops_tensor}")
endif()
if(submodules MATCHES "(^|\n)-")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${swiglu_ops_tensor}" submodule update --init --recursive
        RESULT_VARIABLE status
    )
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Could not initialize the ops-tensor submodules in ${swiglu_ops_tensor}")
    endif()
endif()
