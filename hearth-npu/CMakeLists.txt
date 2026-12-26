cmake_minimum_required(VERSION 3.20)
project(hearth_npu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(XRT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xrt/usr/include")
find_library(XRT_COREUTIL_LIB
    NAMES xrt_coreutil libxrt_coreutil.so.2
    HINTS /usr/lib/x86_64-linux-gnu "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xrt/usr/lib/x86_64-linux-gnu" /opt/xilinx/xrt/lib
    REQUIRED
)

find_library(UUID_LIB NAMES uuid libuuid.so.1 HINTS /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu REQUIRED)
find_package(OpenMP)
find_package(Vulkan QUIET)
find_program(GLSLC_EXECUTABLE glslc)

set(HEARTH_NPU_SOURCES src/npu_engine.cpp src/qwen4_runner.cpp)
if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    list(APPEND HEARTH_NPU_SOURCES src/vk_igpu.cpp src/vk_decode.cpp src/inkling2_runner.cpp src/dense_runner.cpp src/qwen35_runner.cpp)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/shaders")
    set(HEARTH_VK_SHADERS q8nx_gemm q8nx_gemv q4k_gemv q4k_moe_gate_up q4k_moe_down
        deltanet_conv_norm deltanet_recurrence qwen_matvec qwen_mix qwen_route qwen_experts
        qwen_ple qwen_attention qwen_index qwen_select qwen_scores qwen_context qwen_gemv
        inkling_ops inkling_attn inkling_moe dense_ops dense_attn qwen35_deltanet std_moe)
    set(HEARTH_VK_SPV_OUTPUTS)
    foreach(SH ${HEARTH_VK_SHADERS})
        set(SOURCE_SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SH}.comp")
        set(SHADER_DEFINES)
        if(SH STREQUAL "qwen_gemv")
            set(SOURCE_SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shaders/q8nx_gemv.comp")
            set(SHADER_DEFINES -DQWEN_WIDE_GEMV=1)
        endif()
        add_custom_command(
            OUTPUT "${CMAKE_BINARY_DIR}/shaders/${SH}.spv"
            COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=vulkan1.3
                    ${SHADER_DEFINES} "${SOURCE_SHADER}"
                    -o "${CMAKE_BINARY_DIR}/shaders/${SH}.spv"
            DEPENDS "${SOURCE_SHADER}"
            COMMENT "Compiling ${SH}.comp -> SPIR-V"
        )
        list(APPEND HEARTH_VK_SPV_OUTPUTS "${CMAKE_BINARY_DIR}/shaders/${SH}.spv")
    endforeach()
    add_custom_target(hearth_vk_shaders ALL DEPENDS ${HEARTH_VK_SPV_OUTPUTS})
endif()

add_library(hearth_npu SHARED ${HEARTH_NPU_SOURCES})
target_include_directories(hearth_npu PUBLIC include "${XRT_INCLUDE_DIR}")
target_link_libraries(hearth_npu PRIVATE "${XRT_COREUTIL_LIB}" "${UUID_LIB}")
if(OpenMP_CXX_FOUND)
    target_link_libraries(hearth_npu PRIVATE OpenMP::OpenMP_CXX)
endif()
if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    add_dependencies(hearth_npu hearth_vk_shaders)
    target_link_libraries(hearth_npu PRIVATE Vulkan::Vulkan)
    target_compile_definitions(hearth_npu PRIVATE
        HEARTH_NPU_HAS_VULKAN=1
        HEARTH_VK_SHADER_PATH="${CMAKE_BINARY_DIR}/shaders/q8nx_gemm.spv"
    )
endif()
target_compile_options(hearth_npu PRIVATE -O3 -march=native -Wall -Wextra)

if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    add_executable(qwen4_attention_test EXCLUDE_FROM_ALL tests/qwen4_attention_test.cpp src/vk_decode.cpp)
    add_dependencies(qwen4_attention_test hearth_vk_shaders)
    target_include_directories(qwen4_attention_test PRIVATE include src)
    target_link_libraries(qwen4_attention_test PRIVATE Vulkan::Vulkan)
    target_compile_definitions(qwen4_attention_test PRIVATE
        HEARTH_VK_SHADER_PATH="${CMAKE_BINARY_DIR}/shaders/q8nx_gemm.spv"
    )

    add_executable(vk_igpu_bench src/vk_igpu_bench.cpp src/vk_igpu.cpp)
    add_dependencies(vk_igpu_bench hearth_vk_shaders)
    target_include_directories(vk_igpu_bench PRIVATE include)
    target_link_libraries(vk_igpu_bench PRIVATE Vulkan::Vulkan)
    target_compile_options(vk_igpu_bench PRIVATE -O3 -march=native -Wall -Wextra)

    add_executable(vk_q4k_bench src/vk_q4k_bench.cpp src/vk_igpu.cpp)
    add_dependencies(vk_q4k_bench hearth_vk_shaders)
    target_include_directories(vk_q4k_bench PRIVATE include)
    target_link_libraries(vk_q4k_bench PRIVATE Vulkan::Vulkan)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(vk_q4k_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(vk_q4k_bench PRIVATE -O3 -march=native -Wall -Wextra)
endif()

add_executable(hearth_npu_bench src/npu_bench.cpp)
target_include_directories(hearth_npu_bench PRIVATE include)
target_link_libraries(hearth_npu_bench PRIVATE hearth_npu)
target_compile_options(hearth_npu_bench PRIVATE -O3 -Wall -Wextra)
set_target_properties(hearth_npu_bench PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
