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

add_library(hearth_npu SHARED src/npu_engine.cpp src/qwen4_runner.cpp)
target_include_directories(hearth_npu PUBLIC include "${XRT_INCLUDE_DIR}")
target_link_libraries(hearth_npu PRIVATE "${XRT_COREUTIL_LIB}" "${UUID_LIB}")
if(OpenMP_CXX_FOUND)
    target_link_libraries(hearth_npu PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_options(hearth_npu PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(hearth_npu_bench src/npu_bench.cpp)
target_include_directories(hearth_npu_bench PRIVATE include)
target_link_libraries(hearth_npu_bench PRIVATE hearth_npu)
target_compile_options(hearth_npu_bench PRIVATE -O3 -Wall -Wextra)
set_target_properties(hearth_npu_bench PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
