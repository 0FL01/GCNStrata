cmake_minimum_required(VERSION 3.24)
project(qwen4_dflash2_accept_study LANGUAGES CXX HIP)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
  message(FATAL_ERROR "This diagnostic targets gfx906 only")
endif()
get_filename_component(STRATA_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
add_executable(dflash2_qwen_bench
  "${STRATA_ROOT}/tests/cuda/dflash2_qwen_bench.cu"
  "${STRATA_ROOT}/src/core/dflash2_qwen.cu")
set_source_files_properties(
  "${STRATA_ROOT}/tests/cuda/dflash2_qwen_bench.cu"
  "${STRATA_ROOT}/src/core/dflash2_qwen.cu" PROPERTIES LANGUAGE HIP)
set_target_properties(dflash2_qwen_bench PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_include_directories(dflash2_qwen_bench BEFORE PRIVATE
  "${STRATA_ROOT}/include/strata/platform/hip_compat"
  "${STRATA_ROOT}/include" "${STRATA_ROOT}/src/core")
target_compile_definitions(dflash2_qwen_bench PRIVATE
  STRATA_GEOMETRY_Q4_LITE=1 STRATA_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1 STRATA_DFLASH2_INSPECT=1)
target_link_libraries(dflash2_qwen_bench PRIVATE hip::host roc::hipblas)
