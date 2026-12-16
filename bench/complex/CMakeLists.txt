# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtlu_bench_complex: real and complex matrices of a suite index, the
# complex LU against the real 2n x 2n form (README, "Complex cases").
# Two ways in:
#  - from the gtopt-lu tree: -DGTLU_BUILD_BENCH=ON;
#  - standalone, for an A/B of the real path: this directory is the
#    project and GTLU_SOURCE_DIR the gtopt-lu tree under test (a tree
#    without the complex LU builds the real-only bench).
if(NOT TARGET gtlu)
  cmake_minimum_required(VERSION 3.25)
  project(gtlu_bench_complex_harness LANGUAGES CXX)
  set(GTLU_SOURCE_DIR "" CACHE PATH "the gtopt-lu tree to benchmark")
  if(NOT EXISTS "${GTLU_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "set GTLU_SOURCE_DIR to a gtopt-lu source tree")
  endif()
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  add_compile_options(-g -fno-omit-frame-pointer)
  set(GTLU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GTLU_BUILD_BENCH OFF CACHE BOOL "" FORCE)
  set(GTLU_INSTALL OFF CACHE BOOL "" FORCE)
  add_subdirectory("${GTLU_SOURCE_DIR}" gtlu)
  set(GTLU_BENCH_COMPLEX_WARNINGS -Wall -Wextra -Wpedantic)
else()
  set(GTLU_BENCH_COMPLEX_WARNINGS ${GTLU_WARNING_FLAGS})
endif()

if(NOT COMMAND CPMAddPackage)
  include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CPM.cmake")
endif()
# JSON of the index and the results (MIT, header-only; the bench only)
CPMAddPackage(
  NAME nlohmann_json
  GITHUB_REPOSITORY nlohmann/json
  VERSION 3.12.0
  GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
  DOWNLOAD_ONLY YES)

add_executable(gtlu_bench_complex
  "${CMAKE_CURRENT_LIST_DIR}/gtlu_bench_complex.cpp")
target_include_directories(gtlu_bench_complex SYSTEM PRIVATE
  "${nlohmann_json_SOURCE_DIR}/include")
target_link_libraries(gtlu_bench_complex PRIVATE gtopt-lu::gtlu)
target_compile_features(gtlu_bench_complex PRIVATE cxx_std_26)
target_compile_options(gtlu_bench_complex PRIVATE ${GTLU_BENCH_COMPLEX_WARNINGS})

# grid admittance networks: native complex vs the real 2n form (needs
# the complex LU: not in the real-only A/B baseline)
get_target_property(_gtlu_src gtlu SOURCE_DIR)
if(EXISTS "${_gtlu_src}/include/gtlu/sparse_lu_complex.hpp")
  add_executable(gtlu_grid_complex
    "${CMAKE_CURRENT_LIST_DIR}/gtlu_grid_complex.cpp")
  target_include_directories(gtlu_grid_complex SYSTEM PRIVATE
    "${nlohmann_json_SOURCE_DIR}/include")
  target_link_libraries(gtlu_grid_complex PRIVATE gtopt-lu::gtlu)
  target_compile_features(gtlu_grid_complex PRIVATE cxx_std_26)
  target_compile_options(gtlu_grid_complex PRIVATE
    ${GTLU_BENCH_COMPLEX_WARNINGS})
endif()
