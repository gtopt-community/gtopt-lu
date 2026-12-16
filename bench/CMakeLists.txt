# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtlu_bench (docs/benchmarks.md).  Two ways in:
#  - from the gtopt-lu tree: -DGTLU_BUILD_BENCH=ON (or GTLU_PROFILE);
#  - standalone, the A/B harness of tools/bench_run.sh: this directory is
#    the project and GTLU_SOURCE_DIR the gtopt-lu tree under test, so one
#    harness measures every revision (Release -O3 -g, frame pointers).
if(NOT TARGET gtlu)
  cmake_minimum_required(VERSION 3.25)
  project(gtlu_bench_harness LANGUAGES CXX)
  set(GTLU_SOURCE_DIR "" CACHE PATH "the gtopt-lu tree to benchmark")
  if(NOT EXISTS "${GTLU_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "set GTLU_SOURCE_DIR to a gtopt-lu source tree")
  endif()
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  add_compile_options(-g -fno-omit-frame-pointer
    "$<$<CXX_COMPILER_ID:GNU,Clang>:-mno-omit-leaf-frame-pointer>")
  set(GTLU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GTLU_BUILD_BENCH OFF CACHE BOOL "" FORCE)
  set(GTLU_INSTALL OFF CACHE BOOL "" FORCE)
  add_subdirectory("${GTLU_SOURCE_DIR}" gtlu)
  set(GTLU_BENCH_WARNING_FLAGS -Wall -Wextra -Wpedantic)
else()
  set(GTLU_BENCH_WARNING_FLAGS ${GTLU_WARNING_FLAGS})
endif()

if(NOT COMMAND CPMAddPackage)
  include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CPM.cmake")
endif()
# JSON output and the suite index (MIT, header-only; the bench only)
CPMAddPackage(
  NAME nlohmann_json
  GITHUB_REPOSITORY nlohmann/json
  VERSION 3.12.0
  GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
  DOWNLOAD_ONLY YES)

include("${CMAKE_CURRENT_LIST_DIR}/support/support.cmake")

add_executable(gtlu_bench
  "${CMAKE_CURRENT_LIST_DIR}/gtlu_bench.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/bench_index.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/bench_metrics.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cond_bench.cpp")
target_include_directories(gtlu_bench SYSTEM PRIVATE
  "${nlohmann_json_SOURCE_DIR}/include")
# gtlu_bench --cond (cond_bench.cpp) shares the test gallery
# (test/cond_gallery.hpp)
target_include_directories(gtlu_bench PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/../test")
target_link_libraries(gtlu_bench PRIVATE gtlu_bench_support)
target_compile_features(gtlu_bench PRIVATE cxx_std_26)
target_compile_options(gtlu_bench PRIVATE ${GTLU_BENCH_WARNING_FLAGS})
target_compile_definitions(gtlu_bench PRIVATE
  "GTLU_BENCH_SOURCE_DIR=\"${CMAKE_CURRENT_LIST_DIR}\"")
# gtlu_bench --real: the bundle extracted by the gtopt-lu tree at
# configure time (GTLU_REAL_DATA_DIR; the standalone harness passes
# --real DIR)
if(DEFINED GTLU_REAL_DATA_DIR)
  target_compile_definitions(gtlu_bench PRIVATE
    "GTLU_REAL_DATA_DIR=\"${GTLU_REAL_DATA_DIR}\"")
else()
  target_compile_definitions(gtlu_bench PRIVATE "GTLU_REAL_DATA_DIR=\"\"")
endif()
# optional, opt-in (-DGTLU_BENCH_KLU=ON), bench only: SuiteSparse KLU
# (LGPL-2.1) for the builtin-vs-KLU columns of --real; never linked
# into the library
option(GTLU_BENCH_KLU "Time KLU as a reference in the benches" OFF)
if(GTLU_BENCH_KLU)
  find_path(GTLU_KLU_INCLUDE_DIR klu.h PATH_SUFFIXES suitesparse REQUIRED)
  find_library(GTLU_KLU_LIBRARY klu REQUIRED)
  target_include_directories(gtlu_bench SYSTEM PRIVATE "${GTLU_KLU_INCLUDE_DIR}")
  target_link_libraries(gtlu_bench PRIVATE "${GTLU_KLU_LIBRARY}")
  target_compile_definitions(gtlu_bench PRIVATE GTLU_BENCH_KLU=1)
endif()
