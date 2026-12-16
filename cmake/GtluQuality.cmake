# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Quality tooling of gtopt-lu: sanitizers, coverage, profiling builds.
# Included from the top-level CMakeLists.txt before any target, so the
# flags reach the library, the tests and the benchmark alike.
#
#   GTLU_SANITIZER  thread | address | undefined | address,undefined
#   GTLU_COVERAGE   clang source-based coverage (llvm-cov), see
#                   tools/coverage.sh
#   GTLU_PROFILE    Release -O3 -g -fno-omit-frame-pointer, asserts off,
#                   benchmark on; see tools/profile.sh

set(GTLU_SANITIZER "" CACHE STRING
  "Sanitizer build: thread | address | undefined | address,undefined")
set_property(CACHE GTLU_SANITIZER PROPERTY STRINGS
  "" thread address undefined "address,undefined")
option(GTLU_COVERAGE "Clang source-based coverage (llvm-cov)" OFF)
option(GTLU_PROFILE
  "Profiling build: Release -O3 -g -fno-omit-frame-pointer, NDEBUG" OFF)

# ---- sanitizers ----
if(GTLU_SANITIZER)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "GTLU_SANITIZER needs GCC or Clang")
  endif()
  string(REPLACE "," ";" _gtlu_san_list "${GTLU_SANITIZER}")
  foreach(_s IN LISTS _gtlu_san_list)
    if(NOT _s MATCHES "^(thread|address|undefined)$")
      message(FATAL_ERROR
        "GTLU_SANITIZER: unknown sanitizer '${_s}' "
        "(thread | address | undefined | address,undefined)")
    endif()
  endforeach()
  if("thread" IN_LIST _gtlu_san_list AND NOT _gtlu_san_list STREQUAL "thread")
    message(FATAL_ERROR "GTLU_SANITIZER: thread does not combine with others")
  endif()
  set(_gtlu_san_flags
    "-fsanitize=${GTLU_SANITIZER}" -fno-omit-frame-pointer -g)
  if("undefined" IN_LIST _gtlu_san_list)
    # every UB report is an error (non-zero exit), not just a message
    list(APPEND _gtlu_san_flags -fno-sanitize-recover=all)
  endif()
  add_compile_options(${_gtlu_san_flags})
  add_link_options("-fsanitize=${GTLU_SANITIZER}")
  message(STATUS "gtopt-lu: sanitizer ${GTLU_SANITIZER}")
endif()

# ---- coverage (clang source-based) ----
if(GTLU_COVERAGE)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
      "GTLU_COVERAGE uses clang source-based coverage (llvm-cov): "
      "configure with CMAKE_CXX_COMPILER=clang++")
  endif()
  add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
  add_link_options(-fprofile-instr-generate)
  message(STATUS "gtopt-lu: coverage (llvm-cov), see tools/coverage.sh")
endif()

# ---- profiling ----
if(GTLU_PROFILE)
  if(GTLU_SANITIZER OR GTLU_COVERAGE)
    message(FATAL_ERROR
      "GTLU_PROFILE does not combine with GTLU_SANITIZER / GTLU_COVERAGE")
  endif()
  if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(STATUS "gtopt-lu: GTLU_PROFILE sets CMAKE_BUILD_TYPE=Release")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  # Release brings -O3 -DNDEBUG; add symbols and frame pointers so
  # `perf record -g` (fp unwinding) sees whole call stacks
  add_compile_options(-O3 -g -fno-omit-frame-pointer
    "$<$<CXX_COMPILER_ID:GNU,Clang>:-mno-omit-leaf-frame-pointer>")
  add_compile_definitions(NDEBUG)
  set(GTLU_BUILD_BENCH ON CACHE BOOL "Build the gtopt-lu benchmark" FORCE)
  message(STATUS "gtopt-lu: profiling build (-O3 -g, frame pointers)")
endif()
