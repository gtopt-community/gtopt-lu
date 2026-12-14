# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtopt-lu: sparse LU factorisation (namespace gtlu), target gtopt-lu::gtlu.
cmake_minimum_required(VERSION 3.25)

project(
  gtopt-lu
  VERSION 0.1.0
  DESCRIPTION "Sparse LU factorisation with pluggable backends"
  HOMEPAGE_URL "https://github.com/gtopt-community/gtopt-lu"
  LANGUAGES CXX)

option(GTLU_BUILD_TESTS "Build the gtopt-lu doctest suite" ${PROJECT_IS_TOP_LEVEL})
option(GTLU_BUILD_BENCH "Build the gtopt-lu benchmark" OFF)
option(GTLU_EIGEN "Compile the Eigen SparseLU backend in (needs Eigen 3)" OFF)
option(GTLU_WARNINGS_AS_ERRORS "Build with -Wall -Wextra -Wpedantic -Werror" ${PROJECT_IS_TOP_LEVEL})
option(GTLU_INSTALL "Generate the install and package-config rules" ${PROJECT_IS_TOP_LEVEL})

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

add_library(gtlu
  src/sparse_lu.cpp
  src/sparse_lu_pivoting.cpp
  src/sparse_lu_eigen.cpp)
add_library(gtopt-lu::gtlu ALIAS gtlu)
target_compile_features(gtlu PUBLIC cxx_std_26)
set_target_properties(gtlu PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  EXPORT_NAME gtlu
  OUTPUT_NAME gtlu
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_include_directories(gtlu PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_definitions(gtlu PRIVATE "GTLU_VERSION=\"${PROJECT_VERSION}\"")
# std::jthread / std::mutex need the thread library on some platforms
find_package(Threads REQUIRED)
target_link_libraries(gtlu PUBLIC Threads::Threads)

# The warning set of gtopt; PRIVATE: a consumer's flags are its own.
set(GTLU_WARNING_FLAGS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall;-Wextra;-Wpedantic>"
  "$<$<CXX_COMPILER_ID:GNU>:-Wrange-loop-construct;-Wno-maybe-uninitialized>"
  "$<$<CXX_COMPILER_ID:MSVC>:/W4>")
if(GTLU_WARNINGS_AS_ERRORS)
  list(APPEND GTLU_WARNING_FLAGS
    "$<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Werror>"
    "$<$<CXX_COMPILER_ID:MSVC>:/WX>")
endif()
target_compile_options(gtlu PRIVATE ${GTLU_WARNING_FLAGS})

# ---- optional Eigen backend (compiled in; header-only, MPL-2.0) ----
if(GTLU_EIGEN)
  find_path(GTLU_EIGEN_INCLUDE_DIR Eigen/SparseLU PATH_SUFFIXES eigen3)
  if(NOT GTLU_EIGEN_INCLUDE_DIR)
    message(FATAL_ERROR
      "GTLU_EIGEN=ON but Eigen 3 (Eigen/SparseLU) was not found: install "
      "libeigen3-dev (or set GTLU_EIGEN_INCLUDE_DIR), or configure with "
      "-DGTLU_EIGEN=OFF")
  endif()
  message(STATUS "gtopt-lu: Eigen backend enabled (${GTLU_EIGEN_INCLUDE_DIR})")
  set_source_files_properties(src/sparse_lu_eigen.cpp PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON SKIP_PRECOMPILE_HEADERS ON
    COMPILE_DEFINITIONS "GTLU_HAS_EIGEN=1"
    COMPILE_OPTIONS "-isystem;${GTLU_EIGEN_INCLUDE_DIR}")
else()
  message(STATUS "gtopt-lu: Eigen backend not built (opt-in: -DGTLU_EIGEN=ON)")
endif()

# ---- install + package config ----
if(GTLU_INSTALL)
  include(CMakePackageConfigHelpers)
  install(TARGETS gtlu EXPORT gtopt-luTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY include/gtlu DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT gtopt-luTargets
    NAMESPACE gtopt-lu::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtopt-lu)
  configure_package_config_file(cmake/gtopt-luConfig.cmake.in
    "${PROJECT_BINARY_DIR}/gtopt-luConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtopt-lu)
  write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/gtopt-luConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES
    "${PROJECT_BINARY_DIR}/gtopt-luConfig.cmake"
    "${PROJECT_BINARY_DIR}/gtopt-luConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtopt-lu)
  install(FILES LICENSE-MIT LICENSE-APACHE README.md CHANGELOG.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/gtopt-lu)
endif()

# ---- tests ----
if(GTLU_BUILD_TESTS)
  enable_testing()
  include(cmake/CPM.cmake)
  CPMAddPackage(
    NAME doctest
    GITHUB_REPOSITORY doctest/doctest
    VERSION 2.5.0
    GIT_TAG d44d4f6e66232d716af82f00a063759e9d0e50d6 # v2.5.0
    DOWNLOAD_ONLY YES)
  file(GLOB GTLU_TEST_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/test/*.cpp")
  add_executable(gtlu_tests ${GTLU_TEST_SOURCES})
  target_include_directories(gtlu_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
  target_link_libraries(gtlu_tests PRIVATE gtopt-lu::gtlu)
  target_compile_options(gtlu_tests PRIVATE ${GTLU_WARNING_FLAGS}
    # -Wpedantic flags doctest's __COUNTER__ as a C2y extension (clang >= 22)
    "$<$<AND:$<CXX_COMPILER_ID:Clang>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,22>>:-Wno-c2y-extensions>")
  target_compile_definitions(gtlu_tests PRIVATE
    "GTLU_VERSION=\"${PROJECT_VERSION}\"" "DOCTEST_COUNTER=__COUNTER__"
    "$<$<BOOL:${GTLU_EIGEN}>:GTLU_HAS_EIGEN=1>")
  add_test(NAME gtlu_tests COMMAND gtlu_tests)
endif()

# ---- benchmark ----
if(GTLU_BUILD_BENCH)
  add_executable(gtlu_bench bench/gtlu_bench.cpp)
  target_link_libraries(gtlu_bench PRIVATE gtopt-lu::gtlu)
  target_compile_options(gtlu_bench PRIVATE ${GTLU_WARNING_FLAGS})
endif()
