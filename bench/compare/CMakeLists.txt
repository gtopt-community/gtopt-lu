# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtlu_compare: gtlu against other sparse factorisations (opt-in, local
# measuring tool; see README.md for the licence boundary).
#
# Inside gtopt-lu:  cmake -S . -B build -DGTLU_BENCH_COMPARE=ON
# Standalone, against any gtopt-lu tree (another branch):
#   cmake -S bench/compare -B build-cmp -DGTLU_SOURCE_DIR=/path/to/gtopt-lu
#
# Every external library is optional: found -> its adapter is compiled
# and linked into gtlu_compare only; missing -> skipped with a message.
# The gtlu library itself never links any of them.
cmake_minimum_required(VERSION 3.25)

if(NOT TARGET gtopt-lu::gtlu)
  project(gtlu-compare LANGUAGES C CXX)
  set(GTLU_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    CACHE PATH "The gtopt-lu source tree to compare")
  set(GTLU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GTLU_INSTALL OFF CACHE BOOL "" FORCE)
  set(GTLU_BENCH_COMPARE OFF CACHE BOOL "" FORCE)
  add_subdirectory("${GTLU_SOURCE_DIR}" gtlu EXCLUDE_FROM_ALL)
else()
  enable_language(C)
endif()

find_package(nlohmann_json 3 REQUIRED)
find_package(PkgConfig QUIET)

set(cmp_sources
  gtlu_compare.cpp cmp_common.cpp registry.cpp adapter_gtlu.cpp)
set(cmp_defs "")
set(cmp_libs gtopt-lu::gtlu nlohmann_json::nlohmann_json)
set(cmp_incs "")
set(cmp_found "gtlu")
set(cmp_missing "")

# gtlu orderings that only some trees have (btf_amd: the AMD pre-order)
if(GTLU_SOURCE_DIR)
  set(cmp_gtlu_hdr "${GTLU_SOURCE_DIR}/include/gtlu/sparse_lu.hpp")
else()
  set(cmp_gtlu_hdr "${PROJECT_SOURCE_DIR}/include/gtlu/sparse_lu.hpp")
endif()
if(EXISTS "${cmp_gtlu_hdr}")
  file(STRINGS "${cmp_gtlu_hdr}" cmp_btf_amd REGEX "^  btf_amd,")
  if(cmp_btf_amd)
    list(APPEND cmp_defs GTLU_CMP_HAVE_BTF_AMD=1)
    list(APPEND cmp_found "gtlu_amd")
  endif()
endif()

# ---- SuiteSparse: KLU, UMFPACK, CHOLMOD (LGPL / GPL: local only) ----
find_path(GTLU_CMP_SUITESPARSE_INC suitesparse/klu.h)
foreach(lib klu umfpack cholmod amd colamd btf suitesparseconfig)
  find_library(GTLU_CMP_LIB_${lib} ${lib})
endforeach()
if(GTLU_CMP_SUITESPARSE_INC AND GTLU_CMP_LIB_klu AND GTLU_CMP_LIB_umfpack
   AND GTLU_CMP_LIB_cholmod)
  list(APPEND cmp_sources adapter_suitesparse.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_SUITESPARSE=1)
  list(APPEND cmp_libs ${GTLU_CMP_LIB_klu} ${GTLU_CMP_LIB_umfpack}
    ${GTLU_CMP_LIB_cholmod} ${GTLU_CMP_LIB_amd} ${GTLU_CMP_LIB_colamd}
    ${GTLU_CMP_LIB_btf} ${GTLU_CMP_LIB_suitesparseconfig})
  list(APPEND cmp_found "suitesparse(klu,umfpack,cholmod)")
else()
  list(APPEND cmp_missing "suitesparse")
endif()

# ---- SuperLU (BSD-3-Clause) ----
find_path(GTLU_CMP_SUPERLU_INC superlu/slu_ddefs.h)
find_library(GTLU_CMP_LIB_superlu superlu)
if(GTLU_CMP_SUPERLU_INC AND GTLU_CMP_LIB_superlu)
  list(APPEND cmp_sources adapter_superlu.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_SUPERLU=1)
  list(APPEND cmp_libs ${GTLU_CMP_LIB_superlu})
  list(APPEND cmp_found "superlu")
else()
  list(APPEND cmp_missing "superlu")
endif()

# ---- Eigen SparseLU (MPL-2.0, header-only) ----
find_path(GTLU_CMP_EIGEN_INC Eigen/SparseLU PATH_SUFFIXES eigen3)
if(GTLU_CMP_EIGEN_INC)
  list(APPEND cmp_sources adapter_eigen.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_EIGEN=1)
  list(APPEND cmp_incs ${GTLU_CMP_EIGEN_INC})
  set_source_files_properties(adapter_eigen.cpp PROPERTIES
    COMPILE_DEFINITIONS "EIGEN_DONT_PARALLELIZE=1")
  list(APPEND cmp_found "eigen")
else()
  list(APPEND cmp_missing "eigen")
endif()

# ---- MUMPS, sequential (CeCILL-C) ----
find_path(GTLU_CMP_MUMPS_INC dmumps_c.h)
find_path(GTLU_CMP_MUMPS_SEQ_INC mpi.h PATHS /usr/include/mumps_seq
  NO_DEFAULT_PATH)
foreach(lib dmumps_seq mumps_common_seq pord_seq mpiseq_seq)
  find_library(GTLU_CMP_LIB_${lib} ${lib})
endforeach()
if(GTLU_CMP_MUMPS_INC AND GTLU_CMP_MUMPS_SEQ_INC AND GTLU_CMP_LIB_dmumps_seq)
  list(APPEND cmp_sources adapter_mumps.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_MUMPS=1)
  # the sequential MPI stub's mpi.h, before any MPI installation
  set_source_files_properties(adapter_mumps.cpp PROPERTIES
    COMPILE_OPTIONS "-isystem;${GTLU_CMP_MUMPS_SEQ_INC}")
  list(APPEND cmp_libs ${GTLU_CMP_LIB_dmumps_seq}
    ${GTLU_CMP_LIB_mumps_common_seq} ${GTLU_CMP_LIB_pord_seq}
    ${GTLU_CMP_LIB_mpiseq_seq})
  list(APPEND cmp_found "mumps(seq)")
else()
  list(APPEND cmp_missing "mumps(seq)")
endif()

# ---- Intel MKL PARDISO (sequential MKL) ----
find_path(GTLU_CMP_MKL_INC mkl/mkl_pardiso.h)
foreach(lib mkl_intel_lp64 mkl_sequential mkl_core)
  find_library(GTLU_CMP_LIB_${lib} ${lib})
endforeach()
if(GTLU_CMP_MKL_INC AND GTLU_CMP_LIB_mkl_intel_lp64
   AND GTLU_CMP_LIB_mkl_sequential AND GTLU_CMP_LIB_mkl_core)
  list(APPEND cmp_sources adapter_pardiso.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_PARDISO=1)
  list(APPEND cmp_libs -Wl,--no-as-needed ${GTLU_CMP_LIB_mkl_intel_lp64}
    ${GTLU_CMP_LIB_mkl_sequential} ${GTLU_CMP_LIB_mkl_core}
    -Wl,--as-needed dl m)
  list(APPEND cmp_found "pardiso(mkl)")
else()
  list(APPEND cmp_missing "pardiso(mkl)")
endif()

# ---- HiGHS: HFactor, basiclu, HiPO FactorHighs (MIT) ----
find_package(highs CONFIG QUIET)
if(highs_FOUND)
  list(APPEND cmp_sources adapter_highs.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_HIGHS=1)
  list(APPEND cmp_libs highs::highs)
  list(APPEND cmp_found "highs(${highs_VERSION} at ${highs_DIR})")
else()
  list(APPEND cmp_missing "highs (set highs_DIR or CMAKE_PREFIX_PATH)")
endif()

# ---- CoinUtils CoinFactorization (EPL-2.0) ----
if(PkgConfig_FOUND)
  pkg_check_modules(GTLU_CMP_COIN QUIET IMPORTED_TARGET coinutils)
endif()
if(GTLU_CMP_COIN_FOUND)
  list(APPEND cmp_sources adapter_coin.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_COIN=1)
  list(APPEND cmp_libs PkgConfig::GTLU_CMP_COIN)
  list(APPEND cmp_found "coinutils(${GTLU_CMP_COIN_VERSION})")
else()
  list(APPEND cmp_missing "coinutils")
endif()

# ---- GLPK basis factorisation (GPL-3.0: local only) ----
find_path(GTLU_CMP_GLPK_INC glpk.h)
find_library(GTLU_CMP_LIB_glpk glpk)
if(GTLU_CMP_GLPK_INC AND GTLU_CMP_LIB_glpk)
  list(APPEND cmp_sources adapter_glpk.cpp)
  list(APPEND cmp_defs GTLU_CMP_HAVE_GLPK=1)
  list(APPEND cmp_libs ${GTLU_CMP_LIB_glpk})
  list(APPEND cmp_found "glpk")
else()
  list(APPEND cmp_missing "glpk")
endif()

# ---- SoPlex SLUFactor (Apache-2.0) ----
find_package(soplex CONFIG QUIET)
if(soplex_FOUND OR SOPLEX_FOUND)
  list(APPEND cmp_sources adapter_soplex.cpp)
  # SoPlex bundles fmt in header-only mode; its consteval format checks
  # are rejected by recent clang: plain runtime formats instead
  set_source_files_properties(adapter_soplex.cpp PROPERTIES
    COMPILE_DEFINITIONS "FMT_CONSTEVAL=")
  list(APPEND cmp_defs GTLU_CMP_HAVE_SOPLEX=1)
  list(APPEND cmp_libs libsoplex-pic)
  list(APPEND cmp_found "soplex")
else()
  list(APPEND cmp_missing "soplex")
endif()

add_executable(gtlu_compare ${cmp_sources})
target_compile_features(gtlu_compare PRIVATE cxx_std_26)
set_target_properties(gtlu_compare PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(gtlu_compare PRIVATE ${cmp_defs})
target_include_directories(gtlu_compare SYSTEM PRIVATE ${cmp_incs})
target_link_libraries(gtlu_compare PRIVATE ${cmp_libs})
target_compile_options(gtlu_compare PRIVATE
  "$<$<CXX_COMPILER_ID:Clang,GNU>:-Wall;-Wextra;-Wpedantic>")

list(JOIN cmp_found ", " _found)
list(JOIN cmp_missing ", " _missing)
message(STATUS "gtlu_compare: with ${_found}")
if(cmp_missing)
  message(STATUS "gtlu_compare: skipped (not found) ${_missing}")
endif()
