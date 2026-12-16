# SPDX-License-Identifier: MIT OR Apache-2.0
#
# The SVD references (docs: README "SVD references"):
# - gtlu_tests gets the prescribed-spectrum cases and the studies
#   (bench/support/svd_cases.cpp, svd_study.cpp);
# - gtlu_svd_ref (with GTLU_BUILD_BENCH): kappa2_ref / rank_ref for the
#   suite index, cached in the results dir, and the study tables;
# - gtlu_svd_lapack_check: an optional cross-check of gtlu::dense_svd
#   against the system LAPACK's dgesvd, built only when LAPACK is found;
#   LAPACK is never linked into gtlu.

option(GTLU_SVD_LAPACK_CHECK
  "Cross-check gtlu::dense_svd against the system LAPACK (dgesvd) when found" ON)

set(GTLU_SVD_SUPPORT_SOURCES
  "${PROJECT_SOURCE_DIR}/bench/support/svd_cases.cpp"
  "${PROJECT_SOURCE_DIR}/bench/support/svd_study.cpp")

if(GTLU_BUILD_TESTS)
  target_sources(gtlu_tests PRIVATE ${GTLU_SVD_SUPPORT_SOURCES})
  target_include_directories(gtlu_tests PRIVATE "${PROJECT_SOURCE_DIR}/bench")

  if(GTLU_SVD_LAPACK_CHECK)
    find_package(LAPACK QUIET)
    if(LAPACK_FOUND)
      message(STATUS "gtopt-lu: LAPACK cross-check of dense_svd (gtlu_svd_lapack_check)")
      add_executable(gtlu_svd_lapack_check
        "${PROJECT_SOURCE_DIR}/test/lapack/svd_lapack_check.cpp"
        ${GTLU_SVD_SUPPORT_SOURCES})
      target_include_directories(gtlu_svd_lapack_check PRIVATE
        "${PROJECT_SOURCE_DIR}/bench")
      target_link_libraries(gtlu_svd_lapack_check PRIVATE gtopt-lu::gtlu)
      # MKL (FindLAPACK: mkl_intel_lp64;mkl_sequential;mkl_core): the
      # interface library needs the other two but does not list them as
      # DT_NEEDED, so a linker that drops unreferenced shared libraries
      # (--as-needed, the Ubuntu default; lld decides on the objects'
      # references only) keeps just mkl_intel_lp64 and the binary dies
      # with "undefined symbol: mkl_lapack_...".  Keep every LAPACK
      # library NEEDED.
      if(LAPACK_LIBRARIES MATCHES "mkl_" AND NOT APPLE
         AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(STATUS "gtopt-lu: LAPACK is MKL, linked --no-as-needed")
        target_link_libraries(gtlu_svd_lapack_check PRIVATE
          "-Wl,--no-as-needed" ${LAPACK_LIBRARIES} "-Wl,--as-needed")
      else()
        target_link_libraries(gtlu_svd_lapack_check PRIVATE LAPACK::LAPACK)
      endif()
      target_compile_options(gtlu_svd_lapack_check PRIVATE ${GTLU_WARNING_FLAGS})
      add_test(NAME gtlu_svd_lapack_check COMMAND gtlu_svd_lapack_check)
    else()
      message(STATUS "gtopt-lu: no LAPACK, dense_svd cross-check not built")
    endif()
  endif()
endif()

if(GTLU_BUILD_BENCH)
  if(NOT COMMAND CPMAddPackage)
    include("${PROJECT_SOURCE_DIR}/cmake/CPM.cmake")
  endif()
  # the index / cache JSON (MIT, header-only; the tools only)
  CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.12.0
    GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
    DOWNLOAD_ONLY YES)
  add_executable(gtlu_svd_ref
    "${PROJECT_SOURCE_DIR}/bench/gtlu_svd_ref.cpp"
    "${PROJECT_SOURCE_DIR}/bench/support/svd_mtx.cpp"
    ${GTLU_SVD_SUPPORT_SOURCES})
  target_include_directories(gtlu_svd_ref PRIVATE "${PROJECT_SOURCE_DIR}/bench")
  target_include_directories(gtlu_svd_ref SYSTEM PRIVATE
    "${nlohmann_json_SOURCE_DIR}/include")
  target_link_libraries(gtlu_svd_ref PRIVATE gtopt-lu::gtlu)
  target_compile_options(gtlu_svd_ref PRIVATE ${GTLU_WARNING_FLAGS})
endif()
