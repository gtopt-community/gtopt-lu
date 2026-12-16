# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtlu_bench_support: matrices (Matrix Market, generators), synthetic
# cases, perturbation and least-squares studies.  Shared by gtlu_bench
# and gtlu_tests (test_synthetic.cpp); no JSON, only gtlu.
if(NOT TARGET gtlu_bench_support)
  add_library(gtlu_bench_support STATIC
    "${CMAKE_CURRENT_LIST_DIR}/matrix.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/synthetic.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/perturb.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/lsq.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/singular.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gallery.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/random_gen.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/kronecker.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/structured.cpp")
  target_include_directories(gtlu_bench_support PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/..")
  target_link_libraries(gtlu_bench_support PUBLIC gtopt-lu::gtlu)
  target_compile_features(gtlu_bench_support PUBLIC cxx_std_26)
  if(DEFINED GTLU_WARNING_FLAGS)
    target_compile_options(gtlu_bench_support PRIVATE ${GTLU_WARNING_FLAGS})
  endif()
endif()
