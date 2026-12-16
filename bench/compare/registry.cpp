// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      registry.cpp
 * @brief     The implementations compiled into this comparison build
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Each GTLU_CMP_HAVE_<LIB> is defined by bench/compare/CMakeLists.txt
 * when that library was found at configure time.
 */

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

struct Registries
{
  std::vector<SolverEntry> solvers;
  std::vector<BasisEntry> bases;
};

Registries make_registries()
{
  Registries r;
  register_gtlu(r.solvers, r.bases);
#ifdef GTLU_CMP_HAVE_SUITESPARSE
  register_suitesparse(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_SUPERLU
  register_superlu(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_EIGEN
  register_eigen(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_MUMPS
  register_mumps(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_PARDISO
  register_pardiso(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_HIGHS
  register_highs(r.solvers, r.bases);
#endif
#ifdef GTLU_CMP_HAVE_COIN
  register_coin(r.solvers, r.bases);
#endif
#ifdef GTLU_CMP_HAVE_GLPK
  register_glpk(r.solvers);
#endif
#ifdef GTLU_CMP_HAVE_SOPLEX
  register_soplex(r.solvers);
#endif
  return r;
}

}  // namespace

std::vector<SolverEntry> solver_registry()
{
  return make_registries().solvers;
}

std::vector<BasisEntry> basis_registry()
{
  return make_registries().bases;
}

}  // namespace gtlu_cmp
