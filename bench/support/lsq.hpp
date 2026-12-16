// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lsq.hpp
 * @brief     Least squares through gtlu: the normal equations A^T A x =
 *            A^T b and the augmented system [I A; A^T 0][r; x] = [b; 0]
 *            (docs/benchmarks.md, "Least squares")
 *
 * The normal equations square the conditioning (κ(A^T A) ≈ κ(A)²); the
 * augmented system keeps it near κ(A).  Each route is checked against
 * its own bound (the error a backward-stable solve of that route's
 * system allows), and the Wedin bound of the least-squares problem is
 * reported next to it, so the digits the normal equations lose are
 * visible -- expected, not a failure.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <gtlu/sparse_lu.hpp>

#include "matrix.hpp"
#include "perturb.hpp"

namespace gtlu_bench
{

/// A tall A from a square base: the base rows, then `ceil(frac · n)`
/// extra rows, row i of the base scaled by 0.5 + 0.5·u (full column rank
/// whenever the base is nonsingular).
[[nodiscard]] Tall make_tall(const Matrix& base,
                             double frac,
                             std::uint32_t seed);

/// The same A with column 1 := column 0 (rank n − 1).
[[nodiscard]] Tall rank_deficient(const Tall& a);

/// M = A^T A (sparse, by rows), n = A.cols.
[[nodiscard]] Matrix normal_matrix(const Tall& a);
/// K = [I A; A^T 0], n = A.rows + A.cols.
[[nodiscard]] Matrix augmented_matrix(const Tall& a);

/// y = A x (transpose: A^T x) for a tall A.
[[nodiscard]] std::vector<double> tall_apply(const Tall& a,
                                             const std::vector<double>& x,
                                             bool transpose);

/// The options a route needs: the augmented system has a zero (2,2)
/// block, so it pivots (threshold); the normal matrix is SPD-like.
[[nodiscard]] gtlu::Options lsq_options(const std::string& route);

struct LsqSolver
{
  std::string route;  ///< "normal_lu" | "augmented_lu" (the route names of
                      ///< feat/sparse-qr)
  Matrix sys {};  ///< M or K
  std::vector<double> values {};
  gtlu::SymbolicPtr sym {};
  std::optional<gtlu::Numeric> num {};
  std::string failure {};
  double kappa {k_nan};  ///< condest of M or K
  std::int32_t perturbations {0};

  /// x⁺ of b (size A.rows); empty on a reported failure (in `failure`).
  [[nodiscard]] std::vector<double> solve(const Tall& a,
                                          const std::vector<double>& b,
                                          bool refine);
};

/// Build and factor `route` for A on `backend`; `opts` overrides the
/// route's default options when given.
[[nodiscard]] LsqSolver lsq_factor(const Tall& a,
                                   const std::string& route,
                                   gtlu::Backend backend,
                                   const gtlu::Options* opts = nullptr);

struct LsqCheck
{
  std::string name;
  double observed {k_nan};
  double bound {k_nan};  ///< route bound (with the c·eps floor)
  double ratio {k_nan};  ///< observed / bound
  double wedin {k_nan};  ///< the LS problem's own bound, for reference
  Verdict v {};
};

struct LsqResult
{
  std::string route;
  std::string failure {};
  double kappa_route {k_nan};  ///< condest of M or K
  double kappa_a {k_nan};  ///< κ1(A) estimate: sqrt(κ(M)) (normal route)
  std::vector<LsqCheck> checks {};
  Verdict v {};
};

/// The recovery checks (b = A x_true, left inverse on sampled columns,
/// A^T r ≈ 0 for a random b) and the A / b noise pairs on one route.
[[nodiscard]] LsqResult lsq_study(
    const Tall& a,
    const std::string& route,
    gtlu::Backend backend,
    const std::vector<std::pair<double, double>>& noise,
    double floor_c = 1e3);

/// The rank-deficient case: the factor must fail, perturb, or show a
/// condest above 1 / (c·eps); a silent ok with a small condest is FAIL.
[[nodiscard]] LsqResult lsq_rank_deficient(const Tall& a,
                                           const std::string& route,
                                           gtlu::Backend backend,
                                           bool perturbation,
                                           double floor_c = 1e3);

}  // namespace gtlu_bench
