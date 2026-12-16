// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_study.hpp
 * @brief     The SVD-referenced studies of gtlu: condest against the true
 *            κ1 / κ2, accuracy against a controlled κ, rank detection,
 *            the pseudo-inverse and the perturbation bounds
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Each study returns plain rows; gtlu_tests asserts on them and
 * `gtlu_svd_ref study` prints them as tables.  The truth is the dense
 * Jacobi SVD of the stored matrix (gtlu::dense_svd), or the
 * construction itself where it is exact (the least-squares solution of
 * a prescribed U Σ V^T system).
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "svd_cases.hpp"

namespace gtlu_svd
{

// ---- condest against the true condition numbers ----

struct CondestRow
{
  std::string family {};
  std::string name {};
  Index n {0};
  double kappa1 {0.0};  ///< ‖A‖1 ‖A^-1‖1, A^-1 from the SVD
  double kappa2 {0.0};  ///< σ_max / σ_min (Jacobi)
  double condest {0.0};  ///< gtlu Numeric::condest (Hager–Higham)
  bool ok {false};  ///< the factor and the estimate succeeded
  [[nodiscard]] double ratio1() const noexcept { return condest / kappa1; }
  [[nodiscard]] double ratio2() const noexcept { return condest / kappa2; }
};

/// The condest families: prescribed dense (geometric, κ 1e2..1e12),
/// prescribed sparse (every spectrum, κ 1e6), convection-diffusion,
/// tridiagonal, random dominant, arrow, Hilbert, Kahan.
[[nodiscard]] std::vector<CondestRow> condest_study(std::uint64_t seed = 1);

// ---- accuracy against a controlled κ ----

struct SweepRow
{
  double kappa {0.0};  ///< prescribed
  double kappa_ref {0.0};  ///< Jacobi κ2 of the stored matrix
  std::string problem {};  ///< "square", "lsq_zero_res", "lsq_res"
  std::string method {};
  bool ok {false};
  gtlu::Status status {gtlu::Status::ok};
  double error {0.0};  ///< ‖x − x_true‖2 / ‖x_true‖2
};

/// κ = 1e2, 1e4, ..., 1e16 (geometric spectrum): the square system
/// (n x n) by gtlu LU (threshold; + refinement; static order with
/// perturbation + refinement) and the Jacobi SVD; the least-squares
/// problem (m x n, m = 3n/2, b in range(A) and with a residual of the
/// size of A x) by dense Householder QR, the normal equations (gtlu LU,
/// dense Cholesky), the augmented system (gtlu LU) and the Jacobi SVD.
[[nodiscard]] std::vector<SweepRow> kappa_sweep(Index n = 60,
                                                std::uint64_t seed = 1);

// ---- rank detection ----

struct RankRow
{
  std::string name {};
  Index n {0};
  Index rank_true {0};  ///< the prescribed σ above the SVD tolerance
  Index rank_svd {0};  ///< Jacobi, tol = n eps σ_max
  /// Jacobi σ above the LU pivot tolerance 1e-12 σ_max (what a relative
  /// pivot test of 1e-12 can be expected to see)
  Index rank_svd_lu_tol {0};
  /// σ_i² > n eps σ_max² (what the pivoted Cholesky of A^T A sees)
  Index rank_svd_chol_tol {0};
  Index rank_qrcp {0};  ///< |r_kk| > n eps |r_11|
  Index rank_chol {0};  ///< pivoted Cholesky of A^T A, tol n eps σ_max²
  /// gtlu LU, static order, default pivot test (relative 1e-12)
  gtlu::Status lu_static {gtlu::Status::ok};
  /// gtlu LU, threshold pivoting, default pivot test
  gtlu::Status lu_threshold {gtlu::Status::ok};
  /// gtlu LU, static order with pivot perturbation: pivots perturbed
  std::int32_t lu_perturbed {0};
  gtlu::Status lu_perturb_status {gtlu::Status::ok};
  double pivot_ratio {-1.0};  ///< threshold LU min|d|/max|d| (ok only)
};

/// Square n x n matrices of known rank (exact zeros) and full-rank ones
/// with clustered / graded spectra down to 1e-16.
[[nodiscard]] std::vector<RankRow> rank_study(Index n = 60,
                                              std::uint64_t seed = 1);

// ---- pseudo-inverse / minimum-norm least squares ----

struct PinvRow
{
  std::string name {};
  Index rank {0};
  std::string method {};
  bool ok {false};
  double error {0.0};  ///< ‖x − x⁺‖2 / ‖x⁺‖2, x⁺ from the construction
  double residual_gap {0.0};  ///< (‖b − A x‖ − ‖b − A x⁺‖) / ‖b‖
};

/// m x n least squares, full column rank and rank deficient: x⁺ =
/// V Σ⁺ U^T b from the construction against the Jacobi SVD, the
/// complete orthogonal decomposition, Householder QR, the normal
/// equations (gtlu LU, Cholesky), the augmented system (gtlu LU, δ = 0
/// and the regularised δ > 0).
[[nodiscard]] std::vector<PinvRow> pinv_study(Index m = 80,
                                              Index n = 50,
                                              std::uint64_t seed = 1);

// ---- perturbation bounds under noise ----

struct NoiseRow
{
  double kappa {0.0};
  double eps_a {0.0};
  double eps_b {0.0};
  double observed {0.0};  ///< ‖x̃ − x‖2 / ‖x‖2
  double observed_inf {0.0};  ///< ‖x̃ − x‖∞ / ‖x‖∞ (against Skeel)
  double first_order {0.0};  ///< ‖A^-1 (f − E x)‖2 / ‖x‖2 (SVD)
  double skeel {0.0};  ///< ‖|A^-1|(|E||x| + |f|)‖∞ / ‖x‖∞
  double bound2 {0.0};  ///< κ2 normwise bound (‖E‖2, ‖f‖2)
  double bound1 {0.0};  ///< condest · (ε_A + ε_b), the κ1 bound
  double rounding {0.0};  ///< error of the unperturbed solve
};

/// n x n prescribed systems, κ in {1e4, 1e8, 1e12}; componentwise
/// relative noise ε on A, on b and on both (the grid 1e-12, 1e-9,
/// 1e-6); solved by the gtlu LU (threshold + refinement).
[[nodiscard]] std::vector<NoiseRow> noise_study(Index n = 60,
                                                std::uint64_t seed = 1);

}  // namespace gtlu_svd
