// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      dense_svd.hpp
 * @brief     Dense singular value decomposition by one-sided Jacobi
 *            (Hestenes), the ground truth of the condition and rank
 *            checks
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A = U Σ V^T of a dense m x n matrix, written from the literature:
 *
 * - M. R. Hestenes, "Inversion of matrices by biorthogonalization and
 *   related results", J. SIAM 6 (1958) 51-90: plane rotations applied
 *   to the columns of A until they are mutually orthogonal; the column
 *   norms are then the singular values.
 * - J. Demmel and K. Veselić, "Jacobi's method is more accurate than
 *   QR", SIAM J. Matrix Anal. Appl. 13 (1992) 1204-1245: the stopping
 *   test |g_i^T g_j| <= tol ‖g_i‖ ‖g_j‖ (relative, not absolute) gives
 *   every singular value with a relative error of about
 *   tol · κ(B) where A = B D, D diagonal: tiny singular values of a
 *   badly column-scaled matrix come out to full relative accuracy,
 *   which bidiagonalisation-based SVDs do not guarantee.
 * - P. P. M. de Rijk, "A one-sided Jacobi algorithm for computing the
 *   singular value decomposition on a vector computer", SIAM J. Sci.
 *   Stat. Comput. 10 (1989) 359-371: columns sorted by decreasing norm
 *   before each sweep (faster convergence, sorted output).
 * - Z. Drmač and K. Veselić, "New fast and accurate Jacobi SVD
 *   algorithm I / II", SIAM J. Matrix Anal. Appl. 29 (2008) 1322-1342
 *   and 1343-1362: QR with column pivoting first, Jacobi on R^T (fewer
 *   sweeps, a q x q problem, the relative accuracy kept).
 * - G. H. Golub and C. F. Van Loan, "Matrix Computations", 4th ed.,
 *   §8.6.3 (one-sided Jacobi) and §5.4.1 (numerical rank).
 *
 * Cost: a pivoted QR (about 2 m n² flops, m >= n; a wide matrix is
 * handled through its transpose), then about 3 n³ flops per sweep:
 * a reference for n up to a few thousand, not a production SVD.  No allocation
 * beyond the result and one copy of A (and V when asked for).
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

struct DenseSvdOptions
{
  /// Compute the left singular vectors U (m x k, k = min(m, n)).
  bool compute_u {false};
  /// Compute the right singular vectors V (n x k).
  bool compute_v {false};
  /// Rotation threshold: a column pair (i, j) is rotated while
  /// |g_i^T g_j| > tol · ‖g_i‖ ‖g_j‖.  0 (default): max(m, n) · eps, the
  /// relative test of Demmel–Veselić.  Must be finite and in [0, 1).
  double tolerance {0.0};
  /// Sweeps before giving up (`Status::failed`); must be >= 1.
  std::int32_t max_sweeps {80};
  /// Precondition by QR with column pivoting and run Jacobi on R^T
  /// (Drmač–Veselić): a q x q problem for a tall matrix and far fewer
  /// sweeps (R^T of a pivoted QR is nearly diagonal in the sense of
  /// column norms), with the same high relative accuracy.  false: plain
  /// one-sided Jacobi on A.
  bool qr_precondition {true};
};

/// The thin SVD A = U diag(sigma) V^T of an m x n matrix, k = min(m, n).
struct DenseSvd
{
  Index rows {0};
  Index cols {0};
  /// The k singular values, non-increasing, all >= 0.
  std::vector<double> sigma {};
  /// m x k, column-major (empty unless `compute_u`).  The column of a
  /// zero singular value is zero (the thin U spans range(A) only).
  std::vector<double> u {};
  /// n x k, column-major (empty unless `compute_v`); orthonormal.
  std::vector<double> v {};
  /// Sweeps run, rotations applied.
  std::int32_t sweeps {0};
  std::int64_t rotations {0};

  [[nodiscard]] double sigma_max() const noexcept;
  /// sigma[k - 1] (0 for k = 0).
  [[nodiscard]] double sigma_min() const noexcept;
  /// κ2 = σ_max / σ_min; +Inf when σ_min = 0, 1 for an empty matrix.
  [[nodiscard]] double kappa2() const noexcept;
  /// The default numerical-rank tolerance max(m, n) · eps · σ_max
  /// (Golub–Van Loan §5.4.1).
  [[nodiscard]] double rank_tolerance() const noexcept;
  /// The singular values above `tol` (< 0: `rank_tolerance()`).
  [[nodiscard]] Index rank(double tol = -1.0) const noexcept;
  /// The minimum-norm least-squares solution x = V Σ⁺ U^T b, the
  /// singular values <= `tol` (< 0: `rank_tolerance()`) treated as 0.
  /// Needs U and V; b has m entries, x has n.  `invalid` otherwise.
  [[nodiscard]] Expected<std::vector<double>> solve(std::span<const double> b,
                                                    double tol = -1.0) const;
};

/// The SVD of the m x n matrix `a` (column-major, m · n values).
/// `invalid`: negative sizes, a size mismatch, a NaN / Inf value or a
/// bad option; `failed`: no convergence within `max_sweeps`.
[[nodiscard]] Expected<DenseSvd> dense_svd(Index rows,
                                           Index cols,
                                           std::span<const double> a,
                                           const DenseSvdOptions& opts = {});

}  // namespace gtlu
