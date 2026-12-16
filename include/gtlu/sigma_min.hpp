// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sigma_min.hpp
 * @brief     σ_min / σ_max of a sparse matrix (or of a principal block
 *            of it) by inverse and power iteration, with the singular
 *            vector of σ_min
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A cheap, repeatable monitor of the distance to singularity: σ_min by
 * inverse iteration on (A^T A)^-1 = A^-1 A^-T with the LU of A (two
 * solves per iteration; an upper bound converging to σ_min), σ_max by
 * power iteration on A^T A with products in CSC (no LU).  The right
 * singular vector of σ_min is kept: its largest component names the
 * unknown that drives the near-singularity (the Löf–Smed–Andersson–Hill
 * voltage-stability index, IEEE Trans. Power Syst. 7(1), 1992, is σ_min
 * of a power-flow Jacobian, and its vector the critical bus).
 *
 * A principal block A_KK (the unknowns K of a mask) is reached through
 * the factors of the whole matrix when every row outside K is a scaled
 * identity row (a_ii != 0, every other entry 0, as the frozen
 * differential rows of a DAE re-initialisation matrix): with the vectors
 * zero outside K, A^-1 and A^-T restricted to K are exactly A_KK^-1 and
 * A_KK^-T.  `estimate` checks that on the values.
 *
 * Linear convergence at the rate (σ_min / σ_2)^2; for a tight value or
 * several singular values use the Lanczos estimators of the library.
 * Buffers are allocated by the first `estimate`: nothing after, while
 * the pattern stays the same.  Not thread-safe (one per thread).
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

struct SigmaMinOptions
{
  int max_iter {40};  ///< inverse iterations (2 LU solves each); >= 1
  double rel_tol {1e-8};  ///< |σ_k - σ_k-1| <= rel_tol·σ_k; >= 0
  int power_iter {30};  ///< σ_max: power iterations (2 products); >= 0
};

struct SigmaMinResult
{
  /// σ_min (of A_KK with a mask): an upper bound converging to it; 0
  /// when the LU refused the matrix (`singular`)
  double sigma_min {0.0};
  /// σ_max: a lower bound converging to it (0 with power_iter = 0)
  double sigma_max {0.0};
  int iterations {0};
  int solves {0};
  bool converged {false};
  /// the LU refused A (a zero / tiny pivot) or a solve blew up
  bool singular {false};
  /// the unknown of the largest component of the singular vector
  MaybeIdx<LuColTag> arg {};
};

class SigmaMinEstimator
{
public:
  /// The factors are those of `symbolic` (its backend and options).
  explicit SigmaMinEstimator(SymbolicPtr symbolic) noexcept;

  /// The unknowns K (keep[j] != 0), n entries; empty: all of them.
  /// `invalid` on a wrong size or an empty K (the mask of before kept).
  [[nodiscard]] Expected<> set_mask(std::span<const std::uint8_t> keep);

  /// σ_min and σ_max of A = `values` (the pattern's CSC order), or of
  /// A_KK.  Errors: `invalid` for wrong sizes, bad options or a row
  /// outside K that is not a scaled identity row; a solve error.  A
  /// matrix the LU refuses is a result (`singular`), not an error.
  [[nodiscard]] Expected<SigmaMinResult> estimate(
      std::span<const double> values, const SigmaMinOptions& opts = {});

  /// The unit right singular vector of the last σ_min (0 outside K).
  [[nodiscard]] std::span<const double> singular_vector() const noexcept
  {
    return m_v_;
  }
  [[nodiscard]] Numeric& numeric() noexcept { return m_lu_; }

private:
  Numeric m_lu_;
  std::vector<std::uint8_t> m_keep_ {};
  std::vector<double> m_v_ {}, m_w_ {}, m_y_ {};
};

}  // namespace gtlu
