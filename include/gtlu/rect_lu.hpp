// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      rect_lu.hpp
 * @brief     Rectangular sparse LU with row and column pivoting: numerical
 *            rank, basis selection, null space, Peters-Wilkinson least
 *            squares
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * P_r A P_c = L [U1 U2], A of size m x n (any shape), L m x r unit lower
 * trapezoidal, U1 r x r upper triangular, U2 r x (n - r), r the
 * numerical rank.
 *
 * Algorithm (left-looking, Gilbert & Peierls, "Sparse partial pivoting in
 * time proportional to arithmetic operations", SISSC 9(5), 1988, with
 * column rejection): the columns are visited in the pre-order of
 * `RectLuOptions::ordering` (natural = the caller's priority, as an LP
 * crash wants; colamd = less fill).  For column j the sparse triangular
 * solve L s = a_j over the pivots so far splits a_j into u (its
 * coordinates on the accepted columns) and the Schur column s on the rows
 * not yet pivoted.  If max |s| <= tol ||a_j||_inf the column is rejected
 * as dependent: u becomes its column of U2 and s (below tol) is dropped;
 * otherwise the row with the fewest entries of A among |s_i| >= u max|s|
 * (threshold partial pivoting with a sparsity tie-break) is its pivot.
 * Rank-revealing only heuristically (like any LU with threshold pivoting;
 * Hwang, Lin and Yang, LAA 1992, and Pan, LAA 2000, need more): a
 * rejected column is truly near-dependent on the accepted ones, but an
 * accepted set can still be ill-conditioned.  `condest_basis` in the
 * tests checks the selection.
 *
 * Uses:
 * - `basis_columns()`: r independent columns (an LP crash / basis
 *   repair: B = A(:, basis) is m x m nonsingular when r = m);
 * - `null_space()`: the n - r columns N = P_c [-U1^-1 U2; I] with
 *   A N = 0 up to the dropped Schur columns (sparse when U1^-1 U2 is);
 * - `least_squares()`: Peters & Wilkinson, "The least squares problem and
 *   pseudo-inverses", Comput. J. 13(3), 1970 (Björck 1996, §2.5.2):
 *   min ||L y - P_r b|| by the normal equations of L (L^T L y = L^T P_r b,
 *   κ(L) is small when the row pivots bound |l_ij|), then U1 x_B = y; the
 *   basic solution (x = 0 on the rejected columns) when r < n.  L^T L is
 *   solved by the builtin LU of gtlu (a Cholesky once it exists).
 */

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>

namespace gtlu
{

struct RectLuOptions
{
  ColumnOrdering ordering {ColumnOrdering::natural};
  ColamdOptions colamd {};
  /// Row threshold in (0, 1]: a row qualifies as pivot when |s_i| >= u
  /// max|s|; among those the one with the fewest entries in A wins.
  double threshold_u {0.1};
  /// Column rejection: column j is dependent when max|s| <= tol
  /// ||a_j||_inf.  < 0 (default): eps^(2/3) ~ 3.7e-11 (the small-pivot
  /// scale LUSOL uses, Gill, Murray, Saunders & Wright 1987); must not be
  /// NaN.
  double rank_tolerance {-1.0};
  /// Iterative-refinement steps of `least_squares` (fixed precision),
  /// in [0, 8].
  std::int32_t refine_steps {1};
  bool profile {false};

  [[nodiscard]] bool operator==(const RectLuOptions&) const = default;
};

class RectLuSymbolic
{
public:
  RectLuSymbolic(RectPattern p, RectLuOptions o, IndexVector<Index> order)
      : m_pattern_(std::move(p))
      , m_opts_(o)
      , m_order_(std::move(order))
  {
  }
  [[nodiscard]] const RectPattern& pattern() const noexcept
  {
    return m_pattern_;
  }
  [[nodiscard]] const RectLuOptions& options() const noexcept
  {
    return m_opts_;
  }
  /// the column pre-order: column `order()[t]` of A is visited t-th
  [[nodiscard]] std::span<const Index> order() const noexcept
  {
    return m_order_.std();
  }

private:
  RectPattern m_pattern_;
  RectLuOptions m_opts_;
  IndexVector<Index> m_order_;
};

using RectLuSymbolicPtr = std::shared_ptr<const RectLuSymbolic>;

/// `invalid` for a malformed pattern or options.  `priority` (optional,
/// natural ordering only): a permutation of the columns, the visiting
/// order (e.g. structural columns first, slacks last, for an LP crash).
[[nodiscard]] Expected<RectLuSymbolicPtr> analyze_rect_lu(
    RectPattern pattern,
    const RectLuOptions& opts = {},
    std::span<const Index> priority = {});

struct RectLuStats
{
  std::int32_t factors {0};
  double factor_seconds {0.0};
  Index rank {0};
  Index rejected {0};
  Index nnz_l {0};  ///< multipliers (unit diagonal not stored)
  Index nnz_u {0};  ///< U1 and U2, diagonal included
  double growth {-1.0};  ///< max|U| / max|A|
  double min_pivot_ratio {-1.0};  ///< min |u_kk| / ||a_k||_inf, accepted
};

/// A sparse n x c matrix in CSC (the null-space basis).
struct SparseColumns
{
  Index rows {0};
  Index cols {0};
  IndexVector<Index> col_ptr {};
  IndexVector<Index> row_idx {};
  IndexVector<double> values {};
};

class RectLuNumeric
{
public:
  explicit RectLuNumeric(RectLuSymbolicPtr symbolic);
  ~RectLuNumeric();
  RectLuNumeric(RectLuNumeric&&) noexcept;
  RectLuNumeric& operator=(RectLuNumeric&&) noexcept;
  RectLuNumeric(const RectLuNumeric&) = delete;
  RectLuNumeric& operator=(const RectLuNumeric&) = delete;

  /// Factor A = `values` (CSC order).  Always succeeds on finite values
  /// (a dependent column is rejected, not an error); `invalid_value` for
  /// a NaN / Inf.  The L / U arrays grow on the first factor and are
  /// reused by later ones (they grow again only if the fill does).
  [[nodiscard]] Expected<> factor(std::span<const double> values);

  [[nodiscard]] bool factored() const noexcept;
  [[nodiscard]] Index rank() const noexcept;
  /// accepted columns of A, in pivot order (size rank)
  [[nodiscard]] std::span<const Index> basis_columns() const noexcept;
  /// rejected (dependent) columns of A, in visiting order
  [[nodiscard]] std::span<const Index> nonbasic_columns() const noexcept;
  /// pivot rows of A, in pivot order (size rank)
  [[nodiscard]] std::span<const Index> pivot_rows() const noexcept;
  /// N (n x (n - r)): column t has 1 at the t-th rejected column and
  /// -U1^-1 U2(:, t) on the basis columns.  Allocates.
  [[nodiscard]] Expected<SparseColumns> null_space() const;
  /// Peters-Wilkinson least squares (b size m, x size n): the basic
  /// solution, x = 0 on the rejected columns.  `report.rank` = r;
  /// `report.kappa` = condest of L^T L (κ(L)^2).  Allocates (L^T L).
  [[nodiscard]] Expected<LsqReport> least_squares(std::span<const double> b,
                                                  std::span<double> x);
  [[nodiscard]] const RectLuStats& stats() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace gtlu
