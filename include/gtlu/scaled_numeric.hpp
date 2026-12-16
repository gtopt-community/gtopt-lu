// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      scaled_numeric.hpp
 * @brief     A Numeric on S = D_r A D_c: row equilibration after
 *            caller-supplied column scales
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * `Options::scaling` (`Scaling::max`) equilibrates rows and columns by
 * the matrix alone.  A caller often knows better what a unit of each
 * unknown is worth: a DAE integrator's error weights (each unknown in
 * units of its tolerance), the characteristic scale of a variable, the
 * base of a per-unit system.  `ScaledNumeric` factors
 *
 *   S = D_r A D_c,   D_c = diag(c_j) given by the caller (1 / w_j),
 *                    D_r = diag(r_i), r_i = 1 / max_j |a_ij c_j|,
 *
 * every scale rounded to a power of two (exact: no rounding error is
 * added, the factors of S are those of A in other units), and solves
 * A x = b as S y = D_r b, x = D_c y (A^T x = b as S^T z = D_c b,
 * x = D_r z).  Without column weights it is row equilibration alone
 * (D_c = I, KLU's default scaling), under which the builtin's relative
 * pivot test is invariant and its growth test becomes per row.  The
 * pivot and growth tests, refinement and `condest` then measure in the
 * scaled units.
 *
 * Any backend (the scaling is outside the LU).  The scaled values, the
 * scales and the solve workspace are allocated by the first `factor`
 * only (and by `set_column_weights` on its first call): nothing after.
 * Not thread-safe (as `Numeric`).
 */

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

class ScaledNumeric
{
public:
  explicit ScaledNumeric(SymbolicPtr symbolic) noexcept;

  /// Column weights w_j > 0 (finite), n of them: c_j = 1 / w_j rounded
  /// to the power of two 2^-e with w_j in [2^(e-1), 2^e).  Read by the
  /// next `factor` / `refactor`; the factors held are not touched.
  /// `invalid` on a wrong size or a non-positive / non-finite weight
  /// (the weights of before are kept).
  [[nodiscard]] Expected<> set_column_weights(std::span<const double> w);
  /// D_c = I again (row equilibration only) from the next factor.
  void clear_column_weights() noexcept;

  /// Factor / refactor S = D_r A D_c, A = `values` (the pattern's CSC
  /// order); D_r is recomputed from A and the current D_c.
  [[nodiscard]] Expected<> factor(std::span<const double> values);
  [[nodiscard]] Expected<> refactor(std::span<const double> values);
  /// A x = rhs / A^T x = rhs in place, on the factors of S.
  [[nodiscard]] Expected<> solve(std::span<double> rhs);
  [[nodiscard]] Expected<> solve_transpose(std::span<double> rhs);
  /// A x = rhs with `Options::refine_max_iter` refinement against
  /// A = `values` scaled by the scales of the last factor (S' = D_r A
  /// D_c; a newer matrix of the same pattern is allowed).
  [[nodiscard]] Expected<> solve(std::span<const double> values,
                                 std::span<double> rhs);
  /// κ1(S) of the last factor (`Numeric::condest` on the scaled values).
  [[nodiscard]] Expected<double> condest();

  /// r (by row) and c (by column) of the last factor; empty before it.
  [[nodiscard]] std::span<const double> row_scales() const noexcept
  {
    return m_r_;
  }
  [[nodiscard]] std::span<const double> column_scales() const noexcept
  {
    return m_c_;
  }
  /// The values of S of the last factor (CSC order).
  [[nodiscard]] std::span<const double> scaled_values() const noexcept
  {
    return m_sv_;
  }
  [[nodiscard]] bool has_column_weights() const noexcept { return m_weighted_; }
  [[nodiscard]] Numeric& numeric() noexcept { return m_num_; }
  [[nodiscard]] const Numeric& numeric() const noexcept { return m_num_; }

private:
  [[nodiscard]] Expected<> scale(std::span<const double> values,
                                 std::span<double> out,
                                 bool recompute_rows);

  Numeric m_num_;
  std::vector<double> m_r_ {}, m_c_ {}, m_w_c_ {}, m_sv_ {}, m_tmp_ {};
  bool m_weighted_ {false};
};

}  // namespace gtlu
