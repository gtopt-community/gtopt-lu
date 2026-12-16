// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      complex_real2n.hpp
 * @brief     A complex sparse system solved as its real 2n x 2n form,
 *            each equation turned by the phase of its diagonal
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A x = b with A complex n x n is the real system
 *
 *   [ Re a_ij  -Im a_ij ] [ Re x_j ]   [ Re b_i ]
 *   [ Im a_ij   Re a_ij ] [ Im x_j ] = [ Im b_i ]
 *
 * of order 2n, the real and imaginary unknowns (and equations) of each
 * complex unknown adjacent (interleaved: 2p, 2p + 1).  Factored with
 * gtlu's real LU it needs no complex kernel, at about twice the flops of
 * a complex LU of the same pattern (four real entries per complex one).
 *
 * Row rotation (`rotate_rows`, default on).  Each equation i is
 * multiplied by t_i = conj(a_ii) / |a_ii|, a unit complex number: the
 * solution is unchanged (T A x = T b) and the diagonal of the real form
 * becomes |a_ii| in both halves.  A static-order LU pivots on that
 * diagonal: without the rotation an admittance matrix of a lossless
 * network (Re a_ii = 0) has a zero diagonal in its real form and fails
 * at the first pivot; with it, a network of similar R/X everywhere is a
 * nearly real, diagonally dominant Laplacian whatever its R/X.
 *
 * Pivoting (`Real2nPivot`): the static order on the node order of
 * `amd_order` (re / im pairs kept adjacent; the default, for matrices
 * dominant on the diagonal after the rotation), static with 2x2 block
 * pivots on every (re, im) pair in the same node order (the complex
 * pivot a_kk exactly: robust without the rotation too), or threshold partial
 * pivoting (any nonsingular A; `Options::ordering` orders the 2n columns).
 *
 * The layout and the block-pivot path are those of feat/eigen's
 * complex-shift solver; a complex LU templated on the scalar will
 * replace this form where it is faster.  After `analyze`, `factor` and
 * the solves allocate nothing.  Not thread-safe (as `Numeric`).
 */

#pragma once

#include <complex>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

enum class Real2nPivot : std::uint8_t
{
  static_order,  ///< diagonal pivots in the amd node order
  block_2x2,  ///< 2x2 block pivots on every (re, im) pair, amd node order
  threshold,  ///< threshold partial pivoting on the 2n columns
};

struct ComplexReal2nOptions
{
  /// Turn each equation by the phase of its diagonal (no diagonal or a
  /// zero one: not turned).
  bool rotate_rows {true};
  Real2nPivot pivot {Real2nPivot::static_order};
  /// The real LU's options (tolerances, refinement, scaling, ordering
  /// for `threshold`); `pivoting` and `block_pivot_starts` are set from
  /// `pivot`.  Builtin backend.
  Options lu {};
};

class ComplexReal2nLu
{
public:
  using Complex = std::complex<double>;

  /// The real 2n pattern of the complex pattern `p` and its analysis.
  /// `invalid` on a malformed pattern; analysis errors as `analyze`.
  [[nodiscard]] Expected<> analyze(const Pattern& p,
                                   const ComplexReal2nOptions& opts = {});

  /// Factor A = `values` (the complex pattern's CSC order).
  [[nodiscard]] Expected<> factor(std::span<const Complex> values);
  /// A x = rhs in place.
  [[nodiscard]] Expected<> solve(std::span<Complex> rhs);
  /// A^H x = rhs in place (the real form's transpose is that of A^H).
  [[nodiscard]] Expected<> solve_conjugate_transpose(std::span<Complex> rhs);

  /// t_i of the last factor (1 without rotation), by complex row.
  [[nodiscard]] std::span<const Complex> row_rotations() const noexcept
  {
    return m_turn_;
  }
  /// The real form's position of complex unknown i: 2·pos[i] (re) and
  /// 2·pos[i] + 1 (im).
  [[nodiscard]] std::span<const Index> positions() const noexcept
  {
    return m_pos_;
  }
  /// The real LU (stats, fill, condest of the real form); nullopt before
  /// `analyze`.
  [[nodiscard]] std::optional<Numeric>& numeric() noexcept { return m_num_; }

private:
  Index m_n_ {0};
  Pattern m_cp_ {};  ///< the complex pattern
  std::vector<Index> m_pos_ {};
  std::vector<Index> m_slot_ {};  ///< 4 real slots per complex entry
  std::vector<Index> m_diag_ {};  ///< complex slot of a_ii, -1 none
  std::vector<Complex> m_turn_ {};
  std::vector<double> m_values_ {}, m_rhs_ {};
  std::optional<Numeric> m_num_ {};
  bool m_rotate_ {true};
};

}  // namespace gtlu
