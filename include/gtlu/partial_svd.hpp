// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      partial_svd.hpp
 * @brief     The extreme singular values of a large sparse matrix:
 *            σ_max by Golub–Kahan–Lanczos bidiagonalisation, σ_min by
 *            the same iteration on an inverse (shift-invert at 0), and
 *            κ2 = σ_max / σ_min
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the literature, no library code consulted:
 *
 * - G. Golub and W. Kahan, "Calculating the singular values and
 *   pseudo-inverse of a matrix", J. SIAM Numer. Anal. 2 (1965) 205-224:
 *   the bidiagonalisation A V_k = U_k B_k, A^T U_k = V_k B_k^T +
 *   β_k v_{k+1} e_k^T, one product with A and one with A^T per step.
 * - G. H. Golub and C. F. Van Loan, "Matrix Computations", 4th ed.,
 *   §10.4 (Lanczos bidiagonalisation, Ritz values of B_k).
 * - R. M. Larsen, "Lanczos bidiagonalization with partial
 *   reorthogonalization", DAIMI PB-357, Aarhus (1998) (the PROPACK
 *   report; the paper only): the Ritz residual ‖A^T U_k p − θ V_k q‖ =
 *   β_k |e_k^T p| that stops the iteration, and the loss of
 *   orthogonality that reorthogonalisation must repair.  Here the
 *   reorthogonalisation is full (classical Gram–Schmidt applied twice,
 *   "twice is enough": B. N. Parlett, "The Symmetric Eigenvalue
 *   Problem", §6.9), affordable because the extreme singular values
 *   converge in tens of steps.
 *
 * The Ritz values of B_k (dense_svd) interlace those of A: the largest
 * is a lower bound of σ_max, converging from below.  σ_min(A) is
 * 1 / σ_max(A^-1), so the same iteration on a map that applies an
 * inverse gives an upper bound of σ_min, and κ2 estimates from below.
 *
 * The inverse is reached through `LinearMap`, the small solver
 * interface: any B with the singular values of A works — A itself
 * (square, LU), R of A = Q R (QR, rectangular), L^T of A^T A = L L^T
 * (Cholesky); or the Gram inverse (A^T A)^-1 (normal equations, the
 * augmented system), whose largest singular value is 1 / σ_min².
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// y = M x and y = M^T x for an operator M of rows x cols.
class LinearMap
{
public:
  LinearMap() = default;
  virtual ~LinearMap() = default;

  [[nodiscard]] virtual Index rows() const noexcept = 0;
  [[nodiscard]] virtual Index cols() const noexcept = 0;
  /// y = M x: x has cols() entries, y rows().
  [[nodiscard]] virtual Expected<> apply(std::span<const double> x,
                                         std::span<double> y) = 0;
  /// y = M^T x: x has rows() entries, y cols().
  [[nodiscard]] virtual Expected<> apply_transpose(std::span<const double> x,
                                                   std::span<double> y) = 0;

protected:
  LinearMap(const LinearMap&) = default;
  LinearMap(LinearMap&&) = default;
  LinearMap& operator=(const LinearMap&) = default;
  LinearMap& operator=(LinearMap&&) = default;
};

/// A square sparse matrix (`Pattern`, CSC values) as a `LinearMap`
/// (gtlu::multiply).  Holds references: the pattern and the values must
/// outlive it.
class CscMap final : public LinearMap
{
public:
  CscMap(const Pattern& pattern, std::span<const double> values) noexcept
      : m_pattern_(&pattern)
      , m_values_(values)
  {
  }
  [[nodiscard]] Index rows() const noexcept override { return m_pattern_->n; }
  [[nodiscard]] Index cols() const noexcept override { return m_pattern_->n; }
  [[nodiscard]] Expected<> apply(std::span<const double> x,
                                 std::span<double> y) override;
  [[nodiscard]] Expected<> apply_transpose(std::span<const double> x,
                                           std::span<double> y) override;

private:
  const Pattern* m_pattern_;
  std::span<const double> m_values_;
};

/// A^-1 through a factored `Numeric` (any backend with
/// `solve_transpose`): apply = solve, apply_transpose = solve_transpose.
/// Holds a reference: the Numeric must outlive it.
class LuInverseMap final : public LinearMap
{
public:
  explicit LuInverseMap(Numeric& lu) noexcept
      : m_lu_(&lu)
  {
  }
  [[nodiscard]] Index rows() const noexcept override;
  [[nodiscard]] Index cols() const noexcept override;
  [[nodiscard]] Expected<> apply(std::span<const double> x,
                                 std::span<double> y) override;
  [[nodiscard]] Expected<> apply_transpose(std::span<const double> x,
                                           std::span<double> y) override;

private:
  Numeric* m_lu_;
};

struct LanczosOptions
{
  /// Bidiagonalisation steps before giving up (the estimate is still
  /// returned, `converged` false); min(rows, cols) steps are exact.
  std::int32_t max_steps {300};
  /// Converged when the Ritz residual β_k |e_k^T p| <= tolerance · θ
  /// (θ the largest Ritz value): θ is then within about
  /// tolerance² · θ of a singular value (a relative gap permitting).
  double tolerance {1e-10};
  /// Seed of the random start vector (a fixed splitmix64 stream: the
  /// same estimate on every platform).
  std::uint64_t seed {1};
};

/// One extreme singular value of a `LinearMap`.
struct SingularEstimate
{
  double sigma {0.0};
  /// The Ritz residual β_k |e_k^T p| of the returned value (of the
  /// iteration's own operator: for σ_min, of the inverse).
  double residual {0.0};
  std::int32_t steps {0};
  bool converged {false};
};

/// How `smallest_singular_value` reads its map.
enum class InverseKind : std::uint8_t
{
  /// M = B^-1, σ(B) = σ(A): σ_min(A) = 1 / σ_max(M).
  factor,
  /// M = (A^T A)^-1: σ_min(A) = 1 / sqrt(σ_max(M)).
  gram,
};

/// σ_max(M) by Lanczos bidiagonalisation with full reorthogonalisation.
/// `invalid`: a bad option or an empty map; a map error is returned as
/// is.  A zero map gives σ = 0.
[[nodiscard]] Expected<SingularEstimate> largest_singular_value(
    LinearMap& map, const LanczosOptions& opts = {});

/// σ_min(A) from a map applying an inverse (see `InverseKind`).
[[nodiscard]] Expected<SingularEstimate> smallest_singular_value(
    LinearMap& inverse,
    const LanczosOptions& opts = {},
    InverseKind kind = InverseKind::factor);

struct Kappa2Estimate
{
  SingularEstimate largest {};
  SingularEstimate smallest {};
  /// σ_max / σ_min (an estimate from below); +Inf when `singular`; the
  /// lower bound `kappa2_lower_bound` when `ill_conditioned`.
  double kappa2 {0.0};
  /// The LU met an exactly zero pivot (structural or exact numerical
  /// zero): A is singular, κ2 = +Inf.
  bool singular {false};
  /// The LU rejected a pivot under the relative pivot tolerance τ
  /// (`tiny_pivot`) without an exact zero: A is not proven singular,
  /// only ill-conditioned, κ2 ≳ 1/τ.  No σ_min estimate then.
  bool ill_conditioned {false};
  /// A lower bound of κ2: `kappa2` when estimated, ≈ 1/τ when
  /// `ill_conditioned`, +Inf when `singular`.
  double kappa2_lower_bound {0.0};
};

/// κ2 of a square sparse matrix: σ_max by Lanczos on A, σ_min by
/// Lanczos on A^-1 through the builtin LU (partial pivoting, relative
/// pivot tolerance τ = `pivot_tolerance`: an exactly zero pivot gives
/// `singular`, a pivot under τ (or under the LU's roundoff floor
/// 1e3 eps, when it has one) only `ill_conditioned` with κ2 ≳
/// 1/max(τ, 1e3 eps)).  Meaningful while κ2 · eps < 1: the inverse products
/// then carry a relative error of about κ2 · eps, which is also that
/// of σ_min.  `values` in the CSC order of `pattern`.
/// Default τ of `kappa2_estimate`: 1e-13, measured on prescribed
/// spectra (n = 200, 2000): the estimate stays exact (ratio 1.00) up to
/// κ2 = 1e13 in 3 of 4 spectra (1e12 with τ = 1e-12); below the LU's
/// roundoff floor of 1e3 eps (2.2e-13) a smaller τ changes nothing, and
/// rank-deficient matrices stay `singular` / `ill_conditioned`.  Never
/// 0 on an LU without that floor.
inline constexpr double k_kappa2_pivot_tolerance = 1e-13;

[[nodiscard]] Expected<Kappa2Estimate> kappa2_estimate(
    const Pattern& pattern,
    std::span<const double> values,
    const LanczosOptions& opts = {},
    double pivot_tolerance = k_kappa2_pivot_tolerance);

}  // namespace gtlu
