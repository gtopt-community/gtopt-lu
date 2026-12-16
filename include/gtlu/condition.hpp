// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      condition.hpp
 * @brief     Condition number estimators on existing factors
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Estimates of the condition numbers of a square matrix A from its
 * factors: every estimator touches A^-1 only through `solve` and
 * `solve_transpose` (no explicit inverse, O(n) memory per test vector),
 * and A itself through products with A, A^T and |A|.  Written from the
 * literature, not translated from any library:
 *
 * - [Ha84]  W. W. Hager, "Condition estimates", SIAM J. Sci. Stat.
 *           Comput. 5(2):311-316, 1984 (the 1-norm as a convex maximum,
 *           the gradient ascent over the unit 1-ball).
 * - [Hi88]  N. J. Higham, "FORTRAN codes for estimating the one-norm of
 *           a real or complex matrix, with applications to condition
 *           estimation", ACM TOMS 14(4):381-396, 1988 (Hager's method
 *           with the sign-repeat / cycling tests and the extra
 *           alternating test vector).
 * - [HT00]  N. J. Higham, F. Tisseur, "A block algorithm for matrix
 *           1-norm estimation, with an application to 1-norm
 *           pseudospectra", SIAM J. Matrix Anal. Appl. 21(4):1185-1201,
 *           2000 (t test vectors at a time, the parallel-column and
 *           index-history tests, random restarts).
 * - [Bi90]  C. H. Bischof, "Incremental condition estimation", SIAM J.
 *           Matrix Anal. Appl. 11(2):312-322, 1990 (the smallest
 *           singular value of a triangular matrix grown one row at a
 *           time, O(1) work per entry).
 * - [Sk79]  R. D. Skeel, "Scaling for numerical stability in Gaussian
 *           elimination", J. ACM 26(3):494-526, 1979 (cond(A) =
 *           ‖ |A^-1| |A| ‖∞, invariant under row scaling).
 * - [Hi02]  N. J. Higham, "Accuracy and Stability of Numerical
 *           Algorithms", 2nd ed., SIAM 2002, ch. 7 (componentwise
 *           perturbation theory, the forward error bound (7.31)) and
 *           ch. 15 (condition estimation, ‖ |A^-1| g ‖∞ as the 1-norm
 *           of diag(g) A^-T, §15.2).
 * - [De06]  J. Demmel, Y. Hida, W. Kahan, X. S. Li, S. Mukherjee,
 *           E. J. Riedy, "Error bounds from extra-precise iterative
 *           refinement", ACM TOMS 32(2):325-351, 2006 (normwise and
 *           componentwise error bounds = backward error × condition,
 *           trusted while cond · max(10, sqrt(n)) · eps < 1).
 * - [GK65]  G. Golub, W. Kahan, "Calculating the singular values and
 *           pseudo-inverse of a matrix", SIAM J. Numer. Anal. 2(2):
 *           205-224, 1965 (Lanczos bidiagonalisation, used for the cheap
 *           σ_max / σ_min estimate of κ2).
 *
 * The estimators work on any factorisation through `ConditionOperator`
 * (a size, products with A / |A|, solves with A / A^T): the LU's own
 * adapter is `FactorConditionOperator`; a Cholesky, QR, banded or
 * block factorisation implements `solve` on top of
 * `CscConditionOperator` and reuses everything here.
 *
 * Cost and reliability (n = order, t = block size, "solve" = one solve
 * or transpose solve with the factors):
 *
 * | estimator | solves | result |
 * |---|---|---|
 * | normwise κ1 / κ∞, Hager–Higham | 4-11, typically 5 | lower bound |
 * | normwise κ1 / κ∞, block (t) | ~4t, 8 for t = 2 | lower bound |
 * | Skeel cond(A) / cond(A, x) | as the 1-norm estimator | lower bound |
 * | mixed / componentwise | as the 1-norm estimator | lower bound |
 * | κ2, Lanczos | 2 per step, <= 2 · lanczos_steps | lower bound |
 * | forward_error_bound | 3 estimator runs | first-order bound |
 * | ICE (NumericStats) | none, O(nnz(L + U)) | hint, sits low: |
 * | | | trigger condest at 10 x hint |
 *
 * Every 1-norm estimate is attained by a vector (‖B v‖1 / ‖v‖1), so it
 * never exceeds the true norm.  Measured with `gtlu_bench --cond T2`
 * (248 gallery matrices, exact references): both 1-norm estimators are
 * exact on the median of every family; the block method (t = 2) stays
 * within 1.4x everywhere, Hager–Higham within 2x except on the matrices
 * built to fool it, where it is 100-10^5x low and still reports
 * `reliable` (it cannot know).  κ2 by 12 Lanczos steps: within 1.15x.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

// --------------------------------------------------------------------
// the operator interface
// --------------------------------------------------------------------

/// A square matrix A known through products and solves: what every
/// estimator here needs, and all of it.  A factorisation exposes its
/// factors through `solve`; the products come from the matrix itself
/// (`CscConditionOperator` for a CSC matrix).  Not thread-safe (a solve
/// uses the factorisation's workspace).
class ConditionOperator
{
public:
  ConditionOperator() = default;
  virtual ~ConditionOperator() = default;

  /// The order n of A.
  [[nodiscard]] virtual Index size() const noexcept = 0;
  /// y = A x, or y = A^T x with `transpose` (x, y of size n).
  virtual void multiply(std::span<const double> x,
                        std::span<double> y,
                        bool transpose) const = 0;
  /// y = |A| x, or |A|^T x with `transpose` (|A| entrywise; x >= 0).
  virtual void abs_multiply(std::span<const double> x,
                            std::span<double> y,
                            bool transpose) const = 0;
  /// x <- A^-1 x, or A^-T x with `transpose`, in place on the factors.
  /// `Status::ok`, or the factorisation's failure.
  [[nodiscard]] virtual Status solve(std::span<double> x, bool transpose) = 0;

protected:
  ConditionOperator(const ConditionOperator&) = default;
  ConditionOperator(ConditionOperator&&) = default;
  ConditionOperator& operator=(const ConditionOperator&) = default;
  ConditionOperator& operator=(ConditionOperator&&) = default;
};

/// A matrix in the CSC order of a `Pattern` (the products), the solves
/// left to the factorisation that derives from it.  Holds references:
/// the pattern and the values must outlive it.
class CscConditionOperator : public ConditionOperator
{
public:
  CscConditionOperator(const Pattern& pattern,
                       std::span<const double> values) noexcept
      : m_pattern_(&pattern)
      , m_values_(values)
  {
  }
  [[nodiscard]] Index size() const noexcept override { return m_pattern_->n; }
  void multiply(std::span<const double> x,
                std::span<double> y,
                bool transpose) const override;
  void abs_multiply(std::span<const double> x,
                    std::span<double> y,
                    bool transpose) const override;
  [[nodiscard]] const Pattern& pattern() const noexcept { return *m_pattern_; }
  [[nodiscard]] std::span<const double> values() const noexcept
  {
    return m_values_;
  }

private:
  const Pattern* m_pattern_;
  std::span<const double> m_values_;
};

/// The sparse LU as a `ConditionOperator`: A = `values` (the matrix of
/// the last factor / refactor of `lu`), the solves on its factors
/// (`Numeric::solve` / `solve_transpose`, counted in its stats).  Holds
/// references: `lu`, its pattern and `values` must outlive it.
class FactorConditionOperator final : public CscConditionOperator
{
public:
  FactorConditionOperator(Numeric& lu, std::span<const double> values) noexcept;
  [[nodiscard]] Status solve(std::span<double> x, bool transpose) override;

private:
  Numeric* m_lu_;
};

/// R A C for positive diagonal scalings r, c (`Scaling::max`'s powers of
/// two, or the caller's): products scale around those of `base`, the
/// solves are C^-1 A^-1 R^-1 and R^-1 A^-T C^-1.  Holds references.
class ScaledConditionOperator final : public ConditionOperator
{
public:
  ScaledConditionOperator(ConditionOperator& base,
                          std::span<const double> r,
                          std::span<const double> c) noexcept
      : m_base_(&base)
      , m_r_(r)
      , m_c_(c)
  {
  }
  [[nodiscard]] Index size() const noexcept override { return m_base_->size(); }
  void multiply(std::span<const double> x,
                std::span<double> y,
                bool transpose) const override;
  void abs_multiply(std::span<const double> x,
                    std::span<double> y,
                    bool transpose) const override;
  [[nodiscard]] Status solve(std::span<double> x, bool transpose) override;

private:
  void scaled_product(std::span<const double> x,
                      std::span<double> y,
                      bool transpose,
                      bool absolute) const;
  ConditionOperator* m_base_;
  std::span<const double> m_r_;
  std::span<const double> m_c_;
  mutable std::vector<double> m_tmp_ {};
};

// --------------------------------------------------------------------
// 1-norm estimation of an implicit matrix B
// --------------------------------------------------------------------

/// The 1-norm estimator (`CondOptions::estimator`).
enum class NormEstimator : std::uint8_t
{
  /// Hager's gradient ascent with Higham's tests and extra vector
  /// (Ha84, Hi88): one vector at a time, at most `max_iter` B / B^T
  /// pairs + 1.  Usually within 3x; fooled by matrices built against it
  /// (the extra vector catches the classic ones, not all).
  hager,
  /// Higham–Tisseur block estimator (HT00): `block_size` vectors at a
  /// time, random ±1 columns, parallel-column and index-history tests.
  /// About t times the cost of `hager` per iteration, more accurate
  /// (exact in most cases) and rarely fooled.  Default.
  block,
};

/// "hager", "block".
[[nodiscard]] std::string_view norm_estimator_name(NormEstimator e) noexcept;

/// B x (transpose false) or B^T x (true) in place; `Status::ok` or the
/// failure of the underlying solve.
using ApplyOperator = std::function<Status(std::span<double>, bool)>;

struct NormEstimateOptions
{
  NormEstimator method {NormEstimator::block};
  /// t of the block method, 1..16; t = 1 is Hager–Higham (`hager`,
  /// HT00's algorithm with one vector plus Higham's extra vector).  2 is
  /// the HT00 recommendation for condition estimation; 3-4 add
  /// reliability for t times the cost.  Clamped to n.
  std::int32_t block_size {2};
  /// The iteration cap (Hi88 and HT00 use 5); >= 2.
  std::int32_t max_iter {5};
  /// Seed of the ±1 columns of the block method (splitmix64: the same
  /// estimate on every platform and run).
  std::uint64_t seed {0x9e3779b97f4a7c15ULL};
};

struct NormEstimate
{
  /// The estimate of ‖B‖1: ‖B v‖1 for a v with ‖v‖1 = 1, so a lower
  /// bound (exact for n <= 4 with the block method, which then computes
  /// every column).
  double value {0.0};
  /// The method's own stopping test fired (no iteration cap).
  bool converged {false};
  /// `converged`, every application ok and finite, and for `hager` the
  /// extra test vector did not beat the iterates (Hi88: the iteration
  /// was then misled).  A guide, not a guarantee.
  bool reliable {false};
  /// B and B^T applications (= solves for an inverse).
  std::int32_t products {0};
  std::int32_t iterations {0};
  /// `ok`, or the failure of an application (value then a lower bound
  /// from what was computed, reliable false).
  Status status {Status::ok};
};

/// ‖B‖1 of an n x n matrix B given through `apply`, for any operator
/// the caller only applies (A^-1 through a factorisation, (R A C)^-1 =
/// C^-1 A^-1 R^-1 through the unscaled factors, a Schur complement).
/// ‖B‖∞ = ‖B^T‖1: swap the transpose flag inside `apply`.  Allocates
/// O(t · n).  A failed application ends the iteration with the
/// estimate so far (`status` = the failure; 0 when the first one
/// fails).  `Status::invalid` for n < 0 or an empty `apply`; 0 for
/// n = 0.
[[nodiscard]] NormEstimate estimate_norm1(Index n,
                                          const ApplyOperator& apply,
                                          const NormEstimateOptions& opts = {});

// --------------------------------------------------------------------
// condition numbers
// --------------------------------------------------------------------

/// The norm of a normwise condition number (`CondOptions::norm`).
enum class CondNorm : std::uint8_t
{
  one,  ///< κ1 = ‖A‖1 ‖A^-1‖1 (LAPACK's rcond norm 'O')
  inf,  ///< κ∞ = ‖A‖∞ ‖A^-1‖∞ = κ1(A^T); the componentwise kinds
  two,  ///< κ2 = σ_max / σ_min (Lanczos; normwise only)
};

/// Which condition number (`CondOptions::kind`).
enum class CondKind : std::uint8_t
{
  /// ‖A‖ ‖A^-1‖ (`norm` one, inf or two).
  normwise,
  /// Skeel: cond(A) = ‖ |A^-1| |A| ‖∞; with x, cond(A, x) =
  /// ‖ |A^-1| |A| |x| ‖∞ / ‖x‖∞ (Sk79, Hi02 §7.2).  Invariant under
  /// row scaling of A.  `norm` inf.
  skeel,
  /// mixed, for A x = b (x and b given; b empty = 0): ‖ |A^-1| (|A| |x|
  /// + |b|) ‖∞ / ‖x‖∞, the normwise forward error per unit componentwise
  /// backward error (Hi02 Thm 7.4, De06).  `norm` inf.
  mixed,
  /// componentwise, for A x = b: ‖ |A^-1| (|A| |x| + |b|) / |x| ‖∞, the
  /// largest relative error of one component per unit componentwise
  /// backward error (zero x_i are skipped: their relative error is not
  /// defined).  `norm` inf.
  componentwise,
};

/// "one" / "inf" / "two", "normwise" / "skeel" / "mixed" /
/// "componentwise".
[[nodiscard]] std::string_view cond_norm_name(CondNorm n) noexcept;
[[nodiscard]] std::string_view cond_kind_name(CondKind k) noexcept;

struct CondOptions
{
  CondNorm norm {CondNorm::one};
  CondKind kind {CondKind::normwise};
  /// The 1-norm estimator of every kind but κ2.
  NormEstimator estimator {NormEstimator::block};
  std::int32_t block_size {2};
  std::int32_t max_iter {5};
  /// κ2: Lanczos bidiagonalisation steps on A and on A^-1 (each step one
  /// product with the operator and one with its transpose), 2..64,
  /// stopped early when the largest Ritz value moves less than
  /// `lanczos_tol` (relative).  The estimate grows with the steps
  /// towards the true σ_max / (1 / σ_min) from below.
  std::int32_t lanczos_steps {12};
  double lanczos_tol {1e-3};
  std::uint64_t seed {0x9e3779b97f4a7c15ULL};
  /// The condition number of R A C instead of A, with R, C the
  /// power-of-two max scaling of `Scaling::max` (detail::equilibrate),
  /// whatever the factor used: how far gtlu's equilibration lowers κ.
  /// The componentwise kinds are invariant under the row scaling (not
  /// under the column scaling).  CSC operators only (`invalid` else).
  bool equilibrate {false};
};

struct CondEstimate
{
  /// The estimate of κ; +Inf when a solve failed or overflowed (A
  /// singular to working precision).
  double kappa {0.0};
  /// 1 / κ (LAPACK style: 0 means singular to working precision; 1 for
  /// n = 0).
  double rcond {1.0};
  /// normwise: ‖A‖ (exact; κ2: the σ_max estimate) and the estimate of
  /// ‖A^-1‖ (κ2: 1 / σ_min); -1 for the other kinds.
  double norm_a {-1.0};
  double norm_inv {-1.0};
  /// Every estimator here returns a lower bound of the exact condition
  /// number of the factored matrix (the factors' A^-1, which differs
  /// from the true one by O(κ eps)).
  bool lower_bound {true};
  /// The estimator converged by its own test and every solve was ok.
  bool reliable {false};
  std::int32_t solves {0};  ///< solves + transpose solves
  std::int32_t products {0};  ///< products with A / A^T (κ2)
  CondNorm norm {CondNorm::one};
  CondKind kind {CondKind::normwise};
};

/// The condition number `opts` asks for, of the operator.  x (and b)
/// for the kinds that need them: skeel (x optional), mixed and
/// componentwise (x required, b optional = 0).  `invalid`: a bad
/// option, a size mismatch, a componentwise kind with `norm` not inf.
/// A solve that fails gives κ = +Inf (rcond 0), not an error.
[[nodiscard]] Expected<CondEstimate> condest(ConditionOperator& op,
                                             const CondOptions& opts = {},
                                             std::span<const double> x = {},
                                             std::span<const double> b = {});

/// The same on the LU factors of A = `values` (the matrix of the last
/// factor / refactor of `lu`; any backend with `solve_transpose`).
[[nodiscard]] Expected<CondEstimate> condest(Numeric& lu,
                                             std::span<const double> values,
                                             const CondOptions& opts = {},
                                             std::span<const double> x = {},
                                             std::span<const double> b = {});

/// 1 / κ of `condest(lu, values, opts)`: 0 when A is singular to
/// working precision (a failed solve, an overflow), LAPACK's convention.
[[nodiscard]] Expected<double> rcond(Numeric& lu,
                                     std::span<const double> values,
                                     const CondOptions& opts = {});

/// The error bounds of a computed solution x̂ of A x = b (Hi02 §7.1-7.2,
/// De06), all ∞-norm and to first order in the backward error.
struct ForwardErrorBound
{
  /// ω: the componentwise backward error (Oettli–Prager), max_i |b −
  /// A x̂|_i / (|A| |x̂| + |b|)_i.
  double berr {0.0};
  /// cond_mixed = ‖ |A^-1| (|A| |x̂| + |b|) ‖∞ / ‖x̂‖∞ and
  /// cond_comp = ‖ |A^-1| (|A| |x̂| + |b|) / |x̂| ‖∞ (estimates).
  double cond_mixed {0.0};
  double cond_comp {0.0};
  /// ‖x − x̂‖∞ / ‖x̂‖∞ <~ normwise = ω · cond_mixed, and max_i |x_i −
  /// x̂_i| / |x̂_i| <~ componentwise = ω · cond_comp (first order: the
  /// error bounds of De06, the extra-precise refinement's own
  /// definitions, here with the working-precision residual).
  double normwise {0.0};
  double componentwise {0.0};
  /// The residual bound of Hi02 (7.31), rounding of the residual
  /// included: ‖ |A^-1| (|r| + γ_{n+1} (|A| |x̂| + |b|)) ‖∞ / ‖x̂‖∞ with
  /// γ_k = k u / (1 − k u).  Holds without the first-order assumption,
  /// up to the estimator's own underestimate.
  double residual_normwise {0.0};
  /// The estimators converged, every solve was ok, and De06's trust
  /// test cond_mixed · max(10, sqrt(n)) · eps < 1 holds (beyond it the
  /// first-order bounds say little).
  bool reliable {false};
  std::int32_t solves {0};
};

/// The bounds of x̂ = `x` for A x = `b`.  `invalid` on a size mismatch;
/// a zero x̂ gives cond_mixed / normwise = +Inf.
[[nodiscard]] Expected<ForwardErrorBound> forward_error_bound(
    ConditionOperator& op,
    std::span<const double> x,
    std::span<const double> b,
    const CondOptions& opts = {});

/// The same on the LU factors of A = `values`.
[[nodiscard]] Expected<ForwardErrorBound> forward_error_bound(
    Numeric& lu,
    std::span<const double> values,
    std::span<const double> x,
    std::span<const double> b,
    const CondOptions& opts = {});

// --------------------------------------------------------------------
// incremental condition estimation of a triangular factor
// --------------------------------------------------------------------

/// A triangular factor stored by rows: row i holds the strictly
/// triangular entries `values[ptr[i] .. ptr[i+1])` in the columns
/// `cols[...]` (all > i for `upper`, all < i otherwise), and the
/// diagonal `diag` (empty: unit diagonal).
struct TriangularRows
{
  Index n {0};
  std::span<const Index> ptr {};
  std::span<const Index> cols {};
  std::span<const double> values {};
  std::span<const double> diag {};
  bool upper {true};
};

struct IceEstimate
{
  /// 1 / ‖T^-1 x‖2 for the unit x that ICE grows: an upper bound of
  /// σ_min(T); 0 for a zero pivot, -1 not computed.
  double sigma_min {-1.0};
  /// max_i ‖row i of T‖2: a lower bound of σ_max(T) (>= σ_max / sqrt(n)).
  double sigma_max {-1.0};
  /// sigma_max / sigma_min: a lower bound of κ2(T); +Inf singular.
  double kappa {-1.0};
};

/// Bischof's incremental condition estimation (Bi90) of a triangular
/// factor: the smallest singular value grown one row at a time (upper:
/// from the last row up, lower: from the first down), each step the
/// optimal 2x2 combination of the old vector and the new unit vector.
/// O(n + nnz) time, `work` of size n (no allocation).  `work` too short
/// or a malformed T: sigma_min -1.
[[nodiscard]] IceEstimate incremental_condition(
    const TriangularRows& t, std::span<double> work) noexcept;

}  // namespace gtlu
