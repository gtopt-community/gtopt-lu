// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_complex.hpp
 * @brief     Complex sparse LU (std::complex<double>) on the real analysis
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A x = b with complex values: the bus admittance matrix Y = G + jB and
 * the current-injection form I = Y V, shifted descriptor pencils
 * (J − σE) of a shift-invert eigensolver, frequency sweeps Y(ω).
 *
 * The analysis depends on the pattern only, so the complex factors reuse
 * the `Symbolic` of `gtlu::analyze` as it is: one `SymbolicPtr` may feed
 * real `Numeric`s and `ComplexNumeric`s at once (each per thread).  The
 * builtin kernels are templates on the scalar (src/sparse_lu_kernels.hpp);
 * `ComplexNumeric` runs their `std::complex<double>` instance with every
 * option of the real factor:
 *
 * - the pivot tests, the threshold rule, the growth and the 2x2 block
 *   test use the modulus |z| = sqrt(re² + im²);
 * - `Scaling::max` takes the row / column maxima of |a_ij| and scales by
 *   real powers of two (exact);
 * - the static-pivot perturbation replaces a tiny d_k by
 *   sqrt(eps)·s_k·d_k/|d_k| (the phase of d_k kept; +sqrt(eps)·s_k when
 *   d_k = 0);
 * - `condest` is the complex Hager–Higham estimator (LAPACK zlacn2);
 * - refinement and `backward_error` use the Oettli–Prager componentwise
 *   backward error with |·| the modulus.
 *
 * Three solves: A x = b, Aᵀ x = b (plain transpose: the complex
 * symmetric Y has Yᵀ = Y) and Aᴴ x = b (conjugate transpose: adjoints,
 * left eigenvectors, the condition estimator).
 *
 * Backends: the builtin one only.  The backend tables
 * (`Symbolic::Ops`, KLU / SuperLU through `set_external_backend_probe`,
 * Eigen) carry `double` values; a `ComplexNumeric` on another backend's
 * `Symbolic` refuses every factor with `Status::unavailable`
 * (`supports_complex`).
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

using Complex = std::complex<double>;

/// Which operator a complex solve / product applies.
enum class SolveOp : std::uint8_t
{
  none,  ///< A
  transpose,  ///< Aᵀ (no conjugation)
  conjugate_transpose,  ///< Aᴴ = conj(A)ᵀ
};

/// true for the backends whose `Symbolic` a `ComplexNumeric` can factor:
/// the builtin one.  The external tables are real-only.
[[nodiscard]] constexpr bool supports_complex(Backend b) noexcept
{
  return b == Backend::builtin;
}

/// Per-thread complex factors of one (builtin) `Symbolic`: the same
/// contract as `Numeric` (factor / refactor / solve in place, no
/// allocation after the first factor, one thread at a time).
class ComplexNumeric
{
public:
  using value_type = Complex;

  explicit ComplexNumeric(SymbolicPtr symbolic) noexcept;
  ~ComplexNumeric();
  ComplexNumeric(const ComplexNumeric&) = delete;
  ComplexNumeric& operator=(const ComplexNumeric&) = delete;
  ComplexNumeric(ComplexNumeric&&) noexcept;
  ComplexNumeric& operator=(ComplexNumeric&&) noexcept;

  /// Factor with the pivoting of the symbolic's options; `values` in the
  /// pattern's CSC order.  `unavailable` for a non-builtin symbolic.
  [[nodiscard]] Expected<> factor(std::span<const Complex> values);
  /// Refactor with the pivot sequence of the last `factor` (a `factor`
  /// when there is none), as `Numeric::refactor`.
  [[nodiscard]] Expected<> refactor(std::span<const Complex> values);
  /// A x = rhs in place.
  [[nodiscard]] Expected<> solve(std::span<Complex> rhs);
  /// Aᵀ x = rhs in place (no conjugation).
  [[nodiscard]] Expected<> solve_transpose(std::span<Complex> rhs);
  /// Aᴴ x = rhs in place.
  [[nodiscard]] Expected<> solve_conjugate_transpose(std::span<Complex> rhs);
  /// op(A) x = rhs in place.
  [[nodiscard]] Expected<> solve(SolveOp op, std::span<Complex> rhs);
  /// The refined solves of `Options::refine_max_iter` against A =
  /// `values` (as `Numeric::solve(values, rhs)`; off: the plain solve bit
  /// for bit).
  [[nodiscard]] Expected<> solve(std::span<const Complex> values,
                                 std::span<Complex> rhs);
  [[nodiscard]] Expected<> solve_transpose(std::span<const Complex> values,
                                           std::span<Complex> rhs);
  [[nodiscard]] Expected<> solve_conjugate_transpose(
      std::span<const Complex> values, std::span<Complex> rhs);
  [[nodiscard]] Expected<> solve(SolveOp op,
                                 std::span<const Complex> values,
                                 std::span<Complex> rhs);
  /// 1-norm condition estimate κ1(A) on the factors of A = `values`
  /// (complex Hager–Higham, LAPACK zlacn2: solves with A and Aᴴ).
  [[nodiscard]] Expected<double> condest(std::span<const Complex> values);

  [[nodiscard]] bool factored() const noexcept;
  /// Bytes of the factors and every workspace of this object.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  /// nnz(L + U) (the diagonal counted once).
  [[nodiscard]] std::size_t fill_nnz() const noexcept;
  [[nodiscard]] const NumericStats& stats() const noexcept { return m_stats_; }
  [[nodiscard]] const SymbolicPtr& symbolic() const noexcept
  {
    return m_symbolic_;
  }

private:
  struct Impl;
  [[nodiscard]] Expected<> run_factor(std::span<const Complex> values,
                                      bool refactor);
  [[nodiscard]] Expected<> refined_solve(SolveOp op,
                                         std::span<const Complex> values,
                                         std::span<Complex> rhs);
  [[nodiscard]] Status raw_solve(SolveOp op, std::span<Complex> rhs) noexcept;

  SymbolicPtr m_symbolic_;
  std::unique_ptr<Impl> m_impl_;
  bool m_factored_ {false};
  NumericStats m_stats_ {};
};

/// The numeric class of a scalar type: `Numeric` for double,
/// `ComplexNumeric` for std::complex<double> (generic callers such as an
/// eigensolver that runs real or complex shifts).
template<class T>
struct numeric_for;
template<>
struct numeric_for<double>
{
  using type = Numeric;
};
template<>
struct numeric_for<Complex>
{
  using type = ComplexNumeric;
};
template<class T>
using NumericFor = numeric_for<T>::type;

/// y = op(A) x, A = `values` in the CSC order of `p` (sizes unchecked).
void multiply(const Pattern& p,
              std::span<const Complex> values,
              std::span<const Complex> x,
              std::span<Complex> y,
              SolveOp op = SolveOp::none) noexcept;

/// The componentwise backward error of x for op(A) x = b: max_i |b −
/// op(A) x|_i / (|op(A)||x| + |b|)_i (Oettli–Prager, |·| the modulus),
/// 0/0 as 0, a nonzero residual over 0 or any NaN / Inf as +Inf; nullopt
/// on a size mismatch.
[[nodiscard]] std::optional<double> backward_error(
    const Pattern& p,
    std::span<const Complex> values,
    std::span<const Complex> x,
    std::span<const Complex> b,
    SolveOp op = SolveOp::none);

}  // namespace gtlu
