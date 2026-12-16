// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      perturb.hpp
 * @brief     Perturbation studies shared by gtlu_bench and gtlu_tests:
 *            noise in A, in b and in both against the classical and the
 *            componentwise (Skeel) bounds; many right-hand sides; special
 *            right-hand sides (docs/benchmarks.md, "Perturbation")
 *
 * Verdicts follow the stability rules of docs/benchmarks.md: PASS,
 * WARN (a reported failure, a perturbed pivot, an accuracy note), FAIL
 * (a result outside 10x its bound, a non-finite or a silent wrong x).
 */

#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtlu/sparse_lu.hpp>

#include "matrix.hpp"

namespace gtlu_bench
{

inline constexpr double k_eps = std::numeric_limits<double>::epsilon();
inline constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();
/// The safety factor on every perturbation bound.
inline constexpr double k_safety = 10.0;

/// The dense facts of a small matrix: κ1 and |A^-1| (row-major), from a
/// dense LU with partial pivoting; nullopt when singular or n > max_n.
struct Dense
{
  std::size_t n {0};
  double kappa1 {0.0};
  std::vector<double> inv {};  ///< A^-1, row-major
};
[[nodiscard]] std::optional<Dense> dense_of(const gtlu::Pattern& p,
                                            const std::vector<double>& v,
                                            gtlu::Index max_n);

/// x = op(A) y (op = A or A^T).
[[nodiscard]] std::vector<double> apply(const gtlu::Pattern& p,
                                        const std::vector<double>& v,
                                        const std::vector<double>& y,
                                        bool transpose);

/// The solve of `num` in the four flavours: plain / refined (with
/// `values`), A / A^T.
[[nodiscard]] gtlu::Expected<> solve_with(gtlu::Numeric& num,
                                          std::span<const double> values,
                                          std::span<double> x,
                                          bool transpose,
                                          bool refine);

[[nodiscard]] double inf_norm(const std::vector<double>& x) noexcept;
[[nodiscard]] double norm1(const std::vector<double>& x) noexcept;
/// ‖x − y‖1 / ‖y‖1 (‖x − y‖1 when y = 0): the norm of κ1 = condest.
[[nodiscard]] double rel_diff1(const std::vector<double>& x,
                               const std::vector<double>& y) noexcept;
/// ‖x − y‖∞ / ‖y‖∞ (‖x − y‖∞ when y = 0).
[[nodiscard]] double rel_diff(const std::vector<double>& x,
                              const std::vector<double>& y) noexcept;

enum class RhsNoise : std::uint8_t
{
  componentwise,  ///< b_i (1 + σ u_i)
  normwise,  ///< b + σ ‖b‖1 d / ‖d‖1, d a random direction
};

struct NoiseCase
{
  double eps_a {0.0};  ///< a_ij (1 + eps_a u): ‖δA‖ / ‖A‖ <= eps_a
  double eps_b {0.0};
  RhsNoise kind {RhsNoise::componentwise};
  bool transpose {false};
  bool refine {false};
  std::uint64_t seed {1};
};

struct Verdict
{
  std::string verdict {"PASS"};
  std::string threshold {};
  void raise(const std::string& v, const std::string& why);
};

struct NoiseResult
{
  NoiseCase c {};
  std::string failure {};  ///< factor / solve error message, if any
  std::int32_t perturbations {0};
  double kappa {k_nan};  ///< κ1(A) (condest, else dense)
  double eps_a_eff {0.0};  ///< max |δa_ij| / |a_ij| (>= ‖δA‖1 / ‖A‖1)
  double eps_b_eff {0.0};  ///< ‖δb‖1 / ‖b‖1
  double dx {k_nan};  ///< ‖x̃ − x‖1 / ‖x‖1 (against the κ1 bound)
  double dx_inf {k_nan};  ///< ‖x̃ − x‖∞ / ‖x‖∞ (against Skeel's)
  double bound {
      k_nan};  ///< κ/(1 − κ ε_A)(ε_A + ε_b) + c·eps·κ; NaN: κ ε_A >= 1
  double ratio {k_nan};  ///< dx / bound
  double skeel_bound {k_nan};  ///< componentwise (Skeel) bound, small n
  double skeel_ratio {k_nan};
  double omega {k_nan};  ///< backward error of x̃ on the perturbed system
  Verdict v {};
};

/// One noise case on `m` (values `v`, exact solution `x_true`): factor
/// A + δA on `sym`'s analysis, solve the noisy rhs, compare with the
/// bounds.  `kappa`: κ1(A) of the unperturbed matrix; `dense`: its dense
/// facts when cheap (the Skeel bound).
[[nodiscard]] NoiseResult noise_case(const Matrix& m,
                                     const gtlu::SymbolicPtr& sym,
                                     const std::vector<double>& v,
                                     const std::vector<double>& x_true,
                                     double kappa,
                                     const Dense* dense,
                                     const NoiseCase& c,
                                     double floor_c = 1e3);

/// The (ε_A, ε_b) grid: tier T0 / T1: ε <= 1e-8; T2: every pair of the
/// diagonal plus the off-diagonal pairs of docs/benchmarks.md.
[[nodiscard]] std::vector<std::pair<double, double>> noise_pairs(
    const std::string& tier);

struct MultiRhsResult
{
  int solves {0};
  bool deterministic {true};  ///< the first b solved again: bit-identical
  std::uint64_t allocations {0};  ///< during the plain solves (counter)
  double worst_omega {0.0};
};

/// `count` noisy right-hand sides on one factor (plain solves);
/// `allocations` counts allocations when given.
[[nodiscard]] MultiRhsResult multi_rhs(
    gtlu::Numeric& num,
    const Matrix& m,
    const std::vector<double>& v,
    int count,
    const std::function<std::uint64_t()>& allocations = {});

struct SpecialRhsResult
{
  std::string name;
  bool transpose {false};
  Verdict v {};
};

/// b = 0 (x exactly 0), b = e_j (a column of A^-1), |b_i| over
/// 1e-12..1e12, and a NaN / Inf in b (reported, rhs unchanged).
[[nodiscard]] std::vector<SpecialRhsResult> special_rhs(
    gtlu::Numeric& num,
    const Matrix& m,
    const std::vector<double>& v,
    bool has_transpose,
    double floor_c = 1e3);

}  // namespace gtlu_bench
