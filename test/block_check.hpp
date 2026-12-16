// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_check.hpp
 * @brief     Accuracy metrics of a solve against a known x_true: backward
 *            error, forward error, condition estimate, and the noise
 *            families (A, b, A + b) with their first-order bounds
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

#include "block_cases.hpp"

namespace gtlu::cases
{

inline constexpr double k_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] inline double rel_err_inf(std::span<const double> x,
                                        std::span<const double> ref)
{
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    num = std::max(num, std::abs(x[i] - ref[i]));
    den = std::max(den, std::abs(ref[i]));
  }
  return den > 0.0 ? num / den : num;
}

/// What one factor + solve achieved.
struct Metrics
{
  bool factored {false};
  Status status {Status::ok};
  double berr {-1.0};  ///< componentwise backward error of the solve
  double fwd {-1.0};  ///< ‖x − x_true‖∞ / ‖x_true‖∞
  double berr_t {-1.0};  ///< of solve_transpose against A^T x_true
  double condest {-1.0};
  NumericStats stats {};
  std::size_t fill {0};
  std::size_t memory {0};
};

/// factor A, solve A x = A x_true, A^T y = A^T x_true; condest
[[nodiscard]] inline Metrics measure(const Case& c, const Options& opts)
{
  Metrics m;
  auto sym = gtlu::analyze(Backend::builtin, c.pattern, opts);
  if (!sym) {
    m.status = sym.error().status;
    return m;
  }
  Numeric num(*sym);
  auto ok = num.factor(c.values);
  if (!ok) {
    m.status = ok.error().status;
    return m;
  }
  m.factored = true;
  const auto xt = x_true(c.pattern.n);
  std::vector<double> b(xt.size());
  gtlu::multiply(c.pattern, c.values, xt, b);
  std::vector<double> x = b;
  if (!num.solve(c.values, x)) {
    m.factored = false;
    return m;
  }
  m.berr = backward_error(c.pattern, c.values, x, b).value_or(1.0);
  m.fwd = rel_err_inf(x, xt);
  std::vector<double> bt(xt.size());
  gtlu::multiply(c.pattern, c.values, xt, bt, /*transpose=*/true);
  std::vector<double> y = bt;
  if (num.solve_transpose(c.values, y)) {
    m.berr_t = backward_error(c.pattern, c.values, y, bt, /*transpose=*/true)
                   .value_or(1.0);
  }
  m.condest = num.condest(c.values).value_or(-1.0);
  m.stats = num.stats();
  m.fill = num.fill_nnz();
  m.memory = num.memory_bytes();
  return m;
}

/// The noise families: A perturbed entrywise by (1 + δ u), b by
/// (1 + δ u), or both (u uniform in [-1, 1]).  `solve` solves the
/// perturbed system; returns ‖x̂ − x_true‖∞ / ‖x_true‖∞ and the
/// first-order bound c · κ (δ_A + δ_b) / (1 − κ δ_A) (Higham, Accuracy
/// and Stability, Thm 7.2, in the ∞-norm with the 1-norm condest as κ),
/// with c = 10 and a roundoff floor of 1e3 · eps · κ.
struct NoiseResult
{
  double fwd {0.0};
  double bound {0.0};
};

enum class Noise : std::uint8_t
{
  a,
  b,
  ab,
};

[[nodiscard]] inline NoiseResult noise_run(
    const Case& c,
    Noise family,
    double delta,
    double kappa,
    const std::function<bool(const std::vector<double>& values,
                             std::vector<double>& rhs)>& solve)
{
  Rng rng(12345);
  const auto xt = x_true(c.pattern.n);
  std::vector<double> b(xt.size());
  gtlu::multiply(c.pattern, c.values, xt, b);
  std::vector<double> va = c.values;
  const bool pa = family != Noise::b;
  const bool pb = family != Noise::a;
  if (pa) {
    for (auto& v : va) {
      v *= 1.0 + (delta * rng.uniform(-1.0, 1.0));
    }
  }
  if (pb) {
    for (auto& v : b) {
      v *= 1.0 + (delta * rng.uniform(-1.0, 1.0));
    }
  }
  NoiseResult r;
  std::vector<double> x = b;
  if (!solve(va, x)) {
    r.fwd = std::numeric_limits<double>::infinity();
    return r;
  }
  r.fwd = rel_err_inf(x, xt);
  const double da = pa ? delta : 0.0;
  const double db = pb ? delta : 0.0;
  const double denom = std::max(1e-3, 1.0 - (kappa * da));
  r.bound =
      std::min(1.0, (10.0 * kappa * (da + db) / denom) + (1e3 * k_eps * kappa));
  return r;
}

}  // namespace gtlu::cases
