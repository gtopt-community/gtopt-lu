// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      perturb.cpp
 * @brief     Perturbation studies shared by gtlu_bench and gtlu_tests
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <span>
#include <utility>

#include "perturb.hpp"

namespace gtlu_bench
{

namespace
{

[[nodiscard]] int rank_of(const std::string& v) noexcept
{
  if (v == "PASS") {
    return 0;
  }
  return v == "WARN" ? 1 : 2;
}

}  // namespace

gtlu::Expected<> solve_with(gtlu::Numeric& num,
                            std::span<const double> values,
                            std::span<double> x,
                            bool transpose,
                            bool refine)
{
  if (refine) {
    return transpose ? num.solve_transpose(values, x) : num.solve(values, x);
  }
  return transpose ? num.solve_transpose(x) : num.solve(x);
}

namespace
{

[[nodiscard]] bool all_finite(const std::vector<double>& x) noexcept
{
  return std::ranges::all_of(x, [](double v) { return std::isfinite(v); });
}

}  // namespace

void Verdict::raise(const std::string& v, const std::string& why)
{
  if (rank_of(v) > rank_of(verdict)) {
    verdict = v;
    threshold = why;
  }
}

std::optional<Dense> dense_of(const gtlu::Pattern& p,
                              const std::vector<double>& v,
                              gtlu::Index max_n)
{
  if (p.n > max_n || p.n <= 0) {
    return std::nullopt;
  }
  const auto n = static_cast<std::size_t>(p.n);
  std::vector<double> a(n * n, 0.0);
  double anorm = 0.0;
  for (gtlu::Index j = 0; j < p.n; ++j) {
    double col = 0.0;
    for (gtlu::Index k = p.col_ptr[j]; k < p.col_ptr[j + 1]; ++k) {
      const auto q = static_cast<std::size_t>(k);
      a[(static_cast<std::size_t>(p.row_idx[k]) * n)
        + static_cast<std::size_t>(j)] += v[q];
      col += std::abs(v[q]);
    }
    anorm = std::max(anorm, col);
  }
  std::vector<std::size_t> piv(n);
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t best = k;
    for (std::size_t i = k + 1; i < n; ++i) {
      if (std::abs(a[(i * n) + k]) > std::abs(a[(best * n) + k])) {
        best = i;
      }
    }
    piv[k] = best;
    if (a[(best * n) + k] == 0.0) {
      return std::nullopt;
    }
    if (best != k) {
      std::swap_ranges(a.begin() + static_cast<std::ptrdiff_t>(k * n),
                       a.begin() + static_cast<std::ptrdiff_t>((k + 1) * n),
                       a.begin() + static_cast<std::ptrdiff_t>(best * n));
    }
    const double d = a[(k * n) + k];
    for (std::size_t i = k + 1; i < n; ++i) {
      const double l = a[(i * n) + k] / d;
      a[(i * n) + k] = l;
      if (l != 0.0) {
        for (std::size_t j = k + 1; j < n; ++j) {
          a[(i * n) + j] -= l * a[(k * n) + j];
        }
      }
    }
  }
  Dense out {.n = n, .kappa1 = 0.0, .inv = std::vector<double>(n * n)};
  double inorm = 0.0;
  std::vector<double> x(n);
  for (std::size_t j = 0; j < n; ++j) {
    std::ranges::fill(x, 0.0);
    x[j] = 1.0;
    for (std::size_t k = 0; k < n; ++k) {
      std::swap(x[k], x[piv[k]]);
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t k = 0; k < i; ++k) {
        x[i] -= a[(i * n) + k] * x[k];
      }
    }
    for (std::size_t i = n; i-- > 0;) {
      for (std::size_t k = i + 1; k < n; ++k) {
        x[i] -= a[(i * n) + k] * x[k];
      }
      x[i] /= a[(i * n) + i];
    }
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      out.inv[(i * n) + j] = x[i];
      s += std::abs(x[i]);
    }
    inorm = std::max(inorm, s);
  }
  out.kappa1 = anorm * inorm;
  if (!std::isfinite(out.kappa1)) {
    return std::nullopt;
  }
  return out;
}

std::vector<double> apply(const gtlu::Pattern& p,
                          const std::vector<double>& v,
                          const std::vector<double>& y,
                          bool transpose)
{
  std::vector<double> x(y.size());
  gtlu::multiply(p, v, y, x, transpose);
  return x;
}

double inf_norm(const std::vector<double>& x) noexcept
{
  double s = 0.0;
  for (const double v : x) {
    s = std::max(s, std::abs(v));
  }
  return s;
}

double norm1(const std::vector<double>& x) noexcept
{
  double s = 0.0;
  for (const double v : x) {
    s += std::abs(v);
  }
  return s;
}

double rel_diff1(const std::vector<double>& x,
                 const std::vector<double>& y) noexcept
{
  double d = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    d += std::abs(x[i] - y[i]);
  }
  const double ny = norm1(y);
  return ny > 0.0 ? d / ny : d;
}

double rel_diff(const std::vector<double>& x,
                const std::vector<double>& y) noexcept
{
  double d = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    d = std::max(d, std::abs(x[i] - y[i]));
  }
  const double ny = inf_norm(y);
  return ny > 0.0 ? d / ny : d;
}

namespace
{

/// |op(A)| y, op = A or A^T.
[[nodiscard]] std::vector<double> abs_apply(const gtlu::Pattern& p,
                                            const std::vector<double>& v,
                                            const std::vector<double>& y,
                                            bool transpose)
{
  std::vector<double> av(v.size());
  std::vector<double> ay(y.size());
  for (std::size_t k = 0; k < v.size(); ++k) {
    av[k] = std::abs(v[k]);
  }
  for (std::size_t k = 0; k < y.size(); ++k) {
    ay[k] = std::abs(y[k]);
  }
  return apply(p, av, ay, transpose);
}

/// |op(A)^-1| y from the dense inverse.
[[nodiscard]] std::vector<double> abs_inv_apply(const Dense& d,
                                                const std::vector<double>& y,
                                                bool transpose)
{
  const auto n = d.n;
  std::vector<double> out(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const double a = transpose ? d.inv[(j * n) + i] : d.inv[(i * n) + j];
      s += std::abs(a) * y[j];
    }
    out[i] = s;
  }
  return out;
}

/// ‖ |op(A)^-1| |op(A)| ‖∞ (Skeel's cond(A)).
[[nodiscard]] double skeel_cond(const Dense& d,
                                const gtlu::Pattern& p,
                                const std::vector<double>& v,
                                bool transpose)
{
  // the max over rows of |A^-1||A| 1 = ‖|A^-1||A|‖∞ (nonnegative)
  const std::vector<double> ones(d.n, 1.0);
  return inf_norm(
      abs_inv_apply(d, abs_apply(p, v, ones, transpose), transpose));
}

}  // namespace

NoiseResult noise_case(const Matrix& m,
                       const gtlu::SymbolicPtr& sym,
                       const std::vector<double>& v,
                       const std::vector<double>& x_true,
                       double kappa,
                       const Dense* dense,
                       const NoiseCase& c,
                       double floor_c)
{
  const double floor = floor_c * k_eps;
  NoiseResult r {.c = c, .kappa = kappa};
  std::mt19937_64 rng(c.seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  auto va = v;
  for (std::size_t k = 0; k < va.size(); ++k) {
    va[k] = v[k] * (1.0 + (c.eps_a * u(rng)));
    if (v[k] != 0.0) {
      r.eps_a_eff =
          std::max(r.eps_a_eff, std::abs(va[k] - v[k]) / std::abs(v[k]));
    }
  }
  const auto b = apply(m.pattern, v, x_true, c.transpose);
  auto bt = b;
  if (c.kind == RhsNoise::componentwise) {
    for (auto& bi : bt) {
      bi *= 1.0 + (c.eps_b * u(rng));
    }
  } else {
    std::vector<double> d(b.size());
    for (auto& di : d) {
      di = u(rng);
    }
    const double scale = c.eps_b * norm1(b) / std::max(norm1(d), 1e-300);
    for (std::size_t i = 0; i < b.size(); ++i) {
      bt[i] = b[i] + (scale * d[i]);
    }
  }
  {
    std::vector<double> db(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
      db[i] = bt[i] - b[i];
    }
    const double nb = norm1(b);
    r.eps_b_eff = nb > 0.0 ? norm1(db) / nb : norm1(db);
  }
  const bool singular_regime = !(kappa * c.eps_a < 1.0);

  gtlu::Numeric num(sym);
  if (auto ok = num.factor(va); !ok) {
    r.failure = "factor: " + ok.error().message;
    r.v.raise("WARN", "failure reported (factor of A + dA)");
    return r;
  }
  r.perturbations = num.stats().last_perturbations;
  auto x = bt;
  const auto solved = solve_with(num, va, x, c.transpose, c.refine);
  if (!solved) {
    r.failure = "solve: " + solved.error().message;
    r.v.raise("WARN", "failure reported (solve)");
    return r;
  }
  if (!all_finite(x)) {
    r.v.raise("FAIL", "solve returned ok with a non-finite x");
    return r;
  }
  r.dx = rel_diff1(x, x_true);
  r.dx_inf = rel_diff(x, x_true);
  r.omega = gtlu::backward_error(m.pattern, va, x, bt, c.transpose)
                .value_or(std::numeric_limits<double>::infinity());
  if (r.perturbations > 0) {
    r.v.raise("WARN", "perturbed pivots");
  }
  if (!singular_regime) {
    r.bound = (kappa / (1.0 - (kappa * c.eps_a)) * (r.eps_a_eff + r.eps_b_eff))
        + (floor * kappa);
    r.ratio = r.dx / r.bound;
    if (r.ratio > k_safety && r.perturbations == 0) {
      r.v.raise("FAIL", "dx above 10x the perturbation bound");
    }
    if (dense != nullptr && c.kind == RhsNoise::componentwise) {
      // |δA| <= w|A|, |δb| <= w|b|: ‖δx‖/‖x‖ <= w ‖|A^-1|(|A||x| +
      // |b|)‖ / ‖x‖ / (1 − w ‖|A^-1||A|‖)  (Skeel; Higham §7.2)
      const double w = std::max(r.eps_a_eff, r.eps_b_eff);
      const double sc = skeel_cond(*dense, m.pattern, v, c.transpose);
      if (w * sc < 1.0) {
        auto g = abs_apply(m.pattern, v, x_true, c.transpose);
        for (std::size_t i = 0; i < g.size(); ++i) {
          g[i] += std::abs(b[i]);
        }
        const double nx = inf_norm(x_true);
        const double cond_x =
            inf_norm(abs_inv_apply(*dense,
                                   abs_apply(m.pattern, v, x_true, c.transpose),
                                   c.transpose))
            / nx;
        r.skeel_bound = (w * inf_norm(abs_inv_apply(*dense, g, c.transpose))
                         / nx / (1.0 - (w * sc)))
            + (floor * cond_x);
        r.skeel_ratio = r.dx_inf / r.skeel_bound;
        if (r.skeel_ratio > k_safety && r.perturbations == 0) {
          r.v.raise("FAIL", "dx above 10x the componentwise (Skeel) bound");
        }
      }
    }
  } else if (r.perturbations == 0) {
    // A + δA may be singular: only a backward-stable x is acceptable
    if (!(r.omega <= (c.refine ? floor : 1e-8))) {
      r.v.raise("FAIL",
                "kappa*eps_a >= 1 and x is not backward stable on the "
                "perturbed system (silent wrong answer)");
    } else if (r.omega > floor) {
      r.v.raise("WARN", "kappa*eps_a >= 1: omega above c*eps (no refinement)");
    }
  }
  return r;
}

std::vector<std::pair<double, double>> noise_pairs(const std::string& tier)
{
  std::vector<std::pair<double, double>> out {
      {0.0, 1e-12},
      {0.0, 1e-8},
      {1e-12, 0.0},
      {1e-8, 0.0},
      {1e-12, 1e-12},
      {1e-8, 1e-8},
      {1e-12, 1e-8},
      {1e-8, 1e-12},
  };
  if (tier == "T2") {
    for (const auto& p :
         std::vector<std::pair<double, double>> {
             {0.0, 1e-4},
             {0.0, 1e-2},
             {1e-4, 0.0},
             {1e-2, 0.0},
             {1e-4, 1e-4},
             {1e-2, 1e-2},
             {1e-12, 1e-4},
             {1e-4, 1e-12},
             {1e-8, 1e-2},
             {1e-2, 1e-8},
         })
    {
      out.push_back(p);
    }
  }
  return out;
}

MultiRhsResult multi_rhs(gtlu::Numeric& num,
                         const Matrix& m,
                         const std::vector<double>& v,
                         int count,
                         const std::function<std::uint64_t()>& allocations)
{
  MultiRhsResult r;
  const auto n = static_cast<std::size_t>(m.n);
  // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<std::vector<double>> bs(static_cast<std::size_t>(count),
                                      std::vector<double>(n));
  for (auto& b : bs) {
    for (auto& bi : b) {
      bi = 1.0 + (1e-8 * u(rng));
    }
  }
  auto xs = bs;
  const auto a0 = allocations ? allocations() : 0;
  for (auto& x : xs) {
    if (num.solve(x)) {
      ++r.solves;
    }
  }
  r.allocations = allocations ? allocations() - a0 : 0;
  auto again = bs.front();
  if (!num.solve(again) || again != xs.front()) {
    r.deterministic = false;
  }
  for (std::size_t k = 0; k < xs.size(); ++k) {
    r.worst_omega =
        std::max(r.worst_omega,
                 gtlu::backward_error(m.pattern, v, xs[k], bs[k])
                     .value_or(std::numeric_limits<double>::infinity()));
  }
  return r;
}

std::vector<SpecialRhsResult> special_rhs(gtlu::Numeric& num,
                                          const Matrix& m,
                                          const std::vector<double>& v,
                                          bool has_transpose,
                                          double floor_c)
{
  const double floor = floor_c * k_eps;
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<SpecialRhsResult> out;
  for (const bool t : {false, true}) {
    if (t && !has_transpose) {
      continue;
    }
    const auto solve = [&](std::vector<double>& x, bool refine)
    { return solve_with(num, v, x, t, refine); };
    // b = 0: x exactly 0
    {
      SpecialRhsResult r {.name = "zero", .transpose = t};
      for (const bool refine : {false, true}) {
        std::vector<double> x(n, 0.0);
        if (!solve(x, refine)) {
          r.v.raise("FAIL", "solve failed on b = 0");
        } else if (!std::ranges::all_of(x, [](double xi) { return xi == 0.0; }))
        {
          r.v.raise("FAIL", "b = 0 gave x != 0");
        }
      }
      out.push_back(r);
    }
    // b = e_j, b spanning 1e-12..1e12: backward stable after refinement
    for (const auto* name : {"unit", "wide"}) {
      SpecialRhsResult r {.name = name, .transpose = t};
      std::vector<double> b(n, 0.0);
      if (std::string_view(name) == "unit") {
        b[n / 2] = 1.0;
      } else {
        for (std::size_t i = 0; i < n; ++i) {
          const double e = n > 1 ? -12.0
                  + (24.0 * static_cast<double>(i) / static_cast<double>(n - 1))
                                 : 0.0;
          b[i] = std::pow(10.0, e) * (i % 2 == 0 ? 1.0 : -1.0);
        }
      }
      auto x = b;
      if (!solve(x, true)) {
        r.v.raise("WARN", "failure reported");
      } else {
        // normwise backward error ‖r‖ / (‖A‖ ‖x‖ + ‖b‖): a sparse b
        // (e_j, or entries over 24 decades) leaves rows where |A||x| +
        // |b| is ~0, so the componentwise one is not attainable there
        // (Arioli, Demmel & Duff 1989); the normwise one is
        const auto ax = apply(m.pattern, v, x, t);
        std::vector<double> res(n);
        for (std::size_t i = 0; i < n; ++i) {
          res[i] = b[i] - ax[i];
        }
        const double anorm =
            inf_norm(abs_apply(m.pattern, v, std::vector<double>(n, 1.0), t));
        const double eta =
            inf_norm(res) / ((anorm * inf_norm(x)) + inf_norm(b));
        if (!(eta <= 1e-8)) {
          r.v.raise("FAIL",
                    std::format("normwise backward error {:.1e} > 1e-8", eta));
        } else if (eta > floor) {
          r.v.raise("WARN", "normwise backward error above c*eps");
        }
      }
      out.push_back(r);
    }
    // NaN / Inf in b: reported, rhs unchanged
    for (const double bad : {k_nan, std::numeric_limits<double>::infinity()}) {
      SpecialRhsResult r {.name = std::isnan(bad) ? "nan" : "inf",
                          .transpose = t};
      for (const bool refine : {false, true}) {
        std::vector<double> x(n, 1.0);
        x[n / 2] = bad;
        const auto s = solve(x, refine);
        if (s || s.error().status != gtlu::Status::invalid_value) {
          r.v.raise("FAIL", "non-finite b not reported as invalid_value");
        } else if (x[0] != 1.0) {
          r.v.raise("FAIL", "rhs changed by a refused solve");
        }
      }
      out.push_back(r);
    }
  }
  return out;
}

}  // namespace gtlu_bench
