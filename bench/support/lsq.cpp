// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lsq.cpp
 * @brief     Least squares through gtlu: normal equations and augmented
 *            system
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <utility>

#include "lsq.hpp"

namespace gtlu_bench
{

namespace
{

[[nodiscard]] std::vector<std::vector<std::pair<gtlu::Index, double>>> by_row(
    const Tall& a)
{
  std::vector<std::vector<std::pair<gtlu::Index, double>>> rows(
      static_cast<std::size_t>(a.rows));
  for (const auto& e : a.entries) {
    rows[static_cast<std::size_t>(e.row)].emplace_back(e.col, e.value);
  }
  return rows;
}

/// ‖A‖1 of CSC values (max column sum).
[[nodiscard]] double norm1(const gtlu::Pattern& p, const std::vector<double>& v)
{
  double out = 0.0;
  for (gtlu::Index j = 0; j < p.n; ++j) {
    double s = 0.0;
    for (gtlu::Index k = p.col_ptr[j]; k < p.col_ptr[j + 1]; ++k) {
      s += std::abs(v[static_cast<std::size_t>(k)]);
    }
    out = std::max(out, s);
  }
  return out;
}

[[nodiscard]] std::vector<double> diff(const std::vector<double>& x,
                                       const std::vector<double>& y)
{
  std::vector<double> d(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    d[i] = x[i] - y[i];
  }
  return d;
}

[[nodiscard]] Tall noisy(const Tall& a, double eps, std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Tall out = a;
  for (auto& e : out.entries) {
    e.value *= 1.0 + (eps * u(rng));
  }
  return out;
}

/// The route's right-hand side: A^T b (normal) or [b; 0] (augmented).
[[nodiscard]] std::vector<double> route_rhs(const Tall& a,
                                            const std::string& route,
                                            const std::vector<double>& b)
{
  if (route == "normal_lu") {
    return tall_apply(a, b, /*transpose=*/true);
  }
  auto z = b;
  z.resize(static_cast<std::size_t>(a.rows) + static_cast<std::size_t>(a.cols),
           0.0);
  return z;
}

/// The route's exact solution for b = A x: x, or [0; x].
[[nodiscard]] std::vector<double> route_solution(const Tall& a,
                                                 const std::string& route,
                                                 const std::vector<double>& x)
{
  if (route == "normal_lu") {
    return x;
  }
  std::vector<double> z(static_cast<std::size_t>(a.rows), 0.0);
  z.insert(z.end(), x.begin(), x.end());
  return z;
}

[[nodiscard]] Matrix route_matrix(const Tall& a, const std::string& route)
{
  return route == "normal_lu" ? normal_matrix(a) : augmented_matrix(a);
}

}  // namespace

Tall make_tall(const Matrix& base, double frac, std::uint32_t seed)
{
  std::mt19937_64 rng(0x5eedULL ^ seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const gtlu::Index n = base.n;
  const auto k = std::clamp<gtlu::Index>(
      static_cast<gtlu::Index>(std::ceil(frac * n)), 1, std::max(1, n));
  Tall a {.rows = n + k, .cols = n, .entries = base.entries};
  std::uniform_int_distribution<gtlu::Index> pick(0, std::max(0, n - 1));
  std::vector<std::vector<std::pair<gtlu::Index, double>>> rows(
      static_cast<std::size_t>(n));
  for (const auto& e : base.entries) {
    rows[static_cast<std::size_t>(e.row)].emplace_back(e.col, e.value);
  }
  for (gtlu::Index i = 0; i < k; ++i) {
    const auto r = pick(rng);
    const double s = 0.5 + (0.5 * u(rng)) + 1e-3;
    for (const auto& [c, v] : rows[static_cast<std::size_t>(r)]) {
      a.entries.push_back({.row = n + i, .col = c, .value = s * v});
    }
  }
  return a;
}

Tall rank_deficient(const Tall& a)
{
  Tall out {.rows = a.rows, .cols = a.cols, .entries = {}};
  for (const auto& e : a.entries) {
    if (e.col == 1) {
      continue;
    }
    out.entries.push_back(e);
    if (e.col == 0 && a.cols > 1) {
      out.entries.push_back({.row = e.row, .col = 1, .value = e.value});
    }
  }
  return out;
}

Matrix normal_matrix(const Tall& a)
{
  Matrix m;
  m.n = a.cols;
  m.kind = "lsq_normal_lu";
  for (const auto& row : by_row(a)) {
    for (const auto& [i, vi] : row) {
      for (const auto& [j, vj] : row) {
        m.entries.push_back({.row = i, .col = j, .value = vi * vj});
      }
    }
  }
  // a structural diagonal for every column (an empty column of A)
  for (gtlu::Index j = 0; j < m.n; ++j) {
    m.entries.push_back({.row = j, .col = j, .value = 0.0});
  }
  finish(m);
  return m;
}

Matrix augmented_matrix(const Tall& a)
{
  Matrix m;
  m.n = a.rows + a.cols;
  m.kind = "lsq_augmented_lu";
  for (gtlu::Index i = 0; i < a.rows; ++i) {
    m.entries.push_back({.row = i, .col = i, .value = 1.0});
  }
  for (const auto& e : a.entries) {
    m.entries.push_back(
        {.row = e.row, .col = a.rows + e.col, .value = e.value});
    m.entries.push_back(
        {.row = a.rows + e.col, .col = e.row, .value = e.value});
  }
  finish(m);
  return m;
}

std::vector<double> tall_apply(const Tall& a,
                               const std::vector<double>& x,
                               bool transpose)
{
  std::vector<double> y(static_cast<std::size_t>(transpose ? a.cols : a.rows),
                        0.0);
  for (const auto& e : a.entries) {
    const auto r = static_cast<std::size_t>(e.row);
    const auto c = static_cast<std::size_t>(e.col);
    if (transpose) {
      y[c] += e.value * x[r];
    } else {
      y[r] += e.value * x[c];
    }
  }
  return y;
}

gtlu::Options lsq_options(const std::string& route)
{
  gtlu::Options o;
  o.refine_max_iter = 3;
  if (route != "normal_lu") {
    o.pivoting = gtlu::Pivoting::threshold;
  }
  return o;
}

std::vector<double> LsqSolver::solve(const Tall& a,
                                     const std::vector<double>& b,
                                     bool refine)
{
  auto z = route_rhs(a, route, b);
  if (!num) {
    failure = "solve: not factored";
    return {};
  }
  const auto r = solve_with(*num, values, z, /*transpose=*/false, refine);
  if (!r) {
    failure = "solve: " + r.error().message;
    return {};
  }
  return z;
}

LsqSolver lsq_factor(const Tall& a,
                     const std::string& route,
                     gtlu::Backend backend,
                     const gtlu::Options* opts)
{
  LsqSolver s {.route = route, .sys = route_matrix(a, route)};
  std::vector<double> v;
  assemble(s.sys, s.sys.entries, 1.0, v);
  s.values = std::move(v);
  auto sym = gtlu::analyze(
      backend, s.sys.pattern, opts != nullptr ? *opts : lsq_options(route));
  if (!sym) {
    s.failure = "analyze: " + sym.error().message;
    return s;
  }
  s.sym = sym.value();
  s.num.emplace(s.sym);
  if (auto ok = s.num->factor(s.values); !ok) {
    s.failure = "factor: " + ok.error().message;
    s.num.reset();
    return s;
  }
  s.perturbations = s.num->stats().last_perturbations;
  if (auto k = s.num->condest(s.values); k) {
    s.kappa = *k;
  }
  return s;
}

LsqResult lsq_study(const Tall& a,
                    const std::string& route,
                    gtlu::Backend backend,
                    const std::vector<std::pair<double, double>>& noise,
                    double floor_c)
{
  const double floor = floor_c * k_eps;
  LsqResult res {.route = route};
  auto s = lsq_factor(a, route, backend);
  if (!s.num) {
    res.failure = s.failure;
    res.v.raise("FAIL", "factor of a full-rank least-squares case failed");
    return res;
  }
  res.kappa_route = s.kappa;
  res.kappa_a = std::sqrt(route == "normal_lu"
                              ? s.kappa
                              : lsq_factor(a, "normal_lu", backend).kappa);
  if (!std::isfinite(res.kappa_route)) {
    res.v.raise("WARN", "condest unavailable");
    return res;
  }
  const auto n = static_cast<std::size_t>(a.cols);
  const auto check = [&](LsqCheck c)
  {
    c.ratio = c.observed / c.bound;
    if (!std::isfinite(c.observed)) {
      c.v.raise("FAIL", "non-finite result");
    } else if (c.ratio > k_safety && s.perturbations == 0) {
      c.v.raise("FAIL", "error above 10x the route bound");
    } else if (route == "normal_lu" && std::isfinite(c.wedin)
               && c.observed > k_safety * c.wedin)
    {
      c.v.raise("WARN",
                "normal equations lose digits beyond the least-squares "
                "(Wedin) bound: kappa(M) ~ kappa(A)^2");
    }
    res.v.raise(c.v.verdict, c.v.threshold);
    res.checks.push_back(std::move(c));
  };

  // recovery of x_true from b = A x_true
  // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<std::pair<std::string, std::vector<double>>> xs;
  xs.emplace_back("recover_ones", std::vector<double>(n, 1.0));
  {
    std::vector<double> r(n);
    for (auto& v : r) {
      v = u(rng);
    }
    xs.emplace_back("recover_random", std::move(r));
  }
  for (const auto& [name, xt] : xs) {
    const auto b = tall_apply(a, xt, /*transpose=*/false);
    const auto z = s.solve(a, b, /*refine=*/true);
    LsqCheck c {.name = name};
    c.observed = z.empty() ? k_nan
                           : norm1(diff(z, route_solution(a, route, xt)))
            / norm1(route_solution(a, route, xt));
    c.bound = floor * res.kappa_route;
    c.wedin = 2.0 * floor * res.kappa_a;
    check(std::move(c));
  }
  // the left inverse on sampled columns: M^-1 A^T (A e_j) = e_j
  {
    LsqCheck c {.name = "left_inverse"};
    c.observed = 0.0;
    for (const std::size_t j : {std::size_t {0}, n / 2, n - 1}) {
      std::vector<double> ej(n, 0.0);
      ej[j] = 1.0;
      const auto z =
          s.solve(a, tall_apply(a, ej, /*transpose=*/false), /*refine=*/true);
      if (z.empty()) {
        c.observed = k_nan;
        break;
      }
      const auto zt = route_solution(a, route, ej);
      c.observed = std::max(c.observed, norm1(diff(z, zt)) / norm1(zt));
    }
    c.bound = floor * res.kappa_route;
    c.wedin = 2.0 * floor * res.kappa_a;
    check(std::move(c));
  }
  // optimality for a random (inconsistent) b: A^T r = 0
  {
    std::vector<double> b(static_cast<std::size_t>(a.rows));
    for (auto& v : b) {
      v = u(rng);
    }
    const auto z = s.solve(a, b, /*refine=*/true);
    LsqCheck c {.name = "normal_residual"};
    if (z.empty()) {
      c.observed = k_nan;
    } else {
      std::vector<double> x(z.end() - static_cast<std::ptrdiff_t>(n), z.end());
      auto r = tall_apply(a, x, /*transpose=*/false);
      for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = b[i] - r[i];
      }
      // ‖A^T r‖ relative to ‖|A^T| (|b| + |A||x|)‖ (componentwise scale)
      Tall abs_a = a;
      for (auto& e : abs_a.entries) {
        e.value = std::abs(e.value);
      }
      std::vector<double> ax(x.size());
      std::ranges::transform(
          x, ax.begin(), [](double v) { return std::abs(v); });
      auto g = tall_apply(abs_a, ax, /*transpose=*/false);
      for (std::size_t i = 0; i < g.size(); ++i) {
        g[i] += std::abs(b[i]);
      }
      const auto atr = tall_apply(a, r, /*transpose=*/true);
      const auto den = tall_apply(abs_a, g, /*transpose=*/true);
      double w = 0.0;
      for (std::size_t i = 0; i < atr.size(); ++i) {
        if (den[i] > 0.0) {
          w = std::max(w, std::abs(atr[i]) / den[i]);
        }
      }
      c.observed = w;
    }
    c.bound = floor;
    check(std::move(c));
  }
  // noise in A and b: the route's perturbation bound in the 1-norm
  const auto xt = std::vector<double>(n, 1.0);
  const auto b = tall_apply(a, xt, /*transpose=*/false);
  const auto z_true = route_solution(a, route, xt);
  const auto rhs0 = route_rhs(a, route, b);
  const double k = res.kappa_route;
  for (const auto& [ea, eb] : noise) {
    std::mt19937_64 nrng(std::hash<double> {}(ea)
                         ^ (std::hash<double> {}(eb) << 1U));
    const auto at = noisy(a, ea, nrng);
    auto bt = b;
    for (auto& v : bt) {
      v *= 1.0 + (eb * u(nrng));
    }
    LsqCheck c {.name = std::format("noise:{:g}:{:g}", ea, eb)};
    auto st = lsq_factor(at, route, backend);
    if (!st.num) {
      c.v.raise("WARN", "failure reported (factor of A + dA)");
      res.v.raise(c.v.verdict, c.v.threshold);
      res.checks.push_back(std::move(c));
      continue;
    }
    const double em = norm1(st.sys.pattern, diff(st.values, s.values))
        / norm1(s.sys.pattern, s.values);
    const auto rhs = route_rhs(at, route, bt);
    const double er = norm1(diff(rhs, rhs0)) / std::max(norm1(rhs0), 1e-300);
    for (const bool refine : {false, true}) {
      LsqCheck ci {.name =
                       std::format("{}:{}", c.name, refine ? "ref" : "plain")};
      const auto z = st.solve(at, bt, refine);
      ci.observed = z.empty() ? k_nan : norm1(diff(z, z_true)) / norm1(z_true);
      const double ka = res.kappa_a;
      const double e = std::max(ea, eb);
      if (ka * ea < 1.0) {
        ci.wedin = (ka * e / (1.0 - (ka * ea)) * 2.0) + (2.0 * floor * ka);
      }
      if (k * em < 1.0) {
        ci.bound = (k / (1.0 - (k * em)) * (em + er)) + (floor * k);
        check(std::move(ci));
      } else {
        // the perturbed route matrix may be singular: only a reported
        // failure or a backward-stable z on it is acceptable
        const auto omega = z.empty()
            ? k_nan
            : gtlu::backward_error(st.sys.pattern, st.values, z, rhs)
                  .value_or(k_nan);
        ci.observed = omega;
        ci.bound = refine ? floor : 1e-8;
        ci.ratio = omega / ci.bound;
        if (z.empty()) {
          ci.v.raise("WARN", "failure reported (kappa*eps >= 1)");
        } else if (!(ci.ratio <= 1.0)) {
          ci.v.raise("FAIL",
                     "kappa*eps >= 1 and z not backward stable on the "
                     "perturbed system (silent wrong answer)");
        }
        res.v.raise(ci.v.verdict, ci.v.threshold);
        res.checks.push_back(std::move(ci));
      }
    }
  }
  return res;
}

LsqResult lsq_rank_deficient(const Tall& a,
                             const std::string& route,
                             gtlu::Backend backend,
                             bool perturbation,
                             double floor_c)
{
  const double floor = floor_c * k_eps;
  LsqResult res {.route = route + (perturbation ? "+perturbation" : "")};
  const auto d = rank_deficient(a);
  auto opts = lsq_options(route);
  opts.pivot_perturbation = perturbation;
  auto s = lsq_factor(d, route, backend, &opts);
  LsqCheck c {.name = "rank_deficient"};
  if (!s.num) {
    res.failure = s.failure;
    c.v.raise("PASS", "singularity reported (factor failed)");
    c.v.threshold = "singularity reported: " + s.failure;
    res.checks.push_back(std::move(c));
    return res;
  }
  res.kappa_route = s.kappa;
  const auto n = static_cast<std::size_t>(d.cols);
  const std::vector<double> ones(n, 1.0);  // the minimum-norm solution
  const auto z =
      s.solve(d, tall_apply(d, ones, /*transpose=*/false), /*refine=*/true);
  if (!z.empty()) {
    const std::vector<double> x(z.end() - static_cast<std::ptrdiff_t>(n),
                                z.end());
    c.observed = norm1(diff(x, ones)) / norm1(ones);  // to the min-norm x
  }
  // a correct report is PASS (the expected outcome); the threshold
  // names how it was reported
  if (s.perturbations > 0) {
    c.v.threshold =
        "singularity reported by perturbed pivots; x is the refined "
        "solution of A + E, not promised to be minimum-norm";
  } else if (std::isfinite(s.kappa) && s.kappa >= 1.0 / floor) {
    c.v.threshold = "singularity visible: condest >= 1/(c*eps)";
  } else if (!std::isfinite(s.kappa)) {
    c.v.raise("WARN", "condest unavailable: singularity not checked");
  } else {
    c.v.raise("FAIL",
              std::format("rank-deficient A^T A factored with condest {:.1e} "
                          "and no report (silent)",
                          s.kappa));
  }
  res.v.raise(c.v.verdict, c.v.threshold);
  res.checks.push_back(std::move(c));
  return res;
}

}  // namespace gtlu_bench
