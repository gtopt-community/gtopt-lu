// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_synthetic.cpp
 * @brief     The synthetic cases, perturbation and least-squares studies
 *            of the benchmark suite (bench/support/) on small matrices:
 *            the outcomes docs/benchmarks.md promises per transform
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "support/lsq.hpp"
#include "support/matrix.hpp"
#include "support/perturb.hpp"
#include "support/synthetic.hpp"

using namespace gtlu;
using namespace gtlu_bench;

namespace
{

constexpr double k_floor = 1e3 * std::numeric_limits<double>::epsilon();

[[nodiscard]] Matrix gen(const std::string& name, int size)
{
  auto m = generate(name, size, 1U);
  REQUIRE(m.has_value());
  return m.value_or(Matrix {});
}

[[nodiscard]] std::vector<double> values_of(const Matrix& m)
{
  std::vector<double> v;
  assemble(m, m.entries, 1.0, v);
  return v;
}

struct Outcome
{
  bool factored {false};
  bool solved {false};
  double omega {std::numeric_limits<double>::infinity()};
  double fwd {std::numeric_limits<double>::infinity()};
  double condest {std::numeric_limits<double>::quiet_NaN()};
  std::int32_t perturbations {0};
  std::int32_t fallbacks {0};
};

/// factor + refined solve of b = A·ones.
[[nodiscard]] Outcome run(const Matrix& m, Options o)
{
  Outcome out;
  o.refine_max_iter = std::max(o.refine_max_iter, 3);
  const auto v = values_of(m);
  auto sym = analyze(Backend::builtin, m.pattern, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  if (!num.factor(v)) {
    return out;
  }
  out.factored = true;
  out.perturbations = num.stats().last_perturbations;
  out.fallbacks = num.stats().last_threshold_fallback;
  if (auto k = num.condest(v)) {
    out.condest = *k;
  }
  const auto n = static_cast<std::size_t>(m.n);
  const std::vector<double> ones(n, 1.0);
  auto b = apply(m.pattern, v, ones, /*transpose=*/false);
  auto x = b;
  if (!num.solve(v, x)) {
    return out;
  }
  out.solved = true;
  out.omega = backward_error(m.pattern, v, x, b).value_or(out.omega);
  out.fwd = rel_diff1(x, ones);
  return out;
}

}  // namespace

TEST_CASE("synthetic: deterministic in (base, transform, level, seed)")
{
  const auto base = gen("grid", 6);
  for (const auto t : {Transform::values_noise,
                       Transform::bad_scaling,
                       Transform::near_singular_col,
                       Transform::pivot_hostile,
                       Transform::pattern_perturbation})
  {
    CAPTURE(std::string(transform_name(t)));
    const auto a = make_synthetic(base, t, 1e-3, 7U);
    const auto b = make_synthetic(base, t, 1e-3, 7U);
    const auto c = make_synthetic(base, t, 1e-3, 8U);
    REQUIRE(a.entries.size() == b.entries.size());
    CHECK(std::ranges::equal(
        a.entries,
        b.entries,
        [](const Entry& x, const Entry& y)
        { return x.row == y.row && x.col == y.col && x.value == y.value; }));
    CHECK(values_of(a) != values_of(c));
    CHECK(a.family == "synthetic:" + base.family);
    CHECK(a.base == base.name);
    CHECK(parse_transform(transform_name(t)) == t);
  }
  CHECK_FALSE(parse_transform("nope").has_value());
  const auto d = make_synthetic(base, Transform::drift, 1e-3, 1U);
  CHECK(d.sequence.size() == 10);
  CHECK(d.sequence.front().pattern == d.pattern);
}

TEST_CASE("synthetic: values noise and drift keep the base verdict")
{
  for (const auto* name : {"grid", "tridiag", "random", "ring_jacobian"}) {
    CAPTURE(std::string(name));
    const auto base = gen(name, 12);
    const auto b = run(base, {});
    REQUIRE(b.solved);
    CHECK(b.omega <= k_floor);
    for (const double s : {1e-10, 1e-6, 1e-3, 1e-1}) {
      CAPTURE(s);
      const auto r =
          run(make_synthetic(base, Transform::values_noise, s, 1U), {});
      REQUIRE(r.solved);
      CHECK(r.omega <= k_floor);
    }
    const auto d = make_synthetic(base, Transform::drift, 1e-3, 1U);
    const auto v0 = values_of(d);
    auto sym = analyze(Backend::builtin, d.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(v0).has_value());
    for (const auto& step : d.sequence) {
      auto vs = values_of(step);
      REQUIRE(num.refactor(vs).has_value());
      std::vector<double> x(static_cast<std::size_t>(d.n), 1.0);
      const auto bb = x;
      REQUIRE(num.solve(vs, x).has_value());
      CHECK(backward_error(d.pattern, vs, x, bb).value_or(1.0) <= k_floor);
    }
  }
}

TEST_CASE("synthetic: bad scaling passes with equilibration")
{
  const auto base = gen("grid", 8);
  Options eq;
  eq.scaling = Scaling::max;
  for (const double d : {2.0, 4.0, 8.0}) {
    CAPTURE(d);
    const auto m = make_synthetic(base, Transform::bad_scaling, d, 3U);
    const auto r = run(m, eq);
    REQUIRE(r.solved);
    CHECK(r.omega <= k_floor);
  }
}

TEST_CASE("synthetic: near-singular cases are visible, never silent")
{
  for (const auto t :
       {Transform::near_singular_col, Transform::near_singular_row})
  {
    for (const auto* name : {"grid", "tridiag", "random"}) {
      const auto base = gen(name, 10);
      const auto b0 = run(base, {});
      REQUIRE(b0.solved);
      for (const double e : {1e-6, 1e-10, 1e-14}) {
        CAPTURE(std::string(transform_name(t)));
        CAPTURE(std::string(name));
        CAPTURE(e);
        const auto r = run(make_synthetic(base, t, e, 2U), {});
        if (!r.factored || !r.solved) {
          continue;  // reported
        }
        // condest grows ~ 1/eps (a generous 1e-2 margin), or the
        // answer is still accurate to the bound it implies
        const bool visible = r.condest >= 1e-2 / e || r.perturbations > 0;
        const bool accurate = r.fwd <= 10.0 * k_floor * r.condest;
        CHECK((visible || accurate));
        CHECK(r.omega <= 1e-8);  // backward stable, refined
      }
    }
  }
}

TEST_CASE("synthetic: pivot-hostile diagonals are reported or handled")
{
  const auto base = gen("grid", 10);
  const auto m = make_synthetic(base, Transform::pivot_hostile, 1e-8, 5U);
  const auto plain = run(m, {});
  if (plain.solved) {
    // the static order took the tiny pivots: still backward stable after
    // refinement, or the growth is visible in a big condest
    CHECK((plain.omega <= k_floor || plain.condest > 1e6));
  }
  Options fb;
  fb.threshold_fallback = true;
  const auto f = run(m, fb);
  REQUIRE(f.solved);
  CHECK(f.omega <= k_floor);
  Options th;
  th.pivoting = Pivoting::threshold;
  const auto t = run(m, th);
  REQUIRE(t.solved);
  CHECK(t.omega <= k_floor);
}

TEST_CASE("synthetic: pattern perturbation solves on a new analysis")
{
  const auto base = gen("random", 30);
  for (const double frac : {0.001, 0.01}) {
    const auto m =
        make_synthetic(base, Transform::pattern_perturbation, frac, 4U);
    CHECK(m.entries.size() > base.entries.size());
    const auto r = run(m, {});
    REQUIRE(r.solved);
    CHECK(r.omega <= k_floor);
  }
}

TEST_CASE("perturbation: A / b noise stays inside the bounds")
{
  for (const auto* name : {"grid", "tridiag", "ring_jacobian", "arrow"}) {
    CAPTURE(std::string(name));
    const auto m = gen(name, 10);
    const auto v = values_of(m);
    auto sym =
        analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = 3});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(v).has_value());
    const double kappa = num.condest(v).value_or(1e300);
    const auto dense = dense_of(m.pattern, v, 100);
    REQUIRE(dense.has_value());
    const std::vector<double> x_true(static_cast<std::size_t>(m.n), 1.0);
    std::uint64_t seed = 0;
    for (const auto& [ea, eb] : noise_pairs("T2")) {
      for (const auto kind : {RhsNoise::componentwise, RhsNoise::normwise}) {
        for (const bool t : {false, true}) {
          for (const bool refine : {false, true}) {
            const auto r = noise_case(m,
                                      *sym,
                                      v,
                                      x_true,
                                      kappa,
                                      &*dense,
                                      NoiseCase {.eps_a = ea,
                                                 .eps_b = eb,
                                                 .kind = kind,
                                                 .transpose = t,
                                                 .refine = refine,
                                                 .seed = ++seed});
            CAPTURE(ea);
            CAPTURE(eb);
            CAPTURE(t);
            CAPTURE(refine);
            CAPTURE(r.v.threshold);
            CHECK(r.v.verdict != "FAIL");
            if (std::isfinite(r.bound)) {
              CHECK(r.ratio <= k_safety);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("perturbation: kappa * eps_A >= 1 is never a silent answer")
{
  // a near-singular base (kappa ~ 1e7) with eps_A = 1e-2: A + dA may be
  // singular; the case must report or be backward stable on A + dA
  const auto base = gen("tridiag", 10);
  const auto m = make_synthetic(base, Transform::near_singular_col, 1e-7, 2U);
  const auto v = values_of(m);
  auto sym =
      analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = 3});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(v).has_value());
  const double kappa = num.condest(v).value_or(1e300);
  CHECK(kappa > 1e6);
  const std::vector<double> x_true(static_cast<std::size_t>(m.n), 1.0);
  for (const bool refine : {false, true}) {
    const auto r = noise_case(
        m,
        *sym,
        v,
        x_true,
        kappa,
        nullptr,
        NoiseCase {.eps_a = 1e-2, .eps_b = 1e-2, .refine = refine, .seed = 9});
    CAPTURE(r.v.threshold);
    CHECK(std::isnan(r.bound));  // the singular regime
    CHECK(r.v.verdict != "FAIL");
  }
}

TEST_CASE("perturbation: many right-hand sides and special ones")
{
  const auto m = gen("grid", 8);
  const auto v = values_of(m);
  auto sym =
      analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = 3});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(v).has_value());
  const auto r = multi_rhs(num, m, v, 100);
  CHECK(r.solves == 100);
  CHECK(r.deterministic);
  CHECK(r.worst_omega <= k_floor);
  for (const auto& s : special_rhs(num, m, v, /*has_transpose=*/true)) {
    CAPTURE(s.name);
    CAPTURE(s.transpose);
    CAPTURE(s.v.threshold);
    CHECK(s.v.verdict == "PASS");
  }
}

TEST_CASE("least squares: both routes recover; normal loses digits")
{
  const auto base = gen("tridiag", 12);
  const auto a = make_tall(base, 0.5, 1U);
  CHECK(a.rows == 18);
  for (const std::string route : {"normal_lu", "augmented_lu"}) {
    CAPTURE(route);
    const auto r = lsq_study(a, route, Backend::builtin, noise_pairs("T2"));
    CAPTURE(r.v.threshold);
    CHECK(r.v.verdict != "FAIL");
    CHECK(std::isfinite(r.kappa_route));
    CHECK(r.checks.size() >= 4);
  }

  // an ill-conditioned A (column 3 := column 4 + 1e-5 column 3, so
  // kappa(A) ~ 1e5): the normal equations square kappa and lose the
  // digits the augmented system keeps
  Tall scaled {.rows = a.rows, .cols = a.cols, .entries = {}};
  for (const auto& e : a.entries) {
    if (e.col == 3) {
      scaled.entries.push_back(
          {.row = e.row, .col = 3, .value = 1e-5 * e.value});
    } else {
      scaled.entries.push_back(e);
      if (e.col == 4) {
        scaled.entries.push_back({.row = e.row, .col = 3, .value = e.value});
      }
    }
  }
  const auto n = lsq_study(scaled, "normal_lu", Backend::builtin, {});
  const auto g = lsq_study(scaled, "augmented_lu", Backend::builtin, {});
  CHECK(n.kappa_route > 1e8);
  CHECK(n.v.verdict != "FAIL");
  CHECK(g.v.verdict != "FAIL");
  const auto recover = [](const LsqResult& r)
  {
    for (const auto& c : r.checks) {
      if (c.name == "recover_random") {
        return c.observed;
      }
    }
    return std::numeric_limits<double>::quiet_NaN();
  };
  CHECK(recover(n) > recover(g));
}

TEST_CASE("least squares: a rank-deficient A is reported, never silent")
{
  const auto a = make_tall(gen("grid", 5), 0.4, 2U);
  for (const std::string route : {"normal_lu", "augmented_lu"}) {
    for (const bool pert : {false, true}) {
      CAPTURE(route);
      CAPTURE(pert);
      const auto r = lsq_rank_deficient(a, route, Backend::builtin, pert);
      CAPTURE(r.v.threshold);
      CHECK(r.v.verdict != "FAIL");
    }
  }
}
