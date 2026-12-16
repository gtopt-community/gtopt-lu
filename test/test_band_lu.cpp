// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_band_lu.cpp
 * @brief     Band LU (partial / no pivoting) and band Cholesky: classic
 *            families, pivot-hostile and nearly singular bands, noise
 *
 * Every system has an x_true; b = A x_true; the checks are the usual
 * ones of the bench spec (roundoff floor c·eps, c = 1e3):
 *
 * - backward error (Oettli–Prager) <= 1e3·eps;
 * - forward error <= 1e3·eps·κ1 (capped at 1), κ1 the dense reference
 *   (n <= 400) or the band condest;
 * - condest within [κ1 / 10, κ1 · (1 + 1e-8)] of the dense κ1 (Hager–
 *   Higham is a lower bound, almost always within a factor 3).
 *
 * Plus: Thomas' algorithm as the kl = ku = 1 case, solve_transpose,
 * complex scalars, the no-pivot variant on a pivot-hostile band (growth
 * reported / caught) vs partial pivoting (stable), singular and nearly
 * singular bands, NaN input, invalid dimensions, and the perturbation
 * bound for the noise families (A, b, A + b).
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/band.hpp>

#include "band_families.hpp"

using namespace gtlu;
namespace band_lu_test
{
using namespace gtlu::band_test;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();
constexpr double k_floor = 1e3 * k_eps;

/// Factor / solve `a` (natural order) with a BandLU of its own band and
/// check the metrics.  Returns the LU for further checks.
struct Quality
{
  double berr {0.0};
  double berr_t {0.0};
  double fwd {0.0};
  double condest {0.0};
  double kappa {0.0};
  double growth {0.0};
  Index swaps {0};
};

Quality check_lu(const std::string& name,
                 const Csc& a,
                 BandPivoting piv = BandPivoting::partial,
                 bool reference = true)
{
  CAPTURE(name);
  const BandProfile bp = band_profile(a.pattern);
  auto lu = BandLU<double>::create(
      a.pattern.n, bp.kl, bp.ku, BandLuOptions {.pivoting = piv});
  REQUIRE(lu.has_value());
  REQUIRE(load(a, *lu));
  const auto f = lu->factor();
  REQUIRE_MESSAGE(f.has_value(), f.error().message);
  const Rhs rhs = make_rhs(a, 17);
  std::vector<double> x = rhs.b;
  REQUIRE(lu->solve(x).has_value());
  Quality q;
  q.berr = lu->backward_error(x, rhs.b).value_or(1.0);
  q.fwd = forward_error(x, rhs.x_true);
  q.condest = lu->condest().value_or(-1.0);
  q.growth = lu->stats().last_growth;
  q.swaps = lu->stats().last_interchanges;
  // the transpose: b_t = Aᵀ x_true
  std::vector<double> bt(rhs.b.size());
  multiply(a.pattern, a.values, rhs.x_true, bt, /*transpose=*/true);
  std::vector<double> xt = bt;
  REQUIRE(lu->solve_transpose(xt).has_value());
  q.berr_t = lu->backward_error(xt, bt, /*transpose=*/true).value_or(1.0);
  q.kappa = reference ? dense_kappa1(a) : q.condest;
  MESSAGE(name << ": n=" << a.pattern.n << " kl=" << bp.kl << " ku=" << bp.ku
               << " berr=" << q.berr << " berr_t=" << q.berr_t << " fwd="
               << q.fwd << " condest=" << q.condest << " kappa=" << q.kappa
               << " growth=" << q.growth << " swaps=" << q.swaps);
  CHECK(q.berr <= k_floor);
  CHECK(q.berr_t <= k_floor);
  CHECK(forward_error(xt, rhs.x_true) <= std::min(1.0, k_floor * q.kappa));
  CHECK(q.fwd <= std::min(1.0, k_floor * q.kappa));
  if (reference) {
    // a lower bound of κ1, up to the rounding of both computations
    CHECK(q.condest <= q.kappa * (1.0 + 1e-8 + (k_eps * q.kappa)));
    CHECK(q.condest >= q.kappa / 10.0);
  }
  return q;
}

/// Thomas' algorithm (tridiagonal GE without pivoting), the reference
/// for kl = ku = 1.
std::vector<double> thomas(std::span<const double> lo,
                           std::span<const double> d,
                           std::span<const double> up,
                           std::vector<double> b)
{
  const std::size_t n = d.size();
  std::vector<double> c(n, 0.0);
  std::vector<double> dd(d.begin(), d.end());
  for (std::size_t i = 1; i < n; ++i) {
    const double m = lo[i] / dd[i - 1];
    dd[i] -= m * up[i - 1];
    b[i] -= m * b[i - 1];
  }
  std::vector<double> x(n);
  x[n - 1] = b[n - 1] / dd[n - 1];
  for (std::size_t i = n - 1; i-- > 0;) {
    x[i] = (b[i] - (up[i] * x[i + 1])) / dd[i];
  }
  return x;
}

}  // namespace

TEST_CASE("band LU: classic banded families")  // NOLINT
{
  SUBCASE("tridiagonal = Thomas (kl = ku = 1)")
  {
    const Index n = 300;
    std::mt19937 rng(5);  // NOLINT(bugprone-random-generator-seed) reproducible
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> lo(uz(n));
    std::vector<double> d(uz(n));
    std::vector<double> up(uz(n));
    std::vector<double> b(uz(n));
    Coo m {.n = n};
    for (Index i = 0; i < n; ++i) {
      lo[uz(i)] = i > 0 ? u(rng) : 0.0;
      up[uz(i)] = i + 1 < n ? u(rng) : 0.0;
      d[uz(i)] = 3.0 + u(rng);
      b[uz(i)] = u(rng);
      m.add(i, i, d[uz(i)]);
      if (i > 0) {
        m.add(i, i - 1, lo[uz(i)]);
      }
      if (i + 1 < n) {
        m.add(i, i + 1, up[uz(i)]);
      }
    }
    const Csc a = to_csc(m);
    const auto xt = thomas(lo, d, up, b);
    for (const auto piv : {BandPivoting::none, BandPivoting::partial}) {
      auto lu = BandLU<double>::create(n, 1, 1, {.pivoting = piv});
      REQUIRE(lu.has_value());
      REQUIRE(load(a, *lu));
      REQUIRE(lu->factor().has_value());
      std::vector<double> x = b;
      REQUIRE(lu->solve(x).has_value());
      for (Index i = 0; i < n; ++i) {
        CHECK(x[uz(i)] == doctest::Approx(xt[uz(i)]).epsilon(1e-13));
      }
    }
    check_lu("tridiagonal", a);
  }
  SUBCASE("pentadiagonal Toeplitz (non-symmetric)")
  {
    const std::vector<double> c {0.3, -1.1, 4.0, -0.7, 0.2};
    check_lu("penta", to_csc(toeplitz_band(200, 2, c)));
  }
  SUBCASE("Toeplitz bands, unsymmetric widths")
  {
    const std::vector<double> c1 {1.0, -2.0, 6.0, 1.5};  // kl 2, ku 1
    check_lu("toeplitz 2/1", to_csc(toeplitz_band(150, 2, c1)));
    const std::vector<double> c2 {0.5, 5.0, -1.0, 0.25, 0.1};  // kl 1, ku 3
    check_lu("toeplitz 1/3", to_csc(toeplitz_band(150, 1, c2)));
    // not diagonally dominant: the pivots must interchange
    const std::vector<double> c3 {2.0, 0.5, -1.0};
    const auto q =
        check_lu("toeplitz weak diagonal", to_csc(toeplitz_band(120, 1, c3)));
    CHECK(q.swaps > 0);
  }
  SUBCASE("1-D Laplacian (SPD), both variants")
  {
    const Csc a = to_csc(laplace1d(250));
    check_lu("laplace1d partial", a, BandPivoting::partial);
    check_lu("laplace1d none", a, BandPivoting::none);
  }
  SUBCASE("2-D Laplacian, natural order: bandwidth sqrt(n)")
  {
    const Csc a = to_csc(laplace2d(18));  // n = 324, kl = ku = 18
    const auto q = check_lu("laplace2d", a);
    CHECK(q.growth <= 1.0 + 1e-12);  // SPD: no growth
  }
  SUBCASE("random bands, several widths")
  {
    for (Index w : {1, 2, 5, 9}) {
      check_lu("random dominant " + std::to_string(w),
               to_csc(random_band(220, w, w + 1, 0.6, 30 + w)));
      check_lu("random indefinite " + std::to_string(w),
               to_csc(random_band(220, w, w, 0.8, 50 + w, 0.0)));
    }
  }
}

TEST_CASE("band LU: power-system 1-D structures")  // NOLINT
{
  SUBCASE("gas pipeline: zero diagonal, pivoting engages")
  {
    const Csc a = to_csc(gas_pipeline(80, 3));
    const auto q = check_lu("gas pipeline", a);
    CHECK(q.swaps > 0);
    // without pivoting the structurally zero diagonal of a balance row
    // is filled by the Weymouth row above it (−2 c p_k): the static
    // order works here, the band of U staying (1, 1)
    auto lu = BandLU<double>::create(
        a.pattern.n, 1, 1, {.pivoting = BandPivoting::none});
    REQUIRE(lu.has_value());
    REQUIRE(load(a, *lu));
    REQUIRE(lu->factor().has_value());
    const Rhs rhs = make_rhs(a, 4);
    std::vector<double> x = rhs.b;
    REQUIRE(lu->solve(x).has_value());
    CHECK(lu->backward_error(x, rhs.b).value_or(1.0) <= k_floor);
    // a zero diagonal that no fill repairs, tridiag(1, 0, 1) of even
    // order (nonsingular: eigenvalues 2cos(kπ/(n+1)) != 0): the static
    // order meets a zero pivot at once, partial pivoting does not
    const Csc az = to_csc(tridiagonal(10, 1.0, 0.0, 1.0));
    auto lz = BandLU<double>::create(
        az.pattern.n, 1, 1, {.pivoting = BandPivoting::none});
    REQUIRE(lz.has_value());
    REQUIRE(load(az, *lz));
    const auto fz = lz->factor();
    REQUIRE_FALSE(fz.has_value());
    CHECK(fz.error().status == Status::singular);
    CHECK(fz.error().col.value_of() == 0);
    check_lu("zero diagonal", az);
  }
  SUBCASE("hydro cascade")
  {
    check_lu("hydro cascade", to_csc(hydro_cascade(100, 4)));
  }
  SUBCASE("heat / line thermal")
  {
    check_lu("heat line", to_csc(heat_line(300, 5)), BandPivoting::none);
  }
  SUBCASE("DAE Jacobian ordered by bus")
  {
    check_lu("dae by bus", to_csc(dae_by_bus(30, 6)));
  }
}

TEST_CASE("band LU: pivot-hostile and nearly singular bands")  // NOLINT
{
  SUBCASE("tiny diagonal: no pivoting grows, partial pivoting is stable")
  {
    const Csc a = to_csc(pivot_hostile(60, 1e-10));
    // no pivoting: the growth check fails it (growth ~ 1/δ = 1e10)
    auto lu =
        BandLU<double>::create(60, 1, 1, {.pivoting = BandPivoting::none});
    REQUIRE(lu.has_value());
    REQUIRE(load(a, *lu));
    const auto f = lu->factor();
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::growth);
    CHECK(lu->stats().last_growth > 1e8);
    // growth check off: it factors, and the backward error shows it
    auto lu0 = BandLU<double>::create(
        60, 1, 1, {.pivoting = BandPivoting::none, .growth_limit = 0.0});
    REQUIRE(lu0.has_value());
    REQUIRE(load(a, *lu0));
    REQUIRE(lu0->factor().has_value());
    const Rhs rhs = make_rhs(a, 3);
    std::vector<double> x = rhs.b;
    REQUIRE(lu0->solve(x).has_value());
    const double berr0 = lu0->backward_error(x, rhs.b).value_or(0.0);
    MESSAGE("no pivoting berr=" << berr0
                                << " growth=" << lu0->stats().last_growth);
    CHECK(berr0 > 1e3 * k_floor);
    // partial pivoting: interchanges and a stable solve
    const auto q = check_lu("pivot hostile", a);
    CHECK(q.swaps > 0);
    CHECK(q.growth < 10.0);
  }
  SUBCASE("nearly singular: forward error follows kappa")
  {
    for (const double gap : {1e-4, 1e-8, 1e-11}) {
      const Csc a = to_csc(nearly_singular(120, gap));
      const auto q = check_lu("nearly singular " + std::to_string(gap), a);
      CHECK(q.kappa > 1.0 / gap);
    }
  }
  SUBCASE("exactly singular: a zero pivot column")
  {
    // two identical rows inside the band
    Coo m = tridiagonal(10, 1.0, 1.0, 0.0);  // lower bidiagonal of ones
    m.e.clear();
    for (Index i = 0; i < 10; ++i) {
      m.add(i, i, 1.0);
      if (i > 0) {
        m.add(i, i - 1, 1.0);
      }
    }
    m.add(5, 5, -1.0);  // a_55 = 0 and column 5 below the diagonal...
    m.add(6, 5, -1.0);  // ...is zero too: singular
    const Csc a = to_csc(m);
    const BandProfile bp = band_profile(a.pattern);
    auto lu = BandLU<double>::create(10, bp.kl, std::max<Index>(bp.ku, 0));
    REQUIRE(lu.has_value());
    REQUIRE(load(a, *lu));
    const auto f = lu->factor();
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::singular);
    CHECK(f.error().col.value_of() == 5);
    std::vector<double> b(10, 1.0);
    CHECK_FALSE(lu->solve(b).has_value());  // no factor
    CHECK_FALSE(lu->condest().has_value());
  }
  SUBCASE("pivot tolerance: tiny pivot")
  {
    const Csc a = to_csc(tridiagonal(8, 1e-3, 1e-9, 1e-3));
    auto lu = BandLU<double>::create(
        8, 1, 1, {.pivoting = BandPivoting::none, .pivot_tolerance = 1e-6});
    REQUIRE(lu.has_value());
    REQUIRE(load(a, *lu));
    const auto f = lu->factor();
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::tiny_pivot);
  }
}

TEST_CASE("band LU: noise families against the perturbation bound")  // NOLINT
{
  // x_hat solves (A + ΔA) x_hat = b + Δb with |ΔA| <= δ|A|, |Δb| <= δ|b|
  // (componentwise relative noise).  Normwise: ‖x_hat − x‖ / ‖x‖ <=
  // κ (δ_A + δ_b) / (1 − κ δ_A) with κ = κ1 and the 1-norm relative
  // sizes (‖ΔA‖1 <= δ‖A‖1, ‖Δb‖1 <= δ‖b‖1); checked in the 1-norm.
  const std::vector<std::pair<std::string, Csc>> mats {
      {"laplace1d", to_csc(laplace1d(100))},
      {"toeplitz",
       to_csc(toeplitz_band(100, 2, std::vector {1.0, -2.0, 6.0, 1.5}))},
      {"pipeline", to_csc(gas_pipeline(40, 9))},
      {"near singular", to_csc(nearly_singular(100, 1e-6))},
  };
  for (const auto& [name, a] : mats) {
    CAPTURE(name);
    const double kappa = dense_kappa1(a);
    // κ δ well below 1, so the bound carries information
    const double delta = std::min(1e-9, 1e-2 / kappa);
    const Rhs rhs = make_rhs(a, 21);
    const auto norm1 = [](std::span<const double> v)
    {
      double s = 0.0;
      for (const double x : v) {
        s += std::abs(x);
      }
      return s;
    };
    for (int family = 0; family < 3; ++family) {  // A, b, A + b
      CAPTURE(family);
      std::mt19937 rng(static_cast<std::uint32_t>(100 + family));
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      Csc an = a;
      std::vector<double> bn = rhs.b;
      const bool noise_a = family != 1;
      const bool noise_b = family != 0;
      if (noise_a) {
        for (double& v : an.values) {
          v *= 1.0 + (delta * u(rng));
        }
      }
      if (noise_b) {
        for (double& v : bn) {
          v *= 1.0 + (delta * u(rng));
        }
      }
      const BandProfile bp = band_profile(an.pattern);
      auto lu = BandLU<double>::create(an.pattern.n, bp.kl, bp.ku);
      REQUIRE(lu.has_value());
      REQUIRE(load(an, *lu));
      REQUIRE(lu->factor().has_value());
      std::vector<double> x = bn;
      REQUIRE(lu->solve(x).has_value());
      // the perturbed system itself is solved stably
      CHECK(lu->backward_error(x, bn).value_or(1.0) <= k_floor);
      std::vector<double> diff(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        diff[i] = x[i] - rhs.x_true[i];
      }
      const double rel = norm1(diff) / norm1(rhs.x_true);
      const double da = noise_a ? delta : 0.0;
      const double db = noise_b ? delta : 0.0;
      // + the roundoff of the solve itself
      const double bound =
          (kappa * (da + db + k_floor)) / std::max(1e-300, 1.0 - (kappa * da));
      MESSAGE(name << " family " << family << ": rel=" << rel
                   << " bound=" << bound << " kappa=" << kappa);
      CHECK(rel <= bound);
    }
  }
}

TEST_CASE("band Cholesky: SPD families")  // NOLINT
{
  const std::vector<std::pair<std::string, Coo>> mats {
      {"laplace1d", laplace1d(300)},
      {"laplace2d", laplace2d(15)},
      {"heat line", heat_line(200, 3)},
      {"nearly singular", nearly_singular(150, 1e-9)},
  };
  for (const auto& [name, m] : mats) {
    CAPTURE(name);
    const Csc a = to_csc(m);
    const BandProfile bp = band_profile(a.pattern);
    auto c = BandCholesky<double>::create(a.pattern.n, bp.kl);
    REQUIRE(c.has_value());
    REQUIRE(load(a, *c));
    REQUIRE(c->factor().has_value());
    const Rhs rhs = make_rhs(a, 5);
    std::vector<double> x = rhs.b;
    REQUIRE(c->solve(x).has_value());
    const double berr = c->backward_error(x, rhs.b).value_or(1.0);
    const double fwd = forward_error(x, rhs.x_true);
    const double kappa = dense_kappa1(a);
    const double est = c->condest().value_or(-1.0);
    MESSAGE(name << ": berr=" << berr << " fwd=" << fwd << " condest=" << est
                 << " kappa=" << kappa);
    CHECK(berr <= k_floor);
    CHECK(fwd <= std::min(1.0, k_floor * kappa));
    CHECK(est <= kappa * (1.0 + 1e-8 + (k_eps * kappa)));
    CHECK(est >= kappa / 10.0);
    CHECK(c->stats().last_growth <= 1.0 + 1e-12);
    // the same answer through the band LU
    auto lu = BandLU<double>::create(a.pattern.n, bp.kl, bp.ku);
    REQUIRE(lu.has_value());
    REQUIRE(load(a, *lu));
    REQUIRE(lu->factor().has_value());
    std::vector<double> y = rhs.b;
    REQUIRE(lu->solve(y).has_value());
    CHECK(forward_error(y, x) <= std::max(1e-12, k_floor * kappa));
    std::vector<double> xt = rhs.b;
    REQUIRE(c->solve_transpose(xt).has_value());  // symmetric: same
    CHECK(forward_error(xt, x) == doctest::Approx(0.0));
  }
  SUBCASE("indefinite fails at the first non-positive pivot")
  {
    const Csc a = to_csc(tridiagonal(10, -1.0, 1.0, -1.0));  // indefinite
    auto c = BandCholesky<double>::create(10, 1);
    REQUIRE(c.has_value());
    REQUIRE(load(a, *c));
    const auto f = c->factor();
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::tiny_pivot);
    CHECK(f.error().col.has_value());
  }
}

TEST_CASE("band LU / Cholesky: complex scalars")  // NOLINT
{
  using C = std::complex<double>;
  const Index n = 120;
  std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  SUBCASE("general complex band, A and Aᵀ")
  {
    for (const auto piv : {BandPivoting::partial, BandPivoting::none}) {
      auto lu = BandLU<C>::create(n, 2, 3, {.pivoting = piv});
      REQUIRE(lu.has_value());
      for (Index j = 0; j < n; ++j) {
        for (Index i = std::max<Index>(0, j - 3); i <= std::min(n - 1, j + 2);
             ++i)
        {
          const C v = i == j ? C {8.0, 2.0} : C {u(rng), u(rng)};
          CHECK(lu->set(i, j, v));
        }
      }
      CHECK_FALSE(lu->set(10, 0, C {1.0}));  // outside the band
      REQUIRE(lu->factor().has_value());
      std::vector<C> xt(uz(n));
      for (auto& v : xt) {
        v = C {u(rng), u(rng)};
      }
      std::vector<C> b(uz(n));
      lu->multiply(xt, b);
      std::vector<C> x = b;
      REQUIRE(lu->solve(x).has_value());
      CHECK(lu->backward_error(x, b).value_or(1.0) <= k_floor);
      lu->multiply(xt, b, /*transpose=*/true);
      x = b;
      REQUIRE(lu->solve_transpose(x).has_value());
      CHECK(lu->backward_error(x, b, /*transpose=*/true).value_or(1.0)
            <= k_floor);
      double err = 0.0;
      for (Index i = 0; i < n; ++i) {
        err = std::max(err, std::abs(x[uz(i)] - xt[uz(i)]));
      }
      CHECK(err <= 1e-12);
      const double est = lu->condest().value_or(-1.0);
      CHECK(est >= 1.0);
      CHECK(est < 100.0);  // dominant: well conditioned
    }
  }
  SUBCASE("Hermitian positive definite band: L Lᴴ")
  {
    const Index kd = 2;
    auto c = BandCholesky<C>::create(n, kd);
    REQUIRE(c.has_value());
    for (Index j = 0; j < n; ++j) {
      CHECK(c->set(j, j, C {6.0, 0.0}));
      for (Index i = j + 1; i <= std::min(n - 1, j + kd); ++i) {
        CHECK(c->set(i, j, C {u(rng), u(rng)}));
      }
    }
    CHECK_FALSE(c->set(0, 1, C {1.0}));  // upper triangle is not stored
    REQUIRE(c->factor().has_value());
    std::vector<C> xt(uz(n));
    for (auto& v : xt) {
      v = C {u(rng), u(rng)};
    }
    for (const bool tr : {false, true}) {
      std::vector<C> b(uz(n));
      c->multiply(xt, b, tr);
      std::vector<C> x = b;
      REQUIRE((tr ? c->solve_transpose(x) : c->solve(x)).has_value());
      CHECK(c->backward_error(x, b, tr).value_or(1.0) <= k_floor);
      double err = 0.0;
      for (Index i = 0; i < n; ++i) {
        err = std::max(err, std::abs(x[uz(i)] - xt[uz(i)]));
      }
      CHECK(err <= 1e-12);
    }
    CHECK(c->condest().value_or(-1.0) >= 1.0);
  }
}

TEST_CASE("band LU: validation and edge cases")  // NOLINT
{
  CHECK(BandLU<double>::create(-1, 0, 0).error().status == Status::invalid);
  CHECK(BandLU<double>::create(5, 5, 0).error().status == Status::invalid);
  CHECK(BandLU<double>::create(5, 0, -1).error().status == Status::invalid);
  CHECK(BandLU<double>::create(0, 1, 0).error().status == Status::invalid);
  CHECK(
      BandLU<double>::create(5, 1, 1, {.pivot_tolerance = -1.0}).error().status
      == Status::invalid);
  CHECK(BandLU<double>::create(5, 1, 1, {.growth_limit = 0.5}).error().status
        == Status::invalid);
  CHECK(BandCholesky<double>::create(5, 5).error().status == Status::invalid);
  CHECK(BandCholesky<double>::create(3, 1, {.pivot_tolerance = NAN})
            .error()
            .status
        == Status::invalid);
  SUBCASE("n = 0 and n = 1")
  {
    auto z = BandLU<double>::create(0, 0, 0);
    REQUIRE(z.has_value());
    CHECK(z->factor().has_value());
    std::vector<double> e;
    CHECK(z->solve(e).has_value());
    auto one = BandLU<double>::create(1, 0, 0);
    REQUIRE(one.has_value());
    CHECK(one->set(0, 0, 4.0));
    REQUIRE(one->factor().has_value());
    std::vector<double> b {8.0};
    REQUIRE(one->solve(b).has_value());
    CHECK(b[0] == doctest::Approx(2.0));
    CHECK(one->condest().value_or(-1.0) == doctest::Approx(1.0));
  }
  SUBCASE("NaN input")
  {
    auto lu = BandLU<double>::create(4, 1, 1);
    REQUIRE(lu.has_value());
    REQUIRE(lu->set(2, 1, std::numeric_limits<double>::quiet_NaN()));
    const auto f = lu->factor();
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::invalid_value);
    auto c = BandCholesky<double>::create(4, 1);
    REQUIRE(c.has_value());
    REQUIRE(c->set(3, 2, std::numeric_limits<double>::infinity()));
    CHECK(c->factor().error().status == Status::invalid_value);
  }
  SUBCASE("wrong sizes")
  {
    auto lu = BandLU<double>::create(3, 0, 0);
    REQUIRE(lu.has_value());
    for (Index i = 0; i < 3; ++i) {
      REQUIRE(lu->set(i, i, 1.0));
    }
    REQUIRE(lu->factor().has_value());
    std::vector<double> b(4, 1.0);
    CHECK(lu->solve(b).error().status == Status::invalid);
    CHECK(lu->solve_transpose(b).error().status == Status::invalid);
    const std::vector<double> x(4, 1.0);
    CHECK_FALSE(lu->backward_error(x, x).has_value());
    CHECK_FALSE(lu->offset(3, 0).has_value());
    CHECK_FALSE(lu->offset(-1, 0).has_value());
  }
  SUBCASE("refactor with new values reuses the object")
  {
    auto lu = BandLU<double>::create(50, 2, 2);
    REQUIRE(lu.has_value());
    const auto bytes = lu->memory_bytes();
    for (int rep = 0; rep < 3; ++rep) {
      const Csc a = to_csc(random_band(50, 2, 2, 1.0, 40 + rep));
      REQUIRE(load(a, *lu));
      REQUIRE(lu->factor().has_value());
      const Rhs rhs = make_rhs(a, 1);
      std::vector<double> x = rhs.b;
      REQUIRE(lu->solve(x).has_value());
      CHECK(forward_error(x, rhs.x_true) <= 1e-12);
    }
    CHECK(lu->stats().factors == 3);
    CHECK(lu->memory_bytes() == bytes);
  }
}

}  // namespace band_lu_test
