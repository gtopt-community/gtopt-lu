// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_gallery.cpp
 * @brief     The gallery family (bench/support/gallery.hpp): the
 *            references are right, and gtlu keeps its contract on the
 *            classic ill-conditioned matrices (backward error at the
 *            floor, forward error within κ·eps, κ visible in condest)
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "lu_check.hpp"
#include "support/gallery.hpp"
#include "support/perturb.hpp"

using namespace gtlu;
using namespace gtlu_bench;
using namespace gtlu_test;

TEST_CASE("gallery: Hilbert, exact references and the LU contract")
{
  for (int n = 2; n <= 16; ++n) {
    CAPTURE(n);
    const auto m = gal("hilbert", n);
    const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
    const auto x = hilbert_exact(n, /*e1=*/false);
    double kappa = 0.0;
    const auto q = must(reference_solve(m, ones, /*transpose=*/false, &kappa));
    // the stored matrix is fl(H): its quad solution differs from the
    // exact H^-1 b by the representation error, ~ κ·eps (beyond 1/eps,
    // fl(H) is a different matrix as far as x is concerned)
    CHECK(rel_diff1(q, x) <= std::max(
              1e-15, 10.0 * kappa * std::numeric_limits<double>::epsilon()));
    const auto r = lu_solve(m, ones, q);
    if (!r.ok) {
      CHECK(kappa * std::numeric_limits<double>::epsilon() > 1e-3);
      continue;  // reported (tiny pivot) beyond the double range
    }
    CHECK(r.omega <= k_floor);
    if (kappa * std::numeric_limits<double>::epsilon() < 1e-3) {
      CHECK(r.fwd <= 10.0 * k_floor * kappa);
      CHECK(r.condest >= kappa / 10.0);
      CHECK(r.condest <= kappa * 10.0);
    } else {
      // forward error not guaranteed: condest must make it visible
      CHECK(r.condest * std::numeric_limits<double>::epsilon() >= 1e-4);
    }
  }
  // b = e1: the first column of the integer inverse
  const auto e1x = hilbert_exact(6, /*e1=*/true);
  std::vector<double> e1(6, 0.0);
  e1[0] = 1.0;
  const auto r = lu_solve(gal("hilbert", 6), e1, e1x);
  REQUIRE(r.ok);
  CHECK(r.fwd <= 1e-6);  // against the exact H^-1 e1: κ(H6)·eps ~ 1e-8
  // Cholesky succeeds while κ·eps << 1
  for (int n = 2; n <= 10; ++n) {
    CHECK(dense_cholesky(gal("hilbert", n)).ok);
  }
}

TEST_CASE("gallery: Pascal Cholesky factor is the binomial lower Pascal")
{
  for (int n = 2; n <= 20; ++n) {
    CAPTURE(n);
    const auto c = dense_cholesky(gal("pascal", n));
    REQUIRE(c.ok);
    const auto lower = gal("pascal_involutory", n);
    std::vector<double> want(static_cast<std::size_t>(n) * n, 0.0);
    for (const auto& e : lower.entries) {
      want[(static_cast<std::size_t>(e.row) * n) + e.col] = std::abs(e.value);
    }
    CHECK(c.l == want);  // exact: integers below 2^53
  }
  // the involutory signed Pascal: L^-1 = L, solve == multiply
  const auto l = gal("pascal_involutory", 12);
  const auto v = vals(l);
  std::vector<double> b(12);
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = 1.0 + static_cast<double>(i % 3);
  }
  for (const bool t : {false, true}) {
    const auto lb = apply(l.pattern, v, b, t);
    const auto r = lu_solve(l, b, lb, {}, t);
    REQUIRE(r.ok);
    CHECK(r.fwd <= k_floor);
  }
}

TEST_CASE("gallery: growth matrices -- Wilkinson and Hadamard")
{
  // Wilkinson: growth 2^(n-1) on the natural (= partial pivoting) order
  for (const int n : {10, 20, 30}) {
    const auto m = gal("wilkinson", n);
    const std::vector<double> x(static_cast<std::size_t>(n), 1.0);
    const auto b = apply(m.pattern, vals(m), x, /*transpose=*/false);
    const auto r = lu_solve(m, b, x);
    CAPTURE(n);
    CAPTURE(static_cast<int>(r.status));
    CHECK(r.growth == doctest::Approx(std::ldexp(1.0, n - 1)));
    Options lim;
    lim.growth_limit = 1e6;
    const auto g = lu_solve(m, b, x, lim);
    if (n > 21) {
      CHECK_FALSE(g.ok);
      CHECK(g.status == Status::growth);
    }
  }
  // Hadamard (Sylvester): κ2 = 1, errors at the floor, growth <= n
  for (const int n : {8, 16, 64}) {
    CAPTURE(n);
    const auto m = gal("hadamard", n);
    const std::vector<double> x(static_cast<std::size_t>(n), 1.0);
    const auto b = apply(m.pattern, vals(m), x, /*transpose=*/false);
    const auto r = lu_solve(m, b, x);
    REQUIRE(r.ok);
    CHECK(r.fwd <= k_floor);
    CHECK(r.growth >= 1.0);
    CHECK(r.growth <= n);
  }
  CHECK_FALSE(make_gallery("hadamard", 12).has_value());
}

TEST_CASE("gallery: Vandermonde, Björck–Pereyra and the confluent forms")
{
  for (const std::string set :
       {"equi01", "equi11", "cheb", "lobatto", "positive", "random"})
  {
    for (const int n : {5, 10, 15}) {
      CAPTURE(set);
      CAPTURE(n);
      const auto x = vandermonde_nodes(set, n);
      std::vector<double> f(static_cast<std::size_t>(n));
      for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = std::cos(3.0 * x[i]);
      }
      const auto m = gal("vandermonde:" + set, n);
      double kappa = 0.0;
      const auto ref = must(reference_solve(m, f, /*transpose=*/false, &kappa));
      // Björck–Pereyra in quad (exact nodes) and the quad LU of the
      // stored fl(V) agree up to the representation error κ·eps
      const double rep = std::max(
          1e-15, 10.0 * kappa * std::numeric_limits<double>::epsilon());
      CHECK(rel_diff1(bjorck_pereyra_primal_quad(x, f), ref) <= rep);
      const auto refd = must(reference_solve(m, f, /*transpose=*/true));
      CHECK(rel_diff1(bjorck_pereyra_dual_quad(x, f), refd) <= rep);
      // gtlu: backward stable on primal and dual
      for (const bool t : {false, true}) {
        const auto r = lu_solve(m, f, t ? refd : ref, {}, t);
        if (r.ok) {
          CHECK(r.omega <= k_floor);
        }
      }
    }
  }
  // positive increasing nodes: Björck–Pereyra in double is accurate far
  // beyond what κ suggests (Higham §22.3)
  const auto xp = vandermonde_nodes("positive", 12);
  const std::vector<double> fp(12, 1.0);
  CHECK(rel_diff1(bjorck_pereyra_primal(xp, fp),
                  bjorck_pereyra_primal_quad(xp, fp))
        <= 1e-12);
  // naive repeated nodes: exactly singular, reported; confluent: solved
  {
    const auto naive = gal("naive_confluent:cheb", 8);
    auto sym = analyze(Backend::builtin, naive.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    CHECK_FALSE(num.factor(vals(naive)).has_value());
    const auto conf = gal("confluent_vandermonde:cheb", 8);
    const std::vector<double> b(8, 1.0);
    const auto ref = must(reference_solve(conf, b));
    const auto r =
        lu_solve(conf, b, ref, Options {.pivoting = Pivoting::threshold});
    REQUIRE(r.ok);
    CHECK(r.omega <= k_floor);
  }
  // the DFT (real form): κ = 1
  {
    const auto m = gal("dft", 16);
    double kappa = 0.0;
    const std::vector<double> b(16, 1.0);
    const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kappa));
    CHECK(kappa <= 16.0);  // κ1 <= n κ2
    const auto r =
        lu_solve(m, b, ref, Options {.pivoting = Pivoting::threshold});
    REQUIRE(r.ok);
    CHECK(r.fwd <= k_floor);
  }
}

TEST_CASE("gallery: Cauchy, the structured LDU against the LU")
{
  for (const std::string set : {"interlaced", "hilbert", "random"}) {
    CAPTURE(set);
    const int n = 10;
    const auto [x, y] = cauchy_nodes(set, n);
    const auto m = gal("cauchy:" + set, n);
    const std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    const auto ref = must(reference_solve(m, b));
    const auto s = must(cauchy_ldu_solve(x, y, b));
    const auto exact = must(cauchy_reference(x, y, b));
    if (set != "random") {
      // totally positive: the factors to high relative accuracy, so the
      // solve of the exact matrix keeps digits a general LU of fl(C)
      // cannot (it is limited to κ·eps; κ ~ 1e13 here); the solve
      // itself sums signed terms (C^-1 is checkerboard), so not to eps
      CHECK(rel_diff1(s, exact) <= 1e-8);
      CHECK(rel_diff1(s, exact) * 100.0 <= rel_diff1(ref, exact));
    }
    const auto r =
        lu_solve(m, b, ref, Options {.pivoting = Pivoting::threshold});
    if (set == "random") {
      // κ1 ~ 1e17 > 1/eps: singular to working precision.  The pivot
      // roundoff floor (1e3 eps) may refuse it under the default
      // btf_amd order (tiny_pivot), which is a correct answer: never a
      // silent ok on a numerically singular matrix
      REQUIRE((r.ok || r.status == Status::tiny_pivot));
      if (!r.ok) {
        continue;
      }
    }
    REQUIRE(r.ok);
    CHECK(r.omega <= k_floor);
  }
  CHECK(make_gallery("cauchy_like", 8).has_value());
}

TEST_CASE("gallery: Cauchy, clustered nodes (kappa1 1e32 to 1e74)")
{
  // κ far past 1/eps_quad: a quad GEPP is no reference here (it was
  // wrong by 4e16); the explicit inverse is.  Values: 150-digit mpmath
  // solves of the same stored nodes.
  const auto [x6, y6] = cauchy_nodes("clustered", 6);
  const std::vector<double> ones6(6, 1.0);
  double k6 = 0;
  const auto r6 = must(cauchy_reference(x6, y6, ones6, &k6));
  CHECK(k6 == doctest::Approx(1.41741e32).epsilon(1e-5));
  CHECK_FALSE(reference_trusted(k6));
  CHECK(r6[0] == doctest::Approx(-540572777836839.15).epsilon(1e-12));
  CHECK(r6[5] == doctest::Approx(548713791588952.42).epsilon(1e-12));
  // b = ones: x conditioned at 9e15 on b, the double LDU would answer
  // with error 0.23: it refuses instead
  CHECK_FALSE(cauchy_ldu_solve(x6, y6, ones6).has_value());

  const auto [x14, y14] = cauchy_nodes("clustered", 14);
  std::vector<double> ramp14(14);
  for (int i = 0; i < 14; ++i) {
    ramp14[static_cast<std::size_t>(i)] = std::sin(0.7 * i) + 0.5;
  }
  double k14 = 0;
  const auto r14 = must(cauchy_reference(x14, y14, ramp14, &k14));
  CHECK(k14 == doctest::Approx(4.16327e74).epsilon(1e-5));
  CHECK(r14[0] == doctest::Approx(8.2573781441885851e63).epsilon(1e-12));
  CHECK(r14[13] == doctest::Approx(-8.9816179073089265e63).epsilon(1e-12));
  // ramp: cond_b 2e6, the LDU keeps its digits (2.4e-9 against mpmath)
  CHECK(rel_diff1(must(cauchy_ldu_solve(x14, y14, ramp14)), r14) <= 1e-8);
  // b = ones at n = 14: cond_b 1e37, past what the quad sum holds: the
  // reference refuses too, while still giving κ1
  const std::vector<double> ones14(14, 1.0);
  double k14b = 0;
  CHECK_FALSE(cauchy_reference(x14, y14, ones14, &k14b).has_value());
  CHECK(k14b == doctest::Approx(4.16327e74).epsilon(1e-5));
  CHECK_FALSE(cauchy_ldu_solve(x14, y14, ones14).has_value());
  // repeated nodes: singular, no reference
  CHECK_FALSE(cauchy_reference({1.0, 1.0}, {-1.0, -2.0}, {1.0, 1.0}));
}

TEST_CASE("gallery: Toeplitz -- Levinson against the quad reference")
{
  for (const int n : {5, 20, 50}) {
    CAPTURE(n);
    const auto m = gal("kms", n);
    std::vector<double> r(static_cast<std::size_t>(n));
    for (std::size_t k = 0; k < r.size(); ++k) {
      r[k] = std::pow(0.5, static_cast<double>(k));
    }
    std::vector<double> b(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = std::sin(static_cast<double>(i));
    }
    const auto ref = must(reference_solve(m, b));
    CHECK(rel_diff1(must(levinson(r, b)), ref) <= 1e-13);
    const auto lu = lu_solve(m, b, ref);
    REQUIRE(lu.ok);
    CHECK(lu.fwd <= 1e-13);
  }
  // prolate: SPD, κ grows fast; the LU stays backward stable or reports
  for (const int n : {8, 16, 32}) {
    const auto m = gal("prolate", n);
    const std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    double kappa = 0.0;
    const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kappa));
    const auto r = lu_solve(m, b, ref);
    if (r.ok) {
      CHECK(r.omega <= k_floor);
    }
  }
}
