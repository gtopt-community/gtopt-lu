// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_ldlt.cpp
 * @brief     Sparse L D L^T (gtlu::chol, ldlt): quasi-definite KKT with
 *            static pivots and regularisation, Bunch–Kaufman / rook
 *            symmetric pivoting with 2x2 and delayed pivots, inertia
 *            against dense eigenvalues, shifted and Helmholtz matrices,
 *            QP KKT, nearly singular matrices, noise families, the LU
 *            cross-check and threads
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_chol.hpp>
#include <gtlu/sparse_lu.hpp>

#include "chol_test_support.hpp"

namespace gtlu::chol_test
{

namespace
{

using Piv = chol::SymmetricPivoting;

chol::Options ldlt(Piv p = Piv::automatic)
{
  return {.factorization = chol::Factorization::ldlt, .pivoting = p};
}

Inertia stats_inertia(const chol::NumericStats& s)
{
  return {.pos = s.last_positive, .neg = s.last_negative, .zero = s.last_zero};
}

Inertia dense_inertia(const SymMat& m, double tol = 1e-10)
{
  return inertia_of(jacobi_eigenvalues(m.n(), to_dense(m)), tol);
}

/// A random sparse m x n matrix with a full-rank guarantee (an identity
/// block on the first min(m, n) columns, scaled).
Rect random_rect(Index m, Index n, double density, std::uint64_t seed)
{
  auto g = make_rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_real_distribution<double> p(0.0, 1.0);
  Rect a {.rows = m, .cols = n};
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      if (j == i % n) {
        a.t.push_back({.row = i, .col = j, .value = 2.0 + u(g)});
      } else if (p(g) < density) {
        a.t.push_back({.row = i, .col = j, .value = u(g)});
      }
    }
  }
  return a;
}

/// A random dense symmetric indefinite matrix with prescribed
/// eigenvalues (Givens-rotated diagonal).
std::vector<double> sym_with_eigs(const std::vector<double>& ev,
                                  std::uint64_t seed)
{
  const auto un = ev.size();
  auto g = make_rng(seed);
  std::uniform_real_distribution<double> ang(0.0, 6.283185307179586);
  std::vector<double> a(un * un, 0.0);
  for (std::size_t i = 0; i < un; ++i) {
    a[(i * un) + i] = ev[i];
  }
  for (int r = 0; r < 4 * static_cast<int>(un * un); ++r) {
    const auto p = static_cast<std::size_t>(g() % un);
    const auto q = static_cast<std::size_t>(g() % un);
    if (p == q) {
      continue;
    }
    const double th = ang(g);
    const double c = std::cos(th);
    const double s = std::sin(th);
    for (std::size_t k = 0; k < un; ++k) {
      const double akp = a[(k * un) + p];
      const double akq = a[(k * un) + q];
      a[(k * un) + p] = (c * akp) - (s * akq);
      a[(k * un) + q] = (s * akp) + (c * akq);
    }
    for (std::size_t k = 0; k < un; ++k) {
      const double apk = a[(p * un) + k];
      const double aqk = a[(q * un) + k];
      a[(p * un) + k] = (c * apk) - (s * aqk);
      a[(q * un) + k] = (s * apk) + (c * aqk);
    }
  }
  for (std::size_t i = 0; i < un; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const double v = 0.5 * (a[(i * un) + j] + a[(j * un) + i]);
      a[(i * un) + j] = v;
      a[(j * un) + i] = v;
    }
  }
  return a;
}

}  // namespace

TEST_CASE("ldlt: quasi-definite KKT with static pivots")  // NOLINT
{
  // [H A^T; A -D], H, D > 0: L D L^T exists for every order (Vanderbei)
  const Index m = 30;
  const Index n = 50;
  const auto a = random_rect(m, n, 0.08, 3);
  auto g = make_rng(5);
  const auto kk = kkt(
      a, log_uniform(ux(n), 0.1, 10.0, g), log_uniform(ux(m), 0.1, 10.0, g));
  std::vector<std::int8_t> signs(ux(n + m), 1);
  std::fill(signs.begin() + n, signs.end(), -1);
  for (const auto ord : {chol::Ordering::natural, chol::Ordering::amd}) {
    auto o = ldlt();
    o.ordering = ord;
    o.pivot_signs = signs;  // declared quasi-definite: static pivots
    auto s = chol::analyze(kk.p, o);
    REQUIRE(s.has_value());
    CHECK((*s)->pivoting() == Piv::none);
    const auto r = check_solve(kk, o, random_vector(ux(n + m), 8));
    REQUIRE(r.factored);
    CHECK(r.berr0 <= 1e3 * k_eps);
    CHECK(r.fwd <= fwd_bound(r.condest));
    CHECK(stats_inertia(r.stats) == Inertia {.pos = n, .neg = m, .zero = 0});
    CHECK(r.stats.last_regularized == 0);
  }
}

TEST_CASE("ldlt: static regularisation of a semidefinite KKT")  // NOLINT
{
  // [D1 A^T; A 0] with some D1 = 0 (free variables) is not quasi-
  // definite: static pivots meet zero pivots; the regularisation makes
  // it so and refinement recovers the true solution
  const Index m = 20;
  const Index n = 40;
  const auto a = random_rect(m, n, 0.1, 9);
  auto g = make_rng(6);
  auto d1 = log_uniform(ux(n), 1e-3, 1e3, g);
  for (Index j = 0; j < n; j += 7) {
    d1[ux(j)] = 0.0;
  }
  const auto kk = kkt(a, d1, {});
  std::vector<std::int8_t> signs(ux(n + m), 1);
  std::fill(signs.begin() + n, signs.end(), -1);
  const auto x_true = random_vector(ux(n + m), 12);

  auto none = ldlt(Piv::none);
  none.pivot_signs = signs;
  none.ordering = chol::Ordering::natural;
  const auto r0 = check_solve(kk, none, x_true);
  CHECK_FALSE(r0.factored);  // the first free variable: a zero pivot
  CHECK((r0.status == Status::singular || r0.status == Status::tiny_pivot));

  for (const auto reg :
       {chol::Regularization::dynamic, chol::Regularization::static_shift})
  {
    auto o = ldlt(Piv::none);
    o.pivot_signs = signs;
    o.regularization = reg;
    o.delta = 1e-12;
    o.refine_max_iter = 10;
    const auto r = check_solve(kk, o, x_true);
    REQUIRE(r.factored);
    CHECK(r.stats.last_regularized
              + (reg == chol::Regularization::static_shift ? 1 : 0)
          > 0);
    CHECK(r.stats.last_max_perturbation > 0.0);
    CHECK(r.stats.last_delta > 0.0);
    CHECK(stats_inertia(r.stats) == Inertia {.pos = n, .neg = m, .zero = 0});
    MESSAGE("KKT semidefinite, "
            << chol::regularization_name(reg) << ": regularized "
            << r.stats.last_regularized << ", berr0 " << r.berr0 << ", berr "
            << r.berr << ", fwd " << r.fwd << ", condest " << r.condest);
    CHECK(r.berr <= 1e-8);
  }
}

TEST_CASE(
    "ldlt: pivoting is exact on small dense indefinite matrices")  // NOLINT
{
  for (Index n = 1; n <= 10; ++n) {
    for (const std::uint64_t seed : {1, 2, 3}) {
      std::vector<double> ev(ux(n));
      auto g = make_rng(seed + ux(n));
      std::uniform_real_distribution<double> u(0.1, 10.0);
      for (std::size_t i = 0; i < ev.size(); ++i) {
        ev[i] = (i % 2 == 0 ? 1.0 : -1.0) * u(g);
      }
      const auto a = sym_with_eigs(ev, seed);
      const auto m = sym_from_dense(n, a);
      const auto expect = dense_inertia(m);
      const auto x_true = random_vector(ux(n), seed);
      for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
        for (const double alpha : {0.01, 0.1, 0.6404}) {
          auto o = ldlt(piv);
          o.pivot_threshold = alpha;
          const auto r = check_solve(m, o, x_true);
          REQUIRE(r.factored);
          CHECK(r.berr0 <= 1e4 * k_eps);
          CHECK(r.fwd <= fwd_bound(r.condest));
          CHECK(stats_inertia(r.stats) == expect);
          if (piv == Piv::rook) {
            // AGL 1998: |l| <= 1/alpha (1x1), 1/(1 - alpha) (2x2)
            const double lbound = std::max(1.0 / alpha, 1.0 / (1.0 - alpha));
            CHECK(r.stats.last_max_l <= lbound * (1.0 + 1e-12));
          }
        }
      }
    }
  }
}

TEST_CASE("ldlt: zero diagonal needs 2x2 pivots and delays")  // NOLINT
{
  // tridiagonal, zero diagonal, ones off it: eigenvalues 2 cos(k pi /
  // (n + 1)), n even -> n/2 positive, n/2 negative, none zero
  const Index n = 40;
  std::vector<Triplet> t;
  for (Index i = 0; i < n; ++i) {
    t.push_back({.row = i, .col = i, .value = 0.0});
    if (i > 0) {
      t.push_back({.row = i, .col = i - 1, .value = 1.0});
    }
  }
  const auto m = sym_from_triplets(n, t);
  for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
    auto o = ldlt(piv);
    o.ordering = chol::Ordering::natural;
    const auto r = check_solve(m, o, random_vector(ux(n), 2));
    REQUIRE(r.factored);
    CHECK(r.stats.last_two_by_two == n / 2);
    CHECK(r.stats.last_delayed > 0);
    CHECK(stats_inertia(r.stats) == Inertia {.pos = n / 2, .neg = n / 2});
    CHECK(r.berr0 <= 1e3 * k_eps);
    // static pivots fail at once
    auto st = ldlt(Piv::none);
    st.ordering = chol::Ordering::natural;
    CHECK_FALSE(check_solve(m, st, random_vector(ux(n), 2)).factored);
  }
  // [[0 1] [1 0]]: the smallest case
  const auto m2 = sym_from_dense(2, {0, 1, 1, 0});
  const auto r2 = check_solve(m2, ldlt(), {1.0, 2.0});
  REQUIRE(r2.factored);
  CHECK(r2.stats.last_two_by_two == 1);
  CHECK(stats_inertia(r2.stats) == Inertia {.pos = 1, .neg = 1});
}

TEST_CASE(
    "ldlt: inertia of A - sigma I counts the eigenvalues below sigma")  // NOLINT
{
  // Sylvester: inertia(A - sigma I) = (#lambda > sigma, #lambda < sigma)
  const auto lap = grid_laplacian(7, 0.5);
  const auto ev = jacobi_eigenvalues(lap.n(), to_dense(lap));
  for (const std::size_t at : {3UL, 10UL, 24UL, 40UL}) {
    const double sigma = 0.5 * (ev[at] + ev[at + 1]);
    if (ev[at + 1] - ev[at] < 1e-6) {
      continue;  // a repeated eigenvalue: no gap to put sigma in
    }
    auto m = lap;
    for (Index j = 0; j < m.n(); ++j) {
      m.v[ux(m.p.col_ptr[j])] -= sigma;  // diagonal first in each column
    }
    for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
      const auto r = check_solve(m, ldlt(piv), random_vector(ux(m.n()), at));
      REQUIRE(r.factored);
      CHECK(r.stats.last_negative == static_cast<Index>(at + 1));
      CHECK(r.stats.last_positive == m.n() - static_cast<Index>(at + 1));
      CHECK(r.fwd <= fwd_bound(r.condest));
    }
  }
}

TEST_CASE("ldlt: Helmholtz-type matrices")  // NOLINT
{
  // -Laplacian - k^2: strongly indefinite for a large shift
  for (const double shift : {-0.5, -2.0, -3.9}) {
    const auto m = grid_laplacian(12, 0.0, shift);
    const auto expect = dense_inertia(m, 1e-12);
    if (expect.zero != 0) {
      continue;
    }
    for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
      const auto r = check_solve(
          m,
          [&]
          {
            auto o = ldlt(piv);
            o.refine_max_iter = 3;
            return o;
          }(),
          random_vector(ux(m.n()), 4));
      REQUIRE(r.factored);
      CHECK(stats_inertia(r.stats) == expect);
      CHECK(r.berr <= 1e3 * k_eps);
      CHECK(r.fwd <= fwd_bound(r.condest));
      MESSAGE("Helmholtz shift "
              << shift << " " << chol::pivoting_name(piv) << ": 2x2 "
              << r.stats.last_two_by_two << ", delayed " << r.stats.last_delayed
              << ", growth " << r.stats.last_growth << ", nnz(L) " << r.nnz_l);
    }
  }
}

TEST_CASE("ldlt: equality-constrained QP KKT [H A^T; A 0]")  // NOLINT
{
  const Index n = 24;
  const Index m = 8;
  const auto a = random_rect(m, n, 0.2, 31);
  auto g = make_rng(17);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  SUBCASE("H positive semidefinite (rank deficient)")
  {
    std::vector<double> d1(ux(n), 0.0);
    for (Index j = 0; j < n; j += 2) {
      d1[ux(j)] = 1.0 + std::abs(u(g));
    }
    std::vector<Triplet> h;
    for (Index j = 1; j + 2 < n; j += 3) {  // a PSD coupling: (e_j - e_k)^2
      h.push_back({.row = j + 2, .col = j, .value = -0.5});
      d1[ux(j)] += 0.5;
      d1[ux(j + 2)] += 0.5;
    }
    const auto kk = kkt(a, d1, {}, h);
    const auto expect = dense_inertia(kk, 1e-12);
    MESSAGE("QP PSD: dense inertia " << expect.pos << "/" << expect.neg << "/"
                                     << expect.zero);
    for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
      if (expect.zero == 0) {
        const auto r = check_solve(kk, ldlt(piv), random_vector(ux(n + m), 5));
        REQUIRE(r.factored);
        CHECK(stats_inertia(r.stats) == expect);
        CHECK(r.fwd <= fwd_bound(r.condest));
        continue;
      }
      // singular KKT (H and A share a null direction): reported, and its
      // inertia with allow_zero_pivots
      CHECK_FALSE(
          check_solve(kk, ldlt(piv), random_vector(ux(n + m), 5)).factored);
      auto o = ldlt(piv);
      o.pivot_tolerance = 1e-12;
      o.allow_zero_pivots = true;
      auto s = chol::analyze(kk.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(kk.v).has_value());
      CHECK(stats_inertia(num.stats()) == expect);
    }
  }
  SUBCASE("H indefinite, KKT nonsingular")
  {
    std::vector<double> d1(ux(n));
    for (Index j = 0; j < n; ++j) {
      d1[ux(j)] = (j % 3 == 0 ? -1.0 : 1.0) * (0.5 + std::abs(u(g)));
    }
    const auto kk = kkt(a, d1, {});
    const auto expect = dense_inertia(kk, 1e-12);
    REQUIRE(expect.zero == 0);
    for (const auto piv : {Piv::bunch_kaufman, Piv::rook}) {
      const auto r = check_solve(kk, ldlt(piv), random_vector(ux(n + m), 6));
      REQUIRE(r.factored);
      CHECK(stats_inertia(r.stats) == expect);
      // second-order sufficiency needs n+ = n and n- = m; here H is
      // indefinite on the null space of A when the counts differ
      MESSAGE("QP indefinite H: inertia "
              << r.stats.last_positive << "/" << r.stats.last_negative
              << " (n = " << n << ", m = " << m << ")");
      CHECK(r.fwd <= fwd_bound(r.condest));
    }
  }
}

TEST_CASE("ldlt: nearly singular and singular indefinite matrices")  // NOLINT
{
  const Index n = 8;
  std::vector<double> ev {3.0, -2.0, 1.0, -1.0, 2.0, -3.0, 0.5, 1e-15};
  const auto m = sym_from_dense(n, sym_with_eigs(ev, 4));
  SUBCASE("nearly singular: factors, condest reports it")
  {
    const auto r = check_solve(m, ldlt(Piv::rook), random_vector(ux(n), 1));
    if (r.factored) {
      CHECK(r.condest >= 1e12);
    } else {
      CHECK((r.status == Status::singular || r.status == Status::tiny_pivot));
    }
  }
  SUBCASE("a tolerance turns it into a reported failure")
  {
    auto o = ldlt(Piv::rook);
    o.pivot_tolerance = 1e-12;
    const auto r = check_solve(m, o, random_vector(ux(n), 1));
    CHECK_FALSE(r.factored);
    CHECK((r.status == Status::singular || r.status == Status::tiny_pivot));
  }
  SUBCASE("allow_zero_pivots: the zero eigenvalue is n0")
  {
    auto o = ldlt(Piv::rook);
    o.pivot_tolerance = 1e-12;
    o.allow_zero_pivots = true;
    auto s = chol::analyze(m.p, o);
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    REQUIRE(num.factor(m.v).has_value());
    CHECK(num.stats().last_zero == 1);
    CHECK(num.stats().last_positive == 4);
    CHECK(num.stats().last_negative == 3);
  }
  SUBCASE("exactly singular: [[1 1] [1 1]] and a zero matrix")
  {
    const auto s2 = sym_from_dense(2, {1, 1, 1, 1});
    const auto r = check_solve(s2, ldlt(Piv::rook), {1.0, 1.0});
    CHECK_FALSE(r.factored);
    CHECK(r.status == Status::singular);
    const auto z = sym_from_dense(3, {0, 0, 0, 0, 0, 0, 0, 0, 0});
    CHECK(check_solve(z, ldlt(Piv::rook), {1.0, 1.0, 1.0}).status
          == Status::singular);
  }
}

TEST_CASE(
    "ldlt: noise families keep the symmetric perturbation bounds")  // NOLINT
{
  const auto m0 = grid_laplacian(10, 0.0, -1.3);
  const auto x_true = random_vector(ux(m0.n()), 2);
  const auto b0 = sym_mul(m0, x_true);
  auto g = make_rng(3);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const double eta : {1e-12, 1e-8, 1e-5}) {
    for (int family = 0; family < 3; ++family) {
      auto m = m0;
      auto b = b0;
      const bool na = family != 1;
      const bool nb = family != 0;
      if (na) {
        for (auto& v : m.v) {
          v *= 1.0 + (eta * u(g));
        }
      }
      if (nb) {
        for (auto& v : b) {
          v *= 1.0 + (eta * u(g));
        }
      }
      auto o = ldlt(Piv::rook);
      o.refine_max_iter = 3;
      auto s = chol::analyze(m.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      auto x = b;
      REQUIRE(num.solve(m.v, x).has_value());
      const double kappa = num.condest(m.v).value_or(1e300);
      const double ea = na ? eta : 0.0;
      const double eb = nb ? eta : 0.0;
      double err = 0.0;
      double nx = 0.0;
      for (std::size_t i = 0; i < x.size(); ++i) {
        err = std::max(err, std::abs(x[i] - x_true[i]));
        nx = std::max(nx, std::abs(x_true[i]));
      }
      const double bound =
          (4.0 * kappa * (ea + eb) / std::max(1.0 - (kappa * ea), 1e-3))
          + fwd_bound(kappa);
      CHECK(err / nx <= bound);
      CHECK(chol::backward_error(m.p, chol::Triangle::lower, m.v, x, b)
                .value_or(1.0)
            <= 1e3 * k_eps);
    }
  }
}

TEST_CASE("ldlt: same solution as the LU on indefinite matrices")  // NOLINT
{
  for (const Index k : {15, 40}) {
    const auto m = grid_laplacian(k, 0.0, -1.7);
    const auto x_true = random_vector(ux(m.n()), 9);
    const auto b = sym_mul(m, x_true);
    using Clock = std::chrono::steady_clock;
    auto o = ldlt(Piv::rook);
    auto cs = chol::analyze(m.p, o);
    REQUIRE(cs.has_value());
    chol::Numeric cn(*cs);
    auto t0 = Clock::now();
    REQUIRE(cn.factor(m.v).has_value());
    const double tc = std::chrono::duration<double>(Clock::now() - t0).count();
    auto xc = b;
    REQUIRE(cn.solve(xc).has_value());

    auto [fp, fv] = to_full(m);
    auto ls = analyze(
        Backend::builtin,
        fp,
        {.pivoting = Pivoting::threshold, .ordering = Ordering::btf_md});
    REQUIRE(ls.has_value());
    Numeric ln(*ls);
    t0 = Clock::now();
    REQUIRE(ln.factor(fv).has_value());
    const double tl = std::chrono::duration<double>(Clock::now() - t0).count();
    auto xl = b;
    REQUIRE(ln.solve(xl).has_value());
    const double kappa = cn.condest(m.v).value_or(1e300);
    double diff = 0.0;
    double nx = 0.0;
    for (std::size_t i = 0; i < xl.size(); ++i) {
      diff = std::max(diff, std::abs(xl[i] - xc[i]));
      nx = std::max(nx, std::abs(x_true[i]));
    }
    CHECK(diff / nx <= 2.0 * fwd_bound(kappa));
    MESSAGE("Helmholtz grid "
            << k << ": nnz(L) ldlt " << cn.fill_nnz() << " vs nnz(L+U) LU "
            << ln.fill_nnz() << ", bytes " << cn.memory_bytes() << " vs "
            << ln.memory_bytes() << ", factor s " << tc << " vs " << tl
            << ", 2x2 " << cn.stats().last_two_by_two << ", delayed "
            << cn.stats().last_delayed);
  }
}

TEST_CASE(
    "ldlt: refactor reuses the workspaces, threads share a Symbolic")  // NOLINT
{
  const auto m = grid_laplacian(20, 0.0, -0.9);
  auto sym = chol::analyze(m.p, ldlt(Piv::rook));
  REQUIRE(sym.has_value());
  const chol::SymbolicPtr& shared = *sym;
  constexpr int k_threads = 6;
  std::vector<double> worst(k_threads, 1.0);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            chol::Numeric num(shared);
            auto v = m.v;
            double w = 0.0;
            for (int rep = 0; rep < 10; ++rep) {
              for (Index j = 0; j < m.n(); ++j) {
                v[ux(m.p.col_ptr[j])] =
                    m.v[ux(m.p.col_ptr[j])] + (0.01 * (t + 1)) + (0.001 * rep);
              }
              if (!num.refactor(v)) {
                w = 1.0;
                break;
              }
              auto x = random_vector(ux(m.n()), ux((t * 100) + rep));
              const auto b = x;
              if (!num.solve(x)) {
                w = 1.0;
                break;
              }
              w = std::max(
                  w,
                  chol::backward_error(m.p, chol::Triangle::lower, v, x, b)
                      .value_or(1.0));
            }
            worst[ux(t)] = w;
          });
    }
  }
  for (const double w : worst) {
    CHECK(w <= 1e4 * k_eps);
  }
}

}  // namespace gtlu::chol_test
