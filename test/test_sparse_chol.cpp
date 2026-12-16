// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_chol.cpp
 * @brief     Sparse Cholesky L L^T (gtlu::chol): API contracts, AMD and
 *            the symbolic factor, exactness on dense SPD matrices,
 *            not-positive-definite detection, ill-conditioning sweeps,
 *            noise families, literature cases, the LU cross-check and
 *            threads sharing one Symbolic
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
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

/// A random SPD matrix B B^T + n·I restricted to a random sparse pattern
/// (diagonally dominant by construction: off-diagonals in [-1, 1]).
SymMat random_spd(Index n, double density, std::uint64_t seed)
{
  auto g = make_rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_real_distribution<double> p(0.0, 1.0);
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < i; ++j) {
      if (p(g) < density) {
        const double v = u(g);
        a[(ux(i) * ux(n)) + ux(j)] = v;
        a[(ux(j) * ux(n)) + ux(i)] = v;
      }
    }
  }
  for (Index i = 0; i < n; ++i) {
    double s = 0.0;
    for (Index j = 0; j < n; ++j) {
      s += std::abs(a[(ux(i) * ux(n)) + ux(j)]);
    }
    a[(ux(i) * ux(n)) + ux(i)] = s + 1.0 + p(g);
  }
  return sym_from_dense(n, a);
}

/// Dense SPD Q diag(sv) Q^T with a prescribed spectrum (kappa = max/min),
/// Q a product of Givens rotations: a fully dense SPD with known 2-norm
/// condition.
std::vector<double> spd_with_spectrum(Index n, double kappa, std::uint64_t seed)
{
  const auto un = ux(n);
  auto g = make_rng(seed);
  std::uniform_real_distribution<double> ang(0.0, 6.283185307179586);
  std::vector<double> a(un * un, 0.0);
  for (std::size_t i = 0; i < un; ++i) {
    const double t =
        un > 1 ? static_cast<double>(i) / static_cast<double>(un - 1) : 0.0;
    a[(i * un) + i] = std::pow(kappa, -t);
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
  for (std::size_t i = 0; i < un; ++i) {  // exact symmetry
    for (std::size_t j = 0; j < i; ++j) {
      const double v = 0.5 * (a[(i * un) + j] + a[(j * un) + i]);
      a[(i * un) + j] = v;
      a[(j * un) + i] = v;
    }
  }
  return a;
}

/// nnz(L) of the dense symbolic elimination of P A P^T (the reference of
/// the etree / column count machinery).
std::size_t dense_fill(const SymMat& m, std::span<const Index> perm)
{
  const auto un = ux(m.n());
  const auto a = to_dense(m);
  std::vector<char> s(un * un, 0);
  for (std::size_t i = 0; i < un; ++i) {
    for (std::size_t j = 0; j < un; ++j) {
      s[(i * un) + j] =
          a[(ux(perm[i]) * un) + ux(perm[j])] != 0.0 || i == j ? 1 : 0;
    }
  }
  std::size_t nnz = 0;
  for (std::size_t k = 0; k < un; ++k) {
    for (std::size_t i = k; i < un; ++i) {
      nnz += s[(i * un) + k] != 0 ? 1 : 0;
    }
    for (std::size_t i = k + 1; i < un; ++i) {
      if (s[(i * un) + k] == 0) {
        continue;
      }
      for (std::size_t j = k + 1; j < un; ++j) {
        if (s[(j * un) + k] != 0) {
          s[(i * un) + j] = 1;
        }
      }
    }
  }
  return nnz;
}

}  // namespace

TEST_CASE("chol: names, parsers and option validation")  // NOLINT
{
  CHECK(chol::factorization_name(chol::Factorization::ldlt) == "ldlt");
  CHECK(chol::parse_factorization("LLT") == chol::Factorization::llt);
  CHECK(chol::parse_ordering("amd") == chol::Ordering::amd);
  CHECK(chol::parse_regularization("static_shift")
        == chol::Regularization::static_shift);
  CHECK(chol::parse_pivoting("Rook") == chol::SymmetricPivoting::rook);
  CHECK_FALSE(chol::parse_pivoting("partial").has_value());

  const auto m = grid_laplacian(4, 1.0);
  const auto bad = [&](const chol::Options& o)
  {
    auto s = chol::analyze(m.p, o);
    return !s && s.error().status == Status::invalid;
  };
  CHECK(bad({.pivot_tolerance = -1.0}));
  CHECK(bad({.pivot_tolerance = 1.0}));
  CHECK(bad({.ordering = chol::Ordering::given, .permutation = {0, 1}}));
  CHECK(bad({.permutation = {0}}));
  CHECK(bad({.regularization = chol::Regularization::dynamic,
             .refine_max_iter = 1}));  // llt
  CHECK(bad({.factorization = chol::Factorization::ldlt,
             .regularization = chol::Regularization::dynamic}));  // no refine
  CHECK(bad({.factorization = chol::Factorization::ldlt,
             .regularization = chol::Regularization::dynamic,
             .delta = 0.0,
             .refine_max_iter = 1}));
  CHECK(bad({.pivot_signs = std::vector<std::int8_t>(16, 1)}));  // llt
  CHECK(bad({.factorization = chol::Factorization::ldlt,
             .pivot_signs = std::vector<std::int8_t>(3, 1)}));
  CHECK(bad({.factorization = chol::Factorization::ldlt,
             .pivot_signs = std::vector<std::int8_t>(16, 2)}));
  CHECK(bad({.pivoting = chol::SymmetricPivoting::rook}));  // llt
  CHECK(bad({.factorization = chol::Factorization::ldlt,
             .pivoting = chol::SymmetricPivoting::rook,
             .pivot_threshold = 1.0}));
  CHECK(bad({.refine_max_iter = -1}));
  CHECK(bad({.dense_alpha = std::numeric_limits<double>::infinity()}));

  // an entry of the other triangle
  auto up = chol::analyze(m.p, {.triangle = chol::Triangle::upper});
  REQUIRE_FALSE(up.has_value());
  CHECK(up.error().status == Status::invalid);
  // a malformed pattern
  Pattern broken = m.p;
  broken.col_ptr[1] = 99;
  CHECK_FALSE(chol::analyze(broken).has_value());
}

TEST_CASE("chol: numeric API contracts")  // NOLINT
{
  const auto m = grid_laplacian(5, 1.0);
  auto sym = chol::analyze(m.p);
  REQUIRE(sym.has_value());
  chol::Numeric num(*sym);
  std::vector<double> rhs(ux(m.n()), 1.0);
  CHECK_FALSE(num.solve(rhs).has_value());  // before a factor
  CHECK_FALSE(num.condest(m.v).has_value());
  CHECK_FALSE(num.factor(std::span<const double>(m.v).first(3)).has_value());
  REQUIRE(num.factor(m.v).has_value());
  std::vector<double> short_rhs(3, 1.0);
  CHECK_FALSE(num.solve(short_rhs).has_value());
  REQUIRE(num.refactor(m.v).has_value());
  CHECK(num.stats().factors == 2);  // the failed one counts
  CHECK(num.stats().refactors == 1);
  CHECK(num.fill_nnz() == (*sym)->nnz_l());
  CHECK((*sym)->memory_bytes() > 0);
  CHECK(num.memory_bytes() > num.fill_nnz() * sizeof(double));

  // NaN input: invalid_value at its column, never NaN factors
  auto v = m.v;
  v[5] = std::numeric_limits<double>::quiet_NaN();
  auto r = num.factor(v);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::invalid_value);
  CHECK(r.error().col.has_value());
  CHECK_FALSE(num.factored());

  // moved-from Numeric: nothing usable
  chol::Numeric moved = std::move(num);
  REQUIRE(moved.factor(m.v).has_value());
  CHECK(moved.factored());

  // n = 0
  Pattern empty {.n = 0, .col_ptr = {0}, .row_idx = {}};
  auto se = chol::analyze(empty);
  REQUIRE(se.has_value());
  chol::Numeric ne(*se);
  CHECK(ne.factor(std::vector<double> {}).has_value());
}

TEST_CASE("chol: upper and lower triangles give the same solution")  // NOLINT
{
  const auto m = random_spd(40, 0.1, 7);
  // the upper triangle: transpose of the lower
  std::vector<Triplet> t;
  for (Index j = 0; j < m.n(); ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      t.push_back({.row = j, .col = m.p.row_idx[q], .value = m.v[ux(q)]});
    }
  }
  RawPatternBuilder pb(m.n());
  for (const auto& e : t) {
    pb.add(e.row, e.col);
  }
  IndexVector<Index> slot;
  const auto pu = pb.finish(slot);
  std::vector<double> vu(ux(pu.nnz()));
  for (std::size_t k = 0; k < t.size(); ++k) {
    vu[ux(slot[static_cast<Index>(k)])] = t[k].value;
  }
  auto sl = chol::analyze(m.p);
  auto su = chol::analyze(pu, {.triangle = chol::Triangle::upper});
  REQUIRE(sl.has_value());
  REQUIRE(su.has_value());
  chol::Numeric nl(*sl);
  chol::Numeric nu(*su);
  REQUIRE(nl.factor(m.v).has_value());
  REQUIRE(nu.factor(vu).has_value());
  auto x1 = random_vector(ux(m.n()), 3);
  auto x2 = x1;
  REQUIRE(nl.solve(x1).has_value());
  REQUIRE(nu.solve(x2).has_value());
  for (std::size_t i = 0; i < x1.size(); ++i) {
    CHECK(x1[i] == doctest::Approx(x2[i]).epsilon(1e-12));
  }
}

TEST_CASE("chol: AMD is a permutation and reduces fill")  // NOLINT
{
  for (const Index k : {1, 2, 3, 10, 30}) {
    const auto m = grid_laplacian(k, 1.0);
    const auto order = chol::amd_order(m.p, 10.0);
    REQUIRE(std::cmp_equal(order.size(), m.n()));
    auto sorted = order;
    std::ranges::sort(sorted);
    for (Index i = 0; i < m.n(); ++i) {
      CHECK(sorted[ux(i)] == i);
    }
  }
  const auto m = grid_laplacian(30, 1.0);
  auto nat = chol::analyze(m.p, {.ordering = chol::Ordering::natural});
  auto amd = chol::analyze(m.p);
  REQUIRE(nat.has_value());
  REQUIRE(amd.has_value());
  MESSAGE("grid 30x30: nnz(L) natural " << (*nat)->nnz_l() << ", AMD "
                                        << (*amd)->nnz_l());
  // natural (banded, bandwidth 30) ~ 27k; a minimum degree order ~ 1/2
  CHECK((*amd)->nnz_l() < (*nat)->nnz_l() * 3 / 4);

  // dense rows are postponed: an arrow matrix (one full row)
  std::vector<Triplet> t;
  const Index n = 400;
  for (Index i = 0; i < n; ++i) {
    t.push_back({.row = i, .col = i, .value = 4.0});
    if (i > 0) {
      t.push_back({.row = i, .col = 0, .value = 1.0});
    }
  }
  const auto arrow = sym_from_triplets(n, t);
  Index dense = 0;
  const auto order = chol::amd_order(arrow.p, 10.0, &dense);
  CHECK(dense == 1);
  CHECK(order.back() == 0);
  auto s = chol::analyze(arrow.p);
  REQUIRE(s.has_value());
  CHECK((*s)->nnz_l() == ux((2 * n) - 1));  // no fill at all
}

TEST_CASE(
    "chol: etree and column counts match the dense symbolic fill")  // NOLINT
{
  for (const std::uint64_t seed : {1, 2, 3, 4, 5}) {
    const auto m = random_spd(30, 0.08, seed);
    for (const auto ord : {chol::Ordering::natural, chol::Ordering::amd}) {
      auto s = chol::analyze(m.p, {.ordering = ord});
      REQUIRE(s.has_value());
      CHECK((*s)->nnz_l() == dense_fill(m, (*s)->perm()));
      std::size_t sum = 0;
      for (const Index c : (*s)->col_counts()) {
        sum += ux(c);
      }
      CHECK(sum == (*s)->nnz_l());
      // the etree: parent > child, roots -1
      const auto et = (*s)->etree();
      for (Index k = 0; k < m.n(); ++k) {
        CHECK((et[ux(k)] == -1 || et[ux(k)] > k));
      }
    }
  }
}

TEST_CASE("chol: exact on small dense SPD matrices")  // NOLINT
{
  for (Index n = 1; n <= 12; ++n) {
    for (const std::uint64_t seed : {11, 12}) {
      const auto a = spd_with_spectrum(n, 1e3, seed + ux(n));
      const auto m = sym_from_dense(n, a);
      const auto x_true = random_vector(ux(n), seed);
      for (const auto ord : {chol::Ordering::natural, chol::Ordering::amd}) {
        const auto r = check_solve(m, {.ordering = ord}, x_true);
        REQUIRE(r.factored);
        CHECK(r.berr0 <= 1e3 * k_eps);
        CHECK(r.fwd <= fwd_bound(r.condest));
        // against the dense reference solve
        const auto b = sym_mul(m, x_true);
        const auto xd = dense_solve(n, a, b);
        auto sym = chol::analyze(m.p, {.ordering = ord});
        REQUIRE(sym.has_value());
        chol::Numeric num(*sym);
        REQUIRE(num.factor(m.v).has_value());
        auto x = b;
        REQUIRE(num.solve(x).has_value());
        for (std::size_t i = 0; i < x.size(); ++i) {
          CHECK(std::abs(x[i] - xd[i]) <= 1e-9);
        }
      }
    }
  }
}

TEST_CASE("chol: condest is close to the 1-norm condition")  // NOLINT
{
  for (const double kappa : {1e1, 1e4, 1e8}) {
    const Index n = 10;
    const auto a = spd_with_spectrum(n, kappa, 99);
    const auto m = sym_from_dense(n, a);
    const auto r = check_solve(m, {}, random_vector(ux(n), 1));
    REQUIRE(r.factored);
    // kappa_1 and kappa_2 agree within n
    CHECK(r.condest >= kappa / (10.0 * n));
    CHECK(r.condest <= kappa * 10.0 * n);
  }
}

TEST_CASE("chol: not positive definite is reported at its column")  // NOLINT
{
  SUBCASE("a negative diagonal")
  {
    // diag(4, 3, -1, 2) natural order: pivot 2 fails
    const auto m =
        sym_from_dense(4, {4, 0, 0, 0, 0, 3, 0, 0, 0, 0, -1, 0, 0, 0, 0, 2});
    auto s = chol::analyze(m.p, {.ordering = chol::Ordering::natural});
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::not_positive_definite);
    CHECK(r.error().col.value_of() == 2);
    CHECK_FALSE(num.factored());
  }
  SUBCASE("indefinite through elimination: [[1 2] [2 1]]")
  {
    const auto m = sym_from_dense(2, {1, 2, 2, 1});
    auto s = chol::analyze(m.p, {.ordering = chol::Ordering::natural});
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::not_positive_definite);
    CHECK(r.error().col.value_of() == 1);
    // the factors hold no NaN
    for (const double l : num.l_values()) {
      CHECK(std::isfinite(l));
    }
  }
  SUBCASE("a semidefinite Laplacian (no grounding)")
  {
    const auto m = grid_laplacian(6, 0.0);
    auto s = chol::analyze(m.p);
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    auto r = num.factor(m.v);
    // exact 0 or a roundoff-level pivot: with a tolerance it always fails
    auto st = chol::analyze(m.p, {.pivot_tolerance = 1e-10});
    REQUIRE(st.has_value());
    chol::Numeric nt(*st);
    auto rt = nt.factor(m.v);
    REQUIRE_FALSE(rt.has_value());
    CHECK(rt.error().status == Status::not_positive_definite);
    CHECK(rt.error().col.has_value());
    (void)r;
  }
  SUBCASE("a structurally missing diagonal")
  {
    const auto m = sym_from_triplets(3,
                                     {{.row = 0, .col = 0, .value = 2.0},
                                      {.row = 1, .col = 0, .value = 1.0},
                                      {.row = 2, .col = 2, .value = 1.0}});
    auto s = chol::analyze(m.p, {.ordering = chol::Ordering::natural});
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().col.value_of() == 1);
  }
}

TEST_CASE("chol: ill-conditioning sweep")  // NOLINT
{
  // kappa 1e0..1e14: always factors, berr at roundoff, fwd err bounded
  for (int e = 0; e <= 14; e += 2) {
    const double kappa = std::pow(10.0, e);
    const Index n = 16;
    const auto m = sym_from_dense(n, spd_with_spectrum(n, kappa, 5));
    const auto r = check_solve(m, {.refine_max_iter = 3}, random_vector(16, 4));
    REQUIRE(r.factored);
    CHECK(r.berr <= 1e3 * k_eps);
    CHECK(r.fwd <= fwd_bound(r.condest));
    CHECK(r.stats.last_pivot_ratio > 0.0);
  }
}

TEST_CASE("chol: noise families keep the SPD perturbation bounds")  // NOLINT
{
  // Higham, ASNA 2nd ed., th. 10.3 / 10.4: Cholesky is backward stable
  // with |dA| <= c n eps |L||L^T|; for noise of relative size eta in A
  // (symmetric, keeping SPD) and / or b, ||dx|| / ||x|| <= kappa (eta_A +
  // eta_b) / (1 - kappa eta_A) to first order.
  const auto m0 = grid_laplacian(12, 1.0, 0.05);
  const auto x_true = random_vector(ux(m0.n()), 21);
  const auto b0 = sym_mul(m0, x_true);
  auto g = make_rng(77);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const double eta : {1e-12, 1e-8, 1e-4}) {
    for (int family = 0; family < 3; ++family) {
      auto m = m0;
      auto b = b0;
      const bool noise_a = family != 1;
      const bool noise_b = family != 0;
      if (noise_a) {
        for (auto& v : m.v) {
          v *= 1.0 + (eta * u(g));  // symmetric (one triangle stored)
        }
      }
      if (noise_b) {
        for (auto& v : b) {
          v *= 1.0 + (eta * u(g));
        }
      }
      auto s = chol::analyze(m.p, {.refine_max_iter = 2});
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      auto x = b;
      REQUIRE(num.solve(m.v, x).has_value());
      const double kappa = num.condest(m.v).value_or(1e300);
      const double ea = noise_a ? eta : 0.0;
      const double eb = noise_b ? eta : 0.0;
      double err = 0.0;
      double nx = 0.0;
      for (std::size_t i = 0; i < x.size(); ++i) {
        err = std::max(err, std::abs(x[i] - x_true[i]));
        nx = std::max(nx, std::abs(x_true[i]));
      }
      // 4x slack: entrywise noise of the stored triangle, 1-norm kappa
      const double bound =
          (4.0 * kappa * (ea + eb) / std::max(1.0 - (kappa * ea), 1e-3))
          + fwd_bound(kappa);
      CHECK(err / nx <= bound);
      // the solve itself stays backward stable for the noisy system
      CHECK(chol::backward_error(m.p, chol::Triangle::lower, m.v, x, b)
                .value_or(1.0)
            <= 1e3 * k_eps);
    }
  }
}

TEST_CASE("chol: literature cases (T0)")  // NOLINT
{
  SUBCASE("IEEE 14-bus reduced B")
  {
    const auto m = ieee14_bred();
    const auto r = check_solve(m, {}, random_vector(13, 14));
    REQUIRE(r.factored);
    CHECK(r.berr0 <= 1e3 * k_eps);
    CHECK(r.fwd <= fwd_bound(r.condest));
    MESSAGE("ieee14 Bred: condest " << r.condest << " nnz(L) " << r.nnz_l);
  }
  SUBCASE("grounded grid Laplacians")
  {
    for (const Index k : {5, 20, 50}) {
      const auto m = grid_laplacian(k, 1.0);
      const auto r = check_solve(
          m, {.refine_max_iter = 2}, random_vector(ux(m.n()), ux(k)));
      REQUIRE(r.factored);
      CHECK(r.berr <= 1e3 * k_eps);
      CHECK(r.fwd <= fwd_bound(r.condest));
    }
  }
}

TEST_CASE("chol: same solution as the LU, half the fill")  // NOLINT
{
  for (const Index k : {10, 40}) {
    const auto m = grid_laplacian(k, 1.0, 0.01);
    const auto x_true = random_vector(ux(m.n()), 5);
    const auto b = sym_mul(m, x_true);
    auto cs = chol::analyze(m.p);
    REQUIRE(cs.has_value());
    chol::Numeric cn(*cs);
    REQUIRE(cn.factor(m.v).has_value());
    auto xc = b;
    REQUIRE(cn.solve(xc).has_value());

    // the LU on the same order (static pivots, P A P^T as given)
    auto [fp, fv] = to_full(m);
    const auto perm = (*cs)->perm();
    std::vector<Triplet> t;
    for (Index j = 0; j < fp.n; ++j) {
      for (Index q = fp.col_ptr[j]; q < fp.col_ptr[j + 1]; ++q) {
        t.push_back({.row = fp.row_idx[q], .col = j, .value = fv[ux(q)]});
      }
    }
    std::vector<Index> pinv(perm.size());
    for (std::size_t i = 0; i < perm.size(); ++i) {
      pinv[ux(perm[i])] = static_cast<Index>(i);
    }
    RawPatternBuilder pb(fp.n);
    for (const auto& e : t) {
      pb.add(pinv[ux(e.row)], pinv[ux(e.col)]);
    }
    IndexVector<Index> slot;
    auto pp = pb.finish(slot);
    std::vector<double> pv(ux(pp.nnz()));
    for (std::size_t q = 0; q < t.size(); ++q) {
      pv[ux(slot[static_cast<Index>(q)])] = t[q].value;
    }
    auto ls = analyze(Backend::builtin, pp, {});
    REQUIRE(ls.has_value());
    Numeric ln(*ls);
    REQUIRE(ln.factor(pv).has_value());
    std::vector<double> xl(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
      xl[i] = b[ux(perm[i])];
    }
    REQUIRE(ln.solve(xl).has_value());
    for (std::size_t i = 0; i < b.size(); ++i) {
      CHECK(std::abs(xl[i] - xc[ux(perm[i])]) <= 1e-10);
    }
    const double fill_ratio =
        static_cast<double>(cn.fill_nnz()) / static_cast<double>(ln.fill_nnz());
    const double mem_ratio = static_cast<double>(cn.memory_bytes())
        / static_cast<double>(ln.memory_bytes());
    MESSAGE("grid " << k << ": nnz(L)/nnz(L+U) " << fill_ratio
                    << ", Numeric bytes chol/LU " << mem_ratio);
    CHECK(fill_ratio == doctest::Approx(0.5).epsilon(0.05));
    CHECK(mem_ratio < 0.75);
  }
}

TEST_CASE("chol: threads share one Symbolic")  // NOLINT
{
  const auto m = grid_laplacian(30, 1.0);
  auto sym = chol::analyze(m.p);
  REQUIRE(sym.has_value());
  const chol::SymbolicPtr& shared = *sym;
  constexpr int k_threads = 8;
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
            for (int rep = 0; rep < 20; ++rep) {
              for (Index j = 0; j < m.n(); ++j) {  // per-thread values
                v[ux(m.p.col_ptr[j])] = m.v[ux(m.p.col_ptr[j])]
                    * (1.0 + (0.01 * (t + 1)) + (0.001 * rep));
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
    CHECK(w <= 1e3 * k_eps);
  }
}

}  // namespace gtlu::chol_test
