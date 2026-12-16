// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_condition.cpp
 * @brief     Condition number estimators (<gtlu/condition.hpp>)
 *
 * Invariants: every 1-norm estimate is a lower bound of the exact norm
 * (attained by a vector) and exact on a diagonal and for n <= 4; κ∞(A)
 * = κ1(A^T); the Hager–Higham and block estimators stay within 3x of
 * the exact κ1 on Hilbert, Pascal, the Laplacian, Vandermonde and
 * prescribed spectra; the block estimator beats Hager–Higham on the
 * fooling matrix A^-1 = I + θ P + e e_1^T (Hager–Higham stops at
 * 1 + n, off by ~θ / n);
 * κ2 by Lanczos is a lower bound within 2x of the exact σ_1 / σ_n;
 * Skeel's cond(A) and the componentwise numbers are invariant under row
 * scaling while κ1 is not, and the equilibrated κ1 lowers a badly
 * scaled one; the forward error bounds contain the true error;
 * Bischof's ICE gives a lower bound of κ2(U) within a modest factor;
 * the API validates its options and maps a failing solve to rcond 0; a
 * hand-written ConditionOperator (another factorisation) gives the
 * same estimates as the LU's.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/condition.hpp>
#include <gtlu/sparse_lu.hpp>

#include "cond_gallery.hpp"

namespace condition_test
{
using namespace gtlu;
namespace gal = gtlu::gallery;
namespace
{
/// The exact references of a nonsingular matrix (REQUIREd).
[[nodiscard]] gal::Reference ref_of(const gal::Dense& d)
{
  auto r = gal::reference(d);
  REQUIRE(r.has_value());
  return r.value_or(gal::Reference {});
}

/// The value of a result that must be there (REQUIREd).
template<class T>
[[nodiscard]] T ok(Expected<T> r)
{
  REQUIRE(r.has_value());
  return r.value_or(T {});
}

/// A dense matrix factored by the builtin LU (threshold partial
/// pivoting, u = 1: the classic GEPP), with its CSC values.
struct Factored
{
  gal::Csc m;
  Numeric lu;
  bool ok {false};
};

[[nodiscard]] Factored factor_dense(const gal::Dense& d, Options opts = {})
{
  auto m = gal::to_csc(d);
  if (opts == Options {}) {
    opts.pivoting = Pivoting::threshold;
    opts.threshold_u = 1.0;
    opts.pivot_tolerance = 0.0;
  }
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Factored f {.m = std::move(m), .lu = Numeric(*sym)};
  f.ok = f.lu.factor(f.m.values).has_value();
  return f;
}

[[nodiscard]] CondEstimate est(Factored& f, const CondOptions& o = {})
{
  return ok(condest(f.lu, f.m.values, o));
}

/// θ of the fooling matrix (A^-1 = I + θ P + e e_1^T).
constexpr double k_theta = 1e4;

}  // namespace
}  // namespace condition_test

using namespace condition_test;

TEST_CASE("condest: exact on a diagonal, every norm and estimator")  // NOLINT
{
  gal::Dense d(9);
  for (int i = 0; i < 9; ++i) {
    d(i, i) = std::pow(10.0, i - 4);  // 1e-4 .. 1e4
  }
  auto f = factor_dense(d);
  REQUIRE(f.ok);
  for (const auto e : {NormEstimator::hager, NormEstimator::block}) {
    for (const auto nrm : {CondNorm::one, CondNorm::inf}) {
      const auto r = est(f, {.norm = nrm, .estimator = e});
      CHECK(r.kappa == doctest::Approx(1e8));
      CHECK(r.rcond == doctest::Approx(1e-8));
      CHECK(r.norm_a == doctest::Approx(1e4));
      CHECK(r.norm_inv == doctest::Approx(1e4));
      CHECK(r.lower_bound);
    }
  }
  const auto k2 = est(f, {.norm = CondNorm::two});
  CHECK(k2.kappa <= 1e8 * (1 + 1e-12));
  CHECK(k2.kappa >= 1e8 / 2.0);
  // Skeel's cond of a diagonal is 1 (|A^-1| |A| = I)
  const auto sk = est(f, {.norm = CondNorm::inf, .kind = CondKind::skeel});
  CHECK(sk.kappa == doctest::Approx(1.0));
}

TEST_CASE("estimate_norm1: lower bound, block exact for n <= 4")  // NOLINT
{
  for (int n = 1; n <= 4; ++n) {
    auto d = gal::random_dense(n, 0.0, 7U + static_cast<std::uint64_t>(n));
    auto f = factor_dense(d);
    REQUIRE(f.ok);
    const auto ref = ref_of(d);
    // the block method computes every column; Hager–Higham stays the
    // 0.1.0 iteration (bit for bit), a lower bound
    const auto rb = est(f, {.estimator = NormEstimator::block});
    CHECK(rb.kappa == doctest::Approx(ref.kappa1).epsilon(1e-9));
    CHECK(rb.reliable);
    const auto rh = est(f, {.estimator = NormEstimator::hager});
    CHECK(rh.kappa <= ref.kappa1 * (1 + 1e-12));
    CHECK(rh.kappa >= ref.kappa1 / 3.0);
  }
  // random matrices: never above the exact norm
  int within2 = 0;
  int total = 0;
  for (std::uint64_t seed = 1; seed <= 40; ++seed) {
    const int n = 5 + static_cast<int>(seed % 30);
    auto d = gal::random_dense(n, 0.0, seed);
    auto f = factor_dense(d);
    REQUIRE(f.ok);
    const auto ref = ref_of(d);
    for (const auto e : {NormEstimator::hager, NormEstimator::block}) {
      const auto r = est(f, {.estimator = e});
      CHECK(r.kappa <= ref.kappa1 * (1 + 1e-8));
      CHECK(r.kappa >= ref.kappa1 / 10.0);
      within2 += r.kappa >= ref.kappa1 / 2.0 ? 1 : 0;
      ++total;
    }
  }
  CHECK(within2 >= (9 * total) / 10);
}

TEST_CASE("condest: kappa_inf(A) = kappa_1(A^T)")  // NOLINT
{
  auto d = gal::random_dense(25, 0.5, 3);
  gal::Dense dt(25);
  for (int i = 0; i < 25; ++i) {
    for (int j = 0; j < 25; ++j) {
      dt(i, j) = d(j, i);
    }
  }
  auto f = factor_dense(d);
  auto ft = factor_dense(dt);
  REQUIRE(f.ok);
  REQUIRE(ft.ok);
  const auto ref = ref_of(d);
  const auto ri = est(f, {.norm = CondNorm::inf});
  const auto r1t = est(ft, {.norm = CondNorm::one});
  CHECK(ri.norm_a == doctest::Approx(r1t.norm_a));
  CHECK(ri.kappa <= ref.kappa_inf * (1 + 1e-8));
  CHECK(ri.kappa >= ref.kappa_inf / 3.0);
  CHECK(r1t.kappa >= ref.kappa_inf / 3.0);
}

TEST_CASE(
    "condest: Hilbert, Pascal, Laplacian, Vandermonde vs exact")  // NOLINT
{
  struct Case
  {
    const char* name;
    gal::Dense d;
  };
  std::vector<Case> cases;
  for (int n : {4, 6, 8, 10}) {
    cases.push_back({.name = "hilbert", .d = gal::hilbert(n)});
  }
  for (int n : {5, 8, 12}) {
    cases.push_back({.name = "pascal", .d = gal::pascal(n)});
  }
  for (int n : {10, 50, 120}) {
    cases.push_back({.name = "laplacian", .d = gal::laplacian(n)});
  }
  for (int n : {6, 10, 16}) {
    cases.push_back(
        {.name = "vandermonde", .d = gal::vandermonde(n, /*chebyshev=*/false)});
    cases.push_back(
        {.name = "vander_cheb", .d = gal::vandermonde(n, /*chebyshev=*/true)});
  }
  for (auto& c : cases) {
    CAPTURE(c.name);
    CAPTURE(c.d.n);
    auto f = factor_dense(c.d);
    REQUIRE(f.ok);
    const auto ref = ref_of(c.d);
    for (const auto e : {NormEstimator::hager, NormEstimator::block}) {
      const auto r = est(f, {.estimator = e});
      // the factors' A^-1 carries a relative error ~ κ eps
      const double slack = 1.0 + (1e3 * ref.kappa1 * 2.2e-16);
      CHECK(r.kappa <= ref.kappa1 * slack);
      CHECK(r.kappa >= ref.kappa1 / 3.0);
    }
  }
}

TEST_CASE("gallery: closed-form inverses match the dense reference")  // NOLINT
{
  // Hilbert (exact integer inverse) and Pascal: the closed forms against
  // the long-double Gauss–Jordan inverse of the double matrix
  for (int n : {4, 6, 8}) {
    const auto h = gal::hilbert(n);
    const auto closed = gal::reference_from_inverse(h, gal::hilbert_inverse(n));
    const auto dense = ref_of(h);
    // the double H differs from the exact one by eps: κ eps relative
    CHECK(dense.kappa1 == doctest::Approx(closed.kappa1).epsilon(1e-3));
  }
  for (int n : {5, 10}) {
    const auto p = gal::pascal(n);
    const auto closed = gal::reference_from_inverse(p, gal::pascal_inverse(n));
    const auto dense = ref_of(p);
    CHECK(dense.kappa1 == doctest::Approx(closed.kappa1).epsilon(1e-6));
  }
  // the Laplacian's κ2 in closed form against the Jacobi SVD
  CHECK(gal::kappa2(gal::laplacian(30))
        == doctest::Approx(gal::laplacian_kappa2(30)).epsilon(1e-10));
}

TEST_CASE(
    "condest: the block estimator beats Hager–Higham on fooling matrices")  // NOLINT
{
  for (int n : {20, 50, 101}) {
    CAPTURE(n);
    const auto d = gal::hager_fool(n, k_theta);
    auto f = factor_dense(d);
    REQUIRE(f.ok);
    const auto ref = ref_of(d);
    const auto h = est(f, {.estimator = NormEstimator::hager});
    // Hager–Higham stops at ‖A^-1 e_1‖1 = 1 + n γ, the truth ~θ
    CHECK(h.norm_inv == doctest::Approx(1.0 + n).epsilon(1e-6));
    CHECK(h.kappa < ref.kappa1 / 50.0);
    CHECK(h.reliable);  // and it does not know
    for (const int t : {2, 3, 4}) {
      CAPTURE(t);
      const auto b =
          est(f, {.estimator = NormEstimator::block, .block_size = t});
      CHECK(b.kappa <= ref.kappa1 * (1 + 1e-6));
      CHECK(b.kappa >= ref.kappa1 / 3.0);
    }
  }
}

TEST_CASE("condest: Kahan and Cline–Rew matrices")  // NOLINT
{
  std::vector<gal::Dense> ds {
      gal::kahan(10, 1.2),
      gal::kahan(20, 1.2),
      gal::cline_rew_b(1e3),
      gal::cline_rew_c(1e3),
      gal::cline_rew_d(12),
      gal::cline_rew_d(30),
  };
  for (auto& d : ds) {
    CAPTURE(d.n);
    auto f = factor_dense(d);
    REQUIRE(f.ok);
    const auto ref = ref_of(d);
    for (const auto e : {NormEstimator::hager, NormEstimator::block}) {
      const auto r = est(f, {.estimator = e});
      const double slack = 1.0 + (1e3 * ref.kappa1 * 2.2e-16);
      CHECK(r.kappa <= ref.kappa1 * slack);
      CHECK(r.kappa >= ref.kappa1 / 10.0);
    }
  }
}

TEST_CASE("condest: kappa_2 by Lanczos on prescribed spectra")  // NOLINT
{
  for (const auto shape : {gal::Spectrum::geometric,
                           gal::Spectrum::arithmetic,
                           gal::Spectrum::one_small,
                           gal::Spectrum::one_large,
                           gal::Spectrum::random_log})
  {
    for (const double kappa : {1e2, 1e6, 1e10}) {
      CAPTURE(static_cast<int>(shape));
      CAPTURE(kappa);
      const auto p = gal::prescribed(40, kappa, shape, 11);
      auto f = factor_dense(p.a);
      REQUIRE(f.ok);
      const auto r = est(f, {.norm = CondNorm::two});
      const double slack = 1.0 + (1e3 * kappa * 2.2e-16);
      CHECK(r.kappa <= p.kappa2 * slack);
      CHECK(r.kappa >= p.kappa2 / 2.0);
      CHECK(r.solves <= 2 * 12);
      // the 1-norm estimates against the exact inverse
      const auto ref = gal::reference_from_inverse(p.a, p.inverse);
      const auto b = est(f);
      CHECK(b.kappa >= ref.kappa1 / 3.0);
      CHECK(b.kappa <= ref.kappa1 * slack);
    }
  }
  // a full bidiagonalisation (steps >= n) is exact
  const auto p = gal::prescribed(10, 1e4, gal::Spectrum::geometric, 5);
  auto f = factor_dense(p.a);
  REQUIRE(f.ok);
  const auto r = est(f, {.norm = CondNorm::two, .lanczos_steps = 10});
  CHECK(r.kappa == doctest::Approx(p.kappa2).epsilon(1e-6));
  CHECK(r.reliable);
}

TEST_CASE(
    "condest: Skeel and componentwise numbers, row-scaling invariance")  // NOLINT
{
  const auto base = gal::random_dense(30, 0.3, 21);
  const auto scaled = gal::row_scaled(base, 6.0, 4);  // rows by 1e-6..1e6
  auto fb = factor_dense(base);
  auto fs = factor_dense(scaled);
  REQUIRE(fb.ok);
  REQUIRE(fs.ok);
  const auto rb = ref_of(base);
  const auto rs = ref_of(scaled);
  // exact: Skeel is invariant, κ1 is not
  CHECK(rs.skeel == doctest::Approx(rb.skeel).epsilon(1e-8));
  CHECK(rs.kappa1 > 1e3 * rb.kappa1);
  const CondOptions sk {.norm = CondNorm::inf, .kind = CondKind::skeel};
  const auto eb = est(fb, sk);
  const auto es = est(fs, sk);
  CHECK(eb.kappa <= rb.skeel * (1 + 1e-8));
  CHECK(eb.kappa >= rb.skeel / 3.0);
  CHECK(es.kappa <= rs.skeel * (1 + 1e-6));
  CHECK(es.kappa >= rs.skeel / 3.0);
  // the equilibrated κ1 undoes the row scaling (within the base κ's
  // order of magnitude)
  const auto e1 = est(fs);
  const auto eq = est(fs, {.equilibrate = true});
  CHECK(eq.kappa < e1.kappa / 1e3);
  CHECK(eq.kappa < 1e3 * rb.kappa1);
  // Skeel with equilibration: unchanged by the row part
  const auto skq = est(
      fs,
      {.norm = CondNorm::inf, .kind = CondKind::skeel, .equilibrate = true});
  CHECK(skq.kappa > 0.0);

  // mixed / componentwise for a given x, b against the exact inverse
  std::vector<double> x(30);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = 1.0 + static_cast<double>(i % 7);
  }
  std::vector<double> b(30, 0.0);
  multiply(fb.m.pattern, fb.m.values, x, b);
  const auto inv = gal::inverse(base).value_or(std::vector<gal::Real> {});
  REQUIRE(inv.size() == 900);
  std::vector<double> g(30, 0.0);
  for (int i = 0; i < 30; ++i) {
    for (int j = 0; j < 30; ++j) {
      g[static_cast<std::size_t>(i)] +=
          std::abs(base(i, j)) * std::abs(x[static_cast<std::size_t>(j)]);
    }
    g[static_cast<std::size_t>(i)] += std::abs(b[static_cast<std::size_t>(i)]);
  }
  const auto [mixed_abs, comp] = gal::abs_inverse_norms(inv, 30, g, x);
  const double xinf = 7.0;
  const auto m = ok(condest(fb.lu,
                            fb.m.values,
                            {.norm = CondNorm::inf, .kind = CondKind::mixed},
                            x,
                            b));
  CHECK(m.kappa <= (mixed_abs / xinf) * (1 + 1e-8));
  CHECK(m.kappa >= (mixed_abs / xinf) / 3.0);
  const auto c =
      ok(condest(fb.lu,
                 fb.m.values,
                 {.norm = CondNorm::inf, .kind = CondKind::componentwise},
                 x,
                 b));
  CHECK(c.kappa <= comp * (1 + 1e-8));
  CHECK(c.kappa >= comp / 3.0);
  // and the scaled system has the same mixed number (b scaled too)
  std::vector<double> bs(30, 0.0);
  multiply(fs.m.pattern, fs.m.values, x, bs);
  const auto ms = ok(condest(fs.lu,
                             fs.m.values,
                             {.norm = CondNorm::inf, .kind = CondKind::mixed},
                             x,
                             bs));
  CHECK(ms.kappa == doctest::Approx(m.kappa).epsilon(0.5));
}

TEST_CASE("forward_error_bound: the bounds contain the true error")  // NOLINT
{
  for (const double kappa : {1e4, 1e8, 1e12}) {
    CAPTURE(kappa);
    const auto p = gal::prescribed(50, kappa, gal::Spectrum::geometric, 17);
    auto f = factor_dense(p.a);
    REQUIRE(f.ok);
    std::vector<double> xt(50);
    for (std::size_t i = 0; i < xt.size(); ++i) {
      xt[i] = std::sin(static_cast<double>(i) + 0.5);
    }
    // b = A x_true in long double, rounded once
    std::vector<double> b(50, 0.0);
    for (int i = 0; i < 50; ++i) {
      gal::Real s = 0;
      for (int j = 0; j < 50; ++j) {
        s +=
            static_cast<gal::Real>(p.a(i, j)) * xt[static_cast<std::size_t>(j)];
      }
      b[static_cast<std::size_t>(i)] = static_cast<double>(s);
    }
    std::vector<double> x = b;
    REQUIRE(f.lu.solve(x).has_value());
    double err = 0.0;
    double xn = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      err = std::max(err, std::abs(x[i] - xt[i]));
      xn = std::max(xn, std::abs(x[i]));
    }
    const double rel = err / xn;
    const auto fe = ok(forward_error_bound(f.lu, f.m.values, x, b));
    const auto bw = backward_error(f.m.pattern, f.m.values, x, b);
    REQUIRE(bw.has_value());
    CHECK(fe.berr == doctest::Approx(bw.value_or(-1.0)));
    CHECK(fe.normwise == doctest::Approx(fe.berr * fe.cond_mixed));
    // the residual bound (7.31) holds outright; the first-order one up
    // to the b rounding (a backward error of eps in b: the 2x)
    CHECK(rel <= fe.residual_normwise * 3.0);
    CHECK(rel <= 3.0 * std::max(fe.normwise, 2.2e-16 * fe.cond_mixed));
    // and they are not vacuous: within a few orders of the true error
    CHECK(fe.residual_normwise <= 1e4 * std::max(rel, 1e-16));
    CHECK(fe.reliable == (fe.cond_mixed * 10.0 * 2.2e-16 < 1.0));
    CHECK(fe.solves > 0);
  }
}

TEST_CASE("NumericStats: Bischof ICE on the factors")  // NOLINT
{
  // off by default: -1
  {
    auto d = gal::random_dense(20, 2.0, 1);
    auto f = factor_dense(d);
    REQUIRE(f.ok);
    CHECK(f.lu.stats().last_ice_kappa_u == -1.0);
    CHECK(f.lu.stats().last_kappa_hint == -1.0);
  }
  // static order, a diagonally shifted random matrix and a graded one
  for (const double shift : {3.0, 0.2}) {
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
      CAPTURE(shift);
      CAPTURE(seed);
      auto d = gal::random_dense(40, shift, seed);
      auto f = factor_dense(d,
                            Options {
                                .pivot_tolerance = 0.0,
                                .pivoting = Pivoting::threshold,
                                .threshold_u = 1.0,
                                .condition_ice = true,
                            });
      REQUIRE(f.ok);
      const auto& st = f.lu.stats();
      REQUIRE(st.last_ice_kappa_u > 0.0);
      REQUIRE(st.last_ice_kappa_l > 0.0);
      CHECK(st.last_kappa_hint
            == std::max({st.last_ice_kappa_u,
                         st.last_ice_kappa_l,
                         1.0 / st.last_pivot_ratio}));
      // the hint against the true κ2(A): same order of magnitude
      const double k2 = gal::kappa2(d);
      CHECK(st.last_kappa_hint >= k2 / 30.0);
      CHECK(st.last_kappa_hint <= k2 * 3.0);
      // refactor refreshes it
      REQUIRE(f.lu.refactor(f.m.values).has_value());
      CHECK(f.lu.stats().last_ice_kappa_u > 0.0);
    }
  }
}

TEST_CASE(
    "incremental_condition: lower bound of kappa_2 of a triangle")  // NOLINT
{
  // U = Kahan's matrix (upper, the classic case where the diagonal
  // ratio misses the ill-conditioning) and random upper triangles
  std::vector<gal::Dense> us {gal::kahan(15, 1.2), gal::kahan(30, 1.2)};
  for (std::uint64_t seed = 1; seed <= 8; ++seed) {
    auto r = gal::random_dense(25, 0.0, seed);
    for (int i = 0; i < 25; ++i) {
      for (int j = 0; j < i; ++j) {
        r(i, j) = 0.0;
      }
      r(i, i) = 0.5 + std::abs(r(i, i));
    }
    us.push_back(std::move(r));
  }
  for (const auto& u : us) {
    CAPTURE(u.n);
    std::vector<Index> ptr {0};
    std::vector<Index> cols;
    std::vector<double> vals;
    std::vector<double> diag;
    for (int i = 0; i < u.n; ++i) {
      diag.push_back(u(i, i));
      for (int j = i + 1; j < u.n; ++j) {
        if (u(i, j) != 0.0) {
          cols.push_back(j);
          vals.push_back(u(i, j));
        }
      }
      ptr.push_back(static_cast<Index>(cols.size()));
    }
    std::vector<double> work(static_cast<std::size_t>(u.n));
    const auto ice = incremental_condition(
        TriangularRows {
            .n = u.n,
            .ptr = ptr,
            .cols = cols,
            .values = vals,
            .diag = diag,
            .upper = true,
        },
        work);
    const double k2 = gal::kappa2(u);
    CHECK(ice.kappa <= k2 * (1 + 1e-6));
    CHECK(ice.kappa >= k2 / 50.0);
    const auto s = gal::singular_values(u);
    CHECK(ice.sigma_min >= static_cast<double>(s.back()) * (1 - 1e-9));
    CHECK(ice.sigma_max <= static_cast<double>(s.front()) * (1 + 1e-9));
  }
  // Kahan: the pivot ratio misses most of κ2, ICE does not
  const auto k = gal::kahan(30, 1.2);
  double dmin = 1e300;
  double dmax = 0.0;
  for (int i = 0; i < 30; ++i) {
    dmin = std::min(dmin, std::abs(k(i, i)));
    dmax = std::max(dmax, std::abs(k(i, i)));
  }
  CHECK(dmax / dmin < gal::kappa2(k) / 1e3);
  // malformed input: -1, singular: +Inf
  std::vector<double> work(2);
  const std::vector<Index> ptr {0, 0, 0};
  const std::vector<double> zero_diag {1.0, 0.0};
  CHECK(incremental_condition(TriangularRows {.n = 2, .ptr = ptr}, {}).kappa
        == -1.0);
  CHECK(incremental_condition(
            TriangularRows {.n = 2, .ptr = ptr, .diag = zero_diag}, work)
            .kappa
        == std::numeric_limits<double>::infinity());
}

namespace condition_test
{
namespace
{
/// Another factorisation behind the interface: a dense LU with partial
/// pivoting written here (what a Cholesky / QR / banded branch does).
class DenseLuOperator final : public CscConditionOperator
{
public:
  explicit DenseLuOperator(const gal::Csc& m)
      : CscConditionOperator(m.pattern, m.values)
      , m_n_(m.pattern.n)
      , m_lu_(gal::from_csc(m.pattern, m.values).a)
      , m_piv_(static_cast<std::size_t>(m_n_))
  {
    const auto n = static_cast<std::size_t>(m_n_);
    for (std::size_t k = 0; k < n; ++k) {
      std::size_t p = k;
      for (std::size_t i = k + 1; i < n; ++i) {
        if (std::abs(at(i, k)) > std::abs(at(p, k))) {
          p = i;
        }
      }
      m_piv_[k] = p;
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(at(k, j), at(p, j));
      }
      for (std::size_t i = k + 1; i < n; ++i) {
        at(i, k) /= at(k, k);
        for (std::size_t j = k + 1; j < n; ++j) {
          at(i, j) -= at(i, k) * at(k, j);
        }
      }
    }
  }
  [[nodiscard]] Status solve(std::span<double> x, bool transpose) override
  {
    ++m_solves_;
    const auto n = static_cast<std::size_t>(m_n_);
    if (m_fail_) {
      return Status::singular;
    }
    if (!transpose) {
      for (std::size_t k = 0; k < n; ++k) {
        std::swap(x[k], x[m_piv_[k]]);
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
          x[i] -= at(i, j) * x[j];
        }
      }
      for (std::size_t i = n; i-- > 0;) {
        for (std::size_t j = i + 1; j < n; ++j) {
          x[i] -= at(i, j) * x[j];
        }
        x[i] /= at(i, i);
      }
      return Status::ok;
    }
    // A^T = U^T L^T P
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        x[i] -= at(j, i) * x[j];
      }
      x[i] /= at(i, i);
    }
    for (std::size_t i = n; i-- > 0;) {
      for (std::size_t j = i + 1; j < n; ++j) {
        x[i] -= at(j, i) * x[j];
      }
    }
    for (std::size_t k = n; k-- > 0;) {
      std::swap(x[k], x[m_piv_[k]]);
    }
    return Status::ok;
  }
  [[nodiscard]] int solves() const noexcept { return m_solves_; }
  void set_fail(bool failing) noexcept { m_fail_ = failing; }

private:
  int m_solves_ {0};
  bool m_fail_ {false};
  [[nodiscard]] double& at(std::size_t i, std::size_t j)
  {
    return m_lu_[(i * static_cast<std::size_t>(m_n_)) + j];
  }
  Index m_n_;
  std::vector<double> m_lu_;
  std::vector<std::size_t> m_piv_;
};
}  // namespace
}  // namespace condition_test

TEST_CASE("ConditionOperator: another factorisation, same estimates")  // NOLINT
{
  const auto d = gal::random_dense(35, 0.1, 99);
  auto f = factor_dense(d);
  REQUIRE(f.ok);
  DenseLuOperator op(f.m);
  for (const auto nrm : {CondNorm::one, CondNorm::inf, CondNorm::two}) {
    const CondOptions o {.norm = nrm};
    const auto a = ok(condest(op, o));
    const auto b = ok(condest(f.lu, f.m.values, o));
    CHECK(a.kappa == doctest::Approx(b.kappa).epsilon(1e-6));
    CHECK(a.solves == b.solves);
  }
  CHECK(op.solves() > 0);
  // the generic forward error bound on it
  std::vector<double> x(35, 1.0);
  std::vector<double> rhs(35, 0.0);
  op.multiply(x, rhs, /*transpose=*/false);
  const auto fe = ok(forward_error_bound(op, x, rhs));
  CHECK(fe.berr < 1e-14);
  // a failing solve: κ = +Inf, rcond 0, not an error
  op.set_fail(/*failing=*/true);
  const auto s = ok(condest(op));
  CHECK(s.kappa == std::numeric_limits<double>::infinity());
  CHECK(s.rcond == 0.0);
  CHECK_FALSE(s.reliable);
  // equilibrate works on any CSC operator
  op.set_fail(/*failing=*/false);
  const auto q = ok(condest(op, {.equilibrate = true}));
  CHECK(q.kappa > 0.0);
}

TEST_CASE("condest API: options, errors, rcond, determinism")  // NOLINT
{
  const auto d = gal::random_dense(12, 0.5, 5);
  auto f = factor_dense(d);
  REQUIRE(f.ok);
  auto& lu = f.lu;
  const auto& v = f.m.values;
  CHECK_FALSE(condest(lu, v, {.block_size = 0}).has_value());
  CHECK_FALSE(condest(lu, v, {.block_size = 17}).has_value());
  CHECK_FALSE(condest(lu, v, {.max_iter = 1}).has_value());
  CHECK_FALSE(condest(lu, v, {.lanczos_steps = 1}).has_value());
  CHECK_FALSE(condest(lu, v, {.lanczos_tol = -1.0}).has_value());
  // componentwise kinds are inf-norm quantities
  auto bad = condest(lu, v, {.kind = CondKind::skeel});
  REQUIRE_FALSE(bad.has_value());
  CHECK(bad.error().status == Status::invalid);
  // mixed needs x
  CHECK_FALSE(condest(lu, v, {.norm = CondNorm::inf, .kind = CondKind::mixed})
                  .has_value());
  std::vector<double> x3(3, 1.0);
  CHECK_FALSE(
      condest(lu, v, {.norm = CondNorm::inf, .kind = CondKind::skeel}, x3)
          .has_value());
  // wrong value count, unfactored
  CHECK_FALSE(condest(lu, std::vector<double> {1.0}).has_value());
  Numeric fresh(lu.symbolic());
  CHECK_FALSE(condest(fresh, v).has_value());
  CHECK_FALSE(rcond(fresh, v).has_value());
  std::vector<double> x(12, 1.0);
  CHECK_FALSE(forward_error_bound(fresh, v, x, x).has_value());
  CHECK_FALSE(forward_error_bound(lu, v, x3, x).has_value());
  CHECK_FALSE(
      forward_error_bound(lu, v, x, x, {.equilibrate = true}).has_value());
  // rcond = 1 / κ
  const auto k = est(f);
  CHECK(rcond(lu, v).value_or(-1.0) == doctest::Approx(1.0 / k.kappa));
  // deterministic for a seed; the member condest is Hager–Higham
  CHECK(est(f).kappa == k.kappa);
  CHECK(est(f, {.block_size = 4}).kappa > 0.0);
  const auto hh = est(f, {.estimator = NormEstimator::hager});
  CHECK(lu.condest(v).value_or(-1.0) == hh.kappa);
  CHECK(lu.stats().last_condest == hh.kappa);
  // names
  CHECK(norm_estimator_name(NormEstimator::block) == "block");
  CHECK(cond_norm_name(CondNorm::two) == "two");
  CHECK(cond_kind_name(CondKind::componentwise) == "componentwise");
  // n = 0: κ 0, rcond 1
  Pattern empty;
  empty.col_ptr.push_back(0);
  auto sym0 = analyze(Backend::builtin, empty, {});
  REQUIRE(sym0.has_value());
  Numeric lu0(*sym0);
  REQUIRE(lu0.factor(std::vector<double> {}).has_value());
  const auto r0 = ok(condest(lu0, std::vector<double> {}));
  CHECK(r0.kappa == 0.0);
  CHECK(r0.rcond == 1.0);
}
