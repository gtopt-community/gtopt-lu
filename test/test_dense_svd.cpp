// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/dense_svd.hpp>

#include "support/svd_cases.hpp"

using namespace gtlu;

namespace
{

constexpr double eps = std::numeric_limits<double>::epsilon();

/// max |(X^T X − I)_ij| over the k columns of the m x k matrix x.
double orthogonality(const std::vector<double>& x, std::size_t m, std::size_t k)
{
  double worst = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      double s = 0.0;
      for (std::size_t r = 0; r < m; ++r) {
        s += x[(i * m) + r] * x[(j * m) + r];
      }
      worst = std::max(worst, std::abs(s - (i == j ? 1.0 : 0.0)));
    }
  }
  return worst;
}

/// max |A − U Σ V^T| / σ_max.
double reconstruction(const gtlu_svd::Dense& a, const DenseSvd& s)
{
  const auto m = static_cast<std::size_t>(a.rows);
  const auto n = static_cast<std::size_t>(a.cols);
  double worst = 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < m; ++i) {
      double v = 0.0;
      for (std::size_t l = 0; l < s.sigma.size(); ++l) {
        v += s.u[(l * m) + i] * s.sigma[l] * s.v[(l * n) + j];
      }
      worst = std::max(worst, std::abs(v - a.a[(j * m) + i]));
    }
  }
  return worst / std::max(s.sigma_max(), 1e-300);
}

}  // namespace

TEST_CASE("dense_svd: small exact cases")  // NOLINT
{
  SUBCASE("2x2 analytic")
  {
    // [[3, 0], [4, 5]]: σ = sqrt(45), sqrt(5)
    const std::vector<double> a {3.0, 4.0, 0.0, 5.0};
    auto s = dense_svd(2, 2, a);
    REQUIRE(s.has_value());
    CHECK(s->sigma[0] == doctest::Approx(std::sqrt(45.0)).epsilon(1e-15));
    CHECK(s->sigma[1] == doctest::Approx(std::sqrt(5.0)).epsilon(1e-15));
    CHECK(s->kappa2() == doctest::Approx(3.0).epsilon(1e-15));
    CHECK(s->rank() == 2);
  }
  SUBCASE("diagonal, unsorted, negative")
  {
    const std::vector<double> a {-2.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.5};
    auto s = dense_svd(3, 3, a, {.compute_u = true, .compute_v = true});
    REQUIRE(s.has_value());
    CHECK(s->sigma == std::vector<double> {7.0, 2.0, 0.5});
    CHECK(s->sweeps == 1);
    CHECK(s->rotations == 0);
  }
  SUBCASE("zero and empty")
  {
    const std::vector<double> z(12, 0.0);
    auto s = dense_svd(4, 3, z, {.compute_u = true, .compute_v = true});
    REQUIRE(s.has_value());
    CHECK(s->sigma == std::vector<double>(3, 0.0));
    CHECK(s->rank() == 0);
    CHECK(std::isinf(s->kappa2()));
    auto e = dense_svd(0, 5, std::vector<double> {});
    REQUIRE(e.has_value());
    CHECK(e->sigma.empty());
    CHECK(e->kappa2() == 1.0);
    CHECK(e->rank() == 0);
  }
  SUBCASE("rank one")
  {
    // u v^T, ‖u‖ = 3, ‖v‖ = 5: σ = (15, 0, 0)
    const std::vector<double> u {1.0, 2.0, 2.0, 0.0};
    const std::vector<double> v {3.0, 4.0, 0.0};
    std::vector<double> a(12);
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t i = 0; i < 4; ++i) {
        a[(j * 4) + i] = u[i] * v[j];
      }
    }
    auto s = dense_svd(4, 3, a, {.compute_u = true, .compute_v = true});
    REQUIRE(s.has_value());
    CHECK(s->sigma[0] == doctest::Approx(15.0).epsilon(1e-15));
    CHECK(s->sigma[1] <= 1e-14);
    CHECK(s->rank() == 1);
    // the minimum-norm solution of u v^T x = u: x = v / ‖v‖² · ‖u‖²/‖u‖²
    auto x = s->solve(u);
    REQUIRE(x.has_value());
    CHECK((*x)[0] == doctest::Approx(3.0 / 25.0).epsilon(1e-14));
    CHECK((*x)[1] == doctest::Approx(4.0 / 25.0).epsilon(1e-14));
    CHECK(std::abs((*x)[2]) <= 1e-15);
  }
}

TEST_CASE("dense_svd: invalid input")  // NOLINT
{
  const std::vector<double> a {1.0, 2.0, 3.0, 4.0};
  CHECK(dense_svd(2, 3, a).error().status == Status::invalid);
  CHECK(dense_svd(-1, 2, a).error().status == Status::invalid);
  std::vector<double> bad = a;
  bad[2] = std::numeric_limits<double>::quiet_NaN();
  CHECK(dense_svd(2, 2, bad).error().status == Status::invalid);
  bad[2] = std::numeric_limits<double>::infinity();
  CHECK(dense_svd(2, 2, bad).error().status == Status::invalid);
  CHECK(dense_svd(2, 2, a, {.tolerance = 1.0}).error().status
        == Status::invalid);
  CHECK(dense_svd(2, 2, a, {.tolerance = -1.0}).error().status
        == Status::invalid);
  CHECK(dense_svd(2, 2, a, {.max_sweeps = 0}).error().status
        == Status::invalid);
  // solve needs U and V
  auto s = dense_svd(2, 2, a);
  REQUIRE(s.has_value());
  CHECK(s->solve(std::vector<double> {1.0, 1.0}).error().status
        == Status::invalid);
  // a non-converging budget
  gtlu_svd::Rng rng(3);
  std::vector<double> r(400);
  for (double& v : r) {
    v = rng.uniform();
  }
  CHECK(dense_svd(20, 20, r, {.max_sweeps = 1}).error().status
        == Status::failed);
}

TEST_CASE("dense_svd: prescribed spectra, tall and wide")  // NOLINT
{
  using namespace gtlu_svd;
  Rng rng(7);
  for (const auto& [m, n] :
       {std::pair {60, 40}, std::pair {40, 60}, std::pair {50, 50}})
  {
    for (const Spectrum sp : all_spectra) {
      // both the QR-preconditioned and the plain Jacobi
      const bool pre = static_cast<int>(sp) % 2 == 0;
      CAPTURE(pre);
      CAPTURE(m);
      CAPTURE(n);
      CAPTURE(spectrum_name(sp));
      const Index k = std::min(m, n);
      const auto sig = make_spectrum(sp, k, 1e8, rng);
      const auto p = prescribed_dense(m, n, sig, 11);
      auto s = dense_svd(m,
                         n,
                         p.a.a,
                         {
                             .compute_u = true,
                             .compute_v = true,
                             .qr_precondition = pre,
                         });
      REQUIRE(s.has_value());
      CHECK(s->sweeps <= 20);
      // backward stable: |σ_i − σ̂_i| <= c eps σ_max (Weyl)
      for (std::size_t i = 0; i < sig.size(); ++i) {
        CHECK(std::abs(s->sigma[i] - sig[i]) <= 200.0 * eps);
      }
      CHECK(orthogonality(
                s->v, static_cast<std::size_t>(n), static_cast<std::size_t>(k))
            <= 200.0 * eps);
      CHECK(orthogonality(
                s->u, static_cast<std::size_t>(m), static_cast<std::size_t>(k))
            <= 1000.0 * eps);
      CHECK(reconstruction(p.a, *s) <= 200.0 * eps);
      CHECK(std::ranges::is_sorted(s->sigma, std::greater<> {}));
    }
  }
}

TEST_CASE("dense_svd: high relative accuracy on graded columns")  // NOLINT
{
  // A = Q D, Q with orthonormal columns, D = diag(1 .. 1e-40): the
  // singular values are exactly |d_i| (up to the rounding of Q), the
  // case where Jacobi keeps full relative accuracy (Demmel–Veselić) and
  // an SVD with absolute error eps σ_max would lose every tiny one
  using namespace gtlu_svd;
  Rng rng(5);
  const Index m = 30;
  const Index n = 20;
  const Dense q = random_orthogonal(m, rng);
  Dense a = Dense::zeros(m, n);
  std::vector<double> d(static_cast<std::size_t>(n));
  for (Index j = 0; j < n; ++j) {
    d[static_cast<std::size_t>(j)] = std::pow(10.0, -2.0 * j);
    for (Index i = 0; i < m; ++i) {
      a(i, j) = q(i, j) * d[static_cast<std::size_t>(j)];
    }
  }
  auto s = dense_svd(m, n, a.a);
  REQUIRE(s.has_value());
  for (std::size_t j = 0; j < d.size(); ++j) {
    CAPTURE(j);
    CHECK(std::abs(s->sigma[j] - d[j]) <= 100.0 * eps * d[j]);
  }
  CHECK(s->kappa2() == doctest::Approx(1e38).epsilon(1e-12));
}

TEST_CASE("dense_svd: minimum-norm solve against the COD")  // NOLINT
{
  using namespace gtlu_svd;
  Rng rng(9);
  const Index m = 40;
  const Index n = 30;
  const auto sig = make_spectrum(Spectrum::geometric, n, 1e5, rng, 20);
  const auto p = prescribed_dense(m, n, sig, 4);
  std::vector<double> b(static_cast<std::size_t>(m));
  for (double& v : b) {
    v = rng.normal();
  }
  const auto s = full_svd(p.a).value_or(DenseSvd {});
  CHECK(s.rank() == 20);
  const auto x = s.solve(b).value_or(std::vector<double> {});
  REQUIRE(x.size() == 30);
  const auto f = householder_qr(p.a, /*pivot=*/true);
  const auto y = cod_solve(p.a, b, 40.0 * eps * std::abs(f.qr(0, 0)));
  CHECK(rel_err(x, y) <= 1e-9);
}

TEST_CASE("dense_svd: rank-deficient sparse case converges")  // NOLINT
{
  // the exact zeros of Σ, rotated, leave columns at the underflow scale
  // (‖g‖ ~ 1e-157): zeta² overflowed and the rotation became the
  // identity, sweep after sweep (found by gtlu_svd_ref on
  // svd/geometric_n200_rank150)
  using namespace gtlu_svd;
  SvdCase c;
  c.n = 200;
  c.kappa = 1e6;
  c.rank = 150;
  c.seed = 1;
  const Dense d = to_dense(make_case(c));
  auto s = dense_svd(d.rows, d.cols, d.a);
  REQUIRE(s.has_value());
  CHECK(s->rank() == 150);
  CHECK(s->sigma_max() == doctest::Approx(1.0).epsilon(1e-12));
  CHECK(s->sigma[149] == doctest::Approx(1e-6).epsilon(1e-8));
}
