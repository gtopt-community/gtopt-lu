// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/dense_svd.hpp>
#include <gtlu/partial_svd.hpp>

#include "support/svd_cases.hpp"

using namespace gtlu;

namespace
{

/// A dense matrix as a LinearMap (rectangular).
class DenseMap final : public LinearMap
{
public:
  explicit DenseMap(const gtlu_svd::Dense& a)
      : m_a_(&a)
  {
  }
  [[nodiscard]] Index rows() const noexcept override { return m_a_->rows; }
  [[nodiscard]] Index cols() const noexcept override { return m_a_->cols; }
  [[nodiscard]] Expected<> apply(std::span<const double> x,
                                 std::span<double> y) override
  {
    const auto r = gtlu_svd::matvec(*m_a_, x, /*trans=*/false);
    std::ranges::copy(r, y.begin());
    return {};
  }
  [[nodiscard]] Expected<> apply_transpose(std::span<const double> x,
                                           std::span<double> y) override
  {
    const auto r = gtlu_svd::matvec(*m_a_, x, /*trans=*/true);
    std::ranges::copy(r, y.begin());
    return {};
  }

private:
  const gtlu_svd::Dense* m_a_;
};

/// A map whose products fail.
class FailingMap final : public LinearMap
{
public:
  [[nodiscard]] Index rows() const noexcept override { return 4; }
  [[nodiscard]] Index cols() const noexcept override { return 4; }
  [[nodiscard]] Expected<> apply(std::span<const double> /*x*/,
                                 std::span<double> /*y*/) override
  {
    return std::unexpected(Error {
        .status = Status::failed,
        .col = {},
        .message = "boom",
    });
  }
  [[nodiscard]] Expected<> apply_transpose(std::span<const double> x,
                                           std::span<double> y) override
  {
    return apply(x, y);
  }
};

}  // namespace

TEST_CASE("partial_svd: sparse prescribed spectra against Jacobi")  // NOLINT
{
  using namespace gtlu_svd;
  for (const Spectrum sp : all_spectra) {
    for (const double kappa : {1e2, 1e6, 1e10}) {
      CAPTURE(spectrum_name(sp));
      CAPTURE(kappa);
      SvdCase c;
      c.n = 150;
      c.kappa = kappa;
      c.spectrum = sp;
      c.seed = 3;
      const Sparse s = make_case(c);
      const Square q = to_square(s);
      const auto ref_opt = full_svd(to_dense(s));
      REQUIRE(ref_opt.has_value());
      const DenseSvd ref = ref_opt.value_or(DenseSvd {});
      auto est = kappa2_estimate(q.pattern, q.values);
      REQUIRE(est.has_value());
      CHECK_FALSE(est->singular);
      CHECK(est->largest.converged);
      CHECK(est->smallest.converged);
      CHECK(est->largest.sigma
            == doctest::Approx(ref.sigma_max()).epsilon(1e-9));
      // σ_min through the LU: relative error ~ κ eps on top of the
      // Lanczos tolerance
      CHECK(
          est->smallest.sigma
          == doctest::Approx(ref.sigma_min()).epsilon(1e-9 + (1e-14 * kappa)));
      CHECK(est->kappa2
            == doctest::Approx(ref.kappa2()).epsilon(1e-8 + (1e-14 * kappa)));
      // a lower bound of κ2 (Ritz values interlace), up to rounding
      CHECK(est->kappa2 <= ref.kappa2() * (1.0 + 1e-8 + (1e-14 * kappa)));
    }
  }
}

TEST_CASE("partial_svd: rectangular map and the Gram inverse")  // NOLINT
{
  using namespace gtlu_svd;
  Rng rng(2);
  const Index m = 90;
  const Index n = 60;
  const auto sig = make_spectrum(Spectrum::random_log, n, 1e5, rng);
  const auto p = prescribed_dense(m, n, sig, 8);
  DenseMap a(p.a);
  auto top = largest_singular_value(a);
  REQUIRE(top.has_value());
  CHECK(top->converged);
  CHECK(top->sigma == doctest::Approx(1.0).epsilon(1e-9));
  // (A^T A)^-1 = V Σ^-2 V^T built densely: σ_min = 1 / sqrt(σ_max)
  Dense g = Dense::zeros(n, n);
  for (Index l = 0; l < n; ++l) {
    const double w = 1.0
        / (sig[static_cast<std::size_t>(l)] * sig[static_cast<std::size_t>(l)]);
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < n; ++i) {
        g(i, j) += p.v(i, l) * w * p.v(j, l);
      }
    }
  }
  DenseMap gi(g);
  auto low = smallest_singular_value(gi, {}, InverseKind::gram);
  REQUIRE(low.has_value());
  CHECK(low->sigma == doctest::Approx(1e-5).epsilon(1e-8));
  // the factor kind on V Σ^-1 (σ(B^-1) = 1 / σ(A))
  Dense f = Dense::zeros(n, n);
  for (Index l = 0; l < n; ++l) {
    const double w = 1.0 / sig[static_cast<std::size_t>(l)];
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < n; ++i) {
        f(i, j) += p.v(i, l) * w * p.v(j, l);
      }
    }
  }
  DenseMap fi(f);
  auto low2 = smallest_singular_value(fi);
  REQUIRE(low2.has_value());
  CHECK(low2->sigma == doctest::Approx(1e-5).epsilon(1e-8));
}

TEST_CASE("partial_svd: edge cases")  // NOLINT
{
  using namespace gtlu_svd;
  SUBCASE("zero matrix")
  {
    const Dense z = Dense::zeros(5, 3);
    DenseMap a(z);
    auto e = largest_singular_value(a);
    REQUIRE(e.has_value());
    CHECK(e->sigma == 0.0);
    CHECK(e->converged);
  }
  SUBCASE("tiny matrix: exact after min(m, n) steps")
  {
    Dense d = Dense::zeros(3, 2);
    d(0, 0) = 3.0;
    d(1, 0) = 4.0;
    d(2, 1) = 2.0;
    DenseMap a(d);
    auto e = largest_singular_value(a);
    REQUIRE(e.has_value());
    CHECK(e->converged);
    CHECK(e->sigma == doctest::Approx(5.0).epsilon(1e-14));
    CHECK(e->steps <= 2);
  }
  SUBCASE("identity: breakdown at step 1")
  {
    const Dense d = Dense::identity(50);
    DenseMap a(d);
    auto e = largest_singular_value(a);
    REQUIRE(e.has_value());
    CHECK(e->converged);
    CHECK(e->sigma == doctest::Approx(1.0).epsilon(1e-14));
    CHECK(e->steps == 1);
  }
  SUBCASE("singular sparse matrix")
  {
    SvdCase c;
    c.n = 40;
    c.kappa = 1e3;
    c.rank = 30;
    const Square q = to_square(make_case(c));
    auto est = kappa2_estimate(q.pattern, q.values);
    REQUIRE(est.has_value());
    // exact zeros rotated in floating point are not exactly singular:
    // either the LU sees an exact zero pivot or σ_min is at roundoff
    CHECK((est->singular || est->ill_conditioned || est->kappa2 > 1e12));
    CHECK(est->kappa2_lower_bound >= 1e12);
    CHECK_FALSE((est->singular && est->ill_conditioned));
  }
  SUBCASE("pivot_tolerance: a looser τ rejects what the default accepts")
  {
    // [[1, 1], [1, 1 + 1e-11]]: κ2 ≈ 4e11, last pivot 1e-11 relative
    RawPatternBuilder pb(2);
    for (Index j = 0; j < 2; ++j) {
      for (Index i = 0; i < 2; ++i) {
        std::ignore = pb.add(i, j);
      }
    }
    IndexVector<Index> slot;
    const auto pat = pb.finish(slot);
    std::vector<double> v(4, 1.0);
    v[static_cast<std::size_t>(slot[Index {3}])] = 1.0 + 1e-11;
    auto def = kappa2_estimate(pat, v);
    REQUIRE(def.has_value());
    CHECK_FALSE(def->ill_conditioned);
    CHECK(def->kappa2 == doctest::Approx(4e11).epsilon(1e-3));
    auto loose = kappa2_estimate(pat, v, {}, 1e-10);
    REQUIRE(loose.has_value());
    CHECK(loose->ill_conditioned);
    CHECK(loose->kappa2_lower_bound == doctest::Approx(1e10));
  }
  SUBCASE("exactly singular: a zero column")
  {
    RawPatternBuilder pb(3);
    for (Index i = 0; i < 3; ++i) {
      std::ignore = pb.add(i, i);
    }
    IndexVector<Index> slot;
    const auto pat = pb.finish(slot);
    const std::vector<double> v {1.0, 0.0, 2.0};
    auto est = kappa2_estimate(pat, v);
    REQUIRE(est.has_value());
    CHECK(est->singular);
    CHECK_FALSE(est->ill_conditioned);
    CHECK(std::isinf(est->kappa2));
    CHECK(std::isinf(est->kappa2_lower_bound));
  }
  SUBCASE("ill-conditioned, not singular: a pivot under the tolerance")
  {
    // [[1, 1], [1, 1 + δ]], δ = 1e-14: the last pivot δ fails the
    // relative test against its row (|d| <= τ · 1) though A is
    // nonsingular, κ2 ≈ 4/δ
    RawPatternBuilder pb(2);
    for (Index j = 0; j < 2; ++j) {
      for (Index i = 0; i < 2; ++i) {
        std::ignore = pb.add(i, j);
      }
    }
    IndexVector<Index> slot;
    const auto pat = pb.finish(slot);
    std::vector<double> v(4, 1.0);
    // entry (1, 1), the 4th added
    v[static_cast<std::size_t>(slot[Index {3}])] = 1.0 + 1e-14;
    auto est = kappa2_estimate(pat, v);
    REQUIRE(est.has_value());
    CHECK_FALSE(est->singular);
    CHECK(est->ill_conditioned);
    CHECK(std::isfinite(est->kappa2_lower_bound));
    CHECK(est->kappa2_lower_bound
          == doctest::Approx(
              1.0
              / std::max(k_kappa2_pivot_tolerance,
                         1e3 * std::numeric_limits<double>::epsilon())));
  }
  SUBCASE("well conditioned: the lower bound is the estimate")
  {
    RawPatternBuilder pb(3);
    for (Index i = 0; i < 3; ++i) {
      std::ignore = pb.add(i, i);
    }
    IndexVector<Index> slot;
    const auto pat = pb.finish(slot);
    const std::vector<double> v {1.0, 0.25, 2.0};
    auto est = kappa2_estimate(pat, v);
    REQUIRE(est.has_value());
    CHECK_FALSE(est->singular);
    CHECK_FALSE(est->ill_conditioned);
    CHECK(est->kappa2 == doctest::Approx(8.0));
    CHECK(est->kappa2_lower_bound == doctest::Approx(est->kappa2));
  }
  SUBCASE("bad options, failing map, size mismatch")
  {
    const Dense d = Dense::identity(4);
    DenseMap a(d);
    CHECK(largest_singular_value(a, {.max_steps = 0}).error().status
          == Status::invalid);
    CHECK(largest_singular_value(a, {.tolerance = 0.0}).error().status
          == Status::invalid);
    FailingMap f;
    CHECK(largest_singular_value(f).error().status == Status::failed);
    RawPatternBuilder pb(2);
    std::ignore = pb.add(0, 0);
    std::ignore = pb.add(1, 1);
    IndexVector<Index> slot;
    const auto pat = pb.finish(slot);
    CHECK(kappa2_estimate(pat, std::vector<double> {1.0}).error().status
          == Status::invalid);
  }
}
