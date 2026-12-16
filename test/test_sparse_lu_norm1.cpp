// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_norm1.cpp
 * @brief     `estimate_norm1` (<gtlu/condition.hpp>) on operators given
 *            only by their products, and `Numeric::condest` bit for bit
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: the estimate never exceeds ‖B‖1 and is within a factor 3
 * of it on dense random operators; exact on a diagonal; `condest` is
 * ‖A‖1 times the estimate on the Numeric's own solves, bit for bit; the
 * condition of a row / column scaled matrix estimated through the
 * factors of the unscaled one matches the scaled matrix's own
 * `condest`; a failing product ends the iteration (0 when the first
 * fails); invalid arguments are refused and n = 0 gives 0.  The
 * Hager–Higham path (`NormEstimator::hager`, or the block method with
 * t = 1) reproduces gtlu 0.1.0's estimator bit for bit (a verbatim copy
 * of that estimator is the reference below).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/condition.hpp>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_norm1_test
{
using namespace gtlu;

namespace
{

/// A dense n x n operator, row-major
struct Dense
{
  std::size_t n {0};
  std::vector<double> a {};

  [[nodiscard]] double at(std::size_t i, std::size_t j) const
  {
    return a[(i * n) + j];
  }

  /// v <- A v, or A^T v
  void apply(std::span<double> v, bool transpose) const
  {
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        y[i] += (transpose ? at(j, i) : at(i, j)) * v[j];
      }
    }
    std::ranges::copy(y, v.begin());
  }

  [[nodiscard]] double norm1() const
  {
    double m = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        s += std::abs(at(i, j));
      }
      m = std::max(m, s);
    }
    return m;
  }
};

Dense random_dense(std::size_t n, unsigned seed)
{
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Dense d {.n = n, .a = std::vector<double>(n * n)};
  for (auto& v : d.a) {
    v = u(g);
  }
  return d;
}

/// CSC of a dense matrix (every entry stored)
std::pair<Pattern, std::vector<double>> to_csc(const Dense& d)
{
  Pattern p;
  p.n = static_cast<Index>(d.n);
  std::vector<double> values;
  p.col_ptr.push_back(0);
  for (std::size_t j = 0; j < d.n; ++j) {
    for (std::size_t i = 0; i < d.n; ++i) {
      p.row_idx.push_back(static_cast<Index>(i));
      values.push_back(d.at(i, j));
    }
    p.col_ptr.push_back(p.row_idx.size());
  }
  return {std::move(p), std::move(values)};
}

/// The ApplyOperator of a dense matrix
ApplyOperator dense_op(const Dense& d)
{
  return [&d](std::span<double> v, bool transpose)
  {
    d.apply(v, transpose);
    return Status::ok;
  };
}

/// gtlu 0.1.0's estimator (Numeric::condest before condition.hpp, the
/// estimate_norm1 of fc29cbb), kept verbatim as the bit-for-bit
/// reference of the Hager–Higham path
double reference_hager(std::size_t n,
                       const std::function<bool(std::span<double>)>& apply,
                       const std::function<bool(std::span<double>)>& apply_t)
{
  if (n == 0) {
    return 0.0;
  }
  const auto norm1 = [](const std::vector<double>& v)
  {
    double s = 0.0;
    for (const double x : v) {
      s += std::abs(x);
    }
    return s;
  };
  std::vector<double> x(n, 1.0 / static_cast<double>(n));
  std::vector<double> sgn(n, 0.0);
  std::vector<double> z(n, 0.0);
  const auto sign_of = [](double v) { return v >= 0.0 ? 1.0 : -1.0; };
  const auto argmax = [&]
  {
    std::size_t j = 0;
    for (std::size_t i = 1; i < n; ++i) {
      if (std::abs(z[i]) > std::abs(z[j])) {
        j = i;
      }
    }
    return j;
  };
  double est = 0.0;
  if (apply(x)) {
    est = norm1(x);
    for (std::size_t i = 0; i < n; ++i) {
      sgn[i] = z[i] = sign_of(x[i]);
    }
    std::size_t j = 0;
    if (n > 1 && apply_t(z)) {
      j = argmax();
      constexpr int k_max_iter = 5;
      for (int iter = 2; iter <= k_max_iter; ++iter) {
        std::ranges::fill(x, 0.0);
        x[j] = 1.0;
        if (!apply(x)) {
          break;
        }
        const double e = norm1(x);
        bool same = true;
        for (std::size_t i = 0; i < n; ++i) {
          same = same && sign_of(x[i]) == sgn[i];
        }
        if (same || !(e > est)) {
          est = std::max(est, e);
          break;
        }
        est = e;
        for (std::size_t i = 0; i < n; ++i) {
          sgn[i] = z[i] = sign_of(x[i]);
        }
        if (!apply_t(z)) {
          break;
        }
        const std::size_t jlast = j;
        j = argmax();
        if (std::abs(z[jlast]) == std::abs(z[j])) {
          break;
        }
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    x[i] = sign
        * (1.0
           + (static_cast<double>(i)
              / static_cast<double>(std::max<std::size_t>(n - 1, 1))));
  }
  if (apply(x)) {
    est = std::max(est, 2.0 * norm1(x) / (3.0 * static_cast<double>(n)));
  }
  return est;
}

}  // namespace

TEST_CASE("estimate_norm1: Hager–Higham and t = 1 are gtlu 0.1.0 bit for bit")
{
  for (unsigned seed = 1; seed <= 40; ++seed) {
    CAPTURE(seed);
    const auto d = random_dense(1 + (seed % 37), seed);
    const auto ref = reference_hager(
        d.n,
        [&d](std::span<double> v)
        {
          d.apply(v, /*transpose=*/false);
          return true;
        },
        [&d](std::span<double> v)
        {
          d.apply(v, /*transpose=*/true);
          return true;
        });
    const auto hager =
        estimate_norm1(static_cast<Index>(d.n),
                       dense_op(d),
                       NormEstimateOptions {.method = NormEstimator::hager});
    const auto t1 = estimate_norm1(static_cast<Index>(d.n),
                                   dense_op(d),
                                   NormEstimateOptions {
                                       .method = NormEstimator::block,
                                       .block_size = 1,
                                   });
    REQUIRE(hager.status == Status::ok);
    REQUIRE(t1.status == Status::ok);
    CHECK(hager.value == ref);  // bitwise, not Approx
    CHECK(t1.value == ref);
    CHECK(t1.products == hager.products);
  }
}

TEST_CASE("estimate_norm1: condest t = 1 is gtlu 0.1.0 bit for bit")
{
  for (unsigned seed = 1; seed <= 20; ++seed) {
    CAPTURE(seed);
    const auto d = random_dense(1 + (seed % 23), seed + 100);
    const auto [p, values] = to_csc(d);
    auto sym = analyze(Backend::builtin, p, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(values).has_value());
    const double ref =
        d.norm1()
        * reference_hager(
            d.n,
            [&num](std::span<double> v) { return num.solve(v).has_value(); },
            [&num](std::span<double> v)
            { return num.solve_transpose(v).has_value(); });
    const auto member = num.condest(values);
    REQUIRE(member.has_value());
    CHECK(*member == ref);
    const auto t1 = condest(num,
                            values,
                            CondOptions {
                                .estimator = NormEstimator::block,
                                .block_size = 1,
                            });
    REQUIRE(t1.has_value());
    CHECK(t1.value_or(CondEstimate {}).kappa == ref);
  }
}

TEST_CASE("estimate_norm1: a lower bound within a factor 3")
{
  for (unsigned seed = 1; seed <= 20; ++seed) {
    CAPTURE(seed);
    const auto d = random_dense(5 + (seed % 40), seed);
    for (const auto method : {NormEstimator::hager, NormEstimator::block}) {
      const auto est = estimate_norm1(static_cast<Index>(d.n),
                                      dense_op(d),
                                      NormEstimateOptions {.method = method});
      REQUIRE(est.status == Status::ok);
      const double exact = d.norm1();
      CHECK(est.value <= exact * (1.0 + 1e-14));
      CHECK(est.value >= exact / 3.0);
    }
  }
}

TEST_CASE("estimate_norm1: exact on a diagonal")
{
  const std::vector<double> diag {0.5, -7.0, 3.0, 2.5, -0.25, 6.5};
  const ApplyOperator scale = [&diag](std::span<double> v, bool)
  {
    for (std::size_t i = 0; i < v.size(); ++i) {
      v[i] *= diag[i];
    }
    return Status::ok;
  };
  const auto est = estimate_norm1(static_cast<Index>(diag.size()), scale);
  REQUIRE(est.status == Status::ok);
  CHECK(est.value == doctest::Approx(7.0));
}

TEST_CASE("estimate_norm1: condest is ‖A‖1 times it, bit for bit")
{
  const auto d = random_dense(25, 11);
  const auto [p, values] = to_csc(d);
  auto sym = analyze(Backend::builtin, p, Options {});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(values).has_value());
  const auto kappa = num.condest(values);
  REQUIRE(kappa.has_value());
  const auto inv = estimate_norm1(
      p.n,
      [&num](std::span<double> v, bool transpose)
      {
        const auto r = transpose ? num.solve_transpose(v) : num.solve(v);
        return r ? Status::ok : r.error().status;
      },
      NormEstimateOptions {.method = NormEstimator::hager});
  REQUIRE(inv.status == Status::ok);
  CHECK(*kappa == d.norm1() * inv.value);
  CHECK(num.stats().last_condest == *kappa);
}

TEST_CASE("estimate_norm1: condition of a scaled matrix through A's LU")
{
  // S = R A C; S^-1 = C^-1 A^-1 R^-1 applied with the factors of A
  const auto d = random_dense(30, 5);
  std::vector<double> r(d.n);
  std::vector<double> c(d.n);
  for (std::size_t i = 0; i < d.n; ++i) {
    r[i] = std::pow(10.0, static_cast<double>(i % 7) - 3.0);
    c[i] = std::pow(2.0, static_cast<double>(i % 5) - 2.0);
  }
  Dense s = d;
  for (std::size_t i = 0; i < d.n; ++i) {
    for (std::size_t j = 0; j < d.n; ++j) {
      s.a[(i * d.n) + j] *= r[i] * c[j];
    }
  }
  const auto [pa, va] = to_csc(d);
  const auto [ps, vs] = to_csc(s);
  auto syma = analyze(Backend::builtin, pa, Options {});
  auto syms = analyze(Backend::builtin, ps, Options {});
  REQUIRE(syma.has_value());
  REQUIRE(syms.has_value());
  Numeric na(*syma);
  Numeric ns(*syms);
  REQUIRE(na.factor(va).has_value());
  REQUIRE(ns.factor(vs).has_value());
  const auto direct = ns.condest(vs);
  REQUIRE(direct.has_value());
  // S^-1 v = C^-1 A^-1 R^-1 v;  S^-T v = R^-1 A^-T C^-1 v
  const auto inv = estimate_norm1(
      pa.n,
      [&](std::span<double> v, bool transpose)
      {
        const auto& first = transpose ? c : r;
        const auto& last = transpose ? r : c;
        for (std::size_t i = 0; i < v.size(); ++i) {
          v[i] /= first[i];
        }
        const auto res = transpose ? na.solve_transpose(v) : na.solve(v);
        for (std::size_t i = 0; i < v.size(); ++i) {
          v[i] /= last[i];
        }
        return res ? Status::ok : res.error().status;
      },
      NormEstimateOptions {.method = NormEstimator::hager});
  REQUIRE(inv.status == Status::ok);
  CHECK(s.norm1() * inv.value == doctest::Approx(*direct).epsilon(1e-8));
}

TEST_CASE("estimate_norm1: failing products and invalid arguments")
{
  // B = I, the transpose product optionally failing
  const auto op = [](bool fail_plain, bool fail_transpose)
  {
    return ApplyOperator {
        [fail_plain, fail_transpose](std::span<double>, bool transpose)
        {
          const bool fail = transpose ? fail_transpose : fail_plain;
          return fail ? Status::singular : Status::ok;
        }};
  };
  const NormEstimateOptions hager {.method = NormEstimator::hager};
  SUBCASE("the first product fails: 0")
  {
    const auto est = estimate_norm1(4, op(true, false), hager);
    CHECK(est.status == Status::singular);
    CHECK(est.value == 0.0);
    CHECK_FALSE(est.reliable);
  }
  SUBCASE("the transpose fails: the first estimate stays")
  {
    // ‖B x‖1 = 1 for x = (1/n, ...)
    const auto est = estimate_norm1(4, op(false, true), hager);
    CHECK(est.status == Status::singular);
    CHECK(est.value == doctest::Approx(1.0));
    CHECK_FALSE(est.reliable);
  }
  SUBCASE("n = 0")
  {
    const auto est = estimate_norm1(0, op(false, false));
    CHECK(est.status == Status::ok);
    CHECK(est.value == 0.0);
  }
  SUBCASE("invalid")
  {
    CHECK(estimate_norm1(-1, op(false, false)).status == Status::invalid);
    CHECK(estimate_norm1(3, ApplyOperator {}).status == Status::invalid);
  }
}

}  // namespace sparse_lu_norm1_test
