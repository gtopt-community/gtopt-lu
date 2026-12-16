// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_threshold_retry.cpp
 * @brief     Threshold pivoting: compounded growth at u < 1, the u = 1
 *            retry, and explicit zeros in the pattern
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The real 2n form of a shifted circulant (n = 256, σ = 3.5 + 0.5i)
 * eliminated in a ring order at u = 0.1 grows U by ~1e15 (multipliers
 * up to 10 compounding around the ring) while u = 1 grows it by 1.2.
 * The failure is reported as `growth` (the pivot passes against its own
 * column), and `threshold_retry_partial` (default on) redoes the factor
 * with u = 1: it then factors with explicit zeros in the pattern or
 * without, under every ordering, and solves to roundoff.  Explicit zeros
 * on the diagonal are never pivots; a singular matrix is not retried; a
 * matrix that passes at u = 0.1 is not retried; refactors keep the
 * retried pivots.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

namespace sparse_lu_threshold_retry_test
{
using namespace gtlu;

namespace
{

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

Csc from_triplets(Index n, std::vector<std::tuple<Index, Index, double>> t)
{
  std::ranges::sort(t,
                    [](const auto& a, const auto& b)
                    {
                      return std::pair {std::get<1>(a), std::get<0>(a)}
                      < std::pair {std::get<1>(b), std::get<0>(b)};
                    });
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.assign(n + 1, 0);
  for (const auto& [r, c, v] : t) {
    m.pattern.row_idx.push_back(r);
    m.values.push_back(v);
    ++m.pattern.col_ptr[c + 1];
  }
  for (Index j = 0; j < n; ++j) {
    m.pattern.col_ptr[j + 1] += m.pattern.col_ptr[j];
  }
  return m;
}

/// The interleaved real 2n form of C − σI, C the circulant with c0 = 3,
/// c1 = 1, c2 = −0.5, c_{n−1} = 0.25; `explicit_zeros`: the zero
/// imaginary parts of C's off-diagonal entries stay in the pattern
Csc shifted_circulant_real2n(Index n,
                             std::complex<double> sigma,
                             bool explicit_zeros)
{
  const std::vector<std::pair<Index, double>> c {
      {0, 3.0},
      {1, 1.0},
      {2, -0.5},
      {n - 1, 0.25},
  };
  std::vector<std::tuple<Index, Index, double>> t;
  for (Index i = 0; i < n; ++i) {
    for (const auto& [d, x] : c) {
      const Index j = (i + d) % n;
      const std::complex<double> a = x - (i == j ? sigma : 0.0);
      const std::array<std::tuple<Index, Index, double>, 4> e {{
          {2 * i, 2 * j, a.real()},
          {(2 * i) + 1, 2 * j, a.imag()},
          {2 * i, (2 * j) + 1, -a.imag()},
          {(2 * i) + 1, (2 * j) + 1, a.real()},
      }};
      for (const auto& q : e) {
        if (explicit_zeros || std::get<2>(q) != 0.0) {
          t.push_back(q);
        }
      }
    }
  }
  return from_triplets(2 * n, std::move(t));
}

/// normwise backward error of the solve of A x = b, b = A·1
double solve_berr(Numeric& num, const Csc& a)
{
  const auto& p = a.pattern;
  const auto n = static_cast<std::size_t>(p.n);
  std::vector<double> b(n, 0.0);
  double anorm = 0.0;
  for (Index j = 0; j < p.n; ++j) {
    double col = 0.0;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      b[static_cast<std::size_t>(p.row_idx[q])] +=
          a.values[static_cast<std::size_t>(q)];
      col += std::abs(a.values[static_cast<std::size_t>(q)]);
    }
    anorm = std::max(anorm, col);
  }
  auto x = b;
  if (!num.solve(x)) {
    return HUGE_VAL;
  }
  std::vector<double> r = b;
  double xn = 0.0;
  for (Index j = 0; j < p.n; ++j) {
    const double xj = x[static_cast<std::size_t>(j)];
    xn = std::max(xn, std::abs(xj));
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      r[static_cast<std::size_t>(p.row_idx[q])] -=
          a.values[static_cast<std::size_t>(q)] * xj;
    }
  }
  double rn = 0.0;
  double bn = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    rn = std::max(rn, std::abs(r[i]));
    bn = std::max(bn, std::abs(b[i]));
  }
  return rn / ((anorm * xn) + bn);
}

Options threshold_opts(Ordering o, double u, bool retry)
{
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.ordering = o;
  opts.threshold_u = u;
  opts.threshold_retry_partial = retry;
  return opts;
}

}  // namespace

TEST_CASE("threshold retry: shifted circulant, ring order growth")  // NOLINT
{
  const std::complex<double> sigma {3.5, 0.5};
  for (const bool zeros : {true, false}) {
    const auto a = shifted_circulant_real2n(256, sigma, zeros);
    for (const auto ord : {Ordering::natural, Ordering::btf, Ordering::btf_md})
    {
      CAPTURE(zeros);
      CAPTURE(ordering_name(ord));
      auto sym = analyze(Backend::builtin,
                         a.pattern,
                         threshold_opts(ord, 0.1, /*retry=*/true));
      REQUIRE(sym.has_value());
      Numeric num(sym.value_or(nullptr));
      REQUIRE(num.factor(a.values).has_value());
      CHECK(num.stats().last_growth < 100.0);
      CHECK(solve_berr(num, a) < 1e-14);
      // the retried pivots serve the refactor
      REQUIRE(num.refactor(a.values).has_value());
      CHECK(solve_berr(num, a) < 1e-14);
    }
  }
}

TEST_CASE("threshold retry: off, the ring order fails with growth")  // NOLINT
{
  const auto a =
      shifted_circulant_real2n(256, {3.5, 0.5}, /*explicit_zeros=*/true);
  auto sym = analyze(Backend::builtin,
                     a.pattern,
                     threshold_opts(Ordering::btf, 0.1, /*retry=*/false));
  REQUIRE(sym.has_value());
  Numeric num(sym.value_or(nullptr));
  const auto f = num.factor(a.values);
  REQUIRE_FALSE(f.has_value());
  // the pivot is fine against its column: the grown U is the cause
  CHECK(f.error().status == Status::growth);
  CHECK(num.stats().last_threshold_retry == 0);

  auto sym_on = analyze(Backend::builtin,
                        a.pattern,
                        threshold_opts(Ordering::btf, 0.1, /*retry=*/true));
  REQUIRE(sym_on.has_value());
  Numeric on(sym_on.value_or(nullptr));
  REQUIRE(on.factor(a.values).has_value());
  CHECK(on.stats().last_threshold_retry == 1);
  CHECK(on.stats().threshold_retries == 1);
  CHECK(on.stats().last_growth < 10.0);
}

TEST_CASE("threshold retry: explicit zeros on the diagonal")  // NOLINT
{
  // a cyclic shift plus a diagonal held in the pattern with value 0:
  // only the off-diagonal entries can be pivots
  const Index n = 40;
  std::vector<std::tuple<Index, Index, double>> t;
  for (Index i = 0; i < n; ++i) {
    t.emplace_back(i, i, 0.0);
    t.emplace_back(i, (i + 1) % n, 2.0 + (0.01 * static_cast<double>(i)));
    if (i % 3 == 0) {
      t.emplace_back(i, (i + 5) % n, 0.3);
    }
  }
  const auto a = from_triplets(n, std::move(t));
  for (const auto ord : {Ordering::natural, Ordering::btf, Ordering::btf_md}) {
    for (const double u : {0.1, 1.0}) {
      CAPTURE(ordering_name(ord));
      CAPTURE(u);
      auto sym = analyze(
          Backend::builtin, a.pattern, threshold_opts(ord, u, /*retry=*/true));
      REQUIRE(sym.has_value());
      Numeric num(sym.value_or(nullptr));
      REQUIRE(num.factor(a.values).has_value());
      CHECK(num.stats().last_threshold_retry == 0);
      CHECK(num.stats().last_pivot_ratio > 0.0);
      CHECK(solve_berr(num, a) < 1e-15);
    }
  }

  // the static order with the fallback: the zero diagonal fails, the
  // threshold factor takes over
  Options st;
  st.threshold_fallback = true;
  auto sym = analyze(Backend::builtin, a.pattern, st);
  REQUIRE(sym.has_value());
  Numeric num(sym.value_or(nullptr));
  REQUIRE(num.factor(a.values).has_value());
  CHECK(num.stats().last_threshold_fallback == 1);
  CHECK(solve_berr(num, a) < 1e-15);
}

TEST_CASE("threshold retry: not for singular or healthy matrices")  // NOLINT
{
  // singular (two equal columns): no retry, still singular
  const auto s = from_triplets(3,
                               {
                                   {0, 0, 1.0},
                                   {1, 0, 2.0},
                                   {0, 1, 1.0},
                                   {1, 1, 2.0},
                                   {2, 2, 1.0},
                               });
  auto sym = analyze(Backend::builtin,
                     s.pattern,
                     threshold_opts(Ordering::btf_md, 0.1, /*retry=*/true));
  REQUIRE(sym.has_value());
  Numeric num(sym.value_or(nullptr));
  const auto f = num.factor(s.values);
  REQUIRE_FALSE(f.has_value());
  CHECK((f.error().status == Status::singular
         || f.error().status == Status::tiny_pivot));
  CHECK(num.stats().last_threshold_retry == 0);

  // a shift far from the spectrum: u = 0.1 passes, no retry
  const auto a =
      shifted_circulant_real2n(64, {-4.0, 0.5}, /*explicit_zeros=*/true);
  auto sym2 = analyze(Backend::builtin,
                      a.pattern,
                      threshold_opts(Ordering::btf, 0.1, /*retry=*/true));
  REQUIRE(sym2.has_value());
  Numeric ok(sym2.value_or(nullptr));
  REQUIRE(ok.factor(a.values).has_value());
  CHECK(ok.stats().last_threshold_retry == 0);
  CHECK(ok.stats().threshold_retries == 0);
}

}  // namespace sparse_lu_threshold_retry_test
