// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_row_test.cpp
 * @brief     Threshold pivoting with the row-relative tiny-pivot test
 *            (`Options::threshold_row_test`)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: rows graded over 16 decades fail the column test with
 * `tiny_pivot` and factor with the row test, the refined solve at a few
 * eps, for every pre-order, with scaling and through the static order's
 * fallback; on mildly graded matrices the two tests give the same
 * factors bit for bit (the test never chooses a pivot); a singular
 * matrix still fails and a NaN is still `invalid_value`; the refactor
 * keeps the pivots; the option needs the relative pivot mode.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_row_test_test
{
using namespace gtlu;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// random sparse n x n, column-diagonally dominant, rows permuted, then
/// row i multiplied by 10^g_i, g_i uniform in [-decades, decades]
Csc graded(Index n, unsigned seed, double decades)
{
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_real_distribution<double> e(-decades, decades);
  std::uniform_int_distribution<Index> pick(0, n - 1);
  std::vector<Index> perm(ux(n));
  std::ranges::iota(perm, Index {0});
  std::ranges::shuffle(perm, g);
  std::vector<double> rs(ux(n));
  for (auto& v : rs) {
    v = std::pow(10.0, e(g));
  }
  std::vector<double> dense(ux(n) * ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    double sum = 0.0;
    for (int k = 0; k < 3; ++k) {
      const Index i = pick(g);
      if (i == j) {
        continue;
      }
      const double v = u(g);
      dense[(ux(perm[ux(i)]) * ux(n)) + ux(j)] += v;
      sum += std::abs(v);
    }
    dense[(ux(perm[ux(j)]) * ux(n)) + ux(j)] = sum + 1.0;
  }
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < n; ++i) {
      if (const double v = dense[(ux(i) * ux(n)) + ux(j)]; v != 0.0) {
        m.pattern.row_idx.push_back(i);
        m.values.push_back(v * rs[ux(i)]);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

struct Result
{
  bool ok {false};
  Status status {Status::ok};
  std::vector<double> x {};
  double berr {1.0};
};

/// analyze + factor + refined solve of A x = b, b = A (1, 1, ...)
Result run(const Csc& m, const Options& opts)
{
  Result res;
  const Index n = m.pattern.n;
  std::vector<double> b(ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      b[ux(m.pattern.row_idx[q])] += m.values[ux(q)];
    }
  }
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  if (!sym) {
    res.status = sym.error().status;
    return res;
  }
  Numeric num(*sym);
  if (const auto f = num.factor(m.values); !f) {
    res.status = f.error().status;
    return res;
  }
  res.x = b;
  if (!num.solve(m.values, res.x)) {
    return res;
  }
  res.ok = true;
  res.berr = backward_error(m.pattern, m.values, res.x, b).value_or(1.0);
  return res;
}

Options threshold(Ordering o, bool row_test)
{
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.ordering = o;
  opts.threshold_row_test = row_test;
  opts.refine_max_iter = 3;
  return opts;
}

constexpr std::array k_orders {
    Ordering::natural,
    Ordering::btf,
    Ordering::btf_md,
    Ordering::btf_amd,
};

}  // namespace

TEST_CASE("sparse LU threshold_row_test: rows graded over 16 decades")
{
  // the column test fails these (a small row's pivot against the large
  // rows' U entries); the row test factors them and the refined solve
  // reaches a few eps
  int column_failures = 0;
  for (unsigned seed = 1; seed <= 5; ++seed) {
    const auto m = graded(150, seed, 8.0);
    for (const auto o : k_orders) {
      CAPTURE(seed);
      CAPTURE(ordering_name(o));
      const auto col = run(m, threshold(o, /*row_test=*/false));
      if (!col.ok) {
        CHECK(col.status == Status::tiny_pivot);
        ++column_failures;
      }
      const auto row = run(m, threshold(o, /*row_test=*/true));
      REQUIRE(row.ok);
      CHECK(row.berr <= 8.0 * k_eps);
    }
  }
  CHECK(column_failures > 0);  // the case the option is for
}

TEST_CASE("sparse LU threshold_row_test: mildly graded, same factors")
{
  // the test only accepts or refuses a pivot, it never chooses one: when
  // both tests accept every pivot the factors are bit for bit the same
  for (unsigned seed = 1; seed <= 5; ++seed) {
    const auto m = graded(120, 10 + seed, 2.0);
    for (const auto o : k_orders) {
      CAPTURE(seed);
      CAPTURE(ordering_name(o));
      auto a = threshold(o, /*row_test=*/false);
      auto b = threshold(o, /*row_test=*/true);
      a.refine_max_iter = 0;
      b.refine_max_iter = 0;
      const auto ra = run(m, a);
      const auto rb = run(m, b);
      REQUIRE(ra.ok);
      REQUIRE(rb.ok);
      CHECK(ra.x == rb.x);
    }
  }
}

TEST_CASE("sparse LU threshold_row_test: singular matrices still fail")
{
  SUBCASE("two proportional rows, scaled apart")
  {
    // row 1 = 1e8 · row 0: rank 2 of 3 whatever the row scaling
    const Index n = 3;
    Csc m;
    m.pattern.n = n;
    m.pattern.col_ptr = {0, 3, 6, 9};
    m.pattern.row_idx = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    m.values = {1.0, 1e8, 3.0, 2.0, 2e8, 1.0, 3.0, 3e8, 2.0};
    for (const auto o : k_orders) {
      CAPTURE(ordering_name(o));
      const auto r = run(m, threshold(o, /*row_test=*/true));
      CHECK_FALSE(r.ok);
      CHECK((r.status == Status::tiny_pivot || r.status == Status::singular));
    }
  }
  SUBCASE("NaN is invalid_value")
  {
    auto m = graded(30, 3, 1.0);
    m.values[5] = std::numeric_limits<double>::quiet_NaN();
    const auto r = run(m, threshold(Ordering::btf_md, /*row_test=*/true));
    CHECK_FALSE(r.ok);
    CHECK(r.status == Status::invalid_value);
  }
}

TEST_CASE("sparse LU threshold_row_test: with scaling and the fallback")
{
  const auto m = graded(150, 2, 8.0);
  SUBCASE("scaling max")
  {
    auto opts = threshold(Ordering::btf_md, /*row_test=*/true);
    opts.scaling = Scaling::max;
    const auto r = run(m, opts);
    REQUIRE(r.ok);
    CHECK(r.berr <= 8.0 * k_eps);
  }
  SUBCASE("static order with the threshold fallback")
  {
    Options opts;
    opts.threshold_fallback = true;
    opts.threshold_row_test = true;
    opts.refine_max_iter = 3;
    const auto r = run(m, opts);
    REQUIRE(r.ok);
    CHECK(r.berr <= 8.0 * k_eps);
  }
}

TEST_CASE("sparse LU threshold_row_test: refactor keeps working")
{
  const auto m = graded(150, 4, 8.0);
  const auto opts = threshold(Ordering::btf_md, /*row_test=*/true);
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  auto v2 = m.values;
  for (auto& v : v2) {
    v *= 0.75;
  }
  REQUIRE(num.refactor(v2).has_value());
  std::vector<double> b(ux(m.pattern.n), 0.0);
  for (Index j = 0; j < m.pattern.n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      b[ux(m.pattern.row_idx[q])] += v2[ux(q)];
    }
  }
  auto x = b;
  REQUIRE(num.solve(v2, x).has_value());
  CHECK(backward_error(m.pattern, v2, x, b).value_or(1.0) <= 8.0 * k_eps);
}

TEST_CASE("sparse LU threshold_row_test: validation and options")
{
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.threshold_row_test = true;
  opts.pivot_mode = PivotMode::absolute;
  const auto m = graded(10, 1, 1.0);
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE_FALSE(sym.has_value());
  CHECK(sym.error().status == Status::invalid);
  CHECK(Options {} != opts);
  CHECK_FALSE(Options {}.threshold_row_test);
}

}  // namespace sparse_lu_row_test_test
