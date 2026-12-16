// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_scaled_numeric.cpp
 * @brief     `ScaledNumeric`: the LU of S = D_r A D_c with caller column
 *            weights
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: every scale is a power of two and S = r_i a_ij c_j holds
 * bit for bit; each row of |S| has its maximum in [1/2, 1); solves of
 * A and A^T through S agree with the unscaled LU; weights that undo
 * column units give back the condition of the unit-free matrix (rows alone:
 * refused or 1e24 worse); refactor / solve allocate nothing (the
 * buffers keep their addresses); bad weights and sizes are refused and
 * keep the previous state.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/scaled_numeric.hpp>
#include <gtlu/sparse_lu.hpp>

namespace scaled_numeric_test
{
using namespace gtlu;

namespace
{

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// A random diagonally dominant n x n matrix, ~4 off-diagonals per column
Csc random_dd(Index n, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<Index> pick(0, n - 1);
  std::vector<std::vector<std::pair<Index, double>>> cols(
      static_cast<std::size_t>(n));
  for (Index j = 0; j < n; ++j) {
    auto& c = cols[static_cast<std::size_t>(j)];
    c.emplace_back(j, 6.0 + u(gen));
    for (int k = 0; k < 4; ++k) {
      const Index i = pick(gen);
      if (std::ranges::none_of(c, [i](const auto& e) { return e.first == i; }))
      {
        c.emplace_back(i, u(gen));
      }
    }
    std::ranges::sort(c);
  }
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (const auto& c : cols) {
    for (const auto& [i, v] : c) {
      m.pattern.row_idx.push_back(i);
      m.values.push_back(v);
    }
    m.pattern.col_ptr.push_back(static_cast<Index>(m.values.size()));
  }
  return m;
}

/// y = A x or A^T x
std::vector<double> multiply_csc(const Csc& a,
                                 std::span<const double> x,
                                 bool transpose)
{
  const auto& p = a.pattern;
  std::vector<double> y(static_cast<std::size_t>(p.n), 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const auto i = static_cast<std::size_t>(p.row_idx[q]);
      const auto uj = static_cast<std::size_t>(j);
      const double v = a.values[static_cast<std::size_t>(q)];
      if (transpose) {
        y[uj] += v * x[i];
      } else {
        y[i] += v * x[uj];
      }
    }
  }
  return y;
}

bool is_pow2(double x)
{
  int e = 0;
  return x > 0.0 && std::frexp(x, &e) == 0.5;
}

/// max_i |r_i| / |b_i| style relative residual of A x = b
double rel_residual(const Csc& a,
                    std::span<const double> x,
                    std::span<const double> b,
                    bool transpose)
{
  const auto ax = multiply_csc(a, x, transpose);
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    num = std::max(num, std::abs(ax[i] - b[i]));
    den = std::max(den, std::abs(b[i]));
  }
  return num / den;
}

SymbolicPtr analyze_or_fail(const Csc& a)
{
  auto s = analyze(Backend::builtin, a.pattern);
  REQUIRE(s.has_value());
  return s.value_or(nullptr);
}

}  // namespace

TEST_CASE("ScaledNumeric row equilibration is exact and solves A")  // NOLINT
{
  const auto a = random_dd(40, 7U);
  ScaledNumeric lu(analyze_or_fail(a));
  CHECK(lu.row_scales().empty());
  REQUIRE(lu.factor(a.values).has_value());
  CHECK_FALSE(lu.has_column_weights());

  const auto& p = a.pattern;
  std::vector<double> rmax(static_cast<std::size_t>(p.n), 0.0);
  for (Index j = 0; j < p.n; ++j) {
    CHECK(lu.column_scales()[static_cast<std::size_t>(j)] == 1.0);
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const auto i = static_cast<std::size_t>(p.row_idx[q]);
      const auto t = static_cast<std::size_t>(q);
      CHECK(lu.scaled_values()[t] == a.values[t] * lu.row_scales()[i]);
      rmax[i] = std::max(rmax[i], std::abs(lu.scaled_values()[t]));
    }
  }
  for (std::size_t i = 0; i < rmax.size(); ++i) {
    CHECK(is_pow2(lu.row_scales()[i]));
    CHECK(rmax[i] >= 0.5);
    CHECK(rmax[i] < 1.0);
  }

  std::vector<double> b(rmax.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = 1.0 + static_cast<double>(i % 5);
  }
  auto x = b;
  REQUIRE(lu.solve(x).has_value());
  CHECK(rel_residual(a, x, b, false) < 1e-13);
  auto xt = b;
  REQUIRE(lu.solve_transpose(xt).has_value());
  CHECK(rel_residual(a, xt, b, true) < 1e-13);
  auto xr = b;
  REQUIRE(lu.solve(a.values, xr).has_value());
  CHECK(rel_residual(a, xr, b, false) < 1e-13);
}

TEST_CASE("ScaledNumeric column weights undo the units")  // NOLINT
{
  // A = B diag(u): unknowns in units 1e-12 .. 1e12 of B's; weights w = u
  // (one unit of each unknown worth u_j) give S = D_r B up to powers of 2
  const auto b = random_dd(30, 11U);
  const auto n = static_cast<std::size_t>(b.pattern.n);
  std::vector<double> u(n);
  for (std::size_t j = 0; j < n; ++j) {
    u[j] = std::pow(10.0, (j % 2 == 0) ? 12.0 : -12.0)
        * (1.0 + (0.01 * static_cast<double>(j)));
  }
  auto a = b;
  for (Index j = 0; j < a.pattern.n; ++j) {
    for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
      a.values[static_cast<std::size_t>(q)] *= u[static_cast<std::size_t>(j)];
    }
  }
  const auto sym = analyze_or_fail(a);

  // rows only: the static-order LU sees pivots of 1e-24 against the
  // row maxima and refuses them (or, factored, a 1e24 worse condition)
  ScaledNumeric rows_only(sym);
  const auto f_rows = rows_only.factor(a.values);
  double k_rows = HUGE_VAL;
  if (f_rows) {
    k_rows = rows_only.condest().value_or(HUGE_VAL);
  } else {
    CHECK((f_rows.error().status == Status::tiny_pivot
           || f_rows.error().status == Status::singular));
  }

  ScaledNumeric weighted(sym);
  REQUIRE(weighted.set_column_weights(u).has_value());
  CHECK(weighted.has_column_weights());
  REQUIRE(weighted.factor(a.values).has_value());
  for (const double c : weighted.column_scales()) {
    CHECK(is_pow2(c));
  }
  const auto k_w = weighted.condest();
  REQUIRE(k_w.has_value());

  ScaledNumeric plain(analyze_or_fail(b));
  REQUIRE(plain.factor(b.values).has_value());
  const auto k_b = plain.condest();
  REQUIRE(k_b.has_value());

  // weighted: B's condition within the power-of-two rounding (4x)
  CHECK(k_w.value_or(0.0) <= 4.0 * 4.0 * k_b.value_or(0.0));
  CHECK(k_rows > 1e20 * k_w.value_or(1.0));

  std::vector<double> rhs(n);
  for (std::size_t i = 0; i < n; ++i) {
    rhs[i] = 1.0 - (0.1 * static_cast<double>(i % 3));
  }
  auto x = rhs;
  REQUIRE(weighted.solve(x).has_value());
  // x_j = y_j / u_j with B y = rhs: compare in B's units
  std::vector<double> y(n);
  for (std::size_t j = 0; j < n; ++j) {
    y[j] = x[j] * u[j];
  }
  CHECK(rel_residual(b, y, rhs, false) < 1e-13);

  weighted.clear_column_weights();
  CHECK_FALSE(weighted.has_column_weights());
  // back to rows only: the same outcome as `rows_only`
  CHECK(weighted.factor(a.values).has_value() == f_rows.has_value());
  for (const double c : weighted.column_scales()) {
    CHECK(c == 1.0);
  }
}

TEST_CASE("ScaledNumeric refactor allocates nothing")  // NOLINT
{
  auto a = random_dd(25, 3U);
  ScaledNumeric lu(analyze_or_fail(a));
  std::vector<double> w(25, 3.0);
  REQUIRE(lu.set_column_weights(w).has_value());
  REQUIRE(lu.factor(a.values).has_value());
  const double* r0 = lu.row_scales().data();
  const double* c0 = lu.column_scales().data();
  const double* s0 = lu.scaled_values().data();
  std::vector<double> rhs(25, 1.0);
  for (int round = 0; round < 3; ++round) {
    for (auto& v : a.values) {
      v *= 1.5;
    }
    REQUIRE(lu.refactor(a.values).has_value());
    auto x = rhs;
    REQUIRE(lu.solve(x).has_value());
    CHECK(rel_residual(a, x, rhs, false) < 1e-13);
    REQUIRE(lu.solve_transpose(x).has_value());
    CHECK(lu.row_scales().data() == r0);
    CHECK(lu.column_scales().data() == c0);
    CHECK(lu.scaled_values().data() == s0);
  }
}

TEST_CASE("ScaledNumeric refuses bad weights and sizes")  // NOLINT
{
  const auto a = random_dd(10, 5U);
  ScaledNumeric lu(analyze_or_fail(a));
  std::vector<double> rhs(10, 1.0);
  const auto before = lu.solve(rhs);
  REQUIRE_FALSE(before.has_value());
  CHECK(before.error().status == Status::invalid);

  CHECK_FALSE(lu.set_column_weights(std::vector<double>(9, 1.0)));
  std::vector<double> w(10, 2.0);
  REQUIRE(lu.set_column_weights(w).has_value());
  for (const double bad : {0.0, -1.0, std::nan(""), HUGE_VAL}) {
    auto wb = w;
    wb[4] = bad;
    const auto r = lu.set_column_weights(wb);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
  CHECK(lu.has_column_weights());  // the good weights are kept
  REQUIRE(lu.factor(a.values).has_value());
  CHECK(lu.column_scales()[4] == 0.25);  // 1 / 2 -> 2^-2 (2 in [2, 4))

  const std::vector<double> short_values(a.values.size() - 1, 1.0);
  CHECK_FALSE(lu.factor(short_values));
  std::vector<double> short_rhs(9, 1.0);
  CHECK_FALSE(lu.solve(short_rhs));
  CHECK_FALSE(lu.solve_transpose(short_rhs));
  CHECK_FALSE(lu.solve(short_values, rhs));
}

}  // namespace scaled_numeric_test
