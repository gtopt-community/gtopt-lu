// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_fgmres.cpp
 * @brief     FGMRES with a frozen LU and with plain preconditioners
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: the LU of A itself converges in one iteration; the LU of
 * a stale matrix converges where Richardson on M^-1 A diverges; the
 * reported residual is the true one; restarts and max_iter are honoured
 * (an unconverged run is a result, not an error); a preconditioner that
 * changes every application still converges (the flexible variant);
 * b = 0 gives x = 0; the workspace keeps its buffers; bad options,
 * sizes, empty callables, an unfactored or wrong-size LU and failing
 * callbacks are errors.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/fgmres.hpp>
#include <gtlu/sparse_lu.hpp>

namespace fgmres_test
{
using namespace gtlu;

namespace
{

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// k x k 5-point convection-diffusion grid, diagonal `diag`
Csc grid(Index k, double diag, double conv)
{
  const Index n = k * k;
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index j = 0; j < n; ++j) {
    const Index r = j / k;
    const Index c = j % k;
    // rows of column j, increasing: j-k, j-1, j, j+1, j+k
    if (r > 0) {
      m.pattern.row_idx.push_back(j - k);
      m.values.push_back(-1.0 - conv);
    }
    if (c > 0) {
      m.pattern.row_idx.push_back(j - 1);
      m.values.push_back(-1.0 - conv);
    }
    m.pattern.row_idx.push_back(j);
    m.values.push_back(diag);
    if (c + 1 < k) {
      m.pattern.row_idx.push_back(j + 1);
      m.values.push_back(-1.0 + conv);
    }
    if (r + 1 < k) {
      m.pattern.row_idx.push_back(j + k);
      m.values.push_back(-1.0 + conv);
    }
    m.pattern.col_ptr.push_back(static_cast<Index>(m.values.size()));
  }
  return m;
}

FgmresMatvec matvec(const Csc& a)
{
  return [&a](std::span<const double> x, std::span<double> y)
  {
    std::ranges::fill(y, 0.0);
    const auto& p = a.pattern;
    for (Index j = 0; j < p.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        y[static_cast<std::size_t>(p.row_idx[q])] +=
            a.values[static_cast<std::size_t>(q)]
            * x[static_cast<std::size_t>(j)];
      }
    }
    return true;
  };
}

double true_residual(const Csc& a,
                     std::span<const double> x,
                     std::span<const double> b)
{
  std::vector<double> ax(b.size());
  (void)matvec(a)(x, ax);
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    num += (b[i] - ax[i]) * (b[i] - ax[i]);
    den += b[i] * b[i];
  }
  return std::sqrt(num / den);
}

std::vector<double> rhs_of(std::size_t n)
{
  std::vector<double> b(n);
  for (std::size_t i = 0; i < n; ++i) {
    b[i] = 1.0 + (0.25 * static_cast<double>(i % 7));
  }
  return b;
}

Numeric factored(const Csc& a)
{
  auto s = analyze(Backend::builtin, a.pattern);
  REQUIRE(s.has_value());
  Numeric num(s.value_or(nullptr));
  REQUIRE(num.factor(a.values).has_value());
  return num;
}

}  // namespace

TEST_CASE("fgmres: the LU of A itself converges in one iteration")  // NOLINT
{
  const auto a = grid(12, 4.2, 0.3);
  auto lu = factored(a);
  const auto b = rhs_of(144);
  std::vector<double> x(144, 0.0);
  FgmresWorkspace ws;
  const auto r = fgmres(b, x, matvec(a), lu, {.rtol = 1e-12}, ws);
  REQUIRE(r.has_value());
  CHECK(r->converged);
  CHECK(r->iterations == 1);
  CHECK(r->restarts == 0);
  CHECK(r->residual < 1e-12);
  CHECK(true_residual(a, x, b) == doctest::Approx(r->residual).epsilon(1e-6));
}

TEST_CASE("fgmres: a stale LU converges where Richardson diverges")  // NOLINT
{
  // M = LU of the matrix at diag 4.0; A has diag 3.6 (a Newton matrix
  // whose shift moved): I - M^-1 A has spectral radius > 1
  const auto a = grid(12, 3.6, 0.3);
  const auto m0 = grid(12, 4.0, 0.3);
  auto lu = factored(m0);
  const auto b = rhs_of(144);

  // Richardson: x += M^-1 (b - A x) grows
  std::vector<double> xr(144, 0.0);
  std::vector<double> ax(144);
  const auto av = matvec(a);
  double first = 0.0;
  double last = 0.0;
  for (int it = 0; it < 60; ++it) {
    (void)av(xr, ax);
    std::vector<double> r(144);
    for (std::size_t i = 0; i < 144; ++i) {
      r[i] = b[i] - ax[i];
    }
    REQUIRE(lu.solve(r).has_value());
    for (std::size_t i = 0; i < 144; ++i) {
      xr[i] += r[i];
    }
    last = true_residual(a, xr, b);
    if (it == 0) {
      first = last;
    }
  }
  CHECK(last > 10.0 * first);

  std::vector<double> x(144, 0.0);
  FgmresWorkspace ws;
  const auto r =
      fgmres(b, x, av, lu, {.restart = 30, .max_iter = 60, .rtol = 1e-10}, ws);
  REQUIRE(r.has_value());
  CHECK(r->converged);
  CHECK(r->iterations < 30);
  CHECK(true_residual(a, x, b) <= 1e-10 * 1.0001);
  CHECK(true_residual(a, x, b) == doctest::Approx(r->residual).epsilon(1e-6));
}

TEST_CASE("fgmres: restarts, max_iter and unconverged results")  // NOLINT
{
  const auto a = grid(10, 4.0, 0.2);
  const auto b = rhs_of(100);
  const FgmresPrecond identity = [](std::span<double>) { return true; };
  FgmresWorkspace ws;

  std::vector<double> x(100, 0.0);
  const auto r = fgmres(b,
                        x,
                        matvec(a),
                        identity,
                        {.restart = 3, .max_iter = 7, .rtol = 0.0},
                        ws);
  REQUIRE(r.has_value());
  CHECK_FALSE(r->converged);
  CHECK(r->iterations == 7);
  CHECK(r->restarts == 2);  // cycles 3 + 3 + 1
  CHECK(r->residual < 1.0);
  CHECK(true_residual(a, x, b) == doctest::Approx(r->residual).epsilon(1e-9));

  // a restart keeps the progress: enough iterations converge
  std::ranges::fill(x, 0.0);
  const auto r2 = fgmres(b,
                         x,
                         matvec(a),
                         identity,
                         {.restart = 5, .max_iter = 400, .rtol = 1e-9},
                         ws);
  REQUIRE(r2.has_value());
  CHECK(r2->converged);
  CHECK(r2->restarts > 0);
  CHECK(true_residual(a, x, b) <= 1e-9 * 1.0001);

  // the initial guess is used: from the solution nothing to do
  const auto r3 = fgmres(b, x, matvec(a), identity, {.rtol = 1e-9}, ws);
  REQUIRE(r3.has_value());
  CHECK(r3->converged);
  CHECK(r3->iterations == 0);
}

TEST_CASE("fgmres: a preconditioner changing every step")  // NOLINT
{
  // M_k^-1 = the diagonal inverse scaled by 1 + 0.3 (-1)^k: flexible
  const auto a = grid(10, 4.0, 0.2);
  const auto b = rhs_of(100);
  int calls = 0;
  const FgmresPrecond varying = [&calls](std::span<double> v)
  {
    const double f = (1.0 + ((calls % 2 == 0) ? 0.3 : -0.3)) / 4.0;
    ++calls;
    for (auto& e : v) {
      e *= f;
    }
    return true;
  };
  std::vector<double> x(100, 0.0);
  FgmresWorkspace ws;
  const auto r = fgmres(b,
                        x,
                        matvec(a),
                        varying,
                        {.restart = 60, .max_iter = 60, .rtol = 1e-9},
                        ws);
  REQUIRE(r.has_value());
  CHECK(r->converged);
  CHECK(calls == r->iterations);
  CHECK(true_residual(a, x, b) <= 1e-9 * 1.0001);
}

TEST_CASE("fgmres: b = 0 and workspace reuse")  // NOLINT
{
  const auto a = grid(6, 4.0, 0.1);
  auto lu = factored(a);
  std::vector<double> b(36, 0.0);
  std::vector<double> x(36, 3.0);
  FgmresWorkspace ws;
  const auto r0 = fgmres(b, x, matvec(a), lu, {}, ws);
  REQUIRE(r0.has_value());
  CHECK(r0->converged);
  CHECK(r0->residual == 0.0);
  CHECK(std::ranges::all_of(x, [](double v) { return v == 0.0; }));

  const auto b1 = rhs_of(36);
  REQUIRE(fgmres(b1, x, matvec(a), lu, {}, ws).has_value());
  const double* v0 = ws.v.data();
  const double* z0 = ws.z.data();
  for (int k = 0; k < 3; ++k) {
    std::ranges::fill(x, 0.0);
    REQUIRE(fgmres(b1, x, matvec(a), lu, {}, ws).has_value());
  }
  CHECK(ws.v.data() == v0);
  CHECK(ws.z.data() == z0);
}

TEST_CASE("fgmres: errors")  // NOLINT
{
  const auto a = grid(5, 4.0, 0.1);
  const auto b = rhs_of(25);
  std::vector<double> x(25, 0.0);
  FgmresWorkspace ws;
  const FgmresPrecond identity = [](std::span<double>) { return true; };
  const auto status = [](const Expected<FgmresResult>& r)
  { return r ? Status::ok : r.error().status; };

  CHECK(status(fgmres(b, x, matvec(a), identity, {.restart = 0}, ws))
        == Status::invalid);
  CHECK(status(fgmres(b, x, matvec(a), identity, {.max_iter = 0}, ws))
        == Status::invalid);
  CHECK(status(fgmres(b, x, matvec(a), identity, {.rtol = -1.0}, ws))
        == Status::invalid);
  CHECK(status(fgmres(b, x, matvec(a), identity, {.rtol = NAN}, ws))
        == Status::invalid);
  std::vector<double> short_x(24, 0.0);
  CHECK(status(fgmres(b, short_x, matvec(a), identity, {}, ws))
        == Status::invalid);
  CHECK(status(fgmres(b, x, FgmresMatvec {}, identity, {}, ws))
        == Status::invalid);
  CHECK(status(fgmres(b, x, matvec(a), FgmresPrecond {}, {}, ws))
        == Status::invalid);

  const FgmresMatvec bad_a = [](std::span<const double>, std::span<double>)
  { return false; };
  CHECK(status(fgmres(b, x, bad_a, identity, {}, ws)) == Status::failed);
  const FgmresPrecond bad_m = [](std::span<double>) { return false; };
  CHECK(status(fgmres(b, x, matvec(a), bad_m, {}, ws)) == Status::failed);

  // an unfactored LU, an LU of another size
  auto s = analyze(Backend::builtin, a.pattern);
  REQUIRE(s.has_value());
  Numeric unfactored(s.value_or(nullptr));
  CHECK(status(fgmres(b, x, matvec(a), unfactored, {}, ws)) == Status::invalid);
  const auto other = grid(4, 4.0, 0.1);
  auto lu16 = factored(other);
  CHECK(status(fgmres(b, x, matvec(a), lu16, {}, ws)) == Status::invalid);
}

}  // namespace fgmres_test
