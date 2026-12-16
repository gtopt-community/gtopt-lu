// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sigma_min.cpp
 * @brief     `SigmaMinEstimator`: σ_min / σ_max by inverse and power
 *            iteration, masks, the singular vector
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: exact on a diagonal, the argument the smallest entry;
 * within rel_tol of the Jacobi singular values of small nonsymmetric
 * matrices, σ_min from above and σ_max from below; with a mask it
 * equals the estimate of the principal block alone, and rows outside
 * the mask that are not scaled identity rows are refused; σ_min falls
 * to 0 along a family approaching singularity; a structurally singular
 * matrix is a `singular` result; buffers are reused; bad inputs refused.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sigma_min.hpp>
#include <gtlu/sparse_lu.hpp>

namespace sigma_min_test
{
using namespace gtlu;

namespace
{

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// CSC of a dense row-major n x n matrix, the zeros dropped
Csc from_dense(Index n, const std::vector<double>& a)
{
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  const auto un = static_cast<std::size_t>(n);
  for (std::size_t j = 0; j < un; ++j) {
    for (std::size_t i = 0; i < un; ++i) {
      if (const double v = a[(i * un) + j]; v != 0.0) {
        m.pattern.row_idx.push_back(static_cast<Index>(i));
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(static_cast<Index>(m.values.size()));
  }
  return m;
}

/// The singular values of a dense n x n matrix: sqrt of the eigenvalues
/// of A^T A by cyclic Jacobi, ascending
std::vector<double> dense_singular_values(std::size_t n,
                                          const std::vector<double>& a)
{
  std::vector<double> g(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t k = 0; k < n; ++k) {
        g[(i * n) + j] += a[(k * n) + i] * a[(k * n) + j];
      }
    }
  }
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const double gpq = g[(p * n) + q];
        off += gpq * gpq;
        if (gpq == 0.0) {
          continue;
        }
        const double theta = (g[(q * n) + q] - g[(p * n) + p]) / (2.0 * gpq);
        const double t = std::copysign(1.0, theta)
            / (std::abs(theta) + std::sqrt((theta * theta) + 1.0));
        const double c = 1.0 / std::sqrt((t * t) + 1.0);
        const double s = t * c;
        for (std::size_t k = 0; k < n; ++k) {
          const double gkp = g[(k * n) + p];
          const double gkq = g[(k * n) + q];
          g[(k * n) + p] = (c * gkp) - (s * gkq);
          g[(k * n) + q] = (s * gkp) + (c * gkq);
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double gpk = g[(p * n) + k];
          const double gqk = g[(q * n) + k];
          g[(p * n) + k] = (c * gpk) - (s * gqk);
          g[(q * n) + k] = (s * gpk) + (c * gqk);
        }
      }
    }
    if (off < 1e-60) {
      break;
    }
  }
  std::vector<double> sv(n);
  for (std::size_t i = 0; i < n; ++i) {
    sv[i] = std::sqrt(std::max(0.0, g[(i * n) + i]));
  }
  std::ranges::sort(sv);
  return sv;
}

/// a deterministic stream (the test's matrices are fixed)
std::mt19937 stream(unsigned seed)
{
  return std::mt19937 {seed};
}

SymbolicPtr analyze_or_fail(const Csc& a)
{
  auto s = analyze(Backend::builtin, a.pattern);
  REQUIRE(s.has_value());
  return s.value_or(nullptr);
}

}  // namespace

TEST_CASE("sigma_min: exact on a diagonal")  // NOLINT
{
  const std::vector<double> d {5.0, 3.0, 0.01, 2.0, -4.0};
  std::vector<double> a(25, 0.0);
  for (std::size_t i = 0; i < 5; ++i) {
    a[(i * 5) + i] = d[i];
  }
  const auto m = from_dense(5, a);
  SigmaMinEstimator est(analyze_or_fail(m));
  const auto r = est.estimate(m.values);
  REQUIRE(r.has_value());
  CHECK(r->converged);
  CHECK_FALSE(r->singular);
  CHECK(r->sigma_min == doctest::Approx(0.01).epsilon(1e-12));
  CHECK(r->sigma_max == doctest::Approx(5.0).epsilon(1e-6));
  REQUIRE(r->arg.has_value());
  CHECK(r->arg.value() == LuCol {2});
  CHECK(std::abs(est.singular_vector()[2]) == doctest::Approx(1.0));
}

TEST_CASE("sigma_min: matches the singular values of small matrices")  // NOLINT
{
  auto gen = stream(42U);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const std::size_t n :
       {std::size_t {4}, std::size_t {7}, std::size_t {12}})
  {
    std::vector<double> a(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j || u(gen) > 0.3) {
          a[(i * n) + j] = u(gen) + (i == j ? 2.0 : 0.0);
        }
      }
    }
    const auto sv = dense_singular_values(n, a);
    const auto m = from_dense(static_cast<Index>(n), a);
    SigmaMinEstimator est(analyze_or_fail(m));
    const auto r = est.estimate(
        m.values, {.max_iter = 500, .rel_tol = 1e-14, .power_iter = 500});
    REQUIRE(r.has_value());
    CAPTURE(n);
    CHECK(r->sigma_min == doctest::Approx(sv.front()).epsilon(1e-6));
    CHECK(r->sigma_min >= sv.front() * (1.0 - 1e-12));
    CHECK(r->sigma_max == doctest::Approx(sv.back()).epsilon(1e-6));
    CHECK(r->sigma_max <= sv.back() * (1.0 + 1e-12));
    CHECK(r->solves == 2 * r->iterations);
  }
}

TEST_CASE("sigma_min: a mask gives the principal block")  // NOLINT
{
  // K = {0, 2, 3}; rows 1 and 4 are scaled identity rows, columns 1 and
  // 4 couple into K (they do not change A_KK^-1)
  const std::size_t n = 5;
  std::vector<double> a(n * n, 0.0);
  const auto at = [&a](std::size_t i, std::size_t j) -> double&
  { return a[(i * n) + j]; };
  at(0, 0) = 3.0;
  at(0, 2) = -1.0;
  at(2, 0) = 0.5;
  at(2, 2) = 2.0;
  at(2, 3) = 1.0;
  at(3, 2) = -2.0;
  at(3, 3) = 4.0;
  at(0, 1) = 7.0;
  at(3, 4) = -9.0;
  at(1, 1) = 1.0;
  at(4, 4) = 2.5;
  const auto m = from_dense(5, a);
  SigmaMinEstimator est(analyze_or_fail(m));
  const std::vector<std::uint8_t> keep {1, 0, 1, 1, 0};
  REQUIRE(est.set_mask(keep).has_value());
  const SigmaMinOptions o {
      .max_iter = 300, .rel_tol = 1e-14, .power_iter = 300};
  const auto r = est.estimate(m.values, o);
  REQUIRE(r.has_value());

  const std::vector<double> kk {3.0, -1.0, 0.0, 0.5, 2.0, 1.0, 0.0, -2.0, 4.0};
  const auto sv = dense_singular_values(3, kk);
  CHECK(r->sigma_min == doctest::Approx(sv.front()).epsilon(1e-9));
  CHECK(r->sigma_max == doctest::Approx(sv.back()).epsilon(1e-9));
  CHECK(est.singular_vector()[1] == 0.0);
  CHECK(est.singular_vector()[4] == 0.0);
  REQUIRE(r->arg.has_value());
  CHECK(keep[r->arg.value().pos()] != 0);

  // a coupling entry in a row outside K is refused
  auto bad = a;
  bad[(1 * n) + 0] = 0.1;
  const auto mb = from_dense(5, bad);
  SigmaMinEstimator est_bad(analyze_or_fail(mb));
  REQUIRE(est_bad.set_mask(keep).has_value());
  const auto rb = est_bad.estimate(mb.values);
  REQUIRE_FALSE(rb.has_value());
  CHECK(rb.error().status == Status::invalid);

  // the empty mask is all unknowns again
  REQUIRE(est.set_mask({}).has_value());
  const auto all = est.estimate(m.values, o);
  REQUIRE(all.has_value());
  CHECK(all->sigma_min
        == doctest::Approx(dense_singular_values(n, a).front()).epsilon(1e-6));
}

TEST_CASE("sigma_min: falls to 0 approaching singularity")  // NOLINT
{
  // [[2, 1], [1, s]]: singular at s = 0.5
  double prev = HUGE_VAL;
  for (const double s : {2.0, 1.0, 0.7, 0.55, 0.501, 0.50001}) {
    const std::vector<double> a {2.0, 1.0, 1.0, s};
    const auto m = from_dense(2, a);
    SigmaMinEstimator est(analyze_or_fail(m));
    const auto r = est.estimate(m.values, {.max_iter = 200, .rel_tol = 1e-13});
    REQUIRE(r.has_value());
    CHECK(r->sigma_min < prev);
    CHECK(
        r->sigma_min
        == doctest::Approx(dense_singular_values(2, a).front()).epsilon(1e-6));
    prev = r->sigma_min;
  }
  CHECK(prev < 1e-4);
}

TEST_CASE("sigma_min: singular matrices, reuse, bad input")  // NOLINT
{
  // a zero column: the LU refuses, a result with singular set
  const std::vector<double> z {1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0};
  auto m = from_dense(3, z);
  // keep the (1, 1) slot structurally, value 0
  m.pattern.row_idx = {0, 1, 1, 2};
  m.pattern.col_ptr = {0, 2, 3, 4};
  m.values = {1.0, 2.0, 0.0, 3.0};
  SigmaMinEstimator est(analyze_or_fail(m));
  const auto r = est.estimate(m.values);
  REQUIRE(r.has_value());
  CHECK(r->singular);
  CHECK(r->sigma_min == 0.0);

  const std::vector<double> ok {1.0, 2.0, 1.0, 3.0};
  const double* v0 = nullptr;
  for (int k = 0; k < 3; ++k) {
    REQUIRE(est.estimate(ok).has_value());
    if (k == 0) {
      v0 = est.singular_vector().data();
    }
  }
  CHECK(est.singular_vector().data() == v0);

  const auto status = [](const Expected<SigmaMinResult>& e)
  { return e ? Status::ok : e.error().status; };
  CHECK(status(est.estimate(std::vector<double>(3, 1.0))) == Status::invalid);
  CHECK(status(est.estimate(ok, {.max_iter = 0})) == Status::invalid);
  CHECK(status(est.estimate(ok, {.rel_tol = -1.0})) == Status::invalid);
  CHECK(status(est.estimate(ok, {.power_iter = -1})) == Status::invalid);
  CHECK_FALSE(est.set_mask(std::vector<std::uint8_t>(2, 1)));
  CHECK_FALSE(est.set_mask(std::vector<std::uint8_t>(3, 0)));
}

}  // namespace sigma_min_test
