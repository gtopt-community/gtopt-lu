// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex.cpp
 * @brief     ComplexNumeric: factor / refactor / the three solves against
 *            the dense reference, every option set, refinement, condest,
 *            the call contract, the shared Symbolic, the backend refusal
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "complex_test_support.hpp"

namespace sparse_lu_complex_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

/// c of the backward-error floor c·eps (componentwise, Oettli–Prager).
/// The complex operations cost a few roundings each: measured max over
/// this file's cases with refinement off ~ 30 eps on the weak matrices
/// (2026-12-14, g++-15); 1e3 is the project's roundoff-floor convention.
constexpr double k_c = 1e3;

std::vector<Complex> rhs_of(Index n, std::uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::vector<Complex> b(ux(n));
  for (auto& v : b) {
    v = random_complex(rng);
  }
  return b;
}

std::vector<std::pair<std::string, Options>> option_sets(Index n)
{
  std::vector<std::pair<std::string, Options>> sets;
  sets.emplace_back("default", Options {});
  sets.emplace_back("scaled", Options {.scaling = Scaling::max});
  sets.emplace_back("absolute", Options {.pivot_mode = PivotMode::absolute});
  for (const auto o : {Ordering::natural, Ordering::btf, Ordering::btf_md}) {
    sets.emplace_back(std::string("threshold_") + std::string(ordering_name(o)),
                      Options {
                          .pivoting = Pivoting::threshold,
                          .ordering = o,
                      });
  }
  sets.emplace_back("threshold_scaled",
                    Options {
                        .pivoting = Pivoting::threshold,
                        .scaling = Scaling::max,
                    });
  sets.emplace_back("fallback", Options {.threshold_fallback = true});
  std::vector<Index> pairs;
  for (Index k = 0; k + 1 < n; k += 2) {
    pairs.push_back(k);
  }
  sets.emplace_back("blocks", Options {.block_pivot_starts = pairs});
  sets.emplace_back("refined", Options {.refine_max_iter = 3});
  return sets;
}

/// op(A) x = b by the LU and by the dense reference: the backward error
/// at the floor and the forward error within κ·eps of the reference.
void check_solves(const Mat<Complex>& a, ComplexNumeric& lu, double kappa)
{
  const auto b = rhs_of(a.n, 99);
  for (const auto op :
       {SolveOp::none, SolveOp::transpose, SolveOp::conjugate_transpose})
  {
    CAPTURE(static_cast<int>(op));
    std::vector<Complex> x = b;
    REQUIRE(lu.solve(op, a.values, x));
    const auto berr = backward_error(a.pattern, a.values, x, b, op);
    REQUIRE(berr.has_value());
    CHECK(berr.value_or(1.0) <= k_c * k_eps);
    std::vector<Complex> ref = b;
    REQUIRE(dense_solve(a, op, ref));
    CHECK(rel_diff<Complex>(x, ref) <= k_c * k_eps * std::max(kappa, 1.0));
  }
}

}  // namespace

TEST_CASE("complex LU: random matrices, every option set, three solves")
// NOLINT
{
  struct Case
  {
    std::string name;
    Mat<Complex> a;
  };
  std::vector<Case> cases;
  cases.push_back({.name = "dominant", .a = random_sparse(50, 4, 1.5, 1)});
  cases.push_back({.name = "weak", .a = random_sparse(50, 5, 0.3, 2)});
  cases.push_back({.name = "dense_small", .a = random_sparse(12, 12, 0.5, 3)});
  for (const auto& [name, a] : cases) {
    const auto kappa = dense_kappa1(a);
    REQUIRE(kappa.has_value());
    for (const auto& [oname, opts] : option_sets(a.n)) {
      CAPTURE(name);
      CAPTURE(oname);
      auto sym = analyze(Backend::builtin, a.pattern, opts);
      REQUIRE(sym);
      ComplexNumeric lu(*sym);
      const auto ok = lu.factor(a.values);
      if (!ok) {
        // the static order may meet a tiny pivot on the weak matrices:
        // only a pivot failure is acceptable, and threshold pivoting
        // must not fail
        CHECK(opts.pivoting == Pivoting::static_order);
        CHECK((ok.error().status == Status::tiny_pivot
               || ok.error().status == Status::growth));
        continue;
      }
      check_solves(a, lu, kappa.value_or(1.0));
      // refactor with new values on the same pattern, then the solves
      auto a2 = a;
      for (auto& v : a2.dense) {
        v *= Complex {1.0, 0.25};
      }
      refresh_values(a2);
      REQUIRE(lu.refactor(a2.values));
      check_solves(a2, lu, dense_kappa1(a2).value_or(1.0));
      CHECK(lu.stats().factors >= 1);
      CHECK(lu.stats().refactors == 1);
      CHECK(lu.stats().last_growth >= 0.0);
      CHECK(lu.stats().last_pivot_ratio > 0.0);
    }
  }
}

TEST_CASE(
    "complex LU: zero diagonal needs threshold pivoting or the "
    "fallback")  // NOLINT
{
  // a complex permutation-like matrix: zero diagonal, a cyclic structure
  const Index n = 30;
  std::vector<Complex> d(ux(n) * ux(n));
  std::mt19937_64 rng(5);  // NOLINT(bugprone-random-generator-seed)
  for (Index i = 0; i < n; ++i) {
    d[(ux(i) * ux(n)) + ux((i + 1) % n)] = {2.0, 1.0};
    d[(ux(i) * ux(n)) + ux((i + 7) % n)] = random_complex(rng) * 0.3;
  }
  const auto a = from_dense(n, d, /*keep_diag=*/false);
  {
    auto sym = analyze(Backend::builtin, a.pattern, {});
    REQUIRE_FALSE(sym);  // structurally zero diagonal
    CHECK(sym.error().status == Status::singular);
  }
  for (const auto& opts :
       {
           Options {.pivoting = Pivoting::threshold},
           Options {.threshold_fallback = true},
       })
  {
    auto sym = analyze(Backend::builtin, a.pattern, opts);
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    check_solves(a, lu, dense_kappa1(a).value_or(1.0));
    if (opts.threshold_fallback) {
      CHECK(lu.stats().last_threshold_fallback == 1);
    }
  }
}

TEST_CASE("complex LU: 2x2 block pivots on pure-imaginary-coupled pairs")
// NOLINT
{
  // rows (2k, 2k+1): a zero diagonal inside each pair, the pair block
  // [[0, a], [b, 0]] nonsingular: scalar pivots fail, blocks pass
  const Index n = 20;
  std::vector<Complex> d(ux(n) * ux(n));
  std::mt19937_64 rng(6);  // NOLINT(bugprone-random-generator-seed)
  // couplings (k, k+3) above and (k+2, k) below: their elimination
  // lands on the next pair's off-diagonal, so every diagonal stays 0
  for (Index k = 0; k < n; k += 2) {
    d[(ux(k) * ux(n)) + ux(k + 1)] = {0.0, 3.0};
    d[(ux(k + 1) * ux(n)) + ux(k)] = {1.0, -2.0};
    if (k + 3 < n) {
      d[(ux(k) * ux(n)) + ux(k + 3)] = random_complex(rng) * 0.2;
      d[(ux(k + 2) * ux(n)) + ux(k)] = random_complex(rng) * 0.2;
    }
  }
  const auto a = from_dense(n, d, /*keep_diag=*/true);
  std::vector<Index> pairs;
  for (Index k = 0; k < n; k += 2) {
    pairs.push_back(k);
  }
  {
    auto sym = analyze(Backend::builtin, a.pattern, {});
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    const auto ok = lu.factor(a.values);
    REQUIRE_FALSE(ok);
    CHECK(ok.error().status == Status::singular);
  }
  auto sym = analyze(
      Backend::builtin, a.pattern, Options {.block_pivot_starts = pairs});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  REQUIRE(lu.factor(a.values));
  CHECK(lu.stats().last_block_pivots == n / 2);
  check_solves(a, lu, dense_kappa1(a).value_or(1.0));
}

TEST_CASE(
    "complex LU: static-pivot perturbation keeps the pivot phase and "
    "refinement repairs the solve")  // NOLINT
{
  // 2x2 blocks [[ε e^{jπ/3}, 1 + j], [1, 1]] (well conditioned, a tiny
  // static pivot) on the diagonal, weakly coupled to their neighbours
  const Index n = 40;
  std::vector<Complex> d(ux(n) * ux(n));
  std::mt19937_64 rng(7);  // NOLINT(bugprone-random-generator-seed)
  for (Index k = 0; k < n; k += 2) {
    d[(ux(k) * ux(n)) + ux(k)] = std::polar(1e-14, std::numbers::pi / 3.0);
    d[(ux(k) * ux(n)) + ux(k + 1)] = {1.0, 1.0};
    d[(ux(k + 1) * ux(n)) + ux(k)] = {1.0, 0.0};
    d[(ux(k + 1) * ux(n)) + ux(k + 1)] = {1.0, 0.0};
    if (k + 2 < n) {
      d[(ux(k + 1) * ux(n)) + ux(k + 2)] = random_complex(rng) * 0.05;
      d[(ux(k + 2) * ux(n)) + ux(k + 1)] = random_complex(rng) * 0.05;
    }
  }
  const auto a = from_dense(n, d);
  auto sym = analyze(Backend::builtin,
                     a.pattern,
                     Options {
                         .pivot_tolerance = 1e-10,
                         .growth_limit = 0.0,  // a perturbed pivot grows U
                         .refine_max_iter = 8,
                         .pivot_perturbation = true,
                     });
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  const auto ok = lu.factor(a.values);
  REQUIRE_MESSAGE(ok, (ok ? std::string {} : ok.error().message));
  CHECK(lu.stats().last_perturbations == n / 2);
  const auto b = rhs_of(a.n, 3);
  std::vector<Complex> x = b;
  REQUIRE(lu.solve(a.values, x));
  CHECK(lu.stats().last_refine_steps >= 1);
  CHECK(lu.stats().last_berr <= lu.stats().last_berr_initial);
  CHECK(lu.stats().last_berr <= k_c * k_eps);
}

TEST_CASE(
    "complex LU: refinement off is the plain solve bit for bit; on "
    "it never raises berr")  // NOLINT
{
  const auto a = random_sparse(60, 5, 0.25, 8);
  const auto b = rhs_of(a.n, 4);
  for (const auto op :
       {SolveOp::none, SolveOp::transpose, SolveOp::conjugate_transpose})
  {
    auto sym0 = analyze(Backend::builtin, a.pattern, {});
    auto sym3 =
        analyze(Backend::builtin, a.pattern, Options {.refine_max_iter = 3});
    REQUIRE(sym0);
    REQUIRE(sym3);
    ComplexNumeric lu0(*sym0);
    ComplexNumeric lu3(*sym3);
    if (!lu0.factor(a.values) || !lu3.factor(a.values)) {
      continue;  // a static tiny pivot: covered elsewhere
    }
    std::vector<Complex> plain = b;
    std::vector<Complex> off = b;
    REQUIRE(lu0.solve(op, plain));
    REQUIRE(lu0.solve(op, a.values, off));
    CHECK(plain == off);
    std::vector<Complex> on = b;
    REQUIRE(lu3.solve(op, a.values, on));
    CHECK(lu3.stats().last_berr <= lu3.stats().last_berr_initial);
    const auto berr = backward_error(a.pattern, a.values, on, b, op);
    CHECK(berr.value_or(1.0) == doctest::Approx(lu3.stats().last_berr));
  }
}

TEST_CASE(
    "complex LU: condest is a lower bound of κ1 within a small "
    "factor")  // NOLINT
{
  for (const auto& [name, a] :
       {
           std::pair {std::string("dominant"), random_sparse(40, 4, 2.0, 9)},
           std::pair {std::string("weak"), random_sparse(40, 5, 0.2, 10)},
           std::pair {std::string("dense"), random_sparse(15, 15, 0.4, 11)},
       })
  {
    CAPTURE(name);
    auto sym = analyze(
        Backend::builtin, a.pattern, Options {.pivoting = Pivoting::threshold});
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    const auto est = lu.condest(a.values);
    REQUIRE(est);
    const auto exact = dense_kappa1(a);
    REQUIRE(exact.has_value());
    CHECK(est.value_or(0.0) <= exact.value_or(0.0) * (1.0 + 1e-10));
    CHECK(est.value_or(0.0) >= exact.value_or(0.0) / 10.0);
    CHECK(lu.stats().last_condest == est.value_or(-1.0));
  }
}

TEST_CASE("complex LU: the call contract")  // NOLINT
{
  const auto a = random_sparse(10, 3, 1.5, 12);
  auto sym = analyze(Backend::builtin, a.pattern, {});
  REQUIRE(sym);
  SUBCASE("solve before a factor, wrong sizes")
  {
    ComplexNumeric lu(*sym);
    std::vector<Complex> x(10);
    CHECK(lu.solve(x).error().status == Status::invalid);
    CHECK(lu.solve_transpose(x).error().status == Status::invalid);
    CHECK(lu.solve_conjugate_transpose(x).error().status == Status::invalid);
    CHECK_FALSE(lu.condest(a.values));
    std::vector<Complex> short_values(3);
    CHECK(lu.factor(short_values).error().status == Status::invalid);
    REQUIRE(lu.factor(a.values));
    std::vector<Complex> wrong(9);
    CHECK(lu.solve(wrong).error().status == Status::invalid);
    CHECK(lu.refactor(short_values).error().status == Status::invalid);
  }
  SUBCASE("NaN / Inf: in the values, in the rhs")
  {
    ComplexNumeric lu(*sym);
    auto bad = a.values;
    bad[3] = {0.0, std::numeric_limits<double>::quiet_NaN()};
    const auto ok = lu.factor(bad);
    REQUIRE_FALSE(ok);
    CHECK(ok.error().status == Status::invalid_value);
    CHECK_FALSE(lu.factored());
    REQUIRE(lu.factor(a.values));
    std::vector<Complex> x(10, Complex {1.0, 1.0});
    x[4] = {std::numeric_limits<double>::infinity(), 0.0};
    CHECK(lu.solve(x).error().status == Status::invalid_value);
  }
  SUBCASE("a moved-from object is unfactored")
  {
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    ComplexNumeric other(std::move(lu));
    CHECK(other.factored());
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    CHECK_FALSE(lu.factored());
    std::vector<Complex> x(10, Complex {1.0, 0.0});
    CHECK(other.solve(x));
  }
  SUBCASE("no allocation after the first factor")
  {
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    const auto bytes = lu.memory_bytes();
    for (int k = 0; k < 5; ++k) {
      REQUIRE(lu.refactor(a.values));
      std::vector<Complex> x(10, Complex {1.0, -1.0});
      REQUIRE(lu.solve_conjugate_transpose(x));
    }
    CHECK(lu.memory_bytes() == bytes);
    CHECK(lu.fill_nnz() >= static_cast<std::size_t>(a.pattern.nnz()));
  }
}

TEST_CASE(
    "complex LU: one Symbolic shared by real and complex factors on "
    "several threads")  // NOLINT
{
  const auto a = random_sparse(80, 5, 1.3, 13);
  auto sym = analyze(Backend::builtin, a.pattern, {});
  REQUIRE(sym);
  const SymbolicPtr& shared = *sym;
  std::vector<double> real_values(a.values.size());
  for (std::size_t q = 0; q < real_values.size(); ++q) {
    real_values[q] = a.values[q].real() + (q % 3 == 0 ? 5.0 : 0.0);
  }
  constexpr int k_threads = 4;
  std::vector<double> worst(k_threads, 0.0);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            if (t % 2 == 0) {
              ComplexNumeric lu(shared);
              for (int rep = 0; rep < 20; ++rep) {
                if (!lu.refactor(a.values)) {
                  worst[static_cast<std::size_t>(t)] = 1.0;
                  return;
                }
                auto b = rhs_of(a.n, static_cast<std::uint64_t>(rep));
                auto x = b;
                if (!lu.solve(x)) {
                  worst[static_cast<std::size_t>(t)] = 1.0;
                  return;
                }
                worst[static_cast<std::size_t>(t)] = std::max(
                    worst[static_cast<std::size_t>(t)],
                    backward_error(a.pattern, a.values, x, b).value_or(1.0));
              }
            } else {
              Numeric lu(shared);
              for (int rep = 0; rep < 20; ++rep) {
                if (!lu.refactor(real_values)) {
                  worst[static_cast<std::size_t>(t)] = 1.0;
                  return;
                }
                std::vector<double> b(ux(a.n), 1.0);
                auto x = b;
                if (!lu.solve(x)) {
                  worst[static_cast<std::size_t>(t)] = 1.0;
                  return;
                }
                worst[static_cast<std::size_t>(t)] = std::max(
                    worst[static_cast<std::size_t>(t)],
                    backward_error(a.pattern, real_values, x, b).value_or(1.0));
              }
            }
          });
    }
  }
  for (const double w : worst) {
    CHECK(w <= k_c * k_eps);
  }
}

namespace
{
// A foreign (non-builtin) backend table: analyze / factor never reached
// by ComplexNumeric, which must refuse it before reading any handle.
void fake_free(void* /*h*/) noexcept {}
const Symbolic::Ops k_fake_ops {
    .abi = k_backend_abi,
    .backend = Backend::klu,
    .license = "test",
    .free_symbolic = fake_free,
    .free_numeric = fake_free,
};
}  // namespace

TEST_CASE("complex LU: a non-builtin backend is refused cleanly")  // NOLINT
{
  const auto a = random_sparse(6, 2, 1.5, 14);
  CHECK(supports_complex(Backend::builtin));
  CHECK_FALSE(supports_complex(Backend::klu));
  CHECK_FALSE(supports_complex(Backend::superlu));
  CHECK_FALSE(supports_complex(Backend::eigen));
  auto sym = std::make_shared<const Symbolic>(
      Backend::klu, a.pattern, &k_fake_ops, nullptr, Options {});
  ComplexNumeric lu(sym);
  const auto ok = lu.factor(a.values);
  REQUIRE_FALSE(ok);
  CHECK(ok.error().status == Status::unavailable);
  CHECK(ok.error().message.find("real-only") != std::string::npos);
  CHECK_FALSE(lu.factored());
  std::vector<Complex> x(6);
  CHECK(lu.solve(x).error().status == Status::invalid);
}

TEST_CASE("complex LU: multiply and backward_error")  // NOLINT
{
  const auto a = random_sparse(25, 4, 0.7, 15);
  const auto x = rhs_of(a.n, 5);
  for (const auto op :
       {SolveOp::none, SolveOp::transpose, SolveOp::conjugate_transpose})
  {
    std::vector<Complex> y(ux(a.n));
    multiply(a.pattern, a.values, x, y, op);
    const auto m = dense_op(a, op);
    for (Index r = 0; r < a.n; ++r) {
      Complex acc {};
      for (Index c = 0; c < a.n; ++c) {
        acc += m[(ux(r) * ux(a.n)) + ux(c)] * x[ux(c)];
      }
      CHECK(std::abs(acc - y[ux(r)]) <= 1e-13 * (1.0 + std::abs(acc)));
    }
    // y = op(A) x exactly solved: berr at the floor
    CHECK(backward_error(a.pattern, a.values, x, y, op).value_or(1.0)
          <= 10.0 * k_eps);
  }
  std::vector<Complex> wrong(3);
  CHECK_FALSE(backward_error(a.pattern, a.values, wrong, x).has_value());
  static_assert(std::same_as<NumericFor<double>, Numeric>);
  static_assert(std::same_as<NumericFor<Complex>, ComplexNumeric>);
}

}  // namespace sparse_lu_complex_test
