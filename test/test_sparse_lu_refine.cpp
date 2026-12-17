// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_refine.cpp
 * @brief     Iterative refinement of the sparse LU solves
 *            (`Options::refine_max_iter`, `Numeric::solve(values, rhs)`)
 *
 * Invariants: off is the plain solve bit for bit (A and A^T); the
 * refined x never has a larger componentwise backward error than the
 * plain one; on a static-order LU with element growth (2x2 blocks
 * [[delta, 1], [1, 1]], the builtin eliminates delta first) refinement
 * brings berr from the growth level down to a few eps; stale factors
 * (a newer matrix of the same pattern) are approached; the step and
 * solve counts; option validation; `multiply` and `backward_error`.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_refine_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Mat
{
  Index n {0};
  std::vector<double> dense {};
  Pattern pattern {};
  std::vector<double> values {};
};

Mat from_dense(Index n, std::vector<double> dense)
{
  Mat m {.n = n, .dense = std::move(dense)};
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const double v = m.dense[(ux(r) * ux(n)) + ux(c)];
      if (v != 0.0) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

/// `blocks` 2x2 blocks [[delta_k, 1], [1, 1]] on the diagonal, delta_k
/// ~ 1e-6: the static order pivots on delta_k (it passes the relative
/// test, 1e-6 > 1e-12) and grows U by 1/delta_k, so the plain solve
/// loses ~6 digits in x_{2k} (berr ~ eps / delta_k).
Mat growth_blocks(Index blocks)
{
  const Index n = 2 * blocks;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    const auto i = ux(2 * k);
    const double delta = 1e-6 * (1.0 + (0.1 * static_cast<double>(k)));
    a[(i * ux(n)) + i] = delta;
    a[(i * ux(n)) + i + 1] = 1.0;
    a[((i + 1) * ux(n)) + i] = 1.0;
    a[((i + 1) * ux(n)) + i + 1] = 1.0;
  }
  return from_dense(n, std::move(a));
}

/// Nonsymmetric, diagonally dominant by rows (the static pivots pass).
Mat dominant(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const auto nn = ux(n);
  std::vector<double> a(nn * nn, 0.0);
  for (std::size_t r = 0; r < nn; ++r) {
    double sum = 0.0;
    for (std::size_t c = 0; c < nn; ++c) {
      if (r != c && unit(rng) < 0.3) {
        a[(r * nn) + c] = val(rng);
        sum += std::abs(a[(r * nn) + c]);
      }
    }
    a[(r * nn) + r] = sum + 1.0;
  }
  return from_dense(n, std::move(a));
}

std::vector<double> random_rhs(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> b(ux(n));
  for (auto& v : b) {
    v = val(rng);
  }
  return b;
}

Numeric factored(const Mat& m, const Options& opts)
{
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  return num;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
{
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::bit_cast<std::uint64_t>(a[i])
        != std::bit_cast<std::uint64_t>(b[i]))
    {
      return false;
    }
  }
  return true;
}

double berr_of(const Mat& m,
               const std::vector<double>& x,
               const std::vector<double>& b,
               bool transpose = false)
{
  return backward_error(m.pattern, m.values, x, b, transpose).value_or(-1.0);
}

}  // namespace

TEST_CASE("sparse LU refine: off is the plain solve bit for bit")  // NOLINT
{
  for (const auto& m : {growth_blocks(6), dominant(40, 3U), dominant(9, 11U)}) {
    const auto b = random_rhs(m.n, 5U);
    auto num = factored(m, Options {});
    REQUIRE(num.symbolic()->options().refine_max_iter == 0);
    for (const bool transpose : {false, true}) {
      CAPTURE(transpose);
      auto plain = b;
      auto off = b;
      if (transpose) {
        REQUIRE(num.solve_transpose(plain).has_value());
        REQUIRE(num.solve_transpose(m.values, off).has_value());
      } else {
        REQUIRE(num.solve(plain).has_value());
        REQUIRE(num.solve(m.values, off).has_value());
      }
      CHECK(same_bits(plain, off));
    }
    CHECK(num.stats().refined_solves == 0);
    CHECK(num.stats().refine_steps == 0);
    CHECK(num.stats().last_berr == doctest::Approx(-1.0));
    CHECK(num.stats().solves == 4);
  }
}

TEST_CASE("sparse LU refine: growth blocks, berr down to eps")  // NOLINT
{
  const auto m = growth_blocks(20);
  const auto b = random_rhs(m.n, 7U);
  auto num = factored(m, Options {.refine_max_iter = 4});
  SUBCASE("A x = b")
  {
    auto plain = b;
    REQUIRE(num.solve(plain).has_value());
    const double berr_plain = berr_of(m, plain, b);
    // the growth 1/delta = 1e6 costs ~6 digits; 20 random blocks keep
    // at least one far above eps
    CHECK(berr_plain > 1e3 * k_eps);
    auto x = b;
    REQUIRE(num.solve(m.values, x).has_value());
    const auto& st = num.stats();
    CHECK(st.refined_solves == 1);
    CHECK(st.last_refine_steps >= 1);
    CHECK(st.last_refine_steps <= 4);
    CHECK(st.last_berr_initial == doctest::Approx(berr_plain));
    CHECK(st.last_berr < st.last_berr_initial);
    CHECK(st.last_berr <= 16.0 * k_eps);
    CHECK(berr_of(m, x, b) == doctest::Approx(st.last_berr));
  }
  SUBCASE("A^T x = b")
  {
    auto x = b;
    REQUIRE(num.solve_transpose(m.values, x).has_value());
    const auto& st = num.stats();
    CHECK(st.refined_solves == 1);
    CHECK(st.last_berr <= st.last_berr_initial);
    CHECK(st.last_berr <= 16.0 * k_eps);
    CHECK(berr_of(m, x, b, true) == doctest::Approx(st.last_berr));
  }
}

TEST_CASE("sparse LU refine: zero-rhs rows (Arioli-Demmel-Duff)")  // NOLINT
{
  // blocks [[d, 0], [1, 1]] with natural order: threshold pivoting takes
  // column 0 on row 1, so x_{2k} (exactly 0: row 2k reads d x_{2k} = 0)
  // comes out as roundoff, e.g. 1e-17.  The componentwise berr of row
  // 2k is |d x| / |d x| = 1 whatever the roundoff: it asks for a
  // correction on every solve.  Arioli-Demmel-Duff measures that row
  // against ||A_i|| ||x||: rounding level, no step.  n = 80 > 64 (the
  // full residual, not the small-matrix sample).
  const Index blocks = 40;
  const Index n = 2 * blocks;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    const auto i = ux(2 * k);
    a[(i * ux(n)) + i] = 0.0371;
    a[((i + 1) * ux(n)) + i] = 1.0;
    a[((i + 1) * ux(n)) + i + 1] = 1.0;
  }
  const auto m = from_dense(n, a);
  std::vector<double> b(ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    b[ux((2 * k) + 1)] = 1.0 / (3.0 + static_cast<double>(k));
  }
  for (const auto mode :
       {BerrMode::componentwise, BerrMode::arioli_demmel_duff})
  {
    CAPTURE(berr_mode_name(mode));
    Options o;
    o.pivoting = Pivoting::threshold;
    o.ordering = Ordering::natural;
    o.refine_max_iter = 2;
    o.refine_berr = mode;
    auto sym = analyze(Backend::builtin, m.pattern, o);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    auto plain = b;
    REQUIRE(num.solve(plain).has_value());
    double noise = 0.0;
    for (Index k = 0; k < blocks; ++k) {
      noise = std::max(noise, std::abs(plain[ux(2 * k)]));
    }
    REQUIRE(noise > 0.0);  // the case needs roundoff in x_{2k}
    CHECK(noise < 1e-15);
    auto x = b;
    REQUIRE(num.solve(m.values, x).has_value());
    const auto st = num.stats();
    if (mode == BerrMode::componentwise) {
      CHECK(st.last_berr_initial == doctest::Approx(1.0));
      CHECK(st.last_refine_steps >= 1);
    } else {
      CHECK(st.last_berr_initial <= o.refine_tol);
      CHECK(st.last_refine_steps == 0);
      CHECK(x == plain);  // no step: the plain solve
    }
  }
  CHECK(berr_mode_name(BerrMode::arioli_demmel_duff) == "arioli_demmel_duff");
  CHECK(parse_berr_mode("Componentwise") == BerrMode::componentwise);
  CHECK(parse_berr_mode("arioli_demmel_duff") == BerrMode::arioli_demmel_duff);
  CHECK_FALSE(parse_berr_mode("normwise").has_value());
  CHECK(Options {}.refine_berr == BerrMode::arioli_demmel_duff);
}

TEST_CASE("sparse LU refine: berr never increases")  // NOLINT
{
  for (std::uint32_t seed = 1; seed <= 12; ++seed) {
    CAPTURE(seed);
    const auto m = seed % 3 == 0
        ? growth_blocks(static_cast<Index>(seed))
        : dominant(static_cast<Index>(5 + (7 * seed)), seed);
    for (const std::int32_t iters : {1, 2, 5}) {
      CAPTURE(iters);
      for (const double tol : {0.0, k_eps}) {
        auto num = factored(m,
                            Options {
                                .refine_max_iter = iters,
                                .refine_tol = tol,
                            });
        for (const bool transpose : {false, true}) {
          const auto b = random_rhs(m.n, seed + 100U);
          auto x = b;
          const auto r = transpose ? num.solve_transpose(m.values, x)
                                   : num.solve(m.values, x);
          REQUIRE(r.has_value());
          const auto& st = num.stats();
          CHECK(st.last_berr <= st.last_berr_initial);
          CHECK(st.last_berr >= 0.0);
          CHECK(st.last_refine_steps >= 0);
          CHECK(st.last_refine_steps <= iters);
          CHECK(berr_of(m, x, b, transpose) == doctest::Approx(st.last_berr));
        }
      }
    }
  }
}

TEST_CASE("sparse LU refine: solve and step counts")  // NOLINT
{
  const auto m = growth_blocks(10);
  auto num = factored(m, Options {.refine_max_iter = 3});
  auto x = random_rhs(m.n, 9U);
  REQUIRE(num.solve(m.values, x).has_value());
  const auto& st = num.stats();
  // one plain solve, one per correction tried
  CHECK(st.solves == 1 + st.last_refine_steps);
  CHECK(st.refine_steps == st.last_refine_steps);
  auto y = random_rhs(m.n, 10U);
  REQUIRE(num.solve(m.values, y).has_value());
  CHECK(num.stats().refined_solves == 2);
  CHECK(num.stats().refine_steps >= num.stats().last_refine_steps);
}

TEST_CASE("sparse LU refine: a loose target takes no step")  // NOLINT
{
  const auto m = growth_blocks(8);
  const auto b = random_rhs(m.n, 4U);
  auto num = factored(m,
                      Options {
                          .refine_max_iter = 5,
                          .refine_tol = 1.0,
                      });
  auto plain = b;
  REQUIRE(num.solve(plain).has_value());
  auto x = b;
  REQUIRE(num.solve(m.values, x).has_value());
  CHECK(num.stats().last_refine_steps == 0);
  CHECK(same_bits(plain, x));
}

TEST_CASE("sparse LU refine: stale factors approach the new matrix")  // NOLINT
{
  // factor A0, solve with A1 = A0 + a small perturbation of the same
  // pattern: the corrections are a Richardson iteration on A1
  const auto m0 = dominant(30, 21U);
  auto m1 = m0;
  for (std::size_t q = 0; q < m1.values.size(); ++q) {
    m1.values[q] *= 1.0 + (1e-3 * static_cast<double>((q % 7) + 1));
  }
  auto num = factored(m0, Options {.refine_max_iter = 30});
  const auto b = random_rhs(m0.n, 22U);
  auto x = b;
  REQUIRE(num.solve(m1.values, x).has_value());
  const auto& st = num.stats();
  CHECK(st.last_berr_initial > 1e-6);  // the stale solve is off by ~1e-3
  CHECK(st.last_berr < 1e-3 * st.last_berr_initial);
  CHECK(st.last_refine_steps >= 2);
  CHECK(berr_of(m1, x, b) == doctest::Approx(st.last_berr));
}

TEST_CASE("sparse LU refine: argument and option errors")  // NOLINT
{
  const auto m = dominant(6, 2U);
  SUBCASE("negative max_iter / bad tol are invalid at analyze")
  {
    CHECK_FALSE(
        analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = -1})
            .has_value());
    for (const double tol : {-1.0,
                             std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()})
    {
      CAPTURE(tol);
      const auto s =
          analyze(Backend::builtin, m.pattern, Options {.refine_tol = tol});
      REQUIRE_FALSE(s.has_value());
      CHECK(s.error().status == Status::invalid);
      CHECK(s.error().message.contains("refine_tol"));
    }
  }
  SUBCASE("wrong value count / rhs size / unfactored")
  {
    auto sym =
        analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = 2});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    auto x = random_rhs(m.n, 1U);
    const auto unf = num.solve(m.values, x);
    REQUIRE_FALSE(unf.has_value());
    CHECK(unf.error().status == Status::invalid);
    REQUIRE(num.factor(m.values).has_value());
    const std::vector<double> short_values(m.values.size() - 1, 1.0);
    const auto bad_v = num.solve(short_values, x);
    REQUIRE_FALSE(bad_v.has_value());
    CHECK(bad_v.error().status == Status::invalid);
    std::vector<double> long_rhs(ux(m.n) + 3, 1.0);
    const auto bad_b = num.solve(m.values, long_rhs);
    REQUIRE_FALSE(bad_b.has_value());
    CHECK(bad_b.error().status == Status::invalid);
    CHECK(num.stats().refined_solves == 0);
  }
  SUBCASE("options differing in refine are distinct cache entries")
  {
    SymbolicCache cache;
    const auto a = cache.get(Backend::builtin, m.pattern, Options {});
    const auto b =
        cache.get(Backend::builtin, m.pattern, Options {.refine_max_iter = 1});
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(a->get() != b->get());
    CHECK(cache.size() == 2);
  }
}

TEST_CASE(
    "sparse LU refine: no allocation after the first refined solve")  // NOLINT
{
  const auto m = growth_blocks(5);
  auto num = factored(m, Options {.refine_max_iter = 2});
  auto x = random_rhs(m.n, 3U);
  REQUIRE(num.solve(m.values, x).has_value());
  const auto bytes = num.memory_bytes();
  for (int k = 0; k < 4; ++k) {
    auto y = random_rhs(m.n, 30U + static_cast<std::uint32_t>(k));
    REQUIRE(num.solve(m.values, y).has_value());
    REQUIRE(num.solve_transpose(m.values, y).has_value());
  }
  CHECK(num.memory_bytes() == bytes);
}

TEST_CASE("sparse LU multiply and backward_error")  // NOLINT
{
  const auto m = dominant(12, 17U);
  const auto x = random_rhs(m.n, 18U);
  for (const bool transpose : {false, true}) {
    CAPTURE(transpose);
    std::vector<double> y(ux(m.n), 0.0);
    multiply(m.pattern, m.values, x, y, transpose);
    for (Index i = 0; i < m.n; ++i) {
      double ref = 0.0;
      for (Index j = 0; j < m.n; ++j) {
        const double a = transpose ? m.dense[(ux(j) * ux(m.n)) + ux(i)]
                                   : m.dense[(ux(i) * ux(m.n)) + ux(j)];
        ref += a * x[ux(j)];
      }
      CHECK(y[ux(i)] == doctest::Approx(ref).epsilon(1e-13));
    }
    // b = op(A) x exactly as multiply computed it: the residual of x is
    // the rounding of the same sums, berr a few eps at most
    CHECK(berr_of(m, x, y, transpose) <= 8.0 * k_eps);
  }
  SUBCASE("0/0 rows read as 0, x = 0 gives 1, NaN gives +Inf")
  {
    // A = diag(1, 0): row 1 is empty (backward_error needs no LU)
    const auto d = from_dense(2, {1.0, 0.0, 0.0, 0.0});
    CHECK(
        backward_error(
            d.pattern, d.values, std::vector {0.0, 0.0}, std::vector {0.0, 0.0})
            .value_or(-1.0)
        == doctest::Approx(0.0));
    // |r| <= |A||x| + |b| always: x = 0 is the worst, berr = 1
    CHECK(
        backward_error(
            d.pattern, d.values, std::vector {0.0, 0.0}, std::vector {0.0, 1.0})
            .value_or(0.0)
        == doctest::Approx(1.0));
    CHECK(std::isinf(
        backward_error(
            d.pattern,
            d.values,
            std::vector {std::numeric_limits<double>::quiet_NaN(), 0.0},
            std::vector {1.0, 0.0})
            .value_or(0.0)));
  }
  SUBCASE("size mismatch: nullopt")
  {
    CHECK_FALSE(
        backward_error(m.pattern, m.values, std::vector {1.0}, x).has_value());
    CHECK_FALSE(backward_error(m.pattern, std::vector {1.0}, x, x).has_value());
  }
}

}  // namespace sparse_lu_refine_test
