// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_growth_stats.cpp
 * @brief     Element growth of the builtin LU in `NumericStats`
 *            (`last_growth`, `max_growth`, `last_row_growth`)
 *
 * Invariants: a diagonal matrix has growth 1 (total and per row); known
 * values on constructed cases ([[delta, 1], [1, 1]]: 1/delta - 1;
 * Wilkinson's matrix: 2^(n-1)); a factor failing its growth test still
 * reports the growth; a pivot failure reports -1; `absolute` without a
 * growth limit computes nothing (-1); a 2x2 block pivot counts its own
 * entries; the stats never change a factor (solves bit for bit across
 * growth limits).
 */

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_growth_stats_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Mat
{
  Index n {0};
  Pattern pattern {};
  std::vector<double> values {};
};

/// CSC of a dense row-major matrix, the diagonal always stored.
Mat from_dense(Index n, const std::vector<double>& a)
{
  Mat m {.n = n};
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const double v = a[(ux(r) * ux(n)) + ux(c)];
      if (v != 0.0 || r == c) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

/// Wilkinson's growth matrix: 1 on the diagonal, -1 below it, 1 in the
/// last column; LU without pivoting has u_kn = 2^k, growth 2^(n-1).
Mat wilkinson(Index n)
{
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index r = 0; r < n; ++r) {
    for (Index c = 0; c < n; ++c) {
      double v = 0.0;
      if (c == n - 1 || r == c) {
        v = 1.0;
      } else if (c < r) {
        v = -1.0;
      }
      a[(ux(r) * ux(n)) + ux(c)] = v;
    }
  }
  return from_dense(n, a);
}

NumericStats factor_stats(const Mat& m, const Options& o, bool expect_ok)
{
  auto sym = analyze(Backend::builtin, m.pattern, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto r = num.factor(m.values);
  CHECK(r.has_value() == expect_ok);
  return num.stats();
}

}  // namespace

TEST_CASE("sparse LU growth: diagonal matrices have growth 1")  // NOLINT
{
  for (const Index n : {1, 3, 17}) {
    CAPTURE(n);
    std::vector<double> a(ux(n) * ux(n), 0.0);
    for (Index i = 0; i < n; ++i) {
      a[(ux(i) * ux(n)) + ux(i)] =
          (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i));
    }
    const auto st =
        factor_stats(from_dense(n, a), Options {}, /*expect_ok=*/true);
    CHECK(st.last_growth == doctest::Approx(1.0));
    CHECK(st.max_growth == doctest::Approx(1.0));
    CHECK(st.last_row_growth == doctest::Approx(1.0));
    CHECK(st.last_row_growth_row >= 0);
  }
}

TEST_CASE("sparse LU growth: [[delta, 1], [1, 1]]")  // NOLINT
{
  for (const double delta : {1e-1, 1e-3, 1e-6}) {
    CAPTURE(delta);
    const auto m = from_dense(2, {delta, 1.0, 1.0, 1.0});
    const auto st = factor_stats(m, Options {}, /*expect_ok=*/true);
    // d_1 = 1 - 1/delta, max|A| = 1
    const double g = (1.0 / delta) - 1.0;
    CHECK(st.last_growth == doctest::Approx(g));
    CHECK(st.last_row_growth == doctest::Approx(g));
    CHECK(st.last_row_growth_row == 1);
  }
}

TEST_CASE("sparse LU growth: Wilkinson's 2^(n-1)")  // NOLINT
{
  for (const Index n : {2, 5, 10, 20}) {
    CAPTURE(n);
    const auto m = wilkinson(n);
    const double g = std::ldexp(1.0, n - 1);
    const auto st = factor_stats(m, Options {}, /*expect_ok=*/true);
    CHECK(st.last_growth == doctest::Approx(g));
    CHECK(st.max_growth == doctest::Approx(g));
    CHECK(st.last_row_growth == doctest::Approx(g));
    CHECK(st.last_row_growth_row == n - 1);
  }
  SUBCASE("a factor failing the growth test still reports it")
  {
    const auto m = wilkinson(12);
    const auto st =
        factor_stats(m, Options {.growth_limit = 100.0}, /*expect_ok=*/false);
    CHECK(st.last_growth == doctest::Approx(2048.0));
  }
}

TEST_CASE("sparse LU growth: not computed / failed")  // NOLINT
{
  SUBCASE("absolute mode without a growth limit: no row maxima")
  {
    const auto st = factor_stats(wilkinson(6),
                                 Options {
                                     .pivot_mode = PivotMode::absolute,
                                     .growth_limit = 0.0,
                                 },
                                 /*expect_ok=*/true);
    CHECK(st.last_growth == doctest::Approx(-1.0));
    CHECK(st.last_row_growth == doctest::Approx(-1.0));
    CHECK(st.last_row_growth_row == -1);
  }
  SUBCASE("absolute mode with a growth limit: computed")
  {
    const auto st = factor_stats(wilkinson(6),
                                 Options {.pivot_mode = PivotMode::absolute},
                                 /*expect_ok=*/true);
    CHECK(st.last_growth == doctest::Approx(32.0));
  }
  SUBCASE("a pivot failure reports -1")
  {
    const auto st = factor_stats(
        from_dense(2, {0.0, 1.0, 1.0, 1.0}), Options {}, /*expect_ok=*/false);
    CHECK(st.last_growth == doctest::Approx(-1.0));
    CHECK(st.max_growth == doctest::Approx(-1.0));
  }
}

TEST_CASE("sparse LU growth: max over refactors, last of the last")  // NOLINT
{
  const auto w = wilkinson(8);
  auto sym = analyze(Backend::builtin, w.pattern, Options {});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(w.values).has_value());
  // the same pattern with the identity's values
  auto eye = w.values;
  for (Index c = 0; c < w.n; ++c) {
    for (Index q = w.pattern.col_ptr[c]; q < w.pattern.col_ptr[c + 1]; ++q) {
      eye[ux(q)] = w.pattern.row_idx[q] == c ? 1.0 : 0.0;
    }
  }
  REQUIRE(num.refactor(eye).has_value());
  CHECK(num.stats().last_growth == doctest::Approx(1.0));
  CHECK(num.stats().max_growth == doctest::Approx(128.0));
}

TEST_CASE("sparse LU growth: a 2x2 block pivot")  // NOLINT
{
  // [[0, 2], [2, 0]]: the block holds the max, growth 1
  const auto m = from_dense(2, {0.0, 2.0, 2.0, 0.0});
  const auto st = factor_stats(m,
                               Options {
                                   .block_pivot_starts = {0},
                               },
                               /*expect_ok=*/true);
  CHECK(st.last_block_pivots == 1);
  CHECK(st.last_growth == doctest::Approx(1.0));
  CHECK(st.last_row_growth == doctest::Approx(1.0));
}

TEST_CASE("sparse LU growth: the stats never change a factor")  // NOLINT
{
  // relative mode with and without the growth limit: the same solves
  const auto m = wilkinson(9);
  std::vector<double> b(ux(m.n), 0.0);
  for (Index i = 0; i < m.n; ++i) {
    b[ux(i)] = 1.0 / (1.0 + static_cast<double>(i));
  }
  std::vector<std::vector<double>> xs;
  for (const double limit : {0.0, 1e8}) {
    auto sym =
        analyze(Backend::builtin, m.pattern, Options {.growth_limit = limit});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    CHECK(num.stats().last_growth == doctest::Approx(256.0));
    auto x = b;
    REQUIRE(num.solve(x).has_value());
    xs.push_back(x);
  }
  REQUIRE(xs.size() == 2);
  for (std::size_t i = 0; i < b.size(); ++i) {
    CHECK(std::bit_cast<std::uint64_t>(xs[0][i])
          == std::bit_cast<std::uint64_t>(xs[1][i]));
  }
}

}  // namespace sparse_lu_growth_stats_test
