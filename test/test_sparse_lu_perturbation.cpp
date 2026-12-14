// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_perturbation.cpp
 * @brief     Static-pivot perturbation of the builtin LU
 *            (`Options::pivot_perturbation`, Li & Demmel)
 *
 * Invariants: off is the factor of before (same failures, same bits);
 * on, a healthy matrix is untouched bit for bit; a zero / tiny pivot is
 * replaced by sign(d)·sqrt(eps)·s and the refined solve reaches eps-level
 * berr (A and A^T); the count never exceeds the cap and past the cap the
 * factor fails as before; NaN pivots and all-zero rows are never
 * perturbed; the configurations without a correction are rejected.
 */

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
namespace sparse_lu_perturbation_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();
constexpr double k_sqrt_eps = 0x1p-26;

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

/// CSC of a dense row-major matrix; the diagonal is always stored (an
/// explicit 0 pivot is what the perturbation acts on).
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

/// `blocks` 2x2 blocks [[p, 1], [1, 1]]: pivot p (0 = singular for the
/// static order, though every block is nonsingular).
Mat zero_pivot_blocks(Index blocks, double p = 0.0)
{
  const Index n = 2 * blocks;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    const auto i = ux(2 * k);
    a[(i * ux(n)) + i] = p;
    a[(i * ux(n)) + i + 1] = 1.0;
    a[((i + 1) * ux(n)) + i] = 1.0;
    a[((i + 1) * ux(n)) + i + 1] = 1.0;
  }
  return from_dense(n, a);
}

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
  return from_dense(n, a);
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

Options perturbed(std::int32_t refine = 5, std::int32_t limit = 32)
{
  return Options {
      .refine_max_iter = refine,
      .pivot_perturbation = true,
      .perturbation_limit = limit,
  };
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

}  // namespace

TEST_CASE("sparse LU perturbation: off fails as before")  // NOLINT
{
  const auto m = zero_pivot_blocks(3);
  auto sym =
      analyze(Backend::builtin, m.pattern, Options {.refine_max_iter = 3});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto r = num.factor(m.values);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::singular);
  CHECK(r.error().col.value_of() == 0);
  CHECK(num.stats().last_perturbations == 0);
  // a tiny (not zero) pivot: tiny_pivot, as before
  const auto t = zero_pivot_blocks(2, 1e-14);
  auto st = analyze(Backend::builtin, t.pattern, Options {});
  REQUIRE(st.has_value());
  Numeric nt(*st);
  const auto rt = nt.factor(t.values);
  REQUIRE_FALSE(rt.has_value());
  CHECK(rt.error().status == Status::tiny_pivot);
}

TEST_CASE("sparse LU perturbation: a healthy matrix is untouched")  // NOLINT
{
  for (const std::uint32_t seed : {1U, 2U, 3U, 4U}) {
    CAPTURE(seed);
    const auto m = dominant(static_cast<Index>(10 + (9 * seed)), seed);
    const auto b = random_rhs(m.n, seed + 50U);
    auto s_off = analyze(Backend::builtin, m.pattern, Options {});
    auto s_on =
        analyze(Backend::builtin, m.pattern, perturbed(0, 4) /*refine 0*/);
    // refine 0 without caller_refines is rejected: use caller_refines
    CHECK_FALSE(s_on.has_value());
    s_on = analyze(Backend::builtin,
                   m.pattern,
                   Options {
                       .pivot_perturbation = true,
                       .caller_refines = true,
                   });
    REQUIRE(s_off.has_value());
    REQUIRE(s_on.has_value());
    Numeric off(*s_off);
    Numeric on(*s_on);
    REQUIRE(off.factor(m.values).has_value());
    REQUIRE(on.factor(m.values).has_value());
    CHECK(on.stats().last_perturbations == 0);
    for (const bool transpose : {false, true}) {
      auto x_off = b;
      auto x_on = b;
      REQUIRE((transpose ? off.solve_transpose(x_off) : off.solve(x_off))
                  .has_value());
      REQUIRE(
          (transpose ? on.solve_transpose(x_on) : on.solve(x_on)).has_value());
      CHECK(same_bits(x_off, x_on));
    }
  }
}

TEST_CASE("sparse LU perturbation: zero pivots, refined to eps")  // NOLINT
{
  const auto m = zero_pivot_blocks(5);
  auto sym = analyze(Backend::builtin, m.pattern, perturbed(10));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  CHECK(num.stats().last_perturbations == 5);
  CHECK(num.stats().perturbations == 5);
  for (const bool transpose : {false, true}) {
    CAPTURE(transpose);
    const auto b = random_rhs(m.n, transpose ? 8U : 7U);
    auto x = b;
    REQUIRE(
        (transpose ? num.solve_transpose(m.values, x) : num.solve(m.values, x))
            .has_value());
    const auto& st = num.stats();
    // the plain solve is that of A + E, |E| = sqrt(eps): berr ~ 1e-8
    CHECK(st.last_berr_initial > 1e3 * k_eps);
    CHECK(st.last_refine_steps >= 1);
    CHECK(st.last_berr <= 16.0 * k_eps);
    CHECK(backward_error(m.pattern, m.values, x, b, transpose).value_or(1.0)
          == doctest::Approx(st.last_berr));
  }
  // a refactor counts again (per factor), the total accumulates
  REQUIRE(num.refactor(m.values).has_value());
  CHECK(num.stats().last_perturbations == 5);
  CHECK(num.stats().perturbations == 10);
}

TEST_CASE("sparse LU perturbation: the count never exceeds the cap")  // NOLINT
{
  const auto m = zero_pivot_blocks(6);
  for (const std::int32_t cap : {1, 3, 5, 6, 7, 32}) {
    CAPTURE(cap);
    auto sym = analyze(Backend::builtin, m.pattern, perturbed(3, cap));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(m.values);
    CHECK(num.stats().last_perturbations <= cap);
    if (cap < 6) {
      // past the cap: the factor fails as without the option, at the
      // first pivot not perturbed (block cap, row 2·cap)
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::singular);
      CHECK(r.error().col.value_of() == 2 * cap);
      CHECK(num.stats().last_perturbations == cap);
      CHECK_FALSE(num.factored());
    } else {
      REQUIRE(r.has_value());
      CHECK(num.stats().last_perturbations == 6);
    }
  }
}

TEST_CASE("sparse LU perturbation: sign(d)·sqrt(eps)·s")  // NOLINT
{
  // [[p, 1], [1, 1]] with p tiny or zero (s = 1): the factors become
  // those of [[e, 1], [1, 1]], e = copysign(sqrt(eps), p) (-0 gives
  // -sqrt(eps)); caller_refines, plain solve of b = (1, 0): x0 = 1 /
  // (e − 1) = −x1, exact to an ulp here (powers of two)
  for (const double p : {-1e-14, 1e-14, 0.0, -0.0}) {
    CAPTURE(p);
    const auto m = zero_pivot_blocks(1, p);
    auto sym = analyze(Backend::builtin,
                       m.pattern,
                       Options {
                           .pivot_perturbation = true,
                           .caller_refines = true,
                       });
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    CHECK(num.stats().last_perturbations == 1);
    std::vector<double> x {1.0, 0.0};
    REQUIRE(num.solve(x).has_value());
    const double e = std::signbit(p) ? -k_sqrt_eps : k_sqrt_eps;
    CHECK(x[0] == doctest::Approx(1.0 / (e - 1.0)).epsilon(1e-13));
    CHECK(x[1] == doctest::Approx(-1.0 / (e - 1.0)).epsilon(1e-13));
    CHECK(num.stats().refined_solves == 0);
  }
}

TEST_CASE("sparse LU perturbation: the scale is the row's")  // NOLINT
{
  // row 0 scaled by 1e6: the perturbation scales with it, the refined
  // solve is the same eps-level berr (row-scale invariance of the test)
  std::vector<double> a {0.0, 1e6, 1.0, 1.0};
  const auto m = from_dense(2, a);
  auto sym = analyze(Backend::builtin, m.pattern, perturbed(5));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  CHECK(num.stats().last_perturbations == 1);
  const std::vector<double> b {3e6, 2.0};
  auto x = b;
  REQUIRE(num.solve(m.values, x).has_value());
  CHECK(num.stats().last_berr <= 16.0 * k_eps);
  CHECK(x[0] == doctest::Approx(-1.0));  // 1e6·x1 = 3e6, x0 + x1 = 2
  CHECK(x[1] == doctest::Approx(3.0));
}

TEST_CASE("sparse LU perturbation: NaN and empty rows still fail")  // NOLINT
{
  SUBCASE("NaN pivot")
  {
    auto m = zero_pivot_blocks(2);
    m.values[0] = std::numeric_limits<double>::quiet_NaN();
    auto sym = analyze(Backend::builtin, m.pattern, perturbed());
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid_value);
    CHECK(num.stats().last_perturbations == 0);
  }
  SUBCASE("an Inf off the pivot poisons the row")
  {
    auto m = zero_pivot_blocks(1);
    // CSC: column 0 = slots 0, 1 (rows 0, 1), column 1 = slots 2, 3;
    // row 0's off-diagonal a_01 is slot 2
    m.values[2] = std::numeric_limits<double>::infinity();
    auto sym = analyze(Backend::builtin, m.pattern, perturbed());
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE_FALSE(num.factor(m.values).has_value());
    CHECK(num.stats().last_perturbations == 0);
  }
  SUBCASE("an all-zero row (s = 0) is singular, not perturbed")
  {
    const auto m = from_dense(2, {1.0, 1.0, 0.0, 0.0});
    auto sym = analyze(Backend::builtin, m.pattern, perturbed());
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    // row 1 of A holds only its explicit zero diagonal and no L entry:
    // d_1 = 0 and s_1 = 0, nothing to scale a perturbation by
    const auto r = num.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().col.value_of() == 1);
    CHECK(num.stats().last_perturbations == 0);
  }
}

TEST_CASE("sparse LU perturbation: configurations rejected")  // NOLINT
{
  const auto m = zero_pivot_blocks(2);
  const auto msg = [&](const Options& o)
  {
    const auto s = analyze(Backend::builtin, m.pattern, o);
    REQUIRE_FALSE(s.has_value());
    CHECK(s.error().status == Status::invalid);
    return s.error().message;
  };
  SUBCASE("without refine nor caller_refines")
  {
    const auto text = msg(Options {.pivot_perturbation = true});
    CHECK(text.contains("refine_max_iter"));
    CHECK(text.contains("caller_refines"));
  }
  SUBCASE("absolute pivot mode")
  {
    auto o = perturbed();
    o.pivot_mode = PivotMode::absolute;
    CHECK(msg(o).contains("relative"));
  }
  SUBCASE("cap below 1")
  {
    CHECK(msg(perturbed(3, 0)).contains("perturbation_limit"));
  }
  SUBCASE("a pivot tolerance the perturbed pivot would fail")
  {
    auto o = perturbed();
    o.pivot_tolerance = 1e-6;
    CHECK(msg(o).contains("pivot_tolerance"));
  }
  SUBCASE("accepted: refine, or caller_refines")
  {
    CHECK(analyze(Backend::builtin, m.pattern, perturbed(1)).has_value());
    CHECK(analyze(Backend::builtin,
                  m.pattern,
                  Options {
                      .pivot_perturbation = true,
                      .caller_refines = true,
                  })
              .has_value());
  }
}

}  // namespace sparse_lu_perturbation_test
