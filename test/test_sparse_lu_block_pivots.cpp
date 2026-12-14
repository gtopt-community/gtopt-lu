// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_block_pivots.cpp
 * @brief     2x2 block pivots of the builtin LU on declared pairs
 *            (`Options::block_pivot_starts`)
 *
 * Invariants: no pairs is the LU of before bit for bit; declared pairs
 * that are never needed change no value (only the structure may grow);
 * matrices whose scalar pivots fail but whose 2x2 blocks are fine
 * ([[0, 1], [1, 0]] swaps, bus-like [[b, g], [g, -b]] with b ~ 0) factor
 * and solve A x = b and A^T x = b to a few eps of backward error, with
 * the block multipliers of later rows exercised; a singular block falls
 * to the scalar remedies; refinement and refactor interplay; the
 * symbolic union of the pairs; option validation.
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
#include <gtlu/sparse_lu_backend.hpp>

using namespace gtlu;
namespace sparse_lu_block_pivots_test
{
using namespace gtlu;
using gtlu::Options;
namespace detail = gtlu::detail;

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

std::vector<Index> all_pairs(Index n)
{
  std::vector<Index> s;
  for (Index k = 0; k + 1 < n; k += 2) {
    s.push_back(k);
  }
  return s;
}

/// m swap blocks c_k·[[0, 1], [1, 0]] on the diagonal, random coupling
/// above the block diagonal (density 0.3) and, with `lower`, small
/// coupling below it.  Every scalar pivot of the first block is 0.
Mat swap_blocks(Index m, std::uint32_t seed, double lower)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const Index n = 2 * m;
  const auto nn = ux(n);
  std::vector<double> a(nn * nn, 0.0);
  for (Index k = 0; k < m; ++k) {
    const auto i = ux(2 * k);
    const double c = 1.0 + unit(rng);
    a[(i * nn) + i + 1] = c;
    a[((i + 1) * nn) + i] = c;
  }
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t col = 0; col < nn; ++col) {
      if (r / 2 == col / 2 || unit(rng) >= 0.3) {
        continue;
      }
      if (col > r) {
        a[(r * nn) + col] = val(rng);
      } else if (lower > 0.0) {
        a[(r * nn) + col] = lower * val(rng);
      }
    }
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

Options with_pairs(std::vector<Index> starts, std::int32_t refine = 0)
{
  return Options {
      .refine_max_iter = refine,
      .block_pivot_starts = std::move(starts),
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

double berr(const Mat& m,
            const std::vector<double>& x,
            const std::vector<double>& b,
            bool transpose)
{
  return backward_error(m.pattern, m.values, x, b, transpose).value_or(1.0);
}

/// Factor with `opts` and solve A x = b, A^T x = b; checks berr.
void check_solves(const Mat& m,
                  const Options& opts,
                  std::int32_t expect_blocks,
                  double tol)
{
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto r = num.factor(m.values);
  REQUIRE(r.has_value());
  if (expect_blocks >= 0) {
    CHECK(num.stats().last_block_pivots == expect_blocks);
  } else {
    CHECK(num.stats().last_block_pivots >= 1);
  }
  for (const bool transpose : {false, true}) {
    CAPTURE(transpose);
    const auto b = random_rhs(m.n, transpose ? 2U : 1U);
    auto x = b;
    REQUIRE((transpose ? num.solve_transpose(x) : num.solve(x)).has_value());
    CHECK(berr(m, x, b, transpose) <= tol);
  }
}

}  // namespace

TEST_CASE("sparse LU block pivots: no pairs is the LU of before")  // NOLINT
{
  const auto m = swap_blocks(6, 3U, 0.0);
  const auto plain = from_dense(4,
                                {4.0,
                                 1.0,
                                 0.0,
                                 0.0,  //
                                 1.0,
                                 5.0,
                                 2.0,
                                 0.0,  //
                                 0.0,
                                 1.0,
                                 6.0,
                                 1.0,  //
                                 1.0,
                                 0.0,
                                 1.0,
                                 7.0});
  auto s0 = analyze(Backend::builtin, plain.pattern, Options {});
  auto s1 = analyze(Backend::builtin, plain.pattern, with_pairs({}));
  REQUIRE(s0.has_value());
  REQUIRE(s1.has_value());
  Numeric n0(*s0);
  Numeric n1(*s1);
  REQUIRE(n0.factor(plain.values).has_value());
  REQUIRE(n1.factor(plain.values).has_value());
  CHECK(n1.fill_nnz() == n0.fill_nnz());
  CHECK(n1.stats().last_block_pivots == 0);
  // without pairs the swap blocks are singular at column 0, as before
  auto ss = analyze(Backend::builtin, m.pattern, Options {});
  REQUIRE(ss.has_value());
  Numeric ns(*ss);
  const auto f = ns.factor(m.values);
  REQUIRE_FALSE(f.has_value());
  CHECK(f.error().status == Status::singular);
  CHECK(f.error().col.value_of() == 0);
}

TEST_CASE("sparse LU block pivots: unused pairs change no value")  // NOLINT
{
  // diagonally dominant: every scalar pivot passes, no block is used;
  // the solves equal those without pairs bit for bit
  std::mt19937 rng(9U);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (const Index n : {6, 11, 30}) {
    CAPTURE(n);
    std::vector<double> a(ux(n) * ux(n), 0.0);
    for (Index r = 0; r < n; ++r) {
      double sum = 0.0;
      for (Index c = 0; c < n; ++c) {
        if (r != c && unit(rng) < 0.25) {
          a[(ux(r) * ux(n)) + ux(c)] = val(rng);
          sum += std::abs(a[(ux(r) * ux(n)) + ux(c)]);
        }
      }
      a[(ux(r) * ux(n)) + ux(r)] = sum + 1.0;
    }
    const auto m = from_dense(n, a);
    auto s0 = analyze(Backend::builtin, m.pattern, Options {});
    auto s1 = analyze(Backend::builtin, m.pattern, with_pairs(all_pairs(n)));
    REQUIRE(s0.has_value());
    REQUIRE(s1.has_value());
    Numeric n0(*s0);
    Numeric n1(*s1);
    REQUIRE(n0.factor(m.values).has_value());
    REQUIRE(n1.factor(m.values).has_value());
    CHECK(n1.stats().last_block_pivots == 0);
    CHECK(n1.fill_nnz() >= n0.fill_nnz());  // the pair union may add slots
    for (const bool transpose : {false, true}) {
      const auto b = random_rhs(n, 4U);
      auto x0 = b;
      auto x1 = b;
      REQUIRE((transpose ? n0.solve_transpose(x0) : n0.solve(x0)).has_value());
      REQUIRE((transpose ? n1.solve_transpose(x1) : n1.solve(x1)).has_value());
      CHECK(same_bits(x0, x1));
    }
  }
}

TEST_CASE("sparse LU block pivots: [[0, 1], [1, 0]] blocks")  // NOLINT
{
  SUBCASE("one swap block")
  {
    const auto m = from_dense(2, {0.0, 1.0, 1.0, 0.0});
    check_solves(m, with_pairs({0}), 1, 4.0 * k_eps);
    auto sym = analyze(Backend::builtin, m.pattern, with_pairs({0}));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    std::vector<double> x {3.0, 5.0};
    REQUIRE(num.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(5.0));
    CHECK(x[1] == doctest::Approx(3.0));
  }
  SUBCASE("block multipliers of a later row")
  {
    // rows 2 of [[0,1,2],[1,0,3],[4,5,6]] eliminates columns 0 and 1
    // with the block: [l20, l21] = [4, 5]·B^-1 = [5, 4]
    const auto m = from_dense(3,
                              {0.0,
                               1.0,
                               2.0,  //
                               1.0,
                               0.0,
                               3.0,  //
                               4.0,
                               5.0,
                               6.0});
    check_solves(m, with_pairs({0}), 1, 8.0 * k_eps);
    auto sym = analyze(Backend::builtin, m.pattern, with_pairs({0}));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    // x = (1, 2, 3): b = (8, 10, 32)
    std::vector<double> x {8.0, 10.0, 32.0};
    REQUIRE(num.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(1.0));
    CHECK(x[1] == doctest::Approx(2.0));
    CHECK(x[2] == doctest::Approx(3.0));
    // A^T x = b with x = (1, 2, 3): b = (14, 16, 26)
    std::vector<double> y {14.0, 16.0, 26.0};
    REQUIRE(num.solve_transpose(y).has_value());
    CHECK(y[0] == doctest::Approx(1.0));
    CHECK(y[1] == doctest::Approx(2.0));
    CHECK(y[2] == doctest::Approx(3.0));
  }
  SUBCASE("a row reaching only k + 1 of a pair")
  {
    // row 2 has an entry in column 1 only; the pair union adds column 0
    const auto m = from_dense(3,
                              {0.0,
                               1.0,
                               0.0,  //
                               1.0,
                               0.0,
                               1.0,  //
                               0.0,
                               2.0,
                               3.0});
    check_solves(m, with_pairs({0}), 1, 8.0 * k_eps);
  }
  SUBCASE("every block of an upper-coupled chain")
  {
    for (const std::uint32_t seed : {1U, 2U, 3U}) {
      CAPTURE(seed);
      const auto m = swap_blocks(8, seed, 0.0);
      check_solves(m, with_pairs(all_pairs(m.n)), 8, 64.0 * k_eps);
    }
  }
  SUBCASE("lower coupling: later rows use block multipliers")
  {
    for (const std::uint32_t seed : {4U, 5U, 6U}) {
      CAPTURE(seed);
      const auto m = swap_blocks(10, seed, 0.05);
      check_solves(m, with_pairs(all_pairs(m.n)), -1, 1e-10);
    }
  }
}

TEST_CASE(
    "sparse LU block pivots: bus-like [[b, g], [g, -b]], b ~ 0")  // NOLINT
{
  // a bus whose susceptance cancels (Y_kk ~ g): the scalar pivot b is
  // tiny, the block det = -(b^2 + g^2) is not
  for (const double b : {0.0, 1e-14, -1e-15}) {
    CAPTURE(b);
    const double g = 0.3;
    const auto m = from_dense(4,
                              {b,
                               g,
                               0.5,
                               0.0,  //
                               g,
                               -b,
                               0.0,
                               0.5,  //
                               0.5,
                               0.0,
                               2.0,
                               0.1,  //
                               0.0,
                               0.5,
                               0.1,
                               -2.0});
    check_solves(m, with_pairs({0, 2}), 1, 16.0 * k_eps);
    auto s = analyze(Backend::builtin, m.pattern, Options {});
    REQUIRE(s.has_value());
    Numeric scalar(*s);
    CHECK_FALSE(scalar.factor(m.values).has_value());
  }
}

TEST_CASE(
    "sparse LU block pivots: a singular block takes the scalar path")  // NOLINT
{
  // [[0, 1], [0, 0]] (explicit zeros): det B = 0
  const auto m = from_dense(3,
                            {0.0,
                             1.0,
                             1.0,  //
                             0.0,
                             0.0,
                             1.0,  //
                             1.0,
                             1.0,
                             1.0});
  SUBCASE("fails at k as without pairs")
  {
    auto sym = analyze(Backend::builtin, m.pattern, with_pairs({0}));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col.value_of() == 0);
    CHECK(num.stats().last_block_pivots == 0);
  }
  SUBCASE("then the perturbation, when on")
  {
    auto o = with_pairs({0}, 5);
    o.pivot_perturbation = true;
    auto sym = analyze(Backend::builtin, m.pattern, o);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(m.values);
    // row 1 is then reduced by the perturbed row 0; whatever follows,
    // the block was not taken and the perturbation was tried first
    CHECK(num.stats().last_block_pivots == 0);
    CHECK(num.stats().last_perturbations >= 1);
    if (r.has_value()) {
      const auto b = random_rhs(3, 7U);
      auto x = b;
      REQUIRE(num.solve(m.values, x).has_value());
      CHECK(num.stats().last_berr <= num.stats().last_berr_initial);
    }
  }
}

TEST_CASE(
    "sparse LU block pivots: refinement and refactor interplay")  // NOLINT
{
  const auto m = swap_blocks(12, 7U, 0.05);
  auto sym =
      analyze(Backend::builtin, m.pattern, with_pairs(all_pairs(m.n), 4));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  const auto used = num.stats().last_block_pivots;
  CHECK(used >= 1);
  for (const bool transpose : {false, true}) {
    const auto b = random_rhs(m.n, 11U);
    auto x = b;
    REQUIRE(
        (transpose ? num.solve_transpose(m.values, x) : num.solve(m.values, x))
            .has_value());
    CHECK(num.stats().last_berr <= num.stats().last_berr_initial);
    CHECK(num.stats().last_berr <= 16.0 * k_eps);
  }
  // refactor with a dominant diagonal: no block needed any more, the
  // scalar solves take over; and back to the swap values
  auto dom = m.values;
  for (Index c = 0; c < m.n; ++c) {
    for (Index q = m.pattern.col_ptr[c]; q < m.pattern.col_ptr[c + 1]; ++q) {
      if (m.pattern.row_idx[q] == c) {
        dom[ux(q)] = 100.0;
      }
    }
  }
  REQUIRE(num.refactor(dom).has_value());
  CHECK(num.stats().last_block_pivots == 0);
  {
    const auto b = random_rhs(m.n, 12U);
    auto x = b;
    REQUIRE(num.solve(x).has_value());
    CHECK(backward_error(m.pattern, dom, x, b).value_or(1.0) <= 64.0 * k_eps);
  }
  REQUIRE(num.refactor(m.values).has_value());
  CHECK(num.stats().last_block_pivots == used);
  CHECK(num.stats().block_pivots == 2 * used);
}

TEST_CASE("sparse LU block pivots: the symbolic union of a pair")  // NOLINT
{
  // row 2 touches column 1 only; with the pair (0, 1) its L pattern
  // holds 0 and 1 (and the fill of U(0, :) and U(1, :))
  const auto m = from_dense(3,
                            {1.0,
                             1.0,
                             0.0,  //
                             1.0,
                             1.0,
                             1.0,  //
                             0.0,
                             1.0,
                             1.0});
  detail::BuiltinRows plain;
  detail::BuiltinRows paired;
  Index index = -1;
  REQUIRE(detail::builtin_rows(
              m.pattern, std::numeric_limits<Index>::max(), plain, index)
          == Status::ok);
  const std::vector<Index> starts {0};
  REQUIRE(
      detail::builtin_rows(
          m.pattern, std::numeric_limits<Index>::max(), paired, index, starts)
      == Status::ok);
  const auto row_l = [](const detail::BuiltinRows& r, Index i)
  {
    std::vector<Index> out;
    for (Index p = r.l_ptr[i]; p < r.l_ptr[i + 1]; ++p) {
      out.push_back(r.l_col[p]);
    }
    return out;
  };
  CHECK(row_l(plain, 2) == std::vector<Index> {1});
  CHECK(row_l(paired, 2) == std::vector<Index> {0, 1});
  // rows 0 and 1 are the pair itself: unchanged
  CHECK(row_l(paired, 1) == row_l(plain, 1));
}

TEST_CASE("sparse LU block pivots: invalid declarations")  // NOLINT
{
  const auto m = from_dense(5, {1.0, 0.0, 0.0, 0.0, 0.0,  //
                                0.0, 1.0, 0.0, 0.0, 0.0,  //
                                0.0, 0.0, 1.0, 0.0, 0.0,  //
                                0.0, 0.0, 0.0, 1.0, 0.0,  //
                                0.0, 0.0, 0.0, 0.0, 1.0});
  const auto bad = [&](const Options& o)
  {
    const auto s = analyze(Backend::builtin, m.pattern, o);
    REQUIRE_FALSE(s.has_value());
    CHECK(s.error().status == Status::invalid);
    return s.error().message;
  };
  CHECK(bad(with_pairs({4})).contains("outside"));  // k = n - 1
  CHECK(bad(with_pairs({-1})).contains("outside"));
  CHECK(bad(with_pairs({2, 0})).contains("disjoint"));  // not increasing
  CHECK(bad(with_pairs({0, 1})).contains("disjoint"));  // overlapping
  CHECK(bad(with_pairs({1, 1})).contains("disjoint"));
  auto o = with_pairs({0});
  o.pivot_mode = PivotMode::absolute;
  CHECK(bad(o).contains("relative"));
  CHECK(analyze(Backend::builtin, m.pattern, with_pairs({0, 2})).has_value());
  CHECK(analyze(Backend::builtin, m.pattern, with_pairs({3})).has_value());
}

}  // namespace sparse_lu_block_pivots_test
