// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_threshold.cpp
 * @brief     Builtin sparse LU stability layer: threshold partial
 *            pivoting, BTF pre-order, equilibration, pivot ratio and the
 *            1-norm condition estimate
 *
 * Invariants: a zero-diagonal matrix (an LP basis in natural order)
 * fails the static order at column 0 and factors with threshold
 * pivoting; BTF on a permuted triangular matrix gives n 1x1 blocks, no
 * fill and no off-preferred pivot; the refactor keeps the pivots (and
 * fails, then re-pivots, when they no longer fit); the threshold
 * factor of a column-dominant matrix pivots on the diagonal with the
 * static fill, and its refactor is the static kernel bit for bit;
 * power-of-two equilibration leaves the static LU bit for bit and lowers
 * the backward error of a graded matrix under threshold pivoting; the
 * transpose solve; condest is a lower bound within a factor 3 (exact on
 * a diagonal); option validation and error columns in the caller's
 * order; the AC power flow converges with threshold pivoting.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_threshold_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

/// a seeded generator (the tests are deterministic on purpose)
std::mt19937 make_rng(unsigned seed)
{
  return std::mt19937 {seed};
}

/// v = (start, start + 1, ...)
void ramp(std::vector<double>& v, double start)
{
  for (auto& x : v) {
    x = start;
    start += 1.0;
  }
}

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

/// b = A x for the dense copy
std::vector<double> times(const Mat& m, const std::vector<double>& x)
{
  std::vector<double> b(ux(m.n), 0.0);
  for (Index r = 0; r < m.n; ++r) {
    for (Index c = 0; c < m.n; ++c) {
      b[ux(r)] += m.dense[(ux(r) * ux(m.n)) + ux(c)] * x[ux(c)];
    }
  }
  return b;
}

/// A random sparse n x n matrix, column-diagonally dominant (|a_jj| >
/// sum_{i != j} |a_ij|), with its rows permuted by `perm` when given:
/// row perm[i] of the result is row i of the dominant matrix.
Mat random_matrix(Index n, unsigned seed, bool permute_rows)
{
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<Index> pick(0, n - 1);
  std::vector<Index> perm(ux(n));
  std::ranges::iota(perm, Index {0});
  if (permute_rows) {
    std::ranges::shuffle(perm, g);
  }
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    double sum = 0.0;
    for (int k = 0; k < 3; ++k) {
      const Index i = pick(g);
      if (i == j) {
        continue;
      }
      const double v = u(g);
      a[(ux(perm[ux(i)]) * ux(n)) + ux(j)] += v;
      sum += std::abs(v);
    }
    a[(ux(perm[ux(j)]) * ux(n)) + ux(j)] = sum + 1.0 + std::abs(u(g));
  }
  return from_dense(n, std::move(a));
}

Options threshold(Ordering o, double u = 0.1)
{
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.ordering = o;
  opts.threshold_u = u;
  return opts;
}

/// factor + solve A x = b; empty on any failure
std::vector<double> lu_solve(const Mat& m,
                             const Options& opts,
                             const std::vector<double>& b,
                             NumericStats* stats = nullptr,
                             std::size_t* fill = nullptr)
{
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  if (!sym) {
    return {};
  }
  Numeric num(*sym);
  if (!num.factor(m.values)) {
    return {};
  }
  auto x = b;
  if (!num.solve(x)) {
    return {};
  }
  if (stats != nullptr) {
    *stats = num.stats();
  }
  if (fill != nullptr) {
    *fill = num.fill_nnz();
  }
  return x;
}

double berr_of(const Mat& m,
               const std::vector<double>& x,
               const std::vector<double>& b)
{
  return backward_error(m.pattern, m.values, x, b).value_or(1.0);
}

}  // namespace

TEST_CASE("sparse LU threshold: zero diagonal (LP basis, natural order)")
{
  // a basis-like matrix: column j holds rows j+1 (mod n) and j+3, no
  // diagonal entry -> the static order has a structurally zero pivot
  const Index n = 6;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    a[(ux((j + 1) % n) * ux(n)) + ux(j)] = 2.0 + j;
    a[(ux((j + 3) % n) * ux(n)) + ux(j)] = 0.5;
  }
  const auto m = from_dense(n, std::move(a));
  const std::vector<double> xt {1.0, -2.0, 3.0, 0.5, -1.5, 2.5};
  const auto b = times(m, xt);

  SUBCASE("static order fails at column 0")
  {
    auto sym = analyze(Backend::builtin, m.pattern);
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::singular);
    CHECK(sym.error().col == LuCol {0});
  }
  for (const auto o : {Ordering::natural, Ordering::btf}) {
    CAPTURE(ordering_name(o));
    NumericStats st;
    const auto x = lu_solve(m, threshold(o), b, &st);
    REQUIRE_FALSE(x.empty());
    for (Index i = 0; i < n; ++i) {
      CHECK(x[ux(i)] == doctest::Approx(xt[ux(i)]).epsilon(1e-13));
    }
    CHECK(berr_of(m, x, b) <= 10.0 * k_eps);
    CHECK(st.last_pivot_ratio > 0.0);
    if (o == Ordering::natural) {
      CHECK(st.last_off_preferred > 0);  // no diagonal at all
    }
  }
}

TEST_CASE("sparse LU threshold: BTF of a permuted triangular matrix")
{
  // P L Q with L lower triangular: BTF finds n 1x1 blocks, no fill
  const Index n = 40;
  auto g = make_rng(7);
  std::vector<Index> p(ux(n));
  std::vector<Index> q(ux(n));
  std::ranges::iota(p, Index {0});
  std::ranges::iota(q, Index {0});
  std::ranges::shuffle(p, g);
  std::ranges::shuffle(q, g);
  std::uniform_real_distribution<double> u(0.5, 2.0);
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    a[(ux(p[ux(i)]) * ux(n)) + ux(q[ux(i)])] = u(g);
    for (Index j = std::max<Index>(0, i - 3); j < i; ++j) {
      a[(ux(p[ux(i)]) * ux(n)) + ux(q[ux(j)])] = u(g) - 1.0;
    }
  }
  const auto m = from_dense(n, std::move(a));
  std::vector<double> xt(ux(n));
  ramp(xt, 1.0);
  const auto b = times(m, xt);
  NumericStats st;
  std::size_t fill = 0;
  const auto x = lu_solve(m, threshold(Ordering::btf), b, &st, &fill);
  REQUIRE_FALSE(x.empty());
  CHECK(st.btf_blocks == n);
  CHECK(st.btf_largest_block == 1);
  CHECK(st.last_off_preferred == 0);
  CHECK(std::cmp_equal(fill, m.pattern.nnz()));  // no fill at all
  CHECK(berr_of(m, x, b) <= 10.0 * k_eps);
}

TEST_CASE("sparse LU threshold: random sparse, rows permuted")
{
  for (const unsigned seed : {1U, 2U, 3U}) {
    CAPTURE(seed);
    const auto m = random_matrix(120, seed, /*permute_rows=*/true);
    std::vector<double> xt(120);
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& v : xt) {
      v = u(g);
    }
    const auto b = times(m, xt);
    for (const auto o : {Ordering::natural, Ordering::btf}) {
      for (const double thr : {1.0, 0.1, 0.001}) {
        CAPTURE(ordering_name(o));
        CAPTURE(thr);
        const auto x = lu_solve(m, threshold(o, thr), b);
        REQUIRE_FALSE(x.empty());
        // u = 0.001 (KLU's default) lets multipliers reach 1000: berr up
        // to ~1e-10 on these matrices, the reason the builtin's default
        // is 0.1
        CHECK(berr_of(m, x, b) <= (thr >= 0.1 ? 100.0 * k_eps : 1e-8));
      }
    }
  }
}

TEST_CASE("sparse LU threshold: column-dominant matrix keeps the diagonal")
{
  // partial pivoting picks the diagonal of a column-dominant matrix, so
  // the threshold factor has the static fill, and its refactor (the
  // static kernel on the same order) is the static LU bit for bit
  const auto m = random_matrix(80, 5, /*permute_rows=*/false);
  std::vector<double> b(80);
  ramp(b, -10.0);
  std::size_t fill_static = 0;
  const auto xs = lu_solve(m, Options {}, b, nullptr, &fill_static);
  REQUIRE_FALSE(xs.empty());

  auto sym = analyze(Backend::builtin, m.pattern, threshold(Ordering::natural));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  CHECK(num.stats().last_off_preferred == 0);
  CHECK(num.fill_nnz() == fill_static);
  REQUIRE(num.refactor(m.values).has_value());
  CHECK(num.stats().factors == 1);
  CHECK(num.stats().refactors == 1);
  auto x = b;
  REQUIRE(num.solve(x).has_value());
  CHECK(x == xs);
}

TEST_CASE(
    "sparse LU threshold: refactor keeps the pivots, re-pivots on failure")
{
  // [[1, 2], [3, 4]]: natural threshold u = 1 pivots on 3 (row 1)
  auto m = from_dense(2, {1.0, 2.0, 3.0, 4.0});
  auto sym =
      analyze(Backend::builtin, m.pattern, threshold(Ordering::natural, 1.0));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  CHECK(num.stats().last_off_preferred == 1);
  // new values, same pattern: refactor with the old pivots
  std::vector<double> v2 {2.0, 6.0, 4.0, 8.5};  // [[2, 4], [6, 8.5]]
  REQUIRE(num.refactor(v2).has_value());
  std::vector<double> x {6.0, 14.5};  // x = (1, 1)
  REQUIRE(num.solve(x).has_value());
  CHECK(x[0] == doctest::Approx(1.0));
  CHECK(x[1] == doctest::Approx(1.0));
  // a value that zeroes the kept pivot (a_10 = 0): the refactor fails
  // with the column in the caller's order, the next refactor re-pivots
  std::vector<double> v3 {2.0, 0.0, 4.0, 8.0};  // [[2, 4], [0, 8]]
  auto r = num.refactor(v3);
  REQUIRE_FALSE(r.has_value());
  CHECK((r.error().status == Status::singular
         || r.error().status == Status::tiny_pivot));
  CHECK(r.error().col == LuCol {0});
  REQUIRE(num.refactor(v3).has_value());  // a factor: re-pivoted
  std::vector<double> y {6.0, 8.0};
  REQUIRE(num.solve(y).has_value());
  CHECK(y[0] == doctest::Approx(1.0));
  CHECK(y[1] == doctest::Approx(1.0));
}

TEST_CASE("sparse LU threshold: numerically singular, column reported")
{
  // columns 1 and 3 equal: the factor fails at the column of the
  // caller's order where the dependency shows
  const auto m = from_dense(4,
                            {
                                4.0,
                                1.0,
                                0.0,
                                1.0,  //
                                1.0,
                                2.0,
                                1.0,
                                2.0,  //
                                0.0,
                                1.0,
                                3.0,
                                1.0,  //
                                1.0,
                                0.0,
                                1.0,
                                0.0,  //
                            });
  for (const auto o : {Ordering::natural, Ordering::btf}) {
    CAPTURE(ordering_name(o));
    auto sym = analyze(Backend::builtin, m.pattern, threshold(o));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    auto r = num.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK((r.error().status == Status::singular
           || r.error().status == Status::tiny_pivot));
    const Index col = r.error().col.value_of();
    CHECK((col == 1 || col == 3));
  }
}

TEST_CASE("sparse LU threshold: BTF reports a structurally singular pattern")
{
  // rows 0 and 1 only in columns 0 and 1... and column 2 empty of
  // unmatched rows: no zero-free diagonal
  const auto m = from_dense(3,
                            {
                                1.0,
                                1.0,
                                1.0,  //
                                1.0,
                                1.0,
                                1.0,  //
                                0.0,
                                0.0,
                                0.0,  //
                            });
  // row 2 is empty: rank <= 2 structurally
  auto sym = analyze(Backend::builtin, m.pattern, threshold(Ordering::btf));
  REQUIRE_FALSE(sym.has_value());
  CHECK(sym.error().status == Status::singular);
  CHECK(sym.error().col.has_value());
}

TEST_CASE("sparse LU scaling: static LU unchanged bit for bit")
{
  // power-of-two scaling is exact: the static kernel's operations are
  // scaled copies of the unscaled ones
  const auto m = random_matrix(60, 9, /*permute_rows=*/false);
  std::vector<double> b(60);
  ramp(b, 1.0);
  Options scaled;
  scaled.scaling = Scaling::max;
  const auto x0 = lu_solve(m, Options {}, b);
  const auto x1 = lu_solve(m, scaled, b);
  REQUIRE_FALSE(x0.empty());
  REQUIRE_FALSE(x1.empty());
  CHECK(x0 == x1);
}

TEST_CASE("sparse LU scaling: equilibration lowers the graded backward error")
{
  // row 0 is 1e10 times larger than row 1: unscaled, the threshold rule
  // keeps the diagonal (|1.1| >= u·|0.7|) and the elimination adds
  // 1e10-sized terms to row 1, whose entries are O(1): componentwise
  // berr ~ eps·1e10.  Equilibrated, column 0 reads (6e-11, 0.7): row 1
  // is the pivot and berr ~ eps.
  const auto m = from_dense(2, {1.1, 1.3e10, 0.7, 0.9});
  // x = (1, 1): x_0 comes from a cancellation in row 0, and row 1 sees
  // its error at its own O(1) scale
  const std::vector<double> b {1.1 + 1.3e10, 1.6};
  auto plain = threshold(Ordering::natural);
  auto eq = plain;
  eq.scaling = Scaling::max;
  NumericStats st_plain;
  NumericStats st_eq;
  const auto x0 = lu_solve(m, plain, b, &st_plain);
  const auto x1 = lu_solve(m, eq, b, &st_eq);
  REQUIRE_FALSE(x0.empty());
  REQUIRE_FALSE(x1.empty());
  const double e0 = berr_of(m, x0, b);
  const double e1 = berr_of(m, x1, b);
  CHECK(st_plain.last_off_preferred == 0);
  CHECK(st_eq.last_off_preferred == 1);  // column 1's row was taken
  CHECK(e1 <= 4.0 * k_eps);
  CHECK(e0 > 1e3 * e1);
}

TEST_CASE("sparse LU threshold: graded random matrix, scaling on")
{
  // rows and columns graded over 1e-4 .. 1e4 (entries over 1e16):
  // equilibrated threshold pivoting factors it, and one or two steps of
  // refinement take the componentwise backward error to a few eps
  auto m = random_matrix(150, 21, /*permute_rows=*/true);
  auto g = make_rng(4);
  std::uniform_real_distribution<double> e(-4.0, 4.0);
  std::vector<double> r(150);
  std::vector<double> c(150);
  for (auto& v : r) {
    v = std::pow(10.0, e(g));
  }
  for (auto& v : c) {
    v = std::pow(10.0, e(g));
  }
  for (Index j = 0; j < m.n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      m.values[ux(q)] *= r[ux(m.pattern.row_idx[q])] * c[ux(j)];
    }
  }
  std::vector<double> b(150);
  for (auto& v : b) {
    v = e(g);
  }
  for (const auto o : {Ordering::natural, Ordering::btf}) {
    CAPTURE(ordering_name(o));
    auto opts = threshold(o);
    opts.scaling = Scaling::max;
    opts.refine_max_iter = 3;
    auto sym = analyze(Backend::builtin, m.pattern, opts);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto f = num.factor(m.values);
    if (!f) {
      CAPTURE(f.error().message);
      CAPTURE(num.stats().last_growth);
      CHECK(f.has_value());
      continue;
    }
    auto x = b;
    REQUIRE(num.solve(m.values, x).has_value());
    CHECK(berr_of(m, x, b) <= 10.0 * k_eps);
  }
}

TEST_CASE("sparse LU threshold: transpose solve with scaling")
{
  const auto m = random_matrix(50, 31, /*permute_rows=*/true);
  std::vector<double> xt(50);
  ramp(xt, -3.0);
  // b = A^T xt
  std::vector<double> b(50, 0.0);
  for (Index r = 0; r < 50; ++r) {
    for (Index c = 0; c < 50; ++c) {
      b[ux(c)] += m.dense[(ux(r) * 50) + ux(c)] * xt[ux(r)];
    }
  }
  for (const bool sc : {false, true}) {
    CAPTURE(sc);
    auto opts = threshold(Ordering::btf);
    opts.scaling = sc ? Scaling::max : Scaling::none;
    auto sym = analyze(Backend::builtin, m.pattern, opts);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    auto x = b;
    REQUIRE(num.solve_transpose(x).has_value());
    for (Index i = 0; i < 50; ++i) {
      CHECK(x[ux(i)] == doctest::Approx(xt[ux(i)]).epsilon(1e-12));
    }
  }
}

TEST_CASE("sparse LU condest and pivot ratio")
{
  SUBCASE("diagonal: exact")
  {
    const auto m = from_dense(3, {1.0, 0, 0, 0, 1e-6, 0, 0, 0, 1e3});
    for (const bool thr : {false, true}) {
      CAPTURE(thr);
      auto sym = analyze(Backend::builtin,
                         m.pattern,
                         thr ? threshold(Ordering::btf) : Options {});
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(m.values).has_value());
      CHECK(num.stats().last_pivot_ratio == doctest::Approx(1e-9));
      auto k = num.condest(m.values);
      REQUIRE(k.has_value());
      CHECK(k.value_or(0.0) == doctest::Approx(1e9));
      CHECK(num.stats().last_condest == doctest::Approx(1e9));
    }
  }
  SUBCASE("random: a lower bound within a factor 3")
  {
    for (const unsigned seed : {1U, 2U, 3U, 4U}) {
      CAPTURE(seed);
      const Index n = 12;
      const auto m = random_matrix(n, seed, /*permute_rows=*/true);
      // true ‖A^-1‖1 from the columns A^-1 e_j
      auto sym =
          analyze(Backend::builtin, m.pattern, threshold(Ordering::natural));
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(m.values).has_value());
      double inv_norm = 0.0;
      for (Index j = 0; j < n; ++j) {
        std::vector<double> e(ux(n), 0.0);
        e[ux(j)] = 1.0;
        REQUIRE(num.solve(e).has_value());
        double s = 0.0;
        for (const double v : e) {
          s += std::abs(v);
        }
        inv_norm = std::max(inv_norm, s);
      }
      double anorm = 0.0;
      for (Index j = 0; j < n; ++j) {
        double s = 0.0;
        for (Index r = 0; r < n; ++r) {
          s += std::abs(m.dense[(ux(r) * ux(n)) + ux(j)]);
        }
        anorm = std::max(anorm, s);
      }
      const double kappa = anorm * inv_norm;
      const double est = num.condest(m.values).value_or(-1.0);
      CHECK(est <= kappa * (1.0 + 1e-10));
      CHECK(est >= kappa / 3.0);
    }
  }
  SUBCASE("before a factor / wrong size")
  {
    const auto m = from_dense(2, {1.0, 0.0, 0.0, 1.0});
    auto sym = analyze(Backend::builtin, m.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    CHECK_FALSE(num.condest(m.values).has_value());
    REQUIRE(num.factor(m.values).has_value());
    CHECK_FALSE(num.condest(std::vector<double> {1.0}).has_value());
  }
}

TEST_CASE("sparse LU threshold: option validation and names")
{
  const auto m = from_dense(2, {1.0, 0.0, 0.0, 1.0});
  auto bad_u = threshold(Ordering::natural, 0.0);
  CHECK(analyze(Backend::builtin, m.pattern, bad_u).error().status
        == Status::invalid);
  auto big_u = threshold(Ordering::natural, 1.5);
  CHECK(analyze(Backend::builtin, m.pattern, big_u).error().status
        == Status::invalid);
  auto perturb = threshold(Ordering::natural);
  perturb.pivot_perturbation = true;
  perturb.refine_max_iter = 1;
  CHECK(analyze(Backend::builtin, m.pattern, perturb).error().status
        == Status::invalid);
  auto blocks = threshold(Ordering::natural);
  blocks.block_pivot_starts = {0};
  CHECK(analyze(Backend::builtin, m.pattern, blocks).error().status
        == Status::invalid);
  Options scaled_blocks;
  scaled_blocks.scaling = Scaling::max;
  scaled_blocks.block_pivot_starts = {0};
  CHECK(analyze(Backend::builtin, m.pattern, scaled_blocks).error().status
        == Status::invalid);
  // the static order ignores pivot_threshold (KLU's default 0.001 stays)
  Options plain;
  plain.pivot_threshold = 0.0;
  CHECK(analyze(Backend::builtin, m.pattern, plain).has_value());

  CHECK(parse_pivoting("THRESHOLD") == Pivoting::threshold);
  CHECK(parse_pivoting("static_order") == Pivoting::static_order);
  CHECK_FALSE(parse_pivoting("partial").has_value());
  CHECK(parse_ordering("BTF") == Ordering::btf);
  CHECK(parse_ordering("natural") == Ordering::natural);
  CHECK_FALSE(parse_ordering("amd").has_value());
  CHECK(parse_scaling("Max") == Scaling::max);
  CHECK(parse_scaling("none") == Scaling::none);
  CHECK_FALSE(parse_scaling("sum").has_value());
  CHECK(pivoting_name(Pivoting::threshold) == "threshold");
  CHECK(ordering_name(Ordering::btf) == "btf");
  CHECK(scaling_name(Scaling::max) == "max");

  // the cache tells the strategies apart
  SymbolicCache cache;
  auto a = cache.get(Backend::builtin, m.pattern, Options {});
  auto b = cache.get(Backend::builtin, m.pattern, threshold(Ordering::btf));
  REQUIRE(a.has_value());
  REQUIRE(b.has_value());
  CHECK(cache.size() == 2);
}

TEST_CASE("sparse LU threshold fallback of the static order")
{
  // the zero-diagonal basis: the static analysis fails, the fallback
  // factors every matrix with threshold pivoting
  const Index n = 6;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    a[(ux((j + 1) % n) * ux(n)) + ux(j)] = 2.0 + j;
    a[(ux((j + 3) % n) * ux(n)) + ux(j)] = 0.5;
  }
  const auto zd = from_dense(n, std::move(a));
  Options fb;
  fb.threshold_fallback = true;

  SUBCASE("structurally zero diagonal")
  {
    auto sym = analyze(Backend::builtin, zd.pattern, fb);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(zd.values).has_value());
    CHECK(num.stats().last_threshold_fallback == 1);
    REQUIRE(num.refactor(zd.values).has_value());
    CHECK(num.stats().last_threshold_fallback == 0);  // pivots kept
    const std::vector<double> xt {1.0, -2.0, 3.0, 0.5, -1.5, 2.5};
    const auto b = times(zd, xt);
    auto x = b;
    REQUIRE(num.solve(x).has_value());
    CHECK(berr_of(zd, x, b) <= 10.0 * k_eps);
  }
  SUBCASE("a tiny static pivot re-pivots; off: the failure of before")
  {
    // [[1e-14, 1], [1, 1]]: the static relative test fails row 0
    const auto m = from_dense(2, {1e-14, 1.0, 1.0, 1.0});
    Options strict;
    strict.pivot_tolerance = 1e-12;
    auto off = analyze(Backend::builtin, m.pattern, strict);
    REQUIRE(off.has_value());
    Numeric n0(*off);
    const auto r0 = n0.factor(m.values);
    REQUIRE_FALSE(r0.has_value());
    CHECK(r0.error().status == Status::tiny_pivot);

    strict.threshold_fallback = true;
    auto on = analyze(Backend::builtin, m.pattern, strict);
    REQUIRE(on.has_value());
    Numeric n1(*on);
    REQUIRE(n1.factor(m.values).has_value());
    CHECK(n1.stats().last_threshold_fallback == 1);
    CHECK(n1.stats().threshold_fallbacks == 1);
    std::vector<double> x {1.0 + 1e-14, 2.0};  // x = (1, 1)
    REQUIRE(n1.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(1.0));
    CHECK(x[1] == doctest::Approx(1.0));
    // a later matrix the static order takes again: the refactor keeps
    // the threshold pivots while they fit
    const std::vector<double> v2 {2.0, 1.0, 1.0, 3.0};  // CSC
    REQUIRE(n1.refactor(v2).has_value());
    // a refactor whose kept pivot vanishes re-pivots inside the call
    const std::vector<double> v3 {1.0, 0.0, 1.0, 1.0};  // [[1, 1], [0, 1]]
    REQUIRE(n1.refactor(v3).has_value());
    std::vector<double> y {2.0, 1.0};
    REQUIRE(n1.solve(y).has_value());
    CHECK(y[0] == doctest::Approx(1.0));
    CHECK(y[1] == doctest::Approx(1.0));
  }
  SUBCASE("a NaN is not repaired")
  {
    auto bad = zd.values;
    bad[3] = std::numeric_limits<double>::quiet_NaN();
    auto sym = analyze(Backend::builtin, zd.pattern, fb);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(bad);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid_value);
    CHECK(r.error().col.has_value());
  }
}

TEST_CASE("sparse LU invalid_value: NaN / Inf in the values")
{
  static_assert(std::to_underlying(Status::invalid_value) == 8);
  const auto m = random_matrix(20, 3, /*permute_rows=*/false);
  for (const double bad_value : {std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()})
  {
    CAPTURE(bad_value);
    auto bad = m.values;
    bad[7] = bad_value;
    for (const bool thr : {false, true}) {
      CAPTURE(thr);
      auto sym = analyze(Backend::builtin,
                         m.pattern,
                         thr ? threshold(Ordering::btf) : Options {});
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      const auto r = num.factor(bad);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid_value);
      CHECK(r.error().message.contains("NaN or Inf"));
      // the good values factor afterwards
      REQUIRE(num.factor(m.values).has_value());
    }
  }
}

}  // namespace sparse_lu_threshold_test
