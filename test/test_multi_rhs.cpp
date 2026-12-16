// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_multi_rhs.cpp
 * @brief     MultiSolver: block, sparse, selected-entry and refined solves
 *
 * The reference is `Numeric::solve` / `solve_transpose` column by
 * column.  The block kernels do the same operations per column in the
 * same order, so the results must be equal bit for bit (an FMA in the
 * target could contract one kernel and not the other: with __FMA__ the
 * checks fall back to a few ulps).
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;

namespace
{
/// Index i of column c in a column-major array of leading dimension ld.
[[nodiscard]] constexpr std::size_t col_at(Index c, Index ld, Index i) noexcept
{
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(ld))
      + static_cast<std::size_t>(i);
}

struct Sys
{
  Pattern pattern;
  std::vector<double> values;
};

/// A random non-symmetric, diagonally dominant n x n matrix with about
/// `density` · n off-diagonal entries per row (and a dense last row /
/// column with `arrow`, which makes the reach of every node large).
Sys random_sys(Index n, double density, std::uint32_t seed, bool arrow = false)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_real_distribution<double> coin(0.0, 1.0);
  RawPatternBuilder pb(n);
  struct E
  {
    Index i, j;
    double v;
  };
  std::vector<E> es;
  for (Index i = 0; i < n; ++i) {
    double rowsum = 0.0;
    for (Index j = 0; j < n; ++j) {
      if (i == j) {
        continue;
      }
      const bool on = coin(rng) < density / static_cast<double>(n) * 3.0
          || (arrow && (i == n - 1 || j == n - 1));
      if (on) {
        const double v = val(rng);
        es.push_back({.i = i, .j = j, .v = v});
        rowsum += std::abs(v);
      }
    }
    es.push_back({.i = i, .j = i, .v = rowsum + 0.5 + coin(rng)});
  }
  for (const auto& e : es) {
    pb.add(e.i, e.j);
  }
  IndexVector<Index> slot;
  Sys s;
  s.pattern = pb.finish(slot);
  s.values.assign(static_cast<std::size_t>(s.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < es.size(); ++k) {
    s.values[static_cast<std::size_t>(slot[static_cast<Index>(k)])] += es[k].v;
  }
  return s;
}

std::vector<double> random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = val(rng);
  }
  return v;
}

/// a == b, or within 4 ulps of max(|a|, |b|) when the target has FMA
bool same(double a, double b)
{
#ifdef __FMA__
  const double scale = std::max(std::abs(a), std::abs(b));
  return std::abs(a - b)
      <= 4.0 * std::numeric_limits<double>::epsilon() * (scale + 1e-300);
#else
  return a == b;
#endif
}

struct Config
{
  const char* name;
  Options opts;
};

std::vector<Config> configs()
{
  Options thr;
  thr.pivoting = Pivoting::threshold;
  Options scaled;
  scaled.scaling = Scaling::max;
  Options thr_scaled = thr;
  thr_scaled.scaling = Scaling::max;
  Options natural = thr;
  natural.ordering = Ordering::natural;
  return {
      {.name = "static", .opts = Options {}},
      {.name = "threshold btf_md", .opts = thr},
      {.name = "static scaled", .opts = scaled},
      {.name = "threshold scaled", .opts = thr_scaled},
      {.name = "threshold natural", .opts = natural},
  };
}

/// Column-by-column reference: X = op(A)^-1 B with Numeric's solves.
std::vector<double> reference(Numeric& lu,
                              const std::vector<double>& b,
                              Index n,
                              Index k,
                              Index ld,
                              bool transpose)
{
  std::vector<double> x = b;
  for (Index c = 0; c < k; ++c) {
    std::span<double> const col(
        x.data() + (static_cast<std::ptrdiff_t>(c) * ld),
        static_cast<std::size_t>(n));
    const auto ok = transpose ? lu.solve_transpose(col) : lu.solve(col);
    REQUIRE(ok.has_value());
  }
  return x;
}

}  // namespace

TEST_CASE("multi-RHS: block solve equals k single solves")  // NOLINT
{
  for (const auto& cfg : configs()) {
    CAPTURE(cfg.name);
    for (const bool arrow : {false, true}) {
      const Index n = 157;
      const auto s = random_sys(n, 4.0, 7U + (arrow ? 1U : 0U), arrow);
      auto sym = analyze(Backend::builtin, s.pattern, cfg.opts);
      REQUIRE(sym.has_value());
      Numeric lu(*sym);
      REQUIRE(lu.factor(s.values).has_value());
      for (const Index kb : {1, 2, 4, 8, 16, 32, 0}) {
        MultiSolver ms(lu, {.block_size = kb});
        for (const Index k : {1, 3, 16, 37}) {
          for (const bool transpose : {false, true}) {
            const Index ld = n + 5;
            auto b = random_vec(
                static_cast<std::size_t>(ld) * static_cast<std::size_t>(k),
                static_cast<std::uint32_t>(k + kb));
            const auto ref = reference(lu, b, n, k, ld, transpose);
            const auto ok =
                transpose ? ms.solve_transpose(b, k, ld) : ms.solve(b, k, ld);
            REQUIRE(ok.has_value());
            bool all = true;
            for (std::size_t i = 0; i < b.size(); ++i) {
              all = all && same(b[i], ref[i]);
            }
            CAPTURE(kb);
            CAPTURE(k);
            CAPTURE(transpose);
            CHECK(all);
          }
        }
      }
    }
  }
}

TEST_CASE("multi-RHS: sparse right-hand sides and selected entries")  // NOLINT
{
  for (const auto& cfg : configs()) {
    CAPTURE(cfg.name);
    const Index n = 211;
    const auto s = random_sys(n, 2.5, 19);
    auto sym = analyze(Backend::builtin, s.pattern, cfg.opts);
    REQUIRE(sym.has_value());
    Numeric lu(*sym);
    REQUIRE(lu.factor(s.values).has_value());
    MultiSolver ms(lu, {.block_size = 8});

    // 21 columns: unit vectors, incidence pairs, one with a duplicate
    std::vector<Index> cp {0};
    std::vector<Index> ri;
    std::vector<double> rv;
    std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed) reproducible
    std::uniform_int_distribution<Index> pick(0, n - 1);
    for (Index c = 0; c < 21; ++c) {
      const Index a = pick(rng);
      ri.push_back(a);
      rv.push_back(1.0);
      if (c % 3 == 1) {
        Index b = pick(rng);
        if (b == a) {
          b = (a + 1) % n;
        }
        ri.push_back(b);
        rv.push_back(-1.0);
      }
      if (c == 20) {
        ri.push_back(a);  // duplicate: summed
        rv.push_back(0.5);
      }
      cp.push_back(static_cast<Index>(ri.size()));
    }
    const SparseColumns rhs {
        .cols = 21, .col_ptr = cp, .row_idx = ri, .values = rv};
    std::vector<double> dense(static_cast<std::size_t>(n) * 21, 0.0);
    for (Index c = 0; c < 21; ++c) {
      for (Index e = cp[static_cast<std::size_t>(c)];
           e < cp[static_cast<std::size_t>(c) + 1];
           ++e)
      {
        dense[col_at(c, n, ri[static_cast<std::size_t>(e)])] +=
            rv[static_cast<std::size_t>(e)];
      }
    }
    for (const bool transpose : {false, true}) {
      CAPTURE(transpose);
      const auto ref = reference(lu, dense, n, 21, n, transpose);
      std::vector<double> x(dense.size(), -7.0);
      REQUIRE(ms.solve_sparse(rhs, x, 0, transpose).has_value());
      bool all = true;
      for (std::size_t i = 0; i < x.size(); ++i) {
        all = all && same(x[i], ref[i]);
      }
      CHECK(all);

      // selected rows, with a repeat; then the same again (workspace
      // reuse must leave it zeroed)
      std::vector<Index> every(static_cast<std::size_t>(n));
      for (Index i = 0; i < n; ++i) {
        every[static_cast<std::size_t>(i)] = n - 1 - i;
      }
      const std::vector<Index> few {5, 0, n - 1, 77, 5, 130};
      // a few rows (closure by index) and every row (dense backward)
      for (const auto& rows : {few, every, few}) {
        for (int rep = 0; rep < 2; ++rep) {
          std::vector<double> out(rows.size() * 21, -1.0);
          REQUIRE(ms.selected_entries(rhs, rows, out, transpose).has_value());
          bool sel = true;
          for (Index c = 0; c < 21; ++c) {
            for (std::size_t w = 0; w < rows.size(); ++w) {
              sel = sel
                  && same(out[(static_cast<std::size_t>(c) * rows.size()) + w],
                          ref[col_at(c, n, rows[w])]);
            }
          }
          CHECK(sel);
        }
      }
    }

    // entries of A^-1 itself
    const std::vector<Index> cols {3, 9, 200};
    const std::vector<Index> rows {1, 3, 150};
    std::vector<double> out(9, 0.0);
    REQUIRE(ms.selected_inverse_entries(cols, rows, out).has_value());
    for (std::size_t c = 0; c < cols.size(); ++c) {
      std::vector<double> e(static_cast<std::size_t>(n), 0.0);
      e[static_cast<std::size_t>(cols[c])] = 1.0;
      REQUIRE(lu.solve(e).has_value());
      for (std::size_t w = 0; w < rows.size(); ++w) {
        CHECK(same(out[(c * 3) + w], e[static_cast<std::size_t>(rows[w])]));
      }
    }
  }
}

TEST_CASE("multi-RHS: refined block solve")  // NOLINT
{
  // a badly scaled matrix: the plain solve leaves berr above eps
  const Index n = 120;
  auto s = random_sys(n, 4.0, 5);
  for (Index j = 0; j < n; ++j) {
    for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
      s.values[static_cast<std::size_t>(q)] *= std::ldexp(1.0, (j % 7) * 6);
    }
  }
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.threshold_u = 0.01;
  opts.refine_max_iter = 3;
  auto sym = analyze(Backend::builtin, s.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  REQUIRE(lu.factor(s.values).has_value());
  MultiSolver ms(lu, {.block_size = 4, .refine_max_iter = 3});
  for (const bool transpose : {false, true}) {
    CAPTURE(transpose);
    const Index k = 11;
    auto b = random_vec(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(k), 99);
    auto ref = b;
    std::vector<double> berr(static_cast<std::size_t>(k), -1.0);
    const auto sum = ms.solve_refined(s.values, b, k, 0, transpose, berr);
    REQUIRE(sum.has_value());
    CHECK(sum->max_berr <= sum->max_berr_initial);
    CHECK(sum->max_berr < 1e-14);
    for (Index c = 0; c < k; ++c) {
      std::span<double> const col(
          ref.data() + (static_cast<std::ptrdiff_t>(c) * n),
          static_cast<std::size_t>(n));
      REQUIRE((transpose ? lu.solve_transpose(s.values, col)
                         : lu.solve(s.values, col))
                  .has_value());
      // the berr reported is the column's, and as good as the single
      // refined solve's
      CHECK(berr[static_cast<std::size_t>(c)] <= 1e-14);
      double diff = 0.0;
      double mag = 0.0;
      for (Index i = 0; i < n; ++i) {
        diff =
            std::max(diff, std::abs(b[col_at(c, n, i)] - ref[col_at(c, n, i)]));
        mag = std::max(mag, std::abs(ref[col_at(c, n, i)]));
      }
      CHECK(diff <= 1e-10 * mag);
    }
  }
}

namespace
{
/// A serial executor that records how many lanes it was asked for.
struct CountingExecutor
{
  std::size_t calls {0};
  std::size_t max_lanes {0};
  static void run(void* self,
                  std::size_t lanes,
                  LaneExecutor::LaneFn fn,
                  void* ctx)
  {
    auto& e = *static_cast<CountingExecutor*>(self);
    ++e.calls;
    e.max_lanes = std::max(e.max_lanes, lanes);
    // run the lanes on real threads, so the lane workspaces are
    // exercised concurrently
    std::vector<std::jthread> ts;
    for (std::size_t l = 1; l < lanes; ++l) {
      ts.emplace_back([fn, ctx, l] { fn(ctx, l); });
    }
    fn(ctx, 0);
  }
};
}  // namespace

TEST_CASE("multi-RHS: threads give the single-thread result")  // NOLINT
{
  const Index n = 300;
  const auto s = random_sys(n, 3.0, 23);
  Options opts;
  opts.pivoting = Pivoting::threshold;
  auto sym = analyze(Backend::builtin, s.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  REQUIRE(lu.factor(s.values).has_value());
  const Index k = 100;
  const auto b0 =
      random_vec(static_cast<std::size_t>(n) * static_cast<std::size_t>(k), 1);
  MultiSolver one(lu, {.block_size = 8});
  auto x1 = b0;
  REQUIRE(one.solve(x1, k).has_value());

  MultiSolver pool(lu, {.block_size = 8, .max_threads = 4});
  CountingExecutor ce;
  MultiSolver exec(lu,
                   {.block_size = 8,
                    .max_threads = 3,
                    .executor = {.run = &CountingExecutor::run, .self = &ce}});
  for (int rep = 0; rep < 3; ++rep) {
    auto x2 = b0;
    REQUIRE(pool.solve(x2, k).has_value());
    CHECK(x2 == x1);
    auto x3 = b0;
    REQUIRE(exec.solve(x3, k).has_value());
    CHECK(x3 == x1);
  }
  CHECK(ce.calls == 3);
  CHECK(ce.max_lanes <= 3);
  CHECK(ce.max_lanes >= 2);

  // sparse + selected in parallel
  std::vector<Index> cols(static_cast<std::size_t>(n));
  for (Index c = 0; c < n; ++c) {
    cols[static_cast<std::size_t>(c)] = c;
  }
  const std::vector<Index> rows {0, 10, 299, 150};
  std::vector<double> o1(rows.size() * static_cast<std::size_t>(n), 0.0);
  std::vector<double> o2 = o1;
  REQUIRE(one.selected_inverse_entries(cols, rows, o1, true).has_value());
  REQUIRE(pool.selected_inverse_entries(cols, rows, o2, true).has_value());
  CHECK(o1 == o2);
  // refined in parallel
  auto r1 = b0;
  auto r2 = b0;
  REQUIRE(one.solve_refined(s.values, r1, k).has_value());
  REQUIRE(pool.solve_refined(s.values, r2, k).has_value());
  CHECK(r1 == r2);
}

TEST_CASE("multi-RHS: refactor, errors and fixed memory")  // NOLINT
{
  const Index n = 90;
  auto s = random_sys(n, 3.0, 31);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);

  SUBCASE("unfactored")
  {
    MultiSolver ms(lu);
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    const auto r = ms.solve(b, 1);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
  REQUIRE(lu.factor(s.values).has_value());
  MultiSolver ms(lu, {.block_size = 4});

  SUBCASE("a refactor is picked up")
  {
    for (auto& v : s.values) {
      v *= 1.5;
    }
    REQUIRE(lu.refactor(s.values).has_value());
    auto b = random_vec(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(3), 4);
    const auto ref = reference(lu, b, n, 3, n, /*transpose=*/false);
    REQUIRE(ms.solve(b, 3).has_value());
    CHECK(b == ref);
  }
  SUBCASE("shape errors")
  {
    std::vector<double> b(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(2), 1.0);
    CHECK_FALSE(ms.solve(b, 3).has_value());
    CHECK_FALSE(ms.solve(b, 2, n - 1).has_value());
    CHECK_FALSE(ms.solve(b, -1).has_value());
    CHECK(ms.solve(b, 0).has_value());
    const std::vector<Index> cp {0, 1};
    const std::vector<Index> bad {n};
    const SparseColumns rhs {.cols = 1, .col_ptr = cp, .row_idx = bad};
    CHECK_FALSE(ms.solve_sparse(rhs, b).has_value());
    const std::vector<Index> good {0};
    const SparseColumns rhs2 {.cols = 1, .col_ptr = cp, .row_idx = good};
    const std::vector<Index> rows {n};
    CHECK_FALSE(ms.selected_entries(rhs2, rows, b).has_value());
    std::vector<double> small(1);
    const std::vector<Index> rows2 {0, 1};
    CHECK_FALSE(ms.selected_entries(rhs2, rows2, small).has_value());
    std::vector<double> vals(3);
    CHECK_FALSE(ms.solve_refined(vals, b, 1).has_value());
  }
  SUBCASE("memory is fixed after the first call of each kind")
  {
    auto b = random_vec(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(9), 8);
    std::vector<Index> cols {1, 2, 3, 40, 41};
    std::vector<Index> rows {0, 5};
    std::vector<double> out(10);
    std::vector<double> x(static_cast<std::size_t>(n)
                          * static_cast<std::size_t>(5));
    const std::vector<Index> cp {0, 1, 2, 3, 4, 5};
    const SparseColumns rhs {.cols = 5, .col_ptr = cp, .row_idx = cols};
    const auto all_kinds = [&]
    {
      REQUIRE(ms.solve(b, 9).has_value());
      REQUIRE(ms.solve_transpose(b, 9).has_value());
      REQUIRE(ms.solve_sparse(rhs, x).has_value());
      REQUIRE(ms.selected_entries(rhs, rows, out, true).has_value());
      REQUIRE(ms.selected_inverse_entries(cols, rows, out).has_value());
      REQUIRE(ms.solve_refined(s.values, b, 9).has_value());
    };
    all_kinds();
    const auto bytes = ms.memory_bytes();
    for (int rep = 0; rep < 20; ++rep) {
      all_kinds();
      CHECK(ms.memory_bytes() == bytes);
    }
  }
}

TEST_CASE("multi-RHS: 2x2 block pivots are refused")  // NOLINT
{
  // [[0, 1], [1, 0]]: the scalar pivot 0 fails, the declared block works
  RawPatternBuilder pb(2);
  pb.add(0, 1);
  pb.add(1, 0);
  pb.add(0, 0);
  pb.add(1, 1);
  IndexVector<Index> slot;
  const auto p = pb.finish(slot);
  Options opts;
  opts.block_pivot_starts = {0};
  auto sym = analyze(Backend::builtin, p, opts);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  std::vector<double> v(4, 0.0);
  v[static_cast<std::size_t>(slot[0])] = 1.0;
  v[static_cast<std::size_t>(slot[1])] = 1.0;
  REQUIRE(lu.factor(v).has_value());
  REQUIRE(lu.stats().last_block_pivots == 1);
  MultiSolver ms(lu);
  std::vector<double> b {1.0, 2.0};
  const auto r = ms.solve(b, 1);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::unavailable);
}
