// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_parallel.cpp
 * @brief     Parallel factor of the builtin LU (Options::max_threads):
 *            the same bits for any thread count, failures reported as
 *            the serial kernel does, executors and the thread pool
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/executor.hpp>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;

// inside the layer's namespace: no using-directive leaks into the
// other tests of a unity batch
namespace gtlu::parallel_tests
{

namespace
{

struct Sys
{
  Pattern pattern;
  std::vector<double> values;
};

struct Triplet
{
  Index row;
  Index col;
  double value;
};

[[nodiscard]] Sys from_triplets(Index n, const std::vector<Triplet>& t)
{
  RawPatternBuilder pb(n);
  for (const auto& e : t) {
    pb.add(e.row, e.col);
  }
  IndexVector<Index> slot;
  Sys s;
  s.pattern = pb.finish(slot);
  s.values.assign(static_cast<std::size_t>(s.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < t.size(); ++k) {
    s.values[static_cast<std::size_t>(slot[static_cast<Index>(k)])] +=
        t[k].value;
  }
  return s;
}

/// Nested-dissection order of the cells [r0, r1) x [c0, c1) of a grid
/// of `cols` columns: both halves first, then the separator line.
void nd_order(
    Index r0, Index r1, Index c0, Index c1, Index cols, std::vector<Index>& out)
{
  const Index h = r1 - r0;
  const Index w = c1 - c0;
  if (h <= 0 || w <= 0) {
    return;
  }
  if (h * w <= 4) {
    for (Index r = r0; r < r1; ++r) {
      for (Index c = c0; c < c1; ++c) {
        out.push_back((r * cols) + c);
      }
    }
    return;
  }
  if (w >= h) {
    const Index m = c0 + (w / 2);
    nd_order(r0, r1, c0, m, cols, out);
    nd_order(r0, r1, m + 1, c1, cols, out);
    for (Index r = r0; r < r1; ++r) {
      out.push_back((r * cols) + m);
    }
  } else {
    const Index m = r0 + (h / 2);
    nd_order(r0, m, c0, c1, cols, out);
    nd_order(m + 1, r1, c0, c1, cols, out);
    for (Index c = c0; c < c1; ++c) {
      out.push_back((m * cols) + c);
    }
  }
}

/// A k x k 9-point non-symmetric grid operator in nested-dissection
/// order (a bushy elimination DAG), random values, diagonally dominant
/// by `dominance` (< 1: some rows not dominant, pivots vary).
[[nodiscard]] Sys nd_grid(Index k, std::uint32_t seed, double dominance = 1.1)
{
  std::vector<Index> order;
  nd_order(0, k, 0, k, k, order);
  std::vector<Index> pos(order.size());
  for (std::size_t p = 0; p < order.size(); ++p) {
    pos[static_cast<std::size_t>(order[p])] = static_cast<Index>(p);
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<Triplet> t;
  for (Index r = 0; r < k; ++r) {
    for (Index c = 0; c < k; ++c) {
      const Index i =
          pos[(static_cast<std::size_t>(r) * static_cast<std::size_t>(k))
              + static_cast<std::size_t>(c)];
      double sum = 0.0;
      for (Index dr = -1; dr <= 1; ++dr) {
        for (Index dc = -1; dc <= 1; ++dc) {
          const Index rr = r + dr;
          const Index cc = c + dc;
          if ((dr == 0 && dc == 0) || rr < 0 || rr >= k || cc < 0 || cc >= k) {
            continue;
          }
          const double v = val(rng);
          sum += std::abs(v);
          t.push_back({
              .row = i,
              .col = pos[(static_cast<std::size_t>(rr)
                          * static_cast<std::size_t>(k))
                         + static_cast<std::size_t>(cc)],
              .value = v,
          });
        }
      }
      t.push_back({.row = i, .col = i, .value = (dominance * sum) + 0.01});
    }
  }
  return from_triplets(k * k, t);
}

[[nodiscard]] std::vector<double> rhs_of(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> b(static_cast<std::size_t>(n));
  for (auto& v : b) {
    v = val(rng);
  }
  return b;
}

[[nodiscard]] bool same_bits(const std::vector<double>& a,
                             const std::vector<double>& b)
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

/// What a factor leaves behind, compared field by field.
struct Outcome
{
  bool ok {false};
  Status status {Status::ok};
  Index col {-1};
  std::vector<double> x {};  ///< solve and transposed solve, when ok
  std::int32_t perturbations {0};
  double growth {0.0};
  double row_growth {0.0};
  Index row_growth_row {-1};
  double pivot_ratio {0.0};
  std::int32_t threads {1};
};

[[nodiscard]] bool operator==(const Outcome& a, const Outcome& b)
{
  return a.ok == b.ok && a.status == b.status && a.col == b.col
      && same_bits(a.x, b.x) && a.perturbations == b.perturbations
      && std::bit_cast<std::uint64_t>(a.growth)
      == std::bit_cast<std::uint64_t>(b.growth)
      && std::bit_cast<std::uint64_t>(a.row_growth)
      == std::bit_cast<std::uint64_t>(b.row_growth)
      && a.row_growth_row == b.row_growth_row
      && std::bit_cast<std::uint64_t>(a.pivot_ratio)
      == std::bit_cast<std::uint64_t>(b.pivot_ratio);
}

[[nodiscard]] Outcome outcome_of(Numeric& lu,
                                 const Expected<>& r,
                                 std::span<const double> values)
{
  Outcome o;
  o.ok = r.has_value();
  if (!o.ok) {
    o.status = r.error().status;
    o.col = r.error().col.value_of();
  } else {
    const Index n = lu.symbolic()->pattern().n;
    auto x = rhs_of(n, 7);
    auto y = rhs_of(n, 8);
    const auto opts = lu.symbolic()->options();
    const bool refine = opts.refine_max_iter > 0;
    REQUIRE((refine ? lu.solve(values, x) : lu.solve(x)));
    REQUIRE((refine ? lu.solve_transpose(values, y) : lu.solve_transpose(y)));
    o.x = std::move(x);
    o.x.insert(o.x.end(), y.begin(), y.end());
  }
  const auto& st = lu.stats();
  o.perturbations = st.last_perturbations;
  o.growth = st.last_growth;
  o.row_growth = st.last_row_growth;
  o.row_growth_row = st.last_row_growth_row;
  o.pivot_ratio = st.last_pivot_ratio;
  o.threads = st.last_threads;
  return o;
}

/// factor `a`, then refactor `b` (same pattern), with `threads`.
struct Pair
{
  Outcome factor;
  Outcome refactor;
};

[[nodiscard]] Pair run(const Sys& a,
                       const std::vector<double>& b,
                       Options opts,
                       std::int32_t threads,
                       const std::shared_ptr<Executor>& ex)
{
  opts.max_threads = threads;
  opts.parallel_min_work = 0.0;
  auto sym = analyze(Backend::builtin, a.pattern, opts);
  REQUIRE(sym);
  Numeric lu(*sym);
  lu.set_executor(ex);
  Pair p;
  const auto r1 = lu.factor(a.values);
  p.factor = outcome_of(lu, r1, a.values);
  const auto r2 = lu.refactor(b);
  p.refactor = outcome_of(lu, r2, b);
  return p;
}

[[nodiscard]] std::vector<double> perturb_values(const std::vector<double>& v,
                                                 std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> f(0.9, 1.1);
  auto w = v;
  for (auto& x : w) {
    x *= f(rng);
  }
  return w;
}

/// A runs-every-task-on-the-caller executor that claims a concurrency
/// of `c`: the kernel must not need its tasks to run at once.
class SequentialExecutor final : public Executor
{
public:
  explicit SequentialExecutor(int c)
      : m_c_(c)
  {
  }
  [[nodiscard]] int concurrency() const noexcept override { return m_c_; }
  void bulk(int count, TaskFn fn, void* ctx) override
  {
    // backwards: the last task first, to prove the order is free
    for (int t = count; t-- > 0;) {
      fn(ctx, t);
    }
  }

private:
  int m_c_;
};

/// Rows of `s` with no entry left of the diagonal (leaves of the DAG:
/// their pivot is a_ii itself).
[[nodiscard]] std::vector<Index> leaf_rows(const Sys& s)
{
  const Index n = s.pattern.n;
  std::vector<char> has_left(static_cast<std::size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
      if (s.pattern.row_idx[q] > j) {
        has_left[static_cast<std::size_t>(s.pattern.row_idx[q])] = 1;
      }
    }
  }
  std::vector<Index> out;
  for (Index i = 0; i < n; ++i) {
    if (has_left[static_cast<std::size_t>(i)] == 0) {
      out.push_back(i);
    }
  }
  return out;
}

/// The CSC slot of a(i, j).
[[nodiscard]] std::size_t slot_of(const Pattern& p, Index i, Index j)
{
  for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
    if (p.row_idx[q] == i) {
      return static_cast<std::size_t>(q);
    }
  }
  return static_cast<std::size_t>(-1);
}

constexpr std::array<std::int32_t, 6> k_threads {2, 3, 4, 7, 8, 16};

/// Every thread count gives the serial outcome, through `ex`.
void check_all_threads(const Sys& a,
                       const std::vector<double>& b,
                       const Options& opts,
                       const std::shared_ptr<Executor>& ex,
                       bool expect_parallel = true)
{
  const auto ref = run(a, b, opts, 1, ex);
  CHECK(ref.factor.threads == 1);
  for (const auto t : k_threads) {
    CAPTURE(t);
    const auto got = run(a, b, opts, t, ex);
    CHECK(got.factor == ref.factor);
    CHECK(got.refactor == ref.refactor);
    if (expect_parallel) {
      // the refactor runs the static kernel in every configuration
      CHECK(got.refactor.threads == std::min(t, ex->concurrency()));
    }
  }
}

}  // namespace

TEST_CASE("parallel factor: same bits as serial, static order")  // NOLINT
{
  const auto ex = std::make_shared<ThreadPool>(16);
  for (const Index k : {12, 40}) {
    for (const double dom : {1.1, 0.6}) {
      CAPTURE(k);
      CAPTURE(dom);
      const auto a = nd_grid(k, 11U + static_cast<std::uint32_t>(k), dom);
      const auto b = perturb_values(a.values, 5);
      check_all_threads(a, b, Options {}, ex);
      check_all_threads(a, b, Options {.scaling = Scaling::max}, ex);
      check_all_threads(
          a,
          b,
          Options {.pivot_mode = PivotMode::absolute, .growth_limit = 0},
          ex);
    }
  }
}

TEST_CASE("parallel factor: threshold refactor, same bits")  // NOLINT
{
  const auto ex = std::make_shared<ThreadPool>(16);
  for (const Index k : {15, 36}) {
    CAPTURE(k);
    const auto a = nd_grid(k, 3U, 0.5);
    const auto b = perturb_values(a.values, 9);
    for (const auto ord : {Ordering::btf_md, Ordering::natural}) {
      const Options o {
          .pivoting = Pivoting::threshold,
          .ordering = ord,
      };
      check_all_threads(a, b, o, ex);
      check_all_threads(
          a,
          b,
          Options {.pivoting = Pivoting::threshold, .scaling = Scaling::max},
          ex);
    }
  }
}

TEST_CASE("parallel factor: any executor, any task order")  // NOLINT
{
  const auto a = nd_grid(30, 21U);
  const auto b = perturb_values(a.values, 4);
  check_all_threads(a, b, Options {}, std::make_shared<SequentialExecutor>(8));
  check_all_threads(a, b, Options {}, shared_thread_pool());
  // concurrency 1: always the serial kernel
  const auto one = std::make_shared<SequentialExecutor>(1);
  const auto p = run(a, b, Options {}, 8, one);
  CHECK(p.factor.threads == 1);
  CHECK(p.refactor.threads == 1);
}

TEST_CASE("parallel factor: failures as the serial kernel")  // NOLINT
{
  const auto ex = std::make_shared<ThreadPool>(8);
  const auto base = nd_grid(30, 41U);
  const Index n = base.pattern.n;
  const auto b = perturb_values(base.values, 6);

  SUBCASE("zero rows: the smallest is reported, once")
  {
    for (const Index r0 : {n / 3, n / 2, n - 1}) {
      CAPTURE(r0);
      auto a = base;
      for (Index j = 0; j < n; ++j) {
        for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q)
        {
          const Index i = a.pattern.row_idx[q];
          if (i == r0 || i == (r0 / 2) + (n / 3)) {
            a.values[static_cast<std::size_t>(q)] = 0.0;
          }
        }
      }
      check_all_threads(a, b, Options {}, ex, /*expect_parallel=*/false);
      const auto p = run(a, b, Options {}, 8, ex);
      CHECK_FALSE(p.factor.ok);
      CHECK(p.factor.status == Status::singular);
    }
  }
  SUBCASE("a NaN value: invalid_value at the same row")
  {
    auto a = base;
    a.values[a.values.size() / 2] = std::numeric_limits<double>::quiet_NaN();
    check_all_threads(a, b, Options {}, ex, /*expect_parallel=*/false);
    const auto p = run(a, b, Options {}, 8, ex);
    CHECK(p.factor.status == Status::invalid_value);
  }
  SUBCASE("tiny pivots of leaf rows, absolute and relative")
  {
    auto a = base;
    const auto leaves = leaf_rows(a);
    REQUIRE(leaves.size() > 8);
    for (std::size_t m = 2; m < leaves.size(); m += 5) {
      const Index r = leaves[m];
      a.values[slot_of(a.pattern, r, r)] = 1e-300;
    }
    check_all_threads(a, b, Options {}, ex, /*expect_parallel=*/false);
    check_all_threads(a,
                      b,
                      Options {.pivot_mode = PivotMode::absolute},
                      ex,
                      /*expect_parallel=*/false);
  }
  SUBCASE("growth limit")
  {
    const auto a = nd_grid(30, 41U, 0.3);
    check_all_threads(
        a, b, Options {.growth_limit = 1.0}, ex, /*expect_parallel=*/false);
    const auto p = run(a, b, Options {.growth_limit = 1.0}, 8, ex);
    CHECK(p.factor.status == Status::growth);
  }
  SUBCASE("threshold fallback after a parallel failure")
  {
    auto a = base;
    const auto leaves = leaf_rows(a);
    a.values[slot_of(a.pattern, leaves[3], leaves[3])] = 0.0;
    a.values[slot_of(a.pattern, leaves[7], leaves[7])] = 0.0;
    check_all_threads(a,
                      b,
                      Options {.threshold_fallback = true},
                      ex,
                      /*expect_parallel=*/false);
  }
}

TEST_CASE("parallel factor: perturbation limit counted in row order")  // NOLINT
{
  const auto ex = std::make_shared<ThreadPool>(8);
  auto a = nd_grid(30, 51U);
  const auto leaves = leaf_rows(a);
  REQUIRE(leaves.size() > 40);
  // zero pivots on many leaves: each one perturbed, in row order
  Index zeros = 0;
  for (std::size_t m = 0; m < leaves.size(); m += 3) {
    const Index r = leaves[m];
    a.values[slot_of(a.pattern, r, r)] = 0.0;
    ++zeros;
  }
  const auto b = a.values;  // refactor: the same zeros
  for (const std::int32_t limit : {1, 4, 9, 1000}) {
    CAPTURE(limit);
    const Options o {
        .refine_max_iter = 2,
        .pivot_perturbation = true,
        .perturbation_limit = limit,
    };
    check_all_threads(a, b, o, ex, /*expect_parallel=*/false);
    const auto p = run(a, b, o, 8, ex);
    if (limit < zeros) {
      CHECK(p.factor.status == Status::singular);
      CHECK(p.factor.perturbations == limit);
    } else {
      CHECK(p.factor.ok);
      CHECK(p.factor.perturbations == zeros);
      CHECK(p.factor.threads == 8);
    }
  }
}

TEST_CASE("parallel factor: cutoff and decline")  // NOLINT
{
  const auto a = nd_grid(10, 1U);
  {
    // the default cutoff: a 100 x 100 factor stays serial
    auto sym = analyze(Backend::builtin, a.pattern, Options {.max_threads = 8});
    REQUIRE(sym);
    Numeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    CHECK(lu.stats().last_threads == 1);
    CHECK(lu.stats().parallel_factors == 0);
    CHECK(lu.stats().last_parallel_work > 0.0);
    CHECK(lu.stats().last_parallel_critical > 0.0);
    CHECK(lu.stats().last_parallel_critical <= lu.stats().last_parallel_work);
  }
  {
    // a tridiagonal chain: no parallelism, serial even with no cutoff
    std::vector<Triplet> t;
    const Index n = 500;
    for (Index i = 0; i < n; ++i) {
      t.push_back({.row = i, .col = i, .value = 4.0});
      if (i > 0) {
        t.push_back({.row = i, .col = i - 1, .value = -1.0});
        t.push_back({.row = i - 1, .col = i, .value = -1.0});
      }
    }
    const auto c = from_triplets(n, t);
    auto sym = analyze(Backend::builtin,
                       c.pattern,
                       Options {.max_threads = 8, .parallel_min_work = 1.0});
    REQUIRE(sym);
    Numeric lu(*sym);
    lu.set_executor(std::make_shared<ThreadPool>(8));
    REQUIRE(lu.factor(c.values));
    CHECK(lu.stats().last_threads == 1);
  }
  {
    // 2x2 block pivots: the serial kernel
    auto sym = analyze(Backend::builtin,
                       a.pattern,
                       Options {
                           .block_pivot_starts = {0},
                           .max_threads = 8,
                           .parallel_min_work = 0.0,
                       });
    REQUIRE(sym);
    Numeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    CHECK(lu.stats().last_threads == 1);
  }
}

TEST_CASE("parallel factor: option validation")  // NOLINT
{
  const auto a = nd_grid(4, 1U);
  for (const std::int32_t t : {0, -1, 1025}) {
    const auto sym =
        analyze(Backend::builtin, a.pattern, Options {.max_threads = t});
    REQUIRE_FALSE(sym);
    CHECK(sym.error().status == Status::invalid);
  }
  for (const double w : {-1.0,
                         std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()})
  {
    const auto sym =
        analyze(Backend::builtin, a.pattern, Options {.parallel_min_work = w});
    REQUIRE_FALSE(sym);
  }
  // the cache tells max_threads apart
  SymbolicCache cache;
  const auto s1 = cache.get(Backend::builtin, a.pattern, Options {});
  const auto s4 =
      cache.get(Backend::builtin, a.pattern, Options {.max_threads = 4});
  REQUIRE(s1);
  REQUIRE(s4);
  CHECK(s1->get() != s4->get());
  CHECK((*s4)->options().max_threads == 4);
}

TEST_CASE(
    "parallel factor: many Numerics on one Symbolic, shared pools")  // NOLINT
{
  // stress: more caller threads than pool threads, each factor itself
  // parallel; no deadlock, no oversubscription beyond callers + workers,
  // every result the serial bits
  const auto a = nd_grid(40, 61U, 0.8);
  const Options serial_opts {};
  Options par_opts {.max_threads = 4, .parallel_min_work = 0.0};
  auto sym1 = analyze(Backend::builtin, a.pattern, serial_opts);
  auto sym4 = analyze(Backend::builtin, a.pattern, par_opts);
  REQUIRE(sym1);
  REQUIRE(sym4);
  constexpr int k_values = 6;
  std::vector<std::vector<double>> vals;
  std::vector<std::vector<double>> ref;
  for (int v = 0; v < k_values; ++v) {
    vals.push_back(perturb_values(a.values, 100U + static_cast<unsigned>(v)));
    Numeric lu(*sym1);
    REQUIRE(lu.factor(vals.back()));
    auto x = rhs_of(a.pattern.n, 3);
    REQUIRE(lu.solve(x));
    ref.push_back(x);
  }
  const auto pool = std::make_shared<ThreadPool>(3);
  std::atomic<int> mismatches {0};
  std::atomic<int> failures {0};
  std::atomic<int> parallel {0};
  {
    std::vector<std::jthread> callers;
    callers.reserve(12);
    for (int c = 0; c < 12; ++c) {
      callers.emplace_back(
          [&, c]
          {
            Numeric lu(*sym4);
            if (c % 3 != 0) {
              lu.set_executor(pool);  // else the shared pool
            }
            for (int it = 0; it < 25; ++it) {
              const int v = (c + it) % k_values;
              const auto r =
                  it % 2 == 0 ? lu.factor(vals[v]) : lu.refactor(vals[v]);
              if (!r) {
                ++failures;
                continue;
              }
              parallel += lu.stats().last_threads > 1 ? 1 : 0;
              auto x = rhs_of(a.pattern.n, 3);
              if (!lu.solve(x)
                  || !same_bits(x, ref[static_cast<std::size_t>(v)])) {
                ++mismatches;
              }
            }
          });
    }
  }
  CHECK(failures.load() == 0);
  CHECK(mismatches.load() == 0);
  CHECK(parallel.load() > 0);
}

TEST_CASE("ThreadPool: bulk jobs")  // NOLINT
{
  SUBCASE("every task once, concurrency counted with the caller")
  {
    ThreadPool pool(4);
    CHECK(pool.concurrency() == 4);
    for (const int count : {0, 1, 3, 4, 17}) {
      std::vector<std::atomic<int>> hits(static_cast<std::size_t>(count) + 1);
      pool.bulk(
          count,
          [](void* ctx, int t) noexcept
          { static_cast<std::atomic<int>*>(ctx)[t].fetch_add(1); },
          hits.data());
      for (int t = 0; t < count; ++t) {
        CHECK(hits[static_cast<std::size_t>(t)].load() == 1);
      }
    }
  }
  SUBCASE("no workers: the caller runs all")
  {
    ThreadPool pool(1);
    CHECK(pool.concurrency() == 1);
    int sum = 0;
    pool.bulk(
        5,
        [](void* ctx, int t) noexcept { *static_cast<int*>(ctx) += t; },
        &sum);
    CHECK(sum == 10);
  }
  SUBCASE("concurrent callers, nested waits of the tasks on each other")
  {
    ThreadPool pool(3);
    // each job: 4 tasks that wait until all 4 started would deadlock
    // with a pool that needs its workers; here every task only adds
    std::atomic<long> total {0};
    {
      std::vector<std::jthread> callers;
      callers.reserve(8);
      for (int c = 0; c < 8; ++c) {
        callers.emplace_back(
            [&pool, &total]
            {
              for (int it = 0; it < 200; ++it) {
                pool.bulk(
                    4,
                    [](void* ctx, int t) noexcept
                    {
                      static_cast<std::atomic<long>*>(ctx)->fetch_add(
                          static_cast<long>(t) + 1);
                    },
                    &total);
              }
            });
      }
    }
    CHECK(total.load() == 8L * 200L * 10L);
  }
}

}  // namespace gtlu::parallel_tests
