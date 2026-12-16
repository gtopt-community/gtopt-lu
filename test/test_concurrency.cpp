// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_concurrency.cpp
 * @brief     The threading contract under real concurrency (run it under
 *            ThreadSanitizer: -DGTLU_SANITIZER=thread)
 *
 * A `Symbolic` is immutable and shared read-only (`SymbolicPtr`); every
 * thread factors, refactors and solves in its own `Numeric`.  These tests
 * start all threads at one barrier so the shared reads overlap, and run
 * every builtin configuration (static order, threshold pivoting with each
 * column order, the threshold fallback, perturbation, 2x2 block pivots,
 * equilibration, iterative refinement, condest) plus every other
 * available backend.  `SymbolicCache` is hit from many threads with
 * several patterns and option sets, more than its capacity, while other
 * threads read its counters.
 */

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::concurrency_tests
{
namespace
{

constexpr int k_threads = 8;

struct System
{
  Pattern pattern;
  std::vector<double> values;
};

/// An n x n non-symmetric sparse system, diagonally dominant, with a
/// pseudo-random off-diagonal pattern (fixed seed) and a pair-friendly
/// tridiagonal band (block pivots need the (k, k+1) couplings).
[[nodiscard]] System make_system(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_int_distribution<Index> col(0, n - 1);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  RawPatternBuilder pb(n);
  std::vector<double> v;
  for (Index i = 0; i < n; ++i) {
    pb.add(i, i);
    v.push_back(8.0 + (0.01 * i));
    if (i + 1 < n) {
      pb.add(i, i + 1);
      v.push_back(val(rng));
      pb.add(i + 1, i);
      v.push_back(val(rng));
    }
    for (int k = 0; k < 3; ++k) {
      pb.add(i, col(rng));
      v.push_back(0.5 * val(rng));
    }
  }
  IndexVector<Index> slot;
  System s {.pattern = pb.finish(slot), .values = {}};
  s.values.assign(static_cast<std::size_t>(s.pattern.nnz()), 0.0);
  for (const Index k : indices(slot)) {
    s.values[static_cast<std::size_t>(slot[k])] +=
        v[static_cast<std::size_t>(k)];
  }
  return s;
}

/// The values of round `r` of thread `t`: the same pattern, other numbers.
void perturb(const System& base, int t, int r, std::vector<double>& out)
{
  out = base.values;
  for (std::size_t k = 0; k < out.size(); ++k) {
    out[k] *= 1.0 + (1e-3 * (t + 1) * std::cos(static_cast<double>(r + k)));
  }
}

[[nodiscard]] double max_residual(const Pattern& p,
                                  const std::vector<double>& values,
                                  const std::vector<double>& x,
                                  const std::vector<double>& b,
                                  bool transpose)
{
  std::vector<double> ax(b.size());
  multiply(p, values, x, ax, transpose);
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::abs(ax[i] - b[i]));
  }
  return worst;
}

struct Config
{
  std::string name;
  Backend backend {Backend::builtin};
  Options opts {};
};

[[nodiscard]] std::vector<Config> configs()
{
  std::vector<Config> out {
      {.name = "static_order", .opts = {}},
      {.name = "threshold natural",
       .opts = {.pivoting = Pivoting::threshold,
                .ordering = Ordering::natural}},
      {.name = "threshold btf",
       .opts = {.pivoting = Pivoting::threshold, .ordering = Ordering::btf}},
      {.name = "threshold btf_md",
       .opts = {.pivoting = Pivoting::threshold, .ordering = Ordering::btf_md}},
      {.name = "threshold_fallback", .opts = {.threshold_fallback = true}},
      {.name = "perturbation + growth limit",
       .opts = {.growth_limit = 1e6,
                .refine_max_iter = 2,
                .pivot_perturbation = true,
                .perturbation_limit = 4}},
      {.name = "block pivots", .opts = {.block_pivot_starts = {0, 10, 20, 30}}},
      {.name = "scaling max + refinement",
       .opts = {.refine_max_iter = 3, .scaling = Scaling::max}},
  };
  for (const auto& info : available_backends()) {
    if (info.available && info.backend != Backend::builtin) {
      out.push_back({
          .name = std::string(backend_name(info.backend)),
          .backend = info.backend,
      });
    }
  }
  return out;
}

}  // namespace

TEST_CASE("concurrency: one shared Symbolic, a Numeric per thread")  // NOLINT
{
  const auto base = make_system(120, 7);
  const auto n = static_cast<std::size_t>(base.pattern.n);
  for (const auto& c : configs()) {
    CAPTURE(c.name);
    auto sym = analyze(c.backend, base.pattern, c.opts);
    REQUIRE(sym.has_value());
    const SymbolicPtr& shared = *sym;
    const bool has_transpose = c.backend != Backend::eigen;
    std::vector<double> err(k_threads, 1.0);
    std::vector<int> failures(k_threads, 0);
    std::barrier start(k_threads);
    {
      std::vector<std::jthread> pool;
      pool.reserve(k_threads);
      for (int t = 0; t < k_threads; ++t) {
        pool.emplace_back(
            [&, t]
            {
              const auto tt = static_cast<std::size_t>(t);
              Numeric num(shared);  // the shared analysis, read-only
              std::vector<double> values;
              std::vector<double> x(n);
              std::vector<double> b(n);
              double worst = 0.0;
              start.arrive_and_wait();
              for (int r = 0; r < 12; ++r) {
                perturb(base, t, r, values);
                const auto ok =
                    r == 0 ? num.factor(values) : num.refactor(values);
                if (!ok) {
                  ++failures[tt];
                  continue;
                }
                for (std::size_t i = 0; i < n; ++i) {
                  b[i] = std::sin(0.1 * static_cast<double>(t + r + i));
                }
                // Eigen has no transposed solve (documented: unavailable)
                const bool transpose = has_transpose && (r % 2) == 1;
                x = b;
                const auto solved = transpose ? num.solve_transpose(values, x)
                                              : num.solve(values, x);
                if (!solved) {
                  ++failures[tt];
                  continue;
                }
                worst = std::max(
                    worst, max_residual(base.pattern, values, x, b, transpose));
                if (has_transpose && r % 4 == 3 && !num.condest(values)) {
                  ++failures[tt];
                }
              }
              (void)num.stats();
              (void)num.memory_bytes();
              (void)num.fill_nnz();
              (void)shared->memory_bytes();
              err[tt] = worst;
            });
      }
    }
    for (int t = 0; t < k_threads; ++t) {
      CAPTURE(t);
      CHECK(failures[static_cast<std::size_t>(t)] == 0);
      CHECK(err[static_cast<std::size_t>(t)] < 1e-9);
    }
  }
}

TEST_CASE("concurrency: SymbolicCache under contention")  // NOLINT
{
  // four patterns x two option sets = eight keys, capacity five: the
  // threads race to store, the late keys are analysed but not kept
  std::vector<System> systems;
  systems.reserve(4);
  for (std::uint32_t s = 0; s < 4; ++s) {
    systems.push_back(make_system(40 + static_cast<Index>(10 * s), 100 + s));
  }
  const std::vector<Options> option_sets {
      {},
      {.pivoting = Pivoting::threshold},
  };
  constexpr std::size_t capacity = 5;
  SymbolicCache cache(capacity);
  constexpr int rounds = 24;
  std::vector<int> failures(k_threads, 0);
  std::atomic<bool> done {false};
  int reader_violations = 0;
  std::int32_t last_hits = 0;
  std::barrier start(k_threads + 1);
  {
    // a reader of the counters while the writers run (no doctest
    // assertion off the main thread: it records, the main thread checks)
    std::jthread reader(
        [&]
        {
          start.arrive_and_wait();
          std::size_t last_size = 0;
          while (!done.load(std::memory_order_acquire)) {
            const auto s = cache.size();
            const auto h = cache.hits();
            // entries are never evicted, hits never go back
            if (s < last_size || s > capacity || h < last_hits) {
              ++reader_violations;
            }
            last_size = s;
            last_hits = h;
          }
        });
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            const auto tt = static_cast<std::size_t>(t);
            start.arrive_and_wait();
            for (int r = 0; r < rounds; ++r) {
              const auto key = tt + static_cast<std::size_t>(r);
              const auto& sys = systems[key % systems.size()];
              const auto& opts = option_sets[(key / 4) % option_sets.size()];
              auto sym = cache.get(Backend::builtin, sys.pattern, opts);
              if (!sym || (*sym)->pattern() != sys.pattern
                  || (*sym)->options() != opts)
              {
                ++failures[tt];
                continue;
              }
              Numeric num(*sym);
              std::vector<double> b(static_cast<std::size_t>(sys.pattern.n),
                                    1.0);
              auto x = b;
              if (!num.factor(sys.values) || !num.solve(x)
                  || max_residual(
                         sys.pattern, sys.values, x, b, /*transpose=*/false)
                      > 1e-9)
              {
                ++failures[tt];
              }
            }
          });
    }
    pool.clear();  // join the writers
    done.store(true, std::memory_order_release);
  }
  CHECK(reader_violations == 0);
  for (int t = 0; t < k_threads; ++t) {
    CAPTURE(t);
    CHECK(failures[static_cast<std::size_t>(t)] == 0);
  }
  CHECK(cache.size() == capacity);
  // a stored key is served from the cache (one shared analysis), a key
  // past the capacity is analysed afresh on every lookup
  std::size_t shared_keys = 0;
  for (const auto& sys : systems) {
    for (const auto& opts : option_sets) {
      auto a = cache.get(Backend::builtin, sys.pattern, opts);
      auto b = cache.get(Backend::builtin, sys.pattern, opts);
      REQUIRE(a.has_value());
      REQUIRE(b.has_value());
      shared_keys += (a->get() == b->get()) ? 1U : 0U;
    }
  }
  CHECK(shared_keys == capacity);
  CHECK(cache.hits() >= last_hits);
  CHECK(cache.hits() > 0);
}

}  // namespace gtlu::concurrency_tests
