// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

using namespace gtlu;
// inside the layer's namespace: no using-directive leaks into the
// other tests of a unity batch
namespace gtlu
{

namespace
{

/// The backends this build can run (builtin always).
std::vector<Backend> backends()
{
  std::vector<Backend> out;
  for (const auto& b : available_backends()) {
    if (b.available) {
      out.push_back(b.backend);
    }
  }
  return out;
}

/// A random sparse non-symmetric n x n system with a structurally full
/// diagonal (dominant when `dominant`): pattern + CSC values.
struct LuSystem
{
  Pattern pattern;
  std::vector<double> values;
};

LuSystem random_system(int n, double density, std::uint32_t seed, bool dominant)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::bernoulli_distribution keep(density);
  RawPatternBuilder pb(n);
  std::vector<double> v;
  std::vector<double> row_sum(static_cast<std::size_t>(n), 0.0);
  struct E
  {
    int r;
    int c;
    double v;
  };
  std::vector<E> es;
  for (int c = 0; c < n; ++c) {
    for (int r = 0; r < n; ++r) {
      if (r != c && keep(rng)) {
        es.push_back({.r = r, .c = c, .v = u(rng)});
        row_sum[static_cast<std::size_t>(r)] += std::abs(es.back().v);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    const double d =
        dominant ? row_sum[static_cast<std::size_t>(i)] + 1.0 : u(rng) + 2.0;
    es.push_back({.r = i, .c = i, .v = (i % 2 == 0) ? d : -d});
  }
  for (const auto& e : es) {
    pb.add(e.r, e.c);
  }
  IndexVector<Index> slot;
  LuSystem s {
      .pattern = pb.finish(slot),
      .values = {},
  };
  s.values.assign(s.pattern.nnz(), 0.0);
  for (const Index k : indices(slot)) {
    s.values[static_cast<std::size_t>(slot[k])] += es[k].v;
  }
  return s;
}

/// y = A x for a CSC matrix.
std::vector<double> multiply(const LuSystem& s, const std::vector<double>& x)
{
  std::vector<double> y(x.size(), 0.0);
  const auto& p = s.pattern;
  for (int c = 0; c < p.n; ++c) {
    for (int q = p.col_ptr[c]; q < p.col_ptr[c + 1]; ++q) {
      y[static_cast<std::size_t>(p.row_idx[q])] +=
          s.values[static_cast<std::size_t>(q)]
          * x[static_cast<std::size_t>(c)];
    }
  }
  return y;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b)
{
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(a[i] - b[i]));
  }
  return d;
}

/// Solve with `backend` and return x for the known solution `xs`.
double solve_error(Backend backend,
                   const LuSystem& s,
                   const std::vector<double>& xs)
{
  auto sym = analyze(backend, s.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(s.values).has_value());
  auto b = multiply(s, xs);
  REQUIRE(num.solve(b).has_value());
  return max_abs_diff(b, xs);
}

}  // namespace

TEST_CASE("sparse LU: backend registry and names")  // NOLINT
{
  const auto all = available_backends();
  REQUIRE(all.size() == 4);
  CHECK(all[0].backend == Backend::builtin);
  CHECK(all[0].available);
  CHECK(is_available(Backend::builtin));
  for (const auto& b : all) {
    CHECK(parse_backend(backend_name(b.backend)) == b.backend);
    CHECK_FALSE(b.license.empty());
    if (!b.available) {
      CHECK_FALSE(b.note.empty());
      // Eigen is opt-in at configure time: its note names the option;
      // KLU / SuperLU come from the host (none in this test binary
      // unless a probe test installed one)
      if (b.backend == Backend::eigen) {
        CHECK(b.note.contains("-DGTLU_EIGEN=ON"));
      }
      auto sym = analyze(b.backend,
                         Pattern {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}});
      REQUIRE_FALSE(sym.has_value());
      CHECK(sym.error().status == Status::unavailable);
    }
    MESSAGE(std::format("{}: {} {} {}",
                        backend_name(b.backend),
                        b.available ? "available" : "missing",
                        b.version,
                        b.available ? b.location : b.note));
  }
  CHECK(parse_backend("KLU") == Backend::klu);
  CHECK(parse_backend("SuperLU") == Backend::superlu);
  CHECK_FALSE(parse_backend("umfpack").has_value());
  CHECK_FALSE(parse_backend("").has_value());
  CHECK_FALSE(parse_backend("kl").has_value());
  CHECK(is_available(choose_auto(200, 1)));
  CHECK(is_available(choose_auto(20000, 16)));
}

TEST_CASE("sparse LU: pattern builder merges duplicates")  // NOLINT
{
  RawPatternBuilder pb(3);
  pb.add(2, 0);
  pb.add(0, 0);
  pb.add(1, 1);
  pb.add(0, 0);  // duplicate
  pb.add(2, 2);
  pb.add(0, 2);
  IndexVector<Index> slot;
  const auto p = pb.finish(slot);
  CHECK(p.n == 3);
  CHECK(p.col_ptr == std::vector<int> {0, 2, 3, 5});
  CHECK(p.row_idx == std::vector<int> {0, 2, 1, 0, 2});
  CHECK(slot == std::vector<int> {1, 0, 2, 0, 4, 3});
  // malformed patterns are refused
  auto bad = analyze(Backend::builtin,
                     Pattern {.n = 2, .col_ptr = {0, 1}, .row_idx = {0}});
  REQUIRE_FALSE(bad.has_value());
  CHECK(bad.error().status == Status::invalid);
  auto unsorted =
      analyze(Backend::builtin,
              Pattern {.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {1, 0, 1}});
  REQUIRE_FALSE(unsorted.has_value());
  CHECK(unsorted.error().status == Status::invalid);
}

TEST_CASE("sparse LU: random systems on every backend")  // NOLINT
{
  for (const auto be : backends()) {
    CAPTURE(std::string {backend_name(be)});
    for (const int n : {1, 2, 7, 40, 200}) {
      for (const double dens : {0.02, 0.1, 0.3}) {
        CAPTURE(n);
        CAPTURE(dens);
        const auto s = random_system(
            n, dens, static_cast<std::uint32_t>(n * 31), /*dominant=*/true);
        std::vector<double> xs(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
          xs[static_cast<std::size_t>(i)] = std::sin(1.0 + i);
        }
        CHECK(solve_error(be, s, xs) < 1e-10);
      }
    }
    // non-dominant but well-posed (the pivoting backends pivot; the
    // builtin's static order holds on this diagonal)
    const auto s = random_system(60, 0.08, 7, /*dominant=*/false);
    std::vector<double> xs(60, 1.0);
    CHECK(solve_error(be, s, xs) < 1e-8);
  }
}

TEST_CASE(
    "sparse LU: refactor with the same pattern, stats and memory")  // NOLINT
{
  for (const auto be : backends()) {
    CAPTURE(std::string {backend_name(be)});
    auto s = random_system(120, 0.05, 11, /*dominant=*/true);
    auto sym = analyze(be, s.pattern, Options {.profile = true});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    CHECK_FALSE(num.factored());
    std::vector<double> rhs(120, 1.0);
    CHECK_FALSE(num.solve(rhs).has_value());  // before a factor
    REQUIRE(num.factor(s.values).has_value());
    CHECK(num.fill_nnz() >= s.pattern.nnz());
    CHECK(num.memory_bytes() > 0);
    std::vector<double> xs(120);
    for (std::size_t i = 0; i < xs.size(); ++i) {
      xs[i] = std::cos(0.3 * static_cast<double>(i));
    }
    for (int round = 1; round <= 5; ++round) {
      for (std::size_t k = 0; k < s.values.size(); ++k) {
        s.values[k] *= 1.0 + (0.01 * round * std::sin(static_cast<double>(k)));
      }
      REQUIRE(num.refactor(s.values).has_value());
      auto b = multiply(s, xs);
      REQUIRE(num.solve(b).has_value());
      CHECK(max_abs_diff(b, xs) < 1e-10);
    }
    CHECK(num.stats().factors == 1);
    CHECK(num.stats().refactors == 5);
    CHECK(num.stats().solves == 5);
    CHECK(num.stats().factor_seconds > 0.0);
    // wrong sizes are refused, not undefined
    std::vector<double> shorter(s.values.size() - 1, 1.0);
    CHECK(num.refactor(shorter).error().status == Status::invalid);
    std::vector<double> small(3, 1.0);
    CHECK(num.solve(small).error().status == Status::invalid);
    // a moved-from Numeric is empty, the moved-to one still solves
    Numeric other(std::move(num));
    auto b = multiply(s, xs);
    REQUIRE(other.solve(b).has_value());
    CHECK(max_abs_diff(b, xs) < 1e-10);
    CHECK((*sym)->memory_bytes() >= sizeof(Symbolic));
  }
}

TEST_CASE("sparse LU: singular systems are reported")  // NOLINT
{
  for (const auto be : backends()) {
    CAPTURE(std::string {backend_name(be)});
    // two identical rows: numerically singular
    RawPatternBuilder pb(3);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        pb.add(r, c);
      }
    }
    IndexVector<Index> slot;
    auto p = pb.finish(slot);
    const std::vector<double> vals {1, 1, 2, 2, 2, 4, 3, 3, 5};  // CSC
    auto sym = analyze(be, p);
    if (!sym) {
      CHECK(sym.error().status == Status::singular);
      continue;
    }
    Numeric num(*sym);
    auto r = num.factor(vals);
    REQUIRE_FALSE(r.has_value());
    CHECK((r.error().status == Status::singular
           || r.error().status == Status::tiny_pivot));
    CHECK_FALSE(num.factored());
    // structurally singular: an empty column
    const Pattern hole {.n = 2, .col_ptr = {0, 2, 2}, .row_idx = {0, 1}};
    auto hs = analyze(be, hole);
    if (hs) {
      Numeric hn(*hs);
      CHECK_FALSE(hn.factor(std::vector<double> {1.0, 2.0}).has_value());
    } else {
      CHECK(hs.error().status != Status::ok);
    }
  }
}

TEST_CASE("sparse LU: one shared Symbolic, many threads")  // NOLINT
{
  // the thread-safety contract: the Symbolic is read-only and shared,
  // each thread owns its Numeric (run this under TSan)
  for (const auto be : backends()) {
    CAPTURE(std::string {backend_name(be)});
    const auto base = random_system(150, 0.04, 23, /*dominant=*/true);
    auto sym = analyze(be, base.pattern);
    REQUIRE(sym.has_value());
    const SymbolicPtr& shared = *sym;
    constexpr int threads = 16;
    std::vector<double> err(threads, 1.0);
    {
      std::vector<std::jthread> pool;
      pool.reserve(threads);
      for (int t = 0; t < threads; ++t) {
        pool.emplace_back(
            [&, t]
            {
              Numeric num(shared);
              auto s = base;
              double worst = 0.0;
              std::vector<double> xs(150);
              for (int round = 0; round < 40; ++round) {
                for (std::size_t k = 0; k < s.values.size(); ++k) {
                  s.values[k] = base.values[k]
                      * (1.0 + (0.001 * (t + 1) * std::cos(round + k)));
                }
                for (std::size_t i = 0; i < xs.size(); ++i) {
                  xs[i] = std::sin(0.1 * (t + round + static_cast<int>(i)));
                }
                const auto ok =
                    round == 0 ? num.factor(s.values) : num.refactor(s.values);
                if (!ok) {
                  worst = 1.0;
                  break;
                }
                auto b = multiply(s, xs);
                if (!num.solve(b)) {
                  worst = 1.0;
                  break;
                }
                worst = std::max(worst, max_abs_diff(b, xs));
              }
              err[static_cast<std::size_t>(t)] = worst;
            });
      }
    }
    for (int t = 0; t < threads; ++t) {
      CAPTURE(t);
      CHECK(err[static_cast<std::size_t>(t)] < 1e-10);
    }
  }
}

TEST_CASE("sparse LU: the symbolic cache shares one analysis")  // NOLINT
{
  for (const auto be : backends()) {
    CAPTURE(std::string {backend_name(be)});
    const auto a = random_system(80, 0.05, 3, /*dominant=*/true);
    const auto b =
        random_system(80, 0.05, 4, /*dominant=*/true);  // another pattern
    SymbolicCache cache(2);
    constexpr int threads = 16;
    std::vector<SymbolicPtr> got(threads);
    std::vector<double> err(threads, 1.0);
    {
      std::vector<std::jthread> pool;
      pool.reserve(threads);
      for (int t = 0; t < threads; ++t) {
        pool.emplace_back(
            [&, t]
            {
              const auto& s = (t % 2 == 0) ? a : b;
              auto sym = cache.get(be, s.pattern);
              if (!sym) {
                return;
              }
              got[static_cast<std::size_t>(t)] = *sym;
              Numeric num(*sym);
              std::vector<double> xs(80, 0.5);
              if (num.factor(s.values)) {
                auto rhs = multiply(s, xs);
                if (num.solve(rhs)) {
                  err[static_cast<std::size_t>(t)] = max_abs_diff(rhs, xs);
                }
              }
            });
      }
    }
    CHECK(cache.size() == 2);
    for (int t = 0; t < threads; ++t) {
      CAPTURE(t);
      CHECK(err[static_cast<std::size_t>(t)] < 1e-10);
      REQUIRE(got[static_cast<std::size_t>(t)] != nullptr);
      CHECK(got[static_cast<std::size_t>(t)]->pattern()
            == ((t % 2 == 0) ? a : b).pattern);
    }
    // after the race every lookup returns the stored entry
    const auto again = cache.get(be, a.pattern);
    REQUIRE(again.has_value());
    CHECK(again->get() == cache.get(be, a.pattern)->get());
    CHECK(cache.hits() >= 2);
    // other options are another entry; past the capacity: not stored
    const auto c = random_system(30, 0.1, 5, /*dominant=*/true);
    REQUIRE(cache.get(be, c.pattern).has_value());
    CHECK(cache.size() == 2);
  }
}

}  // namespace gtlu
