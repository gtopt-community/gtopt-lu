// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_bench.cpp
 * @brief     A small gtopt-lu benchmark: analyze / factor / refactor /
 *            solve on a convection-diffusion grid
 *
 *   gtlu_bench [K=100] [REPS=20] [THREADS=1]
 *
 * The matrix is the 5-point upwind convection-diffusion operator on a
 * K x K grid (n = K², non-symmetric, diagonally dominant), the values
 * perturbed per repetition so `refactor` sees new numbers on the same
 * pattern.  Each configuration (static order, threshold + BTF/MD) is
 * timed per call; THREADS > 1 shares one Symbolic between threads, each
 * with its own Numeric (the layer's threading model).  Build with
 * -DGTLU_BUILD_BENCH=ON and an optimised build type.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <print>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace
{

using Clock = std::chrono::steady_clock;

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Matrix
{
  gtlu::Pattern pattern;
  gtlu::IndexVector<gtlu::Index> slot;  ///< entry k -> CSC slot
  struct Entry
  {
    gtlu::Index row;
    gtlu::Index col;
    double value;
  };
  std::vector<Entry> entries;
};

[[nodiscard]] Matrix grid(int k)
{
  Matrix m;
  const auto id = [k](int i, int j) { return (i * k) + j; };
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      const int r = id(i, j);
      m.entries.push_back({.row = r, .col = r, .value = 4.5});
      if (i > 0) {
        m.entries.push_back({.row = r, .col = id(i - 1, j), .value = -1.3});
      }
      if (i + 1 < k) {
        m.entries.push_back({.row = r, .col = id(i + 1, j), .value = -0.7});
      }
      if (j > 0) {
        m.entries.push_back({.row = r, .col = id(i, j - 1), .value = -1.2});
      }
      if (j + 1 < k) {
        m.entries.push_back({.row = r, .col = id(i, j + 1), .value = -0.8});
      }
    }
  }
  gtlu::RawPatternBuilder pb(k * k);
  for (const auto& e : m.entries) {
    pb.add(e.row, e.col);
  }
  m.pattern = pb.finish(m.slot);
  return m;
}

/// The CSC values of `m`, scaled by (1 + eps·rep) off the diagonal.
void assemble(const Matrix& m, int rep, std::vector<double>& values)
{
  values.assign(static_cast<std::size_t>(m.pattern.nnz()), 0.0);
  const double f = 1.0 + (1e-3 * rep);
  gtlu::Index k = 0;
  for (const auto& e : m.entries) {
    const auto s = static_cast<std::size_t>(m.slot[k++]);
    values[s] += e.row == e.col ? e.value : e.value * f;
  }
}

struct Timing
{
  double factor {0};
  double refactor {0};
  double solve {0};
  double solve_t {0};
  double residual {0};
};

[[nodiscard]] Timing run(const Matrix& m,
                         const gtlu::SymbolicPtr& sym,
                         int reps)
{
  Timing t;
  gtlu::Numeric num(sym);
  std::vector<double> values;
  const auto n = static_cast<std::size_t>(m.pattern.n);
  std::vector<double> b(n);
  std::vector<double> x(n);
  std::vector<double> ax(n);
  assemble(m, 0, values);
  auto t0 = Clock::now();
  if (!num.factor(values)) {
    std::println(stderr, "factor failed");
    std::exit(1);
  }
  t.factor = seconds_since(t0);
  for (int rep = 1; rep <= reps; ++rep) {
    assemble(m, rep, values);
    t0 = Clock::now();
    if (!num.refactor(values)) {
      std::println(stderr, "refactor failed");
      std::exit(1);
    }
    t.refactor += seconds_since(t0);
    for (std::size_t i = 0; i < n; ++i) {
      b[i] = std::sin(static_cast<double>(i + rep));
    }
    x = b;
    t0 = Clock::now();
    if (!num.solve(x)) {
      std::println(stderr, "solve failed");
      std::exit(1);
    }
    t.solve += seconds_since(t0);
    gtlu::multiply(m.pattern, values, x, ax);
    for (std::size_t i = 0; i < n; ++i) {
      t.residual = std::max(t.residual, std::abs(ax[i] - b[i]));
    }
    x = b;
    t0 = Clock::now();
    if (!num.solve_transpose(x)) {
      std::println(stderr, "solve_transpose failed");
      std::exit(1);
    }
    t.solve_t += seconds_since(t0);
  }
  t.refactor /= reps;
  t.solve /= reps;
  t.solve_t /= reps;
  return t;
}

}  // namespace

namespace
{

int bench_main(int argc, char** argv)
{
  const auto arg = [&](int i, int dflt)
  { return argc > i ? std::atoi(argv[i]) : dflt; };  // NOLINT
  const int k = arg(1, 100);
  const int reps = std::max(1, arg(2, 20));
  const int threads = std::max(1, arg(3, 1));
  const auto m = grid(k);
  std::println("gtopt-lu {}  n = {}  nnz = {}  reps = {}  threads = {}",
               gtlu::version(),
               m.pattern.n,
               m.pattern.nnz(),
               reps,
               threads);

  struct Config
  {
    const char* name;
    gtlu::Options opts;
  };
  const std::vector<Config> configs {
      {.name = "static_order", .opts = {}},
      {.name = "threshold natural",
       .opts = {.pivoting = gtlu::Pivoting::threshold,
                .ordering = gtlu::Ordering::natural}},
      {.name = "threshold btf_md",
       .opts = {.pivoting = gtlu::Pivoting::threshold,
                .ordering = gtlu::Ordering::btf_md}},
  };
  std::println("{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12} {:>9}",
               "config",
               "analyze ms",
               "factor ms",
               "refact ms",
               "solve ms",
               "solveT ms",
               "fill nnz",
               "resid");
  for (const auto& c : configs) {
    const auto t0 = Clock::now();
    auto sym = gtlu::analyze(gtlu::Backend::builtin, m.pattern, c.opts);
    const double analyze_s = seconds_since(t0);
    if (!sym) {
      std::println("{:<20} analyze failed: {}", c.name, sym.error().message);
      continue;
    }
    std::vector<Timing> per(static_cast<std::size_t>(threads));
    {
      std::vector<std::jthread> pool;
      pool.reserve(static_cast<std::size_t>(threads));
      for (int i = 0; i < threads; ++i) {
        pool.emplace_back(
            [&, i] { per[static_cast<std::size_t>(i)] = run(m, *sym, reps); });
      }
    }
    gtlu::Numeric probe(*sym);
    std::vector<double> values;
    assemble(m, 0, values);
    if (!probe.factor(values)) {
      continue;
    }
    const auto& t = per.front();
    std::println(
        "{:<20} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>12} "
        "{:>9.1e}",
        c.name,
        1e3 * analyze_s,
        1e3 * t.factor,
        1e3 * t.refactor,
        1e3 * t.solve,
        1e3 * t.solve_t,
        probe.fill_nnz(),
        t.residual);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return bench_main(argc, argv);
  } catch (const std::exception& e) {
    return std::fputs(e.what(), stderr) < 0 ? 2 : 1;
  }
}
