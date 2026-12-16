// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_bench.cpp
 * @brief     gtopt-lu benchmark: speed and stability on a matrix suite
 *            (docs/benchmarks.md), plus a profiling loop
 *
 *   gtlu_bench [K [REPS [THREADS]]]     the grid table (the original form)
 *   gtlu_bench [options]
 *   gtlu_bench --cond T0|T1|T2 [--reps N] [--verbose] [files.mtx ...]
 *     (the condition estimators: accuracy against exact references and
 *     cost in solves, bench/cond_bench.cpp)
 *   gtlu_bench --real [DIR] [REPS=10]
 *     the real-case matrices (default: the bundle extracted at configure
 *     time), scaled and raw, per configuration: builtin static order,
 *     builtin threshold (BTF + the default order), builtin threshold
 *     with gtlu's max-norm scaling and, with -DGTLU_BENCH_KLU=ON and
 *     SuiteSparse KLU found, KLU (default options).  Times per call in
 *     ms: analyze, the first factor, the mean refactor on perturbed
 *     values, solve and solve_transpose.
 *
 * Inputs (one of):
 *   --grid K            the K x K convection-diffusion grid (default 100)
 *   --mtx PATH          a Matrix Market file, or every *.mtx[.gz|.zst|.xz|
 *                       .bz2] under a directory
 *   --suite T0|T1|T2    the suite of --index (default: $GTLU_BENCH_INDEX,
 *                       else bench/suites/index.json of the source tree);
 *                       tiers are cumulative
 *   --index FILE        the suite index (docs/benchmarks.md, "Index")
 * Modes:
 *   (default)           the timing table, every configuration
 *   --json OUT          speed + stability records as JSON ("-" = stdout)
 *   --loop N [--op OP]  profiling: OP (factor | refactor | solve | all) N
 *                       times on one matrix, --config (static_order)
 * Options:
 *   --backend LIST      builtin,klu,eigen,superlu (default builtin);
 *                       unavailable ones are reported and skipped
 *   --reps N            measured repetitions (default 10; table: 20)
 *   --warmup N          warm-up repetitions (default 2)
 *   --threads LIST      table: threads sharing one Symbolic (one value);
 *                       --json: the thread-scaling run, e.g. 1,2,4,8
 *   --no-speed / --no-stability / --no-perturbation
 *                       skip a block in --json mode (perturbation:
 *                       noise in A / b, many and special rhs, lsq)
 *   --require-pass      exit 1 unless every stability verdict is PASS
 *                       (the CI T0 gate)
 *   --config NAME       static_order | threshold_natural | threshold_btf_md
 *                       | threshold_btf_amd
 *   --label TEXT        recorded in the JSON (bench_run.sh: the git SHA)
 */

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <new>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>
#include <sys/resource.h>

#include "bench_index.hpp"
#include "bench_metrics.hpp"
#include "support/matrix.hpp"

// ---- allocation counter (allocations_after_first_factor) ----
// TSan's runtime defines the global allocation functions itself: under
// TSan nothing is replaced and the count stays 0.
#ifdef __SANITIZE_THREAD__
#  define GTLU_BENCH_COUNT_ALLOCS 0
#elifdef __has_feature
#  if __has_feature(thread_sanitizer)
#    define GTLU_BENCH_COUNT_ALLOCS 0
#  endif
#endif
#ifndef GTLU_BENCH_COUNT_ALLOCS
#  define GTLU_BENCH_COUNT_ALLOCS 1
#endif

namespace
{
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<std::uint64_t> g_allocations {0};
}  // namespace

std::uint64_t gtlu_bench::allocation_count() noexcept
{
  return g_allocations.load(std::memory_order_relaxed);
}

#if GTLU_BENCH_COUNT_ALLOCS
// the replaced global allocation functions pair malloc / free; gcc -O3
// inlines them into callers and then flags the free of "new" memory
#  if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#  endif
void* operator new(std::size_t n)
{
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n == 0 ? 1 : n)) {  // NOLINT
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n)
{
  return ::operator new(n);
}
void operator delete(void* p) noexcept
{
  std::free(p);  // NOLINT
}
void operator delete[](void* p) noexcept
{
  std::free(p);  // NOLINT
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);  // NOLINT
}
void operator delete[](void* p, std::size_t /*n*/) noexcept
{
  std::free(p);  // NOLINT
}
#  if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic pop
#  endif
#endif  // GTLU_BENCH_COUNT_ALLOCS

#include "../test/real/mm_io.hpp"
#include "cond_bench.hpp"

#ifdef GTLU_BENCH_KLU
#  include <klu.h>
#endif

namespace
{

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using gtlu_bench::Matrix;
using nlohmann::json;

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Config
{
  const char* name;
  gtlu::Options opts;
};

[[nodiscard]] const std::vector<Config>& configs()
{
  static const std::vector<Config> all {
      {.name = "static_order", .opts = {}},
      {.name = "threshold_natural",
       .opts = {.pivoting = gtlu::Pivoting::threshold,
                .ordering = gtlu::Ordering::natural}},
      {.name = "threshold_btf_md",
       .opts = {.pivoting = gtlu::Pivoting::threshold,
                .ordering = gtlu::Ordering::btf_md}},
      {.name = "threshold_btf_amd",
       .opts = {.pivoting = gtlu::Pivoting::threshold,
                .ordering = gtlu::Ordering::btf_amd}},
  };
  return all;
}

// ---- the timing table (the original gtlu_bench output) ----

struct Timing
{
  double factor {0};
  double refactor {0};
  double solve {0};
  double solve_t {0};
  double residual {0};
  std::string error {};
};

[[nodiscard]] Timing run(const Matrix& m,
                         const gtlu::SymbolicPtr& sym,
                         int reps)
{
  Timing t;
  gtlu::Numeric num(sym);
  std::vector<double> values;
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> b(n);
  std::vector<double> x(n);
  std::vector<double> ax(n);
  gtlu_bench::assemble(m, m.entries, 1.0, values);
  auto t0 = Clock::now();
  if (auto ok = num.factor(values); !ok) {
    t.error = "factor: " + ok.error().message;
    return t;
  }
  t.factor = seconds_since(t0);
  for (int rep = 1; rep <= reps; ++rep) {
    gtlu_bench::assemble(m, m.entries, 1.0 + (1e-3 * rep), values);
    t0 = Clock::now();
    if (auto ok = num.refactor(values); !ok) {
      t.error = "refactor: " + ok.error().message;
      return t;
    }
    t.refactor += seconds_since(t0);
    for (std::size_t i = 0; i < n; ++i) {
      b[i] = std::sin(static_cast<double>(i) + rep);
    }
    x = b;
    t0 = Clock::now();
    if (!num.solve(x)) {
      t.error = "solve failed";
      return t;
    }
    t.solve += seconds_since(t0);
    gtlu::multiply(m.pattern, values, x, ax);
    for (std::size_t i = 0; i < n; ++i) {
      t.residual = std::max(t.residual, std::abs(ax[i] - b[i]));
    }
    x = b;
    t0 = Clock::now();
    if (!num.solve_transpose(x)) {
      t.error = "solve_transpose failed";
      return t;
    }
    t.solve_t += seconds_since(t0);
  }
  t.refactor /= reps;
  t.solve /= reps;
  t.solve_t /= reps;
  return t;
}

void table(const Matrix& m, int reps, int threads, std::string_view only)
{
  std::println("{}  n = {}  nnz = {}  reps = {}  threads = {}",
               m.name,
               m.n,
               m.pattern.nnz(),
               reps,
               threads);
  std::println("{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12} {:>9}",
               "config",
               "analyze ms",
               "factor ms",
               "refact ms",
               "solve ms",
               "solveT ms",
               "fill nnz",
               "resid");
  for (const auto& c : configs()) {
    if (!only.empty() && only != c.name) {
      continue;
    }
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
    const auto& t = per.front();
    if (!t.error.empty()) {
      std::println("{:<20} {}", c.name, t.error);
      continue;
    }
    gtlu::Numeric probe(*sym);
    std::vector<double> values;
    gtlu_bench::assemble(m, m.entries, 1.0, values);
    if (!probe.factor(values)) {
      continue;
    }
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
}

// ---- the profiling loop ----

int loop(const Matrix& m,
         std::string_view config,
         std::string_view op,
         int loops)
{
  const auto it = std::ranges::find_if(
      configs(), [&](const Config& c) { return c.name == config; });
  if (it == configs().end()) {
    std::println(stderr, "unknown --config {}", config);
    return 2;
  }
  if (op != "factor" && op != "refactor" && op != "solve" && op != "all") {
    std::println(stderr, "unknown --op {}", op);
    return 2;
  }
  auto sym = gtlu::analyze(gtlu::Backend::builtin, m.pattern, it->opts);
  if (!sym) {
    std::println(stderr, "analyze failed: {}", sym.error().message);
    return 1;
  }
  gtlu::Numeric num(*sym);
  std::vector<double> v0;
  std::vector<double> v1;
  gtlu_bench::assemble(m, m.entries, 1.0, v0);
  gtlu_bench::assemble(m, m.entries, 1.001, v1);
  if (auto ok = num.factor(v0); !ok) {
    std::println(stderr, "factor failed: {}", ok.error().message);
    return 1;
  }
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> b(n);
  for (std::size_t i = 0; i < n; ++i) {
    b[i] = std::sin(static_cast<double>(i));
  }
  std::vector<double> x(n);
  bool ok = true;
  const auto t0 = Clock::now();
  for (int k = 0; k < loops && ok; ++k) {
    const auto& v = (k % 2 == 0) ? v1 : v0;
    if (op == "factor") {
      ok = num.factor(v).has_value();
    } else if (op == "refactor") {
      ok = num.refactor(v).has_value();
    } else if (op == "solve") {
      x = b;
      ok = num.solve(x).has_value();
    } else {
      x = b;
      ok = num.refactor(v).has_value() && num.solve(x).has_value();
      x = b;
      ok = ok && num.solve_transpose(x).has_value();
    }
  }
  const double s = seconds_since(t0);
  if (!ok) {
    std::println(stderr, "{} failed", op);
    return 1;
  }
  std::println(
      "{}  n = {}  nnz = {}  fill = {}  config {}  op {}  x {}: "
      "{:.3f} s, {:.4f} ms per call",
      m.name,
      m.n,
      m.pattern.nnz(),
      num.fill_nnz(),
      config,
      op,
      loops,
      s,
      1e3 * s / loops);
  return 0;
}

// ---- the suite (JSON) ----

[[nodiscard]] std::vector<std::string> split(std::string_view s)
{
  std::vector<std::string> out;
  while (!s.empty()) {
    const auto c = s.find(',');
    out.emplace_back(s.substr(0, c));
    s = c == std::string_view::npos ? std::string_view {} : s.substr(c + 1);
  }
  return out;
}

[[nodiscard]] int to_int(std::string_view s, std::string_view what)
{
  int v = 0;
  const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc {} || p != s.data() + s.size()) {
    throw std::invalid_argument(std::format("{}: not an integer: {}", what, s));
  }
  return v;
}

struct Args
{
  int k {100};
  int reps {-1};
  int warmup {2};
  std::vector<int> threads {};
  int loops {0};
  std::string config {};
  std::string op {"all"};
  std::optional<fs::path> mtx {};
  std::string suite {};
  std::optional<fs::path> index {};
  std::optional<std::string> json_out {};
  std::vector<std::string> backends {"builtin"};
  bool speed {true};
  bool stability {true};
  bool perturbation {true};
  bool require_pass {false};
  std::string label {};
};

[[nodiscard]] Args parse(int argc, char** argv)
{
  const std::vector<std::string_view> args(argv + 1, argv + argc);
  Args a;
  std::size_t positional = 0;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto arg = args[i];
    const auto value = [&]
    {
      if (i + 1 >= args.size()) {
        throw std::invalid_argument(std::format("{} needs a value", arg));
      }
      return args[++i];
    };
    if (arg == "--grid") {
      a.k = to_int(value(), arg);
    } else if (arg == "--mtx") {
      a.mtx = fs::path(value());
    } else if (arg == "--suite") {
      a.suite = value();
    } else if (arg == "--index") {
      a.index = fs::path(value());
    } else if (arg == "--json") {
      a.json_out = std::string(value());
    } else if (arg == "--backend") {
      a.backends = split(value());
    } else if (arg == "--reps") {
      a.reps = to_int(value(), arg);
    } else if (arg == "--warmup") {
      a.warmup = to_int(value(), arg);
    } else if (arg == "--threads") {
      a.threads.clear();
      for (const auto& t : split(value())) {
        a.threads.push_back(to_int(t, arg));
      }
    } else if (arg == "--config") {
      a.config = value();
    } else if (arg == "--loop") {
      a.loops = to_int(value(), arg);
    } else if (arg == "--op") {
      a.op = value();
    } else if (arg == "--label") {
      a.label = value();
    } else if (arg == "--no-speed") {
      a.speed = false;
    } else if (arg == "--no-stability") {
      a.stability = false;
    } else if (arg == "--no-perturbation") {
      a.perturbation = false;
    } else if (arg == "--require-pass") {
      a.require_pass = true;
    } else if (arg == "-h" || arg == "--help") {
      std::println(
          "usage: gtlu_bench [K [REPS [THREADS]]] | [--grid K | "
          "--mtx PATH | --suite T0|T1|T2 [--index FILE]] "
          "[--backend LIST] [--reps N] [--warmup N] "
          "[--threads LIST] [--json OUT] [--no-speed] "
          "[--no-stability] [--no-perturbation] [--require-pass] [--label "
          "TEXT] "
          "[--config NAME] [--loop N [--op factor|refactor|solve|"
          "all]]  (docs/benchmarks.md)");
      std::exit(0);  // NOLINT(concurrency-mt-unsafe)
    } else if (!arg.starts_with('-') && positional < 3) {
      const int v = to_int(arg, "argument");
      if (positional == 0) {
        a.k = v;
      } else if (positional == 1) {
        a.reps = v;
      } else {
        a.threads = {v};
      }
      ++positional;
    } else {
      throw std::invalid_argument(std::format("unknown argument {}", arg));
    }
  }
  return a;
}

[[nodiscard]] fs::path default_index()
{
  if (const char* e = std::getenv("GTLU_BENCH_INDEX");  // NOLINT
      e != nullptr && *e != '\0')
  {
    return e;
  }
  return fs::path(GTLU_BENCH_SOURCE_DIR) / "suites" / "index.json";
}

[[nodiscard]] json backend_record(gtlu::Backend b)
{
  const auto info = gtlu::backend_info(b);
  return json {
      {"backend", std::string(gtlu::backend_name(b))},
      {"available", info.available},
      {"version", info.version},
      {"note", info.note},
  };
}

int suite_main(const Args& a,
               const std::vector<Matrix>& matrices,
               const std::vector<std::string>& skipped)
{
  std::vector<gtlu::Backend> backends;
  json backend_info = json::array();
  for (const auto& name : a.backends) {
    const auto b = gtlu::parse_backend(name);
    if (!b) {
      throw std::invalid_argument("unknown backend " + name);
    }
    backend_info.push_back(backend_record(*b));
    if (gtlu::is_available(*b)) {
      backends.push_back(*b);
    } else {
      std::println(stderr, "backend {} unavailable: skipped", name);
    }
  }
  gtlu_bench::SpeedConfig sc {
      .warmup = std::max(0, a.warmup),
      .reps = a.reps > 0 ? a.reps : 10,
      .threads = a.threads,
  };
  const gtlu_bench::StabilityConfig stc {};
  json results = json::array();
  int not_pass = 0;
  const auto t0 = Clock::now();
  for (const auto& m : matrices) {
    for (const auto b : backends) {
      json r {
          {"matrix", m.name},
          {"tier", m.tier},
          {"family", m.family},
          {"kind", m.kind},
          {"variant", m.variant},
          {"tags", m.tags},
          {"n", m.n},
          {"nnz", m.pattern.nnz()},
          {"backend", std::string(gtlu::backend_name(b))},
      };
      if (a.speed) {
        r["speed"] = gtlu_bench::speed(m, b, sc);
      }
      if (!m.base.empty()) {
        r["synthetic"] = {{"base", m.base},
                          {"transform", m.transform},
                          {"level", m.level},
                          {"seed", m.seed}};
      }
      if (a.stability) {
        r["stability"] = gtlu_bench::stability(m, b, stc);
        auto verdict = gtlu_bench::worst_verdict(r["stability"]);
        if (a.perturbation) {
          r["perturbation"] = gtlu_bench::perturbation(m, b, stc);
          verdict = gtlu_bench::worst_verdict(json::array(
              {{{"verdict", verdict}},
               {{"verdict",
                 r["perturbation"].value("verdict", std::string("PASS"))}}}));
        }
        r["verdict"] = verdict;
        if (verdict != "PASS") {
          ++not_pass;
        }
      }
      std::println(stderr,
                   "{:<36} {:<8} n {:>7}  {}",
                   m.name,
                   gtlu::backend_name(b),
                   m.n,
                   r.value("verdict", std::string("-")));
      results.push_back(std::move(r));
    }
  }
  rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  const json doc {
      {"schema", "gtlu-bench/1"},
      {"gtlu_version", std::string(gtlu::version())},
      {"label", a.label},
      {"suite", a.suite},
      {"reps", sc.reps},
      {"warmup", sc.warmup},
      {"backends", backend_info},
      {"skipped", skipped},
      // glibc's rusage field is an anonymous union member
      {"peak_rss_kib",
       ru.ru_maxrss},  // NOLINT(cppcoreguidelines-pro-type-union-access)
      {"wall_seconds", seconds_since(t0)},
      {"results", results},
  };
  if (a.json_out) {
    if (*a.json_out == "-") {
      std::cout << doc.dump(1) << '\n';
    } else {
      std::ofstream out(*a.json_out);
      out << doc.dump(1) << '\n';
      if (!out) {
        throw std::runtime_error("cannot write " + *a.json_out);
      }
    }
  }
  for (const auto& s : skipped) {
    std::println(stderr, "skipped: {}", s);
  }
  if (a.require_pass && not_pass > 0) {
    std::println(stderr, "{} result(s) not PASS (--require-pass)", not_pass);
    return 1;
  }
  return 0;
}

int bench_main(int argc, char** argv)
{
  const auto a = parse(argc, argv);
  std::vector<Matrix> matrices;
  std::vector<std::string> skipped;
  if (!a.suite.empty()) {
    matrices = gtlu_bench::load_index(
        a.index.value_or(default_index()), a.suite, skipped);
  } else if (a.mtx) {
    matrices = gtlu_bench::load_path(*a.mtx);
  } else if (auto g = gtlu_bench::generate("grid", a.k, 1)) {
    g->name = std::format("grid {}x{}", a.k, a.k);
    matrices.push_back(std::move(*g));
  }
  if (matrices.empty()) {
    std::println(stderr, "no usable matrix");
    return 1;
  }
  if (a.loops > 0) {
    if (matrices.size() != 1) {
      std::println(
          stderr, "--loop takes one matrix ({} given)", matrices.size());
      return 2;
    }
    return loop(matrices.front(),
                a.config.empty() ? "static_order" : a.config,
                a.op,
                a.loops);
  }
  if (a.json_out || !a.suite.empty() || a.require_pass) {
    return suite_main(a, matrices, skipped);
  }
  std::println("gtopt-lu {}", gtlu::version());
  const int threads = a.threads.empty() ? 1 : std::max(1, a.threads.front());
  for (const auto& m : matrices) {
    table(m, a.reps > 0 ? a.reps : 20, threads, a.config);
  }
  return 0;
}

}  // namespace

namespace
{

struct RealTiming
{
  bool ok {false};
  std::string error {};
  double analyze {0};
  double factor {0};
  double refactor {0};
  double solve {0};
  double solve_t {0};
  std::size_t fill {0};
};

/// values · (1 + 1e-3 sin(q + rep)): new numbers on the same pattern.
void perturb(std::span<const double> base, int rep, std::vector<double>& out)
{
  out.assign(base.begin(), base.end());
  for (std::size_t q = 0; q < out.size(); ++q) {
    out[q] *= 1.0 + (1e-3 * std::sin(static_cast<double>(q + rep)));
  }
}

[[nodiscard]] RealTiming time_gtlu(const gtlu::mm::CscMatrix& m,
                                   const gtlu::Options& opts,
                                   int reps)
{
  RealTiming t;
  auto t0 = Clock::now();
  auto sym = gtlu::analyze(gtlu::Backend::builtin, m.pattern, opts);
  t.analyze = seconds_since(t0);
  if (!sym) {
    t.error = sym.error().message;
    return t;
  }
  gtlu::Numeric num(*sym);
  t0 = Clock::now();
  if (auto f = num.factor(m.values); !f) {
    t.error = f.error().message;
    return t;
  }
  t.factor = seconds_since(t0);
  t.fill = num.fill_nnz();
  const auto n = static_cast<std::size_t>(m.pattern.n);
  std::vector<double> v;
  std::vector<double> x(n);
  for (int rep = 1; rep <= reps; ++rep) {
    perturb(m.values, rep, v);
    t0 = Clock::now();
    if (!num.refactor(v)) {
      t.error = "refactor failed";
      return t;
    }
    t.refactor += seconds_since(t0);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = std::sin(static_cast<double>(i + rep));
    }
    t0 = Clock::now();
    if (!num.solve(x)) {
      t.error = "solve failed";
      return t;
    }
    t.solve += seconds_since(t0);
    t0 = Clock::now();
    if (!num.solve_transpose(x)) {
      t.error = "solve_transpose failed";
      return t;
    }
    t.solve_t += seconds_since(t0);
  }
  t.refactor /= reps;
  t.solve /= reps;
  t.solve_t /= reps;
  t.ok = true;
  return t;
}

#ifdef GTLU_BENCH_KLU
[[nodiscard]] RealTiming time_klu(const gtlu::mm::CscMatrix& m, int reps)
{
  RealTiming t;
  const auto& p = m.pattern;
  std::vector<std::int32_t> ap(p.col_ptr.begin(), p.col_ptr.end());
  std::vector<std::int32_t> ai(p.row_idx.begin(), p.row_idx.end());
  klu_common common;
  klu_defaults(&common);
  auto t0 = Clock::now();
  klu_symbolic* sym = klu_analyze(p.n, ap.data(), ai.data(), &common);
  t.analyze = seconds_since(t0);
  if (sym == nullptr) {
    t.error = std::format("klu_analyze status {}", common.status);
    return t;
  }
  std::vector<double> v(m.values);
  t0 = Clock::now();
  klu_numeric* num = klu_factor(ap.data(), ai.data(), v.data(), sym, &common);
  t.factor = seconds_since(t0);
  if (num == nullptr) {
    t.error = std::format("klu_factor status {}", common.status);
    klu_free_symbolic(&sym, &common);
    return t;
  }
  t.fill =
      static_cast<std::size_t>(num->lnz) + static_cast<std::size_t>(num->unz);
  const auto n = static_cast<std::size_t>(p.n);
  std::vector<double> x(n);
  bool ok = true;
  for (int rep = 1; rep <= reps && ok; ++rep) {
    perturb(m.values, rep, v);
    t0 = Clock::now();
    ok = klu_refactor(ap.data(), ai.data(), v.data(), sym, num, &common) != 0;
    t.refactor += seconds_since(t0);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = std::sin(static_cast<double>(i + rep));
    }
    t0 = Clock::now();
    ok = ok && klu_solve(sym, num, p.n, 1, x.data(), &common) != 0;
    t.solve += seconds_since(t0);
    t0 = Clock::now();
    ok = ok && klu_tsolve(sym, num, p.n, 1, x.data(), &common) != 0;
    t.solve_t += seconds_since(t0);
  }
  klu_free_numeric(&num, &common);
  klu_free_symbolic(&sym, &common);
  if (!ok) {
    t.error = std::format("klu status {}", common.status);
    return t;
  }
  t.refactor /= reps;
  t.solve /= reps;
  t.solve_t /= reps;
  t.ok = true;
  return t;
}
#endif

int real_main(int argc, char** argv)
{
  std::vector<std::string_view> args;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (int i = 2; i < argc; ++i) {
    args.emplace_back(argv[i]);
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  const auto [dir, reps] = gtlu::mm::parse_real_args(args, GTLU_REAL_DATA_DIR);
  const auto cases = gtlu::mm::list_cases(dir);
  if (cases.empty()) {
    std::println(stderr, "no real-case matrices under {}", dir);
    return 1;
  }
  std::println(
      "gtopt-lu {}  real cases: {}  reps = {}", gtlu::version(), dir, reps);
  std::println(
      "{:<44} {:>6} {:>8} {:<6} {:<14} {:>8} {:>8} {:>8} {:>8} "
      "{:>8} {:>9}",
      "matrix",
      "n",
      "nnz",
      "var",
      "config",
      "anlz ms",
      "fact ms",
      "refac ms",
      "solve ms",
      "solvT ms",
      "fill");
  gtlu::Options thr;
  thr.pivoting = gtlu::Pivoting::threshold;
  gtlu::Options thr_max = thr;
  thr_max.scaling = gtlu::Scaling::max;
  const std::vector<std::pair<const char*, gtlu::Options>> configs {
      {"static", {}},
      {"threshold", thr},
      {"threshold+max", thr_max},
  };
  for (const auto& c : cases) {
    std::vector<std::pair<const char*, std::optional<gtlu::mm::CscMatrix>>>
        variants;
    variants.emplace_back("scaled", gtlu::mm::read_coordinate(c.scaled));
    if (!c.raw.empty()) {
      variants.emplace_back("raw", gtlu::mm::read_coordinate(c.raw));
    }
    for (const auto& [vname, m] : variants) {
      if (!m) {
        std::println("{:<44} unreadable", c.name);
        continue;
      }
      const auto row = [&](const char* cfg, const RealTiming& t)
      {
        if (!t.ok) {
          std::println("{:<44} {:>6} {:>8} {:<6} {:<14} failed: {}",
                       c.name,
                       m->pattern.n,
                       m->pattern.nnz(),
                       vname,
                       cfg,
                       t.error);
          return;
        }
        std::println(
            "{:<44} {:>6} {:>8} {:<6} {:<14} {:>8.3f} {:>8.3f} "
            "{:>8.3f} {:>8.3f} {:>8.3f} {:>9}",
            c.name,
            m->pattern.n,
            m->pattern.nnz(),
            vname,
            cfg,
            1e3 * t.analyze,
            1e3 * t.factor,
            1e3 * t.refactor,
            1e3 * t.solve,
            1e3 * t.solve_t,
            t.fill);
      };
      for (const auto& [cfg, opts] : configs) {
        row(cfg, time_gtlu(*m, opts, reps));
      }
#ifdef GTLU_BENCH_KLU
      row("klu", time_klu(*m, reps));
#endif
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc > 1 && std::string_view(argv[1]) == "--cond") {  // NOLINT
      return gtlu_cond_bench::cond_bench_main(argc - 2, argv + 2);  // NOLINT
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (argc > 1 && std::string_view {argv[1]} == "--real") {
      return real_main(argc, argv);
    }
    return bench_main(argc, argv);
  } catch (const std::exception& e) {
    // best effort: nothing to do if stderr is gone
    (void)std::fputs("gtlu_bench: ", stderr);
    (void)std::fputs(e.what(), stderr);
    (void)std::fputs("\n", stderr);
    return 2;
  } catch (...) {
    return 2;
  }
}
