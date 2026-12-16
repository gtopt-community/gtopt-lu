// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_block_bench.cpp
 * @brief     Block vs scalar benchmark of gtopt-lu: the block path of the
 *            builtin LU and the block-tridiagonal solvers against the
 *            scalar threshold LU, speed + memory + stability
 *
 *   gtlu_block_bench [--suite T0|T1|T2] [--index FILE.json]...
 *                    [--reps N] [--json OUT.json] [--filter SUBSTR]
 *
 * Matrices: the generated block families of test/block_cases.hpp (per
 * tier), plus the entries of each index file (Matrix Market, paths
 * relative to the index, "${VAR}" expanded) with
 *
 *   {"name": ..., "file": "x.mtx", "tier": "T1", "family": ...,
 *    "block_size": b}                         -- or
 *    "block_partition": "parts.txt"           -- block starts, one per
 *                                               line / whitespace
 *    "structure": "block_tridiagonal"         -- with block_size or
 *                                               block_partition
 *
 * A Matrix Market file may also declare "% block_size b" in its header
 * (used when the index entry gives none).  Per matrix and configuration:
 * analyze / first factor / refactor / solve / transposed solve times
 * (median over N repetitions of refactor + solve on perturbed values),
 * fill, bytes of the Symbolic + Numeric, heap allocations after the
 * first factor (a counting global operator new: this binary only),
 * backward error without refinement, forward error against x_true,
 * condest, block / threshold fallbacks.  The summary gives the block /
 * scalar ratios of refactor time, solve time, analyze time and memory as
 * geometric means per family and per b.  JSON through nlohmann::json.
 * Build with -DGTLU_BUILD_BENCH=ON and an optimised build type.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <new>
#include <print>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtlu/block_sparse.hpp>
#include <gtlu/block_tridiagonal.hpp>
#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#include "../test/block_cases.hpp"

// ---- allocation counter (this executable only) ----
namespace
{
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<long> g_allocs {0};
}  // namespace

void* operator new(std::size_t n)
{
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n == 0 ? 1 : n)) {  // NOLINT
    return p;
  }
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept
{
  std::free(p);  // NOLINT
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);  // NOLINT
}

namespace
{

using gtlu::Index;
using gtlu::cases::Case;
using Clock = std::chrono::steady_clock;
using nlohmann::json;

[[nodiscard]] double since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[nodiscard]] double median(std::vector<double> v)
{
  if (v.empty()) {
    return -1.0;
  }
  std::ranges::sort(v);
  return v[v.size() / 2];
}

[[nodiscard]] int tier_rank(const std::string& t)
{
  if (t == "T0") {
    return 0;
  }
  return t == "T1" ? 1 : 2;
}

// ---- Matrix Market ----

[[nodiscard]] bool read_mtx(const std::filesystem::path& path,
                            Case& c,
                            Index& declared_b)
{
  std::ifstream in(path);
  if (!in) {
    return false;
  }
  std::string line;
  std::getline(in, line);
  const bool symmetric = line.contains("symmetric");
  Index rows = 0;
  Index cols = 0;
  long nnz = 0;
  while (std::getline(in, line)) {
    if (line.starts_with('%')) {
      if (const auto at = line.find("block_size"); at != std::string::npos) {
        declared_b = std::atoi(line.c_str() + at + 10);  // NOLINT
      }
      continue;
    }
    std::istringstream hs(line);
    hs >> rows >> cols >> nnz;
    break;
  }
  if (rows != cols || rows <= 0) {
    return false;
  }
  gtlu::cases::Triplets t;
  t.n = rows;
  for (long k = 0; k < nnz; ++k) {
    Index i = 0;
    Index j = 0;
    double v = 0.0;
    if (!(in >> i >> j >> v)) {
      return false;
    }
    t.add(i - 1, j - 1, v);
    if (symmetric && i != j) {
      t.add(j - 1, i - 1, v);
    }
  }
  c = gtlu::cases::make_case(c.name, c.family, t, {});
  return true;
}

[[nodiscard]] std::string expand_env(const std::string& s, bool& missing)
{
  static const std::regex k_var(R"(\$\{([A-Za-z_][A-Za-z0-9_]*)\})");
  std::string out;
  auto it = s.cbegin();
  std::smatch m;
  while (std::regex_search(it, s.cend(), m, k_var)) {
    out.append(it, m[0].first);
    const char* v = std::getenv(m[1].str().c_str());  // NOLINT
    if (v == nullptr) {
      missing = true;
    } else {
      out += v;
    }
    it = m[0].second;
  }
  out.append(it, s.cend());
  return out;
}

void load_index(const std::filesystem::path& index,
                int max_tier,
                std::vector<Case>& out)
{
  std::ifstream in(index);
  if (!in) {
    std::println(stderr, "cannot read {}", index.string());
    return;
  }
  const auto doc = json::parse(in);
  for (const auto& e : doc.at("matrices")) {
    const std::string tier = e.value("tier", "T2");
    if (tier_rank(tier) > max_tier) {
      continue;
    }
    bool missing = false;
    const auto file = index.parent_path()
        / expand_env(e.at("file").get<std::string>(), missing);
    Case c;
    c.name = e.at("name").get<std::string>();
    c.family = e.value("family", "index");
    Index declared = 0;
    if (missing || !read_mtx(file, c, declared)) {
      std::println("  skip {} ({} unreadable)", c.name, file.string());
      continue;
    }
    const Index b = e.value("block_size", declared);
    if (e.contains("block_partition")) {
      std::ifstream pf(
          index.parent_path()
          / expand_env(e.at("block_partition").get<std::string>(), missing));
      Index v = 0;
      while (pf >> v) {
        c.partition.push_back(v);
      }
    } else if (b > 1 && c.pattern.n % b == 0) {
      c.partition = gtlu::uniform_partition(c.pattern.n, b);
      c.block_size = b;
    }
    c.tridiagonal = e.value("structure", "") == "block_tridiagonal";
    out.push_back(std::move(c));
  }
}

// ---- the generated families per tier ----

void generated(int max_tier, std::vector<Case>& out)
{
  namespace gc = gtlu::cases;
  out.push_back(gc::ieee13_yabc());
  out.push_back(gc::polar_jacobian(6, 6, 1));
  out.push_back(gc::dae_jacobian(3, 3, 1));
  out.push_back(gc::synthetic_tridiagonal(16, 3, 2.0, 0, 1));
  if (max_tier < 1) {
    return;
  }
  out.push_back(gc::radial_feeder_yabc(2000, 2));
  out.push_back(gc::polar_jacobian(60, 60, 2));
  out.push_back(gc::dae_jacobian(30, 30, 2));
  for (const Index b : {2, 3, 4, 6}) {
    out.push_back(
        gc::random_block(20000 / b,
                         b,
                         4,
                         1e6,
                         0,
                         std::uint64_t {100} + static_cast<std::uint64_t>(b)));
  }
  out.push_back(gc::block_angular_basis(8, 400, 20, 2, 3));
  out.push_back(gc::time_coupled(96, 8, 4, /*kkt=*/false, 3));
  if (max_tier < 2) {
    return;
  }
  out.push_back(gc::radial_feeder_yabc(20000, 3));
  out.push_back(gc::polar_jacobian(150, 150, 3));
  out.push_back(gc::dae_jacobian(80, 80, 3));
  for (const Index b : {2, 3, 4, 6}) {
    out.push_back(
        gc::random_block(100000 / b,
                         b,
                         4,
                         1e8,
                         0,
                         std::uint64_t {200} + static_cast<std::uint64_t>(b)));
    out.push_back(
        gc::random_block(20000 / b,
                         b,
                         4,
                         1e4,
                         20,
                         std::uint64_t {300} + static_cast<std::uint64_t>(b)));
  }
  out.push_back(gc::block_angular_basis(32, 500, 40, 3, 4));
  out.push_back(gc::time_coupled(24, 4, 2, /*kkt=*/true, 4));
  out.push_back(gc::time_coupled(365, 6, 3, /*kkt=*/false, 5));
  out.push_back(gc::dae_window(200, 5));
  out.push_back(gc::radial_feeder_yabc(5000, 6, /*chain=*/true));
  out.push_back(gc::transport_chain(20000, 2, 7));
  out.push_back(gc::transport_chain(10000, 3, 8));
  for (const Index b : {2, 4, 8, 16, 32}) {
    out.push_back(gc::synthetic_tridiagonal(
        8192, b, 2.0, 0, std::uint64_t {400} + static_cast<std::uint64_t>(b)));
  }
  out.push_back(gc::synthetic_tridiagonal(4096, 6, 0.3, 0, 9));
  out.push_back(gc::synthetic_tridiagonal(4096, 6, 2.0, 100, 10));
}

// ---- one configuration on one matrix ----

struct Result
{
  std::string config;
  bool ok {false};
  std::string error {};
  double analyze_s {-1};
  double factor_s {-1};
  double refactor_s {-1};
  double solve_s {-1};
  double solve_t_s {-1};
  std::size_t fill {0};
  std::size_t bytes {0};
  long allocs_after_first {0};
  double berr {-1};
  double fwd {-1};
  double condest {-1};
  int fallbacks {0};
  int block_fallbacks {0};
};

/// P A P^T with perm[k] = the row / column of A at position k; x_true
/// is the generator's in the permuted positions (the accuracy checks
/// compare against x_true of the permuted size, which is the same
/// pseudo-random vector: only timing and fill are read from this run)
[[nodiscard]] Case permuted(const Case& c, const std::vector<Index>& perm)
{
  std::vector<Index> pinv(perm.size());
  for (std::size_t k = 0; k < perm.size(); ++k) {
    pinv[static_cast<std::size_t>(perm[k])] = static_cast<Index>(k);
  }
  gtlu::cases::Triplets t;
  t.n = c.pattern.n;
  for (Index j = 0; j < c.pattern.n; ++j) {
    for (Index e = c.pattern.col_ptr[j]; e < c.pattern.col_ptr[j + 1]; ++e) {
      t.add(pinv[static_cast<std::size_t>(c.pattern.row_idx[e])],
            pinv[static_cast<std::size_t>(j)],
            c.values[static_cast<std::size_t>(e)]);
    }
  }
  return gtlu::cases::make_case(c.name, c.family, t, {});
}

/// perturbed values of repetition `rep` (off-diagonal scaled)
void perturb(const Case& c, int rep, std::vector<double>& v)
{
  v = c.values;
  const double f = 1.0 + (1e-4 * rep);
  for (Index j = 0; j < c.pattern.n; ++j) {
    for (Index e = c.pattern.col_ptr[j]; e < c.pattern.col_ptr[j + 1]; ++e) {
      if (c.pattern.row_idx[e] != j) {
        v[static_cast<std::size_t>(e)] *= f;
      }
    }
  }
}

void accuracy(const Case& c,
              const std::vector<double>& x,
              const std::vector<double>& b,
              Result& r)
{
  const auto xt = gtlu::cases::x_true(c.pattern.n);
  r.berr = gtlu::backward_error(c.pattern, c.values, x, b).value_or(1.0);
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    num = std::max(num, std::abs(x[i] - xt[i]));
    den = std::max(den, std::abs(xt[i]));
  }
  r.fwd = num / den;
}

[[nodiscard]] Result run_lu(const Case& c,
                            const char* name,
                            const gtlu::Options& opts,
                            int reps)
{
  Result r;
  r.config = name;
  auto t0 = Clock::now();
  auto sym = gtlu::analyze(gtlu::Backend::builtin, c.pattern, opts);
  r.analyze_s = since(t0);
  if (!sym) {
    r.error = sym.error().message;
    return r;
  }
  gtlu::Numeric num(*sym);
  t0 = Clock::now();
  if (auto ok = num.factor(c.values); !ok) {
    r.error = ok.error().message;
    return r;
  }
  r.factor_s = since(t0);
  const auto n = static_cast<std::size_t>(c.pattern.n);
  const auto xt = gtlu::cases::x_true(c.pattern.n);
  std::vector<double> b(n);
  gtlu::multiply(c.pattern, c.values, xt, b);
  std::vector<double> x = b;
  if (!num.solve(x)) {
    r.error = "solve";
    return r;
  }
  accuracy(c, x, b, r);
  r.condest = num.condest(c.values).value_or(-1.0);
  std::vector<std::vector<double>> vals(static_cast<std::size_t>(reps));
  for (int k = 0; k < reps; ++k) {
    perturb(c, k + 1, vals[static_cast<std::size_t>(k)]);
  }
  std::vector<double> tr;
  std::vector<double> ts;
  std::vector<double> tt;
  tr.reserve(static_cast<std::size_t>(reps));
  ts.reserve(static_cast<std::size_t>(reps));
  tt.reserve(static_cast<std::size_t>(reps));
  const long a0 = g_allocs.load();
  for (int k = 0; k < reps; ++k) {
    t0 = Clock::now();
    if (!num.refactor(vals[static_cast<std::size_t>(k)])) {
      r.error = "refactor";
      return r;
    }
    tr.push_back(since(t0));
    std::ranges::copy(b, x.begin());
    t0 = Clock::now();
    if (!num.solve(x)) {
      r.error = "solve";
      return r;
    }
    ts.push_back(since(t0));
    std::ranges::copy(b, x.begin());
    t0 = Clock::now();
    if (!num.solve_transpose(x)) {
      r.error = "solve_transpose";
      return r;
    }
    tt.push_back(since(t0));
  }
  r.allocs_after_first = g_allocs.load() - a0;
  r.refactor_s = median(tr);
  r.solve_s = median(ts);
  r.solve_t_s = median(tt);
  r.fill = num.fill_nnz();
  r.bytes = num.memory_bytes() + (*sym)->memory_bytes();
  r.fallbacks = num.stats().threshold_fallbacks;
  r.block_fallbacks = num.stats().block_fallbacks;
  r.ok = true;
  return r;
}

template<class Solver>
[[nodiscard]] Result run_tri(const Case& c,
                             const std::string& name,
                             const gtlu::TridiagonalOptions& o,
                             int reps)
{
  Result r;
  r.config = name;
  auto t0 = Clock::now();
  auto s = Solver::analyze(c.pattern, c.partition, o);
  r.analyze_s = since(t0);
  if (!s) {
    r.error = s.error().message;
    return r;
  }
  auto& solver = **s;
  t0 = Clock::now();
  if (auto ok = solver.factor(c.values); !ok) {
    r.error = ok.error().message;
    return r;
  }
  r.factor_s = since(t0);
  const auto n = static_cast<std::size_t>(c.pattern.n);
  const auto xt = gtlu::cases::x_true(c.pattern.n);
  std::vector<double> b(n);
  gtlu::multiply(c.pattern, c.values, xt, b);
  std::vector<double> x = b;
  if (!solver.solve(x)) {
    r.error = "solve";
    return r;
  }
  accuracy(c, x, b, r);
  std::vector<std::vector<double>> vals(static_cast<std::size_t>(reps));
  for (int k = 0; k < reps; ++k) {
    perturb(c, k + 1, vals[static_cast<std::size_t>(k)]);
  }
  std::vector<double> tr;
  std::vector<double> ts;
  tr.reserve(static_cast<std::size_t>(reps));
  ts.reserve(static_cast<std::size_t>(reps));
  const long a0 = g_allocs.load();
  for (int k = 0; k < reps; ++k) {
    t0 = Clock::now();
    if (!solver.factor(vals[static_cast<std::size_t>(k)])) {
      r.error = "refactor";
      return r;
    }
    tr.push_back(since(t0));
    std::ranges::copy(b, x.begin());
    t0 = Clock::now();
    if (!solver.solve(x)) {
      r.error = "solve";
      return r;
    }
    ts.push_back(since(t0));
  }
  r.allocs_after_first = g_allocs.load() - a0;
  r.refactor_s = median(tr);
  r.solve_s = median(ts);
  r.bytes = solver.memory_bytes();
  r.fallbacks = solver.stats().fallbacks;
  r.ok = true;
  return r;
}

[[nodiscard]] json to_json(const Result& r)
{
  return json {
      {"config", r.config},
      {"ok", r.ok},
      {"error", r.error},
      {"analyze_s", r.analyze_s},
      {"factor_s", r.factor_s},
      {"refactor_s", r.refactor_s},
      {"solve_s", r.solve_s},
      {"solve_transpose_s", r.solve_t_s},
      {"fill", r.fill},
      {"bytes", r.bytes},
      {"allocs_after_first_factor", r.allocs_after_first},
      {"berr", r.berr},
      {"fwd_err", r.fwd},
      {"condest", r.condest},
      {"threshold_fallbacks", r.fallbacks},
      {"block_fallbacks", r.block_fallbacks},
  };
}

void print_row(const Case& c, const Result& r)
{
  if (!r.ok) {
    std::println("{:<34} {:<18} FAILED: {}", c.name, r.config, r.error);
    return;
  }
  std::println(
      "{:<34} {:<18} {:>9.3f} {:>9.3f} {:>9.3f} {:>8.3f} {:>10} {:>9.1f} {:>4} "
      "{:>8.1e} {:>8.1e} {:>8.1e} {:>3}",
      c.name,
      r.config,
      1e3 * r.analyze_s,
      1e3 * r.factor_s,
      1e3 * r.refactor_s,
      1e3 * r.solve_s,
      r.fill,
      static_cast<double>(r.bytes) / 1024.0,
      r.allocs_after_first,
      r.berr,
      r.fwd,
      r.condest,
      r.fallbacks);
}

struct Ratio
{
  double log_refactor {0};
  double log_solve {0};
  double log_analyze {0};
  double log_bytes {0};
  int count {0};
};

int bench_main(int argc, char** argv)
{
  std::string suite = "T1";
  std::vector<std::string> indexes;
  std::string json_out;
  std::string filter;
  int reps = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];  // NOLINT
    const auto next = [&]
    {
      return i + 1 < argc ? std::string(argv[++i]) : std::string();
    };  // NOLINT
    if (a == "--suite") {
      suite = next();
    } else if (a == "--index") {
      indexes.push_back(next());
    } else if (a == "--json") {
      json_out = next();
    } else if (a == "--reps") {
      reps = std::max(1, std::atoi(next().c_str()));  // NOLINT
    } else if (a == "--filter") {
      filter = next();
    } else {
      std::println(stderr, "unknown argument {}", a);
      return 2;
    }
  }
  const int max_tier = tier_rank(suite);
  std::vector<Case> all;
  generated(max_tier, all);
  for (const auto& ix : indexes) {
    load_index(ix, max_tier, all);
  }
  std::println("gtopt-lu {} block bench  suite {}  reps {}  threads {}",
               gtlu::version(),
               suite,
               reps,
               std::thread::hardware_concurrency());
  std::println(
      "{:<34} {:<18} {:>9} {:>9} {:>9} {:>8} {:>10} {:>9} {:>4} {:>8} {:>8} "
      "{:>8} {:>3}",
      "matrix",
      "config",
      "analyze",
      "factor",
      "refact",
      "solve",
      "fill",
      "KiB",
      "allc",
      "berr",
      "fwd",
      "condest",
      "fb");
  json doc;
  doc["suite"] = suite;
  doc["reps"] = reps;
  doc["matrices"] = json::array();
  std::map<std::string, Ratio> by_family;
  std::map<std::string, Ratio> by_b;
  for (const auto& c : all) {
    if (!filter.empty() && !c.name.contains(filter)) {
      continue;
    }
    std::vector<Result> res;
    gtlu::Options scalar;
    scalar.pivoting = gtlu::Pivoting::threshold;
    scalar.ordering = gtlu::Ordering::btf_md;
    res.push_back(run_lu(c, "scalar_threshold", scalar, reps));
    // the dense block path takes pivot blocks up to 64 (larger blocks:
    // the tridiagonal solvers below, or the scalar path)
    Index widest = 0;
    for (std::size_t k = 0; k + 1 < c.partition.size(); ++k) {
      widest = std::max(widest, c.partition[k + 1] - c.partition[k]);
    }
    if (c.partition.size() >= 2 && widest <= 64) {
      // the scalar kernel on the block path's own structure: P A P^T in
      // the block fill order, static order (fallback to threshold)
      if (const auto perm = gtlu::block_fill_order(c.pattern, c.partition);
          !perm.empty())
      {
        const auto pc = permuted(c, perm);
        gtlu::Options st;
        st.threshold_fallback = true;
        res.push_back(run_lu(pc, "scalar_static_bord", st, reps));
      }
      gtlu::Options blk;
      if (c.block_size > 1) {
        blk.block_size = c.block_size;
      } else {
        blk.block_partition = c.partition;
      }
      res.push_back(run_lu(c, "block", blk, reps));
    }
    if (c.tridiagonal && gtlu::is_block_tridiagonal(c.pattern, c.partition)) {
      gtlu::TridiagonalOptions o;
      res.push_back(run_tri<gtlu::BlockTridiagonal>(c, "thomas", o, reps));
      res.push_back(
          run_tri<gtlu::SparseBlockTridiagonal>(c, "thomas_sparse", o, reps));
      if (c.block_size > 0) {
        o.method = gtlu::TridiagonalMethod::cyclic_reduction;
        for (const int t : {1, 2, 4, 8}) {
          o.threads = t;
          res.push_back(run_tri<gtlu::BlockTridiagonal>(
              c, std::format("cyclic_red_T{}", t), o, reps));
        }
      }
    }
    json mj {
        {"name", c.name},
        {"family", c.family},
        {"n", c.pattern.n},
        {"nnz", c.pattern.nnz()},
        {"block_size", c.block_size},
        {"blocks", c.partition.empty() ? 0 : c.partition.size() - 1},
        {"tridiagonal", c.tridiagonal},
        {"results", json::array()},
    };
    for (const auto& r : res) {
      print_row(c, r);
      mj["results"].push_back(to_json(r));
    }
    doc["matrices"].push_back(mj);
    const auto find = [&](std::string_view name) -> const Result*
    {
      for (const auto& r : res) {
        if (r.config == name && r.ok) {
          return &r;
        }
      }
      return nullptr;
    };
    const auto* blk = find("block");
    const std::string bkey = c.block_size > 0
        ? std::format("b={}", c.block_size)
        : std::string("variable");
    for (const auto& [base_name, tag] :
         {std::pair {"scalar_threshold", "thr"},
          std::pair {"scalar_static_bord", "same-order"}})
    {
      const auto* base = find(base_name);
      if (blk == nullptr || base == nullptr) {
        continue;
      }
      const auto add = [&](Ratio& q)
      {
        q.log_refactor += std::log(blk->refactor_s / base->refactor_s);
        q.log_solve += std::log(blk->solve_s / base->solve_s);
        q.log_analyze += std::log(blk->analyze_s / base->analyze_s);
        q.log_bytes += std::log(static_cast<double>(blk->bytes)
                                / static_cast<double>(base->bytes));
        ++q.count;
      };
      add(by_family[std::format("{} vs {}", c.family, tag)]);
      add(by_b[std::format("{} vs {}", bkey, tag)]);
    }
  }
  std::println(
      "\nblock / scalar, geometric means (< 1: block wins); thr = scalar "
      "threshold btf_md, same-order = scalar static on the block order");
  std::println("{:<34} {:>4} {:>9} {:>9} {:>9} {:>9}",
               "group",
               "n",
               "refactor",
               "solve",
               "analyze",
               "memory");
  json summary = json::array();
  for (const auto* tab : {&by_b, &by_family}) {
    for (const auto& [k, q] : *tab) {
      const double cnt = q.count;
      const double rf = std::exp(q.log_refactor / cnt);
      const double sv = std::exp(q.log_solve / cnt);
      const double an = std::exp(q.log_analyze / cnt);
      const double mb = std::exp(q.log_bytes / cnt);
      std::println("{:<34} {:>4} {:>9.3f} {:>9.3f} {:>9.3f} {:>9.3f}",
                   k,
                   q.count,
                   rf,
                   sv,
                   an,
                   mb);
      summary.push_back({{"group", k},
                         {"count", q.count},
                         {"refactor_ratio", rf},
                         {"solve_ratio", sv},
                         {"analyze_ratio", an},
                         {"memory_ratio", mb}});
    }
  }
  doc["summary"] = summary;
  if (!json_out.empty()) {
    std::ofstream(json_out) << doc.dump(2) << '\n';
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
