// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      ref_bench.cpp
 * @brief     gtlu vs KLU vs HiGHS HFactor on the same Matrix Market files:
 *            factor / solve times, componentwise backward error, growth,
 *            fill.  Reference numbers only: KLU and HFactor are linked
 *            into this tool, never into gtlu.
 *
 *   ref_bench [--reps N] [--json OUT] [--list FILE] FILE.mtx...
 *
 * One line per matrix and solver on stdout; --json writes the records
 * (nlohmann_json).  Times are medians over N repetitions (default 5)
 * after one warm-up, in seconds.  The rhs is b = A x, x uniform(-1, 1)
 * with a fixed seed; berr is Oettli–Prager (gtlu::backward_error) of the
 * plain solve (no refinement for any solver).  growth: gtlu
 * max|U|/max|A| (NumericStats::last_growth), KLU 1/rgrowth; HFactor has
 * none.  Built by tools/literature/bench_literature.sh.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <print>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>
#include <suitesparse/klu.h>

#include "util/HFactor.h"

namespace
{

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<double>;

struct Csc
{
  int n {0};
  std::vector<int> col_ptr {};
  std::vector<int> row_idx {};
  Vec values {};
};

bool read_mtx(const fs::path& f, Csc& a)
{
  std::ifstream in(f);
  std::string line;
  if (!std::getline(in, line)) {
    return false;
  }
  std::istringstream h(line);
  std::string ban;
  std::string obj;
  std::string fmt;
  std::string field;
  std::string sym;
  h >> ban >> obj >> fmt >> field >> sym;
  if (fmt != "coordinate") {
    return false;
  }
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  long m = 0;
  long n = 0;
  long nnz = 0;
  std::istringstream sz(line);
  sz >> m >> n >> nnz;
  if (m != n || m <= 0) {
    return false;
  }
  std::vector<std::vector<std::pair<int, double>>> cols(
      static_cast<std::size_t>(n));
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 1.0;
    in >> i >> j;
    if (field != "pattern") {
      in >> v;
    }
    cols[static_cast<std::size_t>(j - 1)].emplace_back(static_cast<int>(i - 1),
                                                       v);
    if (sym != "general" && i != j) {
      cols[static_cast<std::size_t>(i - 1)].emplace_back(
          static_cast<int>(j - 1), sym == "skew-symmetric" ? -v : v);
    }
  }
  a.n = static_cast<int>(n);
  a.col_ptr.assign(1, 0);
  for (auto& c : cols) {
    std::ranges::sort(c);
    int last = -1;
    for (const auto& [r, v] : c) {
      if (r == last) {
        a.values.back() += v;
        continue;
      }
      a.row_idx.push_back(r);
      a.values.push_back(v);
      last = r;
    }
    a.col_ptr.push_back(static_cast<int>(a.row_idx.size()));
  }
  return static_cast<bool>(in);
}

double median(Vec v)
{
  if (v.empty()) {
    return -1.0;
  }
  std::ranges::sort(v);
  return v[v.size() / 2];
}

double secs(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Result
{
  std::string solver;
  bool ok {false};
  double factor_s {-1.0};
  double solve_s {-1.0};
  double berr {-1.0};
  double growth {-1.0};
  double fill {-1.0};
  std::string note {};
};

gtlu::Pattern to_pattern(const Csc& a)
{
  gtlu::Pattern p;
  p.n = a.n;
  for (const int q : a.col_ptr) {
    p.col_ptr.push_back(q);
  }
  for (const int r : a.row_idx) {
    p.row_idx.push_back(r);
  }
  return p;
}

double berr_of(const gtlu::Pattern& p, const Csc& a, const Vec& x, const Vec& b)
{
  return gtlu::backward_error(p, a.values, x, b).value_or(-1.0);
}

Result run_gtlu(const Csc& a, const gtlu::Pattern& p, const Vec& b, int reps)
{
  Result r {.solver = "gtlu"};
  gtlu::Options o;
  o.pivoting = gtlu::Pivoting::threshold;
  o.ordering = gtlu::Ordering::btf_md;
  // option variants without a rebuild: GTLU_REF_SCALING=max,
  // GTLU_REF_PIVOT_MODE=absolute, GTLU_REF_PIVOT_TOL=<double>
  if (const char* v = std::getenv("GTLU_REF_SCALING");
      v != nullptr && std::string_view(v) == "max")
  {
    o.scaling = gtlu::Scaling::max;
  }
  if (const char* v = std::getenv("GTLU_REF_PIVOT_MODE"); v != nullptr) {
    o.pivot_mode = gtlu::parse_pivot_mode(v).value_or(o.pivot_mode);
  }
  if (const char* v = std::getenv("GTLU_REF_PIVOT_TOL"); v != nullptr) {
    o.pivot_tolerance = std::strtod(v, nullptr);
  }
  auto sym = gtlu::analyze(gtlu::Backend::builtin, p, o);
  if (!sym) {
    r.note = sym.error().message;
    return r;
  }
  gtlu::Numeric num(*sym);
  Vec tf;
  Vec ts;
  Vec x;
  for (int k = 0; k <= reps; ++k) {
    auto t0 = Clock::now();
    if (auto ok = num.factor(a.values); !ok) {
      r.note = ok.error().message;
      return r;
    }
    const double f = secs(t0);
    x = b;
    t0 = Clock::now();
    if (!num.solve(std::span<double>(x))) {
      r.note = "solve failed";
      return r;
    }
    const double s = secs(t0);
    if (k > 0) {
      tf.push_back(f);
      ts.push_back(s);
    }
  }
  r.ok = true;
  r.factor_s = median(tf);
  r.solve_s = median(ts);
  r.berr = berr_of(p, a, x, b);
  r.growth = num.stats().last_growth;
  r.fill = static_cast<double>(num.fill_nnz())
      / static_cast<double>(std::max<std::size_t>(a.values.size(), 1));
  return r;
}

Result run_klu(const Csc& a, const gtlu::Pattern& p, const Vec& b, int reps)
{
  Result r {.solver = "klu"};
  klu_common c;
  klu_defaults(&c);
  auto* ap = const_cast<int*>(a.col_ptr.data());  // NOLINT: KLU C API
  auto* ai = const_cast<int*>(a.row_idx.data());  // NOLINT
  auto* ax = const_cast<double*>(a.values.data());  // NOLINT
  klu_symbolic* s = klu_analyze(a.n, ap, ai, &c);
  if (s == nullptr) {
    r.note = "klu_analyze failed";
    return r;
  }
  Vec tf;
  Vec ts;
  Vec x;
  for (int k = 0; k <= reps; ++k) {
    auto t0 = Clock::now();
    klu_numeric* nm = klu_factor(ap, ai, ax, s, &c);
    const double f = secs(t0);
    if (nm == nullptr) {
      r.note = "klu_factor status " + std::to_string(c.status);
      klu_free_symbolic(&s, &c);
      return r;
    }
    x = b;
    t0 = Clock::now();
    klu_solve(s, nm, a.n, 1, x.data(), &c);
    const double sv = secs(t0);
    if (k > 0) {
      tf.push_back(f);
      ts.push_back(sv);
    }
    if (k == reps) {
      if (klu_rgrowth(ap, ai, ax, s, nm, &c) && c.rgrowth > 0.0) {
        r.growth = 1.0 / c.rgrowth;
      }
      // L + U of the diagonal blocks (diagonal once) + the off-diagonal
      // BTF blocks KLU keeps unfactored: the same count as fill_nnz()
      r.fill = static_cast<double>(nm->lnz + nm->unz - a.n + s->nzoff)
          / static_cast<double>(std::max<std::size_t>(a.values.size(), 1));
    }
    klu_free_numeric(&nm, &c);
  }
  klu_free_symbolic(&s, &c);
  r.ok = true;
  r.factor_s = median(tf);
  r.solve_s = median(ts);
  r.berr = berr_of(p, a, x, b);
  return r;
}

Result run_hfactor(const Csc& a, const gtlu::Pattern& p, const Vec& b, int reps)
{
  Result r {.solver = "hfactor"};
  const auto n = static_cast<HighsInt>(a.n);
  std::vector<HighsInt> start(a.col_ptr.begin(), a.col_ptr.end());
  std::vector<HighsInt> index(a.row_idx.begin(), a.row_idx.end());
  Vec tf;
  Vec ts;
  Vec x(static_cast<std::size_t>(a.n));
  for (int k = 0; k <= reps; ++k) {
    std::vector<HighsInt> basic(static_cast<std::size_t>(n));
    for (HighsInt j = 0; j < n; ++j) {
      basic[static_cast<std::size_t>(j)] = j;
    }
    HFactor f;
    f.setup(n, n, start.data(), index.data(), a.values.data(), basic.data());
    auto t0 = Clock::now();
    const HighsInt def = f.build();
    const double tb = secs(t0);
    if (def != 0) {
      r.note = "rank deficiency " + std::to_string(def);
      return r;
    }
    HVector v;
    v.setup(n);
    v.clear();
    for (HighsInt i = 0; i < n; ++i) {
      if (b[static_cast<std::size_t>(i)] != 0.0) {
        v.array[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)];
        v.index[static_cast<std::size_t>(v.count++)] = i;
      }
    }
    t0 = Clock::now();
    f.ftranCall(v, 1.0);
    const double sv = secs(t0);
    if (k > 0) {
      tf.push_back(tb);
      ts.push_back(sv);
    }
    // ftran returns x by basis position; basic may be permuted by build
    std::ranges::fill(x, 0.0);
    for (HighsInt pos = 0; pos < n; ++pos) {
      x[static_cast<std::size_t>(basic[static_cast<std::size_t>(pos)])] =
          v.array[static_cast<std::size_t>(pos)];
    }
  }
  r.ok = true;
  r.factor_s = median(tf);
  r.solve_s = median(ts);
  r.berr = berr_of(p, a, x, b);
  return r;
}

}  // namespace

int main(int argc, char** argv)
{
  int reps = 5;
  std::string json_out;
  std::vector<fs::path> files;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--reps" && i + 1 < argc) {
      reps = std::atoi(argv[++i]);
    } else if (arg == "--json" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (arg == "--list" && i + 1 < argc) {
      std::ifstream lst(argv[++i]);
      for (std::string line; std::getline(lst, line);) {
        if (!line.empty()) {
          files.emplace_back(line);
        }
      }
    } else {
      files.emplace_back(arg);
    }
  }
  nlohmann::json out = nlohmann::json::array();
  for (const auto& f : files) {
    Csc a;
    if (!read_mtx(f, a)) {
      std::println(stderr, "{}: unreadable or not square", f.string());
      continue;
    }
    const auto p = to_pattern(a);
    Vec xt(static_cast<std::size_t>(a.n));
    std::mt19937 rng(7U);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& v : xt) {
      v = u(rng);
    }
    Vec b(xt.size(), 0.0);
    for (int c = 0; c < a.n; ++c) {
      for (int q = a.col_ptr[static_cast<std::size_t>(c)];
           q < a.col_ptr[static_cast<std::size_t>(c) + 1];
           ++q)
      {
        b[static_cast<std::size_t>(a.row_idx[static_cast<std::size_t>(q)])] +=
            a.values[static_cast<std::size_t>(q)]
            * xt[static_cast<std::size_t>(c)];
      }
    }
    for (const auto& r : {run_gtlu(a, p, b, reps),
                          run_klu(a, p, b, reps),
                          run_hfactor(a, p, b, reps)})
    {
      std::println(
          "{} {} n={} nnz={} ok={} factor_s={:.3e} solve_s={:.3e} "
          "berr={:.2e} growth={:.2e} fill={:.2f} {}",
          f.string(),
          r.solver,
          a.n,
          a.values.size(),
          r.ok,
          r.factor_s,
          r.solve_s,
          r.berr,
          r.growth,
          r.fill,
          r.note);
      out.push_back({{"file", f.string()},
                     {"solver", r.solver},
                     {"n", a.n},
                     {"nnz", a.values.size()},
                     {"ok", r.ok},
                     {"factor_s", r.factor_s},
                     {"solve_s", r.solve_s},
                     {"berr", r.berr},
                     {"growth", r.growth},
                     {"fill", r.fill},
                     {"note", r.note}});
    }
  }
  if (!json_out.empty()) {
    std::ofstream(json_out) << out.dump(1) << '\n';
  }
  return 0;
}
