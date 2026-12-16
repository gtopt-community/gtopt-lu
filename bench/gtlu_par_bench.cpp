// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_par_bench.cpp
 * @brief     Scaling of the parallel factor (Options::max_threads) on
 *            Matrix Market files and generated grids
 *
 *   gtlu_par_bench [--threads 1,2,4,8,16] [--reps 15] [--warmup 2]
 *                  [--min-work W] FILE.mtx|grid:K|ndgrid:K ...
 *
 * Per matrix and per path:
 * - `static`: the static pivot order as given (`Pivoting::static_order`;
 *   skipped when the static factor fails), factor = refactor kernel;
 * - `refactor`: threshold pivoting (`btf_md`), one serial `factor`, then
 *   the timed `refactor`s on the threshold pivots (the SDDP / simplex
 *   and Newton hot loop);
 * - `thr-factor`: the threshold `factor` itself (serial, for scale).
 * Every thread count has its own `Numeric` and `ThreadPool`; the counts
 * are interleaved inside each repetition (A B C A B C ...).  Times are
 * the median and the inter-quartile range of `reps` calls, in
 * microseconds; speedup = t1 / tT, efficiency = speedup / T.  Pin the
 * process to a core set with `taskset`.  Every parallel factor is also
 * checked bit for bit against the serial one.
 *
 * With -DGTLU_BENCH_KLU=ON at configure, KLU (SuiteSparse, BTF + AMD,
 * serial) is timed on the same matrix as a reference.
 *
 * Results are private (bench spec): print, never commit.
 */

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <print>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/executor.hpp>
#include <gtlu/sparse_lu.hpp>

#ifdef GTLU_BENCH_HAS_KLU
#  include <klu.h>
#endif

namespace
{

using Clock = std::chrono::steady_clock;
using gtlu::Index;

struct Mat
{
  std::string name;
  gtlu::Pattern pattern;
  std::vector<double> values;
};

[[nodiscard]] Mat from_triplets(std::string name,
                                Index n,
                                const std::vector<Index>& r,
                                const std::vector<Index>& c,
                                const std::vector<double>& v)
{
  gtlu::RawPatternBuilder pb(n);
  for (std::size_t k = 0; k < r.size(); ++k) {
    pb.add(r[k], c[k]);
  }
  gtlu::IndexVector<Index> slot;
  Mat m;
  m.name = std::move(name);
  m.pattern = pb.finish(slot);
  m.values.assign(static_cast<std::size_t>(m.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < r.size(); ++k) {
    m.values[static_cast<std::size_t>(slot[static_cast<Index>(k)])] += v[k];
  }
  return m;
}

/// Matrix Market coordinate real / integer / pattern, general or
/// symmetric (mirrored).  Square only.
[[nodiscard]] bool read_mtx(const std::string& path, Mat& out)
{
  std::ifstream in(path);
  if (!in) {
    return false;
  }
  std::string line;
  std::getline(in, line);
  const bool symmetric = line.contains("symmetric");
  const bool pattern = line.contains("pattern");
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  std::istringstream hs(line);
  long nr = 0;
  long nc = 0;
  long nz = 0;
  hs >> nr >> nc >> nz;
  if (nr != nc || nr <= 0) {
    return false;
  }
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  r.reserve(static_cast<std::size_t>(nz) * (symmetric ? 2 : 1));
  for (long k = 0; k < nz; ++k) {
    long i = 0;
    long j = 0;
    double x = 1.0;
    in >> i >> j;
    if (!pattern) {
      in >> x;
    }
    r.push_back(static_cast<Index>(i - 1));
    c.push_back(static_cast<Index>(j - 1));
    v.push_back(x);
    if (symmetric && i != j) {
      r.push_back(static_cast<Index>(j - 1));
      c.push_back(static_cast<Index>(i - 1));
      v.push_back(x);
    }
  }
  if (!in) {
    return false;
  }
  out = from_triplets(path, static_cast<Index>(nr), r, c, v);
  return true;
}

/// 5-point upwind convection-diffusion on a k x k grid, natural order.
[[nodiscard]] Mat grid(int k)
{
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  const auto id = [k](int i, int j) { return (i * k) + j; };
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      const int p = id(i, j);
      const auto add = [&](int q, double x)
      {
        r.push_back(p);
        c.push_back(q);
        v.push_back(x);
      };
      add(p, 4.5);
      if (i > 0) {
        add(id(i - 1, j), -1.3);
      }
      if (i + 1 < k) {
        add(id(i + 1, j), -0.7);
      }
      if (j > 0) {
        add(id(i, j - 1), -1.2);
      }
      if (j + 1 < k) {
        add(id(i, j + 1), -0.8);
      }
    }
  }
  return from_triplets(std::format("grid:{}", k), k * k, r, c, v);
}

[[nodiscard]] double median(std::vector<double> x)
{
  std::ranges::sort(x);
  return x.empty() ? 0.0 : x[x.size() / 2];
}

[[nodiscard]] double quantile(std::vector<double> x, double q)
{
  std::ranges::sort(x);
  if (x.empty()) {
    return 0.0;
  }
  const auto at =
      static_cast<std::size_t>(q * static_cast<double>(x.size() - 1));
  return x[at];
}

[[nodiscard]] std::vector<double> perturbed(const std::vector<double>& v,
                                            std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> f(0.99, 1.01);
  auto w = v;
  for (auto& x : w) {
    x *= f(rng);
  }
  return w;
}

struct Args
{
  std::vector<int> threads {1, 2, 4, 8, 16};
  int reps {15};
  int warmup {2};
  double min_work {0.0};
  std::vector<std::string> inputs;
};

[[nodiscard]] bool same_bits(const std::vector<double>& a,
                             const std::vector<double>& b)
{
  return a.size() == b.size()
      && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

/// One path (static / refactor) over every thread count, interleaved.
void bench_path(const Mat& m, const Args& a, bool threshold)
{
  const Index n = m.pattern.n;
  gtlu::Options base {};
  if (threshold) {
    base.pivoting = gtlu::Pivoting::threshold;
    base.ordering = gtlu::Ordering::btf_md;
  }
  struct Run
  {
    int t {1};
    std::shared_ptr<gtlu::Executor> pool;
    std::unique_ptr<gtlu::Numeric> lu;
    std::vector<double> times;
    std::vector<double> x;
  };
  std::vector<Run> runs;
  const auto v1 = perturbed(m.values, 1);
  for (const int t : a.threads) {
    auto o = base;
    o.max_threads = t;
    o.parallel_min_work = a.min_work;
    auto sym = gtlu::analyze(gtlu::Backend::builtin, m.pattern, o);
    if (!sym) {
      std::println("  {}: analyze failed: {}",
                   threshold ? "refactor" : "static",
                   sym.error().message);
      return;
    }
    Run r;
    r.t = t;
    r.pool = std::make_shared<gtlu::ThreadPool>(t);
    r.lu = std::make_unique<gtlu::Numeric>(*sym);
    r.lu->set_executor(r.pool);
    if (auto ok = r.lu->factor(m.values); !ok) {
      std::println("  {}: factor failed ({}): {}",
                   threshold ? "refactor" : "static",
                   static_cast<int>(ok.error().status),
                   ok.error().message);
      return;
    }
    runs.push_back(std::move(r));
  }
  // threshold factor time (serial, for scale)
  std::vector<double> thr;
  for (int rep = 0; rep < a.warmup + a.reps; ++rep) {
    for (auto& r : runs) {
      const auto& v = (rep % 2 == 0) ? v1 : m.values;
      const auto t0 = Clock::now();
      const auto ok = r.lu->refactor(v);
      const double dt =
          std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
      if (!ok) {
        std::println("  refactor failed at T={}", r.t);
        return;
      }
      if (rep >= a.warmup) {
        r.times.push_back(dt);
      }
    }
    if (threshold && rep < a.warmup + std::min(a.reps, 5)) {
      gtlu::Numeric f(runs.front().lu->symbolic());
      const auto t0 = Clock::now();
      if (!f.factor(m.values)) {
        return;
      }
      if (rep >= a.warmup) {
        thr.push_back(
            std::chrono::duration<double, std::micro>(Clock::now() - t0)
                .count());
      }
    }
  }
  // bitwise check + serial solve time
  std::vector<double> solve_us;
  for (auto& r : runs) {
    if (!r.lu->refactor(v1)) {
      return;
    }
    r.x.assign(static_cast<std::size_t>(n), 1.0);
    if (!r.lu->solve(r.x)) {
      return;
    }
  }
  bool same = true;
  for (const auto& r : runs) {
    same = same && same_bits(r.x, runs.front().x);
  }
  {
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    for (int rep = 0; rep < a.reps; ++rep) {
      std::ranges::fill(b, 1.0);
      const auto t0 = Clock::now();
      if (!runs.front().lu->solve(b)) {
        return;
      }
      solve_us.push_back(
          std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
  }
  const auto& st = runs.back().lu->stats();
  std::println(
      "  {:<8} fill {:>9} work {:>10.3e} crit {:>10.3e} par {:>7.1f} "
      "solve {:>8.1f} us{}{}",
      threshold ? "refactor" : "static",
      runs.front().lu->fill_nnz(),
      st.last_parallel_work,
      st.last_parallel_critical,
      st.last_parallel_critical > 0.0
          ? st.last_parallel_work / st.last_parallel_critical
          : 0.0,
      median(solve_us),
      same ? "" : "  BITS DIFFER",
      thr.empty() ? std::string {}
                  : std::format("  thr-factor {:.1f} us", median(thr)));
  const double t1 = median(runs.front().times);
  for (const auto& r : runs) {
    const double med = median(r.times);
    const double sp = med > 0.0 ? t1 / med : 0.0;
    std::println(
        "    T={:<3} {:>10.1f} us  IQR [{:>9.1f}, {:>9.1f}]  "
        "speedup {:>5.2f}  eff {:>5.2f}  ran {:>2}",
        r.t,
        med,
        quantile(r.times, 0.25),
        quantile(r.times, 0.75),
        sp,
        sp / r.t,
        r.lu->stats().last_threads);
  }
}

#ifdef GTLU_BENCH_HAS_KLU
void bench_klu(const Mat& m, const Args& a)
{
  klu_common common;
  klu_defaults(&common);
  const Index n = m.pattern.n;
  auto* ap = const_cast<int*>(m.pattern.col_ptr.data());  // NOLINT
  auto* ai = const_cast<int*>(m.pattern.row_idx.data());  // NOLINT
  klu_symbolic* sym = klu_analyze(n, ap, ai, &common);
  if (sym == nullptr) {
    std::println("  klu: analyze failed");
    return;
  }
  auto v = m.values;
  klu_numeric* num = klu_factor(ap, ai, v.data(), sym, &common);
  if (num == nullptr) {
    std::println("  klu: factor failed");
    klu_free_symbolic(&sym, &common);
    return;
  }
  const auto v1 = perturbed(m.values, 1);
  std::vector<double> tf;
  std::vector<double> tr;
  for (int rep = 0; rep < a.warmup + a.reps; ++rep) {
    auto w = rep % 2 == 0 ? v1 : m.values;
    auto t0 = Clock::now();
    klu_refactor(ap, ai, w.data(), sym, num, &common);
    const double dr =
        std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    if (rep < a.warmup + std::min(a.reps, 5)) {
      t0 = Clock::now();
      klu_numeric* f = klu_factor(ap, ai, w.data(), sym, &common);
      const double df =
          std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
      klu_free_numeric(&f, &common);
      if (rep >= a.warmup) {
        tf.push_back(df);
      }
    }
    if (rep >= a.warmup) {
      tr.push_back(dr);
    }
  }
  std::println(
      "  klu      blocks {:>6} factor {:>10.1f} us  refactor {:>10.1f} "
      "us  fill {}",
      sym->nblocks,
      median(tf),
      median(tr),
      num->lnz + num->unz - n);
  klu_free_numeric(&num, &common);
  klu_free_symbolic(&sym, &common);
}
#endif

int bench_main(int argc, char** argv)
{
  Args a;
  const std::vector<std::string_view> av(argv + 1, argv + argc);
  for (std::size_t i = 0; i < av.size(); ++i) {
    const auto next = [&] { return std::string(av.at(++i)); };
    if (av[i] == "--threads") {
      a.threads.clear();
      std::istringstream s(next());
      std::string tok;
      while (std::getline(s, tok, ',')) {
        a.threads.push_back(std::stoi(tok));
      }
    } else if (av[i] == "--reps") {
      a.reps = std::stoi(next());
    } else if (av[i] == "--warmup") {
      a.warmup = std::stoi(next());
    } else if (av[i] == "--min-work") {
      a.min_work = std::stod(next());
    } else {
      a.inputs.emplace_back(av[i]);
    }
  }
  for (const auto& in : a.inputs) {
    Mat m;
    if (in.starts_with("grid:")) {
      m = grid(std::stoi(in.substr(5)));
    } else if (!read_mtx(in, m)) {
      std::println("{}: unreadable", in);
      continue;
    }
    std::println("{}  n {} nnz {}", m.name, m.pattern.n, m.pattern.nnz());
    (void)std::fflush(stdout);
    bench_path(m, a, /*threshold=*/false);
    bench_path(m, a, /*threshold=*/true);
#ifdef GTLU_BENCH_HAS_KLU
    bench_klu(m, a);
#endif
    (void)std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)  // NOLINT(bugprone-exception-escape): a bench,
                                 // an exception may end it
{
  try {
    return bench_main(argc, argv);
  } catch (const std::exception& e) {
    std::println(stderr, "gtlu_par_bench: {}", e.what());
    return 1;
  }
}
