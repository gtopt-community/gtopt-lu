// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_bench_complex.cpp
 * @brief     Speed and stability of the builtin LU on a suite index:
 *            real matrices through `Numeric`, complex ones through
 *            `ComplexNumeric` and through the real 2n x 2n form
 *
 *   gtlu_bench_complex --index INDEX.json [--tier T0|T1|T2] [--reps N]
 *                      [--json OUT] [--filter SUBSTR] [--real-only]
 *
 * Index: the gtlu_bench format (`matrices`: name, path, tier, family,
 * kind, variant, tags, optional `sequence` of later matrices on the same
 * pattern) plus `"scalar": "real" | "complex"` (default real); complex
 * entries are complex Matrix Market files (`complex general` / `complex
 * symmetric`, bench/complex/mm_io.hpp).  Tiers are cumulative.
 *
 * Per matrix and configuration: medians over `reps` (after 2 warm-ups)
 * of analyze, factor (fresh Numeric), refactor, solve, solve_transpose
 * and, complex, solve_conjugate_transpose, each also in user-space
 * instructions (perf_event_open, when the kernel allows it); fill
 * nnz(L + U) / nnz(A); bytes of Numeric + Symbolic; the stability set of
 * the benchmark spec: omega0 (Oettli–Prager backward error of the plain
 * solve), omega_ref and refine steps (refine_max_iter 3), fwd_err for
 * x_true = ones and a fixed random x, condest, growth, pivot ratio, and
 * the PASS / WARN / FAIL class (c·eps floor, c = 1e3).  A sequence is
 * refactored in order (a failed refactor re-factors): its total time.
 *
 * Built against a gtopt-lu without <gtlu/sparse_lu_complex.hpp> (an
 * older tree: the A/B baseline of the real path) it runs the real
 * matrices only.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __linux__
#  include <linux/perf_event.h>
#  include <sys/ioctl.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#if __has_include(<gtlu/sparse_lu_complex.hpp>)
#  include <gtlu/sparse_lu_complex.hpp>
#  define GTLU_BENCH_HAS_COMPLEX 1
#else
#  define GTLU_BENCH_HAS_COMPLEX 0
#endif

#include "mm_io.hpp"

namespace
{

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using gtlu::Index;
using Complex = std::complex<double>;
constexpr double k_eps = std::numeric_limits<double>::epsilon();

// --------------------------------------------------------------------
// instruction counter (user space, this thread)
// --------------------------------------------------------------------
class Counter
{
public:
  Counter()
  {
#ifdef __linux__
    perf_event_attr attr {};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    m_fd_ = static_cast<int>(
        syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));  // NOLINT
#endif
  }
  Counter(const Counter&) = delete;
  Counter& operator=(const Counter&) = delete;
  Counter(Counter&&) = delete;
  Counter& operator=(Counter&&) = delete;
  ~Counter()
  {
#ifdef __linux__
    if (m_fd_ >= 0) {
      close(m_fd_);
    }
#endif
  }
  [[nodiscard]] bool ok() const noexcept { return m_fd_ >= 0; }
  void start() const noexcept
  {
#ifdef __linux__
    if (m_fd_ >= 0) {
      ioctl(m_fd_, PERF_EVENT_IOC_RESET, 0);  // NOLINT
      ioctl(m_fd_, PERF_EVENT_IOC_ENABLE, 0);  // NOLINT
    }
#endif
  }
  [[nodiscard]] double stop() const noexcept
  {
#ifdef __linux__
    if (m_fd_ >= 0) {
      ioctl(m_fd_, PERF_EVENT_IOC_DISABLE, 0);  // NOLINT
      std::uint64_t v = 0;
      if (read(m_fd_, &v, sizeof(v)) == sizeof(v)) {
        return static_cast<double>(v);
      }
    }
#endif
    return -1.0;
  }

private:
  int m_fd_ {-1};
};

Counter& counter()
{
  static Counter c;
  return c;
}

/// A measured operation: median seconds and instructions over the reps.
struct Measure
{
  std::vector<double> sec {}, ins {};
  void add(double s, double i)
  {
    sec.push_back(s);
    ins.push_back(i);
  }
  [[nodiscard]] static double median(std::vector<double> v)
  {
    if (v.empty()) {
      return -1.0;
    }
    std::ranges::sort(v);
    const auto h = v.size() / 2;
    return v.size() % 2 == 1 ? v[h] : 0.5 * (v[h - 1] + v[h]);
  }
  [[nodiscard]] nlohmann::json json() const
  {
    auto q = sec;
    std::ranges::sort(q);
    const double iqr =
        q.size() >= 4 ? q[(3 * q.size()) / 4] - q[q.size() / 4] : 0.0;
    return {{"median_s", median(sec)},
            {"iqr_s", iqr},
            {"median_instructions", median(ins)}};
  }
};

/// Time and count `f` (one call).
template<class F>
void timed(Measure& m, F&& f)
{
  const auto t0 = Clock::now();
  counter().start();
  std::invoke(std::forward<F>(f));
  const double ins = counter().stop();
  m.add(std::chrono::duration<double>(Clock::now() - t0).count(), ins);
}

// --------------------------------------------------------------------
// the suite
// --------------------------------------------------------------------
struct Case
{
  std::string name, tier, family, kind, scalar {"real"};
  gtlu::Pattern pattern {};
  std::vector<double> real {};
  std::vector<Complex> cplx {};
  /// the later matrices of a sequence (values on `pattern`)
  std::vector<std::vector<double>> seq_real {};
  std::vector<std::vector<Complex>> seq_cplx {};
};

int tier_rank(const std::string& t)
{
  if (t == "T0") {
    return 0;
  }
  return t == "T1" ? 1 : 2;
}

fs::path expand(const fs::path& base, const std::string& path)
{
  std::string out;
  for (std::size_t i = 0; i < path.size();) {
    if (path.compare(i, 2, "${") == 0) {
      const auto end = path.find('}', i);
      const auto var = path.substr(i + 2, end - i - 2);
      const char* v =
          std::getenv(var.c_str());  // NOLINT(concurrency-mt-unsafe)
      if (v == nullptr) {
        return {};
      }
      out += v;
      i = end + 1;
    } else {
      out += path[i++];
    }
  }
  const fs::path p(out);
  return p.is_absolute() ? p : base / p;
}

std::optional<Case> load(const nlohmann::json& e,
                         const fs::path& base,
                         std::vector<std::string>& skipped)
{
  Case c;
  c.name = e.at("name").get<std::string>();
  c.tier = e.value("tier", std::string("T1"));
  c.family = e.value("family", std::string());
  c.kind = e.value("kind", std::string());
  c.scalar = e.value("scalar", std::string("real"));
  if (!e.contains("path")) {
    skipped.push_back(c.name
                      + ": no path (generated entries are gtlu_bench's)");
    return std::nullopt;
  }
  const auto read_one =
      [&](const std::string& rel) -> std::optional<gtlu_mm::Matrix>
  {
    const auto p = expand(base, rel);
    std::string why;
    auto m = p.empty() ? std::nullopt : gtlu_mm::read(p.string(), &why);
    if (!m) {
      skipped.push_back(c.name + ": " + (p.empty() ? "unset variable" : why));
    }
    return m;
  };
  auto m = read_one(e.at("path").get<std::string>());
  if (!m || m->rows != m->cols) {
    return std::nullopt;
  }
  if (c.scalar == "complex") {
    auto [p, v] = gtlu_mm::to_csc<Complex>(*m);
    c.pattern = std::move(p);
    c.cplx = std::move(v);
  } else {
    auto [p, v] = gtlu_mm::to_csc<double>(*m);
    c.pattern = std::move(p);
    c.real = std::move(v);
  }
  for (const auto& s : e.value("sequence", nlohmann::json::array())) {
    const auto rel =
        s.is_string() ? s.get<std::string>() : s.at("path").get<std::string>();
    auto ms = read_one(rel);
    if (!ms) {
      return std::nullopt;
    }
    if (c.scalar == "complex") {
      auto [p, v] = gtlu_mm::to_csc<Complex>(*ms);
      if (!(p == c.pattern)) {
        skipped.push_back(c.name + ": sequence pattern differs (" + rel + ")");
        return std::nullopt;
      }
      c.seq_cplx.push_back(std::move(v));
    } else {
      auto [p, v] = gtlu_mm::to_csc<double>(*ms);
      if (!(p == c.pattern)) {
        skipped.push_back(c.name + ": sequence pattern differs (" + rel + ")");
        return std::nullopt;
      }
      c.seq_real.push_back(std::move(v));
    }
  }
  return c;
}

// --------------------------------------------------------------------
// one configuration of one matrix
// --------------------------------------------------------------------
struct Config
{
  std::string name;
  gtlu::Options opts;
};

std::vector<Config> real_configs()
{
  return {
      {.name = "static", .opts = gtlu::Options {}},
      {.name = "static_fallback",
       .opts = gtlu::Options {.threshold_fallback = true}},
      {.name = "threshold_btf_md",
       .opts = gtlu::Options {.pivoting = gtlu::Pivoting::threshold}},
  };
}

std::string_view classify(
    bool ok, double omega_ref, double fwd, double kappa, bool perturbed)
{
  if (!ok || !std::isfinite(omega_ref) || omega_ref > 1e-8) {
    return "FAIL";
  }
  const double floor = 1e3 * k_eps;
  const double fwd_bound = std::min(1.0, floor * std::max(kappa, 1.0));
  if (perturbed || omega_ref > floor || fwd > fwd_bound) {
    return "WARN";
  }
  return "PASS";
}

/// The scalar-generic runner: Num is gtlu::Numeric or ComplexNumeric
/// (T its scalar); `values` / `seq` on `pattern`.
template<class Num, class T>
nlohmann::json run(const gtlu::Pattern& pattern,
                   std::span<const T> values,
                   const std::vector<std::vector<T>>& seq,
                   const Config& cfg,
                   int reps,
                   [[maybe_unused]] bool three_solves)
{
  nlohmann::json out;
  out["config"] = cfg.name;
  const auto n = static_cast<std::size_t>(pattern.n);
  Measure m_an;
  Measure m_fa;
  Measure m_re;
  Measure m_so;
  Measure m_st;
  Measure m_sh;  // NOLINT(misc-const-correctness): set in the complex instance
  gtlu::SymbolicPtr sym;
  for (int r = 0; r < reps + 2; ++r) {
    Measure scratch;
    auto& m = r < 2 ? scratch : m_an;
    timed(m,
          [&]
          {
            auto s = gtlu::analyze(gtlu::Backend::builtin, pattern, cfg.opts);
            sym = s ? *s : nullptr;
          });
    if (!sym) {
      out["status"] = "analyze_failed";
      return out;
    }
  }
  bool ok = true;
  std::string fail;
  for (int r = 0; r < reps + 2 && ok; ++r) {
    Measure scratch;
    auto& m = r < 2 ? scratch : m_fa;
    Num lu(sym);
    gtlu::Expected<> st;
    timed(m, [&] { st = lu.factor(values); });
    if (!st) {
      ok = false;
      fail = st.error().message;
    }
  }
  out["status"] = ok ? "ok" : "factor_failed";
  if (!ok) {
    out["error"] = fail;
    return out;
  }
  Num lu(sym);
  (void)lu.factor(values);
  std::vector<T> b(n, T {1.0});
  for (int r = 0; r < reps + 2; ++r) {
    Measure scratch;
    gtlu::Expected<> st;
    timed(r < 2 ? scratch : m_re, [&] { st = lu.refactor(values); });
    auto x = b;
    timed(r < 2 ? scratch : m_so, [&] { (void)lu.solve(x); });
    x = b;
    timed(r < 2 ? scratch : m_st, [&] { (void)lu.solve_transpose(x); });
#if GTLU_BENCH_HAS_COMPLEX
    if constexpr (std::is_same_v<T, Complex>) {
      if (three_solves) {
        x = b;
        timed(r < 2 ? scratch : m_sh,
              [&] { (void)lu.solve_conjugate_transpose(x); });
      }
    }
#endif
  }
  out["analyze"] = m_an.json();
  out["factor"] = m_fa.json();
  out["refactor"] = m_re.json();
  out["solve"] = m_so.json();
  out["solve_transpose"] = m_st.json();
  if (!m_sh.sec.empty()) {
    out["solve_conjugate_transpose"] = m_sh.json();
  }
  out["fill_ratio"] = static_cast<double>(lu.fill_nnz())
      / std::max<double>(1.0, static_cast<double>(pattern.nnz()));
  out["fill_nnz"] = lu.fill_nnz();
  out["numeric_bytes"] = lu.memory_bytes();
  out["symbolic_bytes"] = sym->memory_bytes();
  const auto& stt = lu.stats();
  out["growth"] = stt.last_growth;
  out["pivot_ratio"] = stt.last_pivot_ratio;
  out["perturbations"] = stt.last_perturbations;
  out["block_pivots"] = stt.last_block_pivots;
  out["threshold_fallback"] = stt.last_threshold_fallback;
  // stability: x_true = ones and a fixed random x, b = A x_true
  double kappa = -1.0;
  if (auto k = lu.condest(values); k) {
    kappa = *k;
  }
  out["kappa_est"] = kappa;
  auto opts_ref = cfg.opts;
  opts_ref.refine_max_iter = 3;
  auto sym_ref = gtlu::analyze(gtlu::Backend::builtin, pattern, opts_ref);
  Num lu_ref(sym_ref ? *sym_ref : sym);
  const bool ref_ok = sym_ref && lu_ref.factor(values);
  std::mt19937_64 rng(7);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  nlohmann::json stab = nlohmann::json::array();
  for (const char* rhs : {"ones", "random"}) {
    std::vector<T> xt(n, T {1.0});
    if (std::string(rhs) == "random") {
      for (auto& v : xt) {
        if constexpr (std::is_same_v<T, double>) {
          v = u(rng);
        } else {
          const double re = u(rng);
          v = T {re, u(rng)};
        }
      }
    }
    std::vector<T> bb(n);
    gtlu::multiply(pattern, values, xt, bb);
    auto x = bb;
    const bool solved = static_cast<bool>(lu.solve(x));
    const double omega0 =
        gtlu::backward_error(pattern, values, x, bb)
            .value_or(std::numeric_limits<double>::infinity());
    auto xr = bb;
    double omega_ref = omega0;
    int steps = 0;
    if (ref_ok && lu_ref.solve(values, xr)) {
      omega_ref = gtlu::backward_error(pattern, values, xr, bb)
                      .value_or(std::numeric_limits<double>::infinity());
      steps = lu_ref.stats().last_refine_steps;
    } else {
      xr = x;
    }
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      num = std::max(num, std::abs(xr[i] - xt[i]));
      den = std::max(den, std::abs(xt[i]));
    }
    const double fwd = num / std::max(den, 1e-300);
    stab.push_back(
        {{"rhs", rhs},
         {"omega0", omega0},
         {"omega_ref", omega_ref},
         {"refine_steps", steps},
         {"fwd_err", fwd},
         {"class",
          classify(
              solved, omega_ref, fwd, kappa, stt.last_perturbations > 0)}});
  }
  out["stability"] = stab;
  // the sequence: refactor along it (re-factor on failure)
  if (!seq.empty()) {
    Measure m_seq;
    int refactor_failures = 0;
    for (int r = 0; r < std::max(1, reps / 4) + 1; ++r) {
      Num ls(sym);
      (void)ls.factor(values);
      Measure scratch;
      int fails = 0;
      timed(r == 0 ? scratch : m_seq,
            [&]
            {
              for (const auto& v : seq) {
                if (!ls.refactor(v)) {
                  ++fails;
                  (void)ls.factor(v);
                }
                auto x = b;
                (void)ls.solve(x);
              }
            });
      refactor_failures = fails;
    }
    out["sequence_length"] = seq.size();
    out["sequence_total"] = m_seq.json();
    out["sequence_refactor_failures"] = refactor_failures;
  }
  return out;
}

#if GTLU_BENCH_HAS_COMPLEX
/// The interleaved real 2n x 2n form of a complex matrix (a_ij = α + jβ
/// -> [[α, −β], [β, α]] at rows / columns 2i, 2i+1).
std::pair<gtlu::Pattern, std::vector<double>> real2n(const gtlu::Pattern& p,
                                                     std::span<const Complex> v)
{
  gtlu::RawPatternBuilder pb(2 * p.n);
  std::vector<double> vals;
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      const auto& a = v[static_cast<std::size_t>(q)];
      pb.add(2 * i, 2 * j);
      vals.push_back(a.real());
      pb.add((2 * i) + 1, 2 * j);
      vals.push_back(a.imag());
      pb.add(2 * i, (2 * j) + 1);
      vals.push_back(-a.imag());
      pb.add((2 * i) + 1, (2 * j) + 1);
      vals.push_back(a.real());
    }
  }
  gtlu::IndexVector<Index> slot;
  auto pat = pb.finish(slot);
  std::vector<double> out(static_cast<std::size_t>(pat.nnz()), 0.0);
  for (std::size_t k = 0; k < vals.size(); ++k) {
    out[static_cast<std::size_t>(slot[static_cast<Index>(k)])] += vals[k];
  }
  return {std::move(pat), std::move(out)};
}

std::vector<Config> complex_configs()
{
  return {
      {.name = "static", .opts = gtlu::Options {}},
      {.name = "static_fallback",
       .opts = gtlu::Options {.threshold_fallback = true}},
      {.name = "threshold_btf_md",
       .opts = gtlu::Options {.pivoting = gtlu::Pivoting::threshold}},
  };
}

std::vector<Config> real2n_configs(Index n)
{
  std::vector<Index> pairs;
  pairs.reserve(static_cast<std::size_t>(n));
  for (Index k = 0; k < n; ++k) {
    pairs.push_back(2 * k);
  }
  return {
      {.name = "r2n_static_blocks",
       .opts = gtlu::Options {.block_pivot_starts = pairs}},
      {.name = "r2n_threshold_btf_md",
       .opts = gtlu::Options {.pivoting = gtlu::Pivoting::threshold}},
  };
}
#endif

void usage()
{
  std::println(stderr,
               "gtlu_bench_complex --index INDEX.json [--tier T0|T1|T2] "
               "[--reps N] [--json OUT] [--filter SUBSTR] [--real-only]");
}

}  // namespace

int main(int argc, char** argv)  // NOLINT(bugprone-exception-escape)
{
  try {
    std::string index;
    std::string tier = "T1";
    std::string json_out;
    std::string filter;
    int reps = 10;
    bool real_only = false;
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    for (std::size_t i = 1; i < args.size(); ++i) {
      const std::string a = args[i];
      const auto next = [&] -> std::string
      {
        if (i + 1 >= args.size()) {
          usage();
          std::exit(2);  // NOLINT(concurrency-mt-unsafe)
        }
        return args[++i];
      };
      if (a == "--index") {
        index = next();
      } else if (a == "--tier") {
        tier = next();
      } else if (a == "--reps") {
        reps = std::max(1, std::stoi(next()));
      } else if (a == "--json") {
        json_out = next();
      } else if (a == "--filter") {
        filter = next();
      } else if (a == "--real-only") {
        real_only = true;
      } else {
        usage();
        return 2;
      }
    }
    if (index.empty()) {
      usage();
      return 2;
    }
    std::ifstream in(index);
    const auto doc = nlohmann::json::parse(in);
    const fs::path base = fs::path(index).parent_path();
    std::vector<std::string> skipped;
    nlohmann::json results = nlohmann::json::array();
    std::println("# gtlu_bench_complex: gtopt-lu {}, complex {}, counter {}",
                 gtlu::version(),
                 GTLU_BENCH_HAS_COMPLEX ? "yes" : "no",
                 counter().ok() ? "instructions" : "off");
    std::println("{:<44} {:<22} {:>7} {:>9} {:>11} {:>11} {:>11} {:>9} {:>9}",
                 "matrix",
                 "config",
                 "n",
                 "fill",
                 "factor_us",
                 "refact_us",
                 "solve_us",
                 "omega0",
                 "class");
    for (const auto& e : doc.at("matrices")) {
      const auto t = e.value("tier", std::string("T1"));
      const auto name = e.at("name").get<std::string>();
      if (tier_rank(t) > tier_rank(tier)
          || (!filter.empty() && !name.contains(filter)))
      {
        continue;
      }
      const bool is_complex =
          e.value("scalar", std::string("real")) == "complex";
      if (is_complex && (real_only || !GTLU_BENCH_HAS_COMPLEX)) {
        skipped.push_back(name + ": complex (real-only run)");
        continue;
      }
      auto c = load(e, base, skipped);
      if (!c) {
        continue;
      }
      nlohmann::json rec {{"name", c->name},
                          {"tier", c->tier},
                          {"family", c->family},
                          {"kind", c->kind},
                          {"scalar", c->scalar},
                          {"n", c->pattern.n},
                          {"nnz", c->pattern.nnz()}};
      nlohmann::json runs = nlohmann::json::array();
      const auto show = [&](const nlohmann::json& r)
      {
        const auto get = [&](const char* k)
        { return r.contains(k) ? r[k]["median_s"].get<double>() * 1e6 : -1.0; };
        std::string cls = r.value("status", std::string("?"));
        double omega0 = -1.0;
        if (r.contains("stability")) {
          cls = r["stability"][1]["class"].get<std::string>();
          omega0 = r["stability"][1]["omega0"].get<double>();
        }
        std::println(
            "{:<44} {:<22} {:>7} {:>9.3f} {:>11.1f} {:>11.1f} {:>11.1f} "
            "{:>9.1e} {:>9}",
            c->name.substr(0, 44),
            r["config"].get<std::string>(),
            r.value("n", c->pattern.n),
            r.value("fill_ratio", -1.0),
            get("factor"),
            get("refactor"),
            get("solve"),
            omega0,
            cls);
      };
      if (!is_complex) {
        for (const auto& cfg : real_configs()) {
          auto r = run<gtlu::Numeric, double>(c->pattern,
                                              c->real,
                                              c->seq_real,
                                              cfg,
                                              reps,
                                              /*three_solves=*/false);
          show(r);
          runs.push_back(std::move(r));
        }
      }
#if GTLU_BENCH_HAS_COMPLEX
      if (is_complex) {
        for (const auto& cfg : complex_configs()) {
          auto r = run<gtlu::ComplexNumeric, Complex>(c->pattern,
                                                      c->cplx,
                                                      c->seq_cplx,
                                                      cfg,
                                                      reps,
                                                      /*three_solves=*/true);
          show(r);
          runs.push_back(std::move(r));
        }
        auto [p2, v2] = real2n(c->pattern, c->cplx);
        std::vector<std::vector<double>> seq2;
        for (const auto& s : c->seq_cplx) {
          seq2.push_back(real2n(c->pattern, s).second);
        }
        for (const auto& cfg : real2n_configs(c->pattern.n)) {
          auto r = run<gtlu::Numeric, double>(
              p2, v2, seq2, cfg, reps, /*three_solves=*/false);
          r["n"] = p2.n;
          show(r);
          runs.push_back(std::move(r));
        }
      }
#endif
      rec["runs"] = std::move(runs);
      results.push_back(std::move(rec));
    }
    for (const auto& s : skipped) {
      std::println("# skipped: {}", s);
    }
    if (!json_out.empty()) {
      std::ofstream out(json_out);
      out << nlohmann::json {{"version", 1},
                             {"gtlu_version", std::string(gtlu::version())},
                             {"complex", GTLU_BENCH_HAS_COMPLEX == 1},
                             {"reps", reps},
                             {"tier", tier},
                             {"instructions", counter().ok()},
                             {"results", results},
                             {"skipped", skipped}}
                 .dump(1);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::println(stderr, "gtlu_bench_complex: {}", ex.what());
    return 1;
  }
}
