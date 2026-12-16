// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      bench_metrics.cpp
 * @brief     gtlu_bench speed and stability metrics (docs/benchmarks.md)
 */

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <utility>

#include "bench_metrics.hpp"

#include "support/lsq.hpp"
#include "support/perturb.hpp"
#include "support/singular.hpp"

#ifdef __linux__
#  include <linux/perf_event.h>
#  include <sys/ioctl.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

namespace gtlu_bench
{

namespace
{

using Clock = std::chrono::steady_clock;
using nlohmann::json;

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---- hardware counters (perf_event_open; absent: null in the JSON) ----

/// Instructions and cycles of the calling thread, user space only.
class PerfCounters
{
public:
  struct Sample
  {
    double instructions {0};
    double cycles {0};
  };

  PerfCounters()
#ifdef __linux__
      : m_instr_(open(PERF_COUNT_HW_INSTRUCTIONS, -1))
#endif
  {
#ifdef __linux__
    if (m_instr_ >= 0) {
      m_cycles_ = open(PERF_COUNT_HW_CPU_CYCLES, m_instr_);
      if (m_cycles_ < 0) {
        ::close(m_instr_);
        m_instr_ = -1;
      }
    }
#endif
  }
  PerfCounters(const PerfCounters&) = delete;
  PerfCounters& operator=(const PerfCounters&) = delete;
  PerfCounters(PerfCounters&&) = delete;
  PerfCounters& operator=(PerfCounters&&) = delete;
  ~PerfCounters()
  {
#ifdef __linux__
    if (m_instr_ >= 0) {
      ::close(m_cycles_);
      ::close(m_instr_);
    }
#endif
  }

  [[nodiscard]] bool ok() const noexcept { return m_instr_ >= 0; }

  void start() const noexcept
  {
#ifdef __linux__
    if (ok()) {
      // NOLINTBEGIN(cppcoreguidelines-pro-type-vararg): the perf_event ABI
      ::ioctl(m_instr_, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
      ::ioctl(m_instr_, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
      // NOLINTEND(cppcoreguidelines-pro-type-vararg)
    }
#endif
  }

  [[nodiscard]] Sample stop() const noexcept
  {
    Sample s;
#ifdef __linux__
    if (ok()) {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): perf_event ABI
      ::ioctl(m_instr_, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
      struct
      {
        std::uint64_t nr;
        std::uint64_t values[2];  // NOLINT(modernize-avoid-c-arrays)
      } buf {};
      if (::read(m_instr_, &buf, sizeof(buf)) == sizeof(buf) && buf.nr == 2) {
        s.instructions = static_cast<double>(buf.values[0]);
        s.cycles = static_cast<double>(buf.values[1]);
      }
    }
#endif
    return s;
  }

private:
#ifdef __linux__
  static int open(std::uint64_t config, int group) noexcept
  {
    perf_event_attr attr {};
    attr.size = sizeof(attr);
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = config;
    attr.disabled = group < 0 ? 1 : 0;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_GROUP;
    // no glibc wrapper for perf_event_open
    // NOLINTBEGIN(cppcoreguidelines-pro-type-vararg)
    return static_cast<int>(
        ::syscall(SYS_perf_event_open, &attr, 0, -1, group, 0));
    // NOLINTEND(cppcoreguidelines-pro-type-vararg)
  }
#endif
  int m_instr_ {-1};
  int m_cycles_ {-1};
};

// ---- order statistics ----

[[nodiscard]] double quantile(std::vector<double> v, double q)
{
  if (v.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::ranges::sort(v);
  const double pos = q * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + ((pos - static_cast<double>(lo)) * (v[hi] - v[lo]));
}

/// {median, iqr, samples}; null when nothing was measured.
[[nodiscard]] json summary(const std::vector<double>& v)
{
  if (v.empty()) {
    return nullptr;
  }
  return json {
      {"median", quantile(v, 0.5)},
      {"iqr", quantile(v, 0.75) - quantile(v, 0.25)},
      {"samples", v},
  };
}

/// Time and (when available) instructions / cycles of one call.
struct Probe
{
  std::vector<double> seconds, instructions, cycles;

  template<class F>
  bool measure(PerfCounters& pc, F&& f)
  {
    pc.start();
    const auto t0 = Clock::now();
    const bool ok = std::forward<F>(f)();
    const double s = seconds_since(t0);
    const auto c = pc.stop();
    if (ok) {
      seconds.push_back(s);
      if (pc.ok()) {
        instructions.push_back(c.instructions);
        cycles.push_back(c.cycles);
      }
    }
    return ok;
  }

  [[nodiscard]] json to_json() const
  {
    return json {
        {"seconds", summary(seconds)},
        {"instructions", summary(instructions)},
        {"cycles", summary(cycles)},
    };
  }
};

[[nodiscard]] bool has_transpose(gtlu::Backend b)
{
  return b != gtlu::Backend::eigen;  // documented: no transposed solve
}

void fill_rhs(std::vector<double>& b, int rep)
{
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = std::sin(static_cast<double>(i) + rep);
  }
}

}  // namespace

// ---- speed ----

json speed(const Matrix& m, gtlu::Backend backend, const SpeedConfig& cfg)
{
  gtlu::Options opts;
  opts.refine_max_iter = 3;  // refined_solve_s; the factor is unaffected
  PerfCounters pc;
  Probe analyze_p;
  Probe factor_p;
  Probe refactor_p;
  Probe solve_p;
  Probe solve_t_p;
  Probe refined_p;
  std::vector<double> seq_total;
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> v0;
  std::vector<double> v;
  std::vector<double> b(n);
  std::vector<double> x(n);
  assemble(m, m.entries, 1.0, v0);
  std::uint64_t allocs = 0;
  std::string error;
  std::size_t fill = 0;
  std::size_t memory = 0;

  const int total = cfg.warmup + cfg.reps;
  for (int rep = 0; rep < total && error.empty(); ++rep) {
    const bool record = rep >= cfg.warmup;
    Probe scratch;
    auto& ap = record ? analyze_p : scratch;
    std::optional<gtlu::Expected<gtlu::SymbolicPtr>> sym;
    ap.measure(pc,
               [&]
               {
                 sym = gtlu::analyze(backend, m.pattern, opts);
                 return sym->has_value();
               });
    if (!sym->has_value()) {
      error = "analyze: " + sym->error().message;
      break;
    }
    gtlu::Numeric num(sym->value());
    auto& fp = record ? factor_p : scratch;
    if (!fp.measure(pc, [&] { return num.factor(v0).has_value(); })) {
      error = "factor failed";
      break;
    }
    fill = num.fill_nnz();
    memory = sym->value()->memory_bytes() + num.memory_bytes();
    assemble(m, m.entries, 1.0 + (1e-3 * (rep + 1)), v);
    fill_rhs(b, rep);
    // the first refined solve allocates its workspace (documented): once
    // before the counted section
    x = b;
    [[maybe_unused]] const auto warm = num.solve(v0, x);
    const auto a0 = allocation_count();
    auto& rp = record ? refactor_p : scratch;
    if (!rp.measure(pc, [&] { return num.refactor(v).has_value(); })) {
      error = "refactor failed";
      break;
    }
    x = b;
    auto& sp = record ? solve_p : scratch;
    sp.measure(pc, [&] { return num.solve(x).has_value(); });
    if (has_transpose(backend)) {
      x = b;
      auto& tp = record ? solve_t_p : scratch;
      tp.measure(pc, [&] { return num.solve_transpose(x).has_value(); });
    }
    x = b;
    auto& fpr = record ? refined_p : scratch;
    fpr.measure(pc, [&] { return num.solve(v, x).has_value(); });
    if (record) {
      allocs += allocation_count() - a0;
    }
    if (record && !m.sequence.empty()) {
      const auto t0 = Clock::now();
      bool ok = true;
      for (const auto& next : m.sequence) {
        std::vector<double> nv;
        assemble(next, next.entries, 1.0, nv);
        if (next.pattern == m.pattern) {
          ok = ok && num.refactor(nv).has_value();
        } else {
          auto s2 = gtlu::analyze(backend, next.pattern, opts);
          ok = ok && s2.has_value();
          if (ok) {
            gtlu::Numeric n2(s2.value());
            ok = n2.factor(nv).has_value();
          }
        }
      }
      if (ok) {
        seq_total.push_back(seconds_since(t0));
      }
    }
  }

  json out {
      {"backend", std::string(gtlu::backend_name(backend))},
      {"error", error.empty() ? json(nullptr) : json(error)},
      {"counters", pc.ok()},
      {"analyze", analyze_p.to_json()},
      {"factor", factor_p.to_json()},
      {"refactor", refactor_p.to_json()},
      {"solve", solve_p.to_json()},
      {"solve_transpose", solve_t_p.to_json()},
      {"refined_solve", refined_p.to_json()},
      {"seq_total_s", summary(seq_total)},
      {"fill_ratio",
       m.pattern.nnz() > 0
           ? static_cast<double>(fill) / static_cast<double>(m.pattern.nnz())
           : 0.0},
      {"memory_bytes", memory},
      {"allocations_after_first_factor", allocs},
  };

  if (!cfg.threads.empty() && error.empty()) {
    auto sym = gtlu::analyze(backend, m.pattern, opts);
    json scaling = json::array();
    double base = 0.0;
    for (const int t : cfg.threads) {
      std::barrier start(t + 1);
      std::atomic<int> failures {0};
      std::vector<std::jthread> pool;
      pool.reserve(static_cast<std::size_t>(t));
      for (int i = 0; i < t; ++i) {
        pool.emplace_back(
            [&, i]
            {
              gtlu::Numeric num(sym.value());
              std::vector<double> vv;
              std::vector<double> bb(n);
              assemble(m, m.entries, 1.0, vv);
              if (!num.factor(vv)) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
              start.arrive_and_wait();
              for (int k = 0; k < cfg.thread_iters; ++k) {
                assemble(m, m.entries, 1.0 + (1e-3 * (i + k)), vv);
                fill_rhs(bb, k);
                if (!num.refactor(vv) || !num.solve(bb)) {
                  failures.fetch_add(1, std::memory_order_relaxed);
                }
              }
            });
      }
      start.arrive_and_wait();
      const auto t0 = Clock::now();
      pool.clear();
      const double s = seconds_since(t0);
      const double thr = static_cast<double>(t) * cfg.thread_iters / s;
      if (t == cfg.threads.front()) {
        base = thr / t;
      }
      scaling.push_back({
          {"threads", t},
          {"throughput_per_s", thr},
          {"efficiency", base > 0.0 ? thr / (base * t) : 0.0},
          {"failures", failures.load()},
      });
    }
    out["threads"] = scaling;
  }
  return out;
}

// ---- stability ----

namespace
{

struct OptionSet
{
  std::string name;
  gtlu::Options opts;
};

[[nodiscard]] std::vector<OptionSet> option_sets(const Matrix& m,
                                                 gtlu::Backend backend)
{
  gtlu::Options base;
  base.refine_max_iter = 3;
  if (backend != gtlu::Backend::builtin) {
    return {{.name = "default", .opts = base}};
  }
  std::vector<OptionSet> out;
  out.push_back({.name = "default", .opts = base});
  auto o = base;
  o.pivoting = gtlu::Pivoting::threshold;
  out.push_back({.name = "threshold", .opts = o});
  o = base;
  o.threshold_fallback = true;
  out.push_back({.name = "static_fallback", .opts = o});
  o = base;
  o.scaling = gtlu::Scaling::max;
  out.push_back({.name = "scaling_max", .opts = o});
  o = base;
  o.pivot_perturbation = true;
  out.push_back({.name = "perturbation", .opts = o});
  if (!m.block_pivot_starts.empty()) {
    o = std::move(base);
    o.block_pivot_starts = m.block_pivot_starts;
    out.push_back({.name = "block_pivots", .opts = o});
  }
  if (!m.only_sets.empty()) {
    // a case that needs pivoting (an augmented system): its sets only
    std::erase_if(out,
                  [&](const OptionSet& s)
                  { return !std::ranges::contains(m.only_sets, s.name); });
  }
  return out;
}

[[nodiscard]] bool finite(double v)
{
  return std::isfinite(v);
}

[[nodiscard]] int rank(const std::string& v)
{
  if (v == "PASS") {
    return 0;
  }
  return v == "WARN" ? 1 : 2;
}

}  // namespace

std::string worst_verdict(const json& sets)
{
  std::string worst = "PASS";
  for (const auto& s : sets) {
    const auto v = s.value("verdict", std::string("FAIL"));
    if (rank(v) > rank(worst)) {
      worst = v;
    }
  }
  return worst;
}

json stability(const Matrix& m,
               gtlu::Backend backend,
               const StabilityConfig& cfg)
{
  if (m.kind == "singular") {
    // the singular contract (support/singular.hpp): reported where it
    // must be, never a silent ok; a correct report is PASS
    json sets = json::array();
    for (const bool pert : {false, true}) {
      if (pert && backend != gtlu::Backend::builtin) {
        continue;
      }
      gtlu::Options o;
      o.refine_max_iter = 3;
      o.pivot_perturbation = pert;
      const auto r = singular_check(m, backend, o, cfg.c);
      sets.push_back({
          {"options", pert ? "perturbation" : "default"},
          {"expect", m.expect},
          {"rank", m.rank},
          {"stage", r.stage},
          {"status", static_cast<int>(r.status)},
          {"message", r.message},
          {"perturbations", r.perturbations},
          {"consistent_ok", r.consistent_ok},
          {"inconsistent_refused", r.inconsistent_refused},
          {"verdict", r.v.verdict == "FAIL" ? "FAIL" : "PASS"},
          {"threshold",
           r.v.verdict == "FAIL" ? r.v.threshold
                                 : "singularity reported at " + r.stage},
      });
    }
    return sets;
  }
  const double floor = cfg.c * k_eps;
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> values;
  assemble(m, m.entries, 1.0, values);

  // the three right-hand-side families: b = A x_true
  std::vector<std::pair<std::string, std::vector<double>>> xs;
  xs.emplace_back("ones", std::vector<double>(n, 1.0));
  {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> r(n);
    for (auto& v : r) {
      v = u(rng);
    }
    xs.emplace_back("random", std::move(r));
  }
  if (m.x_true && m.x_true->size() == n) {
    xs.emplace_back("case", *m.x_true);
  } else {
    // structured: a smooth profile over six decades (wide dynamic range)
    std::vector<double> s(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double t =
          n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
      s[i] = std::pow(10.0, -6.0 * t) * (i % 2 == 0 ? 1.0 : -1.0);
    }
    xs.emplace_back("structured", std::move(s));
  }

  std::optional<double> kappa_ref;
  if (m.n <= cfg.dense_max) {
    if (const auto d = dense_of(m.pattern, values, cfg.dense_max)) {
      kappa_ref = d->kappa1;
    }
  }

  json sets = json::array();
  for (const auto& set : option_sets(m, backend)) {
    json r {
        {"options", set.name},
        {"backend", std::string(gtlu::backend_name(backend))},
    };
    auto sym = gtlu::analyze(backend, m.pattern, set.opts);
    if (!sym) {
      r["verdict"] = "FAIL";
      r["threshold"] = "analyze failed: " + sym.error().message;
      sets.push_back(r);
      continue;
    }
    gtlu::Numeric num(sym.value());
    if (auto ok = num.factor(values); !ok) {
      // an ill-conditioned case (gallery beyond 1/eps, near-singular,
      // pivot-hostile) may be refused: reported, so WARN, not FAIL
      r["verdict"] = m.expect == "ill_conditioned" ? "WARN" : "FAIL";
      r["threshold"] = "factor failed: " + ok.error().message;
      r["factor_status"] = static_cast<int>(ok.error().status);
      sets.push_back(r);
      continue;
    }
    const auto& st = num.stats();
    r["growth"] = st.last_growth;
    r["min_pivot_ratio"] = st.last_pivot_ratio;
    r["perturbations"] = st.last_perturbations;
    r["block_pivots"] = st.last_block_pivots;
    r["threshold_fallbacks"] = st.last_threshold_fallback;
    std::optional<double> kappa_est;
    if (has_transpose(backend)) {
      if (auto k = num.condest(values); k) {
        kappa_est = *k;
      }
    }
    r["kappa_est"] = kappa_est ? json(*kappa_est) : json(nullptr);
    r["kappa_ref"] = kappa_ref ? json(*kappa_ref) : json(nullptr);
    const auto kappa = kappa_est ? kappa_est : kappa_ref;
    std::string verdict = "PASS";
    std::string threshold = "omega_ref <= c*eps and fwd_err <= c*eps*kappa";
    const auto raise = [&](const std::string& v, const std::string& why)
    {
      if (rank(v) > rank(verdict)) {
        verdict = v;
        threshold = why;
      }
    };
    if (kappa_est && kappa_ref && *kappa_ref > 0.0) {
      const double ratio = *kappa_est / *kappa_ref;
      r["kappa_ratio"] = ratio;
      if (ratio > 10.0 || ratio < 0.1) {
        raise("WARN", "kappa_est off kappa_ref by more than 10x");
      }
    }
    if (st.last_perturbations > 0) {
      raise("WARN", "perturbed pivots");
    }
    if (kappa && *kappa * k_eps >= 1e-3) {
      // the forward error is not guaranteed: flagged by condest
      raise("WARN", "kappa_est * eps >= 1e-3: forward error not guaranteed");
    }
    if (std::isfinite(m.kappa_true)) {
      r["kappa_true"] = m.kappa_true;
    }
    json rhs = json::array();
    for (const auto& [family, xt] : xs) {
      for (const bool transpose : {false, true}) {
        if (transpose && !has_transpose(backend)) {
          continue;
        }
        std::vector<double> b(n);
        gtlu::multiply(m.pattern, values, xt, b, transpose);
        auto x0 = b;
        const auto s0 = transpose ? num.solve_transpose(x0) : num.solve(x0);
        auto x1 = b;
        const auto s1 =
            transpose ? num.solve_transpose(values, x1) : num.solve(values, x1);
        json e {{"rhs", family}, {"transpose", transpose}};
        if (!s0 || !s1) {
          e["error"] = "solve failed";
          raise("FAIL", "solve failed");
          rhs.push_back(e);
          continue;
        }
        const double omega0 =
            gtlu::backward_error(m.pattern, values, x0, b, transpose)
                .value_or(std::numeric_limits<double>::infinity());
        const double omega_ref =
            gtlu::backward_error(m.pattern, values, x1, b, transpose)
                .value_or(std::numeric_limits<double>::infinity());
        double diff = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          diff = std::max(diff, std::abs(x1[i] - xt[i]));
        }
        const double xn = inf_norm(xt);
        const double fwd = xn > 0.0 ? diff / xn : diff;
        const double bound = kappa ? std::min(1.0, floor * *kappa) : 1.0;
        e["omega0"] = omega0;
        e["omega_ref"] = omega_ref;
        e["refine_steps"] = num.stats().last_refine_steps;
        e["fwd_err"] = fwd;
        e["fwd_bound"] = bound;
        if (!finite(omega0) || !finite(omega_ref) || !finite(fwd)) {
          raise("FAIL", "NaN / Inf in the solution");
        } else if (omega_ref > 1e-8) {
          raise("FAIL", "omega_ref > 1e-8");
        } else if (omega_ref > floor) {
          raise("WARN", "omega_ref above c*eps");
        } else if (fwd > bound) {
          raise("WARN", "fwd_err above c*eps*kappa");
        }
        rhs.push_back(e);
      }
    }
    r["rhs"] = rhs;
    r["verdict"] = verdict;
    r["threshold"] = threshold;
    sets.push_back(r);
  }
  return sets;
}

namespace
{

/// NaN / Inf as null (JSON has neither).
[[nodiscard]] json num(double v)
{
  return std::isfinite(v) ? json(v) : json(nullptr);
}

[[nodiscard]] json lsq_json(const LsqResult& r)
{
  json checks = json::array();
  for (const auto& c : r.checks) {
    checks.push_back({
        {"name", c.name},
        {"observed", num(c.observed)},
        {"bound", num(c.bound)},
        {"ratio", num(c.ratio)},
        {"wedin", num(c.wedin)},
        {"verdict", c.v.verdict},
        {"threshold", c.v.threshold},
    });
  }
  return {
      {"route", r.route},
      {"failure", r.failure},
      {"kappa_route", num(r.kappa_route)},
      {"kappa_a", num(r.kappa_a)},
      {"checks", checks},
      {"verdict", r.v.verdict},
      {"threshold", r.v.threshold},
  };
}

}  // namespace

json perturbation(const Matrix& m,
                  gtlu::Backend backend,
                  const StabilityConfig& cfg)
{
  json out = json::object();
  if (m.kind == "singular") {
    return out;  // the singular contract covers it (stability)
  }
  Verdict worst;
  const auto sets = option_sets(m, backend);
  if (sets.empty()) {
    return out;
  }
  const auto& opts = sets.front().opts;
  out["options"] = sets.front().name;
  std::vector<double> values;
  assemble(m, m.entries, 1.0, values);
  auto sym = gtlu::analyze(backend, m.pattern, opts);
  if (!sym) {
    out["verdict"] = "FAIL";
    out["threshold"] = "analyze failed: " + sym.error().message;
    return out;
  }
  gtlu::Numeric base(sym.value());
  if (auto ok = base.factor(values); !ok) {
    out["verdict"] = m.expect == "ill_conditioned" ? "WARN" : "FAIL";
    out["threshold"] = "factor failed: " + ok.error().message;
    return out;
  }
  const bool transpose_ok = has_transpose(backend);
  const auto dense = dense_of(m.pattern, values, cfg.dense_max);
  double kappa = k_nan;
  if (auto k = base.condest(values); k) {
    kappa = *k;
  } else if (dense) {
    kappa = dense->kappa1;
  }
  out["kappa"] = num(kappa);
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> x_true(n, 1.0);
  if (m.x_true && m.x_true->size() == n) {
    x_true = *m.x_true;
  }

  // noise in A and / or b
  json cases = json::array();
  if (std::isfinite(kappa)) {
    const auto pairs = m.noise.empty() ? noise_pairs(m.tier) : m.noise;
    std::uint64_t seed = static_cast<std::uint64_t>(m.seed) + 1U;
    for (const auto& [ea, eb] : pairs) {
      for (const auto kind : {RhsNoise::componentwise, RhsNoise::normwise}) {
        if (kind == RhsNoise::normwise && eb == 0.0) {
          continue;
        }
        for (const bool t : {false, true}) {
          if (t && !transpose_ok) {
            continue;
          }
          for (const bool refine : {false, true}) {
            const NoiseCase c {.eps_a = ea,
                               .eps_b = eb,
                               .kind = kind,
                               .transpose = t,
                               .refine = refine,
                               .seed = ++seed};
            const auto r = noise_case(m,
                                      sym.value(),
                                      values,
                                      x_true,
                                      kappa,
                                      dense ? &*dense : nullptr,
                                      c,
                                      cfg.c);
            worst.raise(r.v.verdict, r.v.threshold);
            cases.push_back({
                {"eps_a", ea},
                {"eps_b", eb},
                {"kind",
                 kind == RhsNoise::componentwise ? "componentwise"
                                                 : "normwise"},
                {"transpose", t},
                {"refine", refine},
                {"failure", r.failure},
                {"perturbations", r.perturbations},
                {"dx", num(r.dx)},
                {"bound", num(r.bound)},
                {"ratio", num(r.ratio)},
                {"skeel_ratio", num(r.skeel_ratio)},
                {"omega", num(r.omega)},
                {"verdict", r.v.verdict},
                {"threshold", r.v.threshold},
            });
          }
        }
      }
    }
  } else {
    worst.raise("WARN", "no kappa estimate: noise bounds not checked");
  }
  out["noise"] = cases;

  // drift: refactor each step, solve a noisy b (eps_b = 1e-8)
  if (!m.sequence.empty()) {
    json drift = json::array();
    gtlu::Numeric num_seq(sym.value());
    if (num_seq.factor(values)) {
      int step = 0;
      for (const auto& s : m.sequence) {
        ++step;
        std::vector<double> vs;
        assemble(m, s.entries, 1.0, vs);
        json e {{"step", step}};
        if (const auto ok = num_seq.refactor(vs); !ok) {
          if (auto f = num_seq.factor(vs); !f) {
            e["failure"] = f.error().message;
            e["verdict"] = "WARN";
            worst.raise("WARN", "drift: failure reported");
            drift.push_back(e);
            continue;
          }
          e["refactored"] = false;
        }
        double ks = kappa;
        if (auto k = num_seq.condest(vs); k) {
          ks = *k;
        }
        Matrix step_m = m;
        step_m.entries = s.entries;
        const auto r =
            noise_case(step_m,
                       sym.value(),
                       vs,
                       x_true,
                       ks,
                       nullptr,
                       NoiseCase {.eps_a = 0.0,
                                  .eps_b = 1e-8,
                                  .refine = true,
                                  .seed = static_cast<std::uint64_t>(step)},
                       cfg.c);
        worst.raise(r.v.verdict, r.v.threshold);
        e["dx"] = num(r.dx);
        e["bound"] = num(r.bound);
        e["ratio"] = num(r.ratio);
        e["verdict"] = r.v.verdict;
        e["threshold"] = r.v.threshold;
        drift.push_back(e);
      }
    }
    out["drift"] = drift;
  }

  // many right-hand sides on one factor
  {
    const auto r = multi_rhs(base, m, values, 100, allocation_count);
    json e {
        {"solves", r.solves},
        {"deterministic", r.deterministic},
        {"allocations", r.allocations},
        {"worst_omega", num(r.worst_omega)},
    };
    Verdict v;
    if (r.solves != 100 || !r.deterministic) {
      v.raise("FAIL", "repeated solves not deterministic / failed");
    } else if (backend == gtlu::Backend::builtin && r.allocations != 0) {
      v.raise("FAIL", "allocations in the builtin solve");
    }
    e["verdict"] = v.verdict;
    e["threshold"] = v.threshold;
    worst.raise(v.verdict, v.threshold);
    out["multi_rhs"] = e;
  }

  // special right-hand sides
  {
    json sp = json::array();
    for (const auto& r : special_rhs(base, m, values, transpose_ok, cfg.c)) {
      worst.raise(r.v.verdict, r.v.threshold);
      sp.push_back({{"rhs", r.name},
                    {"transpose", r.transpose},
                    {"verdict", r.v.verdict},
                    {"threshold", r.v.threshold}});
    }
    out["special_rhs"] = sp;
  }

  // least squares: the route of this matrix, its other route, and the
  // rank-deficient case
  if (m.tall) {
    const auto pairs = m.noise.empty() ? noise_pairs(m.tier) : m.noise;
    json lsq = json::array();
    for (const std::string route : {"normal_lu", "augmented_lu"}) {
      const auto r = lsq_study(*m.tall,
                               route,
                               backend,
                               route == m.lsq_route
                                   ? pairs
                                   : std::vector<std::pair<double, double>> {},
                               cfg.c);
      if (route == m.lsq_route) {
        worst.raise(r.v.verdict, r.v.threshold);
      }
      lsq.push_back(lsq_json(r));
    }
    for (const bool pert : {false, true}) {
      if (pert && backend != gtlu::Backend::builtin) {
        continue;
      }
      const auto r =
          lsq_rank_deficient(*m.tall, m.lsq_route, backend, pert, cfg.c);
      worst.raise(r.v.verdict, r.v.threshold);
      lsq.push_back(lsq_json(r));
    }
    out["lsq"] = lsq;
  }
  out["verdict"] = worst.verdict;
  out["threshold"] = worst.threshold;
  return out;
}

}  // namespace gtlu_bench
