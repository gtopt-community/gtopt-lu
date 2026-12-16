// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_band_bench.cpp
 * @brief     Band LU vs the sparse LU (with and without RCM): the
 *            crossover table and the per-matrix metrics of the band
 *            index (`structure: "banded"`)
 *
 *   gtlu_band_bench --crossover [--n N] [--reps R]
 *   gtlu_band_bench --crossover-spd [--n N] [--reps R]
 *   gtlu_band_bench --mtx FILE   [--name X] [--reps R] [--border-degree D]
 *   gtlu_band_bench --family F --n N [--seed S] [--name X] [--reps R]
 *
 * Three engines, each timed as factor + solve (median of R after two
 * warm-ups) and, for the sparse ones, refactor + solve (same pivots):
 *
 * - `band`: `analyze_band` with routing `always` (RCM, the border when
 *   one is found), `BandNumeric` (band LU, partial pivoting);
 * - `sparse_rcm`: gtlu's builtin LU, static order on P A Pᵀ with P from
 *   RCM (its fill stays inside the envelope), threshold fallback on;
 * - `sparse_md`: gtlu's builtin LU, threshold pivoting with the BTF +
 *   minimum-degree order (the sparse engine of the router).
 *
 * `--crossover-spd` sweeps random shuffled SPD bands (w = 4 .. 256,
 * density 1 and 0.5) over the band Cholesky, the band LU, the sparse LU
 * in the RCM order and, when gtlu's sparse Cholesky is in the build
 * (`<gtlu/sparse_chol.hpp>`), its L Lᵀ with AMD and with the RCM order.
 *
 * `--crossover` sweeps random shuffled bands (bandwidth w, density ρ of
 * the off-diagonal band cells) and prints the winner per cell.  `--mtx`
 * / `--family` print one `key=value` record per engine (band profile
 * before / after RCM and Sloan, border, times, fill, berr, forward
 * error vs a seeded x_true, condest, PASS / WARN / FAIL by the bench
 * spec's thresholds); `tools/band_bench.py` drives them from the index
 * and writes JSON.  Families: laplace1d, laplace2d, tridiagonal,
 * pentadiagonal, toeplitz, feeder, corridor, cascade, pipeline, heat,
 * dae, hostile, nearly_singular.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/band.hpp>
#include <gtlu/sparse_lu.hpp>
#if __has_include(<gtlu/sparse_chol.hpp>)
#  include <gtlu/sparse_chol.hpp>
#  define GTLU_BAND_BENCH_CHOL 1
#endif

#include "band_families.hpp"

namespace
{

using namespace gtlu;
using namespace gtlu::band_test;
using Clock = std::chrono::steady_clock;

constexpr double k_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

/// CPU time of the calling thread: a loaded host preempts the bench,
/// and wall time would count the waits (the bench spec asks for an idle
/// host or pinned runs; this keeps the ratios usable when neither is
/// available).  Wall time where the clock is missing.
[[nodiscard]] double thread_seconds()
{
#ifdef CLOCK_THREAD_CPUTIME_ID
  timespec ts {};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
    return static_cast<double>(ts.tv_sec)
        + (1e-9 * static_cast<double>(ts.tv_nsec));
  }
#endif
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

[[nodiscard]] double median(std::vector<double> v)
{
  if (v.empty()) {
    return 0.0;
  }
  std::ranges::sort(v);
  return v[v.size() / 2];
}

/// One engine on one matrix.
struct Arm
{
  std::string engine {};
  bool ok {false};
  std::string error {};
  double analyze_s {0.0};
  double factor_s {0.0};  ///< factor + solve
  double refactor_s {0.0};  ///< refactor + solve (band: = factor_s)
  double fill {0.0};  ///< stored factor entries / nnz(A)
  double berr {-1.0};
  double fwd {-1.0};
  double condest {-1.0};
  [[nodiscard]] std::string_view verdict() const
  {
    if (!ok || !std::isfinite(berr) || berr > 1e-8) {
      return "FAIL";
    }
    const double floor = 1e3 * k_eps;
    const double fwd_bound = std::min(1.0, floor * std::max(1.0, condest));
    return berr <= floor && fwd <= fwd_bound ? "PASS" : "WARN";
  }
};

/// Time `run` (factor + solve) `reps` times after two warm-ups.
template<class F>
[[nodiscard]] double timed(int reps, const F& run)
{
  for (int w = 0; w < 2; ++w) {
    if (!run()) {
      return -1.0;
    }
  }
  std::vector<double> t;
  t.reserve(static_cast<std::size_t>(reps));
  for (int r = 0; r < reps; ++r) {
    const double t0 = thread_seconds();
    if (!run()) {
      return -1.0;
    }
    t.push_back(thread_seconds() - t0);
  }
  return median(std::move(t));
}

[[nodiscard]] Arm run_band(std::string name,
                           const Csc& a,
                           const Rhs& rhs,
                           int reps,
                           const BandOptions& opts)
{
  Arm arm {.engine = std::move(name)};
  const auto t0 = Clock::now();
  auto sym = analyze_band(a.pattern, opts);
  arm.analyze_s = seconds_since(t0);
  if (!sym) {
    arm.error = sym.error().message;
    return arm;
  }
  BandNumeric num(*sym);
  std::vector<double> x(rhs.b.size());
  const auto run = [&]
  {
    if (!num.factor(a.values)) {
      return false;
    }
    std::ranges::copy(rhs.b, x.begin());
    return num.solve(x).has_value();
  };
  arm.factor_s = timed(reps, run);
  arm.refactor_s = arm.factor_s;
  if (arm.factor_s < 0.0) {
    const auto f = num.factor(a.values);
    arm.error = f ? "solve failed" : f.error().message;
    return arm;
  }
  arm.engine += std::format("[{}]", band_engine_name(num.engine()));
  arm.fill = static_cast<double>(num.fill_nnz())
      / std::max(1.0, static_cast<double>(a.pattern.nnz()));
  arm.ok = true;
  arm.berr = backward_error(a.pattern, a.values, x, rhs.b).value_or(-1.0);
  arm.fwd = forward_error(x, rhs.x_true);
  arm.condest = num.condest(a.values).value_or(-1.0);
  return arm;
}

/// gtlu's builtin LU on `pattern` (A, or P A Pᵀ with `perm` / `slot`
/// non-empty).  The timed region takes the values and the right-hand
/// side in A's order, as the router does: with a permutation it
/// includes the value scatter into P A Pᵀ and the permutation of b and
/// x (the cost a caller that does not assemble in the permuted order
/// pays).
[[nodiscard]] Arm run_sparse(std::string name,
                             const Pattern& pattern,
                             const Csc& a,
                             const Rhs& rhs,
                             std::span<const Index> perm,
                             std::span<const Index> slot,
                             int reps,
                             const Options& opts)
{
  Arm arm {.engine = std::move(name)};
  const auto t0 = Clock::now();
  auto sym = analyze(Backend::builtin, pattern, opts);
  arm.analyze_s = seconds_since(t0);
  if (!sym) {
    arm.error = sym.error().message;
    return arm;
  }
  Numeric num(*sym);
  const auto n = static_cast<std::size_t>(pattern.n);
  std::vector<double> pv(a.values.size());
  std::vector<double> w(n);
  std::vector<double> x(n);
  const bool permuted = !perm.empty();
  const auto values = [&] -> std::span<const double>
  {
    if (!permuted) {
      return a.values;
    }
    for (std::size_t q = 0; q < a.values.size(); ++q) {
      pv[static_cast<std::size_t>(slot[q])] = a.values[q];
    }
    return pv;
  };
  const auto solve = [&]
  {
    if (!permuted) {
      std::ranges::copy(rhs.b, x.begin());
      return num.solve(x).has_value();
    }
    for (std::size_t k = 0; k < n; ++k) {
      w[k] = rhs.b[static_cast<std::size_t>(perm[k])];
    }
    if (!num.solve(w)) {
      return false;
    }
    for (std::size_t k = 0; k < n; ++k) {
      x[static_cast<std::size_t>(perm[k])] = w[k];
    }
    return true;
  };
  const auto run_f = [&]
  { return num.factor(values()).has_value() && solve(); };
  const auto run_r = [&]
  { return num.refactor(values()).has_value() && solve(); };
  arm.factor_s = timed(reps, run_f);
  if (arm.factor_s < 0.0) {
    const auto f = num.factor(values());
    arm.error = f ? "solve failed" : f.error().message;
    return arm;
  }
  arm.refactor_s = timed(reps, run_r);
  if (arm.refactor_s < 0.0) {
    arm.refactor_s = arm.factor_s;
  }
  (void)run_f();
  arm.fill = static_cast<double>(num.fill_nnz())
      / std::max(1.0, static_cast<double>(a.pattern.nnz()));
  arm.ok = true;
  arm.berr = backward_error(a.pattern, a.values, x, rhs.b).value_or(-1.0);
  arm.fwd = forward_error(x, rhs.x_true);
  arm.condest = num.condest(values()).value_or(-1.0);
  return arm;
}

/// The three engines on `a`.
[[nodiscard]] std::vector<Arm> run_all(const Csc& a,
                                       int reps,
                                       const BandOptions& band_opts,
                                       bool with_auto = false)
{
  const Rhs rhs = make_rhs(a, 12345);
  std::vector<Arm> arms;
  arms.push_back(run_band("band", a, rhs, reps, band_opts));
  BandOptions nopiv = band_opts;
  nopiv.lu.pivoting = BandPivoting::none;
  arms.push_back(run_band("band_nopiv", a, rhs, reps, nopiv));
  if (with_auto) {
    BandOptions automatic = band_opts;
    automatic.routing = BandRouting::automatic;
    arms.push_back(run_band("auto", a, rhs, reps, automatic));
  }
  // sparse on P A Pᵀ (RCM)
  const auto perm = rcm_order(a.pattern);
  const PermutedPattern pp = permute_symmetric(a.pattern, perm);
  const auto as_span = [](const IndexVector<Index>& v)
  {
    return std::span<const Index>(v.data(), static_cast<std::size_t>(v.size()));
  };
  arms.push_back(run_sparse("sparse_rcm",
                            pp.pattern,
                            a,
                            rhs,
                            as_span(perm),
                            as_span(pp.slot),
                            reps,
                            Options {.threshold_fallback = true}));
  arms.push_back(run_sparse("sparse_md",
                            a.pattern,
                            a,
                            rhs,
                            {},
                            {},
                            reps,
                            Options {.pivoting = Pivoting::threshold}));
  return arms;
}

// --------------------------------------------------------------------
// crossover
// --------------------------------------------------------------------

int crossover(Index n, int reps)
{
  const std::vector<Index> widths {
      1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96};
  const std::vector<double> densities {1.0, 0.6, 0.3, 0.15, 0.08};
  std::println(
      "# crossover: n={} random bands (kl = ku = w, off-diagonal "
      "band cells present with probability rho), shuffled; "
      "median of {} (ms), factor+solve (sparse: also refactor+"
      "solve, _rf); dominant = diagonally dominant (no pivoting "
      "needed), indefinite = random diagonal (pivoting needed); a "
      "failed engine shows -1",
      n,
      reps);
  std::println(
      "{:>10} {:>4} {:>5} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} "
      "{:>11} {:>11}",
      "kind",
      "w",
      "rho",
      "density",
      "band",
      "band_np",
      "sp_rcm",
      "sp_rcm_rf",
      "sp_md",
      "sp_md_rf",
      "win_factor",
      "win_refact");
  for (const bool dominant : {true, false}) {
    for (const Index w : widths) {
      for (const double rho : densities) {
        const Coo m =
            shuffle(random_band(n,
                                w,
                                w,
                                rho,
                                static_cast<std::uint32_t>((w * 1000) + 7),
                                dominant ? 2.0 : 0.0),
                    static_cast<std::uint32_t>(w));
        const Csc a = to_csc(m);
        const auto arms = run_all(a, reps, {.routing = BandRouting::always});
        auto sym = analyze_band(a.pattern, {.routing = BandRouting::always});
        const double dens = sym ? (*sym)->after().band_density() : 0.0;
        const auto ms = [](const Arm& arm, bool refactor)
        {
          if (!arm.ok || arm.verdict() == "FAIL") {
            return -1.0;
          }
          return 1e3 * (refactor ? arm.refactor_s : arm.factor_s);
        };
        const auto pick = [&](bool refactor)
        {
          const Arm* best = nullptr;
          for (const auto& arm : arms) {
            const double t = ms(arm, refactor);
            if (t >= 0.0 && (best == nullptr || t < ms(*best, refactor))) {
              best = &arm;
            }
          }
          return best != nullptr ? best->engine : std::string("none");
        };
        std::println(
            "{:>10} {:>4} {:>5.2f} {:>8.3f} {:>9.3f} {:>9.3f} {:>9.3f} "
            "{:>9.3f} {:>9.3f} {:>9.3f} {:>11} {:>11}",
            dominant ? "dominant" : "indefinite",
            w,
            rho,
            dens,
            ms(arms[0], false),
            ms(arms[1], false),
            ms(arms[2], false),
            ms(arms[2], true),
            ms(arms[3], false),
            ms(arms[3], true),
            pick(false),
            pick(true));
        (void)std::fflush(stdout);
      }
    }
  }
  return 0;
}

#ifdef GTLU_BAND_BENCH_CHOL
/// gtlu's sparse L Lᵀ on A (lower triangle gathered from the full CSC
/// inside the timed region), ordering AMD or the given `perm`.
[[nodiscard]] Arm run_chol(std::string name,
                           const Csc& a,
                           const Rhs& rhs,
                           std::span<const Index> perm,
                           int reps)
{
  Arm arm {.engine = std::move(name)};
  IndexVector<Index> kept;
  const Pattern lower =
      chol::triangle_of(a.pattern, chol::Triangle::lower, kept);
  chol::Options opts {};
  if (!perm.empty()) {
    opts.ordering = chol::Ordering::given;
    opts.permutation.assign(perm.begin(), perm.end());
  }
  const auto t0 = Clock::now();
  auto sym = chol::analyze(lower, opts);
  arm.analyze_s = seconds_since(t0);
  if (!sym) {
    arm.error = sym.error().message;
    return arm;
  }
  chol::Numeric num(*sym);
  std::vector<double> lv(static_cast<std::size_t>(lower.nnz()));
  std::vector<double> x(rhs.b.size());
  const auto run = [&]
  {
    for (std::size_t q = 0; q < lv.size(); ++q) {
      lv[q] = a.values[static_cast<std::size_t>(kept[static_cast<Index>(q)])];
    }
    if (!num.factor(lv)) {
      return false;
    }
    std::ranges::copy(rhs.b, x.begin());
    return num.solve(std::span<double>(x)).has_value();
  };
  arm.factor_s = timed(reps, run);
  arm.refactor_s = arm.factor_s;
  if (arm.factor_s < 0.0) {
    const auto f = num.factor(lv);
    arm.error = f ? "solve failed" : f.error().message;
    return arm;
  }
  arm.fill = static_cast<double>(num.fill_nnz())
      / std::max(1.0, static_cast<double>(a.pattern.nnz()));
  arm.ok = true;
  arm.berr = backward_error(a.pattern, a.values, x, rhs.b).value_or(-1.0);
  arm.fwd = forward_error(x, rhs.x_true);
  arm.condest = num.condest(lv).value_or(-1.0);
  return arm;
}
#endif

/// The SPD crossover: band Cholesky vs band LU vs sparse LU (RCM) vs
/// sparse Cholesky (AMD, RCM) on random shuffled SPD bands.
int crossover_spd(Index n, int reps)
{
  const std::vector<Index> widths {
      4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};
  const std::vector<double> densities {1.0, 0.5};
  std::println(
      "# crossover-spd: n={} random SPD bands (w per side, "
      "off-diagonal band cells present with probability rho, "
      "strictly diagonally dominant), shuffled; median of {} (ms), "
      "factor+solve; chol_* = gtlu sparse L L^T (AMD / the RCM "
      "order), -1 = failed, -2 = not in this build",
      n,
      reps);
  std::println("{:>4} {:>5} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>14}",
               "w",
               "rho",
               "density",
               "band_ch",
               "band_lu",
               "sp_rcm",
               "chol_amd",
               "chol_rcm",
               "win");
  const auto as_span = [](const IndexVector<Index>& v)
  {
    return std::span<const Index>(v.data(), static_cast<std::size_t>(v.size()));
  };
  for (const Index w : widths) {
    for (const double rho : densities) {
      const Coo m =
          shuffle(random_spd_band(
                      n, w, rho, static_cast<std::uint32_t>((w * 1000) + 11)),
                  static_cast<std::uint32_t>(w + 3));
      const Csc a = to_csc(m);
      const Rhs rhs = make_rhs(a, 12345);
      std::vector<Arm> arms;
      arms.push_back(run_band("band_cholesky",
                              a,
                              rhs,
                              reps,
                              {.routing = BandRouting::always, .spd = true}));
      arms.push_back(
          run_band("band_lu", a, rhs, reps, {.routing = BandRouting::always}));
      const auto perm = rcm_order(a.pattern);
      const PermutedPattern pp = permute_symmetric(a.pattern, perm);
      arms.push_back(run_sparse("sparse_rcm",
                                pp.pattern,
                                a,
                                rhs,
                                as_span(perm),
                                as_span(pp.slot),
                                reps,
                                Options {.threshold_fallback = true}));
#ifdef GTLU_BAND_BENCH_CHOL
      arms.push_back(run_chol("chol_amd", a, rhs, {}, reps));
      arms.push_back(run_chol("chol_rcm", a, rhs, as_span(perm), reps));
#endif
      auto sym = analyze_band(a.pattern,
                              {.routing = BandRouting::always, .spd = true});
      const double dens = sym ? (*sym)->after().band_density() : 0.0;
      const auto ms = [&](std::size_t k)
      {
        if (k >= arms.size()) {
          return -2.0;
        }
        const Arm& arm = arms[k];
        return !arm.ok || arm.verdict() == "FAIL" ? -1.0 : 1e3 * arm.factor_s;
      };
      std::string win = "none";
      double best = -1.0;
      for (std::size_t k = 0; k < arms.size(); ++k) {
        const double t = ms(k);
        if (t >= 0.0 && (best < 0.0 || t < best)) {
          best = t;
          win = arms[k].engine.substr(0, arms[k].engine.find('['));
        }
      }
      std::println(
          "{:>4} {:>5.2f} {:>8.3f} {:>9.3f} {:>9.3f} {:>9.3f} "
          "{:>9.3f} {:>9.3f} {:>14}",
          w,
          rho,
          dens,
          ms(0),
          ms(1),
          ms(2),
          ms(3),
          ms(4),
          win);
      (void)std::fflush(stdout);
    }
  }
  return 0;
}

// --------------------------------------------------------------------
// one matrix
// --------------------------------------------------------------------

[[nodiscard]] std::optional<Csc> read_mtx(const std::filesystem::path& file)
{
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    return std::nullopt;
  }
  const bool symmetric = line.contains("symmetric");
  const bool pattern_only = line.contains("pattern");
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  std::istringstream size_line(line);
  long rows = 0;
  long cols = 0;
  long nnz = 0;
  if (!(size_line >> rows >> cols >> nnz) || rows != cols || rows <= 0) {
    return std::nullopt;
  }
  Coo m {.n = static_cast<Index>(rows)};
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 1.0;
    if (!(in >> i >> j) || (!pattern_only && !(in >> v)) || i < 1 || j < 1
        || i > rows || j > rows)
    {
      return std::nullopt;
    }
    m.add(static_cast<Index>(i - 1), static_cast<Index>(j - 1), v);
    if (symmetric && i != j) {
      m.add(static_cast<Index>(j - 1), static_cast<Index>(i - 1), v);
    }
  }
  return to_csc(m);
}

[[nodiscard]] std::optional<Coo> family(std::string_view f,
                                        Index n,
                                        std::uint32_t seed)
{
  if (f == "laplace1d") {
    return laplace1d(n);
  }
  if (f == "laplace2d") {
    return laplace2d(static_cast<Index>(std::lround(std::sqrt(n))));
  }
  if (f == "tridiagonal") {
    return random_band(n, 1, 1, 1.0, seed, 0.0);
  }
  if (f == "pentadiagonal") {
    return random_band(n, 2, 2, 1.0, seed, 0.0);
  }
  if (f == "toeplitz") {
    const std::vector<double> c {0.5, -1.0, 4.0, 1.5, -0.25};
    return toeplitz_band(n, 2, c);
  }
  if (f == "feeder") {
    return radial_feeder(n, seed);
  }
  if (f == "corridor") {
    return corridor(std::max<Index>(2, n / 4), 4, seed);
  }
  if (f == "cascade") {
    return hydro_cascade(std::max<Index>(1, n / 2), seed);
  }
  if (f == "pipeline") {
    return gas_pipeline(std::max<Index>(1, n / 2), seed);
  }
  if (f == "heat") {
    return heat_line(n, seed);
  }
  if (f == "dae") {
    return dae_by_bus(std::max<Index>(2, n / 6), seed);
  }
  if (f == "hostile") {
    return pivot_hostile(n, 1e-12);
  }
  if (f == "nearly_singular") {
    return nearly_singular(n, 1e-9);
  }
  return std::nullopt;
}

int one_matrix(const std::string& name,
               const Csc& a,
               int reps,
               Index border_degree,
               bool shuffled)
{
  const BandProfile b0 = band_profile(a.pattern);
  const auto rcm = rcm_order(a.pattern);
  const auto sloan = sloan_order(a.pattern);
  const BandProfile br = band_profile(a.pattern, rcm);
  const BandProfile bs = band_profile(a.pattern, sloan);
  const BandOptions opts {.routing = BandRouting::always,
                          .border_min_degree = border_degree};
  auto sym = analyze_band(a.pattern, opts);
  auto sym_auto =
      analyze_band(a.pattern, BandOptions {.border_min_degree = border_degree});
  if (!sym || !sym_auto) {
    std::println(stderr, "{}: analyze_band failed", name);
    return 1;
  }
  const BandProfile& bb = (*sym)->after();
  std::println(
      "matrix name={} n={} nnz={} shuffled={} kl0={} ku0={} profile0={} "
      "kl_rcm={} ku_rcm={} profile_rcm={} kl_sloan={} ku_sloan={} "
      "profile_sloan={} border={} kl_band={} ku_band={} profile_band={} "
      "density_band={:.4f} auto_engine={}",
      name,
      a.pattern.n,
      a.pattern.nnz(),
      shuffled ? 1 : 0,
      b0.kl,
      b0.ku,
      b0.profile(),
      br.kl,
      br.ku,
      br.profile(),
      bs.kl,
      bs.ku,
      bs.profile(),
      (*sym)->border(),
      bb.kl,
      bb.ku,
      bb.profile(),
      bb.band_density(),
      band_engine_name((*sym_auto)->engine()));
  for (const auto& arm : run_all(a, reps, opts, /*with_auto=*/true)) {
    std::println(
        "arm name={} engine={} ok={} analyze_ms={:.4f} factor_ms={:.4f} "
        "refactor_ms={:.4f} fill={:.3f} berr={:.3e} fwd={:.3e} "
        "condest={:.3e} verdict={} error=\"{}\"",
        name,
        arm.engine,
        arm.ok ? 1 : 0,
        1e3 * arm.analyze_s,
        1e3 * arm.factor_s,
        1e3 * arm.refactor_s,
        arm.fill,
        arm.berr,
        arm.fwd,
        arm.condest,
        arm.verdict(),
        arm.error);
  }
  return 0;
}

void usage()
{
  std::println(stderr,
               "usage: gtlu_band_bench --crossover [--n N] [--reps R]\n"
               "       gtlu_band_bench --crossover-spd [--n N] [--reps R]\n"
               "       gtlu_band_bench --mtx FILE [--name X] [--reps R] "
               "[--border-degree D]\n"
               "       gtlu_band_bench --family F --n N [--seed S] "
               "[--name X] [--reps R] [--no-shuffle]");
}

}  // namespace

int main(int argc, char** argv)
try {
  const std::vector<std::string_view> args(argv + 1, argv + argc);
  std::string mode;
  std::string file;
  std::string fam;
  std::string name;
  Index n = 20000;
  int reps = 7;
  std::uint32_t seed = 1;
  Index border_degree = 0;
  bool shuffle_it = true;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto next = [&] -> std::string
    {
      if (i + 1 >= args.size()) {
        usage();
        std::exit(2);
      }
      return std::string(args[++i]);
    };
    const auto a = args[i];
    if (a == "--crossover") {
      mode = "crossover";
    } else if (a == "--crossover-spd") {
      mode = "crossover-spd";
    } else if (a == "--mtx") {
      mode = "mtx";
      file = next();
    } else if (a == "--family") {
      mode = "family";
      fam = next();
    } else if (a == "--name") {
      name = next();
    } else if (a == "--n") {
      n = static_cast<Index>(std::stol(next()));
    } else if (a == "--reps") {
      reps = std::max(1, std::stoi(next()));
    } else if (a == "--seed") {
      seed = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (a == "--border-degree") {
      border_degree = static_cast<Index>(std::stol(next()));
    } else if (a == "--no-shuffle") {
      shuffle_it = false;
    } else {
      usage();
      return 2;
    }
  }
  if (mode == "crossover") {
    return crossover(n, reps);
  }
  if (mode == "crossover-spd") {
    return crossover_spd(n, reps);
  }
  if (mode == "mtx") {
    const auto a = read_mtx(file);
    if (!a) {
      std::println(stderr, "cannot read {}", file);
      return 1;
    }
    return one_matrix(name.empty() ? file : name,
                      *a,
                      reps,
                      border_degree,
                      /*shuffled=*/false);
  }
  if (mode == "family") {
    auto m = family(fam, n, seed);
    if (!m) {
      std::println(stderr, "unknown family {}", fam);
      return 2;
    }
    if (shuffle_it) {
      *m = shuffle(*m, seed + 1000);
    }
    return one_matrix(name.empty() ? fam : name,
                      to_csc(*m),
                      reps,
                      border_degree,
                      /*shuffled=*/shuffle_it);
  }
  usage();
  return 2;
} catch (const std::exception& e) {
  // no formatting here: it could throw again
  (void)std::fputs("gtlu_band_bench: ", stderr);
  (void)std::fputs(e.what(), stderr);
  (void)std::fputs("\n", stderr);
  return 1;
}
