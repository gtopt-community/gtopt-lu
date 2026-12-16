// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cond_bench.cpp
 * @brief     Accuracy and cost of the condition estimators
 *            (`gtlu_bench --cond T0|T1|T2 [options] [files.mtx ...]`)
 *
 * For every matrix: the exact references (`kappa1_ref`, `kappainf_ref`,
 * `skeel_ref` from the inverse formed column by column in long double,
 * `kappa2_ref` by one-sided Jacobi SVD for n <= --svd-max, or in closed
 * form for the prescribed spectra), then each estimator on the builtin
 * LU's factors: its ratio estimate / reference and its cost as a
 * multiple of one solve (wall time, best of --reps).  The summary is one
 * row per estimator x family: median and worst ratio, the share off by
 * more than 10x, median cost.
 *
 * Tiers (the bench spec's): T0 = small gallery + any files given (a few
 * seconds), T1 = the files given (real matrices, Matrix Market; n <=
 * --max-n for the exact κ1), T2 = the estimator-fooling matrices
 * (Hager–Higham counterexample, Kahan, Cline–Rew) and the full gallery
 * (Hilbert, Pascal, Laplacian, Vandermonde, prescribed spectra, random).
 *
 * Results are printed (markdown tables), never written into the repo.
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "cond_bench.hpp"

#include <gtlu/condition.hpp>
#include <gtlu/sparse_lu.hpp>

#include "cond_gallery.hpp"

namespace gtlu_cond_bench
{
namespace
{

namespace gal = gtlu::gallery;
using Clock = std::chrono::steady_clock;

struct Settings
{
  std::string tier {"T0"};
  int reps {3};
  int max_n {1500};  ///< exact κ1 / κ∞ / Skeel up to this n
  int svd_max {400};  ///< κ2 by Jacobi SVD up to this n
  bool verbose {false};
  std::vector<std::string> files {};
};

struct Item
{
  std::string name;
  std::string family;
  gal::Dense dense {};  ///< empty for sparse real matrices
  gal::Csc csc {};
  double kappa2_exact {-1.0};  ///< closed form, when known
  std::optional<std::vector<gal::Real>> inverse {};  ///< exact, when known
};

/// Matrix Market "coordinate real general" (or "array" not supported):
/// duplicates summed.  nullopt on a format it does not read.
std::optional<gal::Csc> read_mtx(const std::string& path)
{
  std::ifstream in(path);
  if (!in) {
    return std::nullopt;
  }
  std::string line;
  if (!std::getline(in, line) || !line.contains("coordinate")
      || !line.contains("real"))
  {
    return std::nullopt;
  }
  const bool symmetric = line.contains("symmetric");
  while (std::getline(in, line) && !line.empty() && line[0] == '%') {}
  std::istringstream hdr(line);
  long rows = 0;
  long cols = 0;
  long nnz = 0;
  hdr >> rows >> cols >> nnz;
  if (rows != cols || rows <= 0) {
    return std::nullopt;
  }
  const auto n = static_cast<gtlu::Index>(rows);
  gtlu::RawPatternBuilder pb(n);
  std::vector<double> vals;
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 0.0;
    if (!(in >> i >> j >> v)) {
      return std::nullopt;
    }
    pb.add(static_cast<gtlu::Index>(i - 1), static_cast<gtlu::Index>(j - 1));
    vals.push_back(v);
    if (symmetric && i != j) {
      pb.add(static_cast<gtlu::Index>(j - 1), static_cast<gtlu::Index>(i - 1));
      vals.push_back(v);
    }
  }
  gtlu::IndexVector<gtlu::Index> slot;
  gal::Csc m;
  m.pattern = pb.finish(slot);
  if (m.pattern.col_ptr.empty()) {
    return std::nullopt;
  }
  m.values.assign(static_cast<std::size_t>(m.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < vals.size(); ++k) {
    m.values[static_cast<std::size_t>(slot[static_cast<gtlu::Index>(k)])] +=
        vals[k];
  }
  return m;
}

std::string family_kind(const std::string& path);

std::string family_of_file(const std::string& path)
{
  const bool raw = path.ends_with("_raw.mtx");
  return family_kind(path) + (raw ? "_raw" : "");
}

std::string family_kind(const std::string& path)
{
  const auto has = [&](std::string_view s) { return path.contains(s); };
  if (has("kkt")) {
    return "real_kkt";
  }
  if (has("dae_")) {
    return "real_dae_newton";
  }
  if (has("ptdf") || has("Bred") || has("Bbus")) {
    return "real_b_ptdf";
  }
  if (has("acpf") || has("jacobian")) {
    return "real_jacobian_ac";
  }
  if (has("basis")) {
    return "real_lp_basis";
  }
  return "real_other";
}

void add_dense(std::vector<Item>& items,
               std::string name,
               std::string family,
               gal::Dense d,
               double k2 = -1.0,
               std::optional<std::vector<gal::Real>> inv = std::nullopt)
{
  Item it {
      .name = std::move(name),
      .family = std::move(family),
      .dense = std::move(d),
      .kappa2_exact = k2,
      .inverse = std::move(inv),
  };
  it.csc = gal::to_csc(it.dense);
  items.push_back(std::move(it));
}

void gallery_t0(std::vector<Item>& items)
{
  add_dense(items, "hilbert6", "hilbert", gal::hilbert(6));
  add_dense(items, "pascal8", "pascal", gal::pascal(8));
  add_dense(items,
            "laplacian50",
            "laplacian",
            gal::laplacian(50),
            gal::laplacian_kappa2(50));
  add_dense(items,
            "vander8",
            "vandermonde",
            gal::vandermonde(8, /*chebyshev=*/false));
  for (std::uint64_t s = 1; s <= 4; ++s) {
    add_dense(items,
              std::format("random30_s{}", s),
              "random",
              gal::random_dense(30, 0.0, s));
  }
  auto p = gal::prescribed(30, 1e6, gal::Spectrum::geometric, 1);
  add_dense(items,
            "prescribed30_geo_k1e6",
            "prescribed",
            std::move(p.a),
            p.kappa2,
            std::move(p.inverse));
  add_dense(items, "fool50", "fooling_hager", gal::hager_fool(50, 1e4));
}

void gallery_t2(std::vector<Item>& items)
{
  for (const int n : {20, 50, 100}) {
    for (const double th : {1e2, 1e4, 1e6}) {
      add_dense(items,
                std::format("fool{}_th{:.0e}", n, th),
                "fooling_hager",
                gal::hager_fool(n, th));
    }
  }
  for (const int n : {10, 20, 30, 40}) {
    add_dense(items, std::format("kahan{}", n), "kahan", gal::kahan(n, 1.2));
  }
  for (const double th : {1e2, 1e4, 1e6}) {
    add_dense(items,
              std::format("cline_rew_b_{:.0e}", th),
              "cline_rew",
              gal::cline_rew_b(th));
    add_dense(items,
              std::format("cline_rew_c_{:.0e}", th),
              "cline_rew",
              gal::cline_rew_c(th));
  }
  for (const int n : {10, 20, 40}) {
    add_dense(items,
              std::format("cline_rew_d{}", n),
              "cline_rew",
              gal::cline_rew_d(n));
  }
  for (int n = 4; n <= 11; ++n) {
    add_dense(items, std::format("hilbert{}", n), "hilbert", gal::hilbert(n));
  }
  for (int n = 4; n <= 14; n += 2) {
    add_dense(items,
              std::format("pascal{}", n),
              "pascal",
              gal::pascal(n),
              -1.0,
              gal::pascal_inverse(n));
  }
  for (const int n : {10, 50, 100, 200}) {
    add_dense(items,
              std::format("laplacian{}", n),
              "laplacian",
              gal::laplacian(n),
              gal::laplacian_kappa2(n));
  }
  for (const int n : {6, 10, 14, 18}) {
    add_dense(items,
              std::format("vander{}", n),
              "vandermonde",
              gal::vandermonde(n, /*chebyshev=*/false));
    add_dense(items,
              std::format("vander_cheb{}", n),
              "vandermonde",
              gal::vandermonde(n, /*chebyshev=*/true));
  }
  const std::array<std::pair<gal::Spectrum, const char*>, 5> shapes {{
      {gal::Spectrum::geometric, "geo"},
      {gal::Spectrum::arithmetic, "ari"},
      {gal::Spectrum::one_small, "small1"},
      {gal::Spectrum::one_large, "large1"},
      {gal::Spectrum::random_log, "rlog"},
  }};
  for (const auto& [shape, tag] : shapes) {
    for (const double k : {1e2, 1e4, 1e6, 1e8, 1e10, 1e12}) {
      for (const int n : {30, 60}) {
        for (std::uint64_t s = 1; s <= 2; ++s) {
          auto p = gal::prescribed(n, k, shape, (s * 131U) + 7U);
          add_dense(items,
                    std::format("pres{}_{}_k{:.0e}_s{}", n, tag, k, s),
                    "prescribed",
                    std::move(p.a),
                    p.kappa2,
                    std::move(p.inverse));
        }
      }
    }
  }
  for (std::uint64_t s = 1; s <= 60; ++s) {
    const int n = 10 + static_cast<int>((s * 37U) % 90U);
    add_dense(items,
              std::format("random{}_s{}", n, s),
              "random",
              gal::random_dense(n, 0.0, s));
  }
  for (std::uint64_t s = 1; s <= 20; ++s) {
    add_dense(items,
              std::format("rowscaled40_s{}", s),
              "row_scaled",
              gal::row_scaled(gal::random_dense(40, 0.5, s), 5.0, s + 100U));
  }
}

struct Ratio
{
  std::string estimator;
  std::string family;
  double ratio;  ///< estimate / reference
  double cost;  ///< estimator time / one solve time
  int solves;
};

template<class F>
double best_time(int reps, const F& f)
{
  double best = std::numeric_limits<double>::infinity();
  for (int r = 0; r < reps; ++r) {
    const auto t0 = Clock::now();
    f();
    best = std::min(best,
                    std::chrono::duration<double>(Clock::now() - t0).count());
  }
  return best;
}

void run_item(const Settings& st, Item& it, std::vector<Ratio>& out)
{
  const gtlu::Index n = it.csc.pattern.n;
  gtlu::Options lu_opts {
      .pivot_tolerance = 0.0,
      .pivoting = gtlu::Pivoting::threshold,
      .condition_ice = true,
  };
  // the gallery's dense matrices: classic partial pivoting; real ones:
  // the threshold LU gtopt runs (u = 0.1, BTF + minimum degree)
  if (!it.dense.a.empty()) {
    lu_opts.threshold_u = 1.0;
    lu_opts.ordering = gtlu::Ordering::natural;
  }
  auto sym = gtlu::analyze(gtlu::Backend::builtin, it.csc.pattern, lu_opts);
  if (!sym) {
    std::println("| {} | analyze failed: {} |", it.name, sym.error().message);
    return;
  }
  gtlu::Numeric lu(*sym);
  if (auto f = lu.factor(it.csc.values); !f) {
    std::println("| {} | factor failed: {} |", it.name, f.error().message);
    return;
  }
  const auto& stats = lu.stats();
  const double ice_hint = stats.last_kappa_hint;
  const double piv = stats.last_pivot_ratio > 0.0
      ? 1.0 / stats.last_pivot_ratio
      : std::numeric_limits<double>::infinity();
  // references
  gal::Reference ref;
  bool have_ref = false;
  if (n <= st.max_n) {
    if (it.dense.a.empty()) {
      it.dense = gal::from_csc(it.csc.pattern, it.csc.values);
    }
    if (it.inverse) {
      ref = gal::reference_from_inverse(it.dense, *it.inverse);
      have_ref = true;
    } else if (auto r = gal::reference(it.dense)) {
      ref = *r;
      have_ref = true;
    }
  }
  double k2ref = it.kappa2_exact;
  if (k2ref < 0.0 && n <= st.svd_max && !it.dense.a.empty()) {
    k2ref = gal::kappa2(it.dense);
  }
  // the cost unit: one solve
  const auto nn = static_cast<std::size_t>(n);
  std::vector<double> rhs(nn, 1.0);
  const double t_solve = best_time(std::max(st.reps, 5),
                                   [&]
                                   {
                                     std::ranges::fill(rhs, 1.0);
                                     if (!lu.solve(rhs)) {
                                       std::ranges::fill(rhs, 0.0);
                                     }
                                   });
  std::vector<std::pair<std::string, std::string>> row;
  const auto record =
      [&](const std::string& name, const gtlu::CondOptions& o, double reference)
  {
    std::optional<gtlu::CondEstimate> last;
    const double t = best_time(st.reps,
                               [&]
                               {
                                 auto r = gtlu::condest(lu, it.csc.values, o);
                                 if (r) {
                                   last = *r;
                                 }
                               });
    if (!last) {
      return;
    }
    const double cost = t_solve > 0.0 ? t / t_solve : 0.0;
    row.emplace_back(name, std::format("{:.3g}", last->kappa));
    // no reference: the cost is still recorded (ratio NaN)
    const bool known = reference > 0.0 && std::isfinite(reference);
    out.push_back(Ratio {
        .estimator = name,
        .family = it.family,
        .ratio = known ? last->kappa / reference
                       : std::numeric_limits<double>::quiet_NaN(),
        .cost = cost,
        .solves = last->solves,
    });
  };
  const double k1 = have_ref ? ref.kappa1 : -1.0;
  record("kappa1_hager", {.estimator = gtlu::NormEstimator::hager}, k1);
  // t = 1 is Hager–Higham itself
  for (const int t : {2, 3, 4}) {
    record(std::format("kappa1_block{}", t),
           {.estimator = gtlu::NormEstimator::block, .block_size = t},
           k1);
  }
  record("kappainf_block2",
         {.norm = gtlu::CondNorm::inf},
         have_ref ? ref.kappa_inf : -1.0);
  record("skeel_block2",
         {.norm = gtlu::CondNorm::inf, .kind = gtlu::CondKind::skeel},
         have_ref ? ref.skeel : -1.0);
  // how gtlu's equilibration changes κ1 (no reference: printed only)
  record("kappa1_block2_equilibrated", {.equilibrate = true}, -1.0);
  record("kappa2_lanczos12", {.norm = gtlu::CondNorm::two}, k2ref);
  record(
      "kappa2_lanczos30",
      {.norm = gtlu::CondNorm::two, .lanczos_steps = 30, .lanczos_tol = 1e-6},
      k2ref);
  if (k2ref > 0.0) {
    for (const auto& [name, v] : {std::pair {"ice_hint", ice_hint},
                                  std::pair {"ice_u", stats.last_ice_kappa_u},

                                  std::pair {"pivot_ratio", piv}})
    {
      if (v > 0.0) {
        out.push_back(Ratio {
            .estimator = name,
            .family = it.family,
            .ratio = v / k2ref,
            .cost = 0.0,
            .solves = 0,
        });
      }
    }
  }
  if (st.verbose) {
    std::string cols;
    for (const auto& [k, v] : row) {
      cols += std::format(" {}={}", k, v);
    }
    std::println(
        "| {} | {} | n={} | kappa1_ref={:.3g} kappainf_ref={:.3g} "
        "skeel_ref={:.3g} kappa2_ref={:.3g} ice_hint={:.3g} "
        "pivot_ratio={:.3g} |{} |",
        it.name,
        it.family,
        n,
        k1,
        have_ref ? ref.kappa_inf : -1.0,
        have_ref ? ref.skeel : -1.0,
        k2ref,
        ice_hint,
        piv,
        cols);
  }
}

/// An integer option value, `dflt` when absent or not a number.
int int_arg(const char* v, int dflt)
{
  if (v == nullptr) {
    return dflt;
  }
  int out = dflt;
  const std::string_view sv(v);
  const auto [p, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc {} && p == sv.data() + sv.size() ? out : dflt;
}

double median(std::vector<double> v)
{
  if (v.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::ranges::sort(v);
  const auto m = v.size() / 2;
  return v.size() % 2 == 1 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

void summary(const std::vector<Ratio>& rs)
{
  std::map<std::pair<std::string, std::string>, std::vector<const Ratio*>> by;
  std::map<std::string, std::vector<const Ratio*>> by_est;
  for (const auto& r : rs) {
    by[{r.estimator, r.family}].push_back(&r);
    by_est[r.estimator].push_back(&r);
  }
  const auto line = [](const std::string& est,
                       const std::string& fam,
                       const std::vector<const Ratio*>& v)
  {
    std::vector<double> ratios;
    std::vector<double> costs;
    std::vector<double> solves;
    double worst = 1.0;
    int off10 = 0;
    for (const auto* r : v) {
      costs.push_back(r->cost);
      solves.push_back(r->solves);
      if (!std::isfinite(r->ratio) || r->ratio <= 0.0) {
        continue;  // no reference: cost only
      }
      ratios.push_back(r->ratio);
      // the worst: farthest from 1 in log scale
      if (std::abs(std::log(r->ratio)) > std::abs(std::log(worst))) {
        worst = r->ratio;
      }
      off10 += (r->ratio < 0.1 || r->ratio > 10.0) ? 1 : 0;
    }
    std::println(
        "| {} | {} | {} | {:.3f} | {:.3g} | {:.0f} % | {:.1f} | {:.0f} |",
        est,
        fam,
        ratios.size(),
        median(ratios),
        worst,
        ratios.empty() ? 0.0
                       : 100.0 * off10 / static_cast<double>(ratios.size()),
        median(costs),
        median(solves));
  };
  std::println();
  std::println(
      "| estimator | family | N | median est/true | worst | > 10x off | "
      "cost (solves, time) | solves |");
  std::println("|---|---|---:|---:|---:|---:|---:|---:|");
  for (const auto& [key, v] : by) {
    line(key.first, key.second, v);
  }
  std::println();
  std::println(
      "| estimator | all families | N | median est/true | worst | "
      "> 10x off | cost (solves, time) | solves |");
  std::println("|---|---|---:|---:|---:|---:|---:|---:|");
  for (const auto& [est, v] : by_est) {
    line(est, "all", v);
  }
}

}  // namespace

int cond_bench_main(int argc, char** argv)
{
  Settings st;
  for (int i = 0; i < argc; ++i) {
    const std::string_view a = argv[i];  // NOLINT
    const auto next = [&]
    { return i + 1 < argc ? argv[++i] : nullptr; };  // NOLINT
    if (a == "T0" || a == "T1" || a == "T2") {
      st.tier = a;
    } else if (a == "--reps") {
      const char* v = next();
      st.reps = std::max(1, int_arg(v, st.reps));
    } else if (a == "--max-n") {
      const char* v = next();
      st.max_n = int_arg(v, st.max_n);
    } else if (a == "--svd-max") {
      const char* v = next();
      st.svd_max = int_arg(v, st.svd_max);
    } else if (a == "--verbose" || a == "-v") {
      st.verbose = true;
    } else {
      st.files.emplace_back(a);
    }
  }
  std::vector<Item> items;
  if (st.tier == "T0") {
    gallery_t0(items);
  } else if (st.tier == "T2") {
    gallery_t2(items);
  }
  for (const auto& f : st.files) {
    auto m = read_mtx(f);
    if (!m) {
      std::println(
          stderr, "skipped (not a coordinate real square .mtx): {}", f);
      continue;
    }
    if (st.tier == "T1" && m->pattern.n > st.max_n) {
      // no exact reference: still timed, no ratio
    }
    Item it {
        .name = f.substr(f.find_last_of('/') + 1),
        .family = family_of_file(f),
        .csc = std::move(*m),
    };
    items.push_back(std::move(it));
  }
  std::println("gtopt-lu {} condition estimators, tier {}, {} matrices",
               gtlu::version(),
               st.tier,
               items.size());
  std::vector<Ratio> ratios;
  for (auto& it : items) {
    run_item(st, it, ratios);
  }
  summary(ratios);
  return 0;
}

}  // namespace gtlu_cond_bench
