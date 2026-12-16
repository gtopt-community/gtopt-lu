// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_svd_ref.cpp
 * @brief     SVD ground truth for the gtlu benchmark: kappa2_ref /
 *            rank_ref of the suite index (cached in the results dir) and
 *            the SVD-referenced study tables
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 *   gtlu_svd_ref ref --index FILE [--results DIR] [--dense-max N]
 *                    [--store-max N] [--write-index OUT] [--force]
 *   gtlu_svd_ref study [all|condest|sweep|rank|pinv|noise] [--json OUT]
 *
 * `ref`: every matrix of the index (a "path" to a Matrix Market file,
 * "${VAR}" expanded, or a generator "svd": the prescribed-spectrum
 * family) gets κ2 and the numerical rank from the dense Jacobi SVD
 * (n <= --dense-max, default 2000) or, above, κ2 from Lanczos
 * bidiagonalisation on A and A^-1 (gtlu LU).  Each result is cached as
 * <results>/svd_ref/<name>.json with a hash of the matrix, recomputed
 * only when the matrix changes (or --force).  Results dir:
 * --results, else $GTLU_BENCH_RESULTS, else ~/tmp/gtlu-bench-results —
 * never the repository.  --write-index writes a copy of the index with
 * "kappa2_ref" and "rank_ref" on the entries of n <= --store-max
 * (default 300), the only ones worth storing in the index itself.
 * Generators other than "svd" belong to the bench's own loader and are
 * listed as skipped.
 *
 * `study`: the tables of bench/support/svd_study.hpp (condest against
 * κ1 / κ2, accuracy against κ, rank detection, pseudo-inverse,
 * perturbation bounds), as Markdown on stdout and optionally JSON.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <gtlu/dense_svd.hpp>
#include <gtlu/partial_svd.hpp>
#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#include "support/svd_cases.hpp"
#include "support/svd_mtx.hpp"
#include "support/svd_study.hpp"

namespace
{

namespace fs = std::filesystem;
using gtlu_svd::Index;
using nlohmann::json;

constexpr double eps = std::numeric_limits<double>::epsilon();

void usage()
{
  std::println(stderr,
               "usage:\n"
               "  gtlu_svd_ref ref --index FILE [--results DIR] "
               "[--dense-max N] [--store-max N]\n"
               "                   [--write-index OUT] [--force]\n"
               "  gtlu_svd_ref study [all|condest|sweep|rank|pinv|noise] "
               "[--json OUT]");
}

/// JSON number, or null for NaN / Inf (JSON has neither).
[[nodiscard]] json num(double v)
{
  return std::isfinite(v) ? json(v) : json(nullptr);
}

[[nodiscard]] std::string_view status_name(gtlu::Status s)
{
  switch (s) {
    case gtlu::Status::ok:
      return "ok";
    case gtlu::Status::singular:
      return "singular";
    case gtlu::Status::tiny_pivot:
      return "tiny_pivot";
    case gtlu::Status::invalid:
      return "invalid";
    case gtlu::Status::unavailable:
      return "unavailable";
    case gtlu::Status::out_of_memory:
      return "out_of_memory";
    case gtlu::Status::failed:
      return "failed";
    case gtlu::Status::growth:
      return "growth";
    case gtlu::Status::invalid_value:
      return "invalid_value";
    case gtlu::Status::not_positive_definite:
      return "not_positive_definite";
  }
  return "?";
}

// ---- ref ----

/// FNV-1a 64 over the dimensions and the entries (row, col, value bits).
[[nodiscard]] std::uint64_t matrix_hash(const gtlu_svd::Sparse& s)
{
  std::uint64_t h = 0xcbf29ce484222325ULL;
  const auto mix = [&h](std::uint64_t v)
  {
    for (int k = 0; k < 8; ++k) {
      h ^= (v >> (8U * static_cast<unsigned>(k))) & 0xFFU;
      h *= 0x100000001b3ULL;
    }
  };
  mix(static_cast<std::uint64_t>(s.rows));
  mix(static_cast<std::uint64_t>(s.cols));
  for (const auto& e : s.entries) {
    mix(static_cast<std::uint64_t>(e.row));
    mix(static_cast<std::uint64_t>(e.col));
    std::uint64_t bits = 0;
    static_assert(sizeof bits == sizeof e.value);
    std::memcpy(&bits, &e.value, sizeof bits);
    mix(bits);
  }
  return h;
}

[[nodiscard]] std::string safe_name(std::string_view name)
{
  std::string out;
  for (const char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
    out += ok ? c : '_';
  }
  return out;
}

/// "${VAR}/x" relative to the index dir; nullopt when VAR is unset.
[[nodiscard]] std::optional<fs::path> expand(const fs::path& base,
                                             const std::string& path)
{
  std::string out;
  for (std::size_t i = 0; i < path.size();) {
    if (path.compare(i, 2, "${") == 0) {
      const auto end = path.find('}', i);
      if (end == std::string::npos) {
        return std::nullopt;
      }
      const std::string var = path.substr(i + 2, end - i - 2);
      const char* val =
          std::getenv(var.c_str());  // NOLINT(concurrency-mt-unsafe)
      if (val == nullptr || *val == '\0') {
        return std::nullopt;
      }
      out += val;
      i = end + 1;
    } else {
      out += path[i++];
    }
  }
  const fs::path p(out);
  return p.is_absolute() ? p : base / p;
}

/// The matrix of an index entry, or why it was skipped.
[[nodiscard]] std::variant<gtlu_svd::Sparse, std::string> load_entry(
    const json& e, const fs::path& base)
{
  if (e.contains("path")) {
    const auto p = expand(base, e.at("path").get<std::string>());
    if (!p) {
      return std::string("path variable unset");
    }
    if (!fs::exists(*p)) {
      return std::format("missing {}", p->string());
    }
    return gtlu_svd::read_mtx(*p);
  }
  if (e.contains("generator")) {
    const auto& g = e.at("generator");
    const auto name = g.value("name", std::string {});
    if (name != "svd") {
      return std::format("generator '{}' belongs to the bench loader", name);
    }
    gtlu_svd::SvdCase c;
    c.name = e.value("name", std::string {});
    c.n = g.value("size", 100);
    c.kappa = g.value("kappa", 1e6);
    const auto sp = gtlu_svd::parse_spectrum(
        g.value("spectrum", std::string {"geometric"}));
    if (!sp) {
      return std::string("unknown spectrum");
    }
    c.spectrum = *sp;
    c.rank = g.value("rank", -1);
    c.levels = g.value("levels", 2);
    c.seed = g.value("seed", std::uint64_t {1});
    return gtlu_svd::make_case(c);
  }
  return std::string("no path and no generator");
}

struct RefOptions
{
  fs::path index;
  fs::path results;
  Index dense_max {2000};
  Index store_max {300};
  std::optional<fs::path> write_index;
  bool force {false};
};

/// condest after a threshold-pivoting factor (square only); -1 none.
[[nodiscard]] double condest_of(const gtlu_svd::Square& q)
{
  // the default pivot_tolerance (relative 1e-12), not the studies' 0: a
  // roundoff pivot must make the matrix singular
  auto opts = gtlu_svd::threshold_options();
  opts.pivot_tolerance = gtlu::Options {}.pivot_tolerance;
  auto sym = gtlu::analyze(gtlu::Backend::builtin, q.pattern, opts);
  if (!sym) {
    return -1.0;
  }
  gtlu::Numeric lu(*sym);
  if (!lu.factor(q.values)) {
    return -1.0;
  }
  auto c = lu.condest(q.values);
  return c ? *c : -1.0;
}

[[nodiscard]] json compute_ref(const gtlu_svd::Sparse& s, Index dense_max)
{
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  json r;
  r["rows"] = s.rows;
  r["cols"] = s.cols;
  r["nnz"] = s.entries.size();
  const bool square = s.rows == s.cols;
  const Index nmax = std::max(s.rows, s.cols);
  if (nmax <= dense_max) {
    const auto d = gtlu_svd::to_dense(s);
    // square: U and V too, for κ1 = ‖A‖1 ‖V Σ^-1 U^T‖1 (one SVD)
    auto svd = gtlu::dense_svd(d.rows,
                               d.cols,
                               d.a,
                               {
                                   .compute_u = square,
                                   .compute_v = square,
                               });
    if (!svd) {
      r["error"] = svd.error().message;
      return r;
    }
    r["method"] = "dense_jacobi";
    r["sigma_max"] = num(svd->sigma_max());
    r["sigma_min"] = num(svd->sigma_min());
    r["kappa2_ref"] = num(svd->kappa2());
    r["rank_ref"] = svd->rank();
    r["rank_tol"] = svd->rank_tolerance();
    r["sweeps"] = svd->sweeps;
    r["sigma"] = svd->sigma;
    if (square) {
      r["kappa1_ref"] = num(gtlu_svd::kappa1_from_svd(d, *svd));
    }
  } else if (square) {
    const auto q = gtlu_svd::to_square(s);
    auto est = gtlu::kappa2_estimate(q.pattern, q.values);
    if (!est) {
      r["error"] = est.error().message;
      return r;
    }
    r["method"] = "lanczos_lu";
    r["sigma_max"] = num(est->largest.sigma);
    r["sigma_min"] = num(est->smallest.sigma);
    r["kappa2_ref"] = num(est->kappa2);
    r["lanczos_steps"] = {est->largest.steps, est->smallest.steps};
    r["lanczos_converged"] = est->largest.converged && est->smallest.converged;
    // full rank when σ_min clears the tolerance by a margin (the
    // estimate is an upper bound of σ_min); otherwise unknown
    const double tol = static_cast<double>(nmax) * eps * est->largest.sigma;
    r["singular"] = est->singular;
    r["kappa2_lower_bound"] = num(est->kappa2_lower_bound);
    if (est->singular) {
      r["rank_ref"] = nullptr;
      r["kappa2_ref"] = nullptr;
    } else if (est->ill_conditioned) {
      // a pivot under the relative tolerance: κ2 ≳ 1/τ, rank unknown
      r["rank_ref"] = nullptr;
      r["kappa2_ref"] = nullptr;
      r["ill_conditioned"] = true;
    } else if (est->smallest.sigma > 10.0 * tol) {
      r["rank_ref"] = nmax;
    } else {
      r["rank_ref"] = nullptr;
      r["rank_note"] = "sigma_min at the rank tolerance: not decided";
    }
  } else {
    r["error"] = "rectangular above --dense-max: no reference";
    return r;
  }
  if (square) {
    const double c = condest_of(gtlu_svd::to_square(s));
    r["condest"] = c >= 0.0 ? num(c) : json(nullptr);
  }
  r["seconds"] = std::chrono::duration<double>(Clock::now() - t0).count();
  return r;
}

int run_ref(const RefOptions& o)
{
  std::ifstream in(o.index);
  if (!in) {
    std::println(stderr, "cannot open {}", o.index.string());
    return 2;
  }
  json index = json::parse(in);
  const fs::path base = o.index.parent_path();
  const fs::path cache_dir = o.results / "svd_ref";
  fs::create_directories(cache_dir);
  std::println(
      "| name | n | nnz | method | kappa2_ref | rank_ref | "
      "condest | condest/kappa1 | condest/kappa2 | cached |");
  std::println("|---|---|---|---|---|---|---|---|---|---|");
  for (auto& e : index.at("matrices")) {
    const auto name = e.value("name", std::string {"?"});
    auto m = load_entry(e, base);
    if (m.index() == 1) {
      std::println(stderr, "skip {}: {}", name, std::get<1>(m));
      continue;
    }
    const auto& s = std::get<0>(m);
    const auto hash = std::format("{:016x}", matrix_hash(s));
    const fs::path cache = cache_dir / (safe_name(name) + ".json");
    json ref;
    bool cached = false;
    if (!o.force && fs::exists(cache)) {
      std::ifstream cin(cache);
      json old = json::parse(cin, nullptr, false);
      if (!old.is_discarded() && old.value("hash", std::string {}) == hash
          && old.value("dense_max", -1) == o.dense_max)
      {
        ref = std::move(old);
        cached = true;
      }
    }
    if (!cached) {
      ref = compute_ref(s, o.dense_max);
      ref["name"] = name;
      ref["hash"] = hash;
      ref["dense_max"] = o.dense_max;
      std::ofstream out(cache);
      out << ref.dump(1) << '\n';
    }
    const auto get = [&ref](const char* k)
    {
      return ref.contains(k) && ref.at(k).is_number()
          ? ref.at(k).get<double>()
          : std::numeric_limits<double>::quiet_NaN();
    };
    const double k2 = get("kappa2_ref");
    const double k1 = get("kappa1_ref");
    const double ce = get("condest");
    std::println(
        "| {} | {} | {} | {} | {:.3e} | {} | {:.3e} | {:.3f} | "
        "{:.3f} | {} |",
        name,
        s.rows,
        s.entries.size(),
        ref.value("method", std::string {"-"}),
        k2,
        ref.contains("rank_ref") && ref.at("rank_ref").is_number()
            ? std::to_string(ref.at("rank_ref").get<Index>())
            : std::string {"-"},
        ce,
        ce / k1,
        ce / k2,
        cached ? "yes" : "no");
    if (s.rows <= o.store_max && s.cols <= o.store_max) {
      e["kappa2_ref"] =
          ref.contains("kappa2_ref") ? ref.at("kappa2_ref") : json(nullptr);
      e["rank_ref"] =
          ref.contains("rank_ref") ? ref.at("rank_ref") : json(nullptr);
    }
  }
  if (o.write_index) {
    std::ofstream out(*o.write_index);
    out << index.dump(1) << '\n';
  }
  return 0;
}

// ---- study ----

void print_condest(json& js)
{
  const auto rows = gtlu_svd::condest_study();
  std::println("\n### condest (Hager–Higham, gtlu) against the true κ\n");
  std::println(
      "| family | matrix | n | κ1 | κ2 | condest | condest/κ1 | "
      "condest/κ2 |");
  std::println("|---|---|---|---|---|---|---|---|");
  for (const auto& r : rows) {
    std::println(
        "| {} | {} | {} | {:.3e} | {:.3e} | {:.3e} | {:.4f} | "
        "{:.4f} |",
        r.family,
        r.name,
        r.n,
        r.kappa1,
        r.kappa2,
        r.condest,
        r.ratio1(),
        r.ratio2());
    js["condest"].push_back({{"family", r.family},
                             {"name", r.name},
                             {"n", r.n},
                             {"kappa1", num(r.kappa1)},
                             {"kappa2", num(r.kappa2)},
                             {"condest", num(r.condest)},
                             {"ok", r.ok}});
  }
}

void print_sweep(json& js)
{
  const auto rows = gtlu_svd::kappa_sweep();
  std::println("\n### accuracy against κ (‖x − x_true‖2 / ‖x_true‖2)\n");
  // one table per problem: rows κ, columns methods
  for (const std::string problem : {"square", "lsq_zero_res", "lsq_res"}) {
    std::vector<std::string> methods;
    for (const auto& r : rows) {
      if (r.problem == problem
          && std::ranges::find(methods, r.method) == methods.end())
      {
        methods.push_back(r.method);
      }
    }
    std::print("\n{}\n\n| κ | κ2 ref |", problem);
    for (const auto& m : methods) {
      std::print(" {} |", m);
    }
    std::print("\n|---|---|");
    for (std::size_t i = 0; i < methods.size(); ++i) {
      std::print("---|");
    }
    std::println("");
    double last = -1.0;
    for (const auto& r : rows) {
      if (r.problem != problem || r.kappa == last) {
        continue;
      }
      last = r.kappa;
      std::print("| {:.0e} | {:.2e} |", r.kappa, r.kappa_ref);
      for (const auto& m : methods) {
        for (const auto& q : rows) {
          if (q.problem == problem && q.kappa == r.kappa && q.method == m) {
            if (q.ok) {
              std::print(" {:.1e} |", q.error);
            } else {
              std::print(" fail{} |",
                         q.status == gtlu::Status::ok
                             ? std::string {}
                             : ":" + std::string(status_name(q.status)));
            }
          }
        }
      }
      std::println("");
    }
  }
  for (const auto& r : rows) {
    js["sweep"].push_back({{"kappa", r.kappa},
                           {"kappa_ref", num(r.kappa_ref)},
                           {"problem", r.problem},
                           {"method", r.method},
                           {"ok", r.ok},
                           {"status", std::string(status_name(r.status))},
                           {"error", num(r.error)}});
  }
}

void print_rank(json& js)
{
  const auto rows = gtlu_svd::rank_study();
  std::println("\n### rank detection (n = {})\n", rows.front().n);
  std::println(
      "| matrix | true | SVD | QRCP | SVD @1e-12 | LU static | "
      "LU threshold | LU perturb (count) | pivot ratio | "
      "SVD @sqrt(n eps) | Chol(AᵀA) |");
  std::println("|---|---|---|---|---|---|---|---|---|---|---|");
  for (const auto& r : rows) {
    std::println(
        "| {} | {} | {} | {} | {} | {} | {} | {} ({}) | {:.1e} | {} "
        "| {} |",
        r.name,
        r.rank_true,
        r.rank_svd,
        r.rank_qrcp,
        r.rank_svd_lu_tol,
        status_name(r.lu_static),
        status_name(r.lu_threshold),
        status_name(r.lu_perturb_status),
        r.lu_perturbed,
        r.pivot_ratio,
        r.rank_svd_chol_tol,
        r.rank_chol);
    js["rank"].push_back(
        {{"name", r.name},
         {"rank_true", r.rank_true},
         {"rank_svd", r.rank_svd},
         {"rank_svd_lu_tol", r.rank_svd_lu_tol},
         {"rank_svd_chol_tol", r.rank_svd_chol_tol},
         {"rank_qrcp", r.rank_qrcp},
         {"rank_chol", r.rank_chol},
         {"lu_static", std::string(status_name(r.lu_static))},
         {"lu_threshold", std::string(status_name(r.lu_threshold))},
         {"lu_perturb", std::string(status_name(r.lu_perturb_status))},
         {"lu_perturbed", r.lu_perturbed},
         {"pivot_ratio", num(r.pivot_ratio)}});
  }
}

void print_pinv(json& js)
{
  const auto rows = gtlu_svd::pinv_study();
  std::println("\n### pseudo-inverse / minimum-norm least squares\n");
  std::println("| case | rank | method | ‖x − x⁺‖/‖x⁺‖ | residual gap |");
  std::println("|---|---|---|---|---|");
  for (const auto& r : rows) {
    std::println("| {} | {} | {} | {} | {} |",
                 r.name,
                 r.rank,
                 r.method,
                 r.ok ? std::format("{:.1e}", r.error) : "fail",
                 r.ok ? std::format("{:.1e}", r.residual_gap) : "-");
    js["pinv"].push_back({{"name", r.name},
                          {"rank", r.rank},
                          {"method", r.method},
                          {"ok", r.ok},
                          {"error", num(r.error)},
                          {"residual_gap", num(r.residual_gap)}});
  }
}

void print_noise(json& js)
{
  const auto rows = gtlu_svd::noise_study();
  std::println("\n### perturbation bounds under noise\n");
  std::println(
      "| κ | ε_A | ε_b | observed (2) | first order (SVD) | "
      "κ2 bound | κ1 bound (condest) | observed (∞) | Skeel (∞) | "
      "rounding |");
  std::println("|---|---|---|---|---|---|---|---|---|---|");
  for (const auto& r : rows) {
    std::println(
        "| {:.0e} | {:.0e} | {:.0e} | {:.2e} | {:.2e} | {:.2e} | "
        "{:.2e} | {:.2e} | {:.2e} | {:.1e} |",
        r.kappa,
        r.eps_a,
        r.eps_b,
        r.observed,
        r.first_order,
        r.bound2,
        r.bound1,
        r.observed_inf,
        r.skeel,
        r.rounding);
    js["noise"].push_back({{"kappa", r.kappa},
                           {"eps_a", r.eps_a},
                           {"eps_b", r.eps_b},
                           {"observed", num(r.observed)},
                           {"observed_inf", num(r.observed_inf)},
                           {"first_order", num(r.first_order)},
                           {"skeel", num(r.skeel)},
                           {"bound2", num(r.bound2)},
                           {"bound1", num(r.bound1)},
                           {"rounding", num(r.rounding)}});
  }
}

int run_study(const std::string& which, const std::optional<fs::path>& out)
{
  json js;
  const bool all = which == "all";
  if (all || which == "condest") {
    print_condest(js);
  }
  if (all || which == "sweep") {
    print_sweep(js);
  }
  if (all || which == "rank") {
    print_rank(js);
  }
  if (all || which == "pinv") {
    print_pinv(js);
  }
  if (all || which == "noise") {
    print_noise(js);
  }
  if (js.is_null()) {
    usage();
    return 2;
  }
  if (out) {
    std::ofstream f(*out);
    f << js.dump(1) << '\n';
  }
  return 0;
}

[[nodiscard]] fs::path default_results()
{
  if (const char* r =
          std::getenv("GTLU_BENCH_RESULTS");  // NOLINT(concurrency-mt-unsafe)
      r != nullptr && *r != '\0')
  {
    return r;
  }
  const char* home = std::getenv("HOME");  // NOLINT(concurrency-mt-unsafe)
  return fs::path(home != nullptr ? home : ".") / "tmp" / "gtlu-bench-results";
}

int run(const std::vector<std::string>& args)
{
  {
    if (args.empty()) {
      usage();
      return 2;
    }
    if (args[0] == "study") {
      std::string which = "all";
      std::optional<fs::path> out;
      for (std::size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--json" && i + 1 < args.size()) {
          out = args[++i];
        } else {
          which = args[i];
        }
      }
      return run_study(which, out);
    }
    if (args[0] == "ref") {
      RefOptions o;
      o.results = default_results();
      for (std::size_t i = 1; i < args.size(); ++i) {
        const auto& a = args[i];
        const bool has = i + 1 < args.size();
        if (a == "--index" && has) {
          o.index = args[++i];
        } else if (a == "--results" && has) {
          o.results = args[++i];
        } else if (a == "--dense-max" && has) {
          o.dense_max = std::stoi(args[++i]);
        } else if (a == "--store-max" && has) {
          o.store_max = std::stoi(args[++i]);
        } else if (a == "--write-index" && has) {
          o.write_index = args[++i];
        } else if (a == "--force") {
          o.force = true;
        } else {
          usage();
          return 2;
        }
      }
      if (o.index.empty()) {
        usage();
        return 2;
      }
      return run_ref(o);
    }
    usage();
    return 2;
  }
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return run(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception& e) {
    std::ignore = std::fputs("gtlu_svd_ref: ", stderr);
    std::ignore = std::fputs(e.what(), stderr);
    std::ignore = std::fputs("\n", stderr);
  } catch (...) {
    std::ignore = std::fputs("gtlu_svd_ref: unknown exception\n", stderr);
  }
  return 1;
}
