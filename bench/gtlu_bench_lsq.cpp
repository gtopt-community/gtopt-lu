// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_bench_lsq.cpp
 * @brief     The rectangular-matrix benchmark: least squares (tall),
 *            minimum norm (wide), rank, basis selection and null space,
 *            with QR, the rectangular LU and the LU routes of A^T A and
 *            [I A; A^T 0]
 *
 *   gtlu_bench_lsq [--index FILE] [--suite T0|T1|T2] [--reps N]
 *                  [--json OUT] [--filter SUBSTRING]
 *
 * The index (bench/suites/lsq_index.json, the format of the gtlu_bench
 * index with "kind": "lsq") lists the cases; tiers are cumulative.  Each
 * entry: "name", "tier", "family", "kind": "lsq", "shape": "tall" |
 * "wide", "m", "n" (checked when given), "task": "lsq" | "min_norm" |
 * "rank" | "basis_select" | "null_space", "factor": a route name or a
 * list ("qr", "csne", "normal_lu", "augmented_lu", "peters_wilkinson",
 * "rect_lu"), "noise": true for the Wedin grid, and either "generator"
 * (synthetic) or "source" (a Bbus / Bred Matrix Market file or an MPS
 * file, "${VAR}" expanded; an entry whose variable is unset is skipped).
 *
 * Verdicts (docs of gtlu_bench_spec, c·eps floor c = 1e3): PASS within
 * the bound of the route, WARN for a route that reports its own failure
 * or loses the digits its conditioning predicts (normal equations), FAIL
 * for a wrong rank, a non-finite result, a QR / rect LU failure, a
 * singular selected basis or a null space with A N != 0.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/rect_lu.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>
#include <nlohmann/json.hpp>

#include "lsq/lsq_cases.hpp"

namespace
{

using gtlu::Index;
using gtlu_lsq::Rect;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr double k_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] std::size_t ux(Index i)
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] double secs(Clock::time_point t0)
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

/// "${VAR}" expansion; nullopt when a variable is unset
[[nodiscard]] std::optional<std::string> expand(const std::string& s)
{
  static const std::regex var(R"(\$\{([A-Za-z_][A-Za-z0-9_]*)\})");
  std::string out;
  auto it = std::sregex_iterator(s.begin(), s.end(), var);
  std::size_t last = 0;
  for (; it != std::sregex_iterator(); ++it) {
    const char* v = std::getenv((*it)[1].str().c_str());
    if (v == nullptr || *v == '\0') {
      return std::nullopt;
    }
    out += s.substr(last, static_cast<std::size_t>(it->position()) - last);
    out += v;
    last = static_cast<std::size_t>(it->position() + it->length());
  }
  return out + s.substr(last);
}

struct Verdict
{
  std::string verdict {"PASS"};
  std::string threshold {};
  void raise(const std::string& v, const std::string& why)
  {
    const auto rank = [](const std::string& x)
    {
      if (x == "FAIL") {
        return 2;
      }
      return x == "WARN" ? 1 : 0;
    };
    if (rank(v) > rank(verdict)) {
      verdict = v;
      threshold = why;
    }
  }
};

[[nodiscard]] std::optional<Rect> build(const json& e, std::string& why)
{
  if (e.contains("generator")) {
    const auto& g = e["generator"];
    const std::string name = g.value("name", "");
    const int size = g.value("size", 10);
    const auto seed = g.value("seed", 1U);
    const double param = g.value("param", 1.0);
    if (name == "lauchli") {
      return gtlu_lsq::lauchli(size, param);
    }
    if (name == "random_tall") {
      return gtlu_lsq::random_tall(2 * size, size, 4, seed);
    }
    if (name == "random_wide") {
      return gtlu_lsq::transposed(
          gtlu_lsq::random_tall(2 * size, size, 4, seed));
    }
    if (name == "se" || name == "incidence" || name == "branch_flow"
        || name == "se_tie")
    {
      const auto gr = name == "se_tie"
          ? gtlu_lsq::two_area_grid(size / 2, size / 4, param, seed)
          : gtlu_lsq::synthetic_grid(size, size / 2, seed);
      if (name == "incidence") {
        return gtlu_lsq::incidence(gr);
      }
      if (name == "branch_flow") {
        return gtlu_lsq::branch_flow(gr);
      }
      return gtlu_lsq::se_jacobian(gr);
    }
    if (name == "dupcol") {
      const auto a = gtlu_lsq::random_tall(2 * size, size, 4, seed);
      return gtlu_lsq::duplicate_column(a, 1, size / 2);
    }
    if (name == "duprow") {
      const auto a = gtlu_lsq::random_tall(2 * size, size, 4, seed);
      return gtlu_lsq::transposed(gtlu_lsq::duplicate_column(a, 1, size / 2));
    }
    why = "unknown generator " + name;
    return std::nullopt;
  }
  if (e.contains("source")) {
    const auto& s = e["source"];
    const auto path = expand(s.value("path", ""));
    if (!path) {
      why = "variable unset";
      return std::nullopt;
    }
    if (!std::filesystem::exists(*path)) {
      why = "missing " + *path;
      return std::nullopt;
    }
    const std::string build_kind = s.value("build", "matrix");
    if (build_kind == "lp") {
      return gtlu_lsq::lp_from_mps(*path, s.value("slacks", false));
    }
    if (build_kind == "stacked") {
      const auto sq = gtlu_lsq::read_mtx(*path);
      if (!sq) {
        why = "unreadable";
        return std::nullopt;
      }
      return gtlu_lsq::stacked(*sq, sq->m / 3, 1);
    }
    const auto g = gtlu_lsq::graph_from_mtx(*path);
    if (!g) {
      why = "unreadable";
      return std::nullopt;
    }
    if (build_kind == "incidence") {
      return gtlu_lsq::incidence(*g);
    }
    if (build_kind == "branch_flow") {
      return gtlu_lsq::branch_flow(*g);
    }
    return gtlu_lsq::se_jacobian(*g);
  }
  why = "no generator / source";
  return std::nullopt;
}

[[nodiscard]] std::vector<std::string> factors_of(const json& e)
{
  std::vector<std::string> out;
  if (!e.contains("factor")) {
    out.emplace_back("qr");
  } else if (e["factor"].is_array()) {
    for (const auto& f : e["factor"]) {
      out.push_back(f.get<std::string>());
    }
  } else {
    out.push_back(e["factor"].get<std::string>());
  }
  return out;
}

[[nodiscard]] std::vector<double> random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = u(rng);
  }
  return v;
}

/// One least-squares route, `reps` timed runs; the accuracy of the last.
[[nodiscard]] json run_lsq(const Rect& a,
                           const std::optional<gtlu_lsq::Svd>& svd,
                           const std::string& factor,
                           int reps,
                           bool noise)
{
  json r;
  r["factor"] = factor;
  Verdict v;
  const auto route = gtlu_lsq::parse_route(factor);
  if (!route) {
    r["verdict"] = "FAIL";
    r["threshold"] = "unknown factor";
    return r;
  }
  const auto xt = random_vec(ux(a.n), 3);
  const auto b = gtlu_lsq::apply(a, xt);  // consistent: x_true exact
  std::vector<double> ta;
  std::vector<double> tf;
  std::vector<double> ts;
  gtlu_lsq::RouteResult res;
  for (int k = 0; k < reps; ++k) {
    res = gtlu_lsq::solve_route(a, b, *route, /*basic=*/true);
    ta.push_back(res.analyze_s);
    tf.push_back(res.factor_s);
    ts.push_back(res.solve_s);
  }
  r["analyze_s"] = median(ta);
  r["factor_s"] = median(tf);
  r["solve_s"] = median(ts);
  r["bytes"] = res.bytes;
  r["fill"] = res.fill;
  r["fill_ratio"] = static_cast<double>(res.fill)
      / std::max<double>(1.0, static_cast<double>(a.pattern.nnz()));
  r["ok"] = res.ok;
  if (!res.ok) {
    r["failure"] = res.failure;
    const bool must = *route == gtlu_lsq::Route::qr
        || *route == gtlu_lsq::Route::csne
        || *route == gtlu_lsq::Route::peters_wilkinson;
    v.raise(must ? "FAIL" : "WARN", "factor / solve failed: " + res.failure);
    r["verdict"] = v.verdict;
    r["threshold"] = v.threshold;
    return r;
  }
  const bool full = svd ? svd->rank() == a.n : res.rank < 0 || res.rank == a.n;
  const auto q =
      gtlu_lsq::quality(a, b, res.x, full ? &xt : nullptr, a.n <= 400);
  const double kappa = svd ? svd->kappa() : res.kappa_route;
  r["fwd_err"] = q.fwd;
  r["opt"] = q.opt;
  r["resid"] = q.resid;
  r["kw"] = q.kw;
  r["kappa"] = kappa;
  r["kappa_route"] = res.kappa_route;
  r["accurate"] = res.accurate;
  if (res.rank >= 0) {
    r["rank"] = res.rank;
  }
  if (!std::ranges::all_of(res.x, [](double x) { return std::isfinite(x); })) {
    v.raise("FAIL", "non-finite x");
  } else if (full && kappa > 0.0) {
    const double bound = std::min(1.0, 1e3 * k_eps * kappa);
    if (!(q.fwd <= bound)) {
      const bool expected = *route == gtlu_lsq::Route::normal_lu
          || *route == gtlu_lsq::Route::peters_wilkinson || !res.accurate;
      v.raise(expected ? "WARN" : "FAIL",
              "fwd_err above 1e3 eps κ"
                  + std::string(expected ? " (κ^2 route / CSNE flagged)" : ""));
    }
  }
  if (!(q.opt <= 1e3 * k_eps * std::max(1.0, kappa))) {
    v.raise("WARN", "A^T r above 1e3 eps κ");
  }
  if (noise && svd && full) {
    // the Wedin grid on A and b
    double worst = 0.0;
    int cases = 0;
    for (const auto& [ea, eb] :
         std::vector<std::pair<double, double>> {
             {0.0, 1e-8},
             {1e-8, 0.0},
             {1e-8, 1e-8},
             {1e-12, 1e-8},
             {1e-8, 1e-12},
             {1e-4, 1e-4},
         })
    {
      const auto an = gtlu_lsq::perturbed(a, ea, 5);
      auto bn = b;
      // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
      std::mt19937 rng(9);
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      for (auto& x : bn) {
        x *= 1.0 + (eb * u(rng));
      }
      std::vector<double> da(a.values.size());
      for (std::size_t k = 0; k < da.size(); ++k) {
        da[k] = an.values[k] - a.values[k];
      }
      std::vector<double> db(b.size());
      for (std::size_t i = 0; i < b.size(); ++i) {
        db[i] = bn[i] - b[i];
      }
      const double eps = std::max(gtlu_lsq::norm2(da) / svd->sigma.front(),
                                  gtlu_lsq::norm2(db) / gtlu_lsq::norm2(b));
      const auto rn = gtlu_lsq::solve_route(an, bn, *route, /*basic=*/true);
      if (!rn.ok) {
        continue;
      }
      const double bound = gtlu_lsq::wedin_bound(
          kappa, eps, 0.0, svd->sigma.front(), gtlu_lsq::norm2(xt));
      if (!std::isfinite(bound)) {
        continue;
      }
      const double dx = gtlu_lsq::rel_err(rn.x, xt);
      const double ratio = dx / ((10.0 * bound) + (1e3 * k_eps * kappa));
      worst = std::max(worst, ratio);
      ++cases;
    }
    r["noise_cases"] = cases;
    r["noise_worst_ratio"] = worst;
    if (worst > 1.0) {
      v.raise(*route == gtlu_lsq::Route::normal_lu ? "WARN" : "FAIL",
              "Wedin bound exceeded");
    }
  }
  r["verdict"] = v.verdict;
  r["threshold"] = v.threshold;
  return r;
}

/// rank / basis_select / null_space / min_norm with QR and rect LU
[[nodiscard]] json run_structural(const Rect& a,
                                  const std::optional<gtlu_lsq::Svd>& svd,
                                  const std::string& task,
                                  int reps)
{
  json r;
  Verdict v;
  Index ref = -1;
  if (svd) {
    ref = svd->rank();
    r["rank_ref"] = ref;
  }
  // rect LU
  std::vector<double> tf;
  gtlu::RectLuOptions lo;
  lo.ordering = task == "basis_select" ? gtlu::ColumnOrdering::natural
                                       : gtlu::ColumnOrdering::colamd;
  auto t0 = Clock::now();
  auto ls = gtlu::analyze_rect_lu(a.pattern, lo);
  r["lu_analyze_s"] = secs(t0);
  if (!ls) {
    r["verdict"] = "FAIL";
    r["threshold"] = ls.error().message;
    return r;
  }
  gtlu::RectLuNumeric ln(*ls);
  for (int k = 0; k < reps; ++k) {
    t0 = Clock::now();
    if (!ln.factor(a.values)) {
      v.raise("FAIL", "rect LU factor failed");
      break;
    }
    tf.push_back(secs(t0));
  }
  r["lu_factor_s"] = median(tf);
  r["lu_rank"] = ln.rank();
  r["lu_fill"] = ln.stats().nnz_l + ln.stats().nnz_u;
  r["lu_bytes"] = ln.memory_bytes();
  // QR (rank, min_norm)
  gtlu::QrOptions qo;
  qo.rank_policy = gtlu::QrRankPolicy::basic;
  std::vector<double> qf;
  t0 = Clock::now();
  auto qs = gtlu::analyze_qr(a.pattern, qo);
  r["qr_analyze_s"] = secs(t0);
  if (!qs) {
    v.raise("FAIL", "QR analyze failed");
  } else {
    gtlu::QrNumeric qn(*qs);
    for (int k = 0; k < reps; ++k) {
      t0 = Clock::now();
      if (!qn.factor(a.values)) {
        v.raise("FAIL", "QR factor failed");
        break;
      }
      qf.push_back(secs(t0));
    }
    r["qr_factor_s"] = median(qf);
    r["qr_rank"] = qn.rank();
    r["qr_fill"] = (*qs)->nnz_r() + (*qs)->nnz_v();
    r["qr_bytes"] = (*qs)->memory_bytes() + qn.memory_bytes();
    if (ref >= 0 && qn.rank() != ref) {
      v.raise("FAIL", "QR rank != SVD rank");
    }
    if (task == "min_norm") {
      const auto xt = random_vec(ux(a.n), 3);
      const auto b = gtlu_lsq::apply(a, xt);
      std::vector<double> x(ux(a.n));
      t0 = Clock::now();
      auto rep = qn.solve(b, x);
      r["qr_solve_s"] = secs(t0);
      if (!rep) {
        v.raise("FAIL", "min-norm solve failed");
      } else {
        const double rel = rep->residual_norm / gtlu_lsq::norm2(b);
        r["resid"] = rel;
        if (!(rel <= 1e-8)) {
          v.raise("FAIL", "A x != b");
        }
        if (svd) {
          const double err = gtlu_lsq::rel_err(x, svd->pinv_solve(b));
          r["fwd_err"] = err;
          if (!(err <= std::min(1.0, 1e3 * k_eps * svd->kappa()))) {
            v.raise("FAIL", "not the minimum-norm solution");
          }
        } else if (gtlu_lsq::norm2(x) > gtlu_lsq::norm2(xt) * (1 + 1e-10)) {
          v.raise("FAIL", "||x|| above ||x_t||");
        }
      }
    }
  }
  if (ref >= 0 && ln.rank() != ref) {
    v.raise("FAIL", "rect LU rank != SVD rank");
  }
  if (task == "null_space") {
    t0 = Clock::now();
    auto ns = ln.null_space();
    r["null_space_s"] = secs(t0);
    if (!ns) {
      v.raise("FAIL", "null_space failed");
    } else {
      r["null_cols"] = ns->cols;
      double worst = 0.0;
      double nmax = 1.0;
      for (Index t = 0; t < ns->cols; ++t) {
        std::vector<double> col(ux(a.n), 0.0);
        for (Index q = ns->col_ptr[t]; q < ns->col_ptr[t + 1]; ++q) {
          col[ux(ns->row_idx[q])] = ns->values[q];
          nmax = std::max(nmax, std::abs(ns->values[q]));
        }
        for (const double y : gtlu_lsq::apply(a, col)) {
          worst = std::max(worst, std::abs(y));
        }
      }
      const double rel = worst / (gtlu_lsq::fro(a) * nmax);
      r["null_residual"] = rel;
      r["null_nnz"] = ns->row_idx.size();
      if (!(rel <= 1e-8)) {
        v.raise("FAIL", "A N != 0");
      }
    }
  }
  if (task == "basis_select") {
    const auto basis = ln.basis_columns();
    r["basis_size"] = basis.size();
    // B = A(:, basis) must be square and nonsingular
    gtlu::RawPatternBuilder pb(a.m);
    std::vector<double> vals;
    for (std::size_t k = 0; k < basis.size(); ++k) {
      const Index j = basis[k];
      for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
        pb.add(a.pattern.row_idx[q], static_cast<Index>(k));
        vals.push_back(a.values[ux(q)]);
      }
    }
    if (std::cmp_not_equal(basis.size(), ux(a.m))) {
      v.raise("WARN", "rank < m: no square basis");
    } else {
      gtlu::IndexVector<Index> slot;
      auto p = pb.finish(slot);
      std::vector<double> bv(ux(p.nnz()), 0.0);
      for (Index e = 0; e < slot.size(); ++e) {
        bv[ux(slot[e])] += vals[ux(e)];
      }
      gtlu::Options o;
      o.pivoting = gtlu::Pivoting::threshold;
      auto bs = gtlu::analyze(gtlu::Backend::builtin, std::move(p), o);
      if (!bs) {
        v.raise("FAIL", "basis analyze failed");
      } else {
        gtlu::Numeric bn(*bs);
        if (!bn.factor(bv)) {
          v.raise("FAIL", "selected basis singular");
        } else {
          const double kb = bn.condest(bv).value_or(-1.0);
          r["basis_condest"] = kb;
          if (kb <= 0.0 || kb >= 1.0 / (1e3 * k_eps) || std::isnan(kb)) {
            v.raise("FAIL", "selected basis numerically singular");
          }
        }
      }
    }
  }
  r["verdict"] = v.verdict;
  r["threshold"] = v.threshold;
  return r;
}

int bench_main(int argc, char** argv)
{
  std::string index =
      std::string(GTLU_BENCH_SOURCE_DIR) + "/suites/lsq_index.json";
  std::string suite = "T0";
  std::string out;
  std::string filter;
  int reps = 5;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];  // NOLINT
    const auto next = [&] -> std::string
    {
      return i + 1 < argc ? argv[++i] : "";  // NOLINT
    };
    if (a == "--index") {
      index = next();
    } else if (a == "--suite") {
      suite = next();
    } else if (a == "--reps") {
      reps = std::max(
          1, static_cast<int>(std::strtol(next().c_str(), nullptr, 10)));
    } else if (a == "--json") {
      out = next();
    } else if (a == "--filter") {
      filter = next();
    } else {
      std::println(stderr, "unknown argument {}", a);
      return 2;
    }
  }
  std::ifstream in(index);
  if (!in) {
    std::println(stderr, "cannot read {}", index);
    return 2;
  }
  const json idx = json::parse(in);
  const auto tier_rank = [](const std::string& t)
  {
    if (t == "T0") {
      return 0;
    }
    return t == "T1" ? 1 : 2;
  };
  json results = json::array();
  int fails = 0;
  for (const auto& e : idx["matrices"]) {
    const std::string name = e.value("name", "");
    if (tier_rank(e.value("tier", "T0")) > tier_rank(suite)
        || (!filter.empty() && !name.contains(filter)))
    {
      continue;
    }
    std::string why;
    auto a = build(e, why);
    if (!a) {
      std::println("{:<40} skipped: {}", name, why);
      continue;
    }
    if ((e.contains("m") && e["m"].get<Index>() != a->m)
        || (e.contains("n") && e["n"].get<Index>() != a->n))
    {
      std::println("{:<40} skipped: m x n {} x {} differs from the index",
                   name,
                   a->m,
                   a->n);
      continue;
    }
    const std::string task = e.value("task", "lsq");
    const auto svd = gtlu_lsq::dense_svd(*a, e.value("svd_max", 1200));
    json rec;
    rec["name"] = name;
    rec["tier"] = e.value("tier", "T0");
    rec["family"] = e.value("family", "");
    rec["kind"] = "lsq";
    rec["shape"] = a->m >= a->n ? "tall" : "wide";
    rec["task"] = task;
    rec["m"] = a->m;
    rec["n"] = a->n;
    rec["nnz"] = a->pattern.nnz();
    if (svd) {
      rec["kappa_svd"] = svd->kappa();
      rec["rank_svd"] = svd->rank();
    }
    // the colamd share of the QR analyze + factor (profiling of the
    // ordering: the supercolumn question)
    double colamd_s = -1.0;
    {
      gtlu::IndexVector<Index> map;
      const auto pq =
          a->m >= a->n ? a->pattern : gtlu::transpose(a->pattern, map);
      std::vector<double> to;
      for (int k = 0; k < reps; ++k) {
        const auto t0 = Clock::now();
        const auto perm = gtlu::colamd_order(pq);
        to.push_back(secs(t0));
        if (perm.size() != pq.n) {
          return 2;
        }
      }
      colamd_s = median(to);
      rec["colamd_s"] = colamd_s;
    }
    json runs = json::array();
    if (task == "lsq") {
      for (const auto& f : factors_of(e)) {
        runs.push_back(run_lsq(*a, svd, f, reps, e.value("noise", false)));
      }
    } else {
      runs.push_back(run_structural(*a, svd, task, reps));
    }
    for (const auto& r : runs) {
      const std::string vd = r.value("verdict", "FAIL");
      fails += vd == "FAIL" ? 1 : 0;
      std::println(
          "{:<34} {:<5} {:>6}x{:<6} {:<12} {:<13} {:<4} fwd {:>8.1e} "
          "t_f {:>8.2e}s {}",
          name,
          rec["shape"].get<std::string>(),
          a->m,
          a->n,
          task,
          r.value("factor", std::string("qr+rect_lu")),
          vd,
          r.value("fwd_err", -1.0),
          r.value("factor_s", r.value("qr_factor_s", -1.0)),
          r.value("threshold", std::string()));
    }
    for (const auto& r : runs) {
      const double qr_s = r.value("factor", std::string()) == "qr"
          ? r.value("analyze_s", 0.0) + r.value("factor_s", 0.0)
          : r.value("qr_analyze_s", 0.0) + r.value("qr_factor_s", 0.0);
      if (qr_s > 0.0
          && (r.value("factor", std::string()) == "qr"
              || !r.contains("factor")))
      {
        rec["colamd_frac"] = colamd_s / qr_s;
      }
    }
    rec["runs"] = runs;
    results.push_back(rec);
  }
  if (!out.empty()) {
    json doc;
    doc["gtlu_version"] = std::string(gtlu::version());
    doc["suite"] = suite;
    doc["reps"] = reps;
    doc["results"] = results;
    std::ofstream os(out);
    os << doc.dump(1) << '\n';
  }
  std::println("{} FAIL", fails);
  return fails == 0 ? 0 : 1;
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
