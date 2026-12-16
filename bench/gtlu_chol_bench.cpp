// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_chol_bench.cpp
 * @brief     Benchmark of the symmetric factorisations (gtlu::chol) on a
 *            suite index: speed + stability metrics of the benchmark spec,
 *            against gtlu's LU on the same matrices
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 *   gtlu_chol_bench [--index FILE] [--suite T0|T1|T2] [--reps N]
 *                   [--warmup N] [--threads LIST] [--json OUT]
 *                   [--require-pass]
 *
 * The index (default bench/suites/chol_index.json) is the JSON of the LU
 * bench (name, tier, family, variant, tags) with these fields:
 *
 *   "kind":   "spd" | "sym_indefinite"
 *   "factor": "chol" | "ldlt" | "lu"       (what is measured; the LU is
 *                                           always run as the reference)
 *   "path":   a Matrix Market file ("${VAR}" expands an environment
 *             variable; an unset one skips the entry), or
 *   "generator": {"name": "grid_laplacian" | "helmholtz" | "ieee14_bred"
 *                 | "random_kkt", "size": K, "shift": s, "seed": n}
 *   "transform": "none" | "ground" | "ata" | "adat" | "kkt"
 *                (ata / adat / kkt read a general A; adat and kkt draw
 *                 D log-uniform in "d_range": [lo, hi] with "seed")
 *   "options":  {"pivoting": "rook", "regularization": "dynamic",
 *                "delta": 1e-12, "signs": "kkt", "pivot_threshold": 0.1}
 *   "inertia":  [n+, n-, n0] or "kkt" (= [cols, rows, 0]); a factor with
 *               another inertia is a FAIL
 *
 * Stability verdict per matrix (spec section 3, c = 1e3): PASS when the
 * factor succeeds, omega_ref <= 1e3 eps, fwd_err <= 1e3 eps kappa (capped
 * at 1) and the inertia is right; WARN when it factors but needs
 * regularisation or misses a floor; FAIL on a factor failure, NaN / Inf,
 * omega_ref > 1e-8 or a wrong inertia.  Timings: median and IQR over the
 * repetitions after the warm-ups.  The JSON is written with nlohmann::json.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <print>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtlu/sparse_chol.hpp>
#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#include "chol_test_support.hpp"  // the matrix builders of the tests

namespace
{

namespace fs = std::filesystem;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace gtlu;
using namespace gtlu::chol_test;

/// A call that worked once already (the first factor / solve was
/// checked): a later failure is a bench error.
void must(const gtlu::Expected<>& r)
{
  if (!r) {
    throw std::runtime_error(r.error().message);
  }
}

struct Stat
{
  double median {0.0};
  double iqr {0.0};
};

Stat stat_of(std::vector<double> v)
{
  if (v.empty()) {
    return {};
  }
  std::ranges::sort(v);
  const auto at = [&](double q)
  {
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1))];
  };
  return {.median = at(0.5), .iqr = at(0.75) - at(0.25)};
}

template<class F>
Stat timed(int warmup, int reps, F f)
{
  for (int i = 0; i < warmup; ++i) {
    f();
  }
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    const auto t0 = Clock::now();
    f();
    t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
  }
  return stat_of(std::move(t));
}

std::optional<std::string> expand(const std::string& s)
{
  std::string out;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '$' && i + 1 < s.size() && s[i + 1] == '{') {
      const auto end = s.find('}', i);
      if (end == std::string::npos) {
        return std::nullopt;
      }
      const auto var = s.substr(i + 2, end - i - 2);
      const char* v = std::getenv(var.c_str());
      if (v == nullptr || *v == '\0') {
        return std::nullopt;
      }
      out += v;
      i = end;
    } else {
      out += s[i];
    }
  }
  return out;
}

/// The grounding per island of a Laplacian-like matrix (the tests' rule).
SymMat ground_islands(SymMat m)
{
  const auto n = ux(m.n());
  std::vector<Index> root(n);
  for (std::size_t i = 0; i < n; ++i) {
    root[i] = static_cast<Index>(i);
  }
  const auto find_root = [&](Index i)
  {
    while (root[ux(i)] != i) {
      root[ux(i)] = root[ux(root[ux(i)])];
      i = root[ux(i)];
    }
    return i;
  };
  std::vector<Index> diag(n, -1);
  for (Index j = 0; j < m.n(); ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      if (i == j) {
        diag[ux(j)] = q;
      } else if (m.v[ux(q)] != 0.0) {
        root[ux(find_root(i))] = find_root(j);
      }
    }
  }
  std::vector<double> big(n, 0.0);
  for (Index j = 0; j < m.n(); ++j) {
    if (diag[ux(j)] >= 0) {
      const auto r = ux(find_root(j));
      big[r] = std::max(big[r], std::abs(m.v[ux(diag[ux(j)])]));
    }
  }
  std::vector<char> done(n, 0);
  for (Index j = 0; j < m.n(); ++j) {
    const auto r = ux(find_root(j));
    if (done[r] == 0 && diag[ux(j)] >= 0) {
      done[r] = 1;
      m.v[ux(diag[ux(j)])] += big[r] > 0.0 ? big[r] : 1.0;
    }
  }
  return m;
}

struct Case
{
  std::string name;
  json entry;
  SymMat m;
  chol::Options opts;
  bool lu_only {false};
  std::optional<Inertia> inertia;
};

/// Build the matrix and options of one index entry (nullopt: skipped).
std::optional<Case> load_case(const json& e,
                              const fs::path& base,
                              std::string& why)
{
  Case c;
  c.name = e.value("name", "?");
  c.entry = e;
  const auto transform = e.value("transform", "none");
  std::mt19937_64 g(e.value("seed", 1ULL));
  Index kkt_n = 0;
  Index kkt_m = 0;
  if (e.contains("generator")) {
    const auto& gen = e["generator"];
    const auto name = gen.value("name", "");
    const Index k = gen.value("size", 10);
    const double shift = gen.value("shift", 0.0);
    if (name == "grid_laplacian") {
      c.m = grid_laplacian(k, 1.0, shift);
    } else if (name == "helmholtz") {
      c.m = grid_laplacian(k, 0.0, shift);
    } else if (name == "ieee14_bred") {
      c.m = ieee14_bred();
    } else if (name == "random_kkt") {
      Rect a {.rows = k / 2, .cols = k};
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      for (Index i = 0; i < a.rows; ++i) {
        a.t.push_back({.row = i, .col = i, .value = 2.0 + u(g)});
        a.t.push_back({.row = i, .col = ((i * 7) + 3) % k, .value = u(g)});
      }
      const auto dr = e.value("d_range", std::vector<double> {1e-2, 1e2});
      c.m = kkt(a,
                log_uniform(ux(a.cols), dr[0], dr[1], g),
                log_uniform(ux(a.rows), dr[0], dr[1], g));
      kkt_n = a.cols;
      kkt_m = a.rows;
    } else {
      why = "unknown generator " + name;
      return std::nullopt;
    }
  } else {
    const auto p = expand(e.value("path", ""));
    if (!p) {
      why = "unset variable in path";
      return std::nullopt;
    }
    fs::path file(*p);
    if (file.is_relative()) {
      file = base / file;
    }
    bool symmetric = false;
    auto r = read_mtx(file, &symmetric);
    if (!r) {
      why = "cannot read " + file.string();
      return std::nullopt;
    }
    if (transform == "ata") {
      c.m = normal_matrix(*r);
    } else if (transform == "adat") {
      const auto dr = e.value("d_range", std::vector<double> {1e-8, 1e8});
      c.m = normal_matrix(transpose(*r),
                          log_uniform(ux(r->cols), dr[0], dr[1], g));
    } else if (transform == "kkt") {
      const auto dr = e.value("d_range", std::vector<double> {1e-8, 1e8});
      c.m = kkt(*r,
                log_uniform(ux(r->cols), dr[0], dr[1], g),
                log_uniform(ux(r->rows), dr[0], dr[1], g));
      kkt_n = r->cols;
      kkt_m = r->rows;
    } else {
      if (!symmetric) {
        why = "not a symmetric Matrix Market file";
        return std::nullopt;
      }
      for (Index i = 0; i < r->rows; ++i) {
        r->t.push_back({.row = i, .col = i, .value = 0.0});
      }
      c.m = sym_from_triplets(r->rows, r->t);
      if (transform == "ground") {
        c.m = ground_islands(std::move(c.m));
      }
    }
  }
  const auto factor = e.value("factor", "chol");
  c.lu_only = factor == "lu";
  c.opts.factorization =
      factor == "ldlt" ? chol::Factorization::ldlt : chol::Factorization::llt;
  c.opts.refine_max_iter = 3;
  if (e.contains("options")) {
    const auto& o = e["options"];
    if (auto p = chol::parse_pivoting(o.value("pivoting", "automatic"))) {
      c.opts.pivoting = *p;
    }
    if (auto r = chol::parse_regularization(o.value("regularization", "none")))
    {
      c.opts.regularization = *r;
    }
    c.opts.delta = o.value("delta", c.opts.delta);
    c.opts.pivot_threshold = o.value("pivot_threshold", c.opts.pivot_threshold);
    if (o.value("signs", "") == "kkt" && kkt_n > 0) {
      c.opts.pivot_signs.assign(ux(kkt_n + kkt_m), 1);
      std::fill(c.opts.pivot_signs.begin() + kkt_n,
                c.opts.pivot_signs.end(),
                static_cast<std::int8_t>(-1));
    } else if (o.value("signs", "") == "positive") {
      c.opts.pivot_signs.assign(ux(c.m.n()), 1);
    }
  }
  if (e.contains("inertia")) {
    const auto& in = e["inertia"];
    if (in.is_string() && in.get<std::string>() == "kkt" && kkt_n > 0) {
      c.inertia = Inertia {.pos = kkt_n, .neg = kkt_m, .zero = 0};
    } else if (in.is_array() && in.size() == 3) {
      c.inertia = Inertia {.pos = in[0].get<Index>(),
                           .neg = in[1].get<Index>(),
                           .zero = in[2].get<Index>()};
    }
  } else if (e.value("kind", "spd") == "spd") {
    c.inertia = Inertia {.pos = c.m.n(), .neg = 0, .zero = 0};
  }
  return c;
}

struct Args
{
  fs::path index {fs::path(GTLU_BENCH_SOURCE_DIR) / "suites"
                  / "chol_index.json"};
  std::string suite {"T0"};
  int reps {10};
  int warmup {2};
  std::vector<int> threads {};
  std::string json_out {};
  bool require_pass {false};
};

int tier_rank(const std::string& t)
{
  if (t == "T0") {
    return 0;
  }
  return t == "T1" ? 1 : 2;
}

json run_case(const Case& c, const Args& a)
{
  json out = {
      {"name", c.name},
      {"tier", c.entry.value("tier", "T2")},
      {"family", c.entry.value("family", "")},
      {"kind", c.entry.value("kind", "spd")},
      {"factor", c.entry.value("factor", "chol")},
      {"variant", c.entry.value("variant", "raw")},
      {"n", c.m.n()},
      {"nnz_triangle", c.m.p.nnz()},
  };
  const auto n = ux(c.m.n());
  const std::vector<double> ones(n, 1.0);
  const auto xr = random_vector(n, 2026);

  // ---- the LU reference (full pattern) ----
  auto [fp, fv] = to_full(c.m);
  json lu = json::object();
  std::optional<Numeric> lnum;
  {
    const auto t0 = Clock::now();
    auto ls = analyze(Backend::builtin,
                      fp,
                      {.refine_max_iter = 3,
                       .pivoting = Pivoting::threshold,
                       .ordering = Ordering::btf_md});
    lu["analyze_s"] = std::chrono::duration<double>(Clock::now() - t0).count();
    if (ls) {
      lnum.emplace(*ls);
      if (lnum->factor(fv)) {
        const auto rt =
            timed(a.warmup, a.reps, [&] { must(lnum->factor(fv)); });
        lu["factor_s"] = rt.median;
        lu["factor_iqr_s"] = rt.iqr;
        std::vector<double> x(n);
        const auto st = timed(a.warmup,
                              a.reps,
                              [&]
                              {
                                x = ones;
                                must(lnum->solve(x));
                              });
        lu["solve_s"] = st.median;
        lu["fill_nnz"] = lnum->fill_nnz();
        lu["memory_bytes"] = lnum->memory_bytes();
        const auto b = sym_mul(c.m, xr);
        x = b;
        must(lnum->solve(fv, x));
        double e = 0.0;
        double d = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          e = std::max(e, std::abs(x[i] - xr[i]));
          d = std::max(d, std::abs(xr[i]));
        }
        lu["fwd_err"] = e / d;
      } else {
        lu["failed"] = true;
        lnum.reset();
      }
    } else {
      lu["failed"] = true;
    }
  }
  out["lu"] = lu;
  if (c.lu_only) {
    out["verdict"] = lu.contains("failed") ? "FAIL" : "PASS";
    return out;
  }

  // ---- the symmetric factor ----
  auto t0 = Clock::now();
  auto sym = chol::analyze(c.m.p, c.opts);
  out["analyze_s"] = std::chrono::duration<double>(Clock::now() - t0).count();
  if (!sym) {
    out["verdict"] = "FAIL";
    out["error"] = sym.error().message;
    return out;
  }
  out["pivoting"] = std::string(chol::pivoting_name((*sym)->pivoting()));
  out["ordering_dense_rows"] = (*sym)->dense_rows();
  out["supernodes"] = (*sym)->supernodes();
  out["flops"] = (*sym)->flops();
  out["symbolic_bytes"] = (*sym)->memory_bytes();
  chol::Numeric num(*sym);
  t0 = Clock::now();
  auto fr = num.factor(c.m.v);
  out["factor_s"] = std::chrono::duration<double>(Clock::now() - t0).count();
  if (!fr) {
    out["verdict"] = "FAIL";
    out["error"] = fr.error().message;
    return out;
  }
  const auto rt = timed(a.warmup, a.reps, [&] { must(num.refactor(c.m.v)); });
  out["refactor_s"] = rt.median;
  out["refactor_iqr_s"] = rt.iqr;
  std::vector<double> x(n);
  const auto st = timed(a.warmup,
                        a.reps,
                        [&]
                        {
                          x = ones;
                          must(num.solve(x));
                        });
  out["solve_s"] = st.median;
  const auto rst = timed(a.warmup,
                         a.reps,
                         [&]
                         {
                           x = ones;
                           must(num.solve(c.m.v, x));
                         });
  out["refined_solve_s"] = rst.median;
  out["nnz_l"] = num.fill_nnz();
  out["fill"] = static_cast<double>(num.fill_nnz())
      / static_cast<double>(std::max<Index>(c.m.p.nnz(), 1));
  out["memory_bytes"] = num.memory_bytes();

  // stability: x_true = ones and random
  json stab = json::array();
  bool pass = true;
  bool warn = false;
  bool fail = false;
  const double kappa = num.condest(c.m.v).value_or(-1.0);
  out["kappa_est"] = kappa;
  for (const auto* xt : {&ones, &xr}) {
    const auto b = sym_mul(c.m, *xt);
    x = b;
    must(num.solve(x));
    const double omega0 =
        chol::backward_error(c.m.p, chol::Triangle::lower, c.m.v, x, b)
            .value_or(1.0);
    x = b;
    must(num.solve(c.m.v, x));
    const double omega =
        chol::backward_error(c.m.p, chol::Triangle::lower, c.m.v, x, b)
            .value_or(1.0);
    double e = 0.0;
    double d = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < n; ++i) {
      finite = finite && std::isfinite(x[i]);
      e = std::max(e, std::abs(x[i] - (*xt)[i]));
      d = std::max(d, std::abs((*xt)[i]));
    }
    const double fwd = e / d;
    json rec;
    rec["x_true"] = xt == &ones ? "ones" : "random";
    rec["omega0"] = omega0;
    rec["omega_ref"] = omega;
    rec["refine_steps"] = num.stats().last_refine_steps;
    rec["fwd_err"] = fwd;
    stab.push_back(std::move(rec));
    const double floor = 1e3 * k_eps;
    if (!finite || !(omega <= 1e-8)) {
      fail = true;
    } else if (omega > floor || fwd > fwd_bound(kappa)) {
      warn = true;
    }
  }
  const auto& s = num.stats();
  out["stability"] = stab;
  out["inertia"] = {s.last_positive, s.last_negative, s.last_zero};
  out["two_by_two"] = s.last_two_by_two;
  out["delayed"] = s.last_delayed;
  out["regularized"] = s.last_regularized;
  out["max_perturbation"] = s.last_max_perturbation;
  out["growth"] = s.last_growth;
  out["max_l"] = s.last_max_l;
  out["min_pivot_ratio"] = s.last_pivot_ratio;
  if (c.inertia) {
    const Inertia got {
        .pos = s.last_positive, .neg = s.last_negative, .zero = s.last_zero};
    out["inertia_expected"] = {c.inertia->pos, c.inertia->neg, c.inertia->zero};
    out["inertia_ok"] = got == *c.inertia;
    if (!(got == *c.inertia)) {
      fail = true;
    }
  }
  if (s.last_regularized > 0) {
    warn = true;
  }
  pass = !fail && !warn;
  std::string verdict = "WARN";
  if (fail) {
    verdict = "FAIL";
  } else if (pass) {
    verdict = "PASS";
  }
  out["verdict"] = verdict;

  // ratios against the LU
  if (lnum) {
    out["ratio_fill"] = static_cast<double>(num.fill_nnz())
        / static_cast<double>(lu["fill_nnz"].get<std::size_t>());
    out["ratio_memory"] = static_cast<double>(num.memory_bytes())
        / static_cast<double>(lu["memory_bytes"].get<std::size_t>());
    out["ratio_refactor_time"] = rt.median / lu["factor_s"].get<double>();
    out["ratio_solve_time"] = st.median / lu["solve_s"].get<double>();
  }

  // threads sharing one Symbolic: refactor + solve throughput
  if (!a.threads.empty()) {
    json th = json::array();
    double base = 0.0;
    for (const int t : a.threads) {
      const auto t1 = Clock::now();
      {
        std::vector<std::jthread> pool;
        pool.reserve(static_cast<std::size_t>(t));
        for (int k = 0; k < t; ++k) {
          pool.emplace_back(
              [&]
              {
                chol::Numeric mine(*sym);
                std::vector<double> y(n, 1.0);
                for (int r = 0; r < a.reps; ++r) {
                  if (!mine.refactor(c.m.v) || !mine.solve(y)) {
                    return;
                  }
                }
              });
        }
      }
      const double sec =
          std::chrono::duration<double>(Clock::now() - t1).count();
      const double thr = (t * a.reps) / sec;
      if (t == a.threads.front()) {
        base = thr / t;
      }
      th.push_back({{"threads", t},
                    {"factors_per_s", thr},
                    {"efficiency", base > 0.0 ? thr / (base * t) : 0.0}});
    }
    out["threads"] = th;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    Args a;
    for (int i = 1; i < argc; ++i) {
      const std::string_view s = argv[i];
      const auto next = [&] -> std::string
      {
        if (i + 1 >= argc) {
          throw std::runtime_error("missing value after " + std::string(s));
        }
        return argv[++i];
      };
      if (s == "--index") {
        a.index = next();
      } else if (s == "--suite") {
        a.suite = next();
      } else if (s == "--reps") {
        a.reps = std::stoi(next());
      } else if (s == "--warmup") {
        a.warmup = std::stoi(next());
      } else if (s == "--json") {
        a.json_out = next();
      } else if (s == "--require-pass") {
        a.require_pass = true;
      } else if (s == "--threads") {
        const auto list = next();
        std::size_t p = 0;
        while (p < list.size()) {
          const auto q = list.find(',', p);
          a.threads.push_back(std::stoi(list.substr(p, q - p)));
          p = q == std::string::npos ? list.size() : q + 1;
        }
      } else {
        std::println(stderr, "unknown argument {}", s);
        return 2;
      }
    }
    std::ifstream in(a.index);
    if (!in) {
      std::println(stderr, "cannot open the index {}", a.index.string());
      return 2;
    }
    const json index = json::parse(in);
    json results = json::array();
    json skipped = json::array();
    int failures = 0;
    std::println("{:<58} {:>7} {:>5} {:>6} {:>9} {:>9} {:>7} {:>7} {:>7} {:>9}",
                 "matrix",
                 "n",
                 "tier",
                 "factor",
                 "omega_ref",
                 "fwd",
                 "fill",
                 "mem/LU",
                 "t/LU",
                 "verdict");
    for (const auto& e : index.at("matrices")) {
      if (tier_rank(e.value("tier", "T2")) > tier_rank(a.suite)) {
        continue;
      }
      std::string why;
      auto c = load_case(e, a.index.parent_path(), why);
      if (!c) {
        skipped.push_back({{"name", e.value("name", "?")}, {"why", why}});
        continue;
      }
      auto r = run_case(*c, a);
      const auto verdict = r.value("verdict", "FAIL");
      failures += verdict != "PASS" ? 1 : 0;
      const auto omega = r.contains("stability")
          ? r["stability"][1].value("omega_ref", -1.0)
          : -1.0;
      const auto fwd = r.contains("stability")
          ? r["stability"][1].value("fwd_err", -1.0)
          : -1.0;
      std::println(
          "{:<58} {:>7} {:>5} {:>6} {:>9.2e} {:>9.2e} {:>7.3f} {:>7.3f} "
          "{:>7.3f} {:>9}",
          c->name.substr(0, 58),
          c->m.n(),
          r.value("tier", ""),
          r.value("factor", ""),
          omega,
          fwd,
          r.value("ratio_fill", -1.0),
          r.value("ratio_memory", -1.0),
          r.value("ratio_refactor_time", -1.0),
          verdict);
      results.push_back(std::move(r));
    }
    for (const auto& s : skipped) {
      std::println("skipped {}: {}",
                   s["name"].get<std::string>(),
                   s["why"].get<std::string>());
    }
    if (!a.json_out.empty()) {
      const json doc = {{"suite", a.suite},
                        {"index", a.index.string()},
                        {"gtlu_version", std::string(gtlu::version())},
                        {"reps", a.reps},
                        {"results", results},
                        {"skipped", skipped}};
      if (a.json_out == "-") {
        std::cout << doc.dump(1) << '\n';
      } else {
        std::ofstream(a.json_out) << doc.dump(1) << '\n';
      }
    }
    return a.require_pass && failures > 0 ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "gtlu_chol_bench: " << e.what() << '\n';
    return 2;
  } catch (...) {
    return 2;
  }
}
