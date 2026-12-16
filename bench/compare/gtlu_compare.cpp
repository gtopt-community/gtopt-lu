// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_compare.cpp
 * @brief     gtlu against other sparse LU / LDL^T / Cholesky / simplex
 *            basis factorisations on the same matrices (opt-in bench)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 *   gtlu_compare list
 *   gtlu_compare lu    --impl NAME --matrix A.mtx [--order own|gtlu]
 *                      [--spd] [--reps N] [--warmup W] [--json OUT]
 *   gtlu_compare basis --impl NAME --path P.path [--limit 100]
 *                      [--rhs 1] [--check 50] [--reps 1] [--json OUT]
 *
 * One implementation per process (its peak memory is the process's).
 *
 * `lu`: per repetition a fresh solver: analyze, factor(A), refactor(A2)
 * (same pattern, values perturbed by up to 1e-3 relatively, symmetric
 * when A is), solve and solve_transpose with A2.  Every phase records
 * wall seconds and user-space instructions (perf_event_open); medians
 * and IQR over N repetitions after W warm-ups.  Then, off the clock, the
 * accuracy of the plain solves (no refinement): componentwise backward
 * error and forward error for b = A x_true, x_true uniform(-1, 1) (seed
 * 42) and x_true = ones, A and A^T, after factor(A) and after
 * refactor(A2).  `--order gtlu`: the matrix is first permuted with
 * gtlu's own column pre-order (btf_md: maximum transversal, BTF,
 * minimum degree inside the blocks; rows = the matched rows), and every
 * implementation that takes an outside order factors it in that order
 * (natural / given ordering); `own`: each with its default ordering.
 *
 * `basis`: replays a simplex basis path (the `--dump-path` format of
 * gtlu_simplex_bench, feat/simplex-lu): per step BTRAN of e_p, FTRAN of
 * the entering column, `--rhs` extra FTRAN / BTRAN pairs, the update,
 * a refactor every `--limit` updates or when the library asks.
 * Instructions and wall time per step and phase; accuracy every
 * `--check` steps (off the clock).
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>
#include <nlohmann/json.hpp>

#include "cmp_common.hpp"
#include "cmp_solver.hpp"

namespace
{

using gtlu_cmp::Csc;
using nlohmann::json;

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Args
{
  std::string mode;
  std::map<std::string, std::string, std::less<>> kv;
  [[nodiscard]] bool flag(std::string_view k) const { return kv.contains(k); }
  [[nodiscard]] std::string get(std::string_view k,
                                std::string_view dflt = "") const
  {
    const auto it = kv.find(k);
    return it == kv.end() ? std::string(dflt) : it->second;
  }
  [[nodiscard]] int get_int(std::string_view k, int dflt) const
  {
    const auto it = kv.find(k);
    return it == kv.end() ? dflt : std::stoi(it->second);
  }
};

Args parse(std::span<char*> argv)
{
  Args a;
  if (argv.size() > 1) {
    a.mode = argv[1];
  }
  for (std::size_t k = 2; k < argv.size(); ++k) {
    std::string key = argv[k];
    if (!key.starts_with("--")) {
      throw std::runtime_error("unexpected argument " + key);
    }
    key.erase(0, 2);
    const bool is_flag = key == "spd";
    if (is_flag || k + 1 == argv.size()) {
      a.kv[key] = "1";
    } else {
      a.kv[key] = argv[++k];
    }
  }
  return a;
}

void write_json(const json& j, const std::string& out)
{
  if (out.empty()) {
    std::println("{}", j.dump(1));
    return;
  }
  std::ofstream f(out);
  f << j.dump(1) << '\n';
}

json phase_json(const std::vector<double>& wall,
                const std::vector<double>& instr)
{
  return {{"wall_s", gtlu_cmp::median(wall)},
          {"wall_iqr_s", gtlu_cmp::iqr(wall)},
          {"instr", gtlu_cmp::median(instr)},
          {"instr_iqr", gtlu_cmp::iqr(instr)},
          {"wall_all_s", wall},
          {"instr_all", instr}};
}

/// A deterministic factor in [1 - 1e-3, 1 + 1e-3] per (unordered) pair.
double perturbation(int r, int c)
{
  const auto lo = static_cast<std::uint64_t>(std::min(r, c));
  const auto hi = static_cast<std::uint64_t>(std::max(r, c));
  std::uint64_t h = (lo * 0x9E3779B97F4A7C15ULL) ^ (hi + 0x632BE59BD9B4E019ULL);
  h ^= h >> 31U;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 29U;
  const double u = static_cast<double>(h >> 11U) * 0x1.0p-53;  // [0, 1)
  return 1.0 + (1e-3 * ((2.0 * u) - 1.0));
}

std::vector<double> perturbed(const Csc& a)
{
  std::vector<double> x = a.x;
  for (int j = 0; j < a.cols; ++j) {
    for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
      x[ux(q)] *= perturbation(a.i[ux(q)], j);
    }
  }
  return x;
}

struct GtluOrder
{
  std::vector<int> rows;  ///< new row k <- old row
  std::vector<int> cols;  ///< new column k <- old column
  int blocks {0};
  int largest_block {0};
  double seconds {0.0};
};

/// gtlu's btf_md column pre-order and its matched rows.
std::optional<GtluOrder> gtlu_order(const Csc& a, std::string& error)
{
  const gtlu::Pattern p {.n = a.cols,
                         .col_ptr = gtlu::IndexVector<gtlu::Index>(a.p),
                         .row_idx = gtlu::IndexVector<gtlu::Index>(a.i)};
  gtlu::detail::ColumnOrder o;
  gtlu::Index index = 0;
  gtlu_cmp::Probe probe;
  probe.start();
  const auto st =
      gtlu::detail::column_order(p, gtlu::Ordering::btf_md, o, index);
  probe.stop();
  if (st != gtlu::Status::ok) {
    error = "gtlu column_order failed (structurally singular?)";
    return std::nullopt;
  }
  GtluOrder g;
  g.seconds = probe.seconds();
  g.blocks = o.blocks;
  g.largest_block = o.largest_block;
  g.cols.assign(o.q.std().begin(), o.q.std().end());
  g.rows.assign(ux(a.rows), -1);
  std::vector<char> used(ux(a.rows), 0);
  for (int k = 0; k < a.cols; ++k) {
    const int r = o.prefer.std()[ux(k)];
    if (r >= 0 && used[ux(r)] == 0) {
      g.rows[ux(k)] = r;
      used[ux(r)] = 1;
    }
  }
  int next = 0;
  for (int k = 0; k < a.rows; ++k) {
    if (g.rows[ux(k)] < 0) {
      while (used[ux(next)] != 0) {
        ++next;
      }
      g.rows[ux(k)] = next;
      used[ux(next)] = 1;
    }
  }
  return g;
}

json accuracy_json(gtlu_cmp::Solver& s,
                   const Csc& a,
                   bool with_transpose,
                   gtlu_cmp::Outcome& failure)
{
  const auto n = ux(a.cols);
  // fixed seed: reproducible inputs
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> xr(n);
  for (auto& v : xr) {
    v = u(rng);
  }
  const std::vector<double> xo(n, 1.0);
  json j = json::object();
  const auto run =
      [&](const std::vector<double>& xt, bool transpose, const char* key)
  {
    std::vector<double> b(n);
    gtlu_cmp::multiply(a, xt, b, transpose);
    std::vector<double> x = b;
    const auto st = s.solve(x, transpose);
    if (!st.ok) {
      failure = st;
      j[key] = nullptr;
      return;
    }
    const auto acc = gtlu_cmp::accuracy(a, xt, x, b, transpose);
    j[key] = {{"berr", acc.berr}, {"fwd", acc.fwd}};
  };
  run(xr, /*transpose=*/false, "random");
  run(xo, /*transpose=*/false, "ones");
  if (with_transpose) {
    run(xr, /*transpose=*/true, "random_t");
  }
  return j;
}

int run_list()
{
  json j;
  for (const auto& e : gtlu_cmp::solver_registry()) {
    j["lu"].push_back({{"name", e.name},
                       {"library", e.library},
                       {"licence", e.licence},
                       {"symmetric_only", e.symmetric_only},
                       {"spd_only", e.spd_only},
                       {"given_order", e.given_order},
                       {"given_only", e.given_only}});
  }
  for (const auto& e : gtlu_cmp::basis_registry()) {
    j["basis"].push_back(
        {{"name", e.name}, {"library", e.library}, {"licence", e.licence}});
  }
  write_json(j, "");
  return 0;
}

int run_lu(const Args& args)
{
  const auto impl = args.get("impl");
  const auto file = args.get("matrix");
  const auto order = args.get("order", "own");
  const bool spd = args.flag("spd");
  int reps = std::max(1, args.get_int("reps", 10));
  const int warmup = std::max(0, args.get_int("warmup", 2));
  const auto out = args.get("json");

  const auto reg = gtlu_cmp::solver_registry();
  const auto it = std::ranges::find(reg, impl, &gtlu_cmp::SolverEntry::name);
  if (it == reg.end()) {
    std::println(stderr, "unknown implementation {}", impl);
    return 2;
  }
  json rec {{"schema", "gtlu-compare-lu/1"},
            {"matrix", file},
            {"impl", impl},
            {"library", it->library},
            {"licence", it->licence},
            {"order", order}};
  const auto rss0 = gtlu_cmp::peak_rss_kib();
  std::string err;
  bool sym_file = false;
  auto loaded = gtlu_cmp::read_mtx(file, err, sym_file);
  if (!loaded || loaded->rows != loaded->cols) {
    rec["status"] = "input_error";
    rec["message"] = loaded ? "not square" : err;
    write_json(rec, out);
    return 0;
  }
  Csc a = std::move(*loaded);
  const bool symmetric = gtlu_cmp::is_symmetric(a);
  rec["n"] = a.cols;
  rec["nnz"] = a.nnz();
  rec["symmetric"] = symmetric;
  rec["spd"] = spd;
  const auto skip = [&](const char* why)
  {
    rec["status"] = "skipped";
    rec["message"] = why;
    write_json(rec, out);
    return 0;
  };
  if (it->symmetric_only && !symmetric) {
    return skip("symmetric matrices only");
  }
  if (it->spd_only && !spd) {
    return skip("SPD matrices only");
  }
  if (order == "gtlu" && !it->given_order) {
    return skip("no outside order");
  }
  if (order == "own" && it->given_only) {
    return skip("natural-order variant: compared with --order gtlu");
  }
  if (order == "gtlu") {
    auto g = gtlu_order(a, err);
    if (!g) {
      rec["status"] = "order_error";
      rec["message"] = err;
      write_json(rec, out);
      return 0;
    }
    rec["gtlu_order"] = {{"seconds", g->seconds},
                         {"btf_blocks", g->blocks},
                         {"largest_block", g->largest_block}};
    // a symmetric factorisation keeps the symmetry: P A P^T
    a = gtlu_cmp::permute(a, it->symmetric_only ? g->cols : g->rows, g->cols);
  }
  const bool natural = order == "gtlu";
  const auto x2 = perturbed(a);
  Csc a2 = a;
  a2.x = x2;
  const auto n = ux(a.cols);
  std::vector<double> b2(n);
  std::vector<double> b2t(n);
  {
    std::vector<double> xt(n);
    // fixed seed: reproducible inputs
    // NOLINTNEXTLINE(bugprone-random-generator-seed)
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& v : xt) {
      v = u(rng);
    }
    gtlu_cmp::multiply(a2, xt, b2, /*transpose=*/false);
    gtlu_cmp::multiply(a2, xt, b2t, /*transpose=*/true);
  }

  constexpr int k_phases = 5;
  const std::array<const char*, k_phases> names {
      "analyze", "factor", "refactor", "solve", "solve_t"};
  std::array<std::vector<double>, k_phases> wall {};
  std::array<std::vector<double>, k_phases> instr {};
  gtlu_cmp::Probe probe;
  gtlu_cmp::Outcome failure;
  bool singular = false;
  std::string failed_phase;
  std::unique_ptr<gtlu_cmp::Solver> s;
  std::vector<double> x(n);
  for (int rep = 0; rep < warmup + reps && failed_phase.empty(); ++rep) {
    s = it->make();
    std::array<double, k_phases> tw {};
    std::array<double, k_phases> ti {};
    const auto measure = [&](int k, auto&& fn)
    {
      if (!failed_phase.empty()) {
        return;
      }
      probe.start();
      const gtlu_cmp::Outcome st = fn();
      probe.stop();
      tw[ux(k)] = probe.seconds();
      ti[ux(k)] = probe.instructions();
      singular = singular || st.singular;
      if (!st.ok) {
        failure = st;
        failed_phase = names[ux(k)];
      }
    };
    measure(0, [&] { return s->analyze(a, natural); });
    measure(1, [&] { return s->factor(a.x); });
    measure(2, [&] { return s->refactor(x2); });
    x = b2;
    measure(3, [&] { return s->solve(x, /*transpose=*/false); });
    if (it->transpose) {
      x = b2t;
      measure(4, [&] { return s->solve(x, /*transpose=*/true); });
    }
    if (rep == 0 && warmup + reps > 3) {
      // long runs: fewer repetitions (at least 3 measured)
      const double t = tw[0] + tw[1] + tw[2];
      if (t > 1.0) {
        reps = std::max(3, std::min(reps, static_cast<int>(30.0 / t)));
      }
    }
    if (rep >= warmup) {
      for (std::size_t k = 0; k < k_phases; ++k) {
        wall.at(k).push_back(tw.at(k));
        instr.at(k).push_back(ti.at(k));
      }
    }
  }
  rec["reps"] = reps;
  rec["warmup"] = warmup;
  rec["singular_flag"] = singular;
  json ph = json::object();
  for (std::size_t k = 0; k < k_phases; ++k) {
    if (!wall.at(k).empty()) {
      ph[names.at(k)] = phase_json(wall.at(k), instr.at(k));
    }
  }
  rec["phases"] = ph;
  if (!failed_phase.empty()) {
    rec["status"] = "failed";
    rec["failed_phase"] = failed_phase;
    rec["message"] = failure.message;
    rec["singular"] = failure.singular;
    write_json(rec, out);
    return 0;
  }
  // accuracy, off the clock: a fresh factor of A, then a refactor of A2
  gtlu_cmp::Outcome acc_fail;
  json acc;
  if (s->factor(a.x).ok) {
    rec["fill"] = s->fill();
    rec["fill_ratio"] = static_cast<double>(s->fill()) / a.nnz();
    rec["stats"] = s->stats();
    acc["factor"] = accuracy_json(*s, a, it->transpose, acc_fail);
  }
  if (s->refactor(x2).ok) {
    acc["refactor"] = accuracy_json(*s, a2, it->transpose, acc_fail);
  }
  rec["accuracy"] = acc;
  if (!acc_fail.ok) {
    rec["accuracy_message"] = acc_fail.message;
  }
  rec["library_peak_bytes"] = s->library_peak_bytes();
  s.reset();
  const auto rss1 = gtlu_cmp::peak_rss_kib();
  rec["rss_peak_kib"] = rss1;
  rec["rss_peak_delta_kib"] = rss1 - rss0;
  rec["instr_counter"] = probe.counting();
  rec["status"] = "ok";
  write_json(rec, out);
  return 0;
}

// ----------------------------------------------------------- basis path

struct Path
{
  Csc pool;
  std::vector<int> start;
  struct Step
  {
    int leave;
    int enter;
    int ecol;
    int evar;
  };
  std::vector<Step> steps;
};

std::optional<Path> read_path(const std::string& file, std::string& err)
{
  std::ifstream in(file);
  std::string magic;
  int ver = 0;
  Path p;
  int m = 0;
  int nc = 0;
  long nnz = 0;
  if (!(in >> magic >> ver >> m >> nc >> nnz) || m <= 0 || nc < 0) {
    err = "bad path header in " + file;
    return std::nullopt;
  }
  p.pool.rows = m;
  p.pool.cols = nc;
  p.pool.p.resize(ux(nc) + 1);
  p.pool.i.resize(static_cast<std::size_t>(nnz));
  p.pool.x.resize(static_cast<std::size_t>(nnz));
  for (auto& v : p.pool.p) {
    in >> v;
  }
  for (auto& v : p.pool.i) {
    in >> v;
  }
  for (auto& v : p.pool.x) {
    in >> v;
  }
  int ns = 0;
  in >> ns;
  p.start.resize(ux(ns));
  for (auto& v : p.start) {
    in >> v;
  }
  long nsteps = 0;
  in >> nsteps;
  p.steps.resize(static_cast<std::size_t>(nsteps));
  for (auto& s : p.steps) {
    in >> s.leave >> s.enter >> s.ecol >> s.evar;
  }
  if (!in || ns != m) {
    err = "truncated path file " + file;
    return std::nullopt;
  }
  return p;
}

/// Accuracy of the current factors: B x = b (ftran) and B^T y = c.
std::array<gtlu_cmp::Accuracy, 2> basis_accuracy(gtlu_cmp::BasisSolver& s,
                                                 const Csc& pool,
                                                 const std::vector<int>& basic,
                                                 std::mt19937_64& rng)
{
  const int m = pool.rows;
  Csc b;
  b.rows = m;
  b.cols = m;
  b.p.assign(ux(m) + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int v = basic[ux(k)];
    if (v < pool.cols) {
      for (int q = pool.p[ux(v)]; q < pool.p[ux(v) + 1]; ++q) {
        b.i.push_back(pool.i[ux(q)]);
        b.x.push_back(pool.x[ux(q)]);
      }
    } else {
      b.i.push_back(v - pool.cols);
      b.x.push_back(1.0);
    }
    b.p[ux(k) + 1] = static_cast<int>(b.i.size());
  }
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::array<gtlu_cmp::Accuracy, 2> r {};
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<double> xt(ux(m));
    for (auto& v : xt) {
      v = u(rng);
    }
    std::vector<double> rhs(ux(m));
    gtlu_cmp::multiply(b, xt, rhs, tr == 1);
    std::vector<double> x = rhs;
    if (tr == 0) {
      s.ftran_dense(x);
    } else {
      s.btran_dense(x);
    }
    r.at(ux(tr)) = gtlu_cmp::accuracy(b, xt, x, rhs, tr == 1);
  }
  return r;
}

int run_basis(const Args& args)
{
  const auto impl = args.get("impl");
  const auto file = args.get("path");
  const int limit = std::max(1, args.get_int("limit", 100));
  const int nrhs = std::max(0, args.get_int("rhs", 1));
  const int check = std::max(0, args.get_int("check", 50));
  const int reps = std::max(1, args.get_int("reps", 1));
  const auto out = args.get("json");
  const auto reg = gtlu_cmp::basis_registry();
  const auto it = std::ranges::find(reg, impl, &gtlu_cmp::BasisEntry::name);
  if (it == reg.end()) {
    std::println(stderr, "unknown basis implementation {}", impl);
    return 2;
  }
  json rec {{"schema", "gtlu-compare-basis/1"},
            {"path", file},
            {"impl", impl},
            {"library", it->library},
            {"licence", it->licence},
            {"limit", limit},
            {"rhs", nrhs}};
  std::string err;
  const auto path = read_path(file, err);
  if (!path) {
    rec["status"] = "input_error";
    rec["message"] = err;
    write_json(rec, out);
    return 0;
  }
  const int m = path->pool.rows;
  rec["m"] = m;
  rec["pool_cols"] = path->pool.cols;
  rec["steps"] = path->steps.size();
  constexpr int k_phases = 6;
  const std::array<const char*, k_phases> names {
      "build", "btran", "ftran", "extra", "update", "refactor"};
  std::array<std::vector<double>, k_phases> wall {};
  std::array<std::vector<double>, k_phases> instr {};
  gtlu_cmp::Probe probe;
  std::array<double, 4> acc {};  // berr F, berr B, fwd F, fwd B
  std::int64_t refactors = 0;
  std::int64_t refused = 0;
  std::int64_t fill0 = -1;
  std::string failure;
  const auto rss0 = gtlu_cmp::peak_rss_kib();
  for (int rep = 0; rep < reps && failure.empty(); ++rep) {
    auto s = it->make();
    std::vector<int> basic = path->start;
    std::array<double, k_phases> tw {};
    std::array<double, k_phases> ti {};
    const auto add = [&](int k)
    {
      tw.at(ux(k)) += probe.seconds();
      ti.at(ux(k)) += std::max(0.0, probe.instructions());
    };
    std::vector<int> pos_of(ux(path->pool.cols + m), -1);
    const auto index = [&]
    {
      std::ranges::fill(pos_of, -1);
      for (int k = 0; k < m; ++k) {
        pos_of[ux(basic[ux(k)])] = k;
      }
    };
    probe.start();
    const auto st = s->build(path->pool, basic);
    probe.stop();
    add(0);
    if (!st.ok) {
      failure = "build: " + st.message;
      break;
    }
    if (rep == 0) {
      fill0 = s->fill();
    }
    index();
    // fixed seed: reproducible inputs
    // NOLINTNEXTLINE(bugprone-random-generator-seed)
    std::mt19937_64 rng(1);
    int since = 0;
    std::size_t k = 0;
    for (const auto& step : path->steps) {
      const int p = pos_of[ux(step.leave)];
      if (p < 0) {
        failure = "leaving variable not basic";
        break;
      }
      probe.start();
      std::ignore = s->btran_unit(p);
      probe.stop();
      add(1);
      probe.start();
      std::ignore = s->ftran_entering(step.enter);
      probe.stop();
      add(2);
      probe.start();
      for (int r = 0; r < nrhs; ++r) {
        std::ignore = s->ftran_other(step.ecol);
        const int e = pos_of[ux(step.evar)];
        std::ignore = s->btran_other(e >= 0 ? e : p);
      }
      probe.stop();
      add(3);
      bool refactor = false;
      probe.start();
      const auto us = s->update(p, refactor);
      probe.stop();
      add(4);
      basic[ux(p)] = step.enter;
      pos_of[ux(step.leave)] = -1;
      pos_of[ux(step.enter)] = p;
      if (!us.ok) {
        ++refused;
        refactor = true;
      }
      if (++since >= limit || refactor) {
        probe.start();
        const auto bs = s->build(path->pool, basic);
        probe.stop();
        add(5);
        ++refactors;
        since = 0;
        index();
        if (!bs.ok) {
          failure = "refactor: " + bs.message;
          break;
        }
      }
      ++k;
      if (check > 0 && k % ux(check) == 0 && rep == 0) {
        const auto a2 = basis_accuracy(*s, path->pool, basic, rng);
        acc[0] = std::max(acc[0], a2[0].berr);
        acc[1] = std::max(acc[1], a2[1].berr);
        acc[2] = std::max(acc[2], a2[0].fwd);
        acc[3] = std::max(acc[3], a2[1].fwd);
      }
    }
    if (rep == 0 && failure.empty()) {
      // the factors at the end of the path (updates included)
      const auto a2 = basis_accuracy(*s, path->pool, basic, rng);
      acc[0] = std::max(acc[0], a2[0].berr);
      acc[1] = std::max(acc[1], a2[1].berr);
      acc[2] = std::max(acc[2], a2[0].fwd);
      acc[3] = std::max(acc[3], a2[1].fwd);
    }
    for (std::size_t q = 0; q < k_phases; ++q) {
      wall.at(q).push_back(tw.at(q));
      instr.at(q).push_back(ti.at(q));
    }
  }
  const double nsteps = std::max(1.0, static_cast<double>(path->steps.size()));
  json ph = json::object();
  double tot_w = 0.0;
  double tot_i = 0.0;
  for (std::size_t q = 0; q < k_phases; ++q) {
    const double w = gtlu_cmp::median(wall.at(q));
    const double i = gtlu_cmp::median(instr.at(q));
    // per step, except the initial build (once)
    const double d = q == 0 ? 1.0 : nsteps;
    ph[names.at(q)] = {{"wall_s", w / d}, {"instr", i / d}};
    if (q > 0) {
      tot_w += w / nsteps;
      tot_i += i / nsteps;
    }
  }
  ph["step_total"] = {{"wall_s", tot_w}, {"instr", tot_i}};
  rec["per_step"] = ph;
  rec["refactors"] = refactors;
  rec["refused_updates"] = refused;
  rec["fill_initial"] = fill0;
  rec["accuracy"] = {{"berr_ftran", acc[0]},
                     {"berr_btran", acc[1]},
                     {"fwd_ftran", acc[2]},
                     {"fwd_btran", acc[3]}};
  rec["rss_peak_delta_kib"] = gtlu_cmp::peak_rss_kib() - rss0;
  rec["status"] = failure.empty() ? "ok" : "failed";
  if (!failure.empty()) {
    rec["message"] = failure;
  }
  write_json(rec, out);
  return 0;
}

int main_impl(std::span<char*> argv)
{
  const auto args = parse(argv);
  if (args.mode == "list") {
    return run_list();
  }
  if (args.mode == "lu") {
    return run_lu(args);
  }
  if (args.mode == "basis") {
    return run_basis(args);
  }
  std::println(stderr,
               "usage: gtlu_compare list | lu --impl NAME --matrix A.mtx "
               "[--order own|gtlu] [--spd] [--reps N] [--warmup W] [--json "
               "OUT] | basis --impl NAME --path P.path [--limit L] [--rhs R] "
               "[--check C] [--reps N] [--json OUT]");
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return main_impl(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const std::exception& e) {
    std::ignore = std::fputs("gtlu_compare: ", stderr);
    std::ignore = std::fputs(e.what(), stderr);
    std::ignore = std::fputs("\n", stderr);
  } catch (...) {
    std::ignore = std::fputs("gtlu_compare: unknown exception\n", stderr);
  }
  return 1;
}
