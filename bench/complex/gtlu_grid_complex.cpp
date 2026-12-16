// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_grid_complex.cpp
 * @brief     Grid admittance networks: the native complex LU against the
 *            real 2n form, lossless (R/X = 0) and lossy
 *
 *   gtlu_grid_complex [--k K]... [--rx R]... [--reps N] [--json OUT]
 *
 * The network: a k x k grid, series branches 1 / (r + j x), x = 0.05 +
 * 0.01 (e mod 9) over the branch count e, r = rx · x, a capacitive shunt
 * j 0.02 at every node and a generator admittance rx − j 10 at node 0
 * (the generator of feat/recovered-lu-work's real 2n tests, so the
 * figures compare).  At R/X = 0 the matrix is purely imaginary: its real
 * 2n form has a zero diagonal (the plain static order fails there), the
 * native complex pivots a_kk = j b_kk are not small.
 *
 * Configurations (medians over `reps` after one warm-up; fill nnz(L+U),
 * bytes, omega0 = Oettli–Prager backward error of the plain solve, no
 * refinement; growth and pivot ratio):
 *  - native complex `ComplexNumeric`: static on the natural order, static
 *    on the amd_order node order (when the tree has `amd_order`), and
 *    threshold (Options::ordering, btf_md by default);
 *  - the real 2n form: `ComplexReal2nLu` when the tree has it
 *    (feat/recovered-lu-work: static amd with and without the row
 *    rotation, 2x2 blocks, threshold), else this branch's own interleaved
 *    form (2x2 blocks on the natural order, threshold btf_md).
 */

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>
#include <nlohmann/json.hpp>

#if __has_include(<gtlu/complex_real2n.hpp>)
#  include <gtlu/complex_real2n.hpp>
#  define GTLU_GRID_HAS_REAL2N_LU 1
#else
#  define GTLU_GRID_HAS_REAL2N_LU 0
#endif

#include "mm_io.hpp"

namespace
{

using Clock = std::chrono::steady_clock;
using gtlu::Complex;
using gtlu::Index;

struct Net
{
  gtlu::Pattern p;
  std::vector<Complex> v;
};

Net grid(Index k, double rx)
{
  gtlu_mm::Matrix m {.rows = k * k, .cols = k * k, .complex = true};
  const auto add = [&m](Index r, Index c, Complex v)
  { m.entries.push_back({.row = r, .col = c, .value = v}); };
  int e = 0;
  for (Index r = 0; r < k; ++r) {
    for (Index c = 0; c < k; ++c) {
      const Index i = (r * k) + c;
      add(i, i, Complex {0.0, 0.02});
      for (const Index nb : {c + 1 < k ? i + 1 : -1, r + 1 < k ? i + k : -1}) {
        if (nb < 0) {
          continue;
        }
        const double x = 0.05 + (0.01 * static_cast<double>(e++ % 9));
        const Complex y = 1.0 / Complex {rx * x, x};
        add(i, i, y);
        add(nb, nb, y);
        add(i, nb, -y);
        add(nb, i, -y);
      }
    }
  }
  add(0, 0, Complex {rx, -10.0});
  auto [p, v] = gtlu_mm::to_csc<Complex>(m);
  return {.p = std::move(p), .v = std::move(v)};
}

/// P A P^T with P A P^T (i, j) = A(perm[i], perm[j]).
[[maybe_unused]] Net permuted(const Net& a, std::span<const Index> perm)
{
  const auto n = a.p.n;
  std::vector<Index> inv(static_cast<std::size_t>(n));
  for (Index k = 0; k < n; ++k) {
    inv[static_cast<std::size_t>(perm[static_cast<std::size_t>(k)])] = k;
  }
  gtlu_mm::Matrix m {.rows = n, .cols = n, .complex = true};
  for (Index j = 0; j < n; ++j) {
    for (Index q = a.p.col_ptr[j]; q < a.p.col_ptr[j + 1]; ++q) {
      m.entries.push_back({.row = inv[static_cast<std::size_t>(a.p.row_idx[q])],
                           .col = inv[static_cast<std::size_t>(j)],
                           .value = a.v[static_cast<std::size_t>(q)]});
    }
  }
  auto [p, v] = gtlu_mm::to_csc<Complex>(m);
  return {.p = std::move(p), .v = std::move(v)};
}

double median(std::vector<double> v)
{
  if (v.empty()) {
    return -1.0;
  }
  std::ranges::sort(v);
  return v[v.size() / 2];
}

template<class F>
double seconds(F&& f)
{
  const auto t0 = Clock::now();
  std::invoke(std::forward<F>(f));
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::vector<Complex> rhs_of(Index n)
{
  std::vector<Complex> b(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < b.size(); ++i) {
    const auto t = static_cast<double>(i);
    b[i] = {std::cos(t), std::sin(0.5 * t)};
  }
  return b;
}

/// One native complex configuration on `a` (already permuted).
nlohmann::json native(const std::string& name,
                      const Net& a,
                      const gtlu::Options& opts,
                      int reps)
{
  nlohmann::json out {{"config", name}};
  gtlu::SymbolicPtr sym;
  const double t_an = seconds(
      [&]
      {
        auto s = gtlu::analyze(gtlu::Backend::builtin, a.p, opts);
        sym = s ? *s : nullptr;
      });
  if (!sym) {
    out["status"] = "analyze_failed";
    return out;
  }
  gtlu::ComplexNumeric lu(sym);
  std::vector<double> tf;
  std::vector<double> ts;
  std::vector<double> th;
  const auto b = rhs_of(a.p.n);
  std::vector<Complex> x;
  for (int r = 0; r <= reps; ++r) {
    gtlu::Expected<> st;
    gtlu::Expected<> sx;
    gtlu::Expected<> sy;
    const double t = seconds([&] { st = lu.factor(a.v); });
    if (!st) {
      out["status"] = "factor_failed";
      out["error"] = st.error().message;
      return out;
    }
    x = b;
    const double s1 = seconds([&] { sx = lu.solve(x); });
    auto y = b;
    const double s2 = seconds([&] { sy = lu.solve_conjugate_transpose(y); });
    if (!sx || !sy) {
      out["status"] = "solve_failed";
      return out;
    }
    if (r > 0) {
      tf.push_back(t);
      ts.push_back(s1);
      th.push_back(s2);
    }
  }
  out["status"] = "ok";
  out["analyze_s"] = t_an;
  out["factor_s"] = median(tf);
  out["solve_s"] = median(ts);
  out["solve_h_s"] = median(th);
  out["fill_nnz"] = lu.fill_nnz();
  out["bytes"] = lu.memory_bytes() + sym->memory_bytes();
  out["omega0"] = gtlu::backward_error(a.p, a.v, x, b).value_or(-1.0);
  out["growth"] = lu.stats().last_growth;
  out["pivot_ratio"] = lu.stats().last_pivot_ratio;
  return out;
}

#if GTLU_GRID_HAS_REAL2N_LU
nlohmann::json real2n_lu(const std::string& name,
                         const Net& a,
                         const gtlu::ComplexReal2nOptions& opts,
                         int reps)
{
  nlohmann::json out {{"config", name}};
  gtlu::ComplexReal2nLu lu;
  gtlu::Expected<> sa;
  const double t_an = seconds([&] { sa = lu.analyze(a.p, opts); });
  if (!sa) {
    out["status"] = "analyze_failed";
    out["error"] = sa.error().message;
    return out;
  }
  std::vector<double> tf;
  std::vector<double> ts;
  std::vector<double> th;
  const auto b = rhs_of(a.p.n);
  std::vector<Complex> x;
  for (int r = 0; r <= reps; ++r) {
    gtlu::Expected<> st;
    gtlu::Expected<> sx;
    gtlu::Expected<> sy;
    const double t = seconds([&] { st = lu.factor(a.v); });
    if (!st) {
      out["status"] = "factor_failed";
      out["error"] = st.error().message;
      return out;
    }
    x = b;
    const double s1 = seconds([&] { sx = lu.solve(x); });
    auto y = b;
    const double s2 = seconds([&] { sy = lu.solve_conjugate_transpose(y); });
    if (!sx || !sy) {
      out["status"] = "solve_failed";
      return out;
    }
    if (r > 0) {
      tf.push_back(t);
      ts.push_back(s1);
      th.push_back(s2);
    }
  }
  auto& num = lu.numeric();
  out["status"] = "ok";
  out["analyze_s"] = t_an;
  out["factor_s"] = median(tf);
  out["solve_s"] = median(ts);
  out["solve_h_s"] = median(th);
  out["omega0"] = gtlu::backward_error(a.p, a.v, x, b).value_or(-1.0);
  if (num) {
    out["fill_nnz"] = num->fill_nnz();
    out["bytes"] = num->memory_bytes() + num->symbolic()->memory_bytes();
    out["growth"] = num->stats().last_growth;
    out["pivot_ratio"] = num->stats().last_pivot_ratio;
  }
  return out;
}
#else
/// This branch's interleaved real 2n form (no rotation).
nlohmann::json own_real2n(const std::string& name,
                          const Net& a,
                          bool blocks,
                          int reps)
{
  nlohmann::json out {{"config", name}};
  const Index n = a.p.n;
  gtlu_mm::Matrix m {.rows = 2 * n, .cols = 2 * n, .complex = false};
  for (Index j = 0; j < n; ++j) {
    for (Index q = a.p.col_ptr[j]; q < a.p.col_ptr[j + 1]; ++q) {
      const Index i = a.p.row_idx[q];
      const auto z = a.v[static_cast<std::size_t>(q)];
      const auto put = [&m](Index r, Index c, double v)
      { m.entries.push_back({.row = r, .col = c, .value = Complex {v, 0.0}}); };
      put(2 * i, 2 * j, z.real());
      put((2 * i) + 1, 2 * j, z.imag());
      put(2 * i, (2 * j) + 1, -z.imag());
      put((2 * i) + 1, (2 * j) + 1, z.real());
    }
  }
  auto [p2, v2] = gtlu_mm::to_csc<double>(m);
  gtlu::Options o;
  if (blocks) {
    for (Index k = 0; k < n; ++k) {
      o.block_pivot_starts.push_back(2 * k);
    }
  } else {
    o.pivoting = gtlu::Pivoting::threshold;
  }
  gtlu::SymbolicPtr sym;
  const double t_an = seconds(
      [&]
      {
        auto s = gtlu::analyze(gtlu::Backend::builtin, p2, o);
        sym = s ? *s : nullptr;
      });
  if (!sym) {
    out["status"] = "analyze_failed";
    return out;
  }
  gtlu::Numeric lu(sym);
  std::vector<double> tf;
  std::vector<double> ts;
  const auto bc = rhs_of(n);
  std::vector<double> b(2 * static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < bc.size(); ++i) {
    b[2 * i] = bc[i].real();
    b[(2 * i) + 1] = bc[i].imag();
  }
  std::vector<double> x;
  for (int r = 0; r <= reps; ++r) {
    gtlu::Expected<> st;
    gtlu::Expected<> sx;
    const double t = seconds([&] { st = lu.factor(v2); });
    if (!st) {
      out["status"] = "factor_failed";
      out["error"] = st.error().message;
      return out;
    }
    x = b;
    const double s1 = seconds([&] { sx = lu.solve(x); });
    if (!sx) {
      out["status"] = "solve_failed";
      return out;
    }
    if (r > 0) {
      tf.push_back(t);
      ts.push_back(s1);
    }
  }
  std::vector<Complex> xc(bc.size());
  for (std::size_t i = 0; i < xc.size(); ++i) {
    xc[i] = {x[2 * i], x[(2 * i) + 1]};
  }
  out["status"] = "ok";
  out["analyze_s"] = t_an;
  out["factor_s"] = median(tf);
  out["solve_s"] = median(ts);
  out["omega0"] = gtlu::backward_error(a.p, a.v, xc, bc).value_or(-1.0);
  out["fill_nnz"] = lu.fill_nnz();
  out["bytes"] = lu.memory_bytes() + sym->memory_bytes();
  out["growth"] = lu.stats().last_growth;
  out["pivot_ratio"] = lu.stats().last_pivot_ratio;
  return out;
}
#endif

}  // namespace

int main(int argc, char** argv)  // NOLINT(bugprone-exception-escape)
{
  std::vector<Index> ks;
  std::vector<double> rxs;
  int reps = 5;
  std::string json_out;
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (std::size_t i = 1; i + 1 < args.size(); i += 2) {
    const std::string a = args[i];
    const std::string v = args[i + 1];
    if (a == "--k") {
      ks.push_back(static_cast<Index>(std::stoi(v)));
    } else if (a == "--rx") {
      rxs.push_back(std::stod(v));
    } else if (a == "--reps") {
      reps = std::max(1, std::stoi(v));
    } else if (a == "--json") {
      json_out = v;
    }
  }
  if (ks.empty()) {
    ks = {30, 100, 200};
  }
  if (rxs.empty()) {
    rxs = {0.0, 0.3};
  }
  nlohmann::json all = nlohmann::json::array();
  std::println("{:>6} {:>5} {:<26} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9}",
               "n",
               "R/X",
               "config",
               "fill",
               "factor_ms",
               "solve_ms",
               "MiB",
               "omega0",
               "growth");
  for (const Index k : ks) {
    for (const double rx : rxs) {
      const auto a = grid(k, rx);
      nlohmann::json runs = nlohmann::json::array();
      runs.push_back(native("native_static_natural", a, {}, reps));
      runs.push_back(
          native("native_threshold_btf_md",
                 a,
                 gtlu::Options {.pivoting = gtlu::Pivoting::threshold},
                 reps));
#if GTLU_GRID_HAS_REAL2N_LU
      if (auto perm = gtlu::amd_order(a.p); perm) {
        runs.push_back(
            native("native_static_amd", permuted(a, *perm), {}, reps));
      }
      using gtlu::Real2nPivot;
      runs.push_back(real2n_lu("r2n_static_amd_rotate", a, {}, reps));
      runs.push_back(real2n_lu(
          "r2n_static_amd_norotate", a, {.rotate_rows = false}, reps));
      runs.push_back(real2n_lu(
          "r2n_block_2x2", a, {.pivot = Real2nPivot::block_2x2}, reps));
      runs.push_back(real2n_lu(
          "r2n_threshold", a, {.pivot = Real2nPivot::threshold}, reps));
#else
      runs.push_back(
          own_real2n("r2n_blocks_natural", a, /*blocks=*/true, reps));
      runs.push_back(
          own_real2n("r2n_threshold_btf_md", a, /*blocks=*/false, reps));
#endif
      for (const auto& r : runs) {
        if (r["status"] != "ok") {
          std::println("{:>6} {:>5} {:<26} {}",
                       k * k,
                       rx,
                       r["config"].get<std::string>(),
                       r.value("error", r["status"].get<std::string>()));
          continue;
        }
        std::println(
            "{:>6} {:>5} {:<26} {:>10} {:>10.2f} {:>10.3f} {:>9.1f} {:>9.1e} "
            "{:>9.2e}",
            k * k,
            rx,
            r["config"].get<std::string>(),
            r["fill_nnz"].get<std::size_t>(),
            r["factor_s"].get<double>() * 1e3,
            r["solve_s"].get<double>() * 1e3,
            static_cast<double>(r["bytes"].get<std::size_t>()) / 1048576.0,
            r["omega0"].get<double>(),
            r["growth"].get<double>());
      }
      all.push_back({{"n", k * k}, {"rx", rx}, {"runs", runs}});
    }
  }
  if (!json_out.empty()) {
    std::ofstream(json_out) << all.dump(1);
  }
  return 0;
}
