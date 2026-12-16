// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lsq_cases.cpp
 * @brief     Rectangular cases, the dense SVD reference and the
 *            least-squares routes (see lsq_cases.hpp)
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lsq_cases.hpp"

#include <gtlu/rect_lu.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>

namespace gtlu_lsq
{

namespace
{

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

}  // namespace

void finish(Rect& a)
{
  gtlu::RectPatternBuilder pb(a.m, a.n);
  for (const auto& e : a.entries) {
    pb.add(e.row, e.col);
  }
  gtlu::IndexVector<Index> slot;
  a.pattern = pb.finish(slot);
  a.values.assign(ux(a.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < a.entries.size(); ++k) {
    const Index s = slot[static_cast<Index>(k)];
    if (s >= 0) {
      a.values[ux(s)] += a.entries[k].value;
    }
  }
}

Rect transposed(const Rect& a)
{
  Rect t;
  t.name = a.name + "^T";
  t.family = a.family;
  t.m = a.n;
  t.n = a.m;
  t.entries.reserve(a.entries.size());
  for (const auto& e : a.entries) {
    t.entries.push_back({
        .row = e.col,
        .col = e.row,
        .value = e.value,
    });
  }
  finish(t);
  return t;
}

std::vector<double> apply(const Rect& a,
                          const std::vector<double>& x,
                          bool transpose)
{
  const auto& p = a.pattern;
  std::vector<double> y(ux(transpose ? p.n : p.m), 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      if (transpose) {
        y[ux(j)] += a.values[ux(q)] * x[ux(i)];
      } else {
        y[ux(i)] += a.values[ux(q)] * x[ux(j)];
      }
    }
  }
  return y;
}

Graph synthetic_grid(Index buses, Index chords, std::uint32_t seed)
{
  Graph g;
  g.buses = buses;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> bu(1.0, 20.0);
  std::set<std::pair<Index, Index>> seen;
  const auto add = [&](Index i, Index j)
  {
    const auto key = std::minmax(i, j);
    if (i == j || !seen.insert(key).second) {
      return;
    }
    g.branches.push_back({
        .from = i,
        .to = j,
        .b = bu(rng),
    });
  };
  for (Index i = 0; i < buses; ++i) {
    add(i, (i + 1) % buses);
  }
  std::uniform_int_distribution<Index> pick(0, buses - 1);
  for (Index c = 0;
       c < chords * 4 && std::cmp_less(g.branches.size(), ux(buses + chords));
       ++c)
  {
    add(pick(rng), pick(rng));
  }
  return g;
}

Graph two_area_grid(Index per_area,
                    Index chords,
                    double tie_b,
                    std::uint32_t seed)
{
  auto g = synthetic_grid(per_area, chords, seed);
  const auto h = synthetic_grid(per_area, chords, seed + 1);
  for (const auto& br : h.branches) {
    g.branches.push_back({
        .from = br.from + per_area,
        .to = br.to + per_area,
        .b = br.b,
    });
  }
  g.buses = 2 * per_area;
  g.branches.push_back({
      .from = per_area / 2,
      .to = per_area + (per_area / 3),
      .b = tie_b,
  });
  return g;
}

std::optional<Graph> graph_from_mtx(const std::filesystem::path& p)
{
  const auto a = read_mtx(p);
  if (!a || a->m != a->n) {
    return std::nullopt;
  }
  Graph g;
  g.buses = a->m;
  for (Index j = 0; j < a->n; ++j) {
    for (Index q = a->pattern.col_ptr[j]; q < a->pattern.col_ptr[j + 1]; ++q) {
      const Index i = a->pattern.row_idx[q];
      const double v = a->values[ux(q)];
      if (i > j && v != 0.0) {
        g.branches.push_back({
            .from = j,
            .to = i,
            .b = std::abs(v),
        });
      }
    }
  }
  return g;
}

Rect incidence(const Graph& g)
{
  Rect a;
  a.name = "incidence";
  a.family = "incidence";
  a.m = static_cast<Index>(g.branches.size());
  a.n = g.buses - 1;
  for (std::size_t l = 0; l < g.branches.size(); ++l) {
    const auto& br = g.branches[l];
    const auto row = static_cast<Index>(l);
    if (br.from != 0) {
      a.entries.push_back({.row = row, .col = br.from - 1, .value = 1.0});
    }
    if (br.to != 0) {
      a.entries.push_back({.row = row, .col = br.to - 1, .value = -1.0});
    }
  }
  finish(a);
  return a;
}

Rect branch_flow(const Graph& g)
{
  Rect a;
  a.name = "branch_flow";
  a.family = "b_ptdf";
  a.m = static_cast<Index>(g.branches.size());
  a.n = g.buses - 1;
  for (std::size_t l = 0; l < g.branches.size(); ++l) {
    const auto& br = g.branches[l];
    const auto row = static_cast<Index>(l);
    if (br.from != 0) {
      a.entries.push_back({.row = row, .col = br.from - 1, .value = br.b});
    }
    if (br.to != 0) {
      a.entries.push_back({.row = row, .col = br.to - 1, .value = -br.b});
    }
  }
  finish(a);
  return a;
}

Rect se_jacobian(const Graph& g, double sigma_inj, double sigma_flow)
{
  Rect a;
  a.name = "se_jacobian";
  a.family = "state_estimation";
  a.m = g.buses + static_cast<Index>(g.branches.size());
  a.n = g.buses - 1;
  const double wi = 1.0 / sigma_inj;
  const double wf = 1.0 / sigma_flow;
  const auto put = [&](Index row, Index bus, double v)
  {
    if (bus != 0) {
      a.entries.push_back({.row = row, .col = bus - 1, .value = v});
    }
  };
  for (std::size_t l = 0; l < g.branches.size(); ++l) {
    const auto& br = g.branches[l];
    // injections: P_i = sum_l b_l (θ_i - θ_j)
    put(br.from, br.from, wi * br.b);
    put(br.from, br.to, -wi * br.b);
    put(br.to, br.to, wi * br.b);
    put(br.to, br.from, -wi * br.b);
    // flow measurement
    const Index row = g.buses + static_cast<Index>(l);
    put(row, br.from, wf * br.b);
    put(row, br.to, -wf * br.b);
  }
  finish(a);
  return a;
}

Rect stacked(const Rect& square, Index extra, std::uint32_t seed)
{
  Rect a;
  a.name = square.name + "+stacked";
  a.family = "stacked";
  a.m = square.m + extra;
  a.n = square.n;
  a.entries = square.entries;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.5, 1.5);
  std::uniform_int_distribution<Index> pick(0, square.m - 1);
  // rows of the square matrix by row
  std::vector<std::vector<std::pair<Index, double>>> rows(ux(square.m));
  for (const auto& e : square.entries) {
    rows[ux(e.row)].emplace_back(e.col, e.value);
  }
  for (Index k = 0; k < extra; ++k) {
    const Index src = pick(rng);
    const double f = u(rng);
    for (const auto& [c, v] : rows[ux(src)]) {
      a.entries.push_back({.row = square.m + k, .col = c, .value = f * v});
    }
  }
  finish(a);
  return a;
}

Rect lauchli(Index n, double delta)
{
  Rect a;
  a.name = "lauchli";
  a.family = "lauchli";
  a.m = n + 1;
  a.n = n;
  for (Index j = 0; j < n; ++j) {
    a.entries.push_back({.row = 0, .col = j, .value = 1.0});
    a.entries.push_back({.row = j + 1, .col = j, .value = delta});
  }
  finish(a);
  return a;
}

Rect random_tall(Index m, Index n, Index per_col, std::uint32_t seed)
{
  Rect a;
  a.name = "random_tall";
  a.family = "random";
  a.m = m;
  a.n = n;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<Index> pick(0, m - 1);
  for (Index j = 0; j < n; ++j) {
    std::set<Index> rows {j % m};
    while (std::cmp_less(rows.size(), ux(std::min(per_col, m)))) {
      rows.insert(pick(rng));
    }
    for (const Index i : rows) {
      a.entries.push_back(
          {.row = i, .col = j, .value = i == j % m ? 4.0 + u(rng) : u(rng)});
    }
  }
  finish(a);
  return a;
}

Rect duplicate_column(const Rect& a, Index src, Index dst)
{
  Rect b;
  b.name = a.name + "+dupcol";
  b.family = a.family;
  b.m = a.m;
  b.n = a.n;
  for (const auto& e : a.entries) {
    if (e.col != dst) {
      b.entries.push_back(e);
    }
    if (e.col == src) {
      b.entries.push_back({.row = e.row, .col = dst, .value = e.value});
    }
  }
  finish(b);
  return b;
}

Rect zero_column(const Rect& a, Index j)
{
  Rect b;
  b.name = a.name + "+zerocol";
  b.family = a.family;
  b.m = a.m;
  b.n = a.n;
  for (const auto& e : a.entries) {
    if (e.col != j) {
      b.entries.push_back(e);
    }
  }
  finish(b);
  return b;
}

Rect perturbed(const Rect& a, double eps, std::uint32_t seed)
{
  Rect b = a;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (auto& v : b.values) {
    v *= 1.0 + (eps * u(rng));
  }
  return b;
}

std::optional<Rect> lp_from_mps(const std::filesystem::path& p, bool slacks)
{
  std::ifstream in(p);
  if (!in) {
    return std::nullopt;
  }
  Rect a;
  a.name = p.stem().string() + (slacks ? "[A|I]" : "[A]");
  a.family = "lp";
  std::unordered_map<std::string, Index> rows;
  std::unordered_map<std::string, Index> cols;
  std::set<std::string> objective;
  std::string line;
  std::string section;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '*') {
      continue;
    }
    std::istringstream ss(line);
    if (line[0] != ' ' && line[0] != '\t') {
      ss >> section;
      if (section == "RHS" || section == "RANGES" || section == "BOUNDS"
          || section == "ENDATA")
      {
        break;
      }
      continue;
    }
    if (section == "ROWS") {
      std::string type;
      std::string name;
      ss >> type >> name;
      if (type == "N") {
        objective.insert(name);
      } else {
        rows.emplace(name, static_cast<Index>(rows.size()));
      }
    } else if (section == "COLUMNS") {
      std::string col;
      ss >> col;
      if (line.contains("MARKER")) {
        continue;
      }
      const auto [it, added] =
          cols.emplace(col, static_cast<Index>(cols.size()));
      std::string row;
      double v = 0.0;
      while (ss >> row >> v) {
        if (objective.contains(row)) {
          continue;
        }
        const auto r = rows.find(row);
        if (r == rows.end()) {
          return std::nullopt;
        }
        a.entries.push_back({.row = r->second, .col = it->second, .value = v});
      }
    }
  }
  a.m = static_cast<Index>(rows.size());
  a.n = static_cast<Index>(cols.size());
  if (slacks) {
    for (Index i = 0; i < a.m; ++i) {
      a.entries.push_back({.row = i, .col = a.n + i, .value = 1.0});
    }
    a.n += a.m;
  }
  finish(a);
  return a;
}

std::optional<Rect> read_mtx(const std::filesystem::path& p)
{
  std::ifstream in(p);
  if (!in) {
    return std::nullopt;
  }
  std::string line;
  if (!std::getline(in, line) || !line.starts_with("%%MatrixMarket")) {
    return std::nullopt;
  }
  std::string lower = line;
  std::ranges::transform(
      lower, lower.begin(), [](unsigned char c) { return std::tolower(c); });
  if (!lower.contains("coordinate")) {
    return std::nullopt;
  }
  const bool pattern = lower.contains("pattern");
  const bool symmetric = lower.contains(" symmetric");
  const bool skew = lower.contains("skew-symmetric");
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  std::istringstream hs(line);
  Rect a;
  a.name = p.stem().string();
  a.family = "mtx";
  std::int64_t nz = 0;
  hs >> a.m >> a.n >> nz;
  for (std::int64_t k = 0; k < nz; ++k) {
    Index i = 0;
    Index j = 0;
    double v = 1.0;
    if (!(in >> i >> j)) {
      return std::nullopt;
    }
    if (!pattern) {
      in >> v;
    }
    a.entries.push_back({.row = i - 1, .col = j - 1, .value = v});
    if ((symmetric || skew) && i != j) {
      a.entries.push_back({.row = j - 1, .col = i - 1, .value = skew ? -v : v});
    }
  }
  finish(a);
  if (a.pattern.col_ptr.empty()) {
    return std::nullopt;
  }
  return a;
}

Index Svd::rank(double tol) const
{
  if (sigma.empty()) {
    return 0;
  }
  const double t = tol < 0.0
      ? static_cast<double>(std::max(m, n)) * k_eps * sigma.front()
      : tol;
  return static_cast<Index>(
      std::ranges::count_if(sigma, [&](double s) { return s > t; }));
}

double Svd::kappa() const
{
  const Index r = rank();
  if (r == 0) {
    return std::numeric_limits<double>::infinity();
  }
  return sigma.front() / sigma[ux(r - 1)];
}

std::vector<double> Svd::pinv_solve(const std::vector<double>& b,
                                    double tol) const
{
  const auto k = sigma.size();
  const double t = tol < 0.0 && !sigma.empty()
      ? static_cast<double>(std::max(m, n)) * k_eps * sigma.front()
      : tol;
  std::vector<double> x(ux(n), 0.0);
  for (std::size_t c = 0; c < k; ++c) {
    if (!(sigma[c] > t)) {
      continue;
    }
    double s = 0.0;
    for (Index i = 0; i < m; ++i) {
      s += u[(c * ux(m)) + ux(i)] * b[ux(i)];
    }
    s /= sigma[c];
    for (Index j = 0; j < n; ++j) {
      x[ux(j)] += v[(c * ux(n)) + ux(j)] * s;
    }
  }
  return x;
}

std::optional<Svd> dense_svd(const Rect& a, Index max_dim)
{
  if (std::max(a.m, a.n) > max_dim) {
    return std::nullopt;
  }
  // work on the tall orientation: W (rows x cols) column-major
  const bool flip = a.m < a.n;
  const Index rows = flip ? a.n : a.m;
  const Index cols = flip ? a.m : a.n;
  std::vector<double> w(ux(rows) * ux(cols), 0.0);
  for (Index j = 0; j < a.n; ++j) {
    for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
      const Index i = a.pattern.row_idx[q];
      const double v = a.values[ux(q)];
      if (flip) {
        w[(ux(i) * ux(rows)) + ux(j)] = v;
      } else {
        w[(ux(j) * ux(rows)) + ux(i)] = v;
      }
    }
  }
  std::vector<double> vv(ux(cols) * ux(cols), 0.0);
  for (Index j = 0; j < cols; ++j) {
    vv[(ux(j) * ux(cols)) + ux(j)] = 1.0;
  }
  const auto col = [&](std::vector<double>& mat, Index ld, Index j)
  { return mat.data() + (ux(j) * ux(ld)); };
  for (int sweep = 0; sweep < 80; ++sweep) {
    bool rotated = false;
    for (Index p = 0; p < cols - 1; ++p) {
      for (Index q = p + 1; q < cols; ++q) {
        double alpha = 0.0;
        double beta = 0.0;
        double gamma = 0.0;
        const double* wp = col(w, rows, p);
        const double* wq = col(w, rows, q);
        for (Index i = 0; i < rows; ++i) {
          alpha += wp[i] * wp[i];
          beta += wq[i] * wq[i];
          gamma += wp[i] * wq[i];
        }
        if (gamma == 0.0 || std::abs(gamma) <= k_eps * std::sqrt(alpha * beta))
        {
          continue;
        }
        rotated = true;
        const double zeta = (beta - alpha) / (2.0 * gamma);
        const double t = (zeta >= 0.0 ? 1.0 : -1.0)
            / (std::abs(zeta) + std::sqrt(1.0 + (zeta * zeta)));
        const double c = 1.0 / std::sqrt(1.0 + (t * t));
        const double s = c * t;
        double* mp = col(w, rows, p);
        double* mq = col(w, rows, q);
        for (Index i = 0; i < rows; ++i) {
          const double xp = mp[i];
          const double xq = mq[i];
          mp[i] = (c * xp) - (s * xq);
          mq[i] = (s * xp) + (c * xq);
        }
        double* vp = col(vv, cols, p);
        double* vq = col(vv, cols, q);
        for (Index i = 0; i < cols; ++i) {
          const double xp = vp[i];
          const double xq = vq[i];
          vp[i] = (c * xp) - (s * xq);
          vq[i] = (s * xp) + (c * xq);
        }
      }
    }
    if (!rotated) {
      break;
    }
  }
  std::vector<double> sig(ux(cols));
  for (Index j = 0; j < cols; ++j) {
    double s = 0.0;
    const double* wj = col(w, rows, j);
    for (Index i = 0; i < rows; ++i) {
      s += wj[i] * wj[i];
    }
    sig[ux(j)] = std::sqrt(s);
  }
  std::vector<Index> ord(ux(cols));
  std::ranges::iota(ord, Index {0});
  std::ranges::stable_sort(
      ord, [&](Index x, Index y) { return sig[ux(x)] > sig[ux(y)]; });
  Svd out;
  out.m = a.m;
  out.n = a.n;
  std::vector<double> uu(ux(rows) * ux(cols), 0.0);
  std::vector<double> vs(ux(cols) * ux(cols), 0.0);
  for (Index c = 0; c < cols; ++c) {
    const Index j = ord[ux(c)];
    const double s = sig[ux(j)];
    out.sigma.push_back(s);
    for (Index i = 0; i < rows; ++i) {
      uu[(ux(c) * ux(rows)) + ux(i)] = s > 0.0 ? col(w, rows, j)[i] / s : 0.0;
    }
    for (Index i = 0; i < cols; ++i) {
      vs[(ux(c) * ux(cols)) + ux(i)] = col(vv, cols, j)[i];
    }
  }
  // A = U S V^T; for the flipped A^T = U S V^T, A = V S U^T
  if (flip) {
    out.u = std::move(vs);
    out.v = std::move(uu);
  } else {
    out.u = std::move(uu);
    out.v = std::move(vs);
  }
  return out;
}

double norm2(const std::vector<double>& x)
{
  double scale = 0.0;
  for (const double v : x) {
    scale = std::max(scale, std::abs(v));
  }
  if (scale == 0.0 || !std::isfinite(scale)) {
    return scale;
  }
  double s = 0.0;
  for (const double v : x) {
    s += (v / scale) * (v / scale);
  }
  return scale * std::sqrt(s);
}

double rel_err(const std::vector<double>& x, const std::vector<double>& y)
{
  std::vector<double> d(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    d[i] = x[i] - y[i];
  }
  const double ny = norm2(y);
  return ny > 0.0 ? norm2(d) / ny : norm2(d);
}

double fro(const Rect& a)
{
  return norm2(a.values);
}

const char* route_name(Route r)
{
  switch (r) {
    case Route::qr:
      return "qr";
    case Route::csne:
      return "csne";
    case Route::normal_lu:
      return "normal_lu";
    case Route::augmented_lu:
      return "augmented_lu";
    case Route::peters_wilkinson:
      return "peters_wilkinson";
  }
  return "unknown";
}

std::optional<Route> parse_route(const std::string& s)
{
  for (const auto r : all_routes()) {
    if (s == route_name(r)) {
      return r;
    }
  }
  return std::nullopt;
}

std::vector<Route> all_routes()
{
  return {
      Route::qr,
      Route::csne,
      Route::normal_lu,
      Route::augmented_lu,
      Route::peters_wilkinson,
  };
}

namespace
{

RouteResult route_qr(const Rect& a,
                     const std::vector<double>& b,
                     gtlu::QrKernel kernel,
                     bool basic)
{
  RouteResult r;
  gtlu::QrOptions o;
  o.kernel = kernel;
  o.rank_policy =
      basic ? gtlu::QrRankPolicy::basic : gtlu::QrRankPolicy::report;
  auto t0 = Clock::now();
  auto sym = gtlu::analyze_qr(a.pattern, o);
  r.analyze_s = secs(t0);
  if (!sym) {
    r.failure = sym.error().message;
    return r;
  }
  gtlu::QrNumeric num(*sym);
  t0 = Clock::now();
  if (auto ok = num.factor(a.values); !ok) {
    r.failure = ok.error().message;
    return r;
  }
  r.factor_s = secs(t0);
  r.x.assign(ux(a.n), 0.0);
  t0 = Clock::now();
  auto rep = num.solve(b, r.x);
  r.solve_s = secs(t0);
  r.rank = num.rank();
  r.bytes = (*sym)->memory_bytes() + num.memory_bytes();
  r.fill = (*sym)->nnz_r() + (*sym)->nnz_v();
  if (!rep) {
    r.failure = rep.error().message;
    return r;
  }
  r.kappa_route = rep->kappa;
  r.accurate = rep->accurate;
  r.ok = true;
  return r;
}

/// The pattern + scattered values of A^T A (augmented = false) or of
/// [αI A; A^T 0] (augmented = true); the pattern does not depend on α.
struct LuSystem
{
  gtlu::Pattern pattern;
  std::vector<double> values;
  gtlu::IndexVector<Index> slot;
  std::vector<std::size_t> diag;  ///< augmented: the slots of αI
};

[[nodiscard]] LuSystem build_lu_system(const Rect& a, bool augmented)
{
  const auto& p = a.pattern;
  const Index n = augmented ? a.m + a.n : a.n;
  gtlu::RawPatternBuilder pb(n);
  std::vector<double> vals;
  if (augmented) {
    for (Index i = 0; i < a.m; ++i) {
      pb.add(i, i);
      vals.push_back(1.0);
    }
    for (Index j = 0; j < a.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        const Index i = p.row_idx[q];
        pb.add(i, a.m + j);
        vals.push_back(a.values[ux(q)]);
        pb.add(a.m + j, i);
        vals.push_back(a.values[ux(q)]);
      }
    }
  } else {
    // A^T A from the rows of A
    std::vector<std::vector<std::pair<Index, double>>> rows(ux(a.m));
    for (Index j = 0; j < a.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        rows[ux(p.row_idx[q])].emplace_back(j, a.values[ux(q)]);
      }
    }
    for (Index j = 0; j < a.n; ++j) {
      pb.add(j, j);  // keep the diagonal even for an empty column
      vals.push_back(0.0);
    }
    for (const auto& row : rows) {
      for (const auto& [c1, v1] : row) {
        for (const auto& [c2, v2] : row) {
          pb.add(c1, c2);
          vals.push_back(v1 * v2);
        }
      }
    }
  }
  LuSystem sys;
  sys.pattern = pb.finish(sys.slot);
  sys.values.assign(ux(sys.pattern.nnz()), 0.0);
  for (Index e = 0; e < sys.slot.size(); ++e) {
    sys.values[ux(sys.slot[e])] += vals[ux(e)];
  }
  if (augmented) {
    for (Index i = 0; i < a.m; ++i) {
      sys.diag.push_back(ux(sys.slot[i]));
    }
  }
  return sys;
}

[[nodiscard]] double pow2_near(double v)
{
  return std::ldexp(1.0, static_cast<int>(std::lround(std::log2(v))));
}

RouteResult route_lu(const Rect& a,
                     const std::vector<double>& b,
                     bool augmented,
                     AugmentedScaling scaling = AugmentedScaling::bjorck)
{
  RouteResult r;
  auto t0 = Clock::now();
  auto sys = build_lu_system(a, augmented);
  const auto values_at = [&](double alpha)
  {
    auto v = sys.values;
    for (const auto d : sys.diag) {
      v[d] = alpha;
    }
    return v;
  };
  gtlu::Options o;
  o.pivoting = gtlu::Pivoting::threshold;
  o.ordering = gtlu::Ordering::btf_md;
  const Index n = sys.pattern.n;
  auto sym = gtlu::analyze(gtlu::Backend::builtin, std::move(sys.pattern), o);
  r.analyze_s = secs(t0);
  if (!sym) {
    r.failure = sym.error().message;
    return r;
  }
  gtlu::Numeric num(*sym);
  double alpha = 1.0;
  if (augmented && scaling == AugmentedScaling::bjorck) {
    alpha = pow2_near(std::sqrt(k_eps)
                      * std::max(fro(a), std::numeric_limits<double>::min()));
  }
  auto values = augmented ? values_at(alpha) : sys.values;
  t0 = Clock::now();
  // bjorck: when α0 is far above σ_min (κ(K) ≈ α0 σ_1 / σ_min^2) the
  // first factorization meets tiny pivots; step α0 down by 2^-10 (at most
  // 4 times) until it factors, then refine α from the factor
  const int tries = augmented && scaling == AugmentedScaling::bjorck ? 5 : 1;
  for (int t = 0;; ++t) {
    auto ok = num.factor(values);
    ++r.factors;
    if (ok) {
      break;
    }
    if (t + 1 >= tries) {
      r.failure = ok.error().message;
      return r;
    }
    alpha = std::ldexp(alpha, -10);
    values = values_at(alpha);
  }
  if (augmented && scaling == AugmentedScaling::bjorck && a.n > 0) {
    // power steps on -K^-1 restricted to x: y = α (A^T A)^-1 c
    std::vector<double> c(ux(a.n), 1.0 / std::sqrt(static_cast<double>(a.n)));
    double mu = 0.0;
    std::vector<double> w(ux(n));
    for (int it = 0; it < 8; ++it) {
      std::ranges::fill(w, 0.0);
      std::ranges::copy(c, w.begin() + a.m);
      if (!num.solve(w)) {
        break;
      }
      std::vector<double> y(w.begin() + a.m, w.end());
      mu = norm2(y);
      if (!(mu > 0.0) || !std::isfinite(mu)) {
        break;
      }
      for (std::size_t k = 0; k < y.size(); ++k) {
        c[k] = y[k] / mu;
      }
    }
    if (mu > 0.0 && std::isfinite(mu)) {
      // mu ≈ α / σ_min^2
      const double smin = std::sqrt(alpha / mu);
      const double target = pow2_near(smin / std::numbers::sqrt2);
      if (target > 4.0 * alpha || target < alpha / 4.0) {
        alpha = target;
        values = values_at(alpha);
        ++r.factors;
        if (auto ok = num.factor(values); !ok) {
          r.failure = ok.error().message;
          return r;
        }
      }
    }
  }
  r.alpha = augmented ? alpha : -1.0;
  r.factor_s = secs(t0);
  std::vector<double> rhs;
  if (augmented) {
    rhs = b;
    rhs.resize(ux(n), 0.0);
  } else {
    rhs = apply(a, b, /*transpose=*/true);
  }
  t0 = Clock::now();
  if (auto ok = num.solve(rhs); !ok) {
    r.failure = ok.error().message;
    return r;
  }
  r.solve_s = secs(t0);
  r.x.assign(rhs.begin() + (augmented ? a.m : 0), rhs.end());
  r.bytes = (*sym)->memory_bytes() + num.memory_bytes();
  r.fill = static_cast<Index>(num.fill_nnz());
  if (auto k = num.condest(values); k) {
    r.kappa_route = *k;
  }
  r.ok = std::ranges::all_of(r.x, [](double v) { return std::isfinite(v); });
  if (!r.ok) {
    r.failure = "non-finite solution";
  }
  return r;
}

RouteResult route_pw(const Rect& a, const std::vector<double>& b)
{
  RouteResult r;
  gtlu::RectLuOptions o;
  o.ordering = gtlu::ColumnOrdering::colamd;
  auto t0 = Clock::now();
  auto sym = gtlu::analyze_rect_lu(a.pattern, o);
  r.analyze_s = secs(t0);
  if (!sym) {
    r.failure = sym.error().message;
    return r;
  }
  gtlu::RectLuNumeric num(*sym);
  t0 = Clock::now();
  if (auto ok = num.factor(a.values); !ok) {
    r.failure = ok.error().message;
    return r;
  }
  r.factor_s = secs(t0);
  r.x.assign(ux(a.n), 0.0);
  t0 = Clock::now();
  auto rep = num.least_squares(b, r.x);
  r.solve_s = secs(t0);
  r.rank = num.rank();
  r.bytes = num.memory_bytes();
  r.fill = num.stats().nnz_l + num.stats().nnz_u;
  if (!rep) {
    r.failure = rep.error().message;
    return r;
  }
  r.kappa_route = rep->kappa;
  r.ok = true;
  return r;
}

}  // namespace

RouteResult solve_augmented(const Rect& a,
                            const std::vector<double>& b,
                            AugmentedScaling scaling)
{
  return route_lu(a, b, /*augmented=*/true, scaling);
}

RouteResult solve_route(const Rect& a,
                        const std::vector<double>& b,
                        Route route,
                        bool basic)
{
  switch (route) {
    case Route::qr:
      return route_qr(a, b, gtlu::QrKernel::householder, basic);
    case Route::csne:
      return route_qr(a, b, gtlu::QrKernel::givens, basic);
    case Route::normal_lu:
      return route_lu(a, b, /*augmented=*/false);
    case Route::augmented_lu:
      return route_lu(a, b, /*augmented=*/true);
    case Route::peters_wilkinson:
      return route_pw(a, b);
  }
  return {};
}

LsqQuality quality(const Rect& a,
                   const std::vector<double>& b,
                   const std::vector<double>& x,
                   const std::vector<double>* x_ref,
                   bool with_kw)
{
  LsqQuality q;
  auto ax = apply(a, x);
  std::vector<double> r(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    r[i] = b[i] - ax[i];
  }
  const auto atr = apply(a, r, /*transpose=*/true);
  const double af = fro(a);
  const double rn = norm2(r);
  const double xn = norm2(x);
  const double den = (af * rn) + (af * af * xn);
  q.opt = den > 0.0 ? norm2(atr) / den : norm2(atr);
  const double rden = (af * xn) + norm2(b);
  q.resid = rden > 0.0 ? rn / rden : rn;
  if (x_ref != nullptr) {
    q.fwd = rel_err(x, *x_ref);
  }
  if (with_kw && xn > 0.0) {
    if (rn == 0.0) {
      q.kw = 0.0;
    } else {
      // (A^T A + α^2 I)^-1 A^T r = argmin ||[A; α I] y - [r; 0]||
      const double alpha = rn / xn;
      Rect s;
      s.m = a.m + a.n;
      s.n = a.n;
      s.entries = a.entries;
      for (Index j = 0; j < a.n; ++j) {
        s.entries.push_back({.row = a.m + j, .col = j, .value = alpha});
      }
      finish(s);
      std::vector<double> rhs = r;
      rhs.resize(ux(s.m), 0.0);
      auto sym = gtlu::analyze_qr(s.pattern, {});
      if (sym) {
        gtlu::QrNumeric num(*sym);
        std::vector<double> y(ux(a.n), 0.0);
        if (num.factor(s.values) && num.solve(rhs, y)) {
          double vy = 0.0;
          for (std::size_t j = 0; j < y.size(); ++j) {
            vy += atr[j] * y[j];
          }
          q.kw = std::sqrt(std::max(vy, 0.0)) / xn / af;
        }
      }
    }
  }
  return q;
}

double wedin_bound(
    double kappa, double eps, double rnorm, double anorm, double xnorm)
{
  const double ke = kappa * eps;
  if (!(ke < 1.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double ratio = (anorm * xnorm) > 0.0 ? rnorm / (anorm * xnorm) : 0.0;
  return ke / (1.0 - ke) * (2.0 + ((kappa + 1.0) * ratio));
}

}  // namespace gtlu_lsq
