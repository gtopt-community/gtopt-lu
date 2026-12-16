// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      singular.cpp
 * @brief     Exactly singular matrices and the singular contract
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <random>

#include "singular.hpp"

namespace gtlu_bench
{

namespace
{

void put(Matrix& m, gtlu::Index r, gtlu::Index c, double v)
{
  m.entries.push_back({.row = r, .col = c, .value = v});
}

/// A diagonally dominant random sparse base with integer values (sums of
/// integers stay exact, so the singular cases below are exactly singular).
[[nodiscard]] Matrix int_base(int n, std::mt19937& rng)
{
  std::uniform_int_distribution<int> val(-3, 3);
  std::uniform_int_distribution<int> col(0, n - 1);
  Matrix m;
  m.n = n;
  for (int i = 0; i < n; ++i) {
    put(m, i, i, 20.0);
    if (i + 1 < n) {
      put(m, i, i + 1, -1.0);
      put(m, i + 1, i, -2.0);
    }
    for (int k = 0; k < 2; ++k) {
      const int j = col(rng);
      if (j != i) {
        put(m, i, j, val(rng));
      }
    }
  }
  return m;
}

[[nodiscard]] std::vector<Entry> row_of(const Matrix& m, gtlu::Index r)
{
  std::vector<Entry> out;
  for (const auto& e : m.entries) {
    if (e.row == r) {
      out.push_back(e);
    }
  }
  return out;
}

/// A graph Laplacian of `edges` with integer weights (exact row sums).
void laplacian(Matrix& m,
               const std::vector<std::pair<int, int>>& edges,
               std::mt19937& rng,
               int skip_bus)
{
  std::uniform_int_distribution<int> w(1, 9);
  std::vector<double> diag(static_cast<std::size_t>(m.n), 0.0);
  const auto map = [&](int b)
  { return skip_bus < 0 || b < skip_bus ? b : b - 1; };
  for (const auto& [a, b] : edges) {
    const double bij = w(rng);
    if (a != skip_bus) {
      diag[static_cast<std::size_t>(map(a))] += bij;
    }
    if (b != skip_bus) {
      diag[static_cast<std::size_t>(map(b))] += bij;
    }
    if (a != skip_bus && b != skip_bus) {
      put(m, map(a), map(b), -bij);
      put(m, map(b), map(a), -bij);
    }
  }
  for (gtlu::Index i = 0; i < m.n; ++i) {
    put(m, i, i, diag[static_cast<std::size_t>(i)]);
  }
}

/// A meshed network of `n` buses: a ring with chords.
[[nodiscard]] std::vector<std::pair<int, int>> mesh(int first,
                                                    int n,
                                                    std::mt19937& rng)
{
  std::vector<std::pair<int, int>> e;
  e.reserve(static_cast<std::size_t>(n) * 2);
  std::uniform_int_distribution<int> pick(0, n - 1);
  for (int i = 0; i < n; ++i) {
    e.emplace_back(first + i, first + ((i + 1) % n));
  }
  for (int k = 0; k < n / 3; ++k) {
    const int a = pick(rng);
    const int b = pick(rng);
    if (a != b) {
      e.emplace_back(first + a, first + b);
    }
  }
  return e;
}

}  // namespace

const std::vector<std::string>& singular_generators()
{
  static const std::vector<std::string> names {
      "empty_row",
      "empty_col",
      "structural_deficient",
      "duplicate_row",
      "duplicate_col",
      "combination_row",
      "cancellation",
      "low_rank",
      "island_b",
      "laplacian",
      "ac_nose",
      "lp_basis",
      "dae_loop",
  };
  return names;
}

std::optional<Matrix> make_singular(const std::string& name,
                                    int size,
                                    std::uint32_t seed)
{
  std::mt19937 rng(seed);
  size = std::max(size, 6);
  Matrix m;
  const int k = size / 2;
  if (name == "empty_row" || name == "empty_col") {
    const auto b = int_base(size, rng);
    m.n = b.n;
    for (const auto& e : b.entries) {
      if ((name == "empty_row" ? e.row : e.col) != k) {
        m.entries.push_back(e);
      }
    }
    m.expect = "structural";
    m.rank = size - 1;
  } else if (name == "structural_deficient") {
    // columns k and k+1 only in row k: two columns, one row
    const auto b = int_base(size, rng);
    m.n = b.n;
    for (const auto& e : b.entries) {
      if (e.col != k && e.col != k + 1) {
        m.entries.push_back(e);
      }
    }
    put(m, k, k, 1.0);
    put(m, k, k + 1, 2.0);
    m.expect = "structural";
    m.rank = size - 1;
  } else if (name == "duplicate_row" || name == "combination_row") {
    const auto b = int_base(size, rng);
    m.n = b.n;
    for (const auto& e : b.entries) {
      if (e.row != k) {
        m.entries.push_back(e);
      }
    }
    for (auto e : row_of(b, 0)) {
      e.row = k;
      m.entries.push_back(e);
    }
    if (name == "combination_row") {
      for (auto e : row_of(b, size - 1)) {
        e.row = k;
        e.value *= 2.0;
        m.entries.push_back(e);
      }
    }
    m.expect = "numerical";
    m.rank = size - 1;
  } else if (name == "duplicate_col") {
    const auto b = int_base(size, rng);
    m.n = b.n;
    for (const auto& e : b.entries) {
      if (e.col != k) {
        m.entries.push_back(e);
      }
      if (e.col == 1) {
        m.entries.push_back({.row = e.row, .col = k, .value = e.value});
      }
    }
    m.expect = "numerical";
    m.rank = size - 1;
  } else if (name == "cancellation") {
    // [[1, 1], [1, 1]] on the leading pivots: the second pivot is
    // 1 - 1·1 = 0 exactly after the first elimination step
    const auto b = int_base(size, rng);
    m.n = b.n;
    for (const auto& e : b.entries) {
      if (e.row >= 2 && e.col >= 2) {
        m.entries.push_back(e);
      }
    }
    put(m, 0, 0, 1.0);
    put(m, 0, 1, 1.0);
    put(m, 1, 0, 1.0);
    put(m, 1, 1, 1.0);
    m.expect = "numerical";
    m.rank = size - 1;
  } else if (name == "low_rank") {
    // sum of r = n - 2 sparse rank-one terms with integer entries
    const int n = std::min(size, 40);
    m.n = n;
    std::uniform_int_distribution<int> val(1, 4);
    std::uniform_int_distribution<int> pick(0, n - 1);
    for (int l = 0; l < n - 2; ++l) {
      const int u1 = l;
      const int u2 = pick(rng);
      const int v1 = l;
      const int v2 = pick(rng);
      const double a = val(rng);
      const double b = val(rng);
      const double c = val(rng);
      const double d = val(rng);
      for (const auto& [r, ur] : {std::pair {u1, a}, std::pair {u2, b}}) {
        for (const auto& [cc, vc] : {std::pair {v1, c}, std::pair {v2, d}}) {
          put(m, r, cc, ur * vc);
        }
      }
    }
    // every row / column structurally present
    for (int i = 0; i < n; ++i) {
      put(m, i, i, 0.0);
    }
    m.expect = "numerical";
    m.rank = n - 2;
  } else if (name == "island_b" || name == "laplacian") {
    // island_b: reduced DC B (bus 0 the reference) of two meshes whose
    // tie lines are open: the second mesh floats.  laplacian: the full
    // Laplacian of one mesh, no reference at all.
    const int half = size / 2;
    if (name == "island_b") {
      auto e = mesh(0, half, rng);
      const auto e2 = mesh(half, size - half, rng);
      e.insert(e.end(), e2.begin(), e2.end());
      m.n = size - 1;
      laplacian(m, e, rng, 0);
    } else {
      m.n = size;
      laplacian(m, mesh(0, size, rng), rng, -1);
    }
    m.expect = "numerical";
    m.rank = m.n - 1;
  } else if (name == "ac_nose") {
    // two-bus P-Q Jacobian at the nose of the PV curve (theta = pi/4,
    // V = cos theta): det = -V cos(2 theta) / x^2 = 0, in floating point
    // at the eps level; the rest a well-conditioned block
    const double t = std::numbers::pi / 4.0;
    const double v = std::cos(t);
    const double x = 0.1;
    const auto b = int_base(size - 2, rng);
    m.n = size;
    for (auto e : b.entries) {
      e.row += 2;
      e.col += 2;
      m.entries.push_back(e);
    }
    put(m, 0, 0, v * std::cos(t) / x);
    put(m, 0, 1, std::sin(t) / x);
    put(m, 1, 0, -v * std::sin(t) / x);
    put(m, 1, 1, (std::cos(t) - (2.0 * v)) / x);
    m.expect = "numerical";
    m.rank = size - 1;
  } else if (name == "lp_basis") {
    // basis = slack columns + structural columns, one structural column
    // the sum of two others (dependent)
    m.n = size;
    std::uniform_int_distribution<int> val(-4, 4);
    std::uniform_int_distribution<int> pick(0, size - 1);
    const int ns = size / 2;  // slack columns 0..ns-1: identity
    for (int j = 0; j < ns; ++j) {
      put(m, j, j, 1.0);
    }
    std::vector<std::vector<std::pair<int, double>>> cols;
    for (int j = ns; j < size; ++j) {
      std::vector<std::pair<int, double>> c {{j, 5.0}};
      for (int q = 0; q < 2; ++q) {
        const double w = val(rng);
        if (w != 0.0) {
          c.emplace_back(pick(rng), w);
        }
      }
      cols.push_back(c);
    }
    // the last column := the first two structural columns summed
    cols.back().clear();
    for (const int s : {0, 1}) {
      for (const auto& rc : cols[static_cast<std::size_t>(s)]) {
        cols.back().push_back(rc);
      }
    }
    cols.back().emplace_back(size - 1, 0.0);  // keep the diagonal entry
    for (std::size_t q = 0; q < cols.size(); ++q) {
      for (const auto& [r, w] : cols[q]) {
        put(m, r, ns + static_cast<int>(q), w);
      }
    }
    m.expect = "numerical";
    m.rank = size - 1;
  } else if (name == "dae_loop") {
    // Newton matrix of x' = f(x, y), 0 = y1 - y2, 0 = y2 - y1 (an
    // algebraic loop): [I - h J, -h F; 0, G], G = [[1, -1], [-1, 1]]
    const int nx = size - 2;
    const double h = 0.01;
    m.n = size;
    for (int i = 0; i < nx; ++i) {
      put(m, i, i, 1.0 + (2.0 * h));
      if (i + 1 < nx) {
        put(m, i, i + 1, -h);
        put(m, i + 1, i, -h);
      }
    }
    put(m, 0, nx, -h);
    put(m, nx - 1, nx + 1, -h);
    put(m, nx, nx, 1.0);
    put(m, nx, nx + 1, -1.0);
    put(m, nx + 1, nx, -1.0);
    put(m, nx + 1, nx + 1, 1.0);
    m.expect = "numerical";
    m.rank = size - 1;
  } else {
    return std::nullopt;
  }
  m.name = std::format("singular:{}:{}", name, size);
  m.family = "singular";
  m.kind = "singular";
  finish(m);
  return m;
}

SingularResult singular_check(const Matrix& m,
                              gtlu::Backend backend,
                              const gtlu::Options& opts,
                              double floor_c)
{
  (void)floor_c;
  SingularResult r;
  auto sym = gtlu::analyze(backend, m.pattern, opts);
  if (!sym) {
    r.stage = "analyze";
    r.status = sym.error().status;
    r.message = sym.error().message;
    if (r.status != gtlu::Status::singular) {
      r.v.raise("FAIL", "analyze failed, but not as singular: " + r.message);
    } else if (m.expect == "structural"
               && !r.message.contains("structural rank"))
    {
      r.v.raise("FAIL", "structural singularity without the structural rank");
    }
    return r;
  }
  if (m.expect == "structural") {
    r.v.raise("FAIL", "structurally singular pattern passed analyze");
  }
  std::vector<double> v;
  assemble(m, m.entries, 1.0, v);
  gtlu::Numeric num(sym.value());
  if (auto ok = num.factor(v); !ok) {
    r.stage = "factor";
    r.status = ok.error().status;
    r.message = ok.error().message;
    const bool singular_status = r.status == gtlu::Status::singular
        || r.status == gtlu::Status::tiny_pivot;
    if (!singular_status) {
      r.v.raise("FAIL", "factor failed, but not as singular: " + r.message);
    } else if (backend != gtlu::Backend::eigen && !ok.error().col) {
      r.v.raise("FAIL", "singular factor without the column");
    }
    // the Numeric stays defined: a solve is refused
    std::vector<double> x(static_cast<std::size_t>(m.n), 1.0);
    if (num.factored() || num.solve(x)) {
      r.v.raise("FAIL", "solve ok after a failed factor");
    }
    return r;
  }
  r.perturbations = num.stats().last_perturbations;
  if (r.perturbations == 0) {
    r.stage = "none";
    r.v.raise("FAIL",
              std::format("silent ok: singular matrix factored (condest {})",
                          num.condest(v).value_or(k_nan)));
    return r;
  }
  r.stage = "perturbed";
  // consistent b = A x: a solution with a small backward error
  const auto n = static_cast<std::size_t>(m.n);
  // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> xt(n);
  for (auto& x : xt) {
    x = u(rng);
  }
  const auto b = apply(m.pattern, v, xt, /*transpose=*/false);
  auto x = b;
  if (num.solve(v, x)) {
    r.consistent_ok =
        gtlu::backward_error(m.pattern, v, x, b).value_or(1.0) <= 1e-8;
  }
  // inconsistent b: a random b, almost surely off the range of A
  std::vector<double> bi(n);
  for (auto& bb : bi) {
    bb = u(rng);
  }
  auto xi = bi;
  const auto s = num.solve(v, xi);
  r.inconsistent_refused = !s.has_value();
  if (!r.inconsistent_refused) {
    r.v.raise("FAIL", "inconsistent b solved on a singular matrix");
  } else if (!r.consistent_ok) {
    r.v.raise("WARN", "consistent b not solved to a small residual");
  } else {
    r.v.raise("WARN", "singular: perturbed pivots reported");
  }
  return r;
}

}  // namespace gtlu_bench
