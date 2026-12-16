// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      random_gen.cpp
 * @brief     Random sparse matrices from (generator, parameters, seed)
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "random_gen.hpp"

namespace gtlu_bench
{

namespace
{

using Edges = std::vector<std::pair<int, int>>;

[[nodiscard]] double param(const RandomParams& p,
                           const std::string& k,
                           double dflt)
{
  const auto it = p.find(k);
  return it == p.end() ? dflt : it->second;
}

void put(Matrix& m, int r, int c, double v)
{
  m.entries.push_back({.row = r, .col = c, .value = v});
}

[[nodiscard]] double draw(int kind, std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> g(0.0, 1.0);
  std::uniform_real_distribution<double> e(-6.0, 6.0);
  switch (kind) {
    case 1:
      return g(rng);
    case 2:
      return (u(rng) < 0.0 ? -1.0 : 1.0) * std::pow(10.0, e(rng));
    default:
      return u(rng);
  }
}

[[nodiscard]] Edges geometric(int n, double d, std::mt19937_64& rng)
{
  // radius for an expected degree d in the unit square: π r² n ≈ d;
  // plus a spanning chain so the graph is connected
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<std::pair<double, double>> pt(static_cast<std::size_t>(n));
  for (auto& p : pt) {
    p = {u(rng), u(rng)};
  }
  std::vector<int> ord(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    ord[static_cast<std::size_t>(i)] = i;
  }
  std::ranges::sort(ord, [&](int a, int b) { return pt[a] < pt[b]; });
  const double r = std::sqrt(d / (std::numbers::pi * n));
  const int cells = std::max(1, static_cast<int>(1.0 / r));
  std::vector<std::vector<int>> grid(static_cast<std::size_t>(cells) * cells);
  const auto cell = [&](double v)
  { return std::min(cells - 1, static_cast<int>(v * cells)); };
  for (int i = 0; i < n; ++i) {
    const auto& p = pt[static_cast<std::size_t>(i)];
    grid[(static_cast<std::size_t>(cell(p.first)) * cells) + cell(p.second)]
        .push_back(i);
  }
  std::set<std::pair<int, int>> e;
  for (int i = 0; i < n; ++i) {
    const auto& p = pt[static_cast<std::size_t>(i)];
    const int cx = cell(p.first);
    const int cy = cell(p.second);
    for (int gx = std::max(0, cx - 1); gx <= std::min(cells - 1, cx + 1); ++gx)
    {
      for (int gy = std::max(0, cy - 1); gy <= std::min(cells - 1, cy + 1);
           ++gy)
      {
        for (const int j : grid[(static_cast<std::size_t>(gx) * cells) + gy]) {
          const auto& q = pt[static_cast<std::size_t>(j)];
          if (j > i && std::hypot(p.first - q.first, p.second - q.second) <= r)
          {
            e.emplace(i, j);
          }
        }
      }
    }
  }
  for (int k = 1; k < n; ++k) {
    const int a = ord[static_cast<std::size_t>(k) - 1];
    const int b = ord[static_cast<std::size_t>(k)];
    e.emplace(std::min(a, b), std::max(a, b));
  }
  return {e.begin(), e.end()};
}

[[nodiscard]] Edges smallworld(int n, int k, double beta, std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::uniform_int_distribution<int> any(0, n - 1);
  std::set<std::pair<int, int>> e;
  for (int i = 0; i < n; ++i) {
    for (int s = 1; s <= std::max(1, k / 2); ++s) {
      int j = (i + s) % n;
      if (s > 1 && u(rng) < beta) {  // the ring (s = 1) stays: connected
        j = any(rng);
      }
      if (j != i) {
        e.emplace(std::min(i, j), std::max(i, j));
      }
    }
  }
  return {e.begin(), e.end()};
}

[[nodiscard]] Edges radial(int n, double loops, std::mt19937_64& rng)
{
  Edges e;
  for (int i = 1; i < n; ++i) {
    std::uniform_int_distribution<int> parent(std::max(0, i - 8), i - 1);
    e.emplace_back(parent(rng), i);
  }
  std::uniform_int_distribution<int> any(0, n - 1);
  const auto extra = static_cast<int>(std::lround(loops * n));
  for (int k = 0; k < extra; ++k) {
    const int a = any(rng);
    const int b = any(rng);
    if (a != b) {
      e.emplace_back(std::min(a, b), std::max(a, b));
    }
  }
  return e;
}

/// Network matrices of a graph: 0 grounded Laplacian (+ 0.1 shunt on
/// bus 0), 1 DC B (bus 0 removed), 2 a 2x2-block Jacobian.
void network(Matrix& m, int n, const Edges& e, int form, std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> w(1.0, 20.0);
  std::vector<double> diag(static_cast<std::size_t>(n), 0.0);
  if (form == 2) {
    m.n = 2 * n;
    for (const auto& [a, b] : e) {
      const double bij = w(rng);
      diag[static_cast<std::size_t>(a)] += bij;
      diag[static_cast<std::size_t>(b)] += bij;
      put(m, a, b, -bij);
      put(m, b, a, -bij);
      put(m, n + a, n + b, -0.9 * bij);
      put(m, n + b, n + a, -1.1 * bij);
      put(m, a, n + b, 0.05 * bij);
      put(m, n + b, a, -0.08 * bij);
    }
    for (int i = 0; i < n; ++i) {
      const double d = diag[static_cast<std::size_t>(i)];
      put(m, i, i, i == 0 ? 1.0 : d);
      put(m, n + i, n + i, i == 0 ? 1.0 : (1.05 * d) + 0.2);
    }
    return;
  }
  const int skip = form == 1 ? 0 : -1;
  const auto map = [&](int b) { return skip < 0 || b < skip ? b : b - 1; };
  m.n = form == 1 ? n - 1 : n;
  for (const auto& [a, b] : e) {
    const double bij = w(rng);
    diag[static_cast<std::size_t>(a)] += bij;
    diag[static_cast<std::size_t>(b)] += bij;
    if (a != skip && b != skip) {
      put(m, map(a), map(b), -bij);
      put(m, map(b), map(a), -bij);
    }
  }
  for (int i = 0; i < n; ++i) {
    if (i != skip) {
      put(m,
          map(i),
          map(i),
          diag[static_cast<std::size_t>(i)] + (i == 0 ? 0.1 : 0.0));
    }
  }
}

}  // namespace

std::optional<Matrix> make_random(const std::string& generator,
                                  const RandomParams& params,
                                  std::uint32_t seed)
{
  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^ seed);
  const int n = std::max(4, static_cast<int>(param(params, "n", 100)));
  const double d = param(params, "d", 4);
  const auto values = static_cast<int>(param(params, "values", 0));
  Matrix m;
  m.kind = "random";
  if (generator == "er" || generator == "dd") {
    m.n = n;
    std::uniform_int_distribution<int> any(0, n - 1);
    const auto nnz = std::lround(d * n);
    std::vector<double> rowsum(static_cast<std::size_t>(n), 0.0);
    for (long k = 0; k < nnz; ++k) {
      const int i = any(rng);
      const int j = any(rng);
      if (i == j) {
        continue;
      }
      const double v = draw(generator == "dd" ? 0 : values, rng);
      rowsum[static_cast<std::size_t>(i)] += std::abs(v);
      put(m, i, j, v);
    }
    const bool diag = param(params, "diag", 1) != 0.0;
    if (generator == "dd") {
      for (int i = 0; i < n; ++i) {
        put(m, i, i, rowsum[static_cast<std::size_t>(i)] + 1.0);
      }
    } else if (diag) {
      for (int i = 0; i < n; ++i) {
        put(m, i, i, 1.0 + (2.0 * d) + std::abs(draw(values, rng)));
      }
    } else {
      m.expect = "structural_or_numerical";
    }
  } else if (generator == "geometric" || generator == "smallworld"
             || generator == "radial")
  {
    Edges e;
    if (generator == "geometric") {
      e = geometric(n, d, rng);
    } else if (generator == "smallworld") {
      e = smallworld(n, static_cast<int>(d), param(params, "beta", 0.1), rng);
    } else {
      e = radial(n, param(params, "loops", 0.05), rng);
    }
    network(m, n, e, static_cast<int>(param(params, "form", 0)), rng);
  } else if (generator == "spd" || generator == "indefinite") {
    // symmetric off-diagonals with row sums of |a| < 0.5, diagonal of
    // magnitude in [1, 2]: Gershgorin fixes the inertia (the signs of
    // the diagonal) exactly
    m.n = n;
    const int p =
        generator == "spd" ? n : static_cast<int>(param(params, "p", n / 2.0));
    std::uniform_int_distribution<int> any(0, n - 1);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const auto pairs = std::lround(d * n / 2.0);
    std::vector<int> deg(static_cast<std::size_t>(n), 0);
    std::vector<std::pair<int, int>> edges;
    for (long k = 0; k < pairs; ++k) {
      const int i = any(rng);
      const int j = any(rng);
      if (i != j) {
        edges.emplace_back(i, j);
        ++deg[static_cast<std::size_t>(i)];
        ++deg[static_cast<std::size_t>(j)];
      }
    }
    for (const auto& [i, j] : edges) {
      const int dm = std::max(deg[static_cast<std::size_t>(i)],
                              deg[static_cast<std::size_t>(j)]);
      const double v = 0.49 * u(rng) / dm;
      put(m, i, j, v);
      put(m, j, i, v);
    }
    for (int i = 0; i < n; ++i) {
      std::uniform_real_distribution<double> mag(1.0, 2.0);
      put(m, i, i, (i < p ? 1.0 : -1.0) * mag(rng));
    }
  } else if (generator == "nonnormal") {
    // A = U Σ V^T, U, V products of 3n random Givens rotations (dense
    // work, n <= 400), Σ log-spaced 1 .. 1/kappa: κ2(A) = kappa exactly
    const int nn = std::min(n, 400);
    const double kappa = param(params, "kappa", 1e6);
    m.n = nn;
    const auto sz = static_cast<std::size_t>(nn);
    std::vector<double> a(sz * sz, 0.0);
    for (std::size_t i = 0; i < sz; ++i) {
      a[(i * sz) + i] =
          nn > 1 ? std::pow(kappa, -static_cast<double>(i) / (nn - 1.0)) : 1.0;
    }
    std::uniform_int_distribution<int> any(0, nn - 1);
    std::uniform_real_distribution<double> ang(0.0, 2.0 * std::numbers::pi);
    for (int k = 0; k < 3 * nn; ++k) {
      const auto i = static_cast<std::size_t>(any(rng));
      const auto j = static_cast<std::size_t>(any(rng));
      if (i == j) {
        continue;
      }
      const double t = ang(rng);
      const double c = std::cos(t);
      const double s = std::sin(t);
      const bool left = (k % 2) == 0;
      for (std::size_t q = 0; q < sz; ++q) {
        double& x = left ? a[(i * sz) + q] : a[(q * sz) + i];
        double& y = left ? a[(j * sz) + q] : a[(q * sz) + j];
        const double xi = x;
        x = (c * xi) - (s * y);
        y = (s * xi) + (c * y);
      }
    }
    for (std::size_t i = 0; i < sz; ++i) {
      for (std::size_t j = 0; j < sz; ++j) {
        if (a[(i * sz) + j] != 0.0 || i == j) {
          put(m, static_cast<int>(i), static_cast<int>(j), a[(i * sz) + j]);
        }
      }
    }
  } else if (generator == "lpbasis") {
    // A = [N | I] (m rows, m + m structural columns); B = m columns: each
    // row takes its slack with probability 1/2, else a structural column
    // with an entry in that row (a triangular-ish, nonsingular choice)
    m.n = n;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<int> any(0, n - 1);
    std::uniform_int_distribution<int> val(-9, 9);
    for (int j = 0; j < n; ++j) {
      if (u(rng) < 0.5) {
        put(m, j, j, 1.0);  // the slack of row j
      } else {
        put(m, j, j, 1.0 + std::abs(val(rng)));  // a structural column
        for (int q = 0; q < static_cast<int>(d) - 1; ++q) {
          const int i = any(rng);
          if (i != j) {
            put(m, i, j, val(rng));
          }
        }
      }
    }
  } else {
    return std::nullopt;
  }
  std::string ps;
  for (const auto& [k, v] : params) {
    ps += std::format("{}{}={:g}", ps.empty() ? "" : ",", k, v);
  }
  m.name = std::format("random:{}:{}:{}", generator, ps, seed);
  m.family = "random:" + generator;
  m.seed = seed;
  finish(m);
  return m;
}

}  // namespace gtlu_bench
