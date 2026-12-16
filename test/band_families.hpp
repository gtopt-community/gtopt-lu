// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      band_families.hpp
 * @brief     Banded test / bench matrices: classic families and
 *            power-system structures that are banded after RCM
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Shared by the doctest suite (test_band*.cpp) and `gtlu_band_bench`.
 * Every generator is deterministic (a seed where random) and returns
 * coordinate entries; `to_csc` assembles them (duplicates summed) with
 * `RawPatternBuilder`.  `shuffle` renames the unknowns by a random
 * symmetric permutation: the network / discretisation numbering a
 * converter would produce, which RCM has to undo.
 *
 * Families:
 * - classic: tridiagonal / Toeplitz bands, pentadiagonal, 1-D and 2-D
 *   (natural ordering, bandwidth k = sqrt(n)) Laplacians, random bands;
 * - power-system: radial feeder (a trunk with laterals: a tree), north–
 *   south transmission corridor (substations in a chain, local meshes,
 *   double circuits), hydro cascade (volume / outflow per reservoir),
 *   gas pipeline (pressures and flows interleaved: a zero diagonal on
 *   every balance row, so pivoting must engage), heat / line thermal
 *   model, a DAE Jacobian ordered bus by bus (4 machine states + Vr, Vi);
 * - hostile: tiny-diagonal tridiagonal (no-pivot GE unstable), nearly
 *   singular shifted Laplacian.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/band.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::band_test
{

struct Triplet
{
  Index r {0};
  Index c {0};
  double v {0.0};
};

/// A square matrix in coordinate form.
struct Coo
{
  Index n {0};
  std::vector<Triplet> e {};
  /// declared symmetric positive definite by construction
  bool spd {false};

  void add(Index r, Index c, double v)
  {
    e.push_back({.r = r, .c = c, .v = v});
  }
};

/// A CSC matrix: pattern + values (duplicates summed).
struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
  bool spd {false};
};

[[nodiscard]] inline std::size_t uz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] inline Csc to_csc(const Coo& m)
{
  RawPatternBuilder pb(m.n);
  for (const auto& t : m.e) {
    pb.add(t.r, t.c);
  }
  IndexVector<Index> slot;
  Csc out {.pattern = pb.finish(slot), .spd = m.spd};
  out.values.assign(uz(out.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < m.e.size(); ++k) {
    out.values[uz(slot[static_cast<Index>(k)])] += m.e[k].v;
  }
  return out;
}

/// The matrix with unknowns renamed by a random permutation (seeded):
/// b_{p(i), p(j)} = a_ij.
[[nodiscard]] inline Coo shuffle(const Coo& m, std::uint32_t seed)
{
  std::vector<Index> p(uz(m.n));
  for (Index i = 0; i < m.n; ++i) {
    p[uz(i)] = i;
  }
  std::mt19937 rng(seed);
  std::ranges::shuffle(p, rng);
  Coo out {.n = m.n, .spd = m.spd};
  out.e.reserve(m.e.size());
  for (const auto& t : m.e) {
    out.add(p[uz(t.r)], p[uz(t.c)], t.v);
  }
  return out;
}

/// A Toeplitz band: `coef[d + kl]` on diagonal d in [−kl, ku].
[[nodiscard]] inline Coo toeplitz_band(Index n,
                                       Index kl,
                                       std::span<const double> coef)
{
  Coo m {.n = n};
  const auto ku = static_cast<Index>(coef.size()) - kl - 1;
  for (Index j = 0; j < n; ++j) {
    for (Index d = -kl; d <= ku; ++d) {
      const Index i = j - d;  // a_ij on diagonal j − i = d
      const double v = coef[uz(d + kl)];
      if (i >= 0 && i < n && v != 0.0) {
        m.add(i, j, v);
      }
    }
  }
  return m;
}

/// Tridiagonal (lower, diag, upper), constant.
[[nodiscard]] inline Coo tridiagonal(Index n,
                                     double lower,
                                     double diag,
                                     double upper)
{
  const std::vector<double> c {lower, diag, upper};
  return toeplitz_band(n, 1, c);
}

/// 1-D Laplacian tridiag(−1, 2, −1), SPD.
[[nodiscard]] inline Coo laplace1d(Index n)
{
  Coo m = tridiagonal(n, -1.0, 2.0, -1.0);
  m.spd = true;
  return m;
}

/// 2-D Laplacian, 5 points, k x k grid in natural (row by row)
/// ordering: n = k², bandwidth k.  SPD.
[[nodiscard]] inline Coo laplace2d(Index k)
{
  Coo m {.n = k * k, .spd = true};
  const auto id = [k](Index i, Index j) { return (i * k) + j; };
  for (Index i = 0; i < k; ++i) {
    for (Index j = 0; j < k; ++j) {
      const Index r = id(i, j);
      m.add(r, r, 4.0);
      if (i > 0) {
        m.add(r, id(i - 1, j), -1.0);
      }
      if (i + 1 < k) {
        m.add(r, id(i + 1, j), -1.0);
      }
      if (j > 0) {
        m.add(r, id(i, j - 1), -1.0);
      }
      if (j + 1 < k) {
        m.add(r, id(i, j + 1), -1.0);
      }
    }
  }
  return m;
}

/// A random band (kl, ku): each off-diagonal band cell present with
/// probability `density`, values in [−1, 1]; the diagonal is
/// `dominance` × the row's off-diagonal sum (> 1: diagonally dominant,
/// 0: a random diagonal in [−1, 1]).
[[nodiscard]] inline Coo random_band(Index n,
                                     Index kl,
                                     Index ku,
                                     double density,
                                     std::uint32_t seed,
                                     double dominance = 2.0)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::bernoulli_distribution keep(density);
  Coo m {.n = n};
  std::vector<double> rsum(uz(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    for (Index j = std::max<Index>(0, i - kl); j <= std::min(n - 1, i + ku);
         ++j)
    {
      if (j == i || !keep(rng)) {
        continue;
      }
      const double v = u(rng);
      m.add(i, j, v);
      rsum[uz(i)] += std::abs(v);
    }
    // the outermost diagonals always present: the band is exactly (kl, ku)
    if (i - kl >= 0 && kl > 0) {
      m.add(i, i - kl, 0.5);
      rsum[uz(i)] += 0.5;
    }
    if (i + ku < n && ku > 0) {
      m.add(i, i + ku, -0.5);
      rsum[uz(i)] += 0.5;
    }
  }
  for (Index i = 0; i < n; ++i) {
    const double d = dominance > 0.0 ? (dominance * rsum[uz(i)]) + 1.0 : u(rng);
    m.add(i, i, d);
  }
  return m;
}

/// Random symmetric positive definite band, bandwidth w on each side:
/// every off-diagonal band cell (i, j), j < i, present with probability
/// `density` (the outermost diagonal always), the same value mirrored;
/// diagonal = `dominance` · Σ_j |a_ij| + 1 (> 1: strictly diagonally
/// dominant, hence SPD by Gershgorin).
[[nodiscard]] inline Coo random_spd_band(Index n,
                                         Index w,
                                         double density,
                                         std::uint32_t seed,
                                         double dominance = 1.05)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::bernoulli_distribution keep(density);
  Coo m {.n = n, .spd = true};
  std::vector<double> rsum(uz(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    for (Index j = std::max<Index>(0, i - w); j < i; ++j) {
      if (j != i - w && !keep(rng)) {
        continue;
      }
      const double v = j == i - w ? 0.5 : u(rng);
      m.add(i, j, v);
      m.add(j, i, v);
      rsum[uz(i)] += std::abs(v);
      rsum[uz(j)] += std::abs(v);
    }
  }
  for (Index i = 0; i < n; ++i) {
    m.add(i, i, (dominance * rsum[uz(i)]) + 1.0);
  }
  return m;
}

/// Tridiagonal with a tiny diagonal δ and unit off-diagonals: GE
/// without pivoting divides by δ at every other step (growth ~ 1/δ);
/// partial pivoting interchanges and stays stable.
[[nodiscard]] inline Coo pivot_hostile(Index n, double delta)
{
  return tridiagonal(n, 1.0, delta, 1.0);
}

/// 1-D Laplacian shifted towards singularity: λ_min(T) = 2 − 2cos(π /
/// (n + 1)); A = T − (1 − gap)·λ_min I has λ_min(A) = gap·λ_min(T), so
/// κ2 ≈ 4 / (gap·λ_min).  SPD for gap > 0.
[[nodiscard]] inline Coo nearly_singular(Index n, double gap)
{
  const double lmin =
      2.0 - (2.0 * std::cos(std::numbers::pi / static_cast<double>(n + 1)));
  Coo m = tridiagonal(n, -1.0, 2.0 - ((1.0 - gap) * lmin), -1.0);
  m.spd = true;
  return m;
}

/// Builds the reduced susceptance matrix of a network: branches (a, b,
/// b_ab) and a grounding (shunt) per bus; SPD when every component is
/// grounded.
struct Net
{
  Index buses {0};
  struct Branch
  {
    Index a;
    Index b;
    double y;
  };
  std::vector<Branch> branches {};
  std::vector<double> shunt {};

  [[nodiscard]] Coo bmatrix() const
  {
    Coo m {.n = buses, .spd = true};
    std::vector<double> diag(shunt);
    diag.resize(uz(buses), 0.0);
    for (const auto& br : branches) {
      m.add(br.a, br.b, -br.y);
      m.add(br.b, br.a, -br.y);
      diag[uz(br.a)] += br.y;
      diag[uz(br.b)] += br.y;
    }
    for (Index i = 0; i < buses; ++i) {
      m.add(i, i, diag[uz(i)]);
    }
    return m;
  }
};

/// A radial distribution feeder of n buses: a trunk of ~n/2 buses from
/// the substation (bus 0, grounded: the slack), laterals of 1..12 buses
/// hanging off random trunk buses, sub-laterals off laterals.  A tree:
/// RCM gives a small bandwidth (the laterals are short).  Line
/// susceptances 20..200 p.u. (short distribution sections).
[[nodiscard]] inline Coo radial_feeder(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> y(20.0, 200.0);
  std::uniform_int_distribution<Index> lat_len(1, 12);
  Net net {.buses = n};
  net.shunt.assign(uz(n), 0.0);
  net.shunt[0] = 1000.0;  // the substation (slack) grounding
  const Index trunk = std::max<Index>(1, n / 2);
  for (Index i = 1; i < trunk; ++i) {
    net.branches.push_back({.a = i - 1, .b = i, .y = y(rng)});
  }
  Index next = trunk;
  while (next < n) {
    std::uniform_int_distribution<Index> from(0, next - 1);
    Index at = from(rng);
    const Index len = std::min(lat_len(rng), n - next);
    for (Index k = 0; k < len; ++k) {
      net.branches.push_back({.a = at, .b = next, .y = y(rng)});
      at = next++;
    }
  }
  // light load shunts keep the matrix comfortably SPD
  for (Index i = 0; i < n; ++i) {
    net.shunt[uz(i)] += 0.01;
  }
  return net.bmatrix();
}

/// A long north–south transmission corridor: `subs` substations in a
/// chain, `width` buses each (meshed inside the substation: a ring with
/// a tie), double circuits between consecutive substations, and every
/// fourth substation a 2-hop line (a 500 kV overlay).  Bandwidth after
/// RCM ~ 2·width.
[[nodiscard]] inline Coo corridor(Index subs, Index width, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> y_line(5.0, 40.0);
  std::uniform_real_distribution<double> y_local(50.0, 300.0);
  Net net {.buses = subs * width};
  net.shunt.assign(uz(net.buses), 0.05);
  net.shunt[0] = 1000.0;
  const auto bus = [width](Index s, Index k) { return (s * width) + k; };
  for (Index s = 0; s < subs; ++s) {
    for (Index k = 0; k + 1 < width; ++k) {
      net.branches.push_back(
          {.a = bus(s, k), .b = bus(s, k + 1), .y = y_local(rng)});
    }
    if (width > 2) {
      net.branches.push_back(
          {.a = bus(s, 0), .b = bus(s, width - 1), .y = y_local(rng)});
    }
    if (s + 1 < subs) {
      // double circuit: two parallel branches between different bays
      net.branches.push_back(
          {.a = bus(s, width - 1), .b = bus(s + 1, 0), .y = y_line(rng)});
      net.branches.push_back({.a = bus(s, width / 2),
                              .b = bus(s + 1, width / 2),
                              .y = y_line(rng)});
    }
    if (s % 4 == 0 && s + 2 < subs) {
      net.branches.push_back(
          {.a = bus(s, 0), .b = bus(s + 2, 0), .y = 0.5 * y_line(rng)});
    }
  }
  return net.bmatrix();
}

/// Newton Jacobian of a hydro cascade: per reservoir k the unknowns
/// (volume v_k, turbined + spilled outflow q_k); mass balance
/// v_k − v0 − dt·(q_{k−1} − q_k) = inflow, and a release rule
/// q_k − α_k·h(v_k) = 0 linearised (h' > 0).  Unsymmetric, kl = 2,
/// ku = 1 in the natural (upstream to downstream) order.
[[nodiscard]] inline Coo hydro_cascade(Index reservoirs, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> alpha(0.2, 2.0);
  std::uniform_real_distribution<double> dt(0.5, 3.0);
  Coo m {.n = 2 * reservoirs};
  for (Index k = 0; k < reservoirs; ++k) {
    const Index v = 2 * k;
    const Index q = (2 * k) + 1;
    const double h = dt(rng);
    m.add(v, v, 1.0);
    m.add(v, q, h);
    if (k > 0) {
      m.add(v, q - 2, -h);  // the upstream outflow arrives
    }
    m.add(q, q, 1.0);
    m.add(q, v, -alpha(rng));
  }
  return m;
}

/// Newton Jacobian of a gas pipeline of `pipes` segments, nodes 0..pipes:
/// unknowns interleaved (p_0, f_0, p_1, f_1, ..., p_m), rows 2k = node
/// k (k = 0: fixed pressure, else the balance f_{k−1} − f_k = d_k) and
/// 2k + 1 = pipe k (Weymouth f_k = c_k (p_k² − p_{k+1}²) linearised at
/// p).  Tridiagonal with a zero diagonal on every balance row: a static
/// order fails, partial pivoting engages.
[[nodiscard]] inline Coo gas_pipeline(Index pipes, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> c(0.05, 0.5);
  std::uniform_real_distribution<double> drop(0.5, 1.5);
  const Index n = (2 * pipes) + 1;
  Coo m {.n = n};
  // a decreasing pressure profile to linearise at
  std::vector<double> p(uz(pipes) + 1);
  p[0] = 70.0;
  for (Index k = 1; k <= pipes; ++k) {
    p[uz(k)] = std::max(
        5.0, p[uz(k - 1)] - (drop(rng) * 60.0 / static_cast<double>(pipes)));
  }
  m.add(0, 0, 1.0);  // p_0 fixed
  for (Index k = 0; k < pipes; ++k) {
    const Index row = (2 * k) + 1;
    const double ck = c(rng);
    m.add(row, row, 1.0);  // f_k
    m.add(row, 2 * k, -2.0 * ck * p[uz(k)]);  // p_k
    m.add(row, (2 * k) + 2, 2.0 * ck * p[uz(k) + 1]);  // p_{k+1}
  }
  for (Index k = 1; k <= pipes; ++k) {
    const Index row = 2 * k;
    m.add(row, (2 * k) - 1, 1.0);  // f_{k−1} in
    if (k < pipes) {
      m.add(row, (2 * k) + 1, -1.0);  // f_k out
    }
  }
  return m;
}

/// Implicit Euler of the 1-D heat equation along a conductor (line
/// thermal model): (C/dt + 2κ + h) T_i − κ (T_{i−1} + T_{i+1}), with
/// per-segment C, κ, h.  SPD tridiagonal.
[[nodiscard]] inline Coo heat_line(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> cap(0.5, 2.0);
  std::uniform_real_distribution<double> kap(10.0, 100.0);
  Coo m {.n = n, .spd = true};
  std::vector<double> k(uz(n) + 1);
  for (auto& v : k) {
    v = kap(rng);
  }
  for (Index i = 0; i < n; ++i) {
    m.add(i, i, cap(rng) + k[uz(i)] + k[uz(i) + 1] + 0.1);
    if (i > 0) {
      m.add(i, i - 1, -k[uz(i)]);
    }
    if (i + 1 < n) {
      m.add(i, i + 1, -k[uz(i) + 1]);
    }
  }
  return m;
}

/// Jacobian I − (h/2)·J of a trapezoidal step of a power-system DAE,
/// ordered bus by bus: per bus 6 unknowns (δ, ω, e'q, e'd of a
/// two-axis machine; Vr, Vi of the bus).  Machines couple their own
/// states and bus voltages; the network rows couple each bus to its
/// neighbours (a chain with a loop every 5 buses) through G + jB.
/// Unsymmetric; ordered by bus it is a band of half-width ~ 6·2 + 5.
[[nodiscard]] inline Coo dae_by_bus(Index nbus, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.5, 1.5);
  std::uniform_real_distribution<double> gb(2.0, 20.0);
  constexpr Index k_per = 6;
  Coo m {.n = nbus * k_per};
  const double h = 0.01;
  const auto at = [](Index bus, Index k) { return (bus * k_per) + k; };
  // the network: neighbours of each bus
  std::vector<std::vector<std::pair<Index, double>>> nb(uz(nbus));
  const auto link = [&](Index a, Index b)
  {
    const double y = gb(rng);
    nb[uz(a)].emplace_back(b, y);
    nb[uz(b)].emplace_back(a, y);
  };
  for (Index b = 0; b + 1 < nbus; ++b) {
    link(b, b + 1);
    if (b % 5 == 0 && b + 2 < nbus) {
      link(b, b + 2);
    }
  }
  for (Index b = 0; b < nbus; ++b) {
    const Index d = at(b, 0);
    const Index w = at(b, 1);
    const Index eq = at(b, 2);
    const Index ed = at(b, 3);
    const Index vr = at(b, 4);
    const Index vi = at(b, 5);
    // δ' = ω_s (ω − 1); ω' = (Pm − Pe − D(ω − 1)) / 2H; e' dynamics
    m.add(d, d, 1.0);
    m.add(d, w, -h * 0.5 * 377.0);
    m.add(w, w, 1.0 + (h * 0.5 * u(rng)));
    m.add(w, d, h * 0.5 * u(rng));
    m.add(w, eq, h * 0.5 * u(rng));
    m.add(w, ed, h * 0.5 * u(rng));
    m.add(w, vr, h * 0.5 * u(rng));
    m.add(w, vi, h * 0.5 * u(rng));
    m.add(eq, eq, 1.0 + (h * 0.5 / u(rng)));
    m.add(eq, d, -h * 0.5 * u(rng));
    m.add(eq, vr, -h * 0.5 * u(rng));
    m.add(ed, ed, 1.0 + (h * 0.5 / u(rng)));
    m.add(ed, d, h * 0.5 * u(rng));
    m.add(ed, vi, -h * 0.5 * u(rng));
    // network: I(V) − I_gen(δ, e') = 0, real and imaginary rows
    double g_self = 0.5;
    double b_self = 0.5;
    for (const auto& [o, y] : nb[uz(b)]) {
      g_self += 0.1 * y;
      b_self += y;
      m.add(vr, at(o, 4), -0.1 * y);
      m.add(vr, at(o, 5), y);
      m.add(vi, at(o, 4), -y);
      m.add(vi, at(o, 5), -0.1 * y);
    }
    m.add(vr, vr, g_self);
    m.add(vr, vi, -b_self);
    m.add(vi, vr, b_self);
    m.add(vi, vi, g_self);
    m.add(vr, d, -u(rng));
    m.add(vr, eq, -u(rng));
    m.add(vi, d, u(rng));
    m.add(vi, ed, -u(rng));
  }
  return m;
}

/// A random sparse matrix with long-range entries (not banded under any
/// order): `per_row` off-diagonals anywhere, dominant diagonal.
[[nodiscard]] inline Coo scattered(Index n, Index per_row, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_int_distribution<Index> col(0, n - 1);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Coo m {.n = n};
  for (Index i = 0; i < n; ++i) {
    double s = 0.0;
    for (Index k = 0; k < per_row; ++k) {
      const Index j = col(rng);
      if (j != i) {
        const double v = u(rng);
        m.add(i, j, v);
        s += std::abs(v);
      }
    }
    m.add(i, i, (2.0 * s) + 1.0);
  }
  return m;
}

// --------------------------------------------------------------------
// Dense reference (small n only)
// --------------------------------------------------------------------

/// The dense row-major copy of a CSC matrix.
[[nodiscard]] inline std::vector<double> dense(const Csc& a)
{
  const auto n = uz(a.pattern.n);
  std::vector<double> d(n * n, 0.0);
  for (Index j = 0; j < a.pattern.n; ++j) {
    for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
      d[(uz(a.pattern.row_idx[q]) * n) + uz(j)] = a.values[uz(q)];
    }
  }
  return d;
}

/// κ1(A) = ‖A‖1 ‖A⁻¹‖1 by a dense LU with partial pivoting and n solves
/// (O(n³): n <= a few hundred); +Inf when singular.
[[nodiscard]] inline double dense_kappa1(const Csc& a)
{
  const auto n = uz(a.pattern.n);
  std::vector<double> lu = dense(a);
  double anorm = 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      s += std::abs(lu[(i * n) + j]);
    }
    anorm = std::max(anorm, s);
  }
  std::vector<std::size_t> piv(n);
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i) {
      if (std::abs(lu[(i * n) + k]) > std::abs(lu[(p * n) + k])) {
        p = i;
      }
    }
    piv[k] = p;
    if (lu[(p * n) + k] == 0.0) {
      return std::numeric_limits<double>::infinity();
    }
    if (p != k) {
      // the active part only: the multipliers of earlier steps stay
      // where they were (Gauss-transform form, as the solve applies them)
      for (std::size_t j = k; j < n; ++j) {
        std::swap(lu[(k * n) + j], lu[(p * n) + j]);
      }
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const double l = lu[(i * n) + k] / lu[(k * n) + k];
      lu[(i * n) + k] = l;
      for (std::size_t j = k + 1; j < n; ++j) {
        lu[(i * n) + j] -= l * lu[(k * n) + j];
      }
    }
  }
  double inorm = 0.0;
  std::vector<double> x(n);
  for (std::size_t c = 0; c < n; ++c) {
    std::ranges::fill(x, 0.0);
    x[c] = 1.0;
    for (std::size_t k = 0; k < n; ++k) {
      std::swap(x[k], x[piv[k]]);
      for (std::size_t i = k + 1; i < n; ++i) {
        x[i] -= lu[(i * n) + k] * x[k];
      }
    }
    for (std::size_t k = n; k-- > 0;) {
      for (std::size_t j = k + 1; j < n; ++j) {
        x[k] -= lu[(k * n) + j] * x[j];
      }
      x[k] /= lu[(k * n) + k];
    }
    double s = 0.0;
    for (const double v : x) {
      s += std::abs(v);
    }
    inorm = std::max(inorm, s);
  }
  return anorm * inorm;
}

/// A random x_true in [−1, 1] (seeded) and b = A x_true.
struct Rhs
{
  std::vector<double> x_true {};
  std::vector<double> b {};
};

[[nodiscard]] inline Rhs make_rhs(const Csc& a, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Rhs r;
  r.x_true.resize(uz(a.pattern.n));
  for (auto& v : r.x_true) {
    v = u(rng);
  }
  r.b.assign(uz(a.pattern.n), 0.0);
  multiply(a.pattern, a.values, r.x_true, r.b);
  return r;
}

/// ‖x − x_true‖∞ / ‖x_true‖∞.
[[nodiscard]] inline double forward_error(std::span<const double> x,
                                          std::span<const double> x_true)
{
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    num = std::max(num, std::abs(x[i] - x_true[i]));
    den = std::max(den, std::abs(x_true[i]));
  }
  return den > 0.0 ? num / den : num;
}

/// Loads `a` into a BandLU / BandCholesky (natural order); false when an
/// entry falls outside the band.
template<class Band>
[[nodiscard]] bool load(const Csc& a, Band& band)
{
  band.clear();
  for (Index j = 0; j < a.pattern.n; ++j) {
    for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
      const Index i = a.pattern.row_idx[q];
      if constexpr (requires { band.kd(); }) {
        if (i < j) {
          continue;  // Cholesky reads the lower triangle
        }
      }
      if (!band.add(i, j, a.values[uz(q)])) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace gtlu::band_test
