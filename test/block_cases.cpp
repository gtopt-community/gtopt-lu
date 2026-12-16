// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_cases.cpp
 * @brief     Block-structured test matrices (see block_cases.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <map>
#include <numbers>
#include <span>
#include <string_view>
#include <utility>

#include "block_cases.hpp"

namespace gtlu::cases
{

namespace
{

using Cplx = std::complex<double>;
using Mat3 = std::array<std::array<Cplx, 3>, 3>;

[[nodiscard]] std::size_t uz(Index i)
{
  return static_cast<std::size_t>(i);
}

/// In-place Gauss-Jordan inverse of the m x m (m <= 3) complex matrix.
[[nodiscard]] Mat3 inverse(Mat3 a, Index m)
{
  Mat3 inv {};
  for (Index i = 0; i < m; ++i) {
    inv[uz(i)][uz(i)] = 1.0;
  }
  for (Index j = 0; j < m; ++j) {
    Index p = j;
    for (Index i = j + 1; i < m; ++i) {
      if (std::abs(a[uz(i)][uz(j)]) > std::abs(a[uz(p)][uz(j)])) {
        p = i;
      }
    }
    std::swap(a[uz(j)], a[uz(p)]);
    std::swap(inv[uz(j)], inv[uz(p)]);
    const Cplx d = a[uz(j)][uz(j)];
    for (Index c = 0; c < m; ++c) {
      a[uz(j)][uz(c)] /= d;
      inv[uz(j)][uz(c)] /= d;
    }
    for (Index i = 0; i < m; ++i) {
      if (i != j) {
        const Cplx f = a[uz(i)][uz(j)];
        for (Index c = 0; c < m; ++c) {
          a[uz(i)][uz(c)] -= f * a[uz(j)][uz(c)];
          inv[uz(i)][uz(c)] -= f * inv[uz(j)][uz(c)];
        }
      }
    }
  }
  return inv;
}

/// One line configuration: series Z (ohm / mile) and shunt B (uS /
/// mile), full 3 x 3 with the absent phases' rows and columns zero.
struct LineConfig
{
  std::array<bool, 3> ph {};
  Mat3 z {};
  std::array<std::array<double, 3>, 3> b {};
};

/// symmetric 3 x 3 from its upper triangle aa ab ac bb bc cc
[[nodiscard]] LineConfig config(std::array<bool, 3> ph,
                                std::array<Cplx, 6> z,
                                std::array<double, 6> b)
{
  LineConfig c;
  c.ph = ph;
  const std::array<std::pair<int, int>, 6> at {
      {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};
  for (std::size_t k = 0; k < 6; ++k) {
    const auto [i, j] = at[k];
    c.z[uz(i)][uz(j)] = c.z[uz(j)][uz(i)] = z[k];
    c.b[uz(i)][uz(j)] = c.b[uz(j)][uz(i)] = b[k];
  }
  return c;
}

/// IEEE 13-node feeder line configurations 601-607 (Kersting 2001).
[[nodiscard]] const std::map<int, LineConfig>& ieee_configs()
{
  using namespace std::complex_literals;
  static const std::map<int, LineConfig> k_cfg {
      {601,
       config({true, true, true},
              {0.3465 + 1.0179i,
               0.1560 + 0.5017i,
               0.1580 + 0.4236i,
               0.3375 + 1.0478i,
               0.1535 + 0.3849i,
               0.3414 + 1.0348i},
              {6.2998, -1.9958, -1.2595, 5.9597, -0.7417, 5.6386})},
      {602,
       config({true, true, true},
              {0.7526 + 1.1814i,
               0.1580 + 0.4236i,
               0.1560 + 0.5017i,
               0.7475 + 1.1983i,
               0.1535 + 0.3849i,
               0.7436 + 1.2112i},
              {5.6990, -1.0817, -1.6905, 5.1795, -0.6588, 5.4246})},
      {603,
       config({false, true, true},
              {0.0,
               0.0,
               0.0,
               1.3294 + 1.3471i,
               0.2066 + 0.4591i,
               1.3238 + 1.3569i},
              {0.0, 0.0, 0.0, 4.7097, -0.8999, 4.6658})},
      {604,
       config({true, false, true},
              {1.3238 + 1.3569i,
               0.0,
               0.2066 + 0.4591i,
               0.0,
               0.0,
               1.3294 + 1.3471i},
              {4.6658, 0.0, -0.8999, 0.0, 0.0, 4.7097})},
      {605,
       config({false, false, true},
              {0.0, 0.0, 0.0, 0.0, 0.0, 1.3292 + 1.3475i},
              {0.0, 0.0, 0.0, 0.0, 0.0, 4.5193})},
      {606,
       config({true, true, true},
              {0.7982 + 0.4463i,
               0.3192 + 0.0328i,  // NOLINT(modernize-use-std-numbers)
               0.2849 - 0.0143i,
               0.7891 + 0.4041i,
               0.3192 + 0.0328i,  // NOLINT(modernize-use-std-numbers)
               0.7982 + 0.4463i},
              {96.8897, 0.0, 0.0, 96.8897, 0.0, 96.8897})},
      {607,
       config({true, false, false},
              {1.3425 + 0.5124i, 0.0, 0.0, 0.0, 0.0, 0.0},
              {88.9912, 0.0, 0.0, 0.0, 0.0, 0.0})},
  };
  return k_cfg;
}

/// The complex three-phase bus admittance matrix, block (i, j) by bus.
struct Yabc
{
  Index buses {0};
  std::map<std::pair<Index, Index>, Mat3> y {};
  std::vector<std::array<bool, 3>> ph {};

  explicit Yabc(Index n)
      : buses(n)
      , ph(uz(n), std::array<bool, 3> {})
  {
  }
  Mat3& at(Index i, Index j) { return y[{i, j}]; }

  /// a line of `feet` with configuration `cfg` between buses i and j
  void line(Index i, Index j, const LineConfig& cfg, double feet)
  {
    const double miles = feet / 5280.0;
    std::array<Index, 3> idx {};
    Index m = 0;
    for (Index p = 0; p < 3; ++p) {
      if (cfg.ph[uz(p)]) {
        idx[uz(m++)] = p;
        ph[uz(i)][uz(p)] = true;
        ph[uz(j)][uz(p)] = true;
      }
    }
    Mat3 zs {};
    for (Index r = 0; r < m; ++r) {
      for (Index c = 0; c < m; ++c) {
        zs[uz(r)][uz(c)] = cfg.z[uz(idx[uz(r)])][uz(idx[uz(c)])] * miles;
      }
    }
    const Mat3 ys = inverse(zs, m);
    auto& ii = at(i, i);
    auto& jj = at(j, j);
    auto& ij = at(i, j);
    auto& ji = at(j, i);
    for (Index r = 0; r < m; ++r) {
      for (Index c = 0; c < m; ++c) {
        const auto pr = uz(idx[uz(r)]);
        const auto pc = uz(idx[uz(c)]);
        const Cplx v = ys[uz(r)][uz(c)];
        const Cplx sh {0.0, 0.5e-6 * cfg.b[pr][pc] * miles};
        ii[pr][pc] += v + sh;
        jj[pr][pc] += v + sh;
        ij[pr][pc] -= v;
        ji[pr][pc] -= v;
      }
    }
  }
  /// a wye load P + jQ (kW, kvar) on phase p at `kv_ln` kV
  void load(Index i, Index p, double kw, double kvar, double kv_ln = 2.4018)
  {
    const double v2 = kv_ln * kv_ln * 1e6;
    at(i, i)[uz(p)][uz(p)] += Cplx {kw * 1e3, -kvar * 1e3} / v2;
    ph[uz(i)][uz(p)] = true;
  }
  /// real form: per bus 6 scalars (Re a b c, Im a b c), dense 6 x 6
  /// blocks; an absent phase gets a unit diagonal
  [[nodiscard]] Triplets real_form()
  {
    Triplets t;
    t.n = 6 * buses;
    for (Index i = 0; i < buses; ++i) {
      (void)at(i, i);  // every bus has its diagonal block
    }
    for (const auto& [key, blk] : y) {
      const auto [i, j] = key;
      for (Index r = 0; r < 3; ++r) {
        for (Index c = 0; c < 3; ++c) {
          double g = blk[uz(r)][uz(c)].real();
          const double b = blk[uz(r)][uz(c)].imag();
          if (i == j && r == c && !ph[uz(i)][uz(r)]) {
            g = 1.0;  // decoupled absent phase
          }
          t.add((6 * i) + r, (6 * j) + c, g);
          t.add((6 * i) + r, (6 * j) + 3 + c, -b);
          t.add((6 * i) + 3 + r, (6 * j) + c, b);
          t.add((6 * i) + 3 + r, (6 * j) + 3 + c, g);
        }
      }
    }
    return t;
  }
};

/// dense m x m LU solve helper for the generators (partial pivoting)
void dense_solve(std::vector<double> a,
                 Index m,
                 std::vector<double>& x)  // x: m x k row-major, k = size/m
{
  const auto k = static_cast<Index>(x.size()) / m;
  for (Index j = 0; j < m; ++j) {
    Index p = j;
    for (Index i = j + 1; i < m; ++i) {
      if (std::abs(a[uz((i * m) + j)]) > std::abs(a[uz((p * m) + j)])) {
        p = i;
      }
    }
    for (Index c = 0; c < m; ++c) {
      std::swap(a[uz((j * m) + c)], a[uz((p * m) + c)]);
    }
    for (Index c = 0; c < k; ++c) {
      std::swap(x[uz((j * k) + c)], x[uz((p * k) + c)]);
    }
    for (Index i = j + 1; i < m; ++i) {
      const double f = a[uz((i * m) + j)] / a[uz((j * m) + j)];
      for (Index c = j; c < m; ++c) {
        a[uz((i * m) + c)] -= f * a[uz((j * m) + c)];
      }
      for (Index c = 0; c < k; ++c) {
        x[uz((i * k) + c)] -= f * x[uz((j * k) + c)];
      }
    }
  }
  for (Index i = m; i-- > 0;) {
    for (Index c = 0; c < k; ++c) {
      double acc = x[uz((i * k) + c)];
      for (Index j = i + 1; j < m; ++j) {
        acc -= a[uz((i * m) + j)] * x[uz((j * k) + c)];
      }
      x[uz((i * k) + c)] = acc / a[uz((i * m) + i)];
    }
  }
}

/// Lattice grid lines (r x c buses, plus chords), as bus pairs.
[[nodiscard]] std::vector<std::pair<Index, Index>> lattice(Index rows,
                                                           Index cols,
                                                           Rng& rng)
{
  std::vector<std::pair<Index, Index>> lines;
  const auto id = [cols](Index i, Index j) { return (i * cols) + j; };
  for (Index i = 0; i < rows; ++i) {
    for (Index j = 0; j < cols; ++j) {
      if (j + 1 < cols) {
        lines.emplace_back(id(i, j), id(i, j + 1));
      }
      if (i + 1 < rows) {
        lines.emplace_back(id(i, j), id(i + 1, j));
      }
    }
  }
  const Index n = rows * cols;
  for (Index k = 0; k < n / 10; ++k) {
    const Index a = rng.below(n);
    const Index b = rng.below(n);
    if (a != b) {
      lines.emplace_back(std::min(a, b), std::max(a, b));
    }
  }
  return lines;
}

/// complex Ybus (scalar per bus) of a lattice
[[nodiscard]] std::map<std::pair<Index, Index>, Cplx> lattice_ybus(Index rows,
                                                                   Index cols,
                                                                   Rng& rng)
{
  std::map<std::pair<Index, Index>, Cplx> y;
  for (const auto& [a, b] : lattice(rows, cols, rng)) {
    const Cplx z {rng.uniform(0.005, 0.05), rng.uniform(0.04, 0.3)};
    const Cplx yl = 1.0 / z;
    const Cplx sh {0.0, rng.uniform(0.0, 0.05)};
    y[{a, a}] += yl + sh;
    y[{b, b}] += yl + sh;
    y[{a, b}] -= yl;
    y[{b, a}] -= yl;
  }
  return y;
}

}  // namespace

std::uint64_t Rng::next() noexcept
{
  std::uint64_t z = (m_state_ += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

double Rng::uniform() noexcept
{
  return static_cast<double>(next() >> 11U) * 0x1p-53;
}

double Rng::uniform(double lo, double hi) noexcept
{
  return lo + ((hi - lo) * uniform());
}

Index Rng::below(Index n) noexcept
{
  return static_cast<Index>(next() % static_cast<std::uint64_t>(n));
}

Case make_case(std::string name,
               std::string family,
               const Triplets& t,
               std::vector<Index> partition,
               bool tridiagonal)
{
  Case c;
  c.name = std::move(name);
  c.family = std::move(family);
  RawPatternBuilder pb(t.n);
  for (std::size_t k = 0; k < t.row.size(); ++k) {
    pb.add(t.row[k], t.col[k]);
  }
  IndexVector<Index> slot;
  c.pattern = pb.finish(slot);
  c.values.assign(uz(c.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < t.val.size(); ++k) {
    c.values[uz(slot[static_cast<Index>(k)])] += t.val[k];
  }
  c.partition = std::move(partition);
  c.tridiagonal = tridiagonal;
  c.block_size = 0;
  if (c.partition.size() >= 2) {
    const Index b = c.partition[1] - c.partition[0];
    bool uniform = true;
    for (std::size_t k = 1; k < c.partition.size(); ++k) {
      uniform = uniform && c.partition[k] - c.partition[k - 1] == b;
    }
    c.block_size = uniform ? b : 0;
  }
  return c;
}

namespace
{
[[nodiscard]] std::vector<Index> uniform_part(Index n, Index b)
{
  std::vector<Index> p;
  for (Index v = 0; v <= n; v += b) {
    p.push_back(v);
  }
  return p;
}
}  // namespace

Case ieee13_yabc()
{
  // buses: 0 650 (source), 1 632, 2 633, 3 634, 4 645, 5 646, 6 671,
  // 7 684, 8 611, 9 652, 10 680, 11 675, 12 692
  Yabc y(13);
  const auto& cfg = ieee_configs();
  y.line(0, 1, cfg.at(601), 2000);
  y.line(1, 2, cfg.at(602), 500);
  y.line(1, 4, cfg.at(603), 500);
  y.line(4, 5, cfg.at(603), 300);
  y.line(1, 6, cfg.at(601), 2000);
  y.line(6, 7, cfg.at(604), 300);
  y.line(7, 8, cfg.at(605), 300);
  y.line(7, 9, cfg.at(607), 800);
  y.line(6, 10, cfg.at(601), 1000);
  y.line(12, 11, cfg.at(606), 500);
  // 633-634 transformer XFM-1 (500 kVA, 4.16 / 0.48 kV, Z = 1.1 + j2 %),
  // referred to the 4.16 kV side; the 671-692 switch a 1e-4 ohm link
  {
    LineConfig xfm;
    LineConfig sw;
    xfm.ph = sw.ph = {true, true, true};
    const double zb = 4.16 * 4.16 / 0.5;
    for (std::size_t p = 0; p < 3; ++p) {
      xfm.z[p][p] = Cplx {0.011 * zb, 0.02 * zb} * 5280.0;
      sw.z[p][p] = Cplx {1e-4, 1e-4} * 5280.0;
    }
    y.line(2, 3, xfm, 1.0);
    y.line(6, 12, sw, 1.0);
  }
  // source: a stiff Thevenin equivalent at 650
  for (Index p = 0; p < 3; ++p) {
    y.at(0, 0)[uz(p)][uz(p)] += 1.0 / Cplx {0.01, 0.1};
  }
  // spot loads (kW, kvar per phase), as constant admittances
  y.load(3, 0, 160, 110);
  y.load(3, 1, 120, 90);
  y.load(3, 2, 120, 90);
  y.load(4, 1, 170, 125);
  y.load(5, 1, 230, 132);
  y.load(6, 0, 385, 220);
  y.load(6, 1, 385, 220);
  y.load(6, 2, 385, 220);
  y.load(8, 2, 170, 80);
  y.load(9, 0, 128, 86);
  y.load(11, 0, 485, 190);
  y.load(11, 1, 68, 60);
  y.load(11, 2, 290, 212);
  y.load(12, 2, 170, 151);
  y.load(10, 0, 0.0, 0.0);
  // shunt capacitors (675: 200 kvar per phase, 611: 100 kvar phase c)
  for (Index p = 0; p < 3; ++p) {
    y.load(11, p, 0.0, -200);
  }
  y.load(8, 2, 0.0, -100);
  return make_case(
      "ieee13_yabc", "feeder_3ph", y.real_form(), uniform_part(78, 6));
}

Case radial_feeder_yabc(Index buses, std::uint64_t seed, bool chain)
{
  Rng rng(seed);
  Yabc y(buses);
  const auto& cfg = ieee_configs();
  constexpr std::array<int, 3> k_cfg {601, 602, 606};
  for (Index i = 1; i < buses; ++i) {
    const Index parent = chain ? i - 1 : rng.below(i);
    y.line(
        parent, i, cfg.at(k_cfg[uz(rng.below(3))]), rng.uniform(200.0, 2000.0));
    for (Index p = 0; p < 3; ++p) {
      y.load(i, p, rng.uniform(20.0, 300.0), rng.uniform(5.0, 150.0));
    }
  }
  for (Index p = 0; p < 3; ++p) {
    y.at(0, 0)[uz(p)][uz(p)] += 1.0 / Cplx {0.01, 0.1};
  }
  return make_case(std::format("feeder{}_{}", chain ? "_chain" : "", buses),
                   "feeder_3ph",
                   y.real_form(),
                   uniform_part(6 * buses, 6),
                   chain);
}

Case polar_jacobian(Index rows, Index cols, std::uint64_t seed)
{
  Rng rng(seed);
  const auto ybus = lattice_ybus(rows, cols, rng);
  const Index nbus = rows * cols;
  std::vector<double> v(uz(nbus));
  std::vector<double> th(uz(nbus));
  for (Index i = 0; i < nbus; ++i) {
    v[uz(i)] = rng.uniform(0.95, 1.05);
    th[uz(i)] = i == 0 ? 0.0 : rng.uniform(-0.3, 0.3);
  }
  std::vector<double> pinj(uz(nbus), 0.0);
  std::vector<double> qinj(uz(nbus), 0.0);
  for (const auto& [key, y] : ybus) {
    const auto [i, k] = key;
    const double t = th[uz(i)] - th[uz(k)];
    const double vv = v[uz(i)] * v[uz(k)];
    pinj[uz(i)] += vv * ((y.real() * std::cos(t)) + (y.imag() * std::sin(t)));
    qinj[uz(i)] += vv * ((y.real() * std::sin(t)) - (y.imag() * std::cos(t)));
  }
  Triplets tr;
  tr.n = 2 * (nbus - 1);
  for (const auto& [key, y] : ybus) {
    const auto [i, k] = key;
    if (i == 0 || k == 0) {
      continue;  // the slack
    }
    const Index r = 2 * (i - 1);
    const Index c = 2 * (k - 1);
    const double g = y.real();
    const double b = y.imag();
    const double vi = v[uz(i)];
    if (i != k) {
      const double t = th[uz(i)] - th[uz(k)];
      const double vk = v[uz(k)];
      tr.add(r, c, vi * vk * ((g * std::sin(t)) - (b * std::cos(t))));
      tr.add(r, c + 1, vi * ((g * std::cos(t)) + (b * std::sin(t))));
      tr.add(r + 1, c, -vi * vk * ((g * std::cos(t)) + (b * std::sin(t))));
      tr.add(r + 1, c + 1, vi * ((g * std::sin(t)) - (b * std::cos(t))));
    } else {
      const double p = pinj[uz(i)];
      const double q = qinj[uz(i)];
      tr.add(r, c, -q - (b * vi * vi));
      tr.add(r, c + 1, (p / vi) + (g * vi));
      tr.add(r + 1, c, p - (g * vi * vi));
      tr.add(r + 1, c + 1, (q / vi) - (b * vi));
    }
  }
  return make_case(std::format("polar_jac_{}x{}", rows, cols),
                   "acpf_polar",
                   tr,
                   uniform_part(tr.n, 2));
}

Case dae_jacobian(Index rows, Index cols, std::uint64_t seed)
{
  Rng rng(seed);
  const auto ybus = lattice_ybus(rows, cols, rng);
  const Index nbus = rows * cols;
  constexpr std::array<Index, 4> k_states {2, 4, 6, 9};
  constexpr double h = 0.01;
  // layout: bus i (2 scalars), then its machine (if any)
  std::vector<Index> bus_at(uz(nbus));
  std::vector<Index> gen_at(uz(nbus), -1);
  std::vector<Index> gen_m(uz(nbus), 0);
  std::vector<Index> part {0};
  Index at = 0;
  for (Index i = 0; i < nbus; ++i) {
    bus_at[uz(i)] = at;
    at += 2;
    part.push_back(at);
    if (i % 3 == 0) {
      const Index m = k_states[uz((i / 3) % 4)];
      gen_at[uz(i)] = at;
      gen_m[uz(i)] = m;
      at += m;
      part.push_back(at);
    }
  }
  Triplets tr;
  tr.n = at;
  for (const auto& [key, y] : ybus) {
    const auto [i, k] = key;
    const Index r = bus_at[uz(i)];
    const Index c = bus_at[uz(k)];
    tr.add(r, c, y.real());
    tr.add(r, c + 1, -y.imag());
    tr.add(r + 1, c, y.imag());
    tr.add(r + 1, c + 1, y.real());
  }
  for (Index i = 0; i < nbus; ++i) {
    const Index g0 = gen_at[uz(i)];
    if (g0 < 0) {
      // a constant-impedance load keeps the network block well posed
      tr.add(bus_at[uz(i)], bus_at[uz(i)], rng.uniform(0.5, 2.0));
      tr.add(bus_at[uz(i)] + 1, bus_at[uz(i)] + 1, rng.uniform(0.5, 2.0));
      continue;
    }
    const Index m = gen_m[uz(i)];
    const Index bi = bus_at[uz(i)];
    // I − h J_xx: J_xx dense, eigenvalues in the left half plane
    for (Index r = 0; r < m; ++r) {
      for (Index c = 0; c < m; ++c) {
        const double jx =
            r == c ? -rng.uniform(0.5, 20.0) : rng.uniform(-3.0, 3.0);
        tr.add(g0 + r, g0 + c, (r == c ? 1.0 : 0.0) - (h * jx));
      }
      // −h J_xy: the states see the terminal voltage
      tr.add(g0 + r, bi, -h * rng.uniform(-5.0, 5.0));
      tr.add(g0 + r, bi + 1, -h * rng.uniform(-5.0, 5.0));
    }
    // J_yx: the injected current depends on the first two states (the
    // internal emf / rotor angle); the Norton admittance on the bus
    for (Index c = 0; c < std::min<Index>(m, 2); ++c) {
      tr.add(bi, g0 + c, rng.uniform(-4.0, 4.0));
      tr.add(bi + 1, g0 + c, rng.uniform(-4.0, 4.0));
    }
    const double gn = rng.uniform(0.1, 1.0);
    const double bn = rng.uniform(3.0, 10.0);
    tr.add(bi, bi, gn);
    tr.add(bi, bi + 1, bn);
    tr.add(bi + 1, bi, -bn);
    tr.add(bi + 1, bi + 1, gn);
  }
  return make_case(
      std::format("dae_jac_{}x{}", rows, cols), "dae", tr, std::move(part));
}

Case block_angular_basis(
    Index scenarios, Index per, Index coupling, Index b, std::uint64_t seed)
{
  Rng rng(seed);
  const Index n = (scenarios * per) + coupling;
  Triplets tr;
  tr.n = n;
  const Index c0 = scenarios * per;  // coupling rows / columns
  for (Index s = 0; s < scenarios; ++s) {
    const Index o = s * per;
    // a permuted, nearly triangular basis block: column j's pivot row
    // sigma(j), plus a few entries below in the permuted order
    std::vector<Index> sigma(uz(per));
    for (Index j = 0; j < per; ++j) {
      sigma[uz(j)] = j;
    }
    for (Index j = per - 1; j > 0; --j) {
      std::swap(sigma[uz(j)], sigma[uz(rng.below(j + 1))]);
    }
    for (Index j = 0; j < per; ++j) {
      const double sgn = rng.uniform() < 0.5 ? -1.0 : 1.0;
      tr.add(o + sigma[uz(j)], o + j, sgn * rng.uniform(1.0, 10.0));
      for (Index e = 0; e < 2; ++e) {
        const Index jj = rng.below(per);
        if (jj > j) {
          tr.add(o + sigma[uz(jj)], o + j, rng.uniform(-1.0, 1.0));
        }
      }
    }
    // linking: first-stage columns in this scenario's rows, linking
    // rows over this scenario's columns
    for (Index k = 0; k < coupling; ++k) {
      tr.add(o + rng.below(per), c0 + k, rng.uniform(-0.5, 0.5));
      tr.add(c0 + k, o + rng.below(per), rng.uniform(-0.5, 0.5));
    }
  }
  for (Index k = 0; k < coupling; ++k) {
    tr.add(c0 + k, c0 + k, rng.uniform(5.0, 10.0));
  }
  // pad n to a multiple of b with unit diagonals
  Index np = n;
  while (np % b != 0) {
    tr.add(np, np, 1.0);
    ++np;
  }
  tr.n = np;
  return make_case(std::format("block_angular_{}x{}_b{}", scenarios, per, b),
                   "lp_block_angular",
                   tr,
                   uniform_part(np, b));
}

Case random_block(Index nb,
                  Index b,
                  Index degree,
                  double kappa,
                  Index singular_pairs,
                  std::uint64_t seed)
{
  Rng rng(seed);
  const Index n = nb * b;
  // block pattern: symmetric, a 2-D mesh of blocks (side ~ sqrt(nb))
  // with `degree` / 2 - 1 extra neighbours inside a small window per
  // block and a few long links (1 %): the fill of a planar network, not
  // the catastrophic fill of a random graph
  std::vector<std::vector<Index>> nbr(uz(nb));
  const auto side = std::max<Index>(
      1, static_cast<Index>(std::sqrt(static_cast<double>(nb))));
  const auto link = [&](Index i, Index j)
  {
    if (j != i && j >= 0 && j < nb) {
      nbr[uz(i)].push_back(j);
      nbr[uz(j)].push_back(i);
    }
  };
  for (Index i = 0; i < nb; ++i) {
    if ((i + 1) % side != 0) {
      link(i, i + 1);
    }
    link(i, i + side);
    for (Index d = 0; d < (degree / 2) - 1; ++d) {
      if (rng.uniform() < 0.01) {
        link(i, rng.below(nb));
      } else {
        link(i, i + side + 1 - rng.below(3));
      }
    }
  }
  // the singular pairs: blocks with no diagonal block, coupled only to
  // each other (rows) by identities
  std::vector<char> special(uz(nb), 0);
  std::vector<Index> partner(uz(nb), -1);
  for (Index k = 0; k < singular_pairs && (2 * k) + 1 < nb; ++k) {
    const Index a = (nb / (singular_pairs + 1)) * (k + 1);
    const Index c = a + 1 < nb ? a + 1 : a - 1;
    if (special[uz(a)] != 0 || special[uz(c)] != 0) {
      continue;
    }
    special[uz(a)] = special[uz(c)] = 1;
    partner[uz(a)] = c;
    partner[uz(c)] = a;
  }
  // two-sided scaling: log-uniform r_i, c_j over sqrt(kappa) each
  const double half = std::sqrt(std::max(1.0, kappa));
  std::vector<double> rs(uz(n));
  std::vector<double> cs(uz(n));
  for (Index i = 0; i < n; ++i) {
    rs[uz(i)] = std::pow(half, -rng.uniform());
    cs[uz(i)] = std::pow(half, -rng.uniform());
  }
  if (n > 1) {
    rs[0] = 1.0;
    cs[0] = 1.0;
    rs[uz(n - 1)] = 1.0 / half;
    cs[uz(n - 1)] = 1.0 / half;
  }
  Triplets tr;
  tr.n = n;
  const auto add = [&](Index i, Index j, double v)
  { tr.add(i, j, rs[uz(i)] * v * cs[uz(j)]); };
  for (Index i = 0; i < nb; ++i) {
    auto& nn = nbr[uz(i)];
    std::ranges::sort(nn);
    const auto [f, l] = std::ranges::unique(nn);
    nn.erase(f, l);
    if (special[uz(i)] != 0) {
      // an explicit zero diagonal block (structurally present: the
      // block path sees it and must reject it numerically)
      const Index j = partner[uz(i)];
      for (Index r = 0; r < b; ++r) {
        for (Index c = 0; c < b; ++c) {
          tr.add((i * b) + r, (i * b) + c, 0.0);
        }
        add((i * b) + r, (j * b) + r, 1.0);
      }
      continue;
    }
    double off = 0.0;
    for (const Index j : nn) {
      if (special[uz(j)] != 0 && rng.uniform() < 0.5) {
        continue;  // the special pairs keep their rows to themselves
      }
      for (Index r = 0; r < b; ++r) {
        for (Index c = 0; c < b; ++c) {
          const double v = rng.uniform(-1.0, 1.0);
          add((i * b) + r, (j * b) + c, v);
        }
      }
      off += static_cast<double>(b);
    }
    // the diagonal block: dense random plus a dominant diagonal
    for (Index r = 0; r < b; ++r) {
      for (Index c = 0; c < b; ++c) {
        double v = rng.uniform(-1.0, 1.0);
        if (r == c) {
          v += (off + static_cast<double>(b)) * (1.0 + rng.uniform());
        }
        add((i * b) + r, (i * b) + c, v);
      }
    }
  }
  return make_case(
      std::format("random_nb{}_b{}_k{:.0e}_s{}", nb, b, kappa, singular_pairs),
      "synthetic",
      tr,
      uniform_part(n, b));
}

Case time_coupled(
    Index periods, Index grid, Index stride, bool kkt, std::uint64_t seed)
{
  Rng rng(seed);
  // the period's DC network: B (Laplacian of the lattice susceptances)
  // with the slack angle fixed by a unit row / column
  std::map<std::pair<Index, Index>, double> bm;
  for (const auto& [a, b] : lattice(grid, grid, rng)) {
    const double s = rng.uniform(5.0, 30.0);
    bm[{a, a}] += s;
    bm[{b, b}] += s;
    bm[{a, b}] -= s;
    bm[{b, a}] -= s;
  }
  const Index nn = grid * grid;
  std::vector<Index> sto;
  for (Index i = 0; i < nn; i += stride) {
    sto.push_back(i);
  }
  const auto ns = static_cast<Index>(sto.size());
  Triplets tr;
  const auto bval = [&](Index i, Index j, double v)
  {
    if (i == 0 || j == 0) {
      return i == j ? 1.0 : 0.0;  // slack angle
    }
    return v;
  };
  if (!kkt) {
    const Index b = nn + ns;
    tr.n = periods * b;
    for (Index t = 0; t < periods; ++t) {
      const Index o = t * b;
      for (const auto& [key, v] : bm) {
        if (const double x = bval(key.first, key.second, v); x != 0.0) {
          tr.add(o + key.first, o + key.second, x);
        }
      }
      for (Index s = 0; s < ns; ++s) {
        const double a = rng.uniform(0.5, 2.0);
        const Index bus = sto[uz(s)];
        if (bus != 0) {
          tr.add(o + bus, o + nn + s, -a);
        }
        tr.add(o + nn + s, o + bus, a);
        tr.add(o + nn + s, o + nn + s, 1.0 + rng.uniform(0.01, 0.1));
        if (t > 0) {
          tr.add(o + nn + s, o - b + nn + s, -1.0);  // L_t: e_{t-1}
        }
        if (t + 1 < periods) {
          tr.add(o + nn + s, o + b + nn + s, -0.1);  // U_t: ramp
        }
      }
    }
    return make_case(std::format("time_coupled_T{}_g{}", periods, grid),
                     "time_coupled",
                     tr,
                     uniform_part(tr.n, b),
                     /*tridiagonal=*/true);
  }
  // KKT: per period (g at the storage buses as generators, θ, λ)
  const Index ng = ns;
  const Index b = ng + nn + nn;
  const double rho = 5.0;
  tr.n = periods * b;
  for (Index t = 0; t < periods; ++t) {
    const Index o = t * b;
    const Index og = o;
    const Index oth = o + ng;
    const Index ol = o + ng + nn;
    for (Index g = 0; g < ng; ++g) {
      const double h = rng.uniform(0.5, 2.0);
      const double ramp = (t > 0 ? rho : 0.0) + (t + 1 < periods ? rho : 0.0);
      tr.add(og + g, og + g, h + ramp);
      // E_g^T: the generator enters its bus's balance row
      tr.add(og + g, ol + sto[uz(g)], 1.0);
      tr.add(ol + sto[uz(g)], og + g, 1.0);
      if (t > 0) {
        tr.add(og + g, og - b + g, -rho);
      }
      if (t + 1 < periods) {
        tr.add(og + g, og + b + g, -rho);
      }
    }
    for (Index i = 0; i < nn; ++i) {
      tr.add(oth + i, oth + i, 1e-6);  // δ I: angle regularisation
    }
    for (const auto& [key, v] : bm) {
      if (const double x = bval(key.first, key.second, v); x != 0.0) {
        tr.add(oth + key.first, ol + key.second, -x);
        tr.add(ol + key.first, oth + key.second, -x);
      }
    }
  }
  return make_case(std::format("kkt_multiperiod_T{}_g{}", periods, grid),
                   "time_coupled_kkt",
                   tr,
                   uniform_part(tr.n, b),
                   /*tridiagonal=*/true);
}

Case dae_window(Index steps, std::uint64_t seed)
{
  const auto base = dae_jacobian(2, 2, seed);
  const Index m = base.pattern.n;
  // states: the scalars of machine blocks (partition entries of size != 2)
  std::vector<char> is_state(uz(m), 0);
  for (std::size_t k = 0; k + 1 < base.partition.size(); ++k) {
    if (base.partition[k + 1] - base.partition[k] != 2) {
      for (Index v = base.partition[k]; v < base.partition[k + 1]; ++v) {
        is_state[uz(v)] = 1;
      }
    }
  }
  Triplets tr;
  tr.n = steps * m;
  for (Index s = 0; s < steps; ++s) {
    const Index o = s * m;
    for (Index j = 0; j < m; ++j) {
      for (Index e = base.pattern.col_ptr[j]; e < base.pattern.col_ptr[j + 1];
           ++e)
      {
        tr.add(o + base.pattern.row_idx[e], o + j, base.values[uz(e)]);
      }
      if (s > 0 && is_state[uz(j)] != 0) {
        tr.add(o + j, o - m + j, -1.0);  // −M x_{k−1}
      }
    }
  }
  return make_case(std::format("dae_window_{}", steps),
                   "dae_window",
                   tr,
                   uniform_part(tr.n, m),
                   /*tridiagonal=*/true);
}

Case transport_chain(Index segments, Index b, std::uint64_t seed)
{
  Rng rng(seed);
  Triplets tr;
  tr.n = segments * b;
  const double dt = 0.5;
  for (Index k = 0; k < segments; ++k) {
    const Index o = k * b;
    for (Index r = 0; r < b; ++r) {
      for (Index c = 0; c < b; ++c) {
        // storage term 1/dt on the diagonal, the local coupling of the
        // segment's variables (pressure-flow, volume-turbine-spill)
        double v = rng.uniform(-0.5, 0.5);
        if (r == c) {
          v += (1.0 / dt) + 2.0;
        }
        tr.add(o + r, o + c, v);
      }
      if (k > 0) {
        // upwind inflow from the segment above
        for (Index c = 0; c < b; ++c) {
          tr.add(o + r, o - b + c, -(r == c ? 1.0 : 0.2) * rng.uniform());
        }
      }
      if (k + 1 < segments) {
        tr.add(o + r, o + b + r, -0.3 * rng.uniform());  // diffusion
      }
    }
  }
  return make_case(std::format("transport_N{}_b{}", segments, b),
                   "transport_chain",
                   tr,
                   uniform_part(tr.n, b),
                   /*tridiagonal=*/true);
}

Case synthetic_tridiagonal(Index nblocks,
                           Index b,
                           double dominance,
                           Index near_singular_at,
                           std::uint64_t seed)
{
  Rng rng(seed);
  const auto bb = uz(b * b);
  std::vector<std::vector<double>> dk(uz(nblocks));
  std::vector<std::vector<double>> lk(uz(nblocks));
  std::vector<std::vector<double>> uk(uz(nblocks));
  const auto rnd = [&](std::vector<double>& m)
  {
    m.resize(bb);
    for (auto& v : m) {
      v = rng.uniform(-1.0, 1.0);
    }
  };
  for (Index k = 0; k < nblocks; ++k) {
    rnd(dk[uz(k)]);
    rnd(lk[uz(k)]);
    rnd(uk[uz(k)]);
    // ‖L‖∞ + ‖U‖∞ <= 2b; the diagonal shift makes ‖D^-1‖ ≈ 1 / shift
    const double shift = dominance * 2.0 * static_cast<double>(b);
    for (Index r = 0; r < b; ++r) {
      dk[uz(k)][uz((r * b) + r)] += (r % 2 == 0 ? 1.0 : -1.0) * shift;
    }
  }
  if (near_singular_at >= 1 && near_singular_at < nblocks) {
    // S_{k-1} by the recurrence, then D_k = L_k S_{k-1}^-1 U_{k-1} + ε I
    std::vector<double> s = dk[0];
    for (Index k = 1; k <= near_singular_at; ++k) {
      std::vector<double> g = uk[uz(k - 1)];  // S^-1 U
      dense_solve(s, b, g);
      std::vector<double> lg(bb, 0.0);
      for (Index r = 0; r < b; ++r) {
        for (Index p = 0; p < b; ++p) {
          for (Index c = 0; c < b; ++c) {
            lg[uz((r * b) + c)] +=
                lk[uz(k)][uz((r * b) + p)] * g[uz((p * b) + c)];
          }
        }
      }
      if (k == near_singular_at) {
        double nd = 0.0;
        for (const double v : lg) {
          nd = std::max(nd, std::abs(v));
        }
        for (std::size_t e = 0; e < bb; ++e) {
          dk[uz(k)][e] = lg[e];
        }
        for (Index r = 0; r < b; ++r) {
          dk[uz(k)][uz((r * b) + r)] += 1e-13 * std::max(nd, 1.0);
        }
        break;
      }
      for (std::size_t e = 0; e < bb; ++e) {
        s[e] = dk[uz(k)][e] - lg[e];
      }
    }
  }
  Triplets tr;
  tr.n = nblocks * b;
  for (Index k = 0; k < nblocks; ++k) {
    const Index o = k * b;
    for (Index r = 0; r < b; ++r) {
      for (Index c = 0; c < b; ++c) {
        tr.add(o + r, o + c, dk[uz(k)][uz((r * b) + c)]);
        if (k > 0) {
          tr.add(o + r, o - b + c, lk[uz(k)][uz((r * b) + c)]);
        }
        if (k + 1 < nblocks) {
          tr.add(o + r, o + b + c, uk[uz(k)][uz((r * b) + c)]);
        }
      }
    }
  }
  return make_case(std::format("tridiag_N{}_b{}_d{}{}",
                               nblocks,
                               b,
                               dominance,
                               near_singular_at >= 1 ? "_nearsing" : ""),
                   "synthetic_tridiagonal",
                   tr,
                   uniform_part(tr.n, b),
                   /*tridiagonal=*/true);
}

std::vector<double> x_true(Index n, std::uint64_t seed)
{
  Rng rng(seed);
  std::vector<double> x(uz(n));
  for (auto& v : x) {
    v = rng.uniform(0.1, 1.0) * (rng.uniform() < 0.5 ? -1.0 : 1.0);
  }
  return x;
}

void multiply(const Case& c,
              const std::vector<double>& x,
              std::vector<double>& y)
{
  gtlu::multiply(c.pattern, c.values, x, y);
}

double norm1(const Case& c)
{
  double best = 0.0;
  for (Index j = 0; j < c.pattern.n; ++j) {
    double s = 0.0;
    for (Index e = c.pattern.col_ptr[j]; e < c.pattern.col_ptr[j + 1]; ++e) {
      s += std::abs(c.values[uz(e)]);
    }
    best = std::max(best, s);
  }
  return best;
}

}  // namespace gtlu::cases
