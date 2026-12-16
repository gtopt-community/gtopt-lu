// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      power_cases.cpp
 * @brief     Literature power-system pencils (see power_cases.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Data: the published tables of the cited books (numbers only).  The
 * model equations follow Kundur 1994 §3.3-3.4 (per-unit flux-linkage
 * equations), §3.8 (saturation), §4.2 (standard -> fundamental
 * parameters, the "classical" expressions) and §12.5 (the small-signal
 * model: stator transients and the speed in the stator voltages
 * neglected).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "power_cases.hpp"

namespace gtlu::test
{

namespace
{

using C = std::complex<double>;
using Sz = std::size_t;

constexpr double k_w0 = 2.0 * std::numbers::pi * 60.0;

template<class T>
double re(const T& x)
{
  if constexpr (std::is_same_v<T, C>) {
    return x.real();
  } else {
    return x;
  }
}

struct Bus
{
  double p_load {0.0};  ///< system pu (Sb = 100 MVA)
  double q_load {0.0};
  double b_shunt {0.0};
  enum class Kind : unsigned char
  {
    pq,
    pv,
    slack,
  } kind {Kind::pq};
  double v_set {1.0};
  double p_gen {0.0};
  double angle {0.0};  ///< slack angle [rad]
};

struct Network
{
  std::vector<Bus> bus;
  std::vector<PencilCase::Branch> br;
  std::vector<double> b_branch;  ///< total line charging per branch
  /// G, B of Ybus (nb x nb, column-major), without load admittances.
  std::vector<double> g;
  std::vector<double> b;

  [[nodiscard]] int nb() const { return static_cast<int>(bus.size()); }

  void build_ybus()
  {
    const auto n = static_cast<Sz>(nb());
    std::vector<C> y(n * n, C {});
    for (Sz k = 0; k < br.size(); ++k) {
      const auto& e = br[k];
      const C ys = 1.0 / C {e.r, e.x};
      const auto f = static_cast<Sz>(e.from);
      const auto t = static_cast<Sz>(e.to);
      const C ysh {0.0, b_branch[k] / 2.0};
      y[f + (f * n)] += ys + ysh;
      y[t + (t * n)] += ys + ysh;
      y[f + (t * n)] -= ys;
      y[t + (f * n)] -= ys;
    }
    for (Sz k = 0; k < n; ++k) {
      y[k + (k * n)] += C {0.0, bus[k].b_shunt};
    }
    g.resize(n * n);
    b.resize(n * n);
    for (Sz i = 0; i < n * n; ++i) {
      g[i] = y[i].real();
      b[i] = y[i].imag();
    }
  }

  [[nodiscard]] std::vector<C> ybus() const
  {
    std::vector<C> y(g.size());
    for (Sz i = 0; i < g.size(); ++i) {
      y[i] = C {g[i], b[i]};
    }
    return y;
  }
};

/// Dense real Newton with a central-difference Jacobian.
void newton(
    const std::function<void(std::span<const double>, std::span<double>)>& f,
    std::vector<double>& x,
    double tol,
    const char* what)
{
  const Sz n = x.size();
  std::vector<double> r(n);
  std::vector<double> rp(n);
  std::vector<double> rm(n);
  std::vector<double> xp(n);
  std::vector<C> jac(n * n);
  std::vector<C> rhs(n);
  for (int it = 0; it < 50; ++it) {
    f(x, r);
    double nr = 0.0;
    for (const double v : r) {
      nr = std::max(nr, std::abs(v));
    }
    if (nr < tol) {
      return;
    }
    for (Sz k = 0; k < n; ++k) {
      const double h = 1e-7 * std::max(1.0, std::abs(x[k]));
      xp = x;
      xp[k] += h;
      f(xp, rp);
      xp[k] -= 2.0 * h;
      f(xp, rm);
      for (Sz i = 0; i < n; ++i) {
        jac[i + (k * n)] = (rp[i] - rm[i]) / (2.0 * h);
      }
    }
    for (Sz i = 0; i < n; ++i) {
      rhs[i] = -r[i];
    }
    gtlu::dense_complex_solve(jac, rhs, static_cast<Index>(n));
    for (Sz i = 0; i < n; ++i) {
      x[i] += rhs[i].real();
    }
  }
  throw std::runtime_error(std::string {"newton did not converge: "} + what);
}

/// Polar power flow; returns the complex bus voltages.  Loads constant
/// power here (the operating point of the published tables).
std::vector<C> power_flow(const Network& net)
{
  const int nb = net.nb();
  std::vector<int> th_idx(static_cast<Sz>(nb), -1);
  std::vector<int> v_idx(static_cast<Sz>(nb), -1);
  int nx = 0;
  for (int k = 0; k < nb; ++k) {
    if (net.bus[static_cast<Sz>(k)].kind != Bus::Kind::slack) {
      th_idx[static_cast<Sz>(k)] = nx++;
    }
  }
  for (int k = 0; k < nb; ++k) {
    if (net.bus[static_cast<Sz>(k)].kind == Bus::Kind::pq) {
      v_idx[static_cast<Sz>(k)] = nx++;
    }
  }
  const auto volts = [&](std::span<const double> x)
  {
    std::vector<C> v(static_cast<Sz>(nb));
    for (int k = 0; k < nb; ++k) {
      const auto& bu = net.bus[static_cast<Sz>(k)];
      const double th = th_idx[static_cast<Sz>(k)] >= 0
          ? x[static_cast<Sz>(th_idx[static_cast<Sz>(k)])]
          : bu.angle;
      const double vm = v_idx[static_cast<Sz>(k)] >= 0
          ? x[static_cast<Sz>(v_idx[static_cast<Sz>(k)])]
          : bu.v_set;
      v[static_cast<Sz>(k)] = std::polar(vm, th);
    }
    return v;
  };
  const auto y = net.ybus();
  const auto n = static_cast<Sz>(nb);
  const auto mismatch = [&](std::span<const double> x, std::span<double> r)
  {
    const auto v = volts(x);
    for (Sz k = 0; k < n; ++k) {
      C iy {};
      for (Sz j = 0; j < n; ++j) {
        iy += y[k + (j * n)] * v[j];
      }
      const C s = v[k] * std::conj(iy);
      const auto& bu = net.bus[k];
      const double p = bu.p_gen - bu.p_load;
      if (th_idx[k] >= 0) {
        r[static_cast<Sz>(th_idx[k])] = s.real() - p;
      }
      if (v_idx[k] >= 0) {
        r[static_cast<Sz>(v_idx[k])] = s.imag() + bu.q_load;
      }
    }
  };
  std::vector<double> x(static_cast<Sz>(nx), 0.0);
  for (Sz k = 0; k < n; ++k) {
    if (v_idx[k] >= 0) {
      x[static_cast<Sz>(v_idx[k])] = 1.0;
    }
  }
  newton(mismatch, x, 1e-12, "power flow");
  return volts(x);
}

/// Complex-step Jacobian of a residual F: R^n -> R^n written for T =
/// complex<double>.
std::vector<double> complex_step_jacobian(
    const std::function<void(std::span<const C>, std::span<C>)>& f,
    std::span<const double> z0)
{
  const Sz n = z0.size();
  constexpr double h = 1e-30;
  std::vector<double> jac(n * n);
  std::vector<C> z(z0.begin(), z0.end());
  std::vector<C> r(n);
  for (Sz k = 0; k < n; ++k) {
    z[k] += C {0.0, h};
    f(z, r);
    for (Sz i = 0; i < n; ++i) {
      jac[i + (k * n)] = r[i].imag() / h;
    }
    z[k] = C {z0[k], 0.0};
  }
  return jac;
}

SparseMatrix dense_to_sparse(std::span<const double> a, Sz n)
{
  std::vector<Index> ri;
  std::vector<Index> ci;
  std::vector<double> vv;
  for (Sz c = 0; c < n; ++c) {
    for (Sz r = 0; r < n; ++r) {
      if (a[r + (c * n)] != 0.0) {
        ri.push_back(static_cast<Index>(r));
        ci.push_back(static_cast<Index>(c));
        vv.push_back(a[r + (c * n)]);
      }
    }
  }
  auto m = sparse_from_triplets(static_cast<Index>(n), ri, ci, vv);
  if (!m) {
    throw std::runtime_error("dense_to_sparse");
  }
  return std::move(*m);
}

// ---------------------------------------------------------------------
// Kundur two-area (Example 12.6)
// ---------------------------------------------------------------------

/// Fundamental parameters (machine base) from the standard ones by the
/// classical expressions of Kundur §4.2.
struct Machine
{
  double h {6.5};
  double ra {0.0025};
  double ll {0.2};
  double ladu {1.6};
  double laqu {1.5};
  double lfd {0};
  double l1d {0};
  double l1q {0};
  double l2q {0};
  double rfd {0};
  double r1d {0};
  double r1q {0};
  double r2q {0};
  double xd {1.8};
  double xq {1.7};
  double asat {0.015};
  double bsat {9.6};
  double psi_t1 {0.9};
  int bus {0};
  double sb {9.0};  ///< machine MVA / system MVA
  // operating point
  double efd {0.0};
  double tm {0.0};
};

/// One axis, exact conversion (IEEE Std 115 definitions, Kundur §4.2.2):
/// the two open-circuit time constants are the eigen time constants of
/// the rotor circuits with the armature open, the short-circuit ones with
/// it shorted (mutual Lad in parallel with Ll), X' = X T'/T'0 and
/// X'' = X T' T'' / (T'0 T''0).  Unknowns (L1, L2, R1, R2) of the slow
/// (field / first damper) and the fast circuit, started from the
/// classical values.
void exact_axis(double la,
                double ll,
                double xp,
                double xpp,
                double t0p,
                double t0pp,
                double& l1,
                double& l2,
                double& r1,
                double& r2)
{
  const double x = ll + la;
  const double lm = la * ll / (la + ll);
  // (larger, smaller) time constants of [[a+l1, a], [a, a+l2]] diag(r)^-1
  const auto tcs = [](double a, double c1, double c2, double rr1, double rr2)
  {
    const double tr = (((a + c1) / rr1) + ((a + c2) / rr2)) / k_w0;
    const double det =
        (((a + c1) * (a + c2)) - (a * a)) / (rr1 * rr2 * k_w0 * k_w0);
    const double disc = std::sqrt(std::max((tr * tr) - (4.0 * det), 0.0));
    return std::pair {0.5 * (tr + disc), 0.5 * (tr - disc)};
  };
  std::vector<double> p {l1, l2, r1, r2};
  const auto f = [&](std::span<const double> q, std::span<double> r)
  {
    const auto [to1, to2] = tcs(la, q[0], q[1], q[2], q[3]);
    const auto [ts1, ts2] = tcs(lm, q[0], q[1], q[2], q[3]);
    r[0] = (to1 - t0p) / t0p;
    r[1] = (to2 - t0pp) / t0pp;
    r[2] = (x * ts1 / to1) - xp;
    r[3] = (x * ts1 * ts2 / (to1 * to2)) - xpp;
  };
  newton(f, p, 1e-13, "exact parameter conversion");
  l1 = p[0];
  l2 = p[1];
  r1 = p[2];
  r2 = p[3];
}

Machine kundur_machine(double h, int bus, bool exact)
{
  Machine m;
  m.h = h;
  m.bus = bus;
  const double xdp = 0.3;
  const double xqp = 0.55;
  const double xdpp = 0.25;
  const double xqpp = 0.25;
  const double td0p = 8.0;
  const double tq0p = 0.4;
  const double td0pp = 0.03;
  const double tq0pp = 0.05;
  m.ladu = m.xd - m.ll;
  m.laqu = m.xq - m.ll;
  m.lfd = m.ladu * (xdp - m.ll) / (m.ladu - (xdp - m.ll));
  m.l1d = 1.0 / ((1.0 / (xdpp - m.ll)) - (1.0 / m.ladu) - (1.0 / m.lfd));
  m.rfd = (m.ladu + m.lfd) / (k_w0 * td0p);
  m.r1d = (m.l1d + (m.ladu * m.lfd / (m.ladu + m.lfd))) / (k_w0 * td0pp);
  m.l1q = m.laqu * (xqp - m.ll) / (m.laqu - (xqp - m.ll));
  m.l2q = 1.0 / ((1.0 / (xqpp - m.ll)) - (1.0 / m.laqu) - (1.0 / m.l1q));
  m.r1q = (m.laqu + m.l1q) / (k_w0 * tq0p);
  m.r2q = (m.l2q + (m.laqu * m.l1q / (m.laqu + m.l1q))) / (k_w0 * tq0pp);
  if (exact) {
    exact_axis(
        m.ladu, m.ll, xdp, xdpp, td0p, td0pp, m.lfd, m.l1d, m.rfd, m.r1d);
    exact_axis(
        m.laqu, m.ll, xqp, xqpp, tq0p, tq0pp, m.l1q, m.l2q, m.r1q, m.r2q);
  }
  return m;
}

/// Machine equations.  u = [δ, ω, ψfd, ψ1d, ψ1q, ψ2q, id, iq, ψad, ψaq];
/// f gets the 10 residuals (6 differential, 4 algebraic); ir, ii the
/// injected current (machine base, network frame).
template<class T>
void machine_eqs(const Machine& m,
                 KundurSaturation sat,
                 std::span<const T> u,
                 T vr,
                 T vi,
                 std::span<T> f,
                 T& ir,
                 T& ii)
{
  const T& d = u[0];
  const T& w = u[1];
  const T& pfd = u[2];
  const T& p1d = u[3];
  const T& p1q = u[4];
  const T& p2q = u[5];
  const T& id = u[6];
  const T& iq = u[7];
  const T& pad = u[8];
  const T& paq = u[9];
  using std::cos;
  using std::exp;
  using std::sin;
  using std::sqrt;
  const T ed = (vr * sin(d)) - (vi * cos(d));
  const T eq = (vr * cos(d)) + (vi * sin(d));
  const T pd = (-m.ll * id) + pad;
  const T pq = (-m.ll * iq) + paq;
  const T ifd = (pfd - pad) / m.lfd;
  const T i1d = (p1d - pad) / m.l1d;
  const T i1q = (p1q - paq) / m.l1q;
  const T i2q = (p2q - paq) / m.l2q;
  T ksd = T {1.0};
  T ksq = T {1.0};
  if (sat != KundurSaturation::none) {
    const T pat = sqrt((pad * pad) + (paq * paq));
    T psi_i = T {0.0};
    if (re(pat) > m.psi_t1) {
      psi_i = m.asat * exp(m.bsat * (pat - m.psi_t1));
    }
    ksd = pat / (pat + psi_i);
    ksq = sat == KundurSaturation::equal
        ? ksd
        : pat / (pat + ((m.xq / m.xd) * psi_i));
  }
  f[0] = k_w0 * w;
  f[1] = (m.tm - ((pd * iq) - (pq * id))) / (2.0 * m.h);
  f[2] = k_w0 * m.rfd * ((m.efd / m.ladu) - ifd);
  f[3] = -k_w0 * m.r1d * i1d;
  f[4] = -k_w0 * m.r1q * i1q;
  f[5] = -k_w0 * m.r2q * i2q;
  f[6] = pad - (ksd * m.ladu * (-id + ifd + i1d));
  f[7] = paq - (ksq * m.laqu * (-iq + i1q + i2q));
  f[8] = ed + (m.ra * id) + pq;
  f[9] = eq + (m.ra * iq) - pd;
  ir = (id * sin(d)) + (iq * cos(d));
  ii = (-id * cos(d)) + (iq * sin(d));
}

constexpr int k_mvars = 10;
constexpr int k_mdiff = 6;

}  // namespace

PencilCase kundur_two_area(const KundurOptions& opts)
{
  // buses 1..11 -> 0..10; system base 100 MVA, 230 kV lines
  Network net;
  net.bus.resize(11);
  const auto line = [&](int a, int b, double km)
  {
    net.br.push_back(
        {.from = a - 1, .to = b - 1, .r = 0.0001 * km, .x = 0.001 * km});
    net.b_branch.push_back(0.00175 * km);
  };
  const auto xfmr = [&](int a, int b)
  {
    net.br.push_back({.from = a - 1, .to = b - 1, .r = 0.0, .x = 0.15 / 9.0});
    net.b_branch.push_back(0.0);
  };
  xfmr(1, 5);
  xfmr(2, 6);
  xfmr(3, 11);
  xfmr(4, 10);
  line(5, 6, 25.0);
  line(6, 7, 10.0);
  line(7, 8, 110.0);
  line(7, 8, 110.0);
  line(8, 9, 110.0);
  line(8, 9, 110.0);
  line(9, 10, 10.0);
  line(10, 11, 25.0);
  net.bus[6].p_load = 9.67;
  net.bus[6].q_load = 1.0;
  net.bus[6].b_shunt = 2.0;
  net.bus[8].p_load = 17.67;
  net.bus[8].q_load = 1.0;
  net.bus[8].b_shunt = 3.5;
  const auto gen = [&](int k, Bus::Kind kind, double v, double p, double ang)
  {
    auto& b = net.bus[static_cast<Sz>(k - 1)];
    b.kind = kind;
    b.v_set = v;
    b.p_gen = p;
    b.angle = ang * std::numbers::pi / 180.0;
  };
  gen(1, Bus::Kind::pv, 1.03, 7.0, 0.0);
  gen(2, Bus::Kind::pv, 1.01, 7.0, 0.0);
  gen(3, Bus::Kind::slack, 1.03, 0.0, -6.8);
  gen(4, Bus::Kind::pv, 1.01, 7.0, 0.0);
  net.build_ybus();
  const auto v0 = power_flow(net);
  const int nb = net.nb();
  const auto nbs = static_cast<Sz>(nb);
  const auto y = net.ybus();

  const bool ex_p = opts.exact_parameters;
  std::vector<Machine> mach {kundur_machine(6.5, 0, ex_p),
                             kundur_machine(6.5, 1, ex_p),
                             kundur_machine(6.175, 2, ex_p),
                             kundur_machine(6.175, 3, ex_p)};
  const Sz nm = mach.size();
  const Sz nvar = (nm * k_mvars) + (2 * nbs);
  std::vector<double> z0(nvar, 0.0);
  const auto vr_of = [&](int k)
  { return (nm * k_mvars) + (2 * static_cast<Sz>(k)); };

  // machine initialisation: Newton on the steady state for the power-flow
  // current; unknowns [δ, ψfd, ψ1d, ψ1q, ψ2q, id, iq, ψad, ψaq, Efd]
  double init_res = 0.0;
  for (Sz g = 0; g < nm; ++g) {
    auto& m = mach[g];
    const auto k = static_cast<Sz>(m.bus);
    C iy {};
    for (Sz j = 0; j < nbs; ++j) {
      iy += y[k + (j * nbs)] * v0[j];
    }
    const C ig = iy / m.sb;  // machine base (no load at generator buses)
    const C vt = v0[k];
    // unsaturated first guess (Kundur §3.6)
    const C eqq = vt + (C {m.ra, m.xq} * ig);
    const double d0 = std::arg(eqq);
    const double sd = std::sin(d0);
    const double cd = std::cos(d0);
    const double id0 = (ig.real() * sd) - (ig.imag() * cd);
    const double iq0 = (ig.real() * cd) + (ig.imag() * sd);
    const double ed0 = (vt.real() * sd) - (vt.imag() * cd);
    const double eq0 = (vt.real() * cd) + (vt.imag() * sd);
    const double pd0 = eq0 + (m.ra * iq0);
    const double pq0 = -(ed0 + (m.ra * id0));
    const double pad0 = pd0 + (m.ll * id0);
    const double paq0 = pq0 + (m.ll * iq0);
    const double ifd0 = (pad0 / m.ladu) + id0;
    std::vector<double> x {d0,
                           (m.lfd * ifd0) + pad0,
                           pad0,
                           paq0,
                           paq0,
                           id0,
                           iq0,
                           pad0,
                           paq0,
                           m.ladu * ifd0};
    const auto ss = [&](std::span<const double> xs, std::span<double> r)
    {
      Machine mm = m;
      mm.efd = xs[9];
      std::array<double, k_mvars> u {
          xs[0], 0.0, xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7], xs[8]};
      std::array<double, k_mvars> f {};
      double ir = 0.0;
      double ii = 0.0;
      machine_eqs<double>(
          mm, opts.saturation, u, vt.real(), vt.imag(), f, ir, ii);
      r[0] = f[2];
      r[1] = f[3];
      r[2] = f[4];
      r[3] = f[5];
      r[4] = f[6];
      r[5] = f[7];
      r[6] = f[8];
      r[7] = f[9];
      r[8] = ir - ig.real();
      r[9] = ii - ig.imag();
    };
    newton(ss, x, 1e-13, "Kundur machine initialisation");
    m.efd = x[9];
    const double pd = (-m.ll * x[5]) + x[7];
    const double pq = (-m.ll * x[6]) + x[8];
    m.tm = (pd * x[6]) - (pq * x[5]);
    const Sz o = g * k_mvars;
    z0[o + 0] = x[0];
    z0[o + 1] = 0.0;
    for (Sz i = 1; i < 9; ++i) {
      z0[o + 1 + i] = x[i];
    }
  }
  for (int k = 0; k < nb; ++k) {
    z0[vr_of(k)] = v0[static_cast<Sz>(k)].real();
    z0[vr_of(k) + 1] = v0[static_cast<Sz>(k)].imag();
  }
  // load models at the operating point
  struct LoadAt
  {
    int bus;
    double p0;
    double q0;
    double v0;
  };
  std::vector<LoadAt> loads;
  for (int k = 0; k < nb; ++k) {
    const auto& b = net.bus[static_cast<Sz>(k)];
    if (b.p_load != 0.0 || b.q_load != 0.0) {
      loads.push_back({.bus = k,
                       .p0 = b.p_load,
                       .q0 = b.q_load,
                       .v0 = std::abs(v0[static_cast<Sz>(k)])});
    }
  }
  const bool ex = opts.ex12_6_loads;
  const auto sat = opts.saturation;
  const auto residual = [&]<class T>(std::span<const T> z, std::span<T> r)
  {
    std::vector<T> ir(nbs, T {0.0});
    std::vector<T> ii(nbs, T {0.0});
    for (Sz g = 0; g < nm; ++g) {
      const auto& m = mach[g];
      const Sz o = g * k_mvars;
      T gr {};
      T gi {};
      machine_eqs<T>(m,
                     sat,
                     z.subspan(o, k_mvars),
                     z[vr_of(m.bus)],
                     z[vr_of(m.bus) + 1],
                     r.subspan(o, k_mvars),
                     gr,
                     gi);
      ir[static_cast<Sz>(m.bus)] += m.sb * gr;
      ii[static_cast<Sz>(m.bus)] += m.sb * gi;
    }
    for (const auto& l : loads) {
      const auto k = static_cast<Sz>(l.bus);
      const T vr = z[vr_of(l.bus)];
      const T vi = z[vr_of(l.bus) + 1];
      const double bq = l.q0 / (l.v0 * l.v0);
      ir[k] -= bq * vi;
      ii[k] += bq * vr;
      if (ex) {
        using std::sqrt;
        const T vm = sqrt((vr * vr) + (vi * vi));
        ir[k] -= (l.p0 / l.v0) * vr / vm;
        ii[k] -= (l.p0 / l.v0) * vi / vm;
      } else {
        const double gp = l.p0 / (l.v0 * l.v0);
        ir[k] -= gp * vr;
        ii[k] -= gp * vi;
      }
    }
    for (Sz k = 0; k < nbs; ++k) {
      T sr = ir[k];
      T si = ii[k];
      for (Sz j = 0; j < nbs; ++j) {
        const double gg = net.g[k + (j * nbs)];
        const double bb = net.b[k + (j * nbs)];
        if (gg == 0.0 && bb == 0.0) {
          continue;
        }
        const T vr = z[vr_of(static_cast<int>(j))];
        const T vi = z[vr_of(static_cast<int>(j)) + 1];
        sr -= (gg * vr) - (bb * vi);
        si -= (gg * vi) + (bb * vr);
      }
      r[vr_of(static_cast<int>(k))] = sr;
      r[vr_of(static_cast<int>(k)) + 1] = si;
    }
  };
  {
    std::vector<double> r(nvar);
    residual(std::span<const double> {z0}, std::span<double> {r});
    for (const double v : r) {
      init_res = std::max(init_res, std::abs(v));
    }
  }
  const auto jac = complex_step_jacobian(
      [&](std::span<const C> z, std::span<C> r) { residual(z, r); }, z0);

  PencilCase pc;
  pc.name = "kundur_two_area";
  pc.init_residual = init_res;
  pc.j = dense_to_sparse(jac, nvar);
  std::vector<double> ed(nvar, 0.0);
  const std::array<const char*, k_mvars> mn {"delta",
                                             "omega",
                                             "psi_fd",
                                             "psi_1d",
                                             "psi_1q",
                                             "psi_2q",
                                             "id",
                                             "iq",
                                             "psi_ad",
                                             "psi_aq"};
  for (Sz g = 0; g < nm; ++g) {
    for (Sz i = 0; i < k_mvars; ++i) {
      pc.unknowns.push_back("G" + std::to_string(g + 1) + "." + mn[i]);
      pc.differential.push_back(i < k_mdiff);
      if (i < k_mdiff) {
        ed[(g * k_mvars) + i] = 1.0;
      }
    }
    pc.delta.push_back(static_cast<int>(g * k_mvars));
    pc.omega.push_back(static_cast<int>((g * k_mvars) + 1));
  }
  for (int k = 0; k < nb; ++k) {
    pc.unknowns.push_back("B" + std::to_string(k + 1) + ".vr");
    pc.unknowns.push_back("B" + std::to_string(k + 1) + ".vi");
    pc.differential.push_back(false);
    pc.differential.push_back(false);
  }
  pc.e = sparse_diagonal(ed);
  pc.ybus = y;
  pc.v = v0;
  pc.n_bus = nb;
  pc.branches = net.br;
  return pc;
}

// ---------------------------------------------------------------------
// WSCC 9-bus, classical model (Anderson & Fouad Example 2.6)
// ---------------------------------------------------------------------

namespace
{

struct Nine
{
  Network net;
  std::vector<int> gbus {0, 1, 2};
  std::vector<double> h {23.64, 6.4, 3.01};
  std::vector<double> xdp {0.0608, 0.1198, 0.1813};
  std::vector<C> v0;
  std::vector<C> y_full;  ///< Ybus with the constant-impedance loads
  std::vector<double> e;
  std::vector<double> d0;
  std::vector<double> pm;
};

Nine nine_bus()
{
  Nine c;
  auto& net = c.net;
  net.bus.resize(9);
  const auto br = [&](int a, int b, double r, double x, double bc)
  {
    net.br.push_back({.from = a - 1, .to = b - 1, .r = r, .x = x});
    net.b_branch.push_back(bc);
  };
  br(1, 4, 0.0, 0.0576, 0.0);
  br(2, 7, 0.0, 0.0625, 0.0);
  br(3, 9, 0.0, 0.0586, 0.0);
  br(4, 5, 0.01, 0.085, 0.176);
  br(4, 6, 0.017, 0.092, 0.158);
  br(5, 7, 0.032, 0.161, 0.306);
  br(6, 9, 0.039, 0.17, 0.358);
  br(7, 8, 0.0085, 0.072, 0.149);
  br(8, 9, 0.0119, 0.1008, 0.209);
  net.bus[4].p_load = 1.25;
  net.bus[4].q_load = 0.5;
  net.bus[5].p_load = 0.9;
  net.bus[5].q_load = 0.3;
  net.bus[7].p_load = 1.0;
  net.bus[7].q_load = 0.35;
  net.bus[0].kind = Bus::Kind::slack;
  net.bus[0].v_set = 1.04;
  net.bus[1].kind = Bus::Kind::pv;
  net.bus[1].v_set = 1.025;
  net.bus[1].p_gen = 1.63;
  net.bus[2].kind = Bus::Kind::pv;
  net.bus[2].v_set = 1.025;
  net.bus[2].p_gen = 0.85;
  net.build_ybus();
  c.v0 = power_flow(net);
  c.y_full = net.ybus();
  const auto n = static_cast<Sz>(net.nb());
  std::vector<C> iy(n, C {});
  for (Sz k = 0; k < n; ++k) {
    for (Sz j = 0; j < n; ++j) {
      iy[k] += c.y_full[k + (j * n)] * c.v0[j];
    }
  }
  for (Sz k = 0; k < n; ++k) {
    const auto& b = net.bus[k];
    if (b.p_load != 0.0) {
      const double vm2 = std::norm(c.v0[k]);
      c.y_full[k + (k * n)] += C {b.p_load, -b.q_load} / vm2;
    }
  }
  for (Sz g = 0; g < 3; ++g) {
    const auto k = static_cast<Sz>(c.gbus[g]);
    const C i = iy[k];
    const C ep = c.v0[k] + (C {0.0, c.xdp[g]} * i);
    c.e.push_back(std::abs(ep));
    c.d0.push_back(std::arg(ep));
    c.pm.push_back((ep * std::conj(i)).real());
  }
  return c;
}

}  // namespace

PencilCase wscc_nine_bus()
{
  const Nine c = nine_bus();
  const auto nbs = static_cast<Sz>(c.net.nb());
  const Sz nvar = 6 + (2 * nbs);
  const auto vr_of = [](Sz k) { return 6 + (2 * k); };
  const auto residual = [&]<class T>(std::span<const T> z, std::span<T> r)
  {
    std::vector<T> ir(nbs, T {0.0});
    std::vector<T> ii(nbs, T {0.0});
    for (Sz g = 0; g < 3; ++g) {
      using std::cos;
      using std::sin;
      const T& d = z[2 * g];
      const T& w = z[(2 * g) + 1];
      const auto k = static_cast<Sz>(c.gbus[g]);
      const T vr = z[vr_of(k)];
      const T vi = z[vr_of(k) + 1];
      const double e = c.e[g];
      const double x = c.xdp[g];
      const T gr = ((e * sin(d)) - vi) / x;
      const T gi = (vr - (e * cos(d))) / x;
      const T pe = (e * cos(d) * gr) + (e * sin(d) * gi);
      r[2 * g] = k_w0 * w;
      r[(2 * g) + 1] = (c.pm[g] - pe) / (2.0 * c.h[g]);
      ir[k] += gr;
      ii[k] += gi;
    }
    for (Sz k = 0; k < nbs; ++k) {
      T sr = ir[k];
      T si = ii[k];
      for (Sz j = 0; j < nbs; ++j) {
        const C yy = c.y_full[k + (j * nbs)];
        if (yy == C {}) {
          continue;
        }
        const T vr = z[vr_of(j)];
        const T vi = z[vr_of(j) + 1];
        sr -= (yy.real() * vr) - (yy.imag() * vi);
        si -= (yy.real() * vi) + (yy.imag() * vr);
      }
      r[vr_of(k)] = sr;
      r[vr_of(k) + 1] = si;
    }
  };
  std::vector<double> z0(nvar, 0.0);
  for (Sz g = 0; g < 3; ++g) {
    z0[2 * g] = c.d0[g];
  }
  for (Sz k = 0; k < nbs; ++k) {
    z0[vr_of(k)] = c.v0[k].real();
    z0[vr_of(k) + 1] = c.v0[k].imag();
  }
  PencilCase pc;
  pc.name = "wscc_nine_bus";
  {
    std::vector<double> r(nvar);
    residual(std::span<const double> {z0}, std::span<double> {r});
    for (const double v : r) {
      pc.init_residual = std::max(pc.init_residual, std::abs(v));
    }
  }
  const auto jac = complex_step_jacobian(
      [&](std::span<const C> z, std::span<C> r) { residual(z, r); }, z0);
  pc.j = dense_to_sparse(jac, nvar);
  std::vector<double> ed(nvar, 0.0);
  for (Sz g = 0; g < 3; ++g) {
    ed[2 * g] = 1.0;
    ed[(2 * g) + 1] = 1.0;
    pc.unknowns.push_back("G" + std::to_string(g + 1) + ".delta");
    pc.unknowns.push_back("G" + std::to_string(g + 1) + ".omega");
    pc.differential.push_back(true);
    pc.differential.push_back(true);
    pc.delta.push_back(static_cast<int>(2 * g));
    pc.omega.push_back(static_cast<int>((2 * g) + 1));
  }
  for (Sz k = 0; k < nbs; ++k) {
    pc.unknowns.push_back("B" + std::to_string(k + 1) + ".vr");
    pc.unknowns.push_back("B" + std::to_string(k + 1) + ".vi");
    pc.differential.push_back(false);
    pc.differential.push_back(false);
  }
  pc.e = sparse_diagonal(ed);
  pc.ybus = c.net.ybus();
  pc.v = c.v0;
  pc.n_bus = c.net.nb();
  pc.branches = c.net.br;
  return pc;
}

PencilCase tile_pencil(const PencilCase& base,
                       int copies,
                       int tie_bus,
                       double x_tie)
{
  const Index nb = base.j.n();
  const Index n = nb * copies;
  // network unknowns follow the machine ones: bus k at nb − 2 n_bus + 2k
  const Index vr0 = nb - (2 * base.n_bus) + (2 * tie_bus);
  std::vector<Index> ri;
  std::vector<Index> ci;
  std::vector<double> vv;
  std::vector<double> ed;
  ed.reserve(static_cast<Sz>(n));
  for (int c = 0; c < copies; ++c) {
    const Index o = nb * c;
    for (Index col = 0; col < nb; ++col) {
      for (Index q = base.j.pattern.col_ptr[col];
           q < base.j.pattern.col_ptr[col + 1];
           ++q)
      {
        ri.push_back(o + base.j.pattern.row_idx[q]);
        ci.push_back(o + col);
        vv.push_back(base.j.values[static_cast<Sz>(q)]);
      }
    }
    for (Index i = 0; i < nb; ++i) {
      ed.push_back(base.differential[static_cast<Sz>(i)] ? 1.0 : 0.0);
    }
  }
  const double bt = -1.0 / x_tie;  // y = 1/(j x) = j bt
  const auto add = [&](Index r, Index c, double v)
  {
    ri.push_back(r);
    ci.push_back(c);
    vv.push_back(v);
  };
  for (int c = 0; c + 1 < copies; ++c) {
    const Index i = (nb * c) + vr0;
    const Index j = (nb * (c + 1)) + vr0;
    for (const auto& [a, b] : {std::pair {i, j}, std::pair {j, i}}) {
      // residual_a −= y (V_a − V_b), y = j bt
      add(a, a + 1, bt);
      add(a, b + 1, -bt);
      add(a + 1, a, -bt);
      add(a + 1, b, bt);
    }
  }
  PencilCase pc;
  pc.name = base.name + "_x" + std::to_string(copies);
  pc.j = sparse_from_triplets(n, ri, ci, vv).value();
  pc.e = sparse_diagonal(ed);
  for (int c = 0; c < copies; ++c) {
    for (Sz i = 0; i < base.unknowns.size(); ++i) {
      pc.unknowns.push_back(std::to_string(c) + ":" + base.unknowns[i]);
      pc.differential.push_back(base.differential[i]);
    }
    for (const int d : base.delta) {
      pc.delta.push_back(d + (nb * c));
    }
    for (const int w : base.omega) {
      pc.omega.push_back(w + (nb * c));
    }
  }
  pc.init_residual = base.init_residual;
  return pc;
}

std::vector<double> wscc_nine_bus_kron_modes()
{
  const Nine c = nine_bus();
  const auto nb = static_cast<Sz>(c.net.nb());
  // augmented network: buses + 3 internal nodes behind jX'd
  const Sz na = nb + 3;
  std::vector<C> ya(na * na, C {});
  for (Sz j = 0; j < nb; ++j) {
    for (Sz i = 0; i < nb; ++i) {
      ya[i + (j * na)] = c.y_full[i + (j * nb)];
    }
  }
  for (Sz g = 0; g < 3; ++g) {
    const C yg = 1.0 / C {0.0, c.xdp[g]};
    const Sz a = nb + g;
    const auto k = static_cast<Sz>(c.gbus[g]);
    ya[a + (a * na)] += yg;
    ya[k + (k * na)] += yg;
    ya[a + (k * na)] -= yg;
    ya[k + (a * na)] -= yg;
  }
  // Kron reduction onto the internal nodes: Yr = Yii − Yib Ybb^-1 Ybi
  std::vector<C> yr(9, C {});
  for (Sz jj = 0; jj < 3; ++jj) {
    std::vector<C> col(nb);
    std::vector<C> ybb(nb * nb);
    for (Sz i = 0; i < nb; ++i) {
      col[i] = ya[i + ((nb + jj) * na)];
      for (Sz j = 0; j < nb; ++j) {
        ybb[i + (j * nb)] = ya[i + (j * na)];
      }
    }
    gtlu::dense_complex_solve(ybb, col, static_cast<Index>(nb));
    for (Sz ii = 0; ii < 3; ++ii) {
      C s = ya[(nb + ii) + ((nb + jj) * na)];
      for (Sz k = 0; k < nb; ++k) {
        s -= ya[(nb + ii) + (k * na)] * col[k];
      }
      yr[ii + (jj * 3)] = s;
    }
  }
  // K_ij = ∂Pe_i/∂δ_j, Pe_i = Σ_j E_i E_j (G_ij cos δij + B_ij sin δij)
  std::vector<double> a(9, 0.0);
  for (Sz i = 0; i < 3; ++i) {
    double kii = 0.0;
    for (Sz j = 0; j < 3; ++j) {
      if (j == i) {
        continue;
      }
      const double dij = c.d0[i] - c.d0[j];
      const C yij = yr[i + (j * 3)];
      const double kij = c.e[i] * c.e[j]
          * ((-yij.real() * std::sin(dij)) + (yij.imag() * std::cos(dij)));
      a[i + (j * 3)] = kij;  // ∂Pe_i/∂δ_i contribution below
      kii += kij;
    }
    a[i + (i * 3)] = -kii;
  }
  // a = −P, P_ij = ∂Pe_i/∂δ_j (the synchronising matrix).  δ'' =
  // −(ω0 / 2H) P δ, so λ² = −μ with μ = eig(diag(ω0 / 2H) P)
  for (Sz i = 0; i < 3; ++i) {
    for (Sz j = 0; j < 3; ++j) {
      a[i + (j * 3)] *= -k_w0 / (2.0 * c.h[i]);
    }
  }
  auto ev = dense_eigvals(a, 3, /*balance=*/true);
  std::vector<double> out;
  for (const C mu : ev.value_or(std::vector<C> {})) {
    if (mu.real() > 1e-9) {
      out.push_back(std::sqrt(mu.real()));
    }
  }
  std::ranges::sort(out);
  return out;
}

std::vector<double> dense_state_matrix(const PencilCase& c, int& n_diff)
{
  const auto jd = sparse_to_dense(c.j);
  const auto n = static_cast<Sz>(c.j.n());
  std::vector<Sz> xs;
  std::vector<Sz> ys;
  for (Sz i = 0; i < n; ++i) {
    (c.differential[i] ? xs : ys).push_back(i);
  }
  const Sz nx = xs.size();
  const Sz ny = ys.size();
  n_diff = static_cast<int>(nx);
  std::vector<double> a(nx * nx);
  std::vector<C> jyy(ny * ny);
  std::vector<C> rhs(ny);
  for (Sz cx = 0; cx < nx; ++cx) {
    for (Sz i = 0; i < ny; ++i) {
      for (Sz j = 0; j < ny; ++j) {
        jyy[i + (j * ny)] = jd[ys[i] + (ys[j] * n)];
      }
      rhs[i] = jd[ys[i] + (xs[cx] * n)];
    }
    gtlu::dense_complex_solve(jyy, rhs, static_cast<Index>(ny));
    for (Sz rx = 0; rx < nx; ++rx) {
      double s = jd[xs[rx] + (xs[cx] * n)];
      for (Sz i = 0; i < ny; ++i) {
        s -= jd[xs[rx] + (ys[i] * n)] * rhs[i].real();
      }
      a[rx + (cx * nx)] = s;
    }
  }
  return a;
}

SparseMatrix graph_laplacian(const PencilCase& c, bool susceptance_weights)
{
  std::vector<Index> ri;
  std::vector<Index> ci;
  std::vector<double> vv;
  for (const auto& b : c.branches) {
    const double w = susceptance_weights ? 1.0 / b.x : 1.0;
    for (const auto& [r, cc, v] : {std::tuple {b.from, b.from, w},
                                   std::tuple {b.to, b.to, w},
                                   std::tuple {b.from, b.to, -w},
                                   std::tuple {b.to, b.from, -w}})
    {
      ri.push_back(r);
      ci.push_back(cc);
      vv.push_back(v);
    }
  }
  auto m = sparse_from_triplets(c.n_bus, ri, ci, vv);
  return std::move(m.value());
}

SparseMatrix dc_b_matrix(const PencilCase& c, int slack)
{
  std::vector<Index> ri;
  std::vector<Index> ci;
  std::vector<double> vv;
  const auto map = [&](int k) { return k < slack ? k : k - 1; };
  for (const auto& b : c.branches) {
    const double w = 1.0 / b.x;
    const bool f = b.from != slack;
    const bool t = b.to != slack;
    if (f) {
      ri.push_back(map(b.from));
      ci.push_back(map(b.from));
      vv.push_back(w);
    }
    if (t) {
      ri.push_back(map(b.to));
      ci.push_back(map(b.to));
      vv.push_back(w);
    }
    if (f && t) {
      ri.push_back(map(b.from));
      ci.push_back(map(b.to));
      vv.push_back(-w);
      ri.push_back(map(b.to));
      ci.push_back(map(b.from));
      vv.push_back(-w);
    }
  }
  auto m = sparse_from_triplets(c.n_bus - 1, ri, ci, vv);
  return std::move(m.value());
}

}  // namespace gtlu::test
