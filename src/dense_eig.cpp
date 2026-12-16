// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      dense_eig.cpp
 * @brief     Dense reference eigensolvers (see dense_eig.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from G. H. Golub and C. F. Van Loan, *Matrix Computations*,
 * 4th ed., Johns Hopkins, 2013 (cited as G&VL with the algorithm or
 * section number) and B. N. Parlett and C. Reinsch, "Balancing a matrix
 * for calculation of eigenvalues and eigenvectors", Numer. Math. 13
 * (1969) 293-304, doi:10.1007/BF02165404.  No code of LAPACK, EISPACK,
 * Eigen or any other library was used.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/dense_eig.hpp>

namespace gtlu
{

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

using Sz = std::size_t;

[[nodiscard]] Error dense_error(Status s, std::string msg)
{
  return Error {.status = s, .col = {}, .message = std::move(msg)};
}

/// Checks shared by the real dense entry points.
[[nodiscard]] Expected<> check_real(std::span<const double> a, Index n)
{
  if (n < 0 || a.size() != static_cast<Sz>(n) * static_cast<Sz>(n)) {
    return std::unexpected(dense_error(
        Status::invalid,
        std::format("dense eigensolver: {} values for n = {}", a.size(), n)));
  }
  if (!std::ranges::all_of(a, [](double v) { return std::isfinite(v); })) {
    return std::unexpected(
        dense_error(Status::invalid_value, "dense eigensolver: NaN / Inf"));
  }
  return {};
}

/// Householder vector of x (G&VL Alg. 5.1.1, written for the sign that
/// avoids cancellation): (I − beta v v^T) x = alpha e_1, v_0 = x_0 −
/// alpha, alpha = −sign(x_0) ‖x‖.  beta = 0 when x is already zero.
struct House
{
  double alpha {0.0};
  double beta {0.0};
};

House house(std::span<double> x) noexcept
{
  double nrm = 0.0;
  for (const double v : x) {
    nrm = std::hypot(nrm, v);
  }
  if (nrm == 0.0) {
    return {};
  }
  const double alpha = x[0] >= 0.0 ? -nrm : nrm;
  x[0] -= alpha;
  double vtv = 0.0;
  for (const double v : x) {
    vtv += v * v;
  }
  return {.alpha = alpha, .beta = vtv > 0.0 ? 2.0 / vtv : 0.0};
}

/// c, s with [c −s; s c] [x; z] = [r; 0] (the convention of the
/// symmetric QR step below).
std::pair<double, double> rot(double x, double z) noexcept
{
  const double r = std::hypot(x, z);
  if (r == 0.0) {
    return {1.0, 0.0};
  }
  return {x / r, -z / r};
}

}  // namespace

// ---------------------------------------------------------------------
// Symmetric: tridiagonal QR (G&VL Alg. 8.3.1 + 8.3.2)
// ---------------------------------------------------------------------

Expected<DenseSymEig> dense_sym_eig(std::span<const double> a,
                                    Index n,
                                    bool want_vectors)
{
  if (auto ok = check_real(a, n); !ok) {
    return std::unexpected(ok.error());
  }
  const Sz m = static_cast<Sz>(n);
  DenseSymEig out;
  if (m == 0) {
    return out;
  }
  // full symmetric working copy from the lower triangle
  std::vector<double> w(m * m);
  for (Sz j = 0; j < m; ++j) {
    for (Sz i = j; i < m; ++i) {
      w[i + (j * m)] = a[i + (j * m)];
      w[j + (i * m)] = a[i + (j * m)];
    }
  }
  std::vector<double> q;
  if (want_vectors) {
    q.assign(m * m, 0.0);
    for (Sz i = 0; i < m; ++i) {
      q[i + (i * m)] = 1.0;
    }
  }
  // Householder tridiagonalisation: A <- H_k A H_k, Q <- Q H_k
  std::vector<double> v(m);
  std::vector<double> p(m);
  for (Sz k = 0; k + 2 < m; ++k) {
    const Sz len = m - k - 1;
    for (Sz i = 0; i < len; ++i) {
      v[i] = w[(k + 1 + i) + (k * m)];
    }
    const auto h = house(std::span {v}.first(len));
    if (h.beta == 0.0) {
      continue;
    }
    // p = beta A22 v, then w2 = p − (beta p^T v / 2) v
    double ptv = 0.0;
    for (Sz i = 0; i < len; ++i) {
      double s = 0.0;
      for (Sz j = 0; j < len; ++j) {
        s += w[(k + 1 + i) + ((k + 1 + j) * m)] * v[j];
      }
      p[i] = h.beta * s;
      ptv += p[i] * v[i];
    }
    const double kk = h.beta * ptv / 2.0;
    for (Sz i = 0; i < len; ++i) {
      p[i] -= kk * v[i];
    }
    for (Sz j = 0; j < len; ++j) {
      for (Sz i = 0; i < len; ++i) {
        w[(k + 1 + i) + ((k + 1 + j) * m)] -= (v[i] * p[j]) + (p[i] * v[j]);
      }
    }
    w[(k + 1) + (k * m)] = h.alpha;
    w[k + ((k + 1) * m)] = h.alpha;
    for (Sz i = 1; i < len; ++i) {
      w[(k + 1 + i) + (k * m)] = 0.0;
      w[k + ((k + 1 + i) * m)] = 0.0;
    }
    if (want_vectors) {
      for (Sz r = 0; r < m; ++r) {
        double s = 0.0;
        for (Sz i = 0; i < len; ++i) {
          s += q[r + ((k + 1 + i) * m)] * v[i];
        }
        s *= h.beta;
        for (Sz i = 0; i < len; ++i) {
          q[r + ((k + 1 + i) * m)] -= s * v[i];
        }
      }
    }
  }
  std::vector<double> d(m);
  std::vector<double> e(m, 0.0);
  for (Sz i = 0; i < m; ++i) {
    d[i] = w[i + (i * m)];
    if (i + 1 < m) {
      e[i] = w[(i + 1) + (i * m)];
    }
  }
  // implicit symmetric QR steps with the Wilkinson shift on the
  // unreduced blocks, deflating from the bottom
  Sz hi = m - 1;
  int steps = 0;
  const int max_steps = 30 * static_cast<int>(m);
  while (hi > 0) {
    if (std::abs(e[hi - 1]) <= k_eps * (std::abs(d[hi - 1]) + std::abs(d[hi])))
    {
      e[hi - 1] = 0.0;
      --hi;
      continue;
    }
    Sz lo = hi - 1;
    while (lo > 0
           && std::abs(e[lo - 1])
               > k_eps * (std::abs(d[lo - 1]) + std::abs(d[lo])))
    {
      --lo;
    }
    if (++steps > max_steps) {
      return std::unexpected(dense_error(
          Status::failed, "dense_sym_eig: QR iteration did not converge"));
    }
    const double dd = (d[hi - 1] - d[hi]) / 2.0;
    const double b = e[hi - 1];
    const double mu =
        d[hi] - (b * b / (dd + std::copysign(std::hypot(dd, b), dd)));
    double x = d[lo] - mu;
    double z = e[lo];
    for (Sz k = lo; k < hi; ++k) {
      const auto [c, s] = rot(x, z);
      if (k > lo) {
        e[k - 1] = (c * x) - (s * z);
      }
      const double ak = d[k];
      const double bk = e[k];
      const double ck = d[k + 1];
      d[k] = (ak * c * c) - (2.0 * bk * c * s) + (ck * s * s);
      d[k + 1] = (ak * s * s) + (2.0 * bk * c * s) + (ck * c * c);
      e[k] = ((ak - ck) * c * s) + (bk * ((c * c) - (s * s)));
      if (k + 1 < hi) {
        x = e[k];
        z = -s * e[k + 1];
        e[k + 1] *= c;
      }
      if (want_vectors) {
        for (Sz r = 0; r < m; ++r) {
          const double qk = q[r + (k * m)];
          const double qk1 = q[r + ((k + 1) * m)];
          q[r + (k * m)] = (c * qk) - (s * qk1);
          q[r + ((k + 1) * m)] = (s * qk) + (c * qk1);
        }
      }
    }
  }
  // ascending order
  std::vector<Sz> ord(m);
  std::ranges::iota(ord, Sz {0});
  std::ranges::sort(ord, [&](Sz i, Sz j) { return d[i] < d[j]; });
  out.values.resize(m);
  for (Sz i = 0; i < m; ++i) {
    out.values[i] = d[ord[i]];
  }
  if (want_vectors) {
    out.vectors.resize(m * m);
    for (Sz j = 0; j < m; ++j) {
      std::copy_n(q.begin() + static_cast<std::ptrdiff_t>(ord[j] * m),
                  m,
                  out.vectors.begin() + static_cast<std::ptrdiff_t>(j * m));
    }
  }
  out.iterations = steps;
  return out;
}

// ---------------------------------------------------------------------
// Symmetric: cyclic Jacobi (G&VL Alg. 8.5.2, 8.5.3)
// ---------------------------------------------------------------------

Expected<DenseSymEig> dense_sym_eig_jacobi(std::span<const double> a,
                                           Index n,
                                           bool want_vectors)
{
  if (auto ok = check_real(a, n); !ok) {
    return std::unexpected(ok.error());
  }
  const Sz m = static_cast<Sz>(n);
  std::vector<double> w(m * m);
  double fro = 0.0;
  for (Sz j = 0; j < m; ++j) {
    for (Sz i = j; i < m; ++i) {
      w[i + (j * m)] = a[i + (j * m)];
      w[j + (i * m)] = a[i + (j * m)];
      fro = std::hypot(fro, a[i + (j * m)]);
    }
  }
  std::vector<double> v;
  if (want_vectors) {
    v.assign(m * m, 0.0);
    for (Sz i = 0; i < m; ++i) {
      v[i + (i * m)] = 1.0;
    }
  }
  // a rotation is skipped when |a_pq| <= eps sqrt(|a_pp a_qq|) (the
  // relative test of Demmel & Veselić, SIAM J. Matrix Anal. Appl. 13
  // (1992) 1204-1245, doi:10.1137/0613074) or negligible against ‖A‖_F;
  // converged when a whole sweep skips every pair
  int sweeps = 0;
  for (; sweeps < 100; ++sweeps) {
    bool rotated = false;
    for (Sz pp = 0; pp + 1 < m; ++pp) {
      for (Sz qq = pp + 1; qq < m; ++qq) {
        const double apq = w[pp + (qq * m)];
        const double dd =
            std::sqrt(std::abs(w[pp + (pp * m)] * w[qq + (qq * m)]));
        if (std::abs(apq) <= k_eps * dd || std::abs(apq) <= k_eps * k_eps * fro)
        {
          continue;
        }
        rotated = true;
        // symmetric 2x2 Schur decomposition (G&VL Alg. 8.5.1)
        const double tau = (w[qq + (qq * m)] - w[pp + (pp * m)]) / (2.0 * apq);
        const double t = tau >= 0.0 ? 1.0 / (tau + std::hypot(1.0, tau))
                                    : -1.0 / (-tau + std::hypot(1.0, tau));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;
        // A <- J^T A J, J = rotation in (p, q)
        for (Sz k = 0; k < m; ++k) {
          const double akp = w[k + (pp * m)];
          const double akq = w[k + (qq * m)];
          w[k + (pp * m)] = (c * akp) - (s * akq);
          w[k + (qq * m)] = (s * akp) + (c * akq);
        }
        for (Sz k = 0; k < m; ++k) {
          const double apk = w[pp + (k * m)];
          const double aqk = w[qq + (k * m)];
          w[pp + (k * m)] = (c * apk) - (s * aqk);
          w[qq + (k * m)] = (s * apk) + (c * aqk);
        }
        if (want_vectors) {
          for (Sz k = 0; k < m; ++k) {
            const double vkp = v[k + (pp * m)];
            const double vkq = v[k + (qq * m)];
            v[k + (pp * m)] = (c * vkp) - (s * vkq);
            v[k + (qq * m)] = (s * vkp) + (c * vkq);
          }
        }
      }
    }
    if (!rotated) {
      break;
    }
  }
  if (sweeps == 100) {
    return std::unexpected(
        dense_error(Status::failed, "dense_sym_eig_jacobi: no convergence"));
  }
  std::vector<Sz> ord(m);
  std::ranges::iota(ord, Sz {0});
  std::ranges::sort(
      ord, [&](Sz i, Sz j) { return w[i + (i * m)] < w[j + (j * m)]; });
  DenseSymEig out;
  out.values.resize(m);
  for (Sz i = 0; i < m; ++i) {
    out.values[i] = w[ord[i] + (ord[i] * m)];
  }
  if (want_vectors) {
    out.vectors.resize(m * m);
    for (Sz j = 0; j < m; ++j) {
      std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(ord[j] * m),
                  m,
                  out.vectors.begin() + static_cast<std::ptrdiff_t>(j * m));
    }
  }
  out.iterations = sweeps;
  return out;
}

// ---------------------------------------------------------------------
// Non-symmetric: balancing, Hessenberg, Francis double shift
// ---------------------------------------------------------------------

namespace
{

/// Parlett–Reinsch balancing with powers of two (exact similarity):
/// for each i the factor f = 2^k nearest sqrt(r_i / c_i) (off-diagonal
/// row and column 1-norms), applied when it lowers c f + r / f by 5 %.
void balance_in_place(std::vector<double>& h, Sz m) noexcept
{
  for (int pass = 0; pass < 100; ++pass) {
    bool changed = false;
    for (Sz i = 0; i < m; ++i) {
      double c = 0.0;
      double r = 0.0;
      for (Sz j = 0; j < m; ++j) {
        if (j != i) {
          c += std::abs(h[j + (i * m)]);
          r += std::abs(h[i + (j * m)]);
        }
      }
      if (c == 0.0 || r == 0.0) {
        continue;
      }
      const double f = std::exp2(std::round(std::log2(std::sqrt(r / c))));
      if (f != 1.0 && ((c * f) + (r / f)) < 0.95 * (c + r)) {
        for (Sz j = 0; j < m; ++j) {
          h[i + (j * m)] /= f;
          h[j + (i * m)] *= f;
        }
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }
}

/// Householder reduction to upper Hessenberg form (G&VL Alg. 7.4.2),
/// eigenvalues only (no accumulation).
void hessenberg_in_place(std::vector<double>& h, Sz m)
{
  std::vector<double> v(m);
  for (Sz k = 0; k + 2 < m; ++k) {
    const Sz len = m - k - 1;
    for (Sz i = 0; i < len; ++i) {
      v[i] = h[(k + 1 + i) + (k * m)];
    }
    const auto hh = house(std::span {v}.first(len));
    if (hh.beta == 0.0) {
      continue;
    }
    // left: rows k+1.., columns k..
    for (Sz j = k; j < m; ++j) {
      double s = 0.0;
      for (Sz i = 0; i < len; ++i) {
        s += v[i] * h[(k + 1 + i) + (j * m)];
      }
      s *= hh.beta;
      for (Sz i = 0; i < len; ++i) {
        h[(k + 1 + i) + (j * m)] -= s * v[i];
      }
    }
    // right: all rows, columns k+1..
    for (Sz r = 0; r < m; ++r) {
      double s = 0.0;
      for (Sz i = 0; i < len; ++i) {
        s += h[r + ((k + 1 + i) * m)] * v[i];
      }
      s *= hh.beta;
      for (Sz i = 0; i < len; ++i) {
        h[r + ((k + 1 + i) * m)] -= s * v[i];
      }
    }
    h[(k + 1) + (k * m)] = hh.alpha;
    for (Sz i = 1; i < len; ++i) {
      h[(k + 1 + i) + (k * m)] = 0.0;
    }
  }
}

/// Apply the reflector (I − beta v v^T) of length len to rows
/// r0..r0+len-1, columns c0..c1 (left) of h.
void reflect_left(std::vector<double>& h,
                  Sz m,
                  std::span<const double> v,
                  double beta,
                  Sz r0,
                  Sz c0,
                  Sz c1) noexcept
{
  for (Sz j = c0; j <= c1; ++j) {
    double s = 0.0;
    for (Sz i = 0; i < v.size(); ++i) {
      s += v[i] * h[(r0 + i) + (j * m)];
    }
    s *= beta;
    for (Sz i = 0; i < v.size(); ++i) {
      h[(r0 + i) + (j * m)] -= s * v[i];
    }
  }
}

/// ... and to columns c0..c0+len-1, rows r0..r1 (right).
void reflect_right(std::vector<double>& h,
                   Sz m,
                   std::span<const double> v,
                   double beta,
                   Sz c0,
                   Sz r0,
                   Sz r1) noexcept
{
  for (Sz r = r0; r <= r1; ++r) {
    double s = 0.0;
    for (Sz i = 0; i < v.size(); ++i) {
      s += h[r + ((c0 + i) * m)] * v[i];
    }
    s *= beta;
    for (Sz i = 0; i < v.size(); ++i) {
      h[r + ((c0 + i) * m)] -= s * v[i];
    }
  }
}

/// One Francis double-shift step on the unreduced window lo..hi
/// (G&VL Alg. 7.5.1, eigenvalue-only: the reflectors touch the window).
/// `s`, `t`: trace and determinant of the shift pair.
void francis_step(
    std::vector<double>& h, Sz m, Sz lo, Sz hi, double s, double t)
{
  const auto H = [&](Sz i, Sz j) -> double& { return h[i + (j * m)]; };
  double x = (H(lo, lo) * H(lo, lo)) + (H(lo, lo + 1) * H(lo + 1, lo))
      - (s * H(lo, lo)) + t;
  double y = H(lo + 1, lo) * (H(lo, lo) + H(lo + 1, lo + 1) - s);
  double z = H(lo + 1, lo) * H(lo + 2, lo + 1);
  const Sz w = hi - lo + 1;
  std::array<double, 3> v {};
  for (Sz k = 0; k + 2 < w; ++k) {
    v = {x, y, z};
    const auto hh = house(v);
    if (hh.beta != 0.0) {
      const Sz q = lo + (k > 0 ? k - 1 : 0);
      reflect_left(h, m, v, hh.beta, lo + k, q, hi);
      const Sz r = lo + std::min(k + 3, w - 1);
      reflect_right(h, m, v, hh.beta, lo + k, lo, r);
    }
    x = H(lo + k + 1, lo + k);
    y = H(lo + k + 2, lo + k);
    if (k + 3 < w) {
      z = H(lo + k + 3, lo + k);
    }
  }
  std::array<double, 2> v2 {x, y};
  const auto hh = house(v2);
  if (hh.beta != 0.0) {
    reflect_left(h, m, v2, hh.beta, hi - 1, hi - 2, hi);
    reflect_right(h, m, v2, hh.beta, hi - 1, lo, hi);
  }
}

/// Eigenvalues of the real 2x2 block [a b; c d].
std::pair<Complex, Complex> eig2(double a, double b, double c, double d)
{
  const double p = (a - d) / 2.0;
  const double disc = (p * p) + (b * c);
  const double mid = (a + d) / 2.0;
  if (disc >= 0.0) {
    const double sq = std::sqrt(disc);
    const double l1 = mid + std::copysign(sq, p);
    const double det = (a * d) - (b * c);
    const double l2 = l1 != 0.0 ? det / l1 : mid - std::copysign(sq, p);
    return {Complex {l1, 0.0}, Complex {l2, 0.0}};
  }
  const double im = std::sqrt(-disc);
  return {Complex {mid, im}, Complex {mid, -im}};
}

}  // namespace

Expected<std::vector<Complex>> dense_eigvals(std::span<const double> a,
                                             Index n,
                                             bool balance)
{
  if (auto ok = check_real(a, n); !ok) {
    return std::unexpected(ok.error());
  }
  const Sz m = static_cast<Sz>(n);
  std::vector<Complex> out;
  out.reserve(m);
  if (m == 0) {
    return out;
  }
  std::vector<double> h(a.begin(), a.end());
  if (balance) {
    balance_in_place(h, m);
  }
  hessenberg_in_place(h, m);
  const auto H = [&](Sz i, Sz j) -> double& { return h[i + (j * m)]; };
  double norm = 0.0;
  for (const double v : h) {
    norm = std::max(norm, std::abs(v));
  }
  std::vector<Complex> eig(m);
  Sz hi = m - 1;
  int iter = 0;
  int total = 0;
  const int max_total = 40 * static_cast<int>(m);
  bool done = false;
  while (!done) {
    // the active window lo..hi: H(lo, lo-1) negligible
    Sz lo = hi;
    while (lo > 0) {
      double sc = std::abs(H(lo - 1, lo - 1)) + std::abs(H(lo, lo));
      if (sc == 0.0) {
        sc = norm;
      }
      if (std::abs(H(lo, lo - 1)) <= k_eps * sc) {
        H(lo, lo - 1) = 0.0;
        break;
      }
      --lo;
    }
    if (lo == hi) {
      eig[hi] = Complex {H(hi, hi), 0.0};
      iter = 0;
      if (hi == 0) {
        done = true;
      } else {
        --hi;
      }
      continue;
    }
    if (lo + 1 == hi) {
      const auto [l1, l2] =
          eig2(H(hi - 1, hi - 1), H(hi - 1, hi), H(hi, hi - 1), H(hi, hi));
      eig[hi - 1] = l1;
      eig[hi] = l2;
      iter = 0;
      if (hi < 2) {
        done = true;
      } else {
        hi -= 2;
      }
      continue;
    }
    if (++total > max_total) {
      return std::unexpected(dense_error(
          Status::failed, "dense_eigvals: Francis QR did not converge"));
    }
    ++iter;
    double s = H(hi - 1, hi - 1) + H(hi, hi);
    double t =
        (H(hi - 1, hi - 1) * H(hi, hi)) - (H(hi - 1, hi) * H(hi, hi - 1));
    if (iter % 11 == 10) {
      // ad hoc exceptional shift after stagnation (G&VL §7.5.6)
      const double ww = std::abs(H(hi, hi - 1)) + std::abs(H(hi - 1, hi - 2));
      s = 1.5 * ww;
      t = ww * ww;
    }
    francis_step(h, m, lo, hi, s, t);
  }
  // order: conjugate pairs with the positive imaginary part first
  for (Sz i = 0; i < m; ++i) {
    if (i + 1 < m && eig[i].imag() != 0.0 && eig[i + 1] == std::conj(eig[i])) {
      if (eig[i].imag() < 0.0) {
        std::swap(eig[i], eig[i + 1]);
      }
      ++i;
    }
  }
  return eig;
}

// ---------------------------------------------------------------------
// Complex dense LU, eigenvectors, conditioning
// ---------------------------------------------------------------------

void dense_complex_solve(std::span<Complex> a,
                         std::span<Complex> b,
                         Index n) noexcept
{
  const Sz m = static_cast<Sz>(n);
  double norm = 0.0;
  for (const auto& v : a) {
    norm = std::max(norm, std::abs(v));
  }
  const double floor = std::max(norm, 1.0) * k_eps;
  std::vector<Sz> piv(m);
  for (Sz k = 0; k < m; ++k) {
    Sz p = k;
    double best = std::abs(a[k + (k * m)]);
    for (Sz i = k + 1; i < m; ++i) {
      if (std::abs(a[i + (k * m)]) > best) {
        best = std::abs(a[i + (k * m)]);
        p = i;
      }
    }
    piv[k] = p;
    if (p != k) {
      for (Sz j = 0; j < m; ++j) {
        std::swap(a[k + (j * m)], a[p + (j * m)]);
      }
      std::swap(b[k], b[p]);
    }
    if (std::abs(a[k + (k * m)]) < floor) {
      a[k + (k * m)] = Complex {floor, 0.0};
    }
    const Complex d = a[k + (k * m)];
    for (Sz i = k + 1; i < m; ++i) {
      a[i + (k * m)] /= d;
    }
    for (Sz j = k + 1; j < m; ++j) {
      const Complex akj = a[k + (j * m)];
      if (akj == Complex {}) {
        continue;
      }
      for (Sz i = k + 1; i < m; ++i) {
        a[i + (j * m)] -= a[i + (k * m)] * akj;
      }
    }
  }
  for (Sz k = 0; k < m; ++k) {
    for (Sz i = k + 1; i < m; ++i) {
      b[i] -= a[i + (k * m)] * b[k];
    }
  }
  for (Sz k = m; k-- > 0;) {
    b[k] /= a[k + (k * m)];
    for (Sz i = 0; i < k; ++i) {
      b[i] -= a[i + (k * m)] * b[k];
    }
  }
}

Expected<std::vector<Complex>> dense_eigvec(std::span<const double> a,
                                            Index n,
                                            Complex lambda,
                                            bool left)
{
  if (auto ok = check_real(a, n); !ok) {
    return std::unexpected(ok.error());
  }
  const Sz m = static_cast<Sz>(n);
  std::vector<Complex> x(m);
  for (Sz i = 0; i < m; ++i) {
    // a fixed, non-symmetric start (never orthogonal to the target in
    // practice)
    x[i] = Complex {1.0 + (0.37 * static_cast<double>(i % 7)),
                    0.11 * static_cast<double>(i % 5)};
  }
  // one solve from a generic vector (Wilkinson's "one step usually
  // suffices"): with λ an eigenvalue to working precision, A − λI is
  // singular to working precision and its inverse amplifies the
  // eigenvector component by ~1/eps.  Iterating from the previous
  // iterate is avoided on purpose: for a nearly defective λ (κ large) the
  // eigenvector is almost orthogonal to the amplified direction of the
  // other side, and repeated steps then converge slowly to the wrong
  // vector.
  std::vector<Complex> b(m * m);
  for (Sz j = 0; j < m; ++j) {
    for (Sz i = 0; i < m; ++i) {
      // left: (A − λI)^H y = x, i.e. A^T − conj(λ) I
      b[i + (j * m)] =
          left ? Complex {a[j + (i * m)], 0.0} : Complex {a[i + (j * m)], 0.0};
    }
    b[j + (j * m)] -= left ? std::conj(lambda) : lambda;
  }
  dense_complex_solve(b, x, n);
  double nrm = 0.0;
  for (const auto& v : x) {
    nrm = std::hypot(nrm, std::abs(v));
  }
  if (!(nrm > 0.0) || !std::isfinite(nrm)) {
    return std::unexpected(
        dense_error(Status::failed, "dense_eigvec: inverse iteration"));
  }
  for (auto& v : x) {
    v /= nrm;
  }
  return x;
}

Expected<double> dense_eig_condition(std::span<const double> a,
                                     Index n,
                                     Complex lambda)
{
  auto x = dense_eigvec(a, n, lambda, /*left=*/false);
  if (!x) {
    return std::unexpected(x.error());
  }
  auto y = dense_eigvec(a, n, lambda, /*left=*/true);
  if (!y) {
    return std::unexpected(y.error());
  }
  Complex yx {};
  for (Sz i = 0; i < x->size(); ++i) {
    yx += std::conj((*y)[i]) * (*x)[i];
  }
  const double d = std::abs(yx);
  return d > 0.0 ? 1.0 / d : std::numeric_limits<double>::infinity();
}

Expected<double> dense_sigma_min_shifted(std::span<const double> a,
                                         Index n,
                                         Complex lambda)
{
  if (auto ok = check_real(a, n); !ok) {
    return std::unexpected(ok.error());
  }
  // B = A − λI as the real 2n x 2n form R = [Br −Bi; Bi Br]; the
  // symmetric 4n x 4n [0 R; R^T 0] has the eigenvalues ±σ_i(R), and the
  // singular values of R are those of B, each twice.
  const Sz m = static_cast<Sz>(n);
  const Sz r = 2 * m;
  const Sz s = 2 * r;
  std::vector<double> rr(r * r, 0.0);
  for (Sz j = 0; j < m; ++j) {
    for (Sz i = 0; i < m; ++i) {
      double br = a[i + (j * m)];
      double bi = 0.0;
      if (i == j) {
        br -= lambda.real();
        bi = -lambda.imag();
      }
      rr[i + (j * r)] = br;
      rr[(m + i) + ((m + j) * r)] = br;
      rr[i + ((m + j) * r)] = -bi;
      rr[(m + i) + (j * r)] = bi;
    }
  }
  std::vector<double> big(s * s, 0.0);
  for (Sz j = 0; j < r; ++j) {
    for (Sz i = 0; i < r; ++i) {
      big[(r + j) + (i * s)] = rr[i + (j * r)];  // lower block = R^T
      big[i + ((r + j) * s)] = rr[i + (j * r)];
    }
  }
  auto e = dense_sym_eig(big, static_cast<Index>(s), /*want_vectors=*/false);
  if (!e) {
    return std::unexpected(e.error());
  }
  double smin = std::numeric_limits<double>::infinity();
  for (const double v : e->values) {
    smin = std::min(smin, std::abs(v));
  }
  return smin;
}

// ---------------------------------------------------------------------
// Complex Schur form (Krylov–Schur kernels)
// ---------------------------------------------------------------------

namespace
{

/// Unitary R = [c s; −conj(s) c] (c real) with R [x; y] = [r'; 0].
struct CRot
{
  double c {1.0};
  Complex s {};
};

CRot crot(Complex x, Complex y) noexcept
{
  const double ax = std::abs(x);
  const double ay = std::abs(y);
  if (ay == 0.0) {
    return {};
  }
  if (ax == 0.0) {
    return {.c = 0.0, .s = Complex {1.0, 0.0} * std::conj(y) / ay};
  }
  const double r = std::hypot(ax, ay);
  return {.c = ax / r, .s = (x / ax) * std::conj(y) / r};
}

/// rows k, k+1 of t (columns c0..n-1) <- R rows
void crot_rows(std::span<Complex> t, Sz m, Sz k, Sz c0, const CRot& g)
{
  for (Sz j = c0; j < m; ++j) {
    const Complex a = t[k + (j * m)];
    const Complex b = t[(k + 1) + (j * m)];
    t[k + (j * m)] = (g.c * a) + (g.s * b);
    t[(k + 1) + (j * m)] = (-std::conj(g.s) * a) + (g.c * b);
  }
}

/// columns k, k+1 of t (rows 0..r1) <- columns R^H
void crot_cols(std::span<Complex> t, Sz m, Sz k, Sz r1, const CRot& g)
{
  for (Sz i = 0; i <= r1; ++i) {
    const Complex a = t[i + (k * m)];
    const Complex b = t[i + ((k + 1) * m)];
    t[i + (k * m)] = (g.c * a) + (std::conj(g.s) * b);
    t[i + ((k + 1) * m)] = (-g.s * a) + (g.c * b);
  }
}

}  // namespace

Expected<> complex_schur(std::span<Complex> t, std::vector<Complex>& z, Index n)
{
  const Sz m = static_cast<Sz>(n);
  if (n < 0 || t.size() != m * m) {
    return std::unexpected(
        dense_error(Status::invalid, "complex_schur: size mismatch"));
  }
  z.assign(m * m, Complex {});
  for (Sz i = 0; i < m; ++i) {
    z[i + (i * m)] = 1.0;
  }
  if (m <= 1) {
    return {};
  }
  for (const auto& v : t) {
    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
      return std::unexpected(
          dense_error(Status::invalid_value, "complex_schur: NaN / Inf"));
    }
  }
  // complex Householder reduction to Hessenberg form: (I − β v v^H) x =
  // α e1 with α = −e^{i arg x0} ‖x‖
  std::vector<Complex> v(m);
  for (Sz k = 0; k + 2 < m; ++k) {
    const Sz len = m - k - 1;
    double nrm = 0.0;
    for (Sz i = 0; i < len; ++i) {
      v[i] = t[(k + 1 + i) + (k * m)];
      nrm = std::hypot(nrm, std::abs(v[i]));
    }
    if (nrm == 0.0) {
      continue;
    }
    const double a0 = std::abs(v[0]);
    const Complex phase = a0 > 0.0 ? v[0] / a0 : Complex {1.0, 0.0};
    const Complex alpha = -phase * nrm;
    v[0] -= alpha;
    double vhv = 0.0;
    for (Sz i = 0; i < len; ++i) {
      vhv += std::norm(v[i]);
    }
    const double beta = 2.0 / vhv;
    for (Sz j = k; j < m; ++j) {
      Complex s {};
      for (Sz i = 0; i < len; ++i) {
        s += std::conj(v[i]) * t[(k + 1 + i) + (j * m)];
      }
      s *= beta;
      for (Sz i = 0; i < len; ++i) {
        t[(k + 1 + i) + (j * m)] -= s * v[i];
      }
    }
    for (Sz r = 0; r < m; ++r) {
      Complex s {};
      for (Sz i = 0; i < len; ++i) {
        s += t[r + ((k + 1 + i) * m)] * v[i];
      }
      s *= beta;
      for (Sz i = 0; i < len; ++i) {
        t[r + ((k + 1 + i) * m)] -= s * std::conj(v[i]);
      }
      Complex sz {};
      for (Sz i = 0; i < len; ++i) {
        sz += z[r + ((k + 1 + i) * m)] * v[i];
      }
      sz *= beta;
      for (Sz i = 0; i < len; ++i) {
        z[r + ((k + 1 + i) * m)] -= sz * std::conj(v[i]);
      }
    }
    t[(k + 1) + (k * m)] = alpha;
    for (Sz i = 1; i < len; ++i) {
      t[(k + 1 + i) + (k * m)] = Complex {};
    }
  }
  double norm = 0.0;
  for (const auto& x : t) {
    norm = std::max(norm, std::abs(x));
  }
  const auto T = [&](Sz i, Sz j) -> Complex& { return t[i + (j * m)]; };
  // single-shift QR with Wilkinson shifts, bulge chased by Givens
  // rotations; the full T and Z are updated (Schur form wanted)
  Sz hi = m - 1;
  int iter = 0;
  int total = 0;
  const int max_total = 60 * static_cast<int>(m);
  while (hi > 0) {
    Sz lo = hi;
    while (lo > 0) {
      double sc = std::abs(T(lo - 1, lo - 1)) + std::abs(T(lo, lo));
      if (sc == 0.0) {
        sc = norm;
      }
      if (std::abs(T(lo, lo - 1)) <= k_eps * sc) {
        T(lo, lo - 1) = Complex {};
        break;
      }
      --lo;
    }
    if (lo == hi) {
      --hi;
      iter = 0;
      continue;
    }
    if (++total > max_total) {
      return std::unexpected(dense_error(
          Status::failed, "complex_schur: QR iteration did not converge"));
    }
    ++iter;
    // Wilkinson shift: eigenvalue of the trailing 2x2 nearer T(hi, hi)
    const Complex a = T(hi - 1, hi - 1);
    const Complex b = T(hi - 1, hi);
    const Complex c = T(hi, hi - 1);
    const Complex d = T(hi, hi);
    const Complex p = (a - d) / 2.0;
    const Complex sq = std::sqrt((p * p) + (b * c));
    Complex mu =
        d - ((b * c) / (p + (std::abs(p + sq) >= std::abs(p - sq) ? sq : -sq)));
    if (!std::isfinite(mu.real()) || !std::isfinite(mu.imag())) {
      mu = d;
    }
    if (iter % 11 == 10) {
      // exceptional shift after stagnation
      mu = d + Complex {0.75 * std::abs(c), 0.0};
    }
    CRot g = crot(T(lo, lo) - mu, T(lo + 1, lo));
    for (Sz k = lo; k < hi; ++k) {
      if (k > lo) {
        g = crot(T(k, k - 1), T(k + 1, k - 1));
      }
      crot_rows(t, m, k, k > lo ? k - 1 : lo, g);
      crot_cols(t, m, k, std::min(k + 2, hi), g);
      crot_cols(z, m, k, m - 1, g);
      if (k > lo) {
        T(k + 1, k - 1) = Complex {};
      }
    }
  }
  // clean the strictly lower part (exact zeros below the diagonal)
  for (Sz j = 0; j < m; ++j) {
    for (Sz i = j + 1; i < m; ++i) {
      T(i, j) = Complex {};
    }
  }
  return {};
}

void schur_swap(std::span<Complex> t, std::span<Complex> z, Index n, Index k)
{
  const Sz m = static_cast<Sz>(n);
  const Sz kk = static_cast<Sz>(k);
  const Complex t11 = t[kk + (kk * m)];
  const Complex t12 = t[kk + ((kk + 1) * m)];
  const Complex t22 = t[(kk + 1) + ((kk + 1) * m)];
  // the eigenvector of t22 in the 2x2 block is (t12, t22 − t11): make it
  // the first column of the unitary Q = [q1 −conj(q2); q2 conj(q1)]
  Complex q1 = t12;
  Complex q2 = t22 - t11;
  const double r = std::hypot(std::abs(q1), std::abs(q2));
  if (r == 0.0) {
    return;  // equal eigenvalues, nothing to reorder
  }
  q1 /= r;
  q2 /= r;
  // T <- Q^H T Q, Z <- Z Q
  for (Sz j = kk; j < m; ++j) {
    const Complex a = t[kk + (j * m)];
    const Complex b = t[(kk + 1) + (j * m)];
    t[kk + (j * m)] = (std::conj(q1) * a) + (std::conj(q2) * b);
    t[(kk + 1) + (j * m)] = (-q2 * a) + (q1 * b);
  }
  for (Sz i = 0; i <= kk + 1; ++i) {
    const Complex a = t[i + (kk * m)];
    const Complex b = t[i + ((kk + 1) * m)];
    t[i + (kk * m)] = (a * q1) + (b * q2);
    t[i + ((kk + 1) * m)] = (-a * std::conj(q2)) + (b * std::conj(q1));
  }
  for (Sz i = 0; i < m; ++i) {
    const Complex a = z[i + (kk * m)];
    const Complex b = z[i + ((kk + 1) * m)];
    z[i + (kk * m)] = (a * q1) + (b * q2);
    z[i + ((kk + 1) * m)] = (-a * std::conj(q2)) + (b * std::conj(q1));
  }
  t[(kk + 1) + (kk * m)] = Complex {};
  // the swapped diagonal exactly (rounding otherwise perturbs it)
  t[kk + (kk * m)] = t22;
  t[(kk + 1) + ((kk + 1) * m)] = t11;
}

std::vector<Complex> triangular_eigvec(std::span<const Complex> t,
                                       Index n,
                                       Index k)
{
  const Sz m = static_cast<Sz>(n);
  const Sz kk = static_cast<Sz>(k);
  double norm = 0.0;
  for (const auto& v : t) {
    norm = std::max(norm, std::abs(v));
  }
  const double floor = std::max(norm, 1e-300) * k_eps;
  std::vector<Complex> y(m, Complex {});
  y[kk] = 1.0;
  const Complex lam = t[kk + (kk * m)];
  for (Sz i = kk; i-- > 0;) {
    Complex s {};
    for (Sz j = i + 1; j <= kk; ++j) {
      s += t[i + (j * m)] * y[j];
    }
    Complex den = t[i + (i * m)] - lam;
    if (std::abs(den) < floor) {
      den = Complex {floor, 0.0};
    }
    y[i] = -s / den;
  }
  return y;
}

}  // namespace gtlu
