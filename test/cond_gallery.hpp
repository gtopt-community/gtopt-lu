// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cond_gallery.hpp
 * @brief     Test matrices with known condition numbers and dense
 *            long-double references, for the condition estimators
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Shared by the doctest suite (test_condition.cpp) and the estimator
 * bench (bench/cond_bench.cpp).  Header-only, test code: dense O(n^3)
 * references in long double (the exact κ1 / κ∞ / Skeel / mixed numbers
 * from the inverse formed column by column; κ2 by one-sided Jacobi SVD,
 * Hestenes 1958), and the families:
 *
 * - Hilbert (closed-form inverse: Choi, "Tricks or treats with the
 *   Hilbert matrix", Amer. Math. Monthly 90, 1983), Pascal (P = L L^T,
 *   L^-1 the signed binomials), the 1-D Laplacian tridiag(-1, 2, -1)
 *   (κ2 = cot²(π / (2 (n + 1)))), Vandermonde, Kahan's triangular
 *   matrix (Kahan 1966), the Cline–Rew counterexamples (Cline & Rew,
 *   "A set of counter-examples to three condition number estimators",
 *   SIAM J. Sci. Stat. Comput. 4, 1983) and the matrix A^-1 = I + θ P,
 *   P the orthogonal projector off span(e, e_1, b) with b Higham's extra
 *   vector (Higham 1988, §4; the "condex" family of Higham's test matrix
 *   toolbox), built here as the inverse plus a rank-one term so that it
 *   misleads the estimate of ‖A^-1‖1 in floating point too (`hager_fool`);
 * - prescribed spectra A = U Σ V^T with U, V products of random
 *   Householder reflectors (exact κ2 = σ_1 / σ_n, A^-1 = V Σ^-1 U^T
 *   formed in long double).
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu::gallery
{

using Real = long double;

/// A dense n x n matrix, row-major.
struct Dense
{
  int n {0};
  std::vector<double> a {};

  explicit Dense(int order = 0)
      : n(order)
      , a(static_cast<std::size_t>(order) * static_cast<std::size_t>(order),
          0.0)
  {
  }
  [[nodiscard]] double& operator()(int i, int j)
  {
    return a[(static_cast<std::size_t>(i) * static_cast<std::size_t>(n))
             + static_cast<std::size_t>(j)];
  }
  [[nodiscard]] double operator()(int i, int j) const
  {
    return a[(static_cast<std::size_t>(i) * static_cast<std::size_t>(n))
             + static_cast<std::size_t>(j)];
  }
};

/// The CSC pattern of the nonzeros (and the whole diagonal) of a dense
/// matrix, with its values.
struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

[[nodiscard]] inline Csc to_csc(const Dense& d)
{
  Csc m;
  m.pattern.n = d.n;
  m.pattern.col_ptr.push_back(0);
  for (int j = 0; j < d.n; ++j) {
    for (int i = 0; i < d.n; ++i) {
      if (d(i, j) != 0.0 || i == j) {
        m.pattern.row_idx.push_back(i);
        m.values.push_back(d(i, j));
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

[[nodiscard]] inline Dense from_csc(const Pattern& p, std::span<const double> v)
{
  Dense d(p.n);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      d(p.row_idx[q], j) += v[static_cast<std::size_t>(q)];
    }
  }
  return d;
}

/// The inverse in long double by Gauss–Jordan with partial pivoting,
/// formed column by column of the identity; nullopt when singular.
[[nodiscard]] inline std::optional<std::vector<Real>> inverse(const Dense& d)
{
  const auto n = static_cast<std::size_t>(d.n);
  std::vector<Real> a(n * n);
  std::vector<Real> inv(n * n, 0.0L);
  for (std::size_t i = 0; i < n * n; ++i) {
    a[i] = d.a[i];
  }
  for (std::size_t i = 0; i < n; ++i) {
    inv[(i * n) + i] = 1.0L;
  }
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i) {
      if (std::abs(a[(i * n) + k]) > std::abs(a[(p * n) + k])) {
        p = i;
      }
    }
    if (a[(p * n) + k] == 0.0L) {
      return std::nullopt;
    }
    if (p != k) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(a[(p * n) + j], a[(k * n) + j]);
        std::swap(inv[(p * n) + j], inv[(k * n) + j]);
      }
    }
    const Real piv = a[(k * n) + k];
    for (std::size_t j = 0; j < n; ++j) {
      a[(k * n) + j] /= piv;
      inv[(k * n) + j] /= piv;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (i == k) {
        continue;
      }
      const Real f = a[(i * n) + k];
      if (f == 0.0L) {
        continue;
      }
      for (std::size_t j = 0; j < n; ++j) {
        a[(i * n) + j] -= f * a[(k * n) + j];
        inv[(i * n) + j] -= f * inv[(k * n) + j];
      }
    }
  }
  return inv;
}

/// The exact (long double) condition numbers of one matrix.
struct Reference
{
  double kappa1 {-1.0};
  double kappa_inf {-1.0};
  double skeel {-1.0};  ///< ‖ |A^-1| |A| ‖∞
  double kappa2 {-1.0};  ///< -1 unless computed
};

[[nodiscard]] inline Reference reference_from_inverse(
    const Dense& d, const std::vector<Real>& inv)
{
  const auto n = static_cast<std::size_t>(d.n);
  Real a1 = 0;
  Real ai = 0;
  Real i1 = 0;
  Real ii = 0;
  for (std::size_t j = 0; j < n; ++j) {
    Real ca = 0;
    Real ci = 0;
    Real ra = 0;
    Real ri = 0;
    for (std::size_t i = 0; i < n; ++i) {
      ca += std::abs(static_cast<Real>(d.a[(i * n) + j]));
      ci += std::abs(inv[(i * n) + j]);
      ra += std::abs(static_cast<Real>(d.a[(j * n) + i]));
      ri += std::abs(inv[(j * n) + i]);
    }
    a1 = std::max(a1, ca);
    i1 = std::max(i1, ci);
    ai = std::max(ai, ra);
    ii = std::max(ii, ri);
  }
  // Skeel: ‖ |A^-1| (|A| e) ‖∞
  std::vector<Real> g(n, 0.0L);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      g[i] += std::abs(static_cast<Real>(d.a[(i * n) + j]));
    }
  }
  Real sk = 0;
  for (std::size_t i = 0; i < n; ++i) {
    Real s = 0;
    for (std::size_t j = 0; j < n; ++j) {
      s += std::abs(inv[(i * n) + j]) * g[j];
    }
    sk = std::max(sk, s);
  }
  return Reference {
      .kappa1 = static_cast<double>(a1 * i1),
      .kappa_inf = static_cast<double>(ai * ii),
      .skeel = static_cast<double>(sk),
  };
}

[[nodiscard]] inline std::optional<Reference> reference(const Dense& d)
{
  auto inv = inverse(d);
  if (!inv) {
    return std::nullopt;
  }
  return reference_from_inverse(d, *inv);
}

/// ‖ |A^-1| g ‖∞ (exact, from the inverse), and the componentwise
/// ‖ (|A^-1| g) / |x| ‖∞ (zero x_i skipped).
[[nodiscard]] inline std::pair<double, double> abs_inverse_norms(
    const std::vector<Real>& inv,
    int order,
    std::span<const double> g,
    std::span<const double> x)
{
  const auto n = static_cast<std::size_t>(order);
  Real mixed = 0;
  Real comp = 0;
  for (std::size_t i = 0; i < n; ++i) {
    Real s = 0;
    for (std::size_t j = 0; j < n; ++j) {
      s += std::abs(inv[(i * n) + j]) * static_cast<Real>(g[j]);
    }
    mixed = std::max(mixed, s);
    if (x[i] != 0.0) {
      comp = std::max(comp, s / std::abs(static_cast<Real>(x[i])));
    }
  }
  return {static_cast<double>(mixed), static_cast<double>(comp)};
}

/// The singular values of a dense matrix (descending) by one-sided
/// Jacobi (Hestenes) in long double: high relative accuracy, O(n^3)
/// per sweep; for the references of the tests (n <= a few hundred).
[[nodiscard]] inline std::vector<Real> singular_values(const Dense& d)
{
  const auto n = static_cast<std::size_t>(d.n);
  // columns of A as contiguous vectors
  std::vector<Real> c(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      c[(j * n) + i] = d.a[(i * n) + j];
    }
  }
  const Real tol = 1e-18L;
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool rotated = false;
    for (std::size_t p = 0; p + 1 < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        Real alpha = 0;
        Real beta = 0;
        Real gamma = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const Real x = c[(p * n) + i];
          const Real y = c[(q * n) + i];
          alpha += x * x;
          beta += y * y;
          gamma += x * y;
        }
        if (gamma == 0 || std::abs(gamma) <= tol * std::sqrt(alpha * beta)) {
          continue;
        }
        rotated = true;
        const Real zeta = (beta - alpha) / (2 * gamma);
        const Real t = (zeta >= 0 ? 1 : -1)
            / (std::abs(zeta) + std::sqrt(1 + (zeta * zeta)));
        const Real cs = 1 / std::sqrt(1 + (t * t));
        const Real sn = cs * t;
        for (std::size_t i = 0; i < n; ++i) {
          const Real x = c[(p * n) + i];
          const Real y = c[(q * n) + i];
          c[(p * n) + i] = (cs * x) - (sn * y);
          c[(q * n) + i] = (sn * x) + (cs * y);
        }
      }
    }
    if (!rotated) {
      break;
    }
  }
  std::vector<Real> s(n);
  for (std::size_t j = 0; j < n; ++j) {
    Real t = 0;
    for (std::size_t i = 0; i < n; ++i) {
      t += c[(j * n) + i] * c[(j * n) + i];
    }
    s[j] = std::sqrt(t);
  }
  std::ranges::sort(s, std::greater {});
  return s;
}

[[nodiscard]] inline double kappa2(const Dense& d)
{
  const auto s = singular_values(d);
  if (s.empty() || s.back() == 0) {
    return std::numeric_limits<double>::infinity();
  }
  return static_cast<double>(s.front() / s.back());
}

// ---------------------------------------------------------------- RNG

/// splitmix64, uniform in [-1, 1).
class Rng
{
public:
  explicit Rng(std::uint64_t seed)
      : m_s_(seed)
  {
  }
  [[nodiscard]] double uniform()
  {
    m_s_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = m_s_;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return (static_cast<double>(z >> 11U) * 0x1p-52) - 1.0;
  }

private:
  std::uint64_t m_s_;
};

// ---------------------------------------------------------- families

[[nodiscard]] inline Dense hilbert(int n)
{
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      d(i, j) = 1.0 / static_cast<double>(i + j + 1);
    }
  }
  return d;
}

/// C(n, k) in long double (exact below 2^64).
[[nodiscard]] inline Real binom(int n, int k)
{
  if (k < 0 || k > n) {
    return 0;
  }
  Real r = 1;
  for (int i = 1; i <= k; ++i) {
    r = r * static_cast<Real>(n - k + i) / static_cast<Real>(i);
  }
  return std::round(r);
}

/// The exact inverse of the n x n Hilbert matrix (integers), row-major:
/// (H^-1)_ij = (-1)^(i+j) (i + j − 1) C(n+i−1, n−j) C(n+j−1, n−i)
/// C(i+j−2, i−1)², i, j from 1.
[[nodiscard]] inline std::vector<Real> hilbert_inverse(int n)
{
  std::vector<Real> inv(static_cast<std::size_t>(n)
                        * static_cast<std::size_t>(n));
  for (int i = 1; i <= n; ++i) {
    for (int j = 1; j <= n; ++j) {
      const Real s = ((i + j) % 2 == 0) ? 1 : -1;
      const Real b = binom(i + j - 2, i - 1);
      inv[(static_cast<std::size_t>(i - 1) * static_cast<std::size_t>(n))
          + static_cast<std::size_t>(j - 1)] = s * static_cast<Real>(i + j - 1)
          * binom(n + i - 1, n - j) * binom(n + j - 1, n - i) * b * b;
    }
  }
  return inv;
}

/// Symmetric Pascal matrix P_ij = C(i + j, i), i, j from 0.
[[nodiscard]] inline Dense pascal(int n)
{
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      d(i, j) = static_cast<double>(binom(i + j, i));
    }
  }
  return d;
}

/// P^-1 = L^-T L^-1, L^-1_ij = (-1)^(i−j) C(i, j): exact integers.
[[nodiscard]] inline std::vector<Real> pascal_inverse(int n)
{
  const auto nn = static_cast<std::size_t>(n);
  std::vector<Real> linv(nn * nn, 0.0L);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      linv[(static_cast<std::size_t>(i) * nn) + static_cast<std::size_t>(j)] =
          (((i - j) % 2 == 0) ? 1 : -1) * binom(i, j);
    }
  }
  std::vector<Real> inv(nn * nn, 0.0L);
  for (std::size_t i = 0; i < nn; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      Real s = 0;
      for (std::size_t k = 0; k < nn; ++k) {
        s += linv[(k * nn) + i] * linv[(k * nn) + j];
      }
      inv[(i * nn) + j] = s;
    }
  }
  return inv;
}

/// tridiag(-1, 2, -1): κ2 = cot²(π / (2 (n + 1))) exactly.
[[nodiscard]] inline Dense laplacian(int n)
{
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    d(i, i) = 2.0;
    if (i > 0) {
      d(i, i - 1) = -1.0;
    }
    if (i + 1 < n) {
      d(i, i + 1) = -1.0;
    }
  }
  return d;
}

[[nodiscard]] inline double laplacian_kappa2(int n)
{
  const double t = std::tan(std::numbers::pi / (2.0 * (n + 1)));
  return 1.0 / (t * t);
}

/// Vandermonde V_ij = x_i^j at n equispaced points in [0, 1] (or
/// Chebyshev points in [-1, 1] with `chebyshev`).
[[nodiscard]] inline Dense vandermonde(int n, bool chebyshev)
{
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    double x = 0.0;
    if (chebyshev) {
      x = std::cos(std::numbers::pi * ((2.0 * i) + 1.0) / (2.0 * n));
    } else if (n > 1) {
      x = static_cast<double>(i) / (n - 1);
    }
    double p = 1.0;
    for (int j = 0; j < n; ++j) {
      d(i, j) = p;
      p *= x;
    }
  }
  return d;
}

/// Kahan's matrix: diag(1, s, s², ...) (I − c · strict upper ones),
/// s = sin θ, c = cos θ (Kahan 1966; the gallery default θ = 1.2).
/// Upper triangular, κ grows like (1 + c)^(n − 1) / s^(n − 1).
[[nodiscard]] inline Dense kahan(int n, double theta)
{
  Dense d(n);
  const double s = std::sin(theta);
  const double c = std::cos(theta);
  double sk = 1.0;
  for (int i = 0; i < n; ++i) {
    d(i, i) = sk;
    for (int j = i + 1; j < n; ++j) {
      d(i, j) = -c * sk;
    }
    sk *= s;
  }
  return d;
}

/// Cline & Rew 1983, examples B (4 x 4) and C (3 x 3), θ large.
[[nodiscard]] inline Dense cline_rew_b(double theta)
{
  Dense d(4);
  const std::array<std::array<double, 4>, 4> rows {{
      {1.0, -1.0, -2.0 * theta, 0.0},
      {0.0, 1.0, theta, -theta},
      {0.0, 1.0, 1.0 + theta, -(theta + 1.0)},
      {0.0, 0.0, 0.0, theta},
  }};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      d(i, j) =
          rows.at(static_cast<std::size_t>(i)).at(static_cast<std::size_t>(j));
    }
  }
  return d;
}

[[nodiscard]] inline Dense cline_rew_c(double theta)
{
  Dense d(3);
  d(0, 0) = 1.0;
  d(0, 1) = 1.0 - (2.0 / (theta * theta));
  d(0, 2) = -2.0;
  d(1, 1) = 1.0 / theta;
  d(1, 2) = -1.0 / theta;
  d(2, 2) = 1.0;
  return d;
}

/// Cline & Rew example D: the transpose of triw(n, -1) (unit upper
/// triangular with -1 above the diagonal), its last diagonal entry -1.
[[nodiscard]] inline Dense cline_rew_d(int n)
{
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    d(i, i) = 1.0;
    for (int j = 0; j < i; ++j) {
      d(i, j) = -1.0;
    }
  }
  d(n - 1, n - 1) = -1.0;
  return d;
}

/// A matrix built to mislead the Hager–Higham estimate of ‖A^-1‖1, in
/// the spirit of Higham 1988 §4 (the "condex" family of Higham's test
/// matrix toolbox): A^-1 = M = I + θ P + γ e e_1^T, P the orthogonal
/// projector onto the complement of S = span(e, e_1, b), b_i = (-1)^i
/// (1 + i / (n − 1)) Higham's extra vector.  The ascent starts at e / n
/// (M e = (1 + γ) e, signs e), its gradient M^T e = e + γ n e_1 points
/// at e_1, M e_1 = e_1 + γ e repeats the signs e: it stops at
/// ‖M‖1 ~ 1 + n γ, and M b = b + γ e gives less, while ‖M‖1 >~ θ ‖P‖1.
/// Every choice has an O(1) margin (no zero component, no tie), so the
/// rounding of the computed solves cannot break it (the plain
/// I + θ P version is fooled only in exact arithmetic).  A = M^-1 is
/// formed in long double.
[[nodiscard]] inline Dense hager_fool(int n, double theta, double gam = 1.0)
{
  const auto nn = static_cast<std::size_t>(n);
  // orthonormal basis of span(e, e_1, b) by modified Gram–Schmidt
  std::vector<std::vector<Real>> q;
  std::vector<std::vector<Real>> raw(3, std::vector<Real>(nn, 0.0L));
  for (std::size_t i = 0; i < nn; ++i) {
    raw[0][i] = 1;
    raw[2][i] = ((i % 2 == 0) ? 1 : -1)
        * (1 + (static_cast<Real>(i) / static_cast<Real>(n - 1)));
  }
  raw[1][0] = 1;
  for (auto v : raw) {
    for (const auto& u : q) {
      Real d = 0;
      for (std::size_t i = 0; i < nn; ++i) {
        d += u[i] * v[i];
      }
      for (std::size_t i = 0; i < nn; ++i) {
        v[i] -= d * u[i];
      }
    }
    Real nrm = 0;
    for (const Real x : v) {
      nrm += x * x;
    }
    nrm = std::sqrt(nrm);
    for (Real& x : v) {
      x /= nrm;
    }
    q.push_back(std::move(v));
  }
  // M = I + θ P + γ e e_1^T, then A = M^-1 (long-double Gauss–Jordan)
  Dense m(n);
  std::vector<Real> mm(nn * nn, 0.0L);
  for (std::size_t i = 0; i < nn; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      Real qq = 0;
      for (const auto& u : q) {
        qq += u[i] * u[j];
      }
      const Real p = (i == j ? 1 : 0) - qq;  // P = I − Q Q^T
      mm[(i * nn) + j] = (i == j ? 1 : 0) + (static_cast<Real>(theta) * p)
          + (j == 0 ? static_cast<Real>(gam) : 0);
    }
  }
  // invert mm in long double (the inverse() helper takes doubles)
  std::vector<Real> inv(nn * nn, 0.0L);
  for (std::size_t i = 0; i < nn; ++i) {
    inv[(i * nn) + i] = 1;
  }
  for (std::size_t k = 0; k < nn; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < nn; ++i) {
      if (std::abs(mm[(i * nn) + k]) > std::abs(mm[(p * nn) + k])) {
        p = i;
      }
    }
    for (std::size_t j = 0; j < nn; ++j) {
      std::swap(mm[(p * nn) + j], mm[(k * nn) + j]);
      std::swap(inv[(p * nn) + j], inv[(k * nn) + j]);
    }
    const Real piv = mm[(k * nn) + k];
    for (std::size_t j = 0; j < nn; ++j) {
      mm[(k * nn) + j] /= piv;
      inv[(k * nn) + j] /= piv;
    }
    for (std::size_t i = 0; i < nn; ++i) {
      if (i == k) {
        continue;
      }
      const Real f = mm[(i * nn) + k];
      for (std::size_t j = 0; j < nn; ++j) {
        mm[(i * nn) + j] -= f * mm[(k * nn) + j];
        inv[(i * nn) + j] -= f * inv[(k * nn) + j];
      }
    }
  }
  for (std::size_t i = 0; i < nn; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      m(static_cast<int>(i), static_cast<int>(j)) =
          static_cast<double>(inv[(i * nn) + j]);
    }
  }
  return m;
}

/// Spectrum shapes of `prescribed` (σ_1 = 1, σ_n = 1 / kappa).
enum class Spectrum : std::uint8_t
{
  geometric,  ///< σ_i = κ^(-(i−1)/(n−1))
  arithmetic,  ///< σ_i = 1 − (i−1)/(n−1) (1 − 1/κ)
  one_small,  ///< σ = 1, ..., 1, 1/κ
  one_large,  ///< σ = 1, 1/κ, ..., 1/κ
  random_log,  ///< log σ uniform in [−log κ, 0], ends pinned
};

/// A = U Σ V^T, U and V products of n random Householder reflectors, in
/// long double; the exact inverse V Σ^-1 U^T is returned with it.
struct Prescribed
{
  Dense a;
  std::vector<Real> inverse;
  double kappa2 {1.0};
};

[[nodiscard]] inline Prescribed prescribed(int n,
                                           double kappa,
                                           Spectrum shape,
                                           std::uint64_t seed)
{
  const auto nn = static_cast<std::size_t>(n);
  Rng rng(seed);
  std::vector<Real> sig(nn, 1.0L);
  const Real lk = std::log(static_cast<Real>(kappa));
  for (std::size_t i = 0; i < nn; ++i) {
    const Real t = n > 1 ? static_cast<Real>(i) / static_cast<Real>(n - 1) : 0;
    switch (shape) {
      case Spectrum::geometric:
        sig[i] = std::exp(-t * lk);
        break;
      case Spectrum::arithmetic:
        sig[i] = 1 - (t * (1 - (1 / static_cast<Real>(kappa))));
        break;
      case Spectrum::one_small:
        sig[i] = i + 1 == nn ? 1 / static_cast<Real>(kappa) : 1;
        break;
      case Spectrum::one_large:
        sig[i] = i == 0 ? 1 : 1 / static_cast<Real>(kappa);
        break;
      case Spectrum::random_log:
        if (i == 0) {
          sig[i] = 1;
        } else if (i + 1 == nn) {
          sig[i] = 1 / static_cast<Real>(kappa);
        } else {
          sig[i] = std::exp(-lk * (0.5L + (0.5L * rng.uniform())));
        }
        break;
    }
  }
  const auto orthogonal = [&]
  {
    std::vector<Real> q(nn * nn, 0.0L);
    for (std::size_t i = 0; i < nn; ++i) {
      q[(i * nn) + i] = 1;
    }
    std::vector<Real> v(nn);
    for (std::size_t r = 0; r < nn; ++r) {
      Real nrm = 0;
      for (std::size_t i = 0; i < nn; ++i) {
        v[i] = rng.uniform();
        nrm += v[i] * v[i];
      }
      if (nrm == 0) {
        continue;
      }
      // Q <- Q (I − 2 v v^T / v^T v)
      for (std::size_t i = 0; i < nn; ++i) {
        Real d = 0;
        for (std::size_t k = 0; k < nn; ++k) {
          d += q[(i * nn) + k] * v[k];
        }
        d *= 2 / nrm;
        for (std::size_t k = 0; k < nn; ++k) {
          q[(i * nn) + k] -= d * v[k];
        }
      }
    }
    return q;
  };
  const auto u = orthogonal();
  const auto vv = orthogonal();
  Prescribed out {.a = Dense(n), .inverse = std::vector<Real>(nn * nn, 0.0L)};
  for (std::size_t i = 0; i < nn; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      Real s = 0;
      Real t = 0;
      for (std::size_t k = 0; k < nn; ++k) {
        s += u[(i * nn) + k] * sig[k] * vv[(j * nn) + k];
        t += vv[(i * nn) + k] / sig[k] * u[(j * nn) + k];
      }
      out.a(static_cast<int>(i), static_cast<int>(j)) = static_cast<double>(s);
      out.inverse[(i * nn) + j] = t;
    }
  }
  out.kappa2 = static_cast<double>(sig.front() / sig.back());
  return out;
}

/// A random dense matrix with entries in [-1, 1] (a diagonal shift
/// `shift` keeps it away from singular).
[[nodiscard]] inline Dense random_dense(int n, double shift, std::uint64_t seed)
{
  Rng rng(seed);
  Dense d(n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      d(i, j) = rng.uniform();
    }
    d(i, i) += shift;
  }
  return d;
}

/// Rows of `d` scaled by 10^(k_i), k_i in [-spread, spread].
[[nodiscard]] inline Dense row_scaled(Dense d,
                                      double spread,
                                      std::uint64_t seed)
{
  Rng rng(seed);
  for (int i = 0; i < d.n; ++i) {
    const double f = std::pow(10.0, spread * rng.uniform());
    for (int j = 0; j < d.n; ++j) {
      d(i, j) *= f;
    }
  }
  return d;
}

}  // namespace gtlu::gallery
