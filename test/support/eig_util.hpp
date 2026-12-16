// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      eig_util.hpp
 * @brief     Test matrices with known or prescribed spectra
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/dense_eig.hpp>
#include <gtlu/eigs.hpp>

namespace gtlu::test
{

inline constexpr double k_eps = std::numeric_limits<double>::epsilon();
/// The roundoff floor c·eps, c = 1e3.
inline constexpr double k_floor = 1e3 * k_eps;

/// Sparse from a dense column-major matrix (exact zeros dropped).
inline SparseMatrix sparse_of(std::span<const double> a, Index n)
{
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  const auto m = static_cast<std::size_t>(n);
  for (std::size_t j = 0; j < m; ++j) {
    for (std::size_t i = 0; i < m; ++i) {
      if (a[i + (j * m)] != 0.0) {
        r.push_back(static_cast<Index>(i));
        c.push_back(static_cast<Index>(j));
        v.push_back(a[i + (j * m)]);
      }
    }
  }
  return sparse_from_triplets(n, r, c, v).value();
}

inline SparseMatrix identity(Index n)
{
  return sparse_diagonal(std::vector<double>(static_cast<std::size_t>(n), 1.0));
}

/// Random sparse non-symmetric n x n (about `per_col` off-diagonal
/// entries per column), diagonal `diag_shift` + U(-1, 1).
inline SparseMatrix random_sparse(Index n,
                                  int per_col,
                                  double diag_shift,
                                  std::uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<Index> row(0, n - 1);
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  for (Index j = 0; j < n; ++j) {
    r.push_back(j);
    c.push_back(j);
    v.push_back(diag_shift + u(rng));
    for (int k = 0; k < per_col; ++k) {
      r.push_back(row(rng));
      c.push_back(j);
      v.push_back(u(rng));
    }
  }
  return sparse_from_triplets(n, r, c, v).value();
}

/// Wilkinson's W+_{2m+1} (diagonal |m − i|, unit off-diagonals) and
/// W−_{2m+1} (diagonal m − i): J. H. Wilkinson, *The Algebraic
/// Eigenvalue Problem*, Oxford, 1965, §5.45.  W+_21 has its largest
/// eigenvalues in pairs agreeing to ~1e-14.
inline std::vector<double> wilkinson(int m, bool plus)
{
  const int n = (2 * m) + 1;
  const auto un = static_cast<std::size_t>(n);
  std::vector<double> a(un * un, 0.0);
  for (int i = 0; i < n; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    a[ui + (ui * un)] = plus ? std::abs(m - i) : static_cast<double>(m - i);
    if (i + 1 < n) {
      a[(ui + 1) + (ui * un)] = 1.0;
      a[ui + ((ui + 1) * un)] = 1.0;
    }
  }
  return a;
}

/// Grcar matrix (−1 on the subdiagonal, 1 on the diagonal and k
/// superdiagonals): J. F. Grcar, "Operator coefficient methods for
/// linear equations", Sandia report SAND89-8691, 1989; the standard
/// highly non-normal test matrix (Trefethen & Embree, *Spectra and
/// Pseudospectra*, Princeton, 2005, ch. 7).
inline std::vector<double> grcar(int n, int k)
{
  const auto un = static_cast<std::size_t>(n);
  std::vector<double> a(un * un, 0.0);
  for (int i = 0; i < n; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    if (i > 0) {
      a[ui + ((ui - 1) * un)] = -1.0;
    }
    for (int d = 0; d <= k && i + d < n; ++d) {
      a[ui + ((ui + static_cast<std::size_t>(d)) * un)] = 1.0;
    }
  }
  return a;
}

/// A = S D S^-1 with a prescribed spectrum (dense): D block diagonal
/// with the real eigenvalues `re` and the 2x2 blocks [a b; −b a] of the
/// pairs a ± ib in `cx`; S = I + `coupling` · random, so κ(S) grows
/// with `coupling` (0: A normal).
inline std::vector<double> prescribed(std::span<const double> re,
                                      std::span<const Complex> cx,
                                      double coupling,
                                      std::uint64_t seed,
                                      Index& n_out)
{
  const std::size_t n = re.size() + (2 * cx.size());
  n_out = static_cast<Index>(n);
  std::vector<double> d(n * n, 0.0);
  std::size_t p = 0;
  for (const double l : re) {
    d[p + (p * n)] = l;
    ++p;
  }
  for (const Complex l : cx) {
    d[p + (p * n)] = l.real();
    d[(p + 1) + ((p + 1) * n)] = l.real();
    d[p + ((p + 1) * n)] = l.imag();
    d[(p + 1) + (p * n)] = -l.imag();
    p += 2;
  }
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<Complex> s(n * n);
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      s[i + (j * n)] = (i == j ? 1.0 : 0.0)
          + (coupling * u(rng) / std::sqrt(static_cast<double>(n)));
    }
  }
  // A = S D S^-1: solve S^T X^T = (S D)^T column by column, X = A
  std::vector<double> a(n * n, 0.0);
  std::vector<Complex> st(n * n);
  std::vector<Complex> rhs(n);
  for (std::size_t r = 0; r < n; ++r) {
    // row r of A solves A_r S = (S D)_r, i.e. S^T a_r = (S D)_r^T
    for (std::size_t j = 0; j < n; ++j) {
      Complex sd {};
      for (std::size_t k = 0; k < n; ++k) {
        sd += s[r + (k * n)] * d[k + (j * n)];
      }
      rhs[j] = sd;
      for (std::size_t i = 0; i < n; ++i) {
        st[j + (i * n)] = s[i + (j * n)];
      }
    }
    dense_complex_solve(st, rhs, static_cast<Index>(n));
    for (std::size_t j = 0; j < n; ++j) {
      a[r + (j * n)] = rhs[j].real();
    }
  }
  return a;
}

/// The `k` entries of `all` nearest `sigma`, nearest first.
inline std::vector<Complex> nearest(std::vector<Complex> all,
                                    Complex sigma,
                                    std::size_t k)
{
  std::ranges::sort(all,
                    [&](Complex a, Complex b)
                    { return std::abs(a - sigma) < std::abs(b - sigma); });
  all.resize(std::min(k, all.size()));
  return all;
}

/// max over `got` of the distance to the nearest entry of `ref`.
inline double match_error(std::span<const Complex> got,
                          std::span<const Complex> ref)
{
  double worst = 0.0;
  for (const Complex g : got) {
    double best = std::numeric_limits<double>::infinity();
    for (const Complex r : ref) {
      best = std::min(best, std::abs(g - r));
    }
    worst = std::max(worst, best);
  }
  return worst;
}

/// The Frank matrix F_n, F(i, j) = n − max(i, j) (0-based) for
/// j >= i − 1, else 0: upper Hessenberg, real positive eigenvalues in
/// reciprocal pairs, the smallest ones ill conditioned.  W. L. Frank,
/// J. SIAM 6 (1958) 378–392; Golub & Wilkinson, SIAM Review 18 (1976).
inline std::vector<double> frank(int n)
{
  const auto un = static_cast<std::size_t>(n);
  std::vector<double> a(un * un, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = std::max(0, i - 1); j < n; ++j) {
      a[static_cast<std::size_t>(i) + (static_cast<std::size_t>(j) * un)] =
          static_cast<double>(n - std::max(i, j));
    }
  }
  return a;
}

/// Eigenvalues of F_12, ascending, computed at 60 digits (mpmath 1.3,
/// `mp.eig`) and rounded to 19.
inline constexpr std::array<double, 12> k_frank12 {
    0.03102806064401001508,
    0.04950742918527830344,
    0.08122765924040504012,
    0.1436465197692204723,
    0.2847497205584782008,
    0.6435053190048554645,
    1.553988709132106899,
    3.511855948580757194,
    6.961533085567122113,
    12.31107740086852612,
    20.19898864587707943,
    32.22889150157216075,
};

/// Matrix-pencil method (Y. Hua & T. K. Sarkar, IEEE Trans. ASSP 38
/// (1990) 814–824): samples y_k of a sum of damped modes, H0 = [y_{i+j}],
/// H1 = [y_{i+j+1}] (L x L, L = the model order); the eigenvalues of
/// H1 x = z H0 x are the poles z.  Real signal of order 8: a double pole
/// 0.8 (y ∋ (1 + 0.5 k) 0.8^k, a 2 x 2 Jordan block of the pencil),
/// simple poles 0.5 and −0.6, pairs 0.95 e^{±0.4i} and 0.7 e^{±1.2i}.
struct HankelPencil
{
  std::vector<double> h0 {};
  std::vector<double> h1 {};
  std::vector<Complex> poles {};  ///< with multiplicity
  Index n {0};
};

inline HankelPencil hankel_double_pole()
{
  constexpr std::size_t L = 8;
  const Complex z1 = std::polar(0.95, 0.4);
  const Complex z2 = std::polar(0.7, 1.2);
  const auto y = [&](int k)
  {
    const double kd = k;
    return ((1.0 + (0.5 * kd)) * std::pow(0.8, kd)) + std::pow(0.5, kd)
        - (0.7 * std::pow(-0.6, kd))
        + (2.0 * std::real(Complex {0.6, -0.3} * std::pow(z1, kd)))
        + (2.0 * std::real(Complex {-0.4, 0.5} * std::pow(z2, kd)));
  };
  HankelPencil hp;
  hp.n = static_cast<Index>(L);
  hp.h0.resize(L * L);
  hp.h1.resize(L * L);
  for (std::size_t i = 0; i < L; ++i) {
    for (std::size_t j = 0; j < L; ++j) {
      const auto k = static_cast<int>(i + j);
      hp.h0[i + (j * L)] = y(k);
      hp.h1[i + (j * L)] = y(k + 1);
    }
  }
  hp.poles = {0.8, 0.8, 0.5, -0.6, z1, std::conj(z1), z2, std::conj(z2)};
  return hp;
}

/// Circulant C(i, j) = c[(j − i) mod n] with c0 = 3, c1 = 1,
/// c2 = −0.5, c_{n−1} = 0.25: normal, λ_k = Σ_j c_j ω^{jk},
/// ω = e^{2πi/n} (Davis, *Circulant Matrices*, 1979, §3.2).
inline SparseMatrix circulant(Index n, std::vector<Complex>& exact)
{
  const std::array<std::pair<Index, double>, 4> c {{
      {0, 3.0},
      {1, 1.0},
      {2, -0.5},
      {n - 1, 0.25},
  }};
  std::vector<Index> r;
  std::vector<Index> col;
  std::vector<double> v;
  for (Index i = 0; i < n; ++i) {
    for (const auto& [d, x] : c) {
      r.push_back(i);
      col.push_back((i + d) % n);
      v.push_back(x);
    }
  }
  exact.clear();
  for (Index k = 0; k < n; ++k) {
    Complex l {};
    for (const auto& [d, x] : c) {
      l += x
          * std::polar(1.0,
                       2.0 * std::numbers::pi * static_cast<double>(d * k)
                           / static_cast<double>(n));
    }
    exact.push_back(l);
  }
  return sparse_from_triplets(n, r, col, v).value();
}

/// Toeplitz-plus-Hankel tridiagonal: off-diagonal 1, diagonal 0 except
/// A(0, 0) = A(n−1, n−1) = 1 (the Hankel corner).  Eigenvalues
/// 2 cos(kπ/n), k = 0..n−1, vectors cos((j + ½) kπ/n) (the Neumann
/// second difference; Strang & MacNamara, SIAM Review 56 (2014)).
inline SparseMatrix toeplitz_plus_hankel(Index n, std::vector<double>& exact)
{
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  for (Index i = 0; i < n; ++i) {
    if (i == 0 || i == n - 1) {
      r.push_back(i);
      c.push_back(i);
      v.push_back(1.0);
    }
    if (i + 1 < n) {
      r.push_back(i);
      c.push_back(i + 1);
      v.push_back(1.0);
      r.push_back(i + 1);
      c.push_back(i);
      v.push_back(1.0);
    }
  }
  exact.clear();
  for (Index k = 0; k < n; ++k) {
    exact.push_back(2.0
                    * std::cos(std::numbers::pi * static_cast<double>(k)
                               / static_cast<double>(n)));
  }
  return sparse_from_triplets(n, r, c, v).value();
}

/// Loewner pair (A. J. Mayo & A. C. Antoulas, Linear Algebra Appl. 425
/// (2007) 634–662): data of H(s) = Σ r_k / (s − p_k) at left points μ_i
/// and right points λ_j, 𝕃(i, j) = (v_i − w_j)/(μ_i − λ_j),
/// 𝕃s(i, j) = (μ_i v_i − λ_j w_j)/(μ_i − λ_j); the eigenvalues of
/// 𝕃s x = z 𝕃 x are the poles p_k (minimal order 5 here).
struct LoewnerPair
{
  std::vector<double> ls {};
  std::vector<double> l {};
  std::vector<double> poles {};
  Index n {0};
};

inline LoewnerPair loewner_pair()
{
  const std::array<double, 5> p {-0.5, -1.0, -2.0, -3.5, -5.0};
  const std::array<double, 5> res {1.0, -2.0, 1.5, 0.7, -1.0};
  const std::array<double, 5> mu {1.0, 2.0, 3.0, 4.0, 5.0};
  const std::array<double, 5> la {0.5, 1.5, 2.5, 3.5, 4.5};
  const auto h = [&](double s)
  {
    double v = 0.0;
    for (std::size_t k = 0; k < p.size(); ++k) {
      v += res[k] / (s - p[k]);
    }
    return v;
  };
  LoewnerPair lp;
  lp.n = 5;
  lp.ls.resize(25);
  lp.l.resize(25);
  for (std::size_t i = 0; i < 5; ++i) {
    for (std::size_t j = 0; j < 5; ++j) {
      const double v = h(mu[i]);
      const double w = h(la[j]);
      lp.l[i + (j * 5)] = (v - w) / (mu[i] - la[j]);
      lp.ls[i + (j * 5)] = ((mu[i] * v) - (la[j] * w)) / (mu[i] - la[j]);
    }
  }
  lp.poles.assign(p.begin(), p.end());
  return lp;
}

}  // namespace gtlu::test
