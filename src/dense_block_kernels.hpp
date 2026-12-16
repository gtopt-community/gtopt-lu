// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      dense_block_kernels.hpp
 * @brief     Internal: small dense row-major kernels of the block paths
 *            (block sparse LU, block-tridiagonal solvers)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Every kernel takes its sizes as template parameters (0 = given at run
 * time), so a fixed block size is fully unrolled, and the scalar type T
 * (double; std::complex<double> for the complex instantiation: only
 * `std::abs` of a T is used for the pivot choice).  Plain triple loops
 * in i-p-j order (the innermost loop streams a row of b and of c), the
 * shape of the level-3 BLAS reference kernels (J. J. Dongarra, J. Du
 * Croz, S. Hammarling and I. S. Duff, ACM TOMS 16(1), 1990).
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <gtlu/sparse_lu.hpp>

namespace gtlu::detail::dense
{

template<int D>
[[nodiscard]] constexpr Index dim(Index rt) noexcept
{
  if constexpr (D > 0) {
    return D;
  } else {
    return rt;
  }
}

/// c (m x n) = a (m x k) · b (k x n)
template<int M, int K, int N, class T>
inline void gemm_set(T* __restrict c,
                     const T* __restrict a,
                     const T* __restrict b,
                     Index m_rt,
                     Index k_rt,
                     Index n_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  const Index k = dim<K>(k_rt);
  const Index n = dim<N>(n_rt);
  for (Index i = 0; i < m; ++i) {
    T* ci = c + (i * n);
    for (Index j = 0; j < n; ++j) {
      ci[j] = T {};
    }
    for (Index p = 0; p < k; ++p) {
      const T aip = a[(i * k) + p];
      const T* bp = b + (p * n);
      for (Index j = 0; j < n; ++j) {
        ci[j] += aip * bp[j];
      }
    }
  }
}

/// c (m x n) -= a (m x k) · b (k x n)
template<int M, int K, int N, class T>
inline void gemm_sub(T* __restrict c,
                     const T* __restrict a,
                     const T* __restrict b,
                     Index m_rt,
                     Index k_rt,
                     Index n_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  const Index k = dim<K>(k_rt);
  const Index n = dim<N>(n_rt);
  for (Index i = 0; i < m; ++i) {
    T* ci = c + (i * n);
    for (Index p = 0; p < k; ++p) {
      const T aip = a[(i * k) + p];
      const T* bp = b + (p * n);
      for (Index j = 0; j < n; ++j) {
        ci[j] -= aip * bp[j];
      }
    }
  }
}

/// y (m) -= a (m x n) · x (n)
template<int M, int N, class T>
inline void gemv_sub(T* __restrict y,
                     const T* __restrict a,
                     const T* __restrict x,
                     Index m_rt,
                     Index n_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  const Index n = dim<N>(n_rt);
  for (Index i = 0; i < m; ++i) {
    T acc {};
    for (Index j = 0; j < n; ++j) {
      acc += a[(i * n) + j] * x[j];
    }
    y[i] -= acc;
  }
}

/// y (n) -= a^T · x, a (m x n), x (m)
template<int M, int N, class T>
inline void gemv_t_sub(T* __restrict y,
                       const T* __restrict a,
                       const T* __restrict x,
                       Index m_rt,
                       Index n_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  const Index n = dim<N>(n_rt);
  for (Index i = 0; i < m; ++i) {
    const T xi = x[i];
    const T* ai = a + (i * n);
    for (Index j = 0; j < n; ++j) {
      y[j] -= ai[j] * xi;
    }
  }
}

/// y (m) = a (m x m) · y in place, `tmp` m scratch entries
template<int M, class T>
inline void gemv_inplace(T* __restrict y,
                         const T* __restrict a,
                         T* __restrict tmp,
                         Index m_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  for (Index i = 0; i < m; ++i) {
    tmp[i] = y[i];
  }
  for (Index i = 0; i < m; ++i) {
    T acc {};
    for (Index j = 0; j < m; ++j) {
      acc += a[(i * m) + j] * tmp[j];
    }
    y[i] = acc;
  }
}

/// y = a^T y in place (a m x m), `tmp` m scratch entries
template<int M, class T>
inline void gemv_t_inplace(T* __restrict y,
                           const T* __restrict a,
                           T* __restrict tmp,
                           Index m_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  for (Index i = 0; i < m; ++i) {
    tmp[i] = y[i];
    y[i] = T {};
  }
  for (Index i = 0; i < m; ++i) {
    const T xi = tmp[i];
    for (Index j = 0; j < m; ++j) {
      y[j] += a[(i * m) + j] * xi;
    }
  }
}

/// ‖a‖1 and ‖a‖∞ of an m x n block
template<class T>
[[nodiscard]] double norm1(const T* a, Index m, Index n) noexcept
{
  double best = 0.0;
  for (Index j = 0; j < n; ++j) {
    double col = 0.0;
    for (Index i = 0; i < m; ++i) {
      col += std::abs(a[(i * n) + j]);
    }
    best = std::max(best, col);
  }
  return best;
}
template<class T>
[[nodiscard]] double norm_inf(const T* a, Index m, Index n) noexcept
{
  double best = 0.0;
  for (Index i = 0; i < m; ++i) {
    double row = 0.0;
    for (Index j = 0; j < n; ++j) {
      row += std::abs(a[(i * n) + j]);
    }
    best = std::max(best, row);
  }
  return best;
}

/// What the dense factor of one pivot block found.
struct DenseResult
{
  Status status {Status::ok};
  Index bad {-1};  ///< failing column inside the block
  double pmin {std::numeric_limits<double>::infinity()};
  double pmax {0.0};
  double cond {0.0};  ///< κ1(D) = ‖D‖1 ‖D^-1‖1
  double inv_norm_inf {0.0};  ///< ‖D^-1‖∞
};

/// Workspace of `factor_inverse` for blocks up to m: perm (m), the row
/// scales (m), one solve column (m).
template<class T>
struct DenseWork
{
  Index* perm;
  double* sc;
  T* x;
};

/// LU with partial pivoting of the m x m block `a` (row-major, in
/// place: L unit lower and U, rows permuted) and the explicit inverse
/// into `inv`.  `scale[r]` is the row scale of row r of the block: a
/// pivot taken from row r must exceed tol · scale[r] (relative) or tol
/// (absolute); 0 is `singular`, a failing or non-finite pivot
/// `tiny_pivot`.  The inverse comes from the LU by m triangular solves
/// (column c solves L U x = P e_c).
template<int M, class T>
DenseResult factor_inverse(T* __restrict a,
                           T* __restrict inv,
                           const double* scale,
                           double tol,
                           bool relative,
                           DenseWork<T> ws,
                           Index m_rt) noexcept
{
  const Index m = dim<M>(m_rt);
  DenseResult r;
  const double norm_a = norm1(a, m, m);
  Index* perm = ws.perm;
  double* sc = ws.sc;
  for (Index i = 0; i < m; ++i) {
    perm[i] = i;
    sc[i] = scale != nullptr ? scale[i] : 1.0;
  }
  for (Index j = 0; j < m; ++j) {
    Index p = j;
    double best = std::abs(a[(j * m) + j]);
    for (Index i = j + 1; i < m; ++i) {
      if (const double v = std::abs(a[(i * m) + j]); v > best) {
        best = v;
        p = i;
      }
    }
    if (p != j) {
      for (Index c = 0; c < m; ++c) {
        std::swap(a[(j * m) + c], a[(p * m) + c]);
      }
      std::swap(perm[j], perm[p]);
      std::swap(sc[j], sc[p]);
    }
    const T piv = a[(j * m) + j];
    const double ap = std::abs(piv);
    const double bound = relative ? tol * sc[j] : tol;
    if (!std::isfinite(ap) || !(ap > bound)) {
      r.status = ap == 0.0 ? Status::singular : Status::tiny_pivot;
      r.bad = j;
      return r;
    }
    r.pmin = std::min(r.pmin, ap);
    r.pmax = std::max(r.pmax, ap);
    for (Index i = j + 1; i < m; ++i) {
      const T lij = a[(i * m) + j] / piv;
      a[(i * m) + j] = lij;
      for (Index c = j + 1; c < m; ++c) {
        a[(i * m) + c] -= lij * a[(j * m) + c];
      }
    }
  }
  T* x = ws.x;
  for (Index c = 0; c < m; ++c) {
    for (Index i = 0; i < m; ++i) {
      x[i] = perm[i] == c ? T {1} : T {};
    }
    for (Index i = 1; i < m; ++i) {
      T acc = x[i];
      for (Index k = 0; k < i; ++k) {
        acc -= a[(i * m) + k] * x[k];
      }
      x[i] = acc;
    }
    for (Index i = m; i-- > 0;) {
      T acc = x[i];
      for (Index k = i + 1; k < m; ++k) {
        acc -= a[(i * m) + k] * x[k];
      }
      x[i] = acc / a[(i * m) + i];
    }
    for (Index i = 0; i < m; ++i) {
      inv[(i * m) + c] = x[i];
    }
  }
  r.cond = norm_a * norm1(inv, m, m);
  r.inv_norm_inf = norm_inf(inv, m, m);
  if (!std::isfinite(r.cond)) {
    r.status = Status::tiny_pivot;
    r.bad = 0;
  }
  return r;
}

}  // namespace gtlu::detail::dense
