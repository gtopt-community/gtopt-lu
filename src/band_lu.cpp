// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      band_lu.cpp
 * @brief     Dense band LU (with and without partial pivoting) and band
 *            Cholesky, double and std::complex<double>
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the algorithms of Golub & Van Loan, *Matrix
 * Computations*, 4th ed., §4.3 (band Gaussian elimination, §4.3.2;
 * with partial pivoting, §4.3.5: the multipliers of step k stay in the
 * kl rows below the pivot and the interchanged rows widen U to
 * kl + ku; band Cholesky, Algorithm 4.3.5 in outer-product form) and
 * of Higham (ACM TOMS 14, 1988) for the 1-norm condition estimate.
 * No code of LAPACK (xGBTRF / xPBTRF / xLACN2) or of any other library
 * was used.
 *
 * Storage is column-major band storage: column j of the factor array
 * holds rows j − kuf .. j + kl at offsets 0 .. kl + kuf, so every
 * elimination step updates contiguous column segments (the inner loop
 * is an axpy over at most kl entries).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtlu/band.hpp>

#include "band_detail.hpp"

namespace gtlu
{

namespace
{

using std::size_t;
using namespace band_detail;

[[nodiscard]] constexpr size_t band_sz(Index i) noexcept
{
  return static_cast<size_t>(i);
}

[[nodiscard]] Error band_error(Status s, std::string message, Index col = -1)
{
  Error e {.status = s, .message = std::move(message)};
  if (col >= 0) {
    e.col = MaybeIdx<LuColTag>::from_raw(col);
  }
  return e;
}

/// Checked n·ld for a band array; nullopt on overflow.
[[nodiscard]] std::optional<size_t> band_cells_checked(Index n,
                                                       size_t ld) noexcept
{
  const auto nn = band_sz(n);
  if (ld != 0 && nn > std::numeric_limits<size_t>::max() / ld) {
    return std::nullopt;
  }
  return nn * ld;
}

/// y[r] −= x[r]·a for r = 1..len: the elimination update of one column
/// segment.  y and x are segments of two different columns of the band
/// array, so they never overlap (`__restrict`, a GCC / Clang / MSVC
/// extension, lets the compiler vectorise it).
template<class T>
inline void band_axpy(T* __restrict y,
                      const T* __restrict x,
                      T a,
                      Index len) noexcept
{
  for (Index r = 1; r <= len; ++r) {
    y[r] -= x[r] * a;
  }
}

/// y[r] −= x[r]·a for r = 0..len−1 (the band Cholesky update; see
/// `band_axpy`).
template<class T>
inline void band_axpy0(T* __restrict y,
                       const T* __restrict x,
                       T a,
                       Index len) noexcept
{
  for (Index r = 0; r < len; ++r) {
    y[r] -= x[r] * a;
  }
}

/// One Oettli–Prager term |r_i| / den_i: 0/0 reads as 0, a nonzero
/// residual over 0 or any NaN / Inf as +Inf.
[[nodiscard]] double band_berr_term(double r, double d) noexcept
{
  if (!std::isfinite(r) || !std::isfinite(d)) {
    return std::numeric_limits<double>::infinity();
  }
  if (r == 0.0) {
    return 0.0;
  }
  return d == 0.0 ? std::numeric_limits<double>::infinity() : r / d;
}

}  // namespace

// --------------------------------------------------------------------
// BandLU
// --------------------------------------------------------------------

template<BandScalar T>
Expected<BandLU<T>> BandLU<T>::create(Index n,
                                      Index kl,
                                      Index ku,
                                      const BandLuOptions& opts)
{
  if (n < 0 || kl < 0 || ku < 0 || (n > 0 && (kl >= n || ku >= n))
      || (n == 0 && (kl > 0 || ku > 0)))
  {
    return std::unexpected(band_error(
        Status::invalid,
        std::format("band LU: bad dimensions n={} kl={} ku={}", n, kl, ku)));
  }
  if (!std::isfinite(opts.pivot_tolerance) || opts.pivot_tolerance < 0.0
      || !std::isfinite(opts.growth_limit)
      || (opts.growth_limit != 0.0 && opts.growth_limit < 1.0))
  {
    return std::unexpected(band_error(Status::invalid, "band LU: bad options"));
  }
  BandLU lu;
  lu.m_n_ = n;
  lu.m_kl_ = kl;
  lu.m_ku_ = ku;
  lu.m_opts_ = opts;
  lu.m_kuf_ = opts.pivoting == BandPivoting::partial ? kl + ku : ku;
  lu.m_lda_ = band_sz(kl) + band_sz(ku) + 1;
  lu.m_ldf_ = band_sz(kl) + band_sz(lu.m_kuf_) + 1;
  const auto na = band_cells_checked(n, lu.m_lda_);
  const auto nf = band_cells_checked(n, lu.m_ldf_);
  if (!na || !nf) {
    return std::unexpected(
        band_error(Status::out_of_memory, "band LU: size overflow"));
  }
  try {
    lu.m_a_.assign(*na, T {});
    lu.m_f_.assign(*nf, T {});
    lu.m_piv_.assign(band_sz(n), 0);
    lu.m_w0_.assign(band_sz(n), T {});
    lu.m_w1_.assign(band_sz(n), T {});
    lu.m_w2_.assign(band_sz(n), T {});
  } catch (const std::bad_alloc&) {
    return std::unexpected(
        band_error(Status::out_of_memory, "band LU: out of memory"));
  } catch (const std::length_error&) {
    return std::unexpected(
        band_error(Status::out_of_memory, "band LU: size above the limit"));
  }
  return lu;
}

template<BandScalar T>
std::optional<std::size_t> BandLU<T>::offset(Index i, Index j) const noexcept
{
  if (i < 0 || j < 0 || i >= m_n_ || j >= m_n_ || i - j > m_kl_
      || j - i > m_ku_)
  {
    return std::nullopt;
  }
  return band_sz(m_ku_ + i - j) + (band_sz(j) * m_lda_);
}

template<BandScalar T>
bool BandLU<T>::set(Index i, Index j, T v) noexcept
{
  const auto o = offset(i, j);
  if (!o) {
    return false;
  }
  m_a_[*o] = v;
  return true;
}

template<BandScalar T>
bool BandLU<T>::add(Index i, Index j, T v) noexcept
{
  const auto o = offset(i, j);
  if (!o) {
    return false;
  }
  m_a_[*o] += v;
  return true;
}

template<BandScalar T>
void BandLU<T>::clear() noexcept
{
  std::ranges::fill(m_a_, T {});
}

template<BandScalar T>
Expected<> BandLU<T>::factor()
{
  m_factored_ = false;
  ++m_stats_.factors;
  m_stats_.last_growth = -1.0;
  m_stats_.last_pivot_ratio = -1.0;
  m_stats_.last_interchanges = 0;
  const Index n = m_n_;
  const Index kl = m_kl_;
  const Index ku = m_ku_;
  const Index kuf = m_kuf_;
  const size_t lda = m_lda_;
  const size_t ldf = m_ldf_;
  const bool pivoting = m_opts_.pivoting == BandPivoting::partial;

  // max|A|, the inputs checked for NaN / Inf; A copied into the factor
  // array (rows j − kuf .. j − ku − 1 of column j start at zero: the
  // fill of the interchanges)
  double amax = 0.0;
  const size_t shift = band_sz(kuf - ku);
  for (Index j = 0; j < n; ++j) {
    const T* acol = m_a_.data() + (band_sz(j) * lda);
    T* fcol = m_f_.data() + (band_sz(j) * ldf);
    std::fill(fcol, fcol + shift, T {});
    for (size_t r = 0; r < lda; ++r) {
      const double m = band_mag(acol[r]);
      if (!std::isfinite(m)) {
        return std::unexpected(
            band_error(Status::invalid_value,
                       std::format("band LU: NaN / Inf in column {}", j),
                       j));
      }
      amax = std::max(amax, m);
      fcol[shift + r] = acol[r];
    }
  }
  T* f = m_f_.data();
  // F(i, j), i in [j − kuf, j + kl]
  const auto at = [f, kuf, ldf](Index i, Index j) -> T&
  { return f[band_sz(kuf + i - j) + (band_sz(j) * ldf)]; };

  const double tol = m_opts_.pivot_tolerance * amax;
  double dmin = std::numeric_limits<double>::infinity();
  double dmax = 0.0;
  Index ju = 0;  // the last column reached by the rows of U so far
  Index swaps = 0;
  double umax = 0.0;  // max|U|, for the growth check
  Index umax_row = 0;
  for (Index k = 0; k < n; ++k) {
    const Index iend = std::min(n - 1, k + kl);
    Index p = k;
    if (pivoting) {
      double best = band_mag(at(k, k));
      for (Index i = k + 1; i <= iend; ++i) {
        const double m = band_mag(at(i, k));
        if (m > best) {
          best = m;
          p = i;
        }
      }
      // the rows of U reach column p + ku once row p is the pivot row
      ju = std::max(ju, std::min(n - 1, p + ku));
    } else {
      ju = std::min(n - 1, k + ku);
    }
    m_piv_[band_sz(k)] = p;
    const double pm = band_mag(at(p, k));
    if (pm == 0.0) {
      return std::unexpected(
          band_error(Status::singular,
                     std::format("band LU: zero pivot in column {}", k),
                     k));
    }
    if (pm <= tol) {
      return std::unexpected(band_error(
          Status::tiny_pivot,
          std::format("band LU: tiny pivot {:.3e} in column {}", pm, k),
          k));
    }
    if (p != k) {
      ++swaps;
      for (Index j = k; j <= ju; ++j) {
        std::swap(at(k, j), at(p, j));
      }
    }
    dmin = std::min(dmin, pm);
    dmax = std::max(dmax, pm);
    if (pm > umax) {
      umax = pm;
      umax_row = k;
    }
    // multipliers l_ik = a_ik / a_kk, kept below the pivot
    const T inv = T {1.0} / at(k, k);
    T* lk = &at(k, k);
    const Index len = iend - k;
    for (Index r = 1; r <= len; ++r) {
      lk[r] *= inv;
    }
    // rank-1 update of the trailing band: column j minus l_k · u_kj; row
    // k of U is final here, so its maximum is taken on the way
    for (Index j = k + 1; j <= ju; ++j) {
      T* cj = &at(k, j);
      const T ukj = cj[0];
      const double um = band_mag(ukj);
      if (um > umax) {
        umax = um;
        umax_row = k;
      }
      if (um != 0.0) {
        band_axpy(cj, lk, ukj, len);
      }
    }
  }
  m_stats_.last_interchanges = swaps;

  const double growth = amax > 0.0 ? umax / amax : 0.0;
  m_stats_.last_growth = growth;
  if (!std::isfinite(umax)
      || (m_opts_.growth_limit > 0.0 && growth > m_opts_.growth_limit))
  {
    return std::unexpected(band_error(
        Status::growth,
        std::format(
            "band LU: element growth {:.3e} at row {}", growth, umax_row),
        umax_row));
  }
  m_stats_.last_pivot_ratio = n > 0 ? dmin / dmax : 1.0;
  m_factored_ = true;
  return {};
}

template<BandScalar T>
void BandLU<T>::forward(std::span<T> b) const noexcept
{
  const Index n = m_n_;
  const T* f = m_f_.data();
  for (Index k = 0; k < n; ++k) {
    const Index p = m_piv_[band_sz(k)];
    if (p != k) {
      std::swap(b[band_sz(k)], b[band_sz(p)]);
    }
    const T t = b[band_sz(k)];
    if (t == T {}) {
      continue;
    }
    const Index len = std::min(n - 1, k + m_kl_) - k;
    const T* lk = f + band_sz(m_kuf_) + (band_sz(k) * m_ldf_);
    T* bk = b.data() + band_sz(k);
    for (Index r = 1; r <= len; ++r) {
      bk[r] -= lk[r] * t;
    }
  }
}

template<BandScalar T>
void BandLU<T>::backward(std::span<T> b) const noexcept
{
  const T* f = m_f_.data();
  for (Index j = m_n_ - 1; j >= 0; --j) {
    const T* col = f + (band_sz(j) * m_ldf_);  // row j − kuf at offset 0
    T& bj = b[band_sz(j)];
    bj /= col[band_sz(m_kuf_)];
    const T t = bj;
    if (t == T {}) {
      continue;
    }
    const Index i0 = std::max<Index>(0, j - m_kuf_);
    for (Index i = i0; i < j; ++i) {
      b[band_sz(i)] -= col[band_sz(m_kuf_ + i - j)] * t;
    }
  }
}

template<BandScalar T>
void BandLU<T>::solve_t_raw(std::span<T> b) const noexcept
{
  const Index n = m_n_;
  const T* f = m_f_.data();
  // Uᵀ z = b, forward
  for (Index j = 0; j < n; ++j) {
    const T* col = f + (band_sz(j) * m_ldf_);
    const Index i0 = std::max<Index>(0, j - m_kuf_);
    T s = b[band_sz(j)];
    for (Index i = i0; i < j; ++i) {
      s -= col[band_sz(m_kuf_ + i - j)] * b[band_sz(i)];
    }
    b[band_sz(j)] = s / col[band_sz(m_kuf_)];
  }
  // then the transposed Gauss transforms and interchanges, last first
  for (Index k = n - 1; k >= 0; --k) {
    const Index len = std::min(n - 1, k + m_kl_) - k;
    const T* lk = f + band_sz(m_kuf_) + (band_sz(k) * m_ldf_);
    const T* bk = b.data() + band_sz(k);
    T s {};
    for (Index r = 1; r <= len; ++r) {
      s += lk[r] * bk[r];
    }
    b[band_sz(k)] -= s;
    const Index p = m_piv_[band_sz(k)];
    if (p != k) {
      std::swap(b[band_sz(k)], b[band_sz(p)]);
    }
  }
}

template<BandScalar T>
Expected<> BandLU<T>::solve(std::span<T> b)
{
  if (!m_factored_ || std::cmp_not_equal(b.size(), m_n_)) {
    return std::unexpected(band_error(
        Status::invalid, "band LU: solve before a factor or wrong size"));
  }
  ++m_stats_.solves;
  forward(b);
  backward(b);
  return {};
}

template<BandScalar T>
Expected<> BandLU<T>::solve_transpose(std::span<T> b)
{
  if (!m_factored_ || std::cmp_not_equal(b.size(), m_n_)) {
    return std::unexpected(
        band_error(Status::invalid,
                   "band LU: transpose solve before a factor or wrong size"));
  }
  ++m_stats_.solves;
  solve_t_raw(b);
  return {};
}

template<BandScalar T>
void BandLU<T>::multiply(std::span<const T> x,
                         std::span<T> y,
                         bool transpose) const noexcept
{
  const Index n = m_n_;
  std::fill(y.begin(), y.end(), T {});
  for (Index j = 0; j < n; ++j) {
    const T* col = m_a_.data() + (band_sz(j) * m_lda_);
    const Index i0 = std::max<Index>(0, j - m_ku_);
    const Index i1 = std::min(n - 1, j + m_kl_);
    if (transpose) {
      T s {};
      for (Index i = i0; i <= i1; ++i) {
        s += col[band_sz(m_ku_ + i - j)] * x[band_sz(i)];
      }
      y[band_sz(j)] = s;
    } else {
      const T xj = x[band_sz(j)];
      for (Index i = i0; i <= i1; ++i) {
        y[band_sz(i)] += col[band_sz(m_ku_ + i - j)] * xj;
      }
    }
  }
}

template<BandScalar T>
std::optional<double> BandLU<T>::backward_error(std::span<const T> x,
                                                std::span<const T> b,
                                                bool transpose)
{
  const auto n = band_sz(m_n_);
  if (x.size() != n || b.size() != n) {
    return std::nullopt;
  }
  // w0 = A x, w1.real = (|A||x|)_i; then |b − A x| and + |b|
  const std::span<T> ax(m_w0_);
  multiply(x, ax, transpose);
  std::ranges::fill(m_w1_, T {});
  for (Index j = 0; j < m_n_; ++j) {
    const T* col = m_a_.data() + (band_sz(j) * m_lda_);
    const Index i0 = std::max<Index>(0, j - m_ku_);
    const Index i1 = std::min(m_n_ - 1, j + m_kl_);
    for (Index i = i0; i <= i1; ++i) {
      const double m = band_mag(col[band_sz(m_ku_ + i - j)]);
      if (transpose) {
        m_w1_[band_sz(j)] += T {m * band_mag(x[band_sz(i)])};
      } else {
        m_w1_[band_sz(i)] += T {m * band_mag(x[band_sz(j)])};
      }
    }
  }
  double berr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    berr = std::max(berr,
                    band_berr_term(band_mag(b[i] - ax[i]),
                                   band_real(m_w1_[i]) + band_mag(b[i])));
  }
  return berr;
}

template<BandScalar T>
Expected<double> BandLU<T>::condest()
{
  if (!m_factored_) {
    return std::unexpected(
        band_error(Status::invalid, "band LU: condest before a factor"));
  }
  // ‖A‖1, the largest column sum of the original band
  double anorm = 0.0;
  for (Index j = 0; j < m_n_; ++j) {
    const T* col = m_a_.data() + (band_sz(j) * m_lda_);
    double s = 0.0;
    for (size_t r = 0; r < m_lda_; ++r) {
      s += band_mag(col[r]);
    }
    anorm = std::max(anorm, s);
  }
  const auto solve_a = [this](std::span<T> v)
  {
    ++m_stats_.solves;
    forward(v);
    backward(v);
  };
  const auto solve_h = [this](std::span<T> v)
  {
    ++m_stats_.solves;
    // A⁻ᴴ v = conj(A⁻ᵀ conj(v))
    for (T& e : v) {
      e = band_conj(e);
    }
    solve_t_raw(v);
    for (T& e : v) {
      e = band_conj(e);
    }
  };
  const double est = hager_higham<T>(std::span<T>(m_w0_),
                                     std::span<T>(m_w1_),
                                     std::span<T>(m_w2_),
                                     solve_a,
                                     solve_h);
  const double kappa = anorm * est;
  m_stats_.last_condest = kappa;
  return kappa;
}

template<BandScalar T>
std::size_t BandLU<T>::memory_bytes() const noexcept
{
  return ((m_a_.capacity() + m_f_.capacity() + m_w0_.capacity()
           + m_w1_.capacity() + m_w2_.capacity())
          * sizeof(T))
      + (m_piv_.capacity() * sizeof(Index));
}

// --------------------------------------------------------------------
// BandCholesky
// --------------------------------------------------------------------

template<BandScalar T>
Expected<BandCholesky<T>> BandCholesky<T>::create(
    Index n, Index kd, const BandCholeskyOptions& opts)
{
  if (n < 0 || kd < 0 || (n > 0 && kd >= n) || (n == 0 && kd > 0)) {
    return std::unexpected(band_error(
        Status::invalid,
        std::format("band Cholesky: bad dimensions n={} kd={}", n, kd)));
  }
  if (!std::isfinite(opts.pivot_tolerance) || opts.pivot_tolerance < 0.0) {
    return std::unexpected(
        band_error(Status::invalid, "band Cholesky: bad options"));
  }
  BandCholesky c;
  c.m_n_ = n;
  c.m_kd_ = kd;
  c.m_opts_ = opts;
  c.m_ld_ = band_sz(kd) + 1;
  const auto na = band_cells_checked(n, c.m_ld_);
  if (!na) {
    return std::unexpected(
        band_error(Status::out_of_memory, "band Cholesky: size overflow"));
  }
  try {
    c.m_a_.assign(*na, T {});
    c.m_l_.assign(*na, T {});
    c.m_w0_.assign(band_sz(n), T {});
    c.m_w1_.assign(band_sz(n), T {});
    c.m_w2_.assign(band_sz(n), T {});
  } catch (const std::bad_alloc&) {
    return std::unexpected(
        band_error(Status::out_of_memory, "band Cholesky: out of memory"));
  } catch (const std::length_error&) {
    return std::unexpected(band_error(Status::out_of_memory,
                                      "band Cholesky: size above the limit"));
  }
  return c;
}

template<BandScalar T>
std::optional<std::size_t> BandCholesky<T>::offset(Index i,
                                                   Index j) const noexcept
{
  if (i < 0 || j < 0 || i >= m_n_ || j >= m_n_ || i < j || i - j > m_kd_) {
    return std::nullopt;
  }
  return band_sz(i - j) + (band_sz(j) * m_ld_);
}

template<BandScalar T>
bool BandCholesky<T>::set(Index i, Index j, T v) noexcept
{
  const auto o = offset(i, j);
  if (!o) {
    return false;
  }
  m_a_[*o] = v;
  return true;
}

template<BandScalar T>
bool BandCholesky<T>::add(Index i, Index j, T v) noexcept
{
  const auto o = offset(i, j);
  if (!o) {
    return false;
  }
  m_a_[*o] += v;
  return true;
}

template<BandScalar T>
void BandCholesky<T>::clear() noexcept
{
  std::ranges::fill(m_a_, T {});
}

template<BandScalar T>
Expected<> BandCholesky<T>::factor()
{
  m_factored_ = false;
  ++m_stats_.factors;
  m_stats_.last_growth = -1.0;
  m_stats_.last_pivot_ratio = -1.0;
  const Index n = m_n_;
  const Index kd = m_kd_;
  const size_t ld = m_ld_;
  double amax = 0.0;
  double diag_max = 0.0;
  for (Index j = 0; j < n; ++j) {
    const T* acol = m_a_.data() + (band_sz(j) * ld);
    for (size_t r = 0; r < ld; ++r) {
      const double m = band_mag(acol[r]);
      if (!std::isfinite(m)) {
        return std::unexpected(
            band_error(Status::invalid_value,
                       std::format("band Cholesky: NaN / Inf in column {}", j),
                       j));
      }
      amax = std::max(amax, m);
    }
    diag_max = std::max(diag_max, std::abs(band_real(acol[0])));
  }
  std::ranges::copy(m_a_, m_l_.begin());
  T* l = m_l_.data();
  const double tol = m_opts_.pivot_tolerance * diag_max;
  double dmin = std::numeric_limits<double>::infinity();
  double dmax = 0.0;
  double lmax = 0.0;
  for (Index k = 0; k < n; ++k) {
    T* ck = l + (band_sz(k) * ld);
    const double d = band_real(ck[0]);
    if (!(d > 0.0) || d <= tol) {
      return std::unexpected(band_error(
          Status::tiny_pivot,
          std::format("band Cholesky: not positive definite at column {} "
                      "(pivot {:.3e})",
                      k,
                      d),
          k));
    }
    dmin = std::min(dmin, d);
    dmax = std::max(dmax, d);
    const double lkk = std::sqrt(d);
    ck[0] = T {lkk};
    lmax = std::max(lmax, lkk);
    const double inv = 1.0 / lkk;
    const Index len = std::min(n - 1, k + kd) - k;
    for (Index r = 1; r <= len; ++r) {
      ck[r] *= inv;
      lmax = std::max(lmax, band_mag(ck[r]));
    }
    // A(j:, j) −= L(j:, k) · conj(L(j, k)) for the kd columns that follow
    for (Index c = 1; c <= len; ++c) {
      const T ljk = band_conj(ck[c]);
      if (ljk == T {}) {
        continue;
      }
      // column k + c from row k + c on, against L(k + c :, k): two
      // different columns of the band array, never overlapping
      band_axpy0(l + (band_sz(k + c) * ld), ck + c, ljk, len - c + 1);
    }
  }
  m_stats_.last_growth = amax > 0.0 ? (lmax * lmax) / amax : 0.0;
  m_stats_.last_pivot_ratio = n > 0 ? std::sqrt(dmin / dmax) : 1.0;
  m_factored_ = true;
  return {};
}

template<BandScalar T>
void BandCholesky<T>::solve_raw(std::span<T> b) const noexcept
{
  const Index n = m_n_;
  const T* l = m_l_.data();
  // L y = b
  for (Index j = 0; j < n; ++j) {
    const T* cj = l + (band_sz(j) * m_ld_);
    T& bj = b[band_sz(j)];
    bj /= cj[0];
    const T t = bj;
    if (t == T {}) {
      continue;
    }
    const Index len = std::min(n - 1, j + m_kd_) - j;
    T* bp = b.data() + band_sz(j);
    for (Index r = 1; r <= len; ++r) {
      bp[r] -= cj[r] * t;
    }
  }
  // Lᴴ x = y
  for (Index j = n - 1; j >= 0; --j) {
    const T* cj = l + (band_sz(j) * m_ld_);
    const Index len = std::min(n - 1, j + m_kd_) - j;
    const T* bp = b.data() + band_sz(j);
    T s = b[band_sz(j)];
    for (Index r = 1; r <= len; ++r) {
      s -= band_conj(cj[r]) * bp[r];
    }
    b[band_sz(j)] = s / cj[0];
  }
}

template<BandScalar T>
Expected<> BandCholesky<T>::solve(std::span<T> b)
{
  if (!m_factored_ || std::cmp_not_equal(b.size(), m_n_)) {
    return std::unexpected(band_error(
        Status::invalid, "band Cholesky: solve before a factor or wrong size"));
  }
  ++m_stats_.solves;
  solve_raw(b);
  return {};
}

template<BandScalar T>
Expected<> BandCholesky<T>::solve_transpose(std::span<T> b)
{
  if (!m_factored_ || std::cmp_not_equal(b.size(), m_n_)) {
    return std::unexpected(band_error(
        Status::invalid,
        "band Cholesky: transpose solve before a factor or wrong size"));
  }
  ++m_stats_.solves;
  // Aᵀ = conj(A) for a Hermitian A: Aᵀ x = b <=> A conj(x) = conj(b)
  for (T& e : b) {
    e = band_conj(e);
  }
  solve_raw(b);
  for (T& e : b) {
    e = band_conj(e);
  }
  return {};
}

template<BandScalar T>
void BandCholesky<T>::multiply(std::span<const T> x,
                               std::span<T> y,
                               bool transpose) const noexcept
{
  const Index n = m_n_;
  std::fill(y.begin(), y.end(), T {});
  for (Index j = 0; j < n; ++j) {
    const T* cj = m_a_.data() + (band_sz(j) * m_ld_);
    y[band_sz(j)] += T {band_real(cj[0])} * x[band_sz(j)];
    const Index len = std::min(n - 1, j + m_kd_) - j;
    for (Index r = 1; r <= len; ++r) {
      const auto i = band_sz(j + r);
      // a_ij = cj[r] (stored), a_ji = conj(a_ij); Aᵀ swaps the roles
      const T lower = transpose ? band_conj(cj[r]) : cj[r];
      const T upper = transpose ? cj[r] : band_conj(cj[r]);
      y[i] += lower * x[band_sz(j)];
      y[band_sz(j)] += upper * x[i];
    }
  }
}

template<BandScalar T>
std::optional<double> BandCholesky<T>::backward_error(std::span<const T> x,
                                                      std::span<const T> b,
                                                      bool transpose)
{
  const auto n = band_sz(m_n_);
  if (x.size() != n || b.size() != n) {
    return std::nullopt;
  }
  const std::span<T> ax(m_w0_);
  multiply(x, ax, transpose);
  std::ranges::fill(m_w1_, T {});
  for (Index j = 0; j < m_n_; ++j) {
    const T* cj = m_a_.data() + (band_sz(j) * m_ld_);
    m_w1_[band_sz(j)] +=
        T {std::abs(band_real(cj[0])) * band_mag(x[band_sz(j)])};
    const Index len = std::min(m_n_ - 1, j + m_kd_) - j;
    for (Index r = 1; r <= len; ++r) {
      const auto i = band_sz(j + r);
      const double m = band_mag(cj[r]);
      m_w1_[i] += T {m * band_mag(x[band_sz(j)])};
      m_w1_[band_sz(j)] += T {m * band_mag(x[i])};
    }
  }
  double berr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    berr = std::max(berr,
                    band_berr_term(band_mag(b[i] - ax[i]),
                                   band_real(m_w1_[i]) + band_mag(b[i])));
  }
  return berr;
}

template<BandScalar T>
Expected<double> BandCholesky<T>::condest()
{
  if (!m_factored_) {
    return std::unexpected(
        band_error(Status::invalid, "band Cholesky: condest before a factor"));
  }
  // ‖A‖1 of the Hermitian matrix: column j = its lower part + row j
  std::ranges::fill(m_w0_, T {});
  for (Index j = 0; j < m_n_; ++j) {
    const T* cj = m_a_.data() + (band_sz(j) * m_ld_);
    m_w0_[band_sz(j)] += T {std::abs(band_real(cj[0]))};
    const Index len = std::min(m_n_ - 1, j + m_kd_) - j;
    for (Index r = 1; r <= len; ++r) {
      const double m = band_mag(cj[r]);
      m_w0_[band_sz(j)] += T {m};
      m_w0_[band_sz(j + r)] += T {m};
    }
  }
  double anorm = 0.0;
  for (const T& v : m_w0_) {
    anorm = std::max(anorm, band_real(v));
  }
  const auto solve_a = [this](std::span<T> v)
  {
    ++m_stats_.solves;
    solve_raw(v);
  };
  // Hermitian: A⁻ᴴ = A⁻¹
  const double est = hager_higham<T>(std::span<T>(m_w0_),
                                     std::span<T>(m_w1_),
                                     std::span<T>(m_w2_),
                                     solve_a,
                                     solve_a);
  const double kappa = anorm * est;
  m_stats_.last_condest = kappa;
  return kappa;
}

template<BandScalar T>
std::size_t BandCholesky<T>::memory_bytes() const noexcept
{
  return (m_a_.capacity() + m_l_.capacity() + m_w0_.capacity()
          + m_w1_.capacity() + m_w2_.capacity())
      * sizeof(T);
}

template class BandLU<double>;
template class BandLU<std::complex<double>>;
template class BandCholesky<double>;
template class BandCholesky<std::complex<double>>;

}  // namespace gtlu
