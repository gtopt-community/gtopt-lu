// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_kernels.hpp
 * @brief     The builtin LU kernels as templates on the scalar type
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Not installed.  The numeric half of the builtin backend written once
 * for T = double and T = std::complex<double>: the static-order
 * up-looking factor (scalar and 2x2 block pivots), threshold partial
 * pivoting (Gilbert–Peierls), the equilibration, the solves with A, Aᵀ
 * and Aᴴ, the Oettli–Prager residual and the Hager–Higham estimator.
 * The symbolic object (`BuiltinSymbolic`) is the real backend's own:
 * the analysis does not depend on the values.
 *
 * The T = double instance performs the operations of the real kernels
 * of sparse_lu.cpp / sparse_lu_pivoting.cpp in the same order (checked
 * bit for bit by test_sparse_lu_complex_kernels.cpp), so the real
 * backend can move onto these templates without a numerical change.
 * Today `ComplexNumeric` (sparse_lu_complex.cpp) runs the complex
 * instance and the real path is untouched.
 *
 * Complex arithmetic is written out (no operator* / operator/ of
 * std::complex): the products are the textbook formula without the
 * C99 Annex G NaN recovery (__muldc3), which the pivot tests do not need
 * (a non-finite value fails the factor anyway), and the quotient is
 * Smith's algorithm (R. L. Smith, "Algorithm 116: Complex division",
 * CACM 5(8), 435, 1962), which avoids the overflow of the naive
 * (a·conj(b)) / |b|².  The modulus is sqrt(re² + im²) when that cannot
 * over/underflow, std::hypot otherwise.
 *
 * Algorithm sources (written from the papers, no code taken from KLU,
 * UMFPACK, SuperLU, MUMPS or Eigen): up-looking LU with a static order
 * (Davis, "Direct Methods for Sparse Linear Systems", SIAM 2006, ch. 6);
 * left-looking threshold partial pivoting (Gilbert and Peierls, SIAM J.
 * Sci. Stat. Comput. 9(5), 1988); static-pivot perturbation (Li and
 * Demmel, ACM TOMS 29(2), 2003); 2x2 block pivots with partial pivoting
 * inside the block (Bunch and Kaufman, Math. Comp. 31, 1977);
 * power-of-two equilibration (LAPACK xGEEQUB); componentwise backward
 * error (Oettli and Prager, Numer. Math. 6, 1964; Arioli, Demmel and
 * Duff, SIAM J. Matrix Anal. Appl. 10(2), 1989); 1-norm estimation
 * (Hager, SIAM J. Sci. Stat. Comput. 5(2), 1984; Higham, ACM TOMS 14(4),
 * 1988, the complex variant as in LAPACK zlacn2).
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "sparse_lu_builtin.hpp"

namespace gtlu::detail
{

// The pivot tests rely on strict IEEE 754 arithmetic (see sparse_lu.cpp).
static_assert(std::numeric_limits<double>::is_iec559,
              "the sparse LU kernels need IEEE 754 doubles");
#if defined(__FAST_MATH__) \
    || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#  error "the sparse LU kernels must not be built with -ffast-math"
#endif

template<class T>
concept LuScalar = std::same_as<T, double> || std::same_as<T, Complex>;

/// The scalar operations of the kernels.
template<class T>
struct Arith;

template<>
struct Arith<double>
{
  [[nodiscard]] static double abs(double v) noexcept { return std::abs(v); }
  [[nodiscard]] static double mul(double a, double b) noexcept { return a * b; }
  [[nodiscard]] static double div(double a, double b) noexcept { return a / b; }
  [[nodiscard]] static double conj(double a) noexcept { return a; }
  /// NaN when v is NaN / ±Inf, else 0
  [[nodiscard]] static double poison(double v) noexcept { return v * 0.0; }
  [[nodiscard]] static bool finite(double v) noexcept
  {
    return std::isfinite(v);
  }
  [[nodiscard]] static bool is_zero(double v) noexcept { return v == 0.0; }
  [[nodiscard]] static double scaled(double v, double s) noexcept
  {
    return v * s;
  }
  /// m with the sign of d (-0 included): the perturbed pivot
  [[nodiscard]] static double with_phase_of(double m, double d) noexcept
  {
    return std::copysign(m, d);
  }
  /// x / |x| of the condition estimator (1 for 0)
  [[nodiscard]] static double unit(double v) noexcept
  {
    return v >= 0.0 ? 1.0 : -1.0;
  }
};

template<>
struct Arith<Complex>
{
  [[nodiscard]] static double abs(const Complex& z) noexcept
  {
    const double re = z.real();
    const double im = z.imag();
    const double s = (re * re) + (im * im);
    // inside [2^-1000, 2^1000] the squares neither overflow nor lose the
    // larger part to underflow: sqrt of the rounded sum is within ~1 ulp
    if (s >= 0x1p-1000 && s <= 0x1p+1000) {
      return std::sqrt(s);
    }
    return std::hypot(re, im);  // 0, tiny, huge, NaN / Inf
  }
  [[nodiscard]] static Complex mul(const Complex& a, const Complex& b) noexcept
  {
    return {(a.real() * b.real()) - (a.imag() * b.imag()),
            (a.real() * b.imag()) + (a.imag() * b.real())};
  }
  /// Smith (1962): scale by the larger part of the divisor.
  [[nodiscard]] static Complex div(const Complex& a, const Complex& b) noexcept
  {
    if (std::abs(b.real()) >= std::abs(b.imag())) {
      const double r = b.imag() / b.real();
      const double t = 1.0 / (b.real() + (b.imag() * r));
      return {(a.real() + (a.imag() * r)) * t, (a.imag() - (a.real() * r)) * t};
    }
    const double r = b.real() / b.imag();
    const double t = 1.0 / ((b.real() * r) + b.imag());
    return {((a.real() * r) + a.imag()) * t, ((a.imag() * r) - a.real()) * t};
  }
  [[nodiscard]] static Complex conj(const Complex& a) noexcept
  {
    return {a.real(), -a.imag()};
  }
  [[nodiscard]] static double poison(const Complex& v) noexcept
  {
    return (v.real() * 0.0) + (v.imag() * 0.0);
  }
  [[nodiscard]] static bool finite(const Complex& v) noexcept
  {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
  }
  [[nodiscard]] static bool is_zero(const Complex& v) noexcept
  {
    return v.real() == 0.0 && v.imag() == 0.0;
  }
  [[nodiscard]] static Complex scaled(const Complex& v, double s) noexcept
  {
    return {v.real() * s, v.imag() * s};
  }
  [[nodiscard]] static Complex with_phase_of(double m,
                                             const Complex& d) noexcept
  {
    const double a = abs(d);
    if (!(a > 0.0) || !std::isfinite(a)) {
      return {m, 0.0};
    }
    return {m * (d.real() / a), m * (d.imag() / a)};
  }
  [[nodiscard]] static Complex unit(const Complex& v) noexcept
  {
    const double a = abs(v);
    if (!(a > std::numeric_limits<double>::min())) {
      return {1.0, 0.0};
    }
    return {v.real() / a, v.imag() / a};
  }
};

/// a − b·c, the elimination update
template<LuScalar T>
[[nodiscard]] inline T sub_mul(const T& a, const T& b, const T& c) noexcept
{
  if constexpr (std::same_as<T, double>) {
    return a - (b * c);
  } else {
    return {a.real() - ((b.real() * c.real()) - (b.imag() * c.imag())),
            a.imag() - ((b.real() * c.imag()) + (b.imag() * c.real()))};
  }
}

/// sqrt(eps) = 2^-26 exactly: the static-pivot perturbation (Li & Demmel)
inline constexpr double k_kernel_sqrt_eps = 0x1p-26;

/// `ThresholdLu` with values of type T (and its own row-maximum array:
/// the real kernel reuses `x` for it).
template<LuScalar T>
struct ThresholdWork
{
  IndexVector<Index> prow {};
  IndexVector<Index> pinv {}, lp {}, li {}, up {}, ui {}, mark {}, stack {},
      pstack {}, reach {};
  IndexVector<T> lx {}, ux {}, x {};
  IndexVector<double> row_max {};
  double growth {-1.0};
  double row_growth {-1.0};
  Index row_growth_row {-1};
  Index growth_row {0};
  Index off_preferred {0};
};

/// The numeric object of the builtin backend with values of type T (the
/// members of sparse_lu.cpp's `BuiltinNumeric`, same meaning).
template<LuScalar T>
struct LuNumeric
{
  // the containers first, then the 8-, 4- and 1-byte scalars (no padding)
  IndexVector<T> l {}, u {}, d {}, w {};
  IndexVector<T> b01 {}, b10 {};
  IndexVector<T> tmp {};
  IndexVector<double> r {}, c {}, rs {}, cs {};
  IndexVector<char> blk {};
  ThresholdWork<T> tf {};
  BuiltinRows rows {};
  double tol {1e-12};
  double growth_limit {0.0};
  double growth {-1.0};
  double row_growth {-1.0};
  double pivot_ratio {-1.0};
  double u_threshold {0.1};
  /// Options::threshold_retry_partial; `retried`: the last factor did
  bool retry_partial {true};
  bool retried {false};
  PivotMode mode {PivotMode::relative};
  std::int32_t perturb_limit {0};
  std::int32_t perturbations {0};
  std::int32_t nblocks {0};
  Index row_growth_row {-1};
  bool perturb {false};
  bool threshold {false};
  bool threshold_mode {false};
  bool fallback {false};
  bool fell_back {false};
  bool tf_valid {false};
  bool scaled {false};
};

/// Sizes and options of `f` from the symbolic object (may throw
/// std::bad_alloc; the caller maps it to `out_of_memory`).
template<LuScalar T>
void lu_create(const BuiltinSymbolic& s, const Options& opts, LuNumeric<T>& f)
{
  f.l.assign(s.l_col.size(), T {});
  f.u.assign(s.u_col.size(), T {});
  f.d.assign(s.n, T {});
  f.w.assign(s.n, T {});
  f.tol = opts.pivot_tolerance;
  f.mode = opts.pivot_mode;
  f.growth_limit = opts.growth_limit;
  f.perturb = opts.pivot_perturbation;
  f.perturb_limit = opts.perturbation_limit;
  f.threshold_mode = s.pivoting == Pivoting::threshold;
  f.threshold = f.threshold_mode;
  f.fallback = s.fallback;
  f.u_threshold = opts.threshold_u;
  f.retry_partial = opts.threshold_retry_partial;
  f.scaled = s.scaling != Scaling::none;
  if (f.threshold_mode || f.fallback || f.scaled) {
    f.r.assign(s.n, 1.0);
    f.c.assign(s.n, 1.0);
    f.rs.assign(s.n, 1.0);
    f.cs.assign(s.n, 1.0);
    f.tmp.assign(s.n, T {});
  }
  if (!s.block_start.empty()) {
    f.blk.assign(s.n, 0);
    f.b01.assign(s.n, T {});
    f.b10.assign(s.n, T {});
  }
}

/// The growth record of a factor (as sparse_lu.cpp's `GrowthTrack`).
struct KernelGrowth
{
  double a_max {0.0};
  double u_max {0.0};
  Index u_arg {0};
  double row_max {-1.0};
  Index row_arg {-1};

  void add(Index i, double a_row, double u_row) noexcept
  {
    a_max = std::max(a_max, a_row);
    if (u_row > u_max) {
      u_max = u_row;
      u_arg = i;
    }
    if (a_row > 0.0) {
      if (const double r = u_row / a_row; r > row_max) {
        row_max = r;
        row_arg = i;
      }
    }
  }
  template<LuScalar T>
  void store(LuNumeric<T>& f) const noexcept
  {
    f.growth = a_max > 0.0 ? u_max / a_max : -1.0;
    f.row_growth = row_max;
    f.row_growth_row = row_arg;
  }
};

/// [[a, b], [c, d]] [x; y] = [r; s] by Gaussian elimination with partial
/// pivoting inside the block (the larger |·| of the first column).
template<LuScalar T>
void solve2(T a, T b, T c, T d, T& r, T& s) noexcept
{
  using A = Arith<T>;
  if (A::abs(c) > A::abs(a)) {
    std::swap(a, c);
    std::swap(b, d);
    std::swap(r, s);
  }
  const T m = A::div(c, a);
  const T y = A::div(sub_mul(s, m, r), sub_mul(d, m, b));
  const T x = A::div(sub_mul(r, b, y), a);
  r = x;
  s = y;
}

/// What the block-pivot tests read of one row.
template<LuScalar T>
struct KernelBlockRow
{
  T di {};
  double a_row {0.0};
  double u_row {0.0};
  double poison {0.0};
  /// the largest partial sum of d_i (the roundoff floor's magnitude)
  double dmag {0.0};
  T skipped {};
};

/// Row i of L, D, U with declared 2x2 pairs (see sparse_lu.cpp's
/// `builtin_block_row`).
template<LuScalar T>
KernelBlockRow<T> block_row(const BuiltinSymbolic& s,
                            LuNumeric<T>& f,
                            const T* values,
                            Index i,
                            Index skip) noexcept
{
  using A = Arith<T>;
  T* w = f.w.data();
  const Index* l_col = s.l_col.data();
  const Index* u_col = s.u_col.data();
  T* l = f.l.data();
  T* u = f.u.data();
  const T* d = f.d.data();
  KernelBlockRow<T> r;
  for (Index q = s.a_ptr[i]; q < s.a_ptr[i + 1]; ++q) {
    const T v = values[s.a_pos[q]];
    w[s.a_col[q]] = v;
    r.a_row = std::max(r.a_row, A::abs(v));
    r.poison += A::poison(v);
  }
  r.dmag = A::abs(w[i]);
  const auto eliminate = [&](Index k, const T& lik)
  {
    const Index q0 = s.u_ptr[k] + ((f.blk[k] != 0 && s.u01[k] != 0) ? 1 : 0);
    if (!A::is_zero(lik)) {
      for (Index q = q0; q < s.u_ptr[k + 1]; ++q) {
        w[u_col[q]] = sub_mul(w[u_col[q]], lik, u[q]);
      }
    }
    r.dmag = std::max(r.dmag, A::abs(w[i]));
  };
  for (Index p = s.l_ptr[i]; p < s.l_ptr[i + 1]; ++p) {
    const Index k = l_col[p];
    if (k == skip) {
      r.skipped = w[k];
      r.poison += A::poison(r.skipped);
      l[p] = T {};
      w[k] = T {};
      continue;
    }
    if (f.blk[k] != 0) {
      T lk = w[k];
      T lk1 = w[k + 1];
      solve2<T>(d[k], f.b10[k], f.b01[k], d[k + 1], lk, lk1);  // B^T y = w
      l[p] = lk;
      l[p + 1] = lk1;
      w[k] = T {};
      w[k + 1] = T {};
      eliminate(k, lk);
      eliminate(k + 1, lk1);
      r.poison += A::poison(lk + lk1);
      ++p;
      continue;
    }
    const T lik = A::div(w[k], d[k]);
    l[p] = lik;
    w[k] = T {};
    eliminate(k, lik);
    r.poison += A::poison(lik);
  }
  r.di = w[i];
  f.d[i] = r.di;
  w[i] = T {};
  for (Index q = s.u_ptr[i]; q < s.u_ptr[i + 1]; ++q) {
    const T v = w[u_col[q]];
    u[q] = v;
    w[u_col[q]] = T {};
    r.u_row = std::max(r.u_row, A::abs(v));
    r.poison += A::poison(v);
  }
  return r;
}

/// The static-order factor with declared 2x2 block pairs (see
/// sparse_lu.cpp's `builtin_factor_blocks`; |det B| > tol·s_k·s_{k+1}).
template<LuScalar T>
Status factor_blocks(const BuiltinSymbolic& s,
                     LuNumeric<T>& f,
                     const T* values,
                     Index* index) noexcept
{
  using A = Arith<T>;
  const Index n = s.n;
  T* u = f.u.data();
  T* d = f.d.data();
  const bool growth = f.growth_limit > 0.0;
  KernelGrowth g;
  f.growth = -1.0;
  f.row_growth = -1.0;
  f.row_growth_row = -1;
  f.perturbations = 0;
  f.nblocks = 0;
  std::ranges::fill(f.blk, char {0});
  for (Index i = 0; i < n; ++i) {
    const auto r = block_row<T>(s, f, values, i, -1);
    T di = r.di;
    const double s_i = std::max(r.a_row, r.u_row);
    const double scale = s_i + r.poison;
    if (!A::finite(di) || !(A::abs(di) > f.tol * scale)
        || !(A::abs(di) > k_pivot_roundoff * r.dmag))
    {
      if (s.block_start[i] != 0 && A::finite(di) && std::isfinite(scale)) {
        const auto r2 = block_row<T>(s, f, values, i + 1, i);
        const T b01 = s.u01[i] != 0 ? u[s.u_ptr[i]] : T {};
        const T b10 = r2.skipped;
        const T d1 = r2.di;
        const double s_1 =
            std::max({r2.a_row, r2.u_row, A::abs(b10)}) + r2.poison;
        const T det = sub_mul(A::mul(di, d1), b01, b10);
        if (A::finite(det) && std::isfinite(s_1)
            && A::abs(det) > f.tol * s_i * s_1
            && A::abs(det) > k_pivot_roundoff
                    * std::max(A::abs(di) * A::abs(d1),
                               A::abs(b01) * A::abs(b10)))
        {
          f.blk[i] = 1;
          f.b01[i] = b01;
          f.b10[i] = b10;
          if (s.u01[i] != 0) {
            u[s.u_ptr[i]] = T {};
          }
          ++f.nblocks;
          g.add(i,
                std::max(r.a_row, r2.a_row),
                std::max({A::abs(di),
                          A::abs(d1),
                          A::abs(b01),
                          A::abs(b10),
                          r.u_row,
                          r2.u_row}));
          ++i;
          continue;
        }
      }
      if (f.perturb && A::finite(di) && std::isfinite(scale) && s_i > 0.0
          && f.perturbations < f.perturb_limit)
      {
        di = A::with_phase_of(k_kernel_sqrt_eps * s_i, di);
        d[i] = di;
        ++f.perturbations;
      } else {
        *index = i;
        return A::is_zero(di) ? Status::singular : Status::tiny_pivot;
      }
    }
    g.add(i, r.a_row, std::max(A::abs(di), r.u_row));
  }
  g.store(f);
  if (growth && g.u_max > f.growth_limit * g.a_max) {
    *index = g.u_arg;
    return Status::growth;
  }
  return Status::ok;
}

/// The static-order up-looking factor (see sparse_lu.cpp's
/// `scalar_factor`): `Scaled` multiplies a_ij by rs_i·cs_j.
template<LuScalar T, bool Scaled>
Status scalar_factor(const BuiltinRows& s,
                     Index n,
                     LuNumeric<T>& f,
                     const T* values,
                     Index* index) noexcept
{
  using A = Arith<T>;
  T* w = f.w.data();
  [[maybe_unused]] const double* rs = f.rs.data();
  [[maybe_unused]] const double* cs = f.cs.data();
  const Index* l_col = s.l_col.data();
  const Index* u_col = s.u_col.data();
  T* l = f.l.data();
  T* u = f.u.data();
  T* d = f.d.data();
  const bool relative = f.mode == PivotMode::relative;
  const bool growth = f.growth_limit > 0.0;
  const bool scan = relative || growth;
  KernelGrowth g;
  f.growth = -1.0;
  f.row_growth = -1.0;
  f.row_growth_row = -1;
  f.perturbations = 0;
  for (Index i = 0; i < n; ++i) {
    double a_row = 0.0;
    double u_row = 0.0;
    double poison = 0.0;
    double poison_a = 0.0;
    for (Index q = s.a_ptr[i]; q < s.a_ptr[i + 1]; ++q) {
      const T v = A::scaled(values[s.a_pos[q]],
                            (Scaled ? rs[i] * cs[s.a_col[q]] : 1.0));
      w[s.a_col[q]] = v;
      if (scan) {
        a_row = std::max(a_row, A::abs(v));
        poison_a += A::poison(v);
      }
    }
    poison += poison_a;
    // the largest partial sum of d_i: the roundoff floor's magnitude
    double dmag = A::abs(w[i]);
    for (Index p = s.l_ptr[i]; p < s.l_ptr[i + 1]; ++p) {
      const Index k = l_col[p];
      const T lik = A::div(w[k], d[k]);
      l[p] = lik;
      w[k] = T {};
      if (!A::is_zero(lik)) {
        for (Index q = s.u_ptr[k]; q < s.u_ptr[k + 1]; ++q) {
          w[u_col[q]] = sub_mul(w[u_col[q]], lik, u[q]);
        }
      }
      dmag = std::max(dmag, A::abs(w[i]));
      if (scan) {
        poison += A::poison(lik);
      }
    }
    T di = w[i];
    d[i] = di;
    w[i] = T {};
    for (Index q = s.u_ptr[i]; q < s.u_ptr[i + 1]; ++q) {
      const T v = w[u_col[q]];
      u[q] = v;
      w[u_col[q]] = T {};
      if (scan) {
        u_row = std::max(u_row, A::abs(v));
        poison += A::poison(v);
      }
    }
    const double scale = relative ? std::max(a_row, u_row) + poison : 1.0;
    if (!A::finite(di) || !(A::abs(di) > f.tol * scale)
        || !(A::abs(di) > k_pivot_roundoff * dmag))
    {
      const double s_i = std::max(a_row, u_row);
      if (f.perturb && A::finite(di) && std::isfinite(scale) && s_i > 0.0
          && f.perturbations < f.perturb_limit)
      {
        di = A::with_phase_of(k_kernel_sqrt_eps * s_i, di);
        d[i] = di;
        ++f.perturbations;
      } else {
        *index = i;
        if (std::isnan(poison_a)) {
          return Status::invalid_value;
        }
        return A::is_zero(di) ? Status::singular : Status::tiny_pivot;
      }
    }
    if (scan) {
      g.add(i, a_row, std::max(A::abs(di), u_row));
    }
  }
  if (scan) {
    g.store(f);
  }
  if (growth && g.u_max > f.growth_limit * g.a_max) {
    *index = g.u_arg;
    return Status::growth;
  }
  return Status::ok;
}

/// min_k |d_k| / max_k |d_k| (1 for n = 0; 0 when a pivot is 0)
template<LuScalar T>
[[nodiscard]] double pivot_ratio_of(const IndexVector<T>& d) noexcept
{
  double lo = std::numeric_limits<double>::infinity();
  double hi = 0.0;
  for (const T& v : d) {
    lo = std::min(lo, Arith<T>::abs(v));
    hi = std::max(hi, Arith<T>::abs(v));
  }
  if (hi > 0.0) {
    return lo / hi;
  }
  return d.empty() ? 1.0 : 0.0;
}

template<LuScalar T>
void permute_scales(const BuiltinSymbolic& s, LuNumeric<T>& f) noexcept
{
  for (Index k = 0; k < s.n; ++k) {
    f.rs[k] = f.r[f.threshold ? f.tf.prow[k] : k];
    f.cs[k] = f.c[f.threshold ? s.order.q[k] : k];
  }
}

template<LuScalar T>
Status run_scalar(const BuiltinRows& rows,
                  Index n,
                  LuNumeric<T>& f,
                  const T* values,
                  Index* index) noexcept
{
  return f.scaled ? scalar_factor<T, true>(rows, n, f, values, index)
                  : scalar_factor<T, false>(rows, n, f, values, index);
}

[[nodiscard]] inline Index kernel_threshold_column(const BuiltinSymbolic& s,
                                                   Index k) noexcept
{
  return k >= 0 && k < s.n ? s.order.q[k] : -1;
}

/// 2^-e with amax in [2^(e-1), 2^e); 1 for 0 or a non-finite value.
[[nodiscard]] inline double kernel_pow2_inverse(double amax) noexcept
{
  if (!(amax > 0.0) || !std::isfinite(amax)) {
    return 1.0;
  }
  int e = 0;
  (void)std::frexp(amax, &e);
  return std::ldexp(1.0, -e);
}

/// `detail::equilibrate` on values of type T (|·| the modulus).
template<LuScalar T>
void equilibrate_values(const Pattern& p,
                        const T* values,
                        double* r,
                        double* c) noexcept
{
  using A = Arith<T>;
  const Index n = p.n;
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  for (Index i = 0; i < n; ++i) {
    r[i] = 0.0;
  }
  for (Index j = 0; j < n; ++j) {
    for (Index t = cp[j]; t < cp[j + 1]; ++t) {
      r[ri[t]] = std::max(r[ri[t]], A::abs(values[t]));
    }
  }
  for (Index i = 0; i < n; ++i) {
    r[i] = kernel_pow2_inverse(r[i]);
  }
  for (Index j = 0; j < n; ++j) {
    double m = 0.0;
    for (Index t = cp[j]; t < cp[j + 1]; ++t) {
      m = std::max(m, A::abs(values[t]) * r[ri[t]]);
    }
    c[j] = kernel_pow2_inverse(m);
  }
}

/// Room for `need` more entries in a GP column store (doubling).
template<LuScalar T>
void kernel_reserve_more(IndexVector<Index>& idx,
                         IndexVector<T>& val,
                         Index used,
                         Index need)
{
  if (need <= idx.size() - used) {
    return;
  }
  const auto want = std::max<std::int64_t>(std::int64_t {2} * idx.size(),
                                           std::int64_t {used} + need);
  const auto cap = static_cast<Index>(
      std::min<std::int64_t>(want, std::numeric_limits<Index>::max()));
  if (cap - used < need) {
    throw std::bad_alloc();
  }
  idx.resize(cap);
  val.resize(cap);
}

/// `detail::threshold_factor` (Gilbert–Peierls threshold partial
/// pivoting into the static row layout) on values of type T.
template<LuScalar T>
Status threshold_factor_t(const Pattern& p,
                          const ColumnOrder& order,
                          const T* values,
                          const double* r,
                          const double* c,
                          const ThresholdParams& prm,
                          ThresholdWork<T>& w,
                          BuiltinRows& rows,
                          IndexVector<T>& l,
                          IndexVector<T>& u,
                          IndexVector<T>& d,
                          Index& index) noexcept
{
  using A = Arith<T>;
  try {
    const Index n = p.n;
    const Index nnz = p.nnz();
    if (w.pinv.size() != n) {
      w.prow.assign(n, -1);
      w.pinv.assign(n, -1);
      w.mark.assign(n, -1);
      w.stack.assign(n, 0);
      w.pstack.assign(n, 0);
      w.reach.assign(n, 0);
      w.x.assign(n, T {});
      w.row_max.assign(n, 0.0);
      w.lp.assign(n + 1, 0);
      w.up.assign(n + 1, 0);
      w.li.resize(std::max<Index>(nnz, 1));
      w.lx.resize(std::max<Index>(nnz, 1));
      w.ui.resize(std::max<Index>(nnz, 1));
      w.ux.resize(std::max<Index>(nnz, 1));
    }
    std::ranges::fill(w.pinv, -1);
    std::ranges::fill(w.mark, -1);
    d.resize(n);
    const Index* cp = p.col_ptr.data();
    const Index* ri = p.row_idx.data();
    Index* pinv = w.pinv.data();
    Index* mark = w.mark.data();
    Index* stack = w.stack.data();
    Index* pstack = w.pstack.data();
    Index* reach = w.reach.data();
    T* x = w.x.data();
    Index lnz = 0;
    Index unz = 0;
    w.lp[0] = 0;
    w.up[0] = 0;
    w.off_preferred = 0;
    w.growth = -1.0;
    w.row_growth = -1.0;
    w.row_growth_row = -1;
    const auto fail = [&](Index top, Index k, Status st)
    {
      for (Index t = top; t < n; ++t) {
        x[reach[t]] = T {};
      }
      index = k;
      return st;
    };
    for (Index k = 0; k < n; ++k) {
      const Index j = order.q[k];
      const double cj = c != nullptr ? c[j] : 1.0;
      const Index* lp = w.lp.data();
      const Index* li = w.li.data();
      Index top = n;
      // the reach of A(:, j) in the graph of L (depth-first, topological)
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        if (mark[ri[t]] == k) {
          continue;
        }
        Index head = 0;
        stack[0] = ri[t];
        while (head >= 0) {
          const Index rr = stack[head];
          const Index pp = pinv[rr];
          if (mark[rr] != k) {
            mark[rr] = k;
            pstack[head] = pp >= 0 ? lp[pp] : 0;
          }
          bool pushed = false;
          if (pp >= 0) {
            const Index end = lp[pp + 1];
            for (Index q = pstack[head]; q < end; ++q) {
              const Index r2 = li[q];
              if (mark[r2] == k) {
                continue;
              }
              pstack[head] = q + 1;
              stack[++head] = r2;
              pushed = true;
              break;
            }
          }
          if (!pushed) {
            --head;
            reach[--top] = rr;
          }
        }
      }
      double amax = 0.0;
      double poison_a = 0.0;
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        const T v =
            A::scaled(A::scaled(values[t], r != nullptr ? r[ri[t]] : 1.0), cj);
        x[ri[t]] = v;
        amax = std::max(amax, A::abs(v));
        poison_a += A::poison(v);
      }
      double poison = poison_a;
      const T* lx = w.lx.data();
      for (Index t = top; t < n; ++t) {
        const Index pp = pinv[reach[t]];
        if (pp < 0) {
          continue;
        }
        const T xr = x[reach[t]];
        if (!A::is_zero(xr)) {
          for (Index q = lp[pp]; q < lp[pp + 1]; ++q) {
            x[li[q]] = sub_mul(x[li[q]], lx[q], xr);
          }
        }
      }
      double xmax = 0.0;
      double umax = 0.0;
      Index imax = -1;
      for (Index t = top; t < n; ++t) {
        const Index rr = reach[t];
        const T v = x[rr];
        poison += A::poison(v);
        const double av = A::abs(v);
        if (pinv[rr] >= 0) {
          umax = std::max(umax, av);
        } else if (imax < 0 || av > xmax) {
          xmax = std::max(xmax, av);
          imax = rr;
        }
      }
      if (std::isnan(poison_a)) {
        return fail(top, k, Status::invalid_value);
      }
      if (imax < 0) {
        return fail(top, k, Status::singular);
      }
      Index piv_row = imax;
      if (const Index pref = order.prefer[k]; pref >= 0 && pinv[pref] < 0
          && mark[pref] == k && A::abs(x[pref]) >= prm.u * xmax)
      {
        piv_row = pref;
      }
      if (const Index pref = order.prefer[k];
          piv_row != pref && (pref < 0 || pinv[pref] < 0))
      {
        ++w.off_preferred;
      }
      const T piv = x[piv_row];
      // as sparse_lu_pivoting.cpp's column test (no row test here): the
      // tolerance, the roundoff floor, and element growth when the pivot
      // fails only by the grown entries of U above it
      const double mag = std::max({amax, umax, xmax}) + poison;
      const double scale = prm.relative ? mag : 1.0;
      if (!A::finite(piv) || !(A::abs(piv) > prm.tol * scale)
          || !(A::abs(piv) > k_pivot_roundoff * mag))
      {
        const double a_mag = std::max(amax, xmax) + poison;
        const bool grown = prm.relative && A::finite(piv) && !A::is_zero(piv)
            && A::abs(piv) > prm.tol * a_mag
            && A::abs(piv) > k_pivot_roundoff * a_mag;
        Status st = Status::tiny_pivot;
        if (A::is_zero(piv)) {
          st = Status::singular;
        } else if (grown) {
          st = Status::growth;
        }
        return fail(top, k, st);
      }
      kernel_reserve_more<T>(w.li, w.lx, lnz, n - top);
      kernel_reserve_more<T>(w.ui, w.ux, unz, n - top);
      Index* lio = w.li.data();
      T* lxo = w.lx.data();
      Index* uio = w.ui.data();
      T* uxo = w.ux.data();
      for (Index t = top; t < n; ++t) {
        const Index rr = reach[t];
        const T v = x[rr];
        x[rr] = T {};
        if (pinv[rr] >= 0) {
          uio[unz] = pinv[rr];
          uxo[unz] = v;
          ++unz;
        } else if (rr != piv_row) {
          lio[lnz] = rr;
          lxo[lnz] = A::div(v, piv);
          ++lnz;
        }
      }
      w.lp[k + 1] = lnz;
      w.up[k + 1] = unz;
      d[k] = piv;
      pinv[piv_row] = k;
      w.prow[k] = piv_row;
    }
    // the static row layout of C = P A Q
    auto& a_ptr = rows.a_ptr;
    a_ptr.assign(n + 1, 0);
    for (Index t = 0; t < nnz; ++t) {
      ++a_ptr[pinv[ri[t]] + 1];
    }
    for (Index i = 0; i < n; ++i) {
      a_ptr[i + 1] += a_ptr[i];
    }
    rows.a_col.resize(nnz);
    rows.a_pos.resize(nnz);
    rows.l_ptr.assign(n + 1, 0);
    rows.u_ptr.assign(n + 1, 0);
    for (Index t = 0; t < lnz; ++t) {
      ++rows.l_ptr[pinv[w.li[t]] + 1];
    }
    for (Index t = 0; t < unz; ++t) {
      ++rows.u_ptr[w.ui[t] + 1];
    }
    for (Index i = 0; i < n; ++i) {
      rows.l_ptr[i + 1] += rows.l_ptr[i];
      rows.u_ptr[i + 1] += rows.u_ptr[i];
    }
    rows.l_col.resize(lnz);
    rows.u_col.resize(unz);
    l.resize(lnz);
    u.resize(unz);
    Index* a_next = stack;
    Index* l_next = pstack;
    Index* u_next = reach;
    for (Index i = 0; i < n; ++i) {
      a_next[i] = a_ptr[i];
      l_next[i] = rows.l_ptr[i];
      u_next[i] = rows.u_ptr[i];
    }
    double* row_max = w.row_max.data();
    double a_max = 0.0;
    double u_max = 0.0;
    Index u_arg = 0;
    for (Index k = 0; k < n; ++k) {
      const Index j = order.q[k];
      const double cj = c != nullptr ? c[j] : 1.0;
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        const Index i = pinv[ri[t]];
        const Index at = a_next[i]++;
        rows.a_col[at] = k;
        rows.a_pos[at] = t;
        const double v = A::abs(
            A::scaled(A::scaled(values[t], r != nullptr ? r[ri[t]] : 1.0), cj));
        row_max[i] = std::max(row_max[i], v);
        a_max = std::max(a_max, v);
      }
      for (Index q = w.lp[k]; q < w.lp[k + 1]; ++q) {
        const Index at = l_next[pinv[w.li[q]]]++;
        rows.l_col[at] = k;
        l[at] = w.lx[q];
      }
      for (Index q = w.up[k]; q < w.up[k + 1]; ++q) {
        const Index at = u_next[w.ui[q]]++;
        rows.u_col[at] = k;
        u[at] = w.ux[q];
      }
    }
    for (Index i = 0; i < n; ++i) {
      double u_row = A::abs(d[i]);
      for (Index q = rows.u_ptr[i]; q < rows.u_ptr[i + 1]; ++q) {
        u_row = std::max(u_row, A::abs(u[q]));
      }
      if (u_row > u_max) {
        u_max = u_row;
        u_arg = i;
      }
      if (row_max[i] > 0.0) {
        if (const double ratio = u_row / row_max[i]; ratio > w.row_growth) {
          w.row_growth = ratio;
          w.row_growth_row = i;
        }
      }
      row_max[i] = 0.0;
      stack[i] = 0;
      pstack[i] = 0;
      reach[i] = 0;
    }
    w.growth = a_max > 0.0 ? u_max / a_max : -1.0;
    w.growth_row = u_arg;
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

/// The threshold factor (Pivoting::threshold, or the fallback).
template<LuScalar T>
Status threshold_factor_of(const BuiltinSymbolic& s,
                           LuNumeric<T>& f,
                           const T* values,
                           Index* index) noexcept
{
  f.threshold = true;
  f.tf_valid = false;
  f.perturbations = 0;
  f.nblocks = 0;
  if (f.scaled) {
    equilibrate_values<T>(s.pattern, values, f.r.data(), f.c.data());
  }
  f.retried = false;
  Index k = -1;
  const auto run = [&](double u)
  {
    k = -1;
    const ThresholdParams prm {
        .u = u,
        .tol = f.tol,
        .relative = f.mode == PivotMode::relative,
    };
    auto st = threshold_factor_t<T>(s.pattern,
                                    s.order,
                                    values,
                                    f.scaled ? f.r.data() : nullptr,
                                    f.scaled ? f.c.data() : nullptr,
                                    prm,
                                    f.tf,
                                    f.rows,
                                    f.l,
                                    f.u,
                                    f.d,
                                    k);
    f.growth = f.tf.growth;
    f.row_growth = f.tf.row_growth;
    f.row_growth_row = f.tf.row_growth_row;
    if (st == Status::ok && f.growth_limit > 0.0 && f.growth > f.growth_limit) {
      k = f.tf.growth_row;
      st = Status::growth;
    }
    return st;
  };
  auto st = run(f.u_threshold);
  // Options::threshold_retry_partial (as sparse_lu.cpp): once with u = 1
  if ((st == Status::tiny_pivot || st == Status::growth) && f.retry_partial
      && f.u_threshold < 1.0)
  {
    st = run(1.0);
    f.retried = st == Status::ok;
  }
  if (st != Status::ok) {
    *index = kernel_threshold_column(s, k);
    return st;
  }
  if (f.scaled) {
    permute_scales<T>(s, f);
  }
  f.tf_valid = true;
  f.pivot_ratio = pivot_ratio_of<T>(f.d);
  return Status::ok;
}

[[nodiscard]] constexpr bool kernel_repairable(Status st) noexcept
{
  return st == Status::singular || st == Status::tiny_pivot
      || st == Status::growth;
}

/// The factor entry point (see sparse_lu.cpp's `builtin_factor`).
template<LuScalar T>
Status lu_factor(const BuiltinSymbolic& s,
                 LuNumeric<T>& f,
                 const T* values,
                 Index* index) noexcept
{
  f.pivot_ratio = -1.0;
  f.fell_back = false;
  if (f.threshold_mode) {
    return threshold_factor_of<T>(s, f, values, index);
  }
  if (s.static_ok) {
    f.threshold = false;
    Status st = Status::ok;
    if (!s.block_start.empty()) {
      st = factor_blocks<T>(s, f, values, index);
    } else {
      if (f.scaled) {
        equilibrate_values<T>(s.pattern, values, f.r.data(), f.c.data());
        permute_scales<T>(s, f);
      }
      st = run_scalar<T>(s, s.n, f, values, index);
    }
    if (st == Status::ok) {
      f.pivot_ratio = pivot_ratio_of<T>(f.d);
      return st;
    }
    if (!s.fallback || !kernel_repairable(st)) {
      return st;
    }
  }
  const auto st = threshold_factor_of<T>(s, f, values, index);
  f.fell_back = st == Status::ok;
  return st;
}

/// The refactor entry point (see sparse_lu.cpp's `builtin_refactor`).
template<LuScalar T>
Status lu_refactor(const BuiltinSymbolic& s,
                   LuNumeric<T>& f,
                   const T* values,
                   Index* index) noexcept
{
  if (!f.threshold || !f.tf_valid) {
    return lu_factor<T>(s, f, values, index);
  }
  f.pivot_ratio = -1.0;
  f.fell_back = false;
  if (f.scaled) {
    equilibrate_values<T>(s.pattern, values, f.r.data(), f.c.data());
    permute_scales<T>(s, f);
  }
  Index k = -1;
  const auto st = run_scalar<T>(f.rows, s.n, f, values, &k);
  if (st != Status::ok) {
    f.tf_valid = false;
    if (f.fallback && kernel_repairable(st)) {
      return lu_factor<T>(s, f, values, index);
    }
    *index = kernel_threshold_column(s, k);
    return st;
  }
  f.pivot_ratio = pivot_ratio_of<T>(f.d);
  return Status::ok;
}

/// v or conj(v)
template<bool Conj, LuScalar T>
[[nodiscard]] inline T maybe_conj(const T& v) noexcept
{
  if constexpr (Conj) {
    return Arith<T>::conj(v);
  } else {
    return v;
  }
}

/// L (D + U) x = b in place on the static row structure.
template<LuScalar T>
void solve_rows(const BuiltinRows& s,
                Index n,
                const LuNumeric<T>& f,
                T* b) noexcept
{
  using A = Arith<T>;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const T* l = f.l.data();
  const T* u = f.u.data();
  const T* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    T acc = b[i];
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      acc = sub_mul(acc, l[p], b[l_col[p]]);
    }
    b[i] = acc;
  }
  for (Index i = n; i-- > 0;) {
    T acc = b[i];
    for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
      acc = sub_mul(acc, u[q], b[u_col[q]]);
    }
    b[i] = A::div(acc, d[i]);
  }
}

/// (L (D + U))ᵀ x = b, or ᴴ with `Conj`, in place.
template<bool Conj, LuScalar T>
void solve_rows_transpose(const BuiltinRows& s,
                          Index n,
                          const LuNumeric<T>& f,
                          T* b) noexcept
{
  using A = Arith<T>;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const T* l = f.l.data();
  const T* u = f.u.data();
  const T* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    const T yi = A::div(b[i], maybe_conj<Conj>(d[i]));
    b[i] = yi;
    if (!A::is_zero(yi)) {
      for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
        b[u_col[q]] = sub_mul(b[u_col[q]], maybe_conj<Conj>(u[q]), yi);
      }
    }
  }
  for (Index i = n; i-- > 0;) {
    const T xi = b[i];
    if (!A::is_zero(xi)) {
      for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
        b[l_col[p]] = sub_mul(b[l_col[p]], maybe_conj<Conj>(l[p]), xi);
      }
    }
  }
}

/// `solve_rows` with 2x2 block pivots (sparse_lu.cpp's
/// `builtin_solve_blocks`).
template<LuScalar T>
void solve_blocks(const BuiltinSymbolic& s,
                  const LuNumeric<T>& f,
                  T* b) noexcept
{
  using A = Arith<T>;
  const Index n = s.n;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const T* l = f.l.data();
  const T* u = f.u.data();
  const T* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    T acc = b[i];
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      acc = sub_mul(acc, l[p], b[l_col[p]]);
    }
    b[i] = acc;
  }
  for (Index i = n; i-- > 0;) {
    const bool first = f.blk[i] != 0;
    const Index q0 = u_ptr[i] + ((first && s.u01[i] != 0) ? 1 : 0);
    T acc = b[i];
    for (Index q = q0; q < u_ptr[i + 1]; ++q) {
      acc = sub_mul(acc, u[q], b[u_col[q]]);
    }
    if (i > 0 && f.blk[i - 1] != 0) {
      b[i] = acc;
    } else if (first) {
      T x1 = b[i + 1];
      solve2<T>(d[i], f.b01[i], f.b10[i], d[i + 1], acc, x1);
      b[i] = acc;
      b[i + 1] = x1;
    } else {
      b[i] = A::div(acc, d[i]);
    }
  }
}

/// `solve_rows_transpose` with 2x2 block pivots.
template<bool Conj, LuScalar T>
void solve_transpose_blocks(const BuiltinSymbolic& s,
                            const LuNumeric<T>& f,
                            T* b) noexcept
{
  using A = Arith<T>;
  const Index n = s.n;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const T* l = f.l.data();
  const T* u = f.u.data();
  const T* d = f.d.data();
  const auto scatter = [&](Index i, Index q0, const T& yi)
  {
    if (!A::is_zero(yi)) {
      for (Index q = q0; q < u_ptr[i + 1]; ++q) {
        b[u_col[q]] = sub_mul(b[u_col[q]], maybe_conj<Conj>(u[q]), yi);
      }
    }
  };
  for (Index i = 0; i < n; ++i) {
    if (f.blk[i] != 0) {
      T y0 = b[i];
      T y1 = b[i + 1];
      solve2<T>(maybe_conj<Conj>(d[i]),
                maybe_conj<Conj>(f.b10[i]),
                maybe_conj<Conj>(f.b01[i]),
                maybe_conj<Conj>(d[i + 1]),
                y0,
                y1);  // Bᵀ y = b (Bᴴ)
      b[i] = y0;
      b[i + 1] = y1;
      scatter(i, u_ptr[i] + (s.u01[i] != 0 ? 1 : 0), y0);
      scatter(i + 1, u_ptr[i + 1], y1);
      ++i;
      continue;
    }
    const T yi = A::div(b[i], maybe_conj<Conj>(d[i]));
    b[i] = yi;
    scatter(i, u_ptr[i], yi);
  }
  for (Index i = n; i-- > 0;) {
    const T xi = b[i];
    if (!A::is_zero(xi)) {
      for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
        b[l_col[p]] = sub_mul(b[l_col[p]], maybe_conj<Conj>(l[p]), xi);
      }
    }
  }
}

/// op(A) x = b in place on the factors of `f` (sparse_lu.cpp's
/// `builtin_solve` / `builtin_solve_transpose`; the scales are real, so
/// Aᴴ = C⁻¹ Q (L U)ᴴ P R⁻¹ as for Aᵀ).
template<LuScalar T>
void lu_solve(const BuiltinSymbolic& s,
              LuNumeric<T>& f,
              T* b,
              SolveOp op) noexcept
{
  using A = Arith<T>;
  const Index n = s.n;
  const BuiltinRows& rows =
      f.threshold ? f.rows : static_cast<const BuiltinRows&>(s);
  const Index* prow = f.threshold ? f.tf.prow.data() : nullptr;
  const Index* q = f.threshold ? s.order.q.data() : nullptr;
  if (op == SolveOp::none) {
    if (f.nblocks > 0) {
      solve_blocks<T>(s, f, b);
      return;
    }
    if (!f.threshold && !f.scaled) {
      solve_rows<T>(s, n, f, b);
      return;
    }
    T* y = f.tmp.data();
    for (Index k = 0; k < n; ++k) {
      y[k] = A::scaled(b[prow != nullptr ? prow[k] : k], f.rs[k]);
    }
    solve_rows<T>(rows, n, f, y);
    for (Index k = 0; k < n; ++k) {
      b[q != nullptr ? q[k] : k] = A::scaled(y[k], f.cs[k]);
    }
    return;
  }
  const auto sweep = [&](T* v)
  {
    if (op == SolveOp::conjugate_transpose) {
      solve_rows_transpose<true, T>(rows, n, f, v);
    } else {
      solve_rows_transpose<false, T>(rows, n, f, v);
    }
  };
  if (f.nblocks > 0) {
    if (op == SolveOp::conjugate_transpose) {
      solve_transpose_blocks<true, T>(s, f, b);
    } else {
      solve_transpose_blocks<false, T>(s, f, b);
    }
    return;
  }
  if (!f.threshold && !f.scaled) {
    sweep(b);
    return;
  }
  T* z = f.tmp.data();
  for (Index k = 0; k < n; ++k) {
    z[k] = A::scaled(b[q != nullptr ? q[k] : k], f.cs[k]);
  }
  sweep(z);
  for (Index k = 0; k < n; ++k) {
    b[prow != nullptr ? prow[k] : k] = A::scaled(z[k], f.rs[k]);
  }
}

template<LuScalar T>
[[nodiscard]] std::size_t lu_bytes(const LuNumeric<T>& f) noexcept
{
  return sizeof(f)
      + (sizeof(T)
         * (f.l.capacity() + f.u.capacity() + f.d.capacity() + f.w.capacity()
            + f.b01.capacity() + f.b10.capacity() + f.tmp.capacity()
            + f.tf.lx.capacity() + f.tf.ux.capacity() + f.tf.x.capacity()))
      + (sizeof(double)
         * (f.r.capacity() + f.c.capacity() + f.rs.capacity() + f.cs.capacity()
            + f.tf.row_max.capacity()))
      + (sizeof(Index)
         * (f.tf.prow.capacity() + f.tf.pinv.capacity() + f.tf.lp.capacity()
            + f.tf.li.capacity() + f.tf.up.capacity() + f.tf.ui.capacity()
            + f.tf.mark.capacity() + f.tf.stack.capacity()
            + f.tf.pstack.capacity() + f.tf.reach.capacity()
            + f.rows.a_ptr.capacity() + f.rows.a_col.capacity()
            + f.rows.a_pos.capacity() + f.rows.l_ptr.capacity()
            + f.rows.l_col.capacity() + f.rows.u_ptr.capacity()
            + f.rows.u_col.capacity()))
      + f.blk.capacity();
}

template<LuScalar T>
[[nodiscard]] std::size_t lu_fill(const LuNumeric<T>& f) noexcept
{
  return f.l.std().size() + f.u.std().size() + f.d.std().size();
}

/// r = b − op(A) x, den = |op(A)||x| + |b|; berr = max_i |r_i| / den_i,
/// 0/0 as 0, anything else non-finite as +Inf (Oettli–Prager).
template<LuScalar T>
double residual_berr_t(const Pattern& p,
                       const T* v,
                       const T* x,
                       const T* b,
                       T* r,
                       double* den,
                       SolveOp op) noexcept
{
  using A = Arith<T>;
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  if (op != SolveOp::none) {
    const bool cj = op == SolveOp::conjugate_transpose;
    for (Index j = 0; j < n; ++j) {
      T acc = b[j];
      double mag = A::abs(b[j]);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        const T xi = x[row_idx[q]];
        acc = sub_mul(acc, cj ? A::conj(v[q]) : v[q], xi);
        mag += A::abs(v[q]) * A::abs(xi);
      }
      r[j] = acc;
      den[j] = mag;
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      r[i] = b[i];
      den[i] = A::abs(b[i]);
    }
    for (Index j = 0; j < n; ++j) {
      const T xj = x[j];
      const double axj = A::abs(xj);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        r[row_idx[q]] = sub_mul(r[row_idx[q]], v[q], xj);
        den[row_idx[q]] += A::abs(v[q]) * axj;
      }
    }
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  double berr = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double ri = A::abs(r[i]);
    if (ri == 0.0 && den[i] == 0.0) {
      continue;
    }
    const double q = ri / den[i];
    if (!std::isfinite(q)) {
      return inf;
    }
    berr = std::max(berr, q);
  }
  return berr;
}

/// y = op(A) x.
template<LuScalar T>
void multiply_t(
    const Pattern& p, const T* v, const T* x, T* y, SolveOp op) noexcept
{
  using A = Arith<T>;
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  if (op != SolveOp::none) {
    const bool cj = op == SolveOp::conjugate_transpose;
    for (Index j = 0; j < n; ++j) {
      T acc {};
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        acc = sub_mul(acc, cj ? A::conj(v[q]) : v[q], -x[row_idx[q]]);
      }
      y[j] = acc;
    }
    return;
  }
  std::fill_n(y, n, T {});
  for (Index j = 0; j < n; ++j) {
    const T xj = x[j];
    for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
      y[row_idx[q]] = sub_mul(y[row_idx[q]], v[q], -xj);
    }
  }
}

/// Hager–Higham estimate of ‖A⁻¹‖₁ on the factors through `solve(op, x)`
/// (returns false on a failed solve): Higham's refinement of Hager's
/// method, real (LAPACK dlacn2: sign vectors, the repeated-sign stop) or
/// complex (zlacn2: x_i / |x_i|, conjugate-transpose solves), at most 5
/// iterations, then the alternating test vector.  `x`, `z` of size n.
template<LuScalar T, class Solve>
double norm1_inverse_estimate(std::size_t n,
                              std::vector<T>& x,
                              std::vector<T>& z,
                              std::vector<T>& sgn,
                              const Solve& solve)
{
  using A = Arith<T>;
  constexpr bool is_cplx = std::same_as<T, Complex>;
  constexpr SolveOp adj =
      is_cplx ? SolveOp::conjugate_transpose : SolveOp::transpose;
  const auto norm1 = [](const std::vector<T>& v)
  {
    double s = 0.0;
    for (const T& e : v) {
      s += A::abs(e);
    }
    return s;
  };
  const auto argmax = [&]
  {
    std::size_t j = 0;
    for (std::size_t i = 1; i < n; ++i) {
      if (A::abs(z[i]) > A::abs(z[j])) {
        j = i;
      }
    }
    return j;
  };
  std::ranges::fill(x, T {1.0 / static_cast<double>(n)});
  double est = 0.0;
  if (solve(SolveOp::none, x)) {
    est = norm1(x);
    for (std::size_t i = 0; i < n; ++i) {
      sgn[i] = z[i] = A::unit(x[i]);
    }
    std::size_t j = 0;
    if (n > 1 && solve(adj, z)) {
      j = argmax();
      constexpr int k_max_iter = 5;
      for (int iter = 2; iter <= k_max_iter; ++iter) {
        std::ranges::fill(x, T {});
        x[j] = T {1.0};
        if (!solve(SolveOp::none, x)) {
          break;
        }
        const double e = norm1(x);
        // complex signs: no repeated-sign stop
        const bool same = [&]
        {
          if constexpr (is_cplx) {
            return false;
          } else {
            for (std::size_t i = 0; i < n; ++i) {
              if (A::unit(x[i]) != sgn[i]) {
                return false;
              }
            }
            return true;
          }
        }();
        if (same || !(e > est)) {
          est = std::max(est, e);
          break;
        }
        est = e;
        for (std::size_t i = 0; i < n; ++i) {
          sgn[i] = z[i] = A::unit(x[i]);
        }
        if (!solve(adj, z)) {
          break;
        }
        const std::size_t jlast = j;
        j = argmax();
        if (A::abs(z[jlast]) == A::abs(z[j])) {
          break;
        }
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    x[i] = T {sign
              * (1.0
                 + (static_cast<double>(i)
                    / static_cast<double>(std::max<std::size_t>(n - 1, 1))))};
  }
  if (solve(SolveOp::none, x)) {
    est = std::max(est, 2.0 * norm1(x) / (3.0 * static_cast<double>(n)));
  }
  return est;
}

}  // namespace gtlu::detail
