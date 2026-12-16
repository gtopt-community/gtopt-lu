// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      band_detail.hpp
 * @brief     Internal helpers of the band kernels and the router: scalar
 *            helpers and the Hager–Higham 1-norm estimator
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Not installed: included by band.cpp and band_lu.cpp only.  The
 * estimator follows Higham, "FORTRAN codes for estimating the one-norm
 * of a real or complex matrix", ACM TOMS 14(4), 1988 (Algorithm 4.1
 * and its complex variant), written from the paper.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

namespace gtlu::band_detail
{

using std::size_t;

[[nodiscard]] inline double band_mag(double v) noexcept
{
  return std::abs(v);
}
[[nodiscard]] inline double band_mag(const std::complex<double>& v) noexcept
{
  return std::abs(v);
}
[[nodiscard]] inline double band_conj(double v) noexcept
{
  return v;
}
[[nodiscard]] inline std::complex<double> band_conj(
    const std::complex<double>& v) noexcept
{
  return std::conj(v);
}
[[nodiscard]] inline double band_real(double v) noexcept
{
  return v;
}
[[nodiscard]] inline double band_real(const std::complex<double>& v) noexcept
{
  return v.real();
}
/// z / |z| (1 for z = 0): the "sign" of Higham's complex estimator.
[[nodiscard]] inline double band_sign(double v) noexcept
{
  return v >= 0.0 ? 1.0 : -1.0;
}
[[nodiscard]] inline std::complex<double> band_sign(
    const std::complex<double>& v) noexcept
{
  const double m = std::abs(v);
  return m == 0.0 ? std::complex<double> {1.0, 0.0} : v / m;
}

/// One-norm of a vector.
template<class T>
[[nodiscard]] double band_norm1(std::span<const T> v) noexcept
{
  double s = 0.0;
  for (const T& x : v) {
    s += band_mag(x);
  }
  return s;
}

/// Hager's method as refined by Higham (1988): an estimate of ‖A⁻¹‖1
/// from at most 5 pairs of solves with A and Aᴴ plus one extra solve.
/// `solve(x)` overwrites x by A⁻¹x, `solve_h(x)` by A⁻ᴴx; x, s, z are
/// workspaces of n.
template<class T, class Solve, class SolveH>
[[nodiscard]] double hager_higham(std::span<T> x,
                                  std::span<T> s,
                                  std::span<T> z,
                                  const Solve& solve,
                                  const SolveH& solve_h)
{
  const size_t n = x.size();
  if (n == 0) {
    return 0.0;
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  std::ranges::fill(x, T {inv_n});
  solve(x);
  double est = band_norm1<T>(x);
  for (size_t i = 0; i < n; ++i) {
    s[i] = band_sign(x[i]);
    z[i] = s[i];
  }
  const auto argmax = [&z, n]
  {
    size_t j = 0;
    for (size_t i = 1; i < n; ++i) {
      if (band_mag(z[i]) > band_mag(z[j])) {
        j = i;
      }
    }
    return j;
  };
  if (n > 1) {
    solve_h(z);
    size_t j = argmax();
    constexpr int k_max_iter = 5;
    for (int iter = 2; iter <= k_max_iter; ++iter) {
      std::ranges::fill(x, T {});
      x[j] = T {1.0};
      solve(x);
      const double e = band_norm1<T>(x);
      bool same = true;
      for (size_t i = 0; i < n && same; ++i) {
        same = band_sign(x[i]) == s[i];
      }
      if (same || !(e > est)) {
        est = std::max(est, e);  // converged or cycling
        break;
      }
      est = e;
      for (size_t i = 0; i < n; ++i) {
        s[i] = band_sign(x[i]);
        z[i] = s[i];
      }
      solve_h(z);
      const size_t jlast = j;
      j = argmax();
      if (band_mag(z[jlast]) == band_mag(z[j])) {
        break;  // the same vertex again
      }
    }
  }
  // the alternating vector guards against the estimator's bad cases
  const double denom = static_cast<double>(std::max<size_t>(n - 1, 1));
  for (size_t i = 0; i < n; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    x[i] = T {sign * (1.0 + (static_cast<double>(i) / denom))};
  }
  solve(x);
  est = std::max(est, 2.0 * band_norm1<T>(x) / (3.0 * static_cast<double>(n)));
  return est;
}

}  // namespace gtlu::band_detail
