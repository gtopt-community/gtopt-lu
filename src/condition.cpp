// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      condition.cpp
 * @brief     Condition number estimators (see condition.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the papers cited in condition.hpp (Hager 1984, Higham
 * 1988, Higham–Tisseur 2000, Bischof 1990, Skeel 1979, Higham's
 * "Accuracy and Stability" ch. 7 and 15, Demmel et al. 2006, Golub–
 * Kahan 1965); no code of LAPACK, Eigen or SuiteSparse was read or
 * translated.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/condition.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu
{

namespace
{

constexpr double k_inf = std::numeric_limits<double>::infinity();
constexpr double k_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] std::size_t usize(Index n) noexcept
{
  return static_cast<std::size_t>(std::max<Index>(n, 0));
}

[[nodiscard]] Error invalid_error(std::string message)
{
  return Error {
      .status = Status::invalid,
      .message = std::move(message),
  };
}

/// splitmix64 (Steele, Lea, Flood 2014): a fixed, portable stream for
/// the random ±1 vectors, so every estimate is reproducible.
class SplitMix64
{
public:
  explicit SplitMix64(std::uint64_t seed) noexcept
      : m_state_(seed)
  {
  }
  [[nodiscard]] std::uint64_t next() noexcept
  {
    m_state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = m_state_;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }
  [[nodiscard]] double sign() noexcept
  {
    return (next() >> 63U) != 0 ? -1.0 : 1.0;
  }

private:
  std::uint64_t m_state_;
};

[[nodiscard]] double norm1(std::span<const double> v) noexcept
{
  double s = 0.0;
  for (const double x : v) {
    s += std::abs(x);
  }
  return s;
}

[[nodiscard]] double norm_inf(std::span<const double> v) noexcept
{
  double s = 0.0;
  for (const double x : v) {
    s = std::max(s, std::abs(x));
  }
  return s;
}

[[nodiscard]] double norm2(std::span<const double> v) noexcept
{
  // scaled sum of squares: no overflow for entries near DBL_MAX
  const double big = norm_inf(v);
  if (big == 0.0 || !std::isfinite(big)) {
    return big;
  }
  double s = 0.0;
  for (const double x : v) {
    const double y = x / big;
    s += y * y;
  }
  return big * std::sqrt(s);
}

/// v / xn for ‖x‖ = xn: +Inf for v > 0 over a zero x, 0 for 0 / 0.
[[nodiscard]] double per_norm(double v, double xn) noexcept
{
  if (xn > 0.0) {
    return v / xn;
  }
  return v > 0.0 ? k_inf : 0.0;
}

/// sign(v) with sign(0) = +1 (Hi88, HT00).
[[nodiscard]] double sign_of(double v) noexcept
{
  return v >= 0.0 ? 1.0 : -1.0;
}

/// The first index of the largest |v_i|.
[[nodiscard]] std::size_t arg_abs_max(std::span<const double> v) noexcept
{
  std::size_t j = 0;
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (std::abs(v[i]) > std::abs(v[j])) {
      j = i;
    }
  }
  return j;
}

/// One application of B through the caller's callable, counted; false
/// (with `out.status`) when it failed.
[[nodiscard]] bool apply_counted(const ApplyOperator& apply,
                                 std::span<double> v,
                                 bool transpose,
                                 NormEstimate& out)
{
  const auto st = apply(v, transpose);
  ++out.products;
  if (st != Status::ok) {
    out.status = st;
    return false;
  }
  return true;
}

/// n <= 4: every column of B, the exact 1-norm (HT00 §3 do the same for
/// tiny n; it is also cheaper than the iteration there).
NormEstimate exact_norm1(std::size_t n, const ApplyOperator& apply)
{
  NormEstimate out;
  std::vector<double> e(n, 0.0);
  double best = 0.0;
  bool finite = true;
  for (std::size_t j = 0; j < n; ++j) {
    std::ranges::fill(e, 0.0);
    e[j] = 1.0;
    if (!apply_counted(apply, e, /*transpose=*/false, out)) {
      out.value = best;
      return out;
    }
    const double c = norm1(e);
    finite = finite && std::isfinite(c);
    best = std::isfinite(c) ? std::max(best, c) : k_inf;
  }
  out.value = best;
  out.iterations = 1;
  out.converged = true;
  out.reliable = finite;
  return out;
}

/// Hager's method (Ha84) with Higham's safeguards (Hi88): start at
/// e / n; at each vertex e_j of the unit 1-ball take ξ = sign(B x), the
/// gradient z = B^T ξ, and move to the e_j of the largest |z_j|; stop
/// when the sign pattern repeats, the estimate stops growing, the
/// gradient's maximum stays at the current vertex (a local maximum of
/// the convex function ‖B x‖1), or after `max_iter` vectors.  Last, the
/// extra test vector b_i = (-1)^i (1 + i / (n − 1)) (i from 0), whose
/// 2 ‖B b‖1 / (3 n) = ‖B b‖1 / ‖b‖1 catches the matrices that mislead
/// the ascent through its symmetric start (Hi88 §4).  A failed product
/// ends the ascent with the estimate so far (the extra vector is still
/// tried), `status` the failure.  The same floating-point operations in
/// the same order as gtlu's estimator of before (`Numeric::condest`
/// 0.1.0, fc29cbb's estimate_norm1): bit-identical results.
NormEstimate hager_norm1(std::size_t n,
                         const ApplyOperator& apply,
                         std::int32_t max_iter)
{
  NormEstimate out;
  std::vector<double> x(n, 1.0 / static_cast<double>(n));
  std::vector<double> xi(n, 0.0);
  std::vector<double> z(n, 0.0);
  double est = 0.0;
  bool converged = false;
  out.iterations = 1;
  if (apply_counted(apply, x, /*transpose=*/false, out)) {
    est = norm1(x);
    for (std::size_t i = 0; i < n; ++i) {
      xi[i] = z[i] = sign_of(x[i]);
    }
    if (n == 1) {
      converged = true;  // ‖B‖1 = |b_11| exactly
    } else if (apply_counted(apply, z, /*transpose=*/true, out)) {
      std::size_t j = arg_abs_max(z);
      for (std::int32_t k = 2; k <= max_iter; ++k) {
        out.iterations = k;
        std::ranges::fill(x, 0.0);
        x[j] = 1.0;
        if (!apply_counted(apply, x, /*transpose=*/false, out)) {
          break;
        }
        const double e = norm1(x);
        bool same_signs = true;
        for (std::size_t i = 0; i < n; ++i) {
          same_signs = same_signs && sign_of(x[i]) == xi[i];
        }
        if (same_signs || !(e > est)) {
          // the ascent revisits a sign pattern or cycles
          est = std::max(est, e);
          converged = true;
          break;
        }
        est = e;
        for (std::size_t i = 0; i < n; ++i) {
          xi[i] = z[i] = sign_of(x[i]);
        }
        if (!apply_counted(apply, z, /*transpose=*/true, out)) {
          break;
        }
        const std::size_t jlast = j;
        j = arg_abs_max(z);
        if (std::abs(z[jlast]) == std::abs(z[j])) {
          converged = true;  // the gradient points back at e_j: local max
          break;
        }
      }
    }
  }
  // the extra vector: a lower bound too, ‖b‖1 = 3n / 2
  for (std::size_t i = 0; i < n; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    x[i] = sign
        * (1.0
           + (static_cast<double>(i)
              / static_cast<double>(std::max<std::size_t>(n - 1, 1))));
  }
  bool extra_won = false;
  const auto status = out.status;
  if (apply_counted(apply, x, /*transpose=*/false, out)) {
    const double e = 2.0 * norm1(x) / (3.0 * static_cast<double>(n));
    extra_won = e > est;
    est = std::max(est, e);
  }
  if (status != Status::ok) {
    out.status = status;  // the first failure
  }
  out.value = est;
  out.converged = converged;
  out.reliable =
      converged && !extra_won && std::isfinite(est) && out.status == Status::ok;
  return out;
}

/// Two ±1 columns are parallel when |s^T s'| = n (HT00).
[[nodiscard]] bool parallel(std::span<const double> a,
                            std::span<const double> b) noexcept
{
  double dot = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
  }
  return std::abs(dot) == static_cast<double>(a.size());
}

/// Column j of an n x t column-major block.
[[nodiscard]] std::span<double> col(std::vector<double>& m,
                                    std::size_t n,
                                    std::size_t j) noexcept
{
  return std::span<double>(m).subspan(j * n, n);
}
[[nodiscard]] std::span<const double> ccol(const std::vector<double>& m,
                                           std::size_t n,
                                           std::size_t j) noexcept
{
  return std::span<const double>(m).subspan(j * n, n);
}

/// Higham–Tisseur block 1-norm estimator (HT00, Algorithm 2.4), written
/// from the paper: t test vectors per iteration; X starts with e and
/// t − 1 random ±1 columns (none parallel to another), scaled by 1 / n.
/// Each iteration: Y = B X, est = the largest column 1-norm; stop when
/// it does not grow (k >= 2); S = sign(Y), stop when every column of S
/// is parallel to one of the previous S, otherwise replace the columns
/// parallel to another column of S or of the previous S by random ±1
/// columns; Z = B^T S, h_i = max_j |z_ij|; stop when the largest h is at
/// the best index found so far (k >= 2); otherwise the next X are the
/// unit vectors of the t largest h not used before (stop when the t
/// largest were all used).  At most `max_iter` iterations.
NormEstimate block_norm1(std::size_t n,
                         const ApplyOperator& apply,
                         const NormEstimateOptions& opts)
{
  NormEstimate out;
  const std::size_t t = std::min<std::size_t>(
      n, static_cast<std::size_t>(std::max(opts.block_size, 1)));
  SplitMix64 rng(opts.seed);
  // the attempts of a random resampling before a parallel column is
  // kept (a duplicate only wastes a product; HT00 resample until none)
  constexpr int k_attempts = 64;
  std::vector<double> x(n * t, 0.0);
  std::vector<double> s(n * t, 0.0);
  std::vector<double> s_old(n * t, 0.0);
  std::vector<double> h(n, 0.0);
  std::vector<std::size_t> ind(n, 0);
  std::vector<char> used(n, 0);
  const auto random_col = [&](std::span<double> c)
  {
    for (double& v : c) {
      v = rng.sign();
    }
  };
  // starting block
  std::ranges::fill(col(x, n, 0), 1.0);
  for (std::size_t j = 1; j < t; ++j) {
    const auto cj = col(x, n, j);
    for (int a = 0; a < k_attempts; ++a) {
      random_col(cj);
      bool dup = false;
      for (std::size_t i = 0; i < j && !dup; ++i) {
        dup = parallel(cj, ccol(x, n, i));
      }
      if (!dup) {
        break;
      }
    }
  }
  for (double& v : x) {
    v /= static_cast<double>(n);
  }
  double est = 0.0;
  double est_old = 0.0;
  std::size_t ind_best = n;  // none yet
  std::vector<std::size_t> cur(t, n);  // the index of each unit column
  bool converged = false;
  bool finite = true;
  for (std::int32_t k = 1;; ++k) {
    out.iterations = k;
    // Y = B X, in place in x
    double best = -1.0;
    std::size_t jbest = 0;
    bool ok = true;
    for (std::size_t j = 0; j < t && ok; ++j) {
      const auto cj = col(x, n, j);
      ok = apply_counted(apply, cj, /*transpose=*/false, out);
      if (ok) {
        const double c = norm1(cj);
        if (!std::isfinite(c)) {
          finite = false;
          best = k_inf;
          jbest = j;
          break;
        }
        if (c > best) {
          best = c;
          jbest = j;
        }
      }
    }
    if (!ok) {
      break;
    }
    if (!finite) {
      est = k_inf;
      break;
    }
    est = best;
    if (k >= 2 && est > est_old) {
      ind_best = cur[jbest];
    }
    if (k >= 2 && est <= est_old) {
      est = est_old;
      converged = true;
      break;
    }
    est_old = est;
    if (k > opts.max_iter) {
      break;
    }
    std::swap(s, s_old);
    for (std::size_t q = 0; q < n * t; ++q) {
      s[q] = sign_of(x[q]);
    }
    if (k >= 2) {
      bool all_parallel = true;
      for (std::size_t j = 0; j < t && all_parallel; ++j) {
        bool found = false;
        for (std::size_t i = 0; i < t && !found; ++i) {
          found = parallel(ccol(s, n, j), ccol(s_old, n, i));
        }
        all_parallel = found;
      }
      if (all_parallel) {
        converged = true;
        break;
      }
    }
    if (t > 1) {
      for (std::size_t j = 0; j < t; ++j) {
        const auto cj = col(s, n, j);
        for (int a = 0; a < k_attempts; ++a) {
          bool dup = false;
          for (std::size_t i = 0; i < j && !dup; ++i) {
            dup = parallel(cj, ccol(s, n, i));
          }
          for (std::size_t i = 0; i < t && !dup && k >= 2; ++i) {
            dup = parallel(cj, ccol(s_old, n, i));
          }
          if (!dup) {
            break;
          }
          random_col(cj);
        }
      }
    }
    // Z = B^T S, in place in x (S kept for the next parallel test)
    std::ranges::copy(s, x.begin());
    for (std::size_t j = 0; j < t && ok; ++j) {
      ok = apply_counted(apply, col(x, n, j), /*transpose=*/true, out);
    }
    if (!ok) {
      break;
    }
    for (std::size_t i = 0; i < n; ++i) {
      double m = 0.0;
      for (std::size_t j = 0; j < t; ++j) {
        m = std::max(m, std::abs(x[(j * n) + i]));
      }
      h[i] = m;
    }
    if (k >= 2 && ind_best < n && h[ind_best] >= *std::ranges::max_element(h)) {
      converged = true;  // the gradient's maximum is the best vertex
      break;
    }
    std::ranges::iota(ind, std::size_t {0});
    std::ranges::stable_sort(
        ind, [&](std::size_t a, std::size_t b) { return h[a] > h[b]; });
    if (t > 1) {
      bool all_used = true;
      for (std::size_t j = 0; j < t && all_used; ++j) {
        all_used = used[ind[j]] != 0;
      }
      if (all_used) {
        converged = true;
        break;
      }
    }
    // the next X: the t best unused unit vectors
    std::size_t m = 0;
    std::ranges::fill(x, 0.0);
    for (std::size_t q = 0; q < n && m < t; ++q) {
      const std::size_t i = ind[q];
      if (used[i] != 0 && t > 1) {
        continue;
      }
      x[(m * n) + i] = 1.0;
      cur[m] = i;
      used[i] = 1;
      ++m;
    }
    if (m == 0) {
      converged = true;  // every vertex visited
      break;
    }
    for (std::size_t j = m; j < t; ++j) {
      // fewer fresh vertices than t: repeat the first (costs a product,
      // keeps the block shape)
      std::ranges::copy(ccol(x, n, 0), col(x, n, j).begin());
      cur[j] = cur[0];
    }
  }
  out.value = est;
  out.converged = converged;
  out.reliable = converged && finite && out.status == Status::ok;
  return out;
}

/// The largest singular value of the upper bidiagonal matrix with
/// diagonal `a` (k entries) and superdiagonal `b` (k − 1): bisection
/// with Sturm counts on the 2k x 2k Golub–Kahan tridiagonal of zero
/// diagonal and off-diagonals (a_0, b_0, a_1, b_1, ..., a_{k−1}), whose
/// eigenvalues are ±σ_i (GK65): no squaring, full relative accuracy.
[[nodiscard]] double bidiagonal_sigma_max(std::span<const double> a,
                                          std::span<const double> b) noexcept
{
  const std::size_t k = a.size();
  if (k == 0) {
    return 0.0;
  }
  std::vector<double> e;
  e.reserve((2 * k) - 1);
  for (std::size_t i = 0; i < k; ++i) {
    e.push_back(a[i]);
    if (i + 1 < k) {
      e.push_back(b[i]);
    }
  }
  const std::size_t m = 2 * k;
  double hi = 0.0;  // Gershgorin
  for (std::size_t i = 0; i < m; ++i) {
    const double left = i > 0 ? std::abs(e[i - 1]) : 0.0;
    const double right = i + 1 < m ? std::abs(e[i]) : 0.0;
    hi = std::max(hi, left + right);
  }
  if (hi == 0.0) {
    return 0.0;
  }
  // number of eigenvalues < x
  const auto below = [&](double x)
  {
    std::size_t count = 0;
    double q = -x;
    const double tiny = std::numeric_limits<double>::min() * hi;
    for (std::size_t i = 0; i < m; ++i) {
      if (i > 0) {
        q = -x - ((e[i - 1] * e[i - 1]) / q);
      }
      if (q == 0.0) {
        q = -tiny;
      }
      count += q < 0.0 ? 1 : 0;
    }
    return count;
  };
  double lo = 0.0;
  for (int it = 0; it < 200 && (hi - lo) > 4.0 * k_eps * hi; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (below(mid) == m) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return hi;
}

struct SigmaEstimate
{
  double sigma {0.0};
  bool converged {false};
  std::int32_t products {0};
  Status status {Status::ok};
};

/// σ_max of the n x n operator `apply` (in place, as `ApplyOperator`) by
/// Lanczos bidiagonalisation (GK65) with full reorthogonalisation,
/// at most `steps` diagonal entries, from a random ±1 start: the largest
/// singular value of the bidiagonal B_k = U_k^T M V_k is a lower bound
/// of σ_max(M) that grows with k.  Stops when it moves less than `tol`
/// (relative) or on an invariant subspace (exact).
SigmaEstimate lanczos_sigma_max(std::size_t n,
                                const ApplyOperator& apply,
                                std::int32_t steps,
                                double tol,
                                std::uint64_t seed)
{
  SigmaEstimate out;
  const auto kmax =
      std::min<std::size_t>(n, static_cast<std::size_t>(std::max(steps, 1)));
  std::vector<double> u_basis;
  std::vector<double> v_basis;
  u_basis.reserve(kmax * n);
  v_basis.reserve((kmax + 1) * n);
  std::vector<double> alpha;
  std::vector<double> beta;
  std::vector<double> w(n, 0.0);
  SplitMix64 rng(seed);
  const auto run = [&](std::span<double> v, bool transpose)
  {
    const auto st = apply(v, transpose);
    ++out.products;
    if (st != Status::ok) {
      out.status = st;
      return false;
    }
    return true;
  };
  // two passes of classical Gram–Schmidt against a basis ("twice is
  // enough"), then the norm
  const auto orthogonalise = [&](std::vector<double>& basis)
  {
    const std::size_t cols = basis.size() / n;
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t j = 0; j < cols; ++j) {
        const auto bj = std::span<const double>(basis).subspan(j * n, n);
        const double d =
            std::inner_product(w.begin(), w.end(), bj.begin(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          w[i] -= d * bj[i];
        }
      }
    }
    return norm2(w);
  };
  // v_1: random ±1, unit
  for (double& v : w) {
    v = rng.sign();
  }
  const double w0 = std::sqrt(static_cast<double>(n));
  for (double& v : w) {
    v /= w0;
  }
  v_basis.insert(v_basis.end(), w.begin(), w.end());
  if (!run(w, false)) {
    return out;
  }
  const double a = norm2(w);
  if (!std::isfinite(a)) {
    out.sigma = k_inf;
    return out;
  }
  if (a == 0.0) {
    out.converged = true;  // M v = 0 for a random v: almost surely M = 0
    return out;
  }
  for (double& v : w) {
    v /= a;
  }
  u_basis.insert(u_basis.end(), w.begin(), w.end());
  alpha.push_back(a);
  double theta = a;
  // the breakdown threshold: an invariant subspace, B_k exact
  const double tiny = 64.0 * k_eps;
  while (alpha.size() < kmax) {
    // M^T u_j − α_j v_j
    const std::size_t j = alpha.size() - 1;
    std::ranges::copy(std::span<const double>(u_basis).subspan(j * n, n),
                      w.begin());
    if (!run(w, true)) {
      break;
    }
    const double b = orthogonalise(v_basis);
    if (!std::isfinite(b)) {
      out.sigma = k_inf;
      return out;
    }
    if (b <= tiny * theta) {
      out.converged = true;
      break;
    }
    for (double& v : w) {
      v /= b;
    }
    v_basis.insert(v_basis.end(), w.begin(), w.end());
    beta.push_back(b);
    // M v_{j+1} − β_j u_j
    if (!run(w, false)) {
      break;
    }
    const double a2 = orthogonalise(u_basis);
    if (!std::isfinite(a2)) {
      out.sigma = k_inf;
      return out;
    }
    alpha.push_back(a2 <= tiny * theta ? 0.0 : a2);
    const double next = bidiagonal_sigma_max(alpha, beta);
    const bool still = std::abs(next - theta) <= tol * next;
    theta = std::max(theta, next);
    if (a2 <= tiny * theta) {
      out.converged = true;
      break;
    }
    for (double& v : w) {
      v /= a2;
    }
    u_basis.insert(u_basis.end(), w.begin(), w.end());
    if (still) {
      out.converged = true;
      break;
    }
  }
  if (alpha.size() >= n) {
    out.converged = true;  // a full bidiagonalisation is exact
  }
  out.sigma = theta;
  return out;
}

/// ‖D_l · inv · D_r‖1 with inv = A^-1 (`transpose_inverse` false) or
/// A^-T, D_l / D_r = diag(dl) / diag(dr) (an empty span: identity).
NormEstimate scaled_inverse_norm1(ConditionOperator& op,
                                  bool transpose_inverse,
                                  std::span<const double> dl,
                                  std::span<const double> dr,
                                  const NormEstimateOptions& opts)
{
  const auto scale = [](std::span<double> v, std::span<const double> d)
  {
    for (std::size_t i = 0; i < d.size(); ++i) {
      v[i] *= d[i];
    }
  };
  const ApplyOperator apply = [&](std::span<double> v, bool transpose)
  {
    // B = Dl inv Dr: B v = Dl inv (Dr v); B^T v = Dr inv^T (Dl v)
    scale(v, transpose ? dl : dr);
    const auto st = op.solve(v, transpose != transpose_inverse);
    scale(v, transpose ? dr : dl);
    return st;
  };
  return estimate_norm1(op.size(), apply, opts);
}

[[nodiscard]] NormEstimateOptions norm_options(const CondOptions& o) noexcept
{
  return NormEstimateOptions {
      .method = o.estimator,
      .block_size = o.block_size,
      .max_iter = o.max_iter,
      .seed = o.seed,
  };
}

/// A solve that cannot run (no transpose solve, a bad call) is an error;
/// a numerical failure (singular, tiny pivot, ...) is κ = +Inf.
[[nodiscard]] bool hard_failure(Status st) noexcept
{
  return st == Status::invalid || st == Status::unavailable
      || st == Status::out_of_memory;
}

std::string check_options(const CondOptions& o)
{
  if (o.block_size < 1 || o.block_size > 16) {
    return std::format("condest: block_size {} not in [1, 16]", o.block_size);
  }
  if (o.max_iter < 2 || o.max_iter > 100) {
    return std::format("condest: max_iter {} not in [2, 100]", o.max_iter);
  }
  if (o.lanczos_steps < 2 || o.lanczos_steps > 64) {
    return std::format("condest: lanczos_steps {} not in [2, 64]",
                       o.lanczos_steps);
  }
  if (!std::isfinite(o.lanczos_tol) || o.lanczos_tol < 0.0) {
    return "condest: lanczos_tol must be finite and >= 0";
  }
  return {};
}

/// The finished estimate: κ = num / den, +Inf for a failed solve or an
/// overflow, rcond = 1 / κ.
void finish(CondEstimate& out, const NormEstimate& est, double kappa)
{
  out.solves += est.products;
  if (est.status != Status::ok || !std::isfinite(kappa)) {
    out.kappa = k_inf;
    out.rcond = 0.0;
    out.reliable = false;
    return;
  }
  out.kappa = kappa;
  out.rcond = kappa > 0.0 ? 1.0 / kappa : 1.0;
  out.reliable = est.reliable;
}

Expected<CondEstimate> condest_impl(ConditionOperator& op,
                                    const CondOptions& opts,
                                    std::span<const double> x,
                                    std::span<const double> b)
{
  const Index n = op.size();
  const std::size_t nn = usize(n);
  CondEstimate out {
      .norm = opts.norm,
      .kind = opts.kind,
  };
  if (nn == 0) {
    out.reliable = true;
    return out;
  }
  const auto nopts = norm_options(opts);
  std::vector<double> ones(nn, 1.0);
  std::vector<double> g(nn, 0.0);
  if (opts.kind == CondKind::normwise) {
    if (opts.norm == CondNorm::two) {
      std::vector<double> tmp(nn, 0.0);
      const ApplyOperator prod = [&](std::span<double> v, bool transpose)
      {
        std::ranges::copy(v, tmp.begin());
        op.multiply(tmp, v, transpose);
        return Status::ok;
      };
      const ApplyOperator inv = [&](std::span<double> v, bool transpose)
      { return op.solve(v, transpose); };
      const auto smax = lanczos_sigma_max(
          nn, prod, opts.lanczos_steps, opts.lanczos_tol, opts.seed);
      const auto sinv = lanczos_sigma_max(nn,
                                          inv,
                                          opts.lanczos_steps,
                                          opts.lanczos_tol,
                                          opts.seed ^ 0x5bd1e995ULL);
      if (hard_failure(sinv.status)) {
        return std::unexpected(Error {
            .status = sinv.status,
            .message = "condest: the solve of the operator failed",
        });
      }
      out.products = smax.products;
      out.solves = sinv.products;
      out.norm_a = smax.sigma;
      out.norm_inv = sinv.sigma;
      const double kappa = smax.sigma * sinv.sigma;
      if (sinv.status != Status::ok || !std::isfinite(kappa)) {
        out.kappa = k_inf;
        out.rcond = 0.0;
        return out;
      }
      out.kappa = kappa;
      out.rcond = kappa > 0.0 ? 1.0 / kappa : 1.0;
      out.reliable = smax.converged && sinv.converged;
      return out;
    }
    const bool one = opts.norm == CondNorm::one;
    // ‖A‖1 = max(|A|^T e), ‖A‖∞ = max(|A| e)
    op.abs_multiply(ones, g, /*transpose=*/one);
    out.norm_a = norm_inf(g);
    const auto est = scaled_inverse_norm1(op, !one, {}, {}, nopts);
    if (hard_failure(est.status)) {
      return std::unexpected(Error {
          .status = est.status,
          .message = "condest: the solve of the operator failed",
      });
    }
    out.norm_inv = est.value;
    finish(out, est, out.norm_a * est.value);
    return out;
  }
  // componentwise kinds: ‖ |A^-1| g ‖∞ = ‖ A^-1 diag(g) ‖∞ = ‖ diag(g)
  // A^-T ‖1 for g >= 0 (Hi02 §15.2), with a right factor diag(1 / |x|)
  // for the componentwise number
  std::vector<double> ax(nn, 0.0);
  if (x.empty()) {
    op.abs_multiply(ones, g, /*transpose=*/false);  // Skeel cond(A): g = |A| e
  } else {
    for (std::size_t i = 0; i < nn; ++i) {
      ax[i] = std::abs(x[i]);
    }
    op.abs_multiply(ax, g, /*transpose=*/false);
  }
  if (opts.kind != CondKind::skeel) {
    for (std::size_t i = 0; i < b.size(); ++i) {
      g[i] += std::abs(b[i]);
    }
  }
  std::vector<double> w;
  if (opts.kind == CondKind::componentwise) {
    w.assign(nn, 0.0);
    for (std::size_t i = 0; i < nn; ++i) {
      w[i] = x[i] != 0.0 ? 1.0 / std::abs(x[i]) : 0.0;
    }
  }
  const auto est =
      scaled_inverse_norm1(op, /*transpose_inverse=*/true, g, w, nopts);
  if (hard_failure(est.status)) {
    return std::unexpected(Error {
        .status = est.status,
        .message = "condest: the solve of the operator failed",
    });
  }
  double kappa = est.value;
  if (!x.empty() && opts.kind != CondKind::componentwise) {
    const double xn = norm_inf(x);
    kappa = per_norm(kappa, xn);
  }
  finish(out, est, kappa);
  return out;
}

}  // namespace

// --------------------------------------------------------------------
// operators
// --------------------------------------------------------------------

void CscConditionOperator::multiply(std::span<const double> x,
                                    std::span<double> y,
                                    bool transpose) const
{
  gtlu::multiply(*m_pattern_, m_values_, x, y, transpose);
}

void CscConditionOperator::abs_multiply(std::span<const double> x,
                                        std::span<double> y,
                                        bool transpose) const
{
  const Pattern& p = *m_pattern_;
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  const double* v = m_values_.data();
  if (transpose) {
    for (Index j = 0; j < n; ++j) {
      double acc = 0.0;
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        acc += std::abs(v[q]) * x[static_cast<std::size_t>(row_idx[q])];
      }
      y[static_cast<std::size_t>(j)] = acc;
    }
    return;
  }
  std::ranges::fill(y.first(usize(n)), 0.0);
  for (Index j = 0; j < n; ++j) {
    const double xj = x[static_cast<std::size_t>(j)];
    for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
      y[static_cast<std::size_t>(row_idx[q])] += std::abs(v[q]) * xj;
    }
  }
}

FactorConditionOperator::FactorConditionOperator(
    Numeric& lu, std::span<const double> values) noexcept
    : CscConditionOperator(lu.symbolic()->pattern(), values)
    , m_lu_(&lu)
{
}

Status FactorConditionOperator::solve(std::span<double> x, bool transpose)
{
  const auto r = transpose ? m_lu_->solve_transpose(x) : m_lu_->solve(x);
  return r ? Status::ok : r.error().status;
}

void ScaledConditionOperator::scaled_product(std::span<const double> x,
                                             std::span<double> y,
                                             bool transpose,
                                             bool absolute) const
{
  // R A C x = r .* A (c .* x); (R A C)^T x = c .* A^T (r .* x)
  const auto inner = transpose ? m_r_ : m_c_;
  const auto outer = transpose ? m_c_ : m_r_;
  m_tmp_.resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    m_tmp_[i] = inner[i] * x[i];
  }
  if (absolute) {
    m_base_->abs_multiply(m_tmp_, y, transpose);
  } else {
    m_base_->multiply(m_tmp_, y, transpose);
  }
  for (std::size_t i = 0; i < y.size(); ++i) {
    y[i] *= outer[i];
  }
}

void ScaledConditionOperator::multiply(std::span<const double> x,
                                       std::span<double> y,
                                       bool transpose) const
{
  scaled_product(x, y, transpose, /*absolute=*/false);
}

void ScaledConditionOperator::abs_multiply(std::span<const double> x,
                                           std::span<double> y,
                                           bool transpose) const
{
  scaled_product(x, y, transpose, /*absolute=*/true);
}

Status ScaledConditionOperator::solve(std::span<double> x, bool transpose)
{
  // (R A C)^-1 = C^-1 A^-1 R^-1, (R A C)^-T = R^-1 A^-T C^-1
  const auto first = transpose ? m_c_ : m_r_;
  const auto last = transpose ? m_r_ : m_c_;
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] /= first[i];
  }
  const auto st = m_base_->solve(x, transpose);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] /= last[i];
  }
  return st;
}

// --------------------------------------------------------------------
// names
// --------------------------------------------------------------------

std::string_view norm_estimator_name(NormEstimator e) noexcept
{
  switch (e) {
    case NormEstimator::hager:
      return "hager";
    case NormEstimator::block:
      return "block";
  }
  return "unknown";
}

std::string_view cond_norm_name(CondNorm n) noexcept
{
  switch (n) {
    case CondNorm::one:
      return "one";
    case CondNorm::inf:
      return "inf";
    case CondNorm::two:
      return "two";
  }
  return "unknown";
}

std::string_view cond_kind_name(CondKind k) noexcept
{
  switch (k) {
    case CondKind::normwise:
      return "normwise";
    case CondKind::skeel:
      return "skeel";
    case CondKind::mixed:
      return "mixed";
    case CondKind::componentwise:
      return "componentwise";
  }
  return "unknown";
}

// --------------------------------------------------------------------
// estimators
// --------------------------------------------------------------------

NormEstimate estimate_norm1(Index n,
                            const ApplyOperator& apply,
                            const NormEstimateOptions& opts)
{
  if (n < 0 || !apply) {
    return NormEstimate {.status = Status::invalid};
  }
  const std::size_t nn = usize(n);
  if (nn == 0) {
    return NormEstimate {
        .converged = true,
        .reliable = true,
    };
  }
  const auto max_iter = std::max(opts.max_iter, 2);
  // t = 1 is Hager–Higham (HT00's block algorithm with one vector is
  // Hager's method; Higham's extra vector makes it Hi88's)
  if (opts.method == NormEstimator::hager || opts.block_size <= 1) {
    return hager_norm1(nn, apply, max_iter);
  }
  if (nn <= 4) {
    return exact_norm1(nn, apply);
  }
  auto o = opts;
  o.max_iter = max_iter;
  return block_norm1(nn, apply, o);
}

Expected<CondEstimate> condest(ConditionOperator& op,
                               const CondOptions& opts,
                               std::span<const double> x,
                               std::span<const double> b)
{
  if (auto msg = check_options(opts); !msg.empty()) {
    return std::unexpected(invalid_error(std::move(msg)));
  }
  const std::size_t n = usize(op.size());
  if (opts.kind != CondKind::normwise && opts.norm != CondNorm::inf) {
    return std::unexpected(invalid_error(
        std::format("condest: the {} condition number is an inf-norm "
                    "quantity (Higham, Accuracy and Stability, ch. 7): set "
                    "norm = inf",
                    cond_kind_name(opts.kind))));
  }
  const bool needs_x =
      opts.kind == CondKind::mixed || opts.kind == CondKind::componentwise;
  if ((needs_x && x.size() != n) || (!x.empty() && x.size() != n)
      || (!b.empty() && b.size() != n))
  {
    return std::unexpected(invalid_error(
        std::format("condest: x / b must have n = {} entries ({} needs x)",
                    n,
                    cond_kind_name(opts.kind))));
  }
  if (!opts.equilibrate) {
    return condest_impl(op, opts, x, b);
  }
  auto* csc = dynamic_cast<CscConditionOperator*>(&op);
  if (csc == nullptr) {
    return std::unexpected(invalid_error(
        "condest: equilibrate needs a CscConditionOperator (the scaling "
        "reads the matrix entries)"));
  }
  std::vector<double> r(n, 1.0);
  std::vector<double> c(n, 1.0);
  if (n > 0) {
    detail::equilibrate(
        csc->pattern(), csc->values().data(), r.data(), c.data());
  }
  ScaledConditionOperator scaled(op, r, c);
  // (R A C)(C^-1 x) = R b
  std::vector<double> xs(x.begin(), x.end());
  std::vector<double> bs(b.begin(), b.end());
  for (std::size_t i = 0; i < xs.size(); ++i) {
    xs[i] /= c[i];
  }
  for (std::size_t i = 0; i < bs.size(); ++i) {
    bs[i] *= r[i];
  }
  auto o = opts;
  o.equilibrate = false;
  return condest_impl(scaled, o, xs, bs);
}

namespace
{
/// The LU checks of the `Numeric` overloads: sizes, a factor, a
/// transpose solve.
std::optional<Error> numeric_defect(const Numeric& lu,
                                    std::span<const double> values)
{
  if (!lu.symbolic()
      || std::cmp_not_equal(values.size(), lu.symbolic()->pattern().nnz()))
  {
    return invalid_error("condest: no symbolic / wrong value count");
  }
  if (!lu.factored()) {
    return invalid_error("condest: before a successful factor");
  }
  if (lu.symbolic()->ops()->solve_transpose == nullptr) {
    return Error {
        .status = Status::unavailable,
        .message = std::format("sparse LU {}: no transpose solve (condest)",
                               backend_name(lu.symbolic()->backend())),
    };
  }
  return std::nullopt;
}
}  // namespace

Expected<CondEstimate> condest(Numeric& lu,
                               std::span<const double> values,
                               const CondOptions& opts,
                               std::span<const double> x,
                               std::span<const double> b)
{
  if (auto e = numeric_defect(lu, values)) {
    return std::unexpected(std::move(*e));
  }
  FactorConditionOperator op(lu, values);
  return condest(op, opts, x, b);
}

Expected<double> rcond(Numeric& lu,
                       std::span<const double> values,
                       const CondOptions& opts)
{
  auto r = condest(lu, values, opts);
  if (!r) {
    return std::unexpected(std::move(r.error()));
  }
  return r->rcond;
}

Expected<ForwardErrorBound> forward_error_bound(ConditionOperator& op,
                                                std::span<const double> x,
                                                std::span<const double> b,
                                                const CondOptions& opts)
{
  if (auto msg = check_options(opts); !msg.empty()) {
    return std::unexpected(invalid_error(std::move(msg)));
  }
  const std::size_t n = usize(op.size());
  if (x.size() != n || b.size() != n) {
    return std::unexpected(invalid_error(std::format(
        "forward_error_bound: x and b must have n = {} entries", n)));
  }
  if (opts.equilibrate) {
    return std::unexpected(invalid_error(
        "forward_error_bound: equilibrate does not apply (the bounds of "
        "x are invariant under the row scaling)"));
  }
  ForwardErrorBound out;
  if (n == 0) {
    out.reliable = true;
    return out;
  }
  // r = b − A x, den = |A| |x| + |b|, ω = max |r_i| / den_i
  std::vector<double> r(n, 0.0);
  std::vector<double> den(n, 0.0);
  std::vector<double> ax(n, 0.0);
  op.multiply(x, r, /*transpose=*/false);
  for (std::size_t i = 0; i < n; ++i) {
    r[i] = b[i] - r[i];
    ax[i] = std::abs(x[i]);
  }
  op.abs_multiply(ax, den, /*transpose=*/false);
  double berr = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    den[i] += std::abs(b[i]);
    const double ri = std::abs(r[i]);
    if (ri == 0.0 && den[i] == 0.0) {
      continue;
    }
    const double q = ri / den[i];
    berr = std::isfinite(q) ? std::max(berr, q) : k_inf;
  }
  out.berr = berr;
  const auto nopts = norm_options(opts);
  const double xn = norm_inf(x);
  const auto per_x = [&](double v) { return per_norm(v, xn); };
  bool ok = true;
  const auto take = [&](const NormEstimate& e) -> std::optional<double>
  {
    out.solves += e.products;
    ok = ok && e.reliable;
    if (hard_failure(e.status)) {
      return std::nullopt;
    }
    return e.status == Status::ok ? e.value : k_inf;
  };
  // cond_mixed: ‖ diag(den) A^-T ‖1 / ‖x‖∞
  const auto m = take(
      scaled_inverse_norm1(op, /*transpose_inverse=*/true, den, {}, nopts));
  // cond_comp: ‖ diag(den) A^-T diag(1 / |x|) ‖1
  std::vector<double> w(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    w[i] = x[i] != 0.0 ? 1.0 / std::abs(x[i]) : 0.0;
  }
  const auto c =
      take(scaled_inverse_norm1(op, /*transpose_inverse=*/true, den, w, nopts));
  // Hi02 (7.31): |r| + γ_{n+1} (|A| |x| + |b|), γ_k = k u / (1 − k u)
  const double u = 0.5 * k_eps;
  const double ku = static_cast<double>(n + 1) * u;
  const double gamma = ku < 1.0 ? ku / (1.0 - ku) : k_inf;
  std::vector<double> g(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    g[i] = std::abs(r[i]) + (gamma * den[i]);
  }
  const auto res =
      take(scaled_inverse_norm1(op, /*transpose_inverse=*/true, g, {}, nopts));
  if (!m || !c || !res) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = "forward_error_bound: the solve of the operator failed",
    });
  }
  out.cond_mixed = per_x(*m);
  out.cond_comp = *c;
  out.residual_normwise = per_x(*res);
  out.normwise = berr * out.cond_mixed;
  out.componentwise = berr * out.cond_comp;
  // De06: the bounds are trusted while cond · max(10, sqrt(n)) · eps < 1
  const double trust =
      std::max(10.0, std::sqrt(static_cast<double>(n))) * k_eps;
  out.reliable =
      ok && std::isfinite(out.cond_mixed) && out.cond_mixed * trust < 1.0;
  return out;
}

Expected<ForwardErrorBound> forward_error_bound(Numeric& lu,
                                                std::span<const double> values,
                                                std::span<const double> x,
                                                std::span<const double> b,
                                                const CondOptions& opts)
{
  if (auto e = numeric_defect(lu, values)) {
    return std::unexpected(std::move(*e));
  }
  FactorConditionOperator op(lu, values);
  return forward_error_bound(op, x, b, opts);
}

// --------------------------------------------------------------------
// incremental condition estimation (Bischof 1990)
// --------------------------------------------------------------------

IceEstimate incremental_condition(const TriangularRows& t,
                                  std::span<double> work) noexcept
{
  IceEstimate out;
  const Index n = t.n;
  const std::size_t nn = usize(n);
  if (n < 0 || t.ptr.size() != nn + 1 || work.size() < nn
      || (!t.diag.empty() && t.diag.size() != nn))
  {
    return out;
  }
  if (nn == 0) {
    return IceEstimate {.sigma_min = 1.0, .sigma_max = 1.0, .kappa = 1.0};
  }
  const auto last = static_cast<std::size_t>(t.ptr[nn]);
  if (t.ptr[0] != 0 || t.cols.size() < last || t.values.size() < last) {
    return out;
  }
  // T grows one row at a time: upper triangular from the last row up
  // (T̂ = [γ uᵀ; 0 T]), lower from the first down (T̂ = [T 0; uᵀ γ]).
  // With y = T^-1 x for a unit x (an approximate right singular vector
  // of σ_min), the grown x̂ = (s x, c) has ŷ = (s y, (c − s α) / γ),
  // α = uᵀ y; s, c maximise ‖ŷ‖² = s² N + (c − s α)² / γ², N = ‖y‖²,
  // i.e. the dominant eigenvector of [[N γ² + α², −α], [−α, 1]] (scaled
  // by γ²).  σ_min(T̂) <= 1 / ‖ŷ‖ (Bi90).
  //
  // y is stored as y_i = scale · work[i] (scaling all of y by s is one
  // multiply); entries outside [live_lo, live_hi) are zero (s = 0 drops
  // the old vector in O(1)).
  double scale = 1.0;
  double nsq = 0.0;  // N = ‖y‖²
  double smax = 0.0;
  std::size_t live_lo = t.upper ? nn : 0;
  std::size_t live_hi = t.upper ? nn : 0;
  for (std::size_t step = 0; step < nn; ++step) {
    const std::size_t i = t.upper ? nn - 1 - step : step;
    double dot = 0.0;
    const double gamma = t.diag.empty() ? 1.0 : t.diag[i];
    double row_sq = gamma * gamma;
    const auto p0 = static_cast<std::size_t>(t.ptr[i]);
    const auto p1 = static_cast<std::size_t>(t.ptr[i + 1]);
    for (std::size_t p = p0; p < p1; ++p) {
      const auto j = static_cast<std::size_t>(t.cols[p]);
      const double v = t.values[p];
      row_sq += v * v;
      if (j >= live_lo && j < live_hi) {
        dot += v * work[j];
      }
    }
    smax = std::max(smax, std::sqrt(row_sq));
    const double alpha = scale * dot;
    if (gamma == 0.0 || !std::isfinite(gamma) || !std::isfinite(alpha)) {
      out.sigma_min = 0.0;
      out.sigma_max = smax;
      out.kappa = k_inf;
      return out;
    }
    const double pp = (nsq * gamma * gamma) + (alpha * alpha);
    const double qq = -alpha;
    const double lam = (0.5 * (pp + 1.0)) + std::hypot(0.5 * (pp - 1.0), qq);
    // eigenvector: (λ − r, q) or (q, λ − p), the larger one
    double s = lam - 1.0;
    double c = qq;
    if (std::abs(qq) + std::abs(lam - pp) > std::abs(s) + std::abs(c)) {
      s = qq;
      c = lam - pp;
    }
    const double len = std::hypot(s, c);
    if (len == 0.0 || !std::isfinite(len)) {
      s = 0.0;
      c = 1.0;
    } else {
      s /= len;
      c /= len;
    }
    const double yi = (c - (s * alpha)) / gamma;
    nsq = (s * s * nsq) + (yi * yi);
    if (!std::isfinite(nsq)) {
      out.sigma_min = 0.0;
      out.sigma_max = smax;
      out.kappa = k_inf;
      return out;
    }
    if (s == 0.0 || live_lo == live_hi) {
      // the old vector is dropped: y = e_i yi
      live_lo = i;
      live_hi = i + 1;
      scale = 1.0;
      work[i] = yi;
      continue;
    }
    scale *= s;
    if (std::abs(scale) < 0x1p-500) {
      // fold the scale back into the live entries (rare: s ~ 1 unless
      // the new row dominates)
      for (std::size_t j = live_lo; j < live_hi; ++j) {
        work[j] *= scale;
      }
      scale = 1.0;
    }
    work[i] = yi / scale;
    if (t.upper) {
      live_lo = i;
    } else {
      live_hi = i + 1;
    }
  }
  out.sigma_min = 1.0 / std::sqrt(nsq);
  out.sigma_max = smax;
  out.kappa = smax * std::sqrt(nsq);
  return out;
}

}  // namespace gtlu
