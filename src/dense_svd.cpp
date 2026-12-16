// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      dense_svd.cpp
 * @brief     One-sided Jacobi SVD (Hestenes 1958; Demmel–Veselić 1992)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the papers cited in dense_svd.hpp; no code of LAPACK
 * (dgesvj), Eigen (JacobiSVD) or any other library was consulted.
 *
 * The working matrix G (p x q, p >= q) starts as A (or A^T when A is
 * wide), scaled by a power of two so max |g_ij| is in [1, 2) (exact).
 * A sweep visits every column pair (i, j), i < j, in row-cyclic order;
 * with alpha = ‖g_i‖², beta = ‖g_j‖², gamma = g_i^T g_j the pair is
 * rotated when |gamma| > tol · ‖g_i‖ ‖g_j‖ (the relative test of
 * Demmel–Veselić) by the plane rotation that zeroes the (i, j) entry of
 * the 2x2 Gram matrix [alpha gamma; gamma beta] (Rutishauser's stable
 * formulas, Golub–Van Loan §8.5.2):
 *
 *   zeta = (beta − alpha) / (2 gamma)
 *   t    = sign(zeta) / (|zeta| + sqrt(1 + zeta²))   (the smaller root)
 *   c    = 1 / sqrt(1 + t²),  s = c t
 *   g_i <- c g_i − s g_j,   g_j <- s g_i + c g_j
 *
 * The same rotation is applied to the columns of V (V starts as I).
 * The two new column norms are summed in the rotation loop itself, so
 * the test of the next pair never reads a drifted norm.  Before each
 * sweep the columns are sorted by decreasing norm (de Rijk).  A sweep
 * without a rotation ends the iteration; then σ_j = ‖g_j‖ (times the
 * scale), u_j = g_j / ‖g_j‖, and V holds the right singular vectors.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/dense_svd.hpp>

namespace gtlu
{

namespace
{

constexpr double svd_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] Error svd_error(Status s, const char* what)
{
  return Error {
      .status = s,
      .col = {},
      .message = what,
  };
}

/// ‖x‖2 without overflow / underflow of the squares: two passes (the
/// max, then the sum of (x_i / max)²).
[[nodiscard]] double safe_norm(std::span<const double> x) noexcept
{
  double mx = 0.0;
  for (const double v : x) {
    mx = std::max(mx, std::abs(v));
  }
  if (mx == 0.0) {
    return 0.0;
  }
  double ssq = 0.0;
  for (const double v : x) {
    const double r = v / mx;
    ssq += r * r;
  }
  return mx * std::sqrt(ssq);
}

/// Column-major p x q working matrix.
struct Columns
{
  std::size_t rows {0};
  std::size_t cols {0};
  std::vector<double> a {};

  [[nodiscard]] std::span<double> col(std::size_t j) noexcept
  {
    return std::span<double>(a).subspan(j * rows, rows);
  }
  [[nodiscard]] std::span<const double> col(std::size_t j) const noexcept
  {
    return std::span<const double>(a).subspan(j * rows, rows);
  }
};

/// x^T y with four independent partial sums (instruction-level
/// parallelism: a single running sum serialises on the add latency).
[[nodiscard]] double dot(std::span<const double> x,
                         std::span<const double> y) noexcept
{
  std::array<double, 4> acc {};
  const std::size_t n = x.size();
  const std::size_t n4 = n - (n % 4);
  for (std::size_t k = 0; k < n4; k += 4) {
    acc[0] += x[k] * y[k];
    acc[1] += x[k + 1] * y[k + 1];
    acc[2] += x[k + 2] * y[k + 2];
    acc[3] += x[k + 3] * y[k + 3];
  }
  for (std::size_t k = n4; k < n; ++k) {
    acc[0] += x[k] * y[k];
  }
  return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

/// Applies the rotation (c, s) to columns x, y in place and returns
/// their new squared norms (two partial sums each, as in `dot`).
[[nodiscard]] std::pair<double, double> rotate(std::span<double> x,
                                               std::span<double> y,
                                               double c,
                                               double s) noexcept
{
  std::array<double, 2> nx {};
  std::array<double, 2> ny {};
  const std::size_t n = x.size();
  for (std::size_t k = 0; k < n; ++k) {
    const double xk = x[k];
    const double yk = y[k];
    const double xn = (c * xk) - (s * yk);
    const double yn = (s * xk) + (c * yk);
    x[k] = xn;
    y[k] = yn;
    nx[k % 2] += xn * xn;
    ny[k % 2] += yn * yn;
  }
  return {nx[0] + nx[1], ny[0] + ny[1]};
}

void rotate_only(std::span<double> x,
                 std::span<double> y,
                 double c,
                 double s) noexcept
{
  for (std::size_t k = 0; k < x.size(); ++k) {
    const double xk = x[k];
    const double yk = y[k];
    x[k] = (c * xk) - (s * yk);
    y[k] = (s * xk) + (c * yk);
  }
}

/// Permutes the columns of `m` (rows x q) to the order `perm` (new
/// column j = old column perm[j]).
void permute_columns(Columns& m,
                     const std::vector<std::size_t>& perm,
                     std::vector<double>& scratch)
{
  if (m.a.empty()) {
    return;
  }
  scratch.resize(m.a.size());
  for (std::size_t j = 0; j < perm.size(); ++j) {
    const auto src = m.col(perm[j]);
    std::ranges::copy(
        src, scratch.begin() + static_cast<std::ptrdiff_t>(j * m.rows));
  }
  m.a.swap(scratch);
}

/// A squared column norm that cannot underflow to a wrong zero: the
/// plain sum when it is comfortably normal, else the scaled two-pass
/// norm squared.
[[nodiscard]] double checked_sq(double plain, std::span<const double> x)
{
  constexpr double tiny = 1e-250;
  if (plain > tiny) {
    return plain;
  }
  const double n = safe_norm(x);
  return n * n;
}

/// Householder QR with column pivoting of g (p x q, p >= q) in place
/// (Golub–Van Loan Alg. 5.4.1, Businger–Golub): R in the upper
/// triangle, the reflector v_k (v_k(k) = 1 implicit) below it, `tau`
/// the scalars of H_k = I − tau_k v_k v_k^T, `cperm` the column order
/// (column k of G P = column cperm[k] of G).  The remaining column
/// norms are recomputed exactly at every step (O(p q²) extra, no
/// downdating cancellation).
void qr_pivoted(Columns& g,
                std::vector<double>& tau,
                std::vector<std::size_t>& cperm)
{
  const std::size_t q = g.cols;
  tau.assign(q, 0.0);
  cperm.resize(q);
  std::ranges::iota(cperm, std::size_t {0});
  for (std::size_t k = 0; k < q; ++k) {
    std::size_t best = k;
    double best_norm = -1.0;
    for (std::size_t c = k; c < q; ++c) {
      const double nc = safe_norm(g.col(c).subspan(k));
      if (nc > best_norm) {
        best_norm = nc;
        best = c;
      }
    }
    if (best != k) {
      std::ranges::swap_ranges(g.col(k), g.col(best));
      std::swap(cperm[k], cperm[best]);
    }
    const auto x = g.col(k).subspan(k);
    const double tail = x.size() > 1 ? safe_norm(x.subspan(1)) : 0.0;
    if (tail == 0.0) {
      continue;  // H_k = I
    }
    const double x0 = x[0];
    const double beta = -std::copysign(std::hypot(x0, tail), x0);
    tau[k] = (beta - x0) / beta;
    const double inv = 1.0 / (x0 - beta);
    for (std::size_t i = 1; i < x.size(); ++i) {
      x[i] *= inv;
    }
    x[0] = beta;
    for (std::size_t c = k + 1; c < q; ++c) {
      const auto y = g.col(c).subspan(k);
      double w = y[0];
      for (std::size_t i = 1; i < y.size(); ++i) {
        w += x[i] * y[i];
      }
      w *= tau[k];
      y[0] -= w;
      for (std::size_t i = 1; i < y.size(); ++i) {
        y[i] -= w * x[i];
      }
    }
  }
}

/// y := Q y = H_0 H_1 ... H_{q−1} y (y of size p), the reflectors of
/// `qr_pivoted`.
void apply_q(const Columns& f,
             const std::vector<double>& tau,
             std::span<double> y) noexcept
{
  for (std::size_t k = tau.size(); k-- > 0;) {
    if (tau[k] == 0.0) {
      continue;
    }
    const auto v = f.col(k).subspan(k);
    const auto z = y.subspan(k);
    double w = z[0];
    for (std::size_t i = 1; i < v.size(); ++i) {
      w += v[i] * z[i];
    }
    w *= tau[k];
    z[0] -= w;
    for (std::size_t i = 1; i < v.size(); ++i) {
      z[i] -= w * v[i];
    }
  }
}

}  // namespace

double DenseSvd::sigma_max() const noexcept
{
  return sigma.empty() ? 0.0 : sigma.front();
}

double DenseSvd::sigma_min() const noexcept
{
  return sigma.empty() ? 0.0 : sigma.back();
}

double DenseSvd::kappa2() const noexcept
{
  if (sigma.empty()) {
    return 1.0;
  }
  if (sigma.back() == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return sigma.front() / sigma.back();
}

double DenseSvd::rank_tolerance() const noexcept
{
  return static_cast<double>(std::max(rows, cols)) * svd_eps * sigma_max();
}

Index DenseSvd::rank(double tol) const noexcept
{
  const double t = tol < 0.0 ? rank_tolerance() : tol;
  Index r = 0;
  for (const double s : sigma) {
    if (s > t) {
      ++r;
    }
  }
  return r;
}

Expected<std::vector<double>> DenseSvd::solve(std::span<const double> b,
                                              double tol) const
{
  const auto m = static_cast<std::size_t>(rows);
  const auto n = static_cast<std::size_t>(cols);
  const std::size_t k = sigma.size();
  if (b.size() != m || u.size() != m * k || v.size() != n * k) {
    return std::unexpected(svd_error(
        Status::invalid, "DenseSvd::solve: needs U, V and b of size rows"));
  }
  const double t = tol < 0.0 ? rank_tolerance() : tol;
  std::vector<double> x(n, 0.0);
  const std::span<const double> us(u);
  const std::span<const double> vs(v);
  for (std::size_t j = 0; j < k; ++j) {
    if (!(sigma[j] > t)) {
      continue;
    }
    const auto uj = us.subspan(j * m, m);
    const double c =
        std::inner_product(uj.begin(), uj.end(), b.begin(), 0.0) / sigma[j];
    const auto vj = vs.subspan(j * n, n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] += c * vj[i];
    }
  }
  return x;
}

Expected<DenseSvd> dense_svd(Index rows,
                             Index cols,
                             std::span<const double> a,
                             const DenseSvdOptions& opts)
{
  if (rows < 0 || cols < 0) {
    return std::unexpected(
        svd_error(Status::invalid, "dense_svd: negative dimension"));
  }
  const auto m = static_cast<std::size_t>(rows);
  const auto n = static_cast<std::size_t>(cols);
  if (a.size() != m * n) {
    return std::unexpected(
        svd_error(Status::invalid, "dense_svd: a.size() != rows * cols"));
  }
  if (!std::isfinite(opts.tolerance) || opts.tolerance < 0.0
      || opts.tolerance >= 1.0 || opts.max_sweeps < 1)
  {
    return std::unexpected(
        svd_error(Status::invalid, "dense_svd: bad options"));
  }

  double amax = 0.0;
  for (const double v : a) {
    if (!std::isfinite(v)) {
      return std::unexpected(
          svd_error(Status::invalid, "dense_svd: NaN or Inf value"));
    }
    amax = std::max(amax, std::abs(v));
  }

  // G = A (tall) or A^T (wide): p x q with p >= q.
  const bool wide = m < n;
  const std::size_t p = wide ? n : m;
  const std::size_t q = wide ? m : n;
  // the right vectors of G are V of A (tall) or U of A (wide)
  const bool want_gv = wide ? opts.compute_u : opts.compute_v;
  const bool want_gu = wide ? opts.compute_v : opts.compute_u;

  DenseSvd out;
  out.rows = rows;
  out.cols = cols;
  out.sigma.assign(q, 0.0);

  // exact power-of-two scaling: max |g_ij| in [1, 2)
  const int expo = amax > 0.0 ? std::ilogb(amax) : 0;

  Columns g {
      .rows = p,
      .cols = q,
      .a = std::vector<double>(p * q),
  };
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < m; ++i) {
      const double v = std::ldexp(a[(j * m) + i], -expo);
      if (wide) {
        g.a[(i * p) + j] = v;  // G = A^T: G(j, i) = A(i, j)
      } else {
        g.a[(j * p) + i] = v;
      }
    }
  }
  // Drmač–Veselić preconditioning: G P = Q R, Jacobi on X = R^T.
  // With X Z = W Σ: G = (Q Z) Σ (P W)^T, so the rotations (Z) give U_G
  // and the normalised columns (W) give V_G, the roles swapped.
  const bool precondition = opts.qr_precondition && q > 1;
  Columns qr_f;
  std::vector<double> qr_tau;
  std::vector<std::size_t> qr_perm;
  if (precondition) {
    qr_pivoted(g, qr_tau, qr_perm);
    Columns x {
        .rows = q,
        .cols = q,
        .a = std::vector<double>(q * q, 0.0),
    };
    for (std::size_t j = 0; j < q; ++j) {  // X(i, j) = R(j, i), i >= j
      for (std::size_t i = j; i < q; ++i) {
        x.a[(j * q) + i] = g.a[(i * p) + j];
      }
    }
    qr_f = std::move(g);
    g = std::move(x);
  }
  const bool acc_rot = precondition ? want_gu : want_gv;
  const bool make_cols = precondition ? want_gv : want_gu;
  const std::size_t gr = g.rows;  // p, or q when preconditioned

  Columns gv {
      .rows = q,
      .cols = q,
      .a = {},
  };
  if (acc_rot) {
    gv.a.assign(q * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
      gv.a[(j * q) + j] = 1.0;
    }
  }

  const double tol = opts.tolerance > 0.0
      ? opts.tolerance
      : static_cast<double>(std::max<std::size_t>(p, 1)) * svd_eps;

  std::vector<double> nsq(q);  // squared column norms
  std::vector<std::size_t> perm(q);
  std::vector<double> sorted(q);
  std::vector<double> scratch;

  bool converged = q <= 1;
  while (!converged && out.sweeps < opts.max_sweeps) {
    // exact norms, then de Rijk's sort by decreasing norm
    for (std::size_t j = 0; j < q; ++j) {
      const double nj = safe_norm(g.col(j));
      nsq[j] = nj * nj;
    }
    std::ranges::iota(perm, std::size_t {0});
    std::ranges::stable_sort(
        perm, [&](std::size_t x, std::size_t y) { return nsq[x] > nsq[y]; });
    if (!std::ranges::is_sorted(perm)) {
      permute_columns(g, perm, scratch);
      if (acc_rot) {
        permute_columns(gv, perm, scratch);
      }
      for (std::size_t j = 0; j < q; ++j) {
        sorted[j] = nsq[perm[j]];
      }
      nsq.swap(sorted);
    }

    ++out.sweeps;
    std::int64_t rotated = 0;
    for (std::size_t i = 0; i + 1 < q; ++i) {
      for (std::size_t j = i + 1; j < q; ++j) {
        const double alpha = nsq[i];
        const double beta = nsq[j];
        if (alpha == 0.0 || beta == 0.0) {
          continue;
        }
        const auto gi = g.col(i);
        const auto gj = g.col(j);
        const double gamma = dot(gi, gj);
        if (!(std::abs(gamma) > tol * std::sqrt(alpha) * std::sqrt(beta))) {
          continue;
        }
        const double zeta = (beta - alpha) / (2.0 * gamma);
        // |zeta| huge (a column at the underflow scale against one of
        // order 1): zeta² would overflow and make t = 0, a rotation that
        // changes nothing, sweep after sweep; t = 1 / (2 zeta) there
        constexpr double zeta_big = 1e100;
        const double t = std::abs(zeta) < zeta_big ? std::copysign(1.0, zeta)
                / (std::abs(zeta) + std::sqrt(1.0 + (zeta * zeta)))
                                                   : 0.5 / zeta;
        const double c = 1.0 / std::sqrt(1.0 + (t * t));
        const double s = c * t;
        const auto [ni, nj] = rotate(gi, gj, c, s);
        nsq[i] = checked_sq(ni, gi);
        nsq[j] = checked_sq(nj, gj);
        if (acc_rot) {
          rotate_only(gv.col(i), gv.col(j), c, s);
        }
        ++rotated;
      }
    }
    out.rotations += rotated;
    converged = rotated == 0;
  }
  if (!converged) {
    return std::unexpected(svd_error(
        Status::failed, "dense_svd: no convergence within max_sweeps"));
  }

  // σ_j = ‖g_j‖, final order non-increasing (a converged sweep did not
  // rotate, so the sort of its start still holds up to the last norms)
  std::vector<double> norm(q);
  for (std::size_t j = 0; j < q; ++j) {
    norm[j] = safe_norm(g.col(j));
  }
  std::ranges::iota(perm, std::size_t {0});
  std::ranges::stable_sort(
      perm, [&](std::size_t x, std::size_t y) { return norm[x] > norm[y]; });
  for (std::size_t j = 0; j < q; ++j) {
    out.sigma[j] = std::ldexp(norm[perm[j]], expo);
  }

  std::vector<double> gu;  // normalised columns, gr x q
  if (make_cols) {
    gu.assign(gr * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
      const double nj = norm[perm[j]];
      if (nj == 0.0) {
        continue;  // zero singular value: zero column
      }
      const auto src = g.col(perm[j]);
      for (std::size_t i = 0; i < gr; ++i) {
        gu[(j * gr) + i] = src[i] / nj;
      }
    }
  }
  std::vector<double> gvs;  // accumulated rotations, q x q
  if (acc_rot) {
    permute_columns(gv, perm, scratch);
    gvs = std::move(gv.a);
  }
  if (precondition) {
    // V_G = P W: row cperm[k] of V_G is row k of W
    std::vector<double> vg;
    if (want_gv) {
      vg.assign(q * q, 0.0);
      for (std::size_t j = 0; j < q; ++j) {
        for (std::size_t k = 0; k < q; ++k) {
          vg[(j * q) + qr_perm[k]] = gu[(j * q) + k];
        }
      }
    }
    // U_G = Q [Z; 0] (p x q)
    std::vector<double> ug;
    if (want_gu) {
      ug.assign(p * q, 0.0);
      for (std::size_t j = 0; j < q; ++j) {
        const auto col = std::span<double>(ug).subspan(j * p, p);
        for (std::size_t k = 0; k < q; ++k) {
          col[k] = gvs[(j * q) + k];
        }
        apply_q(qr_f, qr_tau, col);
      }
    }
    gu = std::move(ug);
    gvs = std::move(vg);
  }
  if (wide) {
    out.u = std::move(gvs);
    out.v = std::move(gu);
  } else {
    out.u = std::move(gu);
    out.v = std::move(gvs);
  }
  return out;
}

}  // namespace gtlu
