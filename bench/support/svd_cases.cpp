// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_cases.cpp
 * @brief     Prescribed-spectrum matrices and reference solvers (see
 *            svd_cases.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from Golub–Van Loan, "Matrix Computations" (4th ed.) and
 * Stewart (1980); no code of LAPACK or any other library consulted.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <utility>

#include "svd_cases.hpp"

namespace gtlu_svd
{

namespace
{

[[nodiscard]] std::size_t sz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// The Householder vector of x (GVL §5.1.2): H x = beta e_1 with
/// H = I − tau v v^T, v_0 = 1; x is overwritten by v (v_0 not stored:
/// x[0] := beta).  Returns tau (0 when x is already a multiple of e_1
/// with a non-negative ... any sign: tau 0 means H = I).
[[nodiscard]] double make_reflector(std::span<double> x) noexcept
{
  double tail = 0.0;
  for (std::size_t i = 1; i < x.size(); ++i) {
    tail = std::hypot(tail, x[i]);
  }
  if (tail == 0.0) {
    return 0.0;  // H = I; R keeps x_0 with its sign
  }
  const double x0 = x[0];
  const double beta = -std::copysign(std::hypot(x0, tail), x0);
  const double tau = (beta - x0) / beta;
  const double inv = 1.0 / (x0 - beta);
  for (std::size_t i = 1; i < x.size(); ++i) {
    x[i] *= inv;
  }
  x[0] = beta;
  return tau;
}

/// y := (I − tau v v^T) y with v = (1, v_tail).
void apply_reflector(std::span<const double> v_tail,
                     double tau,
                     std::span<double> y) noexcept
{
  if (tau == 0.0) {
    return;
  }
  double w = y[0];
  for (std::size_t i = 0; i < v_tail.size(); ++i) {
    w += v_tail[i] * y[i + 1];
  }
  w *= tau;
  y[0] -= w;
  for (std::size_t i = 0; i < v_tail.size(); ++i) {
    y[i + 1] -= w * v_tail[i];
  }
}

[[nodiscard]] std::span<double> col(Dense& d, Index j) noexcept
{
  return std::span<double>(d.a).subspan(sz(j) * sz(d.rows), sz(d.rows));
}

[[nodiscard]] std::span<const double> col(const Dense& d, Index j) noexcept
{
  return std::span<const double>(d.a).subspan(sz(j) * sz(d.rows), sz(d.rows));
}

/// Applies Q of `f` (not Q^T) to y: H_0 H_1 ... H_{k−1} y.
void apply_q(const Qr& f, std::span<double> y)
{
  const auto k = static_cast<Index>(f.tau.size());
  const Index m = f.qr.rows;
  for (Index j = k - 1; j >= 0; --j) {
    const auto c = col(f.qr, j).subspan(sz(j) + 1, sz(m - j - 1));
    apply_reflector(c, f.tau[sz(j)], y.subspan(sz(j)));
  }
}

using RowMap = std::map<Index, double>;

void rotate_maps(RowMap& x, RowMap& y, double c, double s)
{
  RowMap nx;
  RowMap ny;
  auto ix = x.begin();
  auto iy = y.begin();
  while (ix != x.end() || iy != y.end()) {
    Index k = 0;
    double xv = 0.0;
    double yv = 0.0;
    if (iy == y.end() || (ix != x.end() && ix->first < iy->first)) {
      k = ix->first;
      xv = ix->second;
      ++ix;
    } else if (ix == x.end() || iy->first < ix->first) {
      k = iy->first;
      yv = iy->second;
      ++iy;
    } else {
      k = ix->first;
      xv = ix->second;
      yv = iy->second;
      ++ix;
      ++iy;
    }
    const double a = (c * xv) - (s * yv);
    const double b = (s * xv) + (c * yv);
    if (a != 0.0) {
      nx.emplace(k, a);
    }
    if (b != 0.0) {
      ny.emplace(k, b);
    }
  }
  x.swap(nx);
  y.swap(ny);
}

/// `levels` rounds of plane rotations, each on the pairs of a random
/// perfect matching of the rows (random angles): a row is the union of
/// at most 2^levels original rows, so the fill stays bounded (random
/// pairs instead would merge rows transitively, near dense after ~2 n
/// rotations).
void random_rotations(std::vector<RowMap>& rows, int levels, Rng& rng)
{
  const auto n = static_cast<Index>(rows.size());
  if (n < 2) {
    return;
  }
  std::vector<Index> order(sz(n));
  for (int level = 0; level < levels; ++level) {
    std::ranges::iota(order, Index {0});
    for (Index i = n - 1; i > 0; --i) {
      std::swap(order[sz(i)], order[sz(rng.index(i + 1))]);
    }
    for (Index k = 0; k + 1 < n; k += 2) {
      const double theta = 2.0 * std::numbers::pi * rng.unit();
      rotate_maps(rows[sz(order[sz(k)])],
                  rows[sz(order[sz(k + 1)])],
                  std::cos(theta),
                  std::sin(theta));
    }
  }
}

[[nodiscard]] std::vector<RowMap> transpose_maps(
    const std::vector<RowMap>& rows, Index ncols)
{
  std::vector<RowMap> out(sz(ncols));
  for (std::size_t i = 0; i < rows.size(); ++i) {
    for (const auto& [j, v] : rows[i]) {
      out[sz(j)].emplace(static_cast<Index>(i), v);
    }
  }
  return out;
}

[[nodiscard]] SolveReport failed_report(gtlu::Status s)
{
  SolveReport r;
  r.ok = false;
  r.status = s;
  return r;
}

}  // namespace

// ---- dense helpers ----

Dense Dense::zeros(Index m, Index n)
{
  return Dense {
      .rows = m,
      .cols = n,
      .a = std::vector<double>(sz(m) * sz(n), 0.0),
  };
}

Dense Dense::identity(Index n)
{
  Dense d = zeros(n, n);
  for (Index i = 0; i < n; ++i) {
    d(i, i) = 1.0;
  }
  return d;
}

Dense matmul(const Dense& x, const Dense& y)
{
  Dense z = Dense::zeros(x.rows, y.cols);
  for (Index j = 0; j < y.cols; ++j) {
    const auto zj = col(z, j);
    for (Index k = 0; k < x.cols; ++k) {
      const double ykj = y(k, j);
      if (ykj == 0.0) {
        continue;
      }
      const auto xk = col(x, k);
      for (std::size_t i = 0; i < zj.size(); ++i) {
        zj[i] += xk[i] * ykj;
      }
    }
  }
  return z;
}

Dense transpose(const Dense& x)
{
  Dense t = Dense::zeros(x.cols, x.rows);
  for (Index j = 0; j < x.cols; ++j) {
    for (Index i = 0; i < x.rows; ++i) {
      t(j, i) = x(i, j);
    }
  }
  return t;
}

std::vector<double> matvec(const Dense& a,
                           std::span<const double> x,
                           bool trans)
{
  if (trans) {
    std::vector<double> y(sz(a.cols), 0.0);
    for (Index j = 0; j < a.cols; ++j) {
      const auto aj = col(a, j);
      y[sz(j)] = std::inner_product(aj.begin(), aj.end(), x.begin(), 0.0);
    }
    return y;
  }
  std::vector<double> y(sz(a.rows), 0.0);
  for (Index j = 0; j < a.cols; ++j) {
    const auto aj = col(a, j);
    const double xj = x[sz(j)];
    for (std::size_t i = 0; i < y.size(); ++i) {
      y[i] += aj[i] * xj;
    }
  }
  return y;
}

double norm2(std::span<const double> x) noexcept
{
  double mx = 0.0;
  for (const double v : x) {
    mx = std::max(mx, std::abs(v));
  }
  if (mx == 0.0 || !std::isfinite(mx)) {
    return mx;
  }
  double s = 0.0;
  for (const double v : x) {
    s += (v / mx) * (v / mx);
  }
  return mx * std::sqrt(s);
}

double norm_inf(std::span<const double> x) noexcept
{
  double mx = 0.0;
  for (const double v : x) {
    mx = std::max(mx, std::abs(v));
  }
  return mx;
}

double rel_err(std::span<const double> x, std::span<const double> y) noexcept
{
  std::vector<double> d(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    d[i] = x[i] - y[i];
  }
  const double ny = norm2(y);
  return ny > 0.0 ? norm2(d) / ny : norm2(d);
}

double norm1(const Dense& a) noexcept
{
  double mx = 0.0;
  for (Index j = 0; j < a.cols; ++j) {
    double s = 0.0;
    for (const double v : col(a, j)) {
      s += std::abs(v);
    }
    mx = std::max(mx, s);
  }
  return mx;
}

// ---- random numbers ----

std::uint64_t Rng::next() noexcept
{
  // splitmix64 (Steele, Lea and Flood, OOPSLA 2014)
  m_state_ += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = m_state_;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

double Rng::unit() noexcept
{
  constexpr double inv53 = 1.0 / 9007199254740992.0;  // 2^-53
  return static_cast<double>(next() >> 11U) * inv53;
}

double Rng::normal() noexcept
{
  // Box–Muller (Box and Muller, Ann. Math. Stat. 29, 1958)
  if (m_has_spare_) {
    m_has_spare_ = false;
    return m_spare_;
  }
  double u1 = unit();
  while (u1 <= 0.0) {
    u1 = unit();
  }
  const double u2 = unit();
  const double r = std::sqrt(-2.0 * std::log(u1));
  const double t = 2.0 * std::numbers::pi * u2;
  m_spare_ = r * std::sin(t);
  m_has_spare_ = true;
  return r * std::cos(t);
}

Index Rng::index(Index n) noexcept
{
  return static_cast<Index>(unit() * static_cast<double>(n));
}

Dense random_orthogonal(Index n, Rng& rng)
{
  // Q = D H_0 H_1 ... H_{n−2}, H_k a reflector on coordinates k..n−1
  // with a Gaussian vector, D random signs (after Stewart 1980)
  Dense q = Dense::identity(n);
  std::vector<double> w;
  for (Index k = 0; k + 1 < n; ++k) {
    w.assign(sz(n - k), 0.0);
    for (double& x : w) {
      x = rng.normal();
    }
    double ww = 0.0;
    for (const double x : w) {
      ww += x * x;
    }
    if (ww == 0.0) {
      continue;
    }
    // Q := Q H_k: each row r of Q, r_k.. -= 2 (r_k.. · w) / ww · w
    for (Index i = 0; i < n; ++i) {
      double s = 0.0;
      for (Index j = k; j < n; ++j) {
        s += q(i, j) * w[sz(j - k)];
      }
      s *= 2.0 / ww;
      for (Index j = k; j < n; ++j) {
        q(i, j) -= s * w[sz(j - k)];
      }
    }
  }
  for (Index i = 0; i < n; ++i) {
    if (rng.unit() < 0.5) {
      for (Index j = 0; j < n; ++j) {
        q(i, j) = -q(i, j);
      }
    }
  }
  return q;
}

// ---- spectra ----

std::string_view spectrum_name(Spectrum s) noexcept
{
  switch (s) {
    case Spectrum::geometric:
      return "geometric";
    case Spectrum::arithmetic:
      return "arithmetic";
    case Spectrum::one_small:
      return "one_small";
    case Spectrum::one_large:
      return "one_large";
    case Spectrum::two_clusters:
      return "two_clusters";
    case Spectrum::random_log:
      return "random_log";
  }
  return "?";
}

std::optional<Spectrum> parse_spectrum(std::string_view s)
{
  for (const Spectrum x : all_spectra) {
    if (spectrum_name(x) == s) {
      return x;
    }
  }
  return std::nullopt;
}

std::vector<double> make_spectrum(
    Spectrum s, Index k, double kappa, Rng& rng, Index rank)
{
  const Index r = rank < 0 ? k : std::min(rank, k);
  std::vector<double> sig(sz(k), 0.0);
  if (r <= 0) {
    return sig;
  }
  const double lo = 1.0 / kappa;
  const double lk = std::log10(kappa);
  for (Index i = 0; i < r; ++i) {
    const double t = r > 1 ? static_cast<double>(i) / (r - 1) : 0.0;
    double v = 1.0;
    switch (s) {
      case Spectrum::geometric:
        v = std::pow(10.0, -lk * t);
        break;
      case Spectrum::arithmetic:
        v = 1.0 - (t * (1.0 - lo));
        break;
      case Spectrum::one_small:
        v = (i == r - 1 && r > 1) ? lo : 1.0;
        break;
      case Spectrum::one_large:
        v = i == 0 ? 1.0 : lo;
        break;
      case Spectrum::two_clusters:
        v = i < (r + 1) / 2 ? 1.0 : lo;
        break;
      case Spectrum::random_log:
        if (i == 0) {
          v = 1.0;
        } else if (i == r - 1) {
          v = lo;
        } else {
          v = std::pow(10.0, -lk * rng.unit());
        }
        break;
    }
    sig[sz(i)] = v;
  }
  std::ranges::sort(sig, std::greater<> {});
  return sig;
}

Prescribed prescribed_dense(Index m,
                            Index n,
                            std::span<const double> sigma,
                            std::uint64_t seed)
{
  Rng rng(seed);
  Prescribed p;
  p.u = random_orthogonal(m, rng);
  p.v = random_orthogonal(n, rng);
  p.sigma.assign(sigma.begin(), sigma.end());
  const Index k = std::min(m, n);
  // A = sum_l σ_l u_l v_l^T
  p.a = Dense::zeros(m, n);
  for (Index l = 0; l < k; ++l) {
    const double s = sigma[sz(l)];
    if (s == 0.0) {
      continue;
    }
    for (Index j = 0; j < n; ++j) {
      const double f = s * p.v(j, l);
      for (Index i = 0; i < m; ++i) {
        p.a(i, j) += p.u(i, l) * f;
      }
    }
  }
  return p;
}

Sparse prescribed_sparse(std::span<const double> sigma,
                         std::uint64_t seed,
                         int levels)
{
  const auto n = static_cast<Index>(sigma.size());
  Rng rng(seed);
  // a permuted diagonal: Σ P, P a random permutation (Fisher–Yates)
  std::vector<Index> perm(sz(n));
  std::ranges::iota(perm, Index {0});
  for (Index i = n - 1; i > 0; --i) {
    std::swap(perm[sz(i)], perm[sz(rng.index(i + 1))]);
  }
  // the right rotations act on the columns: rotate the rows of A^T
  std::vector<RowMap> cols(sz(n));
  for (Index i = 0; i < n; ++i) {
    if (sigma[sz(i)] != 0.0) {
      cols[sz(perm[sz(i)])].emplace(i, sigma[sz(i)]);
    }
  }
  random_rotations(cols, levels, rng);
  auto rows = transpose_maps(cols, n);
  random_rotations(rows, levels, rng);
  Sparse s {
      .rows = n,
      .cols = n,
      .entries = {},
  };
  for (Index i = 0; i < n; ++i) {
    for (const auto& [j, v] : rows[sz(i)]) {
      s.entries.push_back({
          .row = i,
          .col = j,
          .value = v,
      });
    }
  }
  return s;
}

Dense to_dense(const Sparse& s)
{
  Dense d = Dense::zeros(s.rows, s.cols);
  for (const auto& e : s.entries) {
    d(e.row, e.col) += e.value;
  }
  return d;
}

Sparse to_sparse(const Dense& d)
{
  Sparse s {
      .rows = d.rows,
      .cols = d.cols,
      .entries = {},
  };
  for (Index j = 0; j < d.cols; ++j) {
    for (Index i = 0; i < d.rows; ++i) {
      if (d(i, j) != 0.0) {
        s.entries.push_back({
            .row = i,
            .col = j,
            .value = d(i, j),
        });
      }
    }
  }
  return s;
}

Square to_square(const Sparse& s)
{
  const Index n = s.rows;
  gtlu::RawPatternBuilder pb(n);
  for (const auto& e : s.entries) {
    std::ignore = pb.add(e.row, e.col);
  }
  for (Index i = 0; i < n; ++i) {
    std::ignore = pb.add(i, i);
  }
  gtlu::IndexVector<Index> slot;
  Square q;
  q.pattern = pb.finish(slot);
  q.values.assign(sz(q.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < s.entries.size(); ++k) {
    q.values[sz(slot[static_cast<Index>(k)])] += s.entries[k].value;
  }
  return q;
}

Square to_square(const Dense& d)
{
  return to_square(to_sparse(d));
}

// ---- gtlu solvers ----

gtlu::Options threshold_options()
{
  gtlu::Options o;
  o.pivoting = gtlu::Pivoting::threshold;
  o.pivot_tolerance = 0.0;  // only an exact zero pivot fails
  o.growth_limit = 0.0;
  return o;
}

gtlu::Options perturbation_options()
{
  gtlu::Options o;
  o.pivot_perturbation = true;
  o.refine_max_iter = 3;
  return o;
}

SolveReport lu_solve(const Square& a,
                     std::span<const double> b,
                     const gtlu::Options& opts)
{
  auto sym = gtlu::analyze(gtlu::Backend::builtin, a.pattern, opts);
  if (!sym) {
    return failed_report(sym.error().status);
  }
  gtlu::Numeric lu(*sym);
  const auto f = lu.factor(a.values);
  SolveReport r;
  const auto& st = lu.stats();
  r.perturbations = st.last_perturbations;
  r.threshold_fallbacks = st.last_threshold_fallback;
  r.pivot_ratio = st.last_pivot_ratio;
  r.growth = st.last_growth;
  if (!f) {
    r.status = f.error().status;
    return r;
  }
  r.x.assign(b.begin(), b.end());
  if (auto ok = lu.solve(a.values, r.x); !ok) {
    r.status = ok.error().status;
    r.x.clear();
    return r;
  }
  r.ok = true;
  return r;
}

SolveReport normal_lu_solve(const Dense& a, std::span<const double> b)
{
  const Dense g = matmul(transpose(a), a);
  const auto c = matvec(a, b, /*trans=*/true);
  return lu_solve(to_square(g), c, threshold_options());
}

SolveReport augmented_lu_solve(const Dense& a,
                               std::span<const double> b,
                               double delta,
                               double alpha)
{
  const Index m = a.rows;
  const Index n = a.cols;
  Sparse s {
      .rows = m + n,
      .cols = m + n,
      .entries = {},
  };
  for (Index i = 0; i < m; ++i) {
    s.entries.push_back({.row = i, .col = i, .value = alpha});
  }
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < m; ++i) {
      if (a(i, j) != 0.0) {
        s.entries.push_back({.row = i, .col = m + j, .value = a(i, j)});
        s.entries.push_back({.row = m + j, .col = i, .value = a(i, j)});
      }
    }
    if (delta != 0.0) {
      s.entries.push_back(
          {.row = m + j, .col = m + j, .value = -(delta * delta) / alpha});
    }
  }
  std::vector<double> rhs(sz(m + n), 0.0);
  std::ranges::copy(b, rhs.begin());
  auto r = lu_solve(to_square(s), rhs, threshold_options());
  if (r.ok) {
    r.x.erase(r.x.begin(), r.x.begin() + m);
  }
  return r;
}

// ---- dense QR / Cholesky references ----

Qr householder_qr(const Dense& a, bool pivot)
{
  Qr f;
  f.qr = a;
  const Index m = a.rows;
  const Index n = a.cols;
  const Index k = std::min(m, n);
  f.tau.assign(sz(k), 0.0);
  f.perm.resize(sz(n));
  std::ranges::iota(f.perm, Index {0});
  for (Index j = 0; j < k; ++j) {
    if (pivot) {
      // the remaining column of largest norm (recomputed: exact)
      Index best = j;
      double best_norm = -1.0;
      for (Index c = j; c < n; ++c) {
        const double nc = norm2(col(f.qr, c).subspan(sz(j)));
        if (nc > best_norm) {
          best_norm = nc;
          best = c;
        }
      }
      if (best != j) {
        std::swap_ranges(
            col(f.qr, j).begin(), col(f.qr, j).end(), col(f.qr, best).begin());
        std::swap(f.perm[sz(j)], f.perm[sz(best)]);
      }
    }
    const auto x = col(f.qr, j).subspan(sz(j));
    const double tau = make_reflector(x);
    f.tau[sz(j)] = tau;
    const auto v_tail = std::span<const double>(x).subspan(1);
    for (Index c = j + 1; c < n; ++c) {
      apply_reflector(v_tail, tau, col(f.qr, c).subspan(sz(j)));
    }
  }
  return f;
}

void apply_qt(const Qr& f, std::span<double> b)
{
  const auto k = static_cast<Index>(f.tau.size());
  const Index m = f.qr.rows;
  for (Index j = 0; j < k; ++j) {
    const auto c = col(f.qr, j).subspan(sz(j) + 1, sz(m - j - 1));
    apply_reflector(c, f.tau[sz(j)], b.subspan(sz(j)));
  }
}

std::optional<std::vector<double>> qr_solve(const Dense& a,
                                            std::span<const double> b)
{
  const Index n = a.cols;
  if (a.rows < n) {
    return std::nullopt;
  }
  const Qr f = householder_qr(a, /*pivot=*/false);
  std::vector<double> c(b.begin(), b.end());
  apply_qt(f, c);
  std::vector<double> x(sz(n), 0.0);
  for (Index i = n - 1; i >= 0; --i) {
    double s = c[sz(i)];
    for (Index j = i + 1; j < n; ++j) {
      s -= f.qr(i, j) * x[sz(j)];
    }
    const double d = f.qr(i, i);
    if (d == 0.0) {
      return std::nullopt;
    }
    x[sz(i)] = s / d;
  }
  return x;
}

Index qrcp_rank(const Dense& a, double tol)
{
  const Qr f = householder_qr(a, /*pivot=*/true);
  const Index k = std::min(a.rows, a.cols);
  Index r = 0;
  while (r < k && std::abs(f.qr(r, r)) > tol) {
    ++r;
  }
  return r;
}

std::vector<double> cod_solve(const Dense& a,
                              std::span<const double> b,
                              double tol)
{
  const Index m = a.rows;
  const Index n = a.cols;
  const Qr f = householder_qr(a, /*pivot=*/true);
  const Index k = std::min(m, n);
  Index r = 0;
  while (r < k && std::abs(f.qr(r, r)) > tol) {
    ++r;
  }
  std::vector<double> x(sz(n), 0.0);
  if (r == 0) {
    return x;
  }
  // [R11 R12] (r x n) = [L^T 0] Z^T from the QR of its transpose
  Dense rt = Dense::zeros(n, r);
  for (Index i = 0; i < r; ++i) {
    for (Index j = i; j < n; ++j) {
      rt(j, i) = f.qr(i, j);
    }
  }
  const Qr z = householder_qr(rt, /*pivot=*/false);
  std::vector<double> y(b.begin(), b.end());
  apply_qt(f, y);
  // L^T w = y(0:r), L^T lower triangular with L = upper(z.qr)
  std::vector<double> w(sz(n), 0.0);
  for (Index i = 0; i < r; ++i) {
    double s = y[sz(i)];
    for (Index j = 0; j < i; ++j) {
      s -= z.qr(j, i) * w[sz(j)];
    }
    w[sz(i)] = s / z.qr(i, i);
  }
  apply_q(z, w);  // w := Z [w; 0]
  for (Index c = 0; c < n; ++c) {
    x[sz(f.perm[sz(c)])] = w[sz(c)];
  }
  return x;
}

std::optional<std::vector<double>> cholesky_normal_solve(
    const Dense& a, std::span<const double> b)
{
  const Index n = a.cols;
  Dense g = matmul(transpose(a), a);
  // lower Cholesky in place (GVL Alg. 4.2.1, the gaxpy form)
  for (Index j = 0; j < n; ++j) {
    double d = g(j, j);
    for (Index k = 0; k < j; ++k) {
      d -= g(j, k) * g(j, k);
    }
    if (!(d > 0.0)) {
      return std::nullopt;
    }
    const double ljj = std::sqrt(d);
    g(j, j) = ljj;
    for (Index i = j + 1; i < n; ++i) {
      double s = g(i, j);
      for (Index k = 0; k < j; ++k) {
        s -= g(i, k) * g(j, k);
      }
      g(i, j) = s / ljj;
    }
  }
  auto x = matvec(a, b, /*trans=*/true);
  for (Index i = 0; i < n; ++i) {  // L y = c
    double s = x[sz(i)];
    for (Index k = 0; k < i; ++k) {
      s -= g(i, k) * x[sz(k)];
    }
    x[sz(i)] = s / g(i, i);
  }
  for (Index i = n - 1; i >= 0; --i) {  // L^T x = y
    double s = x[sz(i)];
    for (Index k = i + 1; k < n; ++k) {
      s -= g(k, i) * x[sz(k)];
    }
    x[sz(i)] = s / g(i, i);
  }
  return x;
}

Index pivoted_cholesky_rank(const Dense& g, double tol)
{
  Dense s = g;
  const Index n = g.rows;
  for (Index k = 0; k < n; ++k) {
    Index p = k;
    for (Index i = k + 1; i < n; ++i) {
      if (s(i, i) > s(p, p)) {
        p = i;
      }
    }
    if (!(s(p, p) > tol)) {
      return k;
    }
    if (p != k) {  // symmetric swap of rows / columns k and p
      for (Index i = 0; i < n; ++i) {
        std::swap(s(i, k), s(i, p));
      }
      for (Index j = 0; j < n; ++j) {
        std::swap(s(k, j), s(p, j));
      }
    }
    const double d = s(k, k);
    for (Index j = k + 1; j < n; ++j) {
      const double f = s(k, j) / d;
      for (Index i = k + 1; i < n; ++i) {
        s(i, j) -= s(i, k) * f;
      }
    }
  }
  return n;
}

Dense pseudo_inverse(const gtlu::DenseSvd& svd, double tol)
{
  const Index m = svd.rows;
  const Index n = svd.cols;
  const auto k = static_cast<Index>(svd.sigma.size());
  const double t = tol < 0.0 ? svd.rank_tolerance() : tol;
  Dense p = Dense::zeros(n, m);
  for (Index l = 0; l < k; ++l) {
    const double s = svd.sigma[sz(l)];
    if (!(s > t)) {
      continue;
    }
    for (Index j = 0; j < m; ++j) {
      const double f = svd.u[(sz(l) * sz(m)) + sz(j)] / s;
      for (Index i = 0; i < n; ++i) {
        p(i, j) += svd.v[(sz(l) * sz(n)) + sz(i)] * f;
      }
    }
  }
  return p;
}

double kappa1_from_svd(const Dense& a, const gtlu::DenseSvd& svd)
{
  if (svd.sigma_min() == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return norm1(a) * norm1(pseudo_inverse(svd, 0.0));
}

std::optional<gtlu::DenseSvd> full_svd(const Dense& a)
{
  auto s = gtlu::dense_svd(a.rows,
                           a.cols,
                           a.a,
                           {
                               .compute_u = true,
                               .compute_v = true,
                           });
  if (!s) {
    return std::nullopt;
  }
  return std::move(*s);
}

Sparse make_case(const SvdCase& c, std::vector<double>* sigma)
{
  Rng rng(c.seed ^ 0x5bd1e995ULL);
  auto s = make_spectrum(c.spectrum, c.n, c.kappa, rng, c.rank);
  auto out = prescribed_sparse(s, c.seed, c.levels);
  if (sigma != nullptr) {
    *sigma = std::move(s);
  }
  return out;
}

}  // namespace gtlu_svd
