// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      partial_svd.cpp
 * @brief     Golub–Kahan–Lanczos bidiagonalisation for the extreme
 *            singular values (Golub–Kahan 1965; Golub–Van Loan §10.4;
 *            Larsen 1998, paper only)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the papers cited in partial_svd.hpp; no code of PROPACK,
 * ARPACK, LAPACK or any other library was consulted.
 *
 * Step k (v_1 random, unit; u_1 = M v_1 / α_1):
 *
 *   r       = M^T u_k − α_k v_k,  reorthogonalised against v_1..v_k
 *   β_k     = ‖r‖,               v_{k+1} = r / β_k
 *   p       = M v_{k+1} − β_k u_k, reorthogonalised against u_1..u_k
 *   α_{k+1} = ‖p‖,               u_{k+1} = p / α_{k+1}
 *
 * B_k (k x k, α on the diagonal, β_1..β_{k−1} above it) satisfies
 * M V_k = U_k B_k and M^T U_k = V_k B_k^T + β_k v_{k+1} e_k^T; with
 * B_k = P Θ Q^T the Ritz triple (θ_1, U_k p_1, V_k q_1) has the
 * residual ‖M^T U_k p_1 − θ_1 V_k q_1‖ = β_k |e_k^T p_1|, the stopping
 * test.  A breakdown (β_k or α_{k+1} at the rounding level of θ_1) means
 * an invariant subspace: the Ritz values of B_k are then singular values
 * of M, the iteration stops converged.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include <gtlu/dense_svd.hpp>
#include <gtlu/partial_svd.hpp>

namespace gtlu
{

namespace
{

[[nodiscard]] Error lanczos_error(Status s, const char* what)
{
  return Error {
      .status = s,
      .col = {},
      .message = what,
  };
}

/// splitmix64 (Steele, Lea and Flood, OOPSLA 2014): a fixed stream,
/// identical on every standard library.
class SplitMix
{
public:
  explicit SplitMix(std::uint64_t seed) noexcept
      : m_state_(seed)
  {
  }
  /// uniform in [-1, 1)
  [[nodiscard]] double uniform() noexcept
  {
    m_state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = m_state_;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    constexpr double inv53 = 1.0 / 9007199254740992.0;  // 2^-53
    return (2.0 * static_cast<double>(z >> 11U) * inv53) - 1.0;
  }

private:
  std::uint64_t m_state_;
};

[[nodiscard]] double norm2(std::span<const double> x) noexcept
{
  double mx = 0.0;
  for (const double v : x) {
    mx = std::max(mx, std::abs(v));
  }
  if (mx == 0.0 || !std::isfinite(mx)) {
    return mx;
  }
  double ssq = 0.0;
  for (const double v : x) {
    const double r = v / mx;
    ssq += r * r;
  }
  return mx * std::sqrt(ssq);
}

void scale(std::span<double> x, double s) noexcept
{
  for (double& v : x) {
    v *= s;
  }
}

/// r -= sum_w (w^T r) w over the orthonormal `basis`, twice (classical
/// Gram–Schmidt, "twice is enough").
void reorthogonalise(const std::vector<std::vector<double>>& basis,
                     std::span<double> r)
{
  for (int pass = 0; pass < 2; ++pass) {
    for (const auto& w : basis) {
      const double c = std::inner_product(w.begin(), w.end(), r.begin(), 0.0);
      for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] -= c * w[i];
      }
    }
  }
}

struct Ritz
{
  double theta {0.0};
  double last_p {0.0};  ///< e_k^T p_1
};

/// The largest singular value of the k x k upper bidiagonal B_k and the
/// last entry of its left singular vector.
[[nodiscard]] Expected<Ritz> top_ritz(const std::vector<double>& alpha,
                                      const std::vector<double>& beta,
                                      std::size_t k)
{
  std::vector<double> b(k * k, 0.0);
  for (std::size_t i = 0; i < k; ++i) {
    b[(i * k) + i] = alpha[i];
    if (i + 1 < k) {
      b[((i + 1) * k) + i] = beta[i];
    }
  }
  auto svd = dense_svd(static_cast<Index>(k),
                       static_cast<Index>(k),
                       b,
                       {
                           .compute_u = true,
                           .compute_v = false,
                       });
  if (!svd) {
    return std::unexpected(svd.error());
  }
  return Ritz {
      .theta = svd->sigma.front(),
      .last_p = svd->u[k - 1],
  };
}

[[nodiscard]] bool check_now(std::size_t k, std::size_t kmax) noexcept
{
  constexpr std::size_t every_step_until = 40;
  constexpr std::size_t then_every = 5;
  return k <= every_step_until || k % then_every == 0 || k == kmax;
}

}  // namespace

Expected<> CscMap::apply(std::span<const double> x, std::span<double> y)
{
  const auto n = static_cast<std::size_t>(m_pattern_->n);
  if (x.size() != n || y.size() != n
      || m_values_.size() != static_cast<std::size_t>(m_pattern_->nnz()))
  {
    return std::unexpected(
        lanczos_error(Status::invalid, "CscMap::apply: size mismatch"));
  }
  multiply(*m_pattern_, m_values_, x, y, /*transpose=*/false);
  return {};
}

Expected<> CscMap::apply_transpose(std::span<const double> x,
                                   std::span<double> y)
{
  const auto n = static_cast<std::size_t>(m_pattern_->n);
  if (x.size() != n || y.size() != n
      || m_values_.size() != static_cast<std::size_t>(m_pattern_->nnz()))
  {
    return std::unexpected(lanczos_error(
        Status::invalid, "CscMap::apply_transpose: size mismatch"));
  }
  multiply(*m_pattern_, m_values_, x, y, /*transpose=*/true);
  return {};
}

Index LuInverseMap::rows() const noexcept
{
  const auto& s = m_lu_->symbolic();
  return s ? s->pattern().n : 0;
}

Index LuInverseMap::cols() const noexcept
{
  return rows();
}

Expected<> LuInverseMap::apply(std::span<const double> x, std::span<double> y)
{
  if (x.size() != y.size()) {
    return std::unexpected(
        lanczos_error(Status::invalid, "LuInverseMap::apply: size mismatch"));
  }
  std::ranges::copy(x, y.begin());
  return m_lu_->solve(y);
}

Expected<> LuInverseMap::apply_transpose(std::span<const double> x,
                                         std::span<double> y)
{
  if (x.size() != y.size()) {
    return std::unexpected(lanczos_error(
        Status::invalid, "LuInverseMap::apply_transpose: size mismatch"));
  }
  std::ranges::copy(x, y.begin());
  return m_lu_->solve_transpose(y);
}

Expected<SingularEstimate> largest_singular_value(LinearMap& map,
                                                  const LanczosOptions& opts)
{
  if (opts.max_steps < 1 || !std::isfinite(opts.tolerance)
      || opts.tolerance <= 0.0)
  {
    return std::unexpected(
        lanczos_error(Status::invalid, "largest_singular_value: bad options"));
  }
  if (map.rows() < 0 || map.cols() < 0) {
    return std::unexpected(lanczos_error(
        Status::invalid, "largest_singular_value: negative dimension"));
  }
  const auto m = static_cast<std::size_t>(map.rows());
  const auto n = static_cast<std::size_t>(map.cols());
  SingularEstimate out;
  if (m == 0 || n == 0) {
    out.converged = true;
    return out;
  }
  const std::size_t kmax =
      std::min({static_cast<std::size_t>(opts.max_steps), m, n});
  constexpr double breakdown = 64.0 * std::numeric_limits<double>::epsilon();

  std::vector<std::vector<double>> vb;  // v_1 .. v_k
  std::vector<std::vector<double>> ub;  // u_1 .. u_k
  std::vector<double> alpha;
  std::vector<double> beta;

  std::vector<double> v(n);
  SplitMix rng(opts.seed);
  for (double& x : v) {
    x = rng.uniform();
  }
  scale(v, 1.0 / norm2(v));

  std::vector<double> p(m);
  if (auto ok = map.apply(v, p); !ok) {
    return std::unexpected(ok.error());
  }
  double a = norm2(p);
  if (!std::isfinite(a)) {
    return std::unexpected(lanczos_error(
        Status::invalid_value, "largest_singular_value: NaN or Inf product"));
  }
  if (a == 0.0) {
    out.converged = true;  // M v = 0 for a random v: M = 0
    out.steps = 1;
    return out;
  }
  scale(p, 1.0 / a);
  alpha.push_back(a);
  vb.push_back(v);
  ub.push_back(p);

  std::vector<double> r(n);
  for (std::size_t k = 1;; ++k) {
    // r = M^T u_k − α_k v_k
    if (auto ok = map.apply_transpose(ub.back(), r); !ok) {
      return std::unexpected(ok.error());
    }
    for (std::size_t i = 0; i < n; ++i) {
      r[i] -= alpha.back() * vb.back()[i];
    }
    reorthogonalise(vb, r);
    const double b = norm2(r);
    if (!std::isfinite(b)) {
      return std::unexpected(lanczos_error(
          Status::invalid_value, "largest_singular_value: NaN or Inf product"));
    }
    beta.push_back(b);

    const bool last = k == kmax;
    if (check_now(k, kmax) || last) {
      auto ritz = top_ritz(alpha, beta, k);
      if (!ritz) {
        return std::unexpected(ritz.error());
      }
      out.sigma = ritz->theta;
      out.residual = b * std::abs(ritz->last_p);
      out.steps = static_cast<std::int32_t>(k);
      if (out.residual <= opts.tolerance * out.sigma
          || b <= breakdown * out.sigma || k == std::min(m, n))
      {
        out.converged = true;
        return out;
      }
    }
    if (last) {
      return out;  // not converged within max_steps
    }
    if (b == 0.0) {
      out.converged = true;
      return out;
    }

    // v_{k+1}, then p = M v_{k+1} − β_k u_k
    scale(r, 1.0 / b);
    vb.push_back(r);
    if (auto ok = map.apply(vb.back(), p); !ok) {
      return std::unexpected(ok.error());
    }
    for (std::size_t i = 0; i < m; ++i) {
      p[i] -= b * ub.back()[i];
    }
    reorthogonalise(ub, p);
    a = norm2(p);
    if (!std::isfinite(a)) {
      return std::unexpected(lanczos_error(
          Status::invalid_value, "largest_singular_value: NaN or Inf product"));
    }
    alpha.push_back(a);
    if (a <= breakdown * std::max(out.sigma, alpha.front())) {
      // invariant subspace: the Ritz values of B_{k+1} (last α ~ 0) are
      // exact; the top one is that of the leading k x k block's
      // extension
      auto ritz = top_ritz(alpha, beta, k + 1);
      if (!ritz) {
        return std::unexpected(ritz.error());
      }
      out.sigma = ritz->theta;
      out.residual = 0.0;
      out.steps = static_cast<std::int32_t>(k + 1);
      out.converged = true;
      return out;
    }
    scale(p, 1.0 / a);
    ub.push_back(p);
  }
}

Expected<SingularEstimate> smallest_singular_value(LinearMap& inverse,
                                                   const LanczosOptions& opts,
                                                   InverseKind kind)
{
  auto top = largest_singular_value(inverse, opts);
  if (!top) {
    return top;
  }
  SingularEstimate out = *top;
  if (top->sigma > 0.0) {
    out.sigma = kind == InverseKind::gram ? 1.0 / std::sqrt(top->sigma)
                                          : 1.0 / top->sigma;
  } else {
    out.sigma = std::numeric_limits<double>::infinity();
  }
  return out;
}

Expected<Kappa2Estimate> kappa2_estimate(const Pattern& pattern,
                                         std::span<const double> values,
                                         const LanczosOptions& opts,
                                         double pivot_tolerance)
{
  if (values.size() != static_cast<std::size_t>(pattern.nnz())) {
    return std::unexpected(lanczos_error(
        Status::invalid, "kappa2_estimate: values.size() != nnz"));
  }
  Kappa2Estimate out;
  CscMap a(pattern, values);
  auto top = largest_singular_value(a, opts);
  if (!top) {
    return std::unexpected(top.error());
  }
  out.largest = *top;
  if (pattern.n == 0) {
    out.kappa2 = 1.0;
    return out;
  }

  Options lu_opts;
  // never 0 on an LU without a roundoff floor: a roundoff pivot of a
  // numerically singular matrix is then accepted and the inverse
  // Lanczos runs on garbage
  lu_opts.pivot_tolerance = pivot_tolerance;
  lu_opts.growth_limit = 0.0;  // the estimate wants a factor, not a verdict
  lu_opts.pivoting = Pivoting::threshold;
  lu_opts.threshold_u = 1.0;  // classic partial pivoting: the most stable
  auto sym = analyze(Backend::builtin, pattern, lu_opts);
  if (!sym) {
    return std::unexpected(sym.error());
  }
  Numeric lu(*sym);
  if (auto ok = lu.factor(values); !ok) {
    const Status s = ok.error().status;
    if (s == Status::singular) {  // an exactly zero pivot
      out.singular = true;
      out.kappa2 = std::numeric_limits<double>::infinity();
      out.kappa2_lower_bound = out.kappa2;
      return out;
    }
    if (s == Status::tiny_pivot) {
      // a pivot under the relative tolerance τ, not an exact zero:
      // ill-conditioned (κ2 ≳ 1/τ), not proven singular
      out.ill_conditioned = true;
      // the LU rejects at max(τ, its roundoff floor 1e3 eps)
      constexpr double floor = 1e3 * std::numeric_limits<double>::epsilon();
      out.kappa2_lower_bound = 1.0 / std::max(lu_opts.pivot_tolerance, floor);
      out.kappa2 = out.kappa2_lower_bound;
      return out;
    }
    return std::unexpected(ok.error());
  }
  LuInverseMap inv(lu);
  auto low = smallest_singular_value(inv, opts, InverseKind::factor);
  if (!low) {
    return std::unexpected(low.error());
  }
  out.smallest = *low;
  out.kappa2 = out.smallest.sigma > 0.0
      ? out.largest.sigma / out.smallest.sigma
      : std::numeric_limits<double>::infinity();
  out.kappa2_lower_bound = out.kappa2;
  return out;
}

}  // namespace gtlu
