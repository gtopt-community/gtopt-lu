// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_study.cpp
 * @brief     The SVD-referenced studies of gtlu (see svd_study.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Perturbation theory: N. J. Higham, "Accuracy and Stability of
 * Numerical Algorithms", 2nd ed., SIAM 2002, Thm. 7.2 (normwise),
 * Thm. 7.4 (componentwise, Skeel), §15 (condition estimation, the Kahan
 * matrix §8.3); Golub–Van Loan (4th ed.) §2.6, §5.3.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <numbers>
#include <utility>

#include "svd_study.hpp"

namespace gtlu_svd
{

namespace
{

constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double inf = std::numeric_limits<double>::infinity();

[[nodiscard]] std::size_t usz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] std::vector<double> random_vector(Index n, Rng& rng)
{
  std::vector<double> x(usz(n));
  for (double& v : x) {
    v = rng.normal();
  }
  return x;
}

/// gtlu condest after a threshold-pivoting factor; nullopt on failure.
[[nodiscard]] std::optional<double> gtlu_condest(const Square& a)
{
  auto sym =
      gtlu::analyze(gtlu::Backend::builtin, a.pattern, threshold_options());
  if (!sym) {
    return std::nullopt;
  }
  gtlu::Numeric lu(*sym);
  if (!lu.factor(a.values)) {
    return std::nullopt;
  }
  auto c = lu.condest(a.values);
  if (!c) {
    return std::nullopt;
  }
  return *c;
}

void add_condest(std::vector<CondestRow>& out,
                 std::string family,
                 std::string name,
                 const Dense& d)
{
  CondestRow r;
  r.family = std::move(family);
  r.name = std::move(name);
  r.n = d.rows;
  const auto svd = full_svd(d);
  if (!svd) {
    out.push_back(std::move(r));
    return;
  }
  r.kappa2 = svd->kappa2();
  r.kappa1 = kappa1_from_svd(d, *svd);
  const auto c = gtlu_condest(to_square(d));
  r.ok = c.has_value();
  r.condest = c.value_or(0.0);
  out.push_back(std::move(r));
}

[[nodiscard]] Dense grid_matrix(Index k)
{
  // 5-point upwind convection-diffusion (the gtlu_bench operator)
  const Index n = k * k;
  Dense d = Dense::zeros(n, n);
  const auto id = [k](Index i, Index j) { return (i * k) + j; };
  for (Index i = 0; i < k; ++i) {
    for (Index j = 0; j < k; ++j) {
      const Index r = id(i, j);
      d(r, r) = 4.5;
      if (i > 0) {
        d(r, id(i - 1, j)) = -1.3;
      }
      if (i + 1 < k) {
        d(r, id(i + 1, j)) = -0.7;
      }
      if (j > 0) {
        d(r, id(i, j - 1)) = -1.2;
      }
      if (j + 1 < k) {
        d(r, id(i, j + 1)) = -0.8;
      }
    }
  }
  return d;
}

[[nodiscard]] Dense tridiagonal(Index n)
{
  Dense d = Dense::zeros(n, n);
  for (Index i = 0; i < n; ++i) {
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

[[nodiscard]] Dense random_dominant(Index n, double density, Rng& rng)
{
  Dense d = Dense::zeros(n, n);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < n; ++i) {
      if (i != j && rng.unit() < density) {
        d(i, j) = rng.uniform();
      }
    }
  }
  for (Index i = 0; i < n; ++i) {
    double s = 0.0;
    for (Index j = 0; j < n; ++j) {
      s += std::abs(d(i, j));
    }
    d(i, i) = s + 1.0;
  }
  return d;
}

[[nodiscard]] Dense arrow(Index n)
{
  Dense d = Dense::zeros(n, n);
  for (Index i = 0; i < n; ++i) {
    d(i, i) = 4.0;
    if (i > 0) {
      d(0, i) = 1.0;
      d(i, 0) = 1.0;
    }
  }
  return d;
}

[[nodiscard]] Dense hilbert(Index n)
{
  Dense d = Dense::zeros(n, n);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < n; ++i) {
      d(i, j) = 1.0 / static_cast<double>(i + j + 1);
    }
  }
  return d;
}

/// Kahan's matrix (Higham §8.3): diag(1, s, ..., s^{n−1}) times the
/// unit upper triangle with −c above the diagonal, s = sin θ, c = cos θ.
[[nodiscard]] Dense kahan(Index n, double theta)
{
  const double s = std::sin(theta);
  const double c = std::cos(theta);
  Dense d = Dense::zeros(n, n);
  double si = 1.0;
  for (Index i = 0; i < n; ++i) {
    d(i, i) = si;
    for (Index j = i + 1; j < n; ++j) {
      d(i, j) = -c * si;
    }
    si *= s;
  }
  return d;
}

/// One named prescribed-spectrum matrix of a study.
struct MatrixSpec
{
  const char* name;
  double kappa;
  Index rank;
  Spectrum spectrum;
};

[[nodiscard]] double err_of(const SolveReport& r,
                            std::span<const double> x_true)
{
  return r.ok ? rel_err(r.x, x_true) : inf;
}

}  // namespace

std::vector<CondestRow> condest_study(std::uint64_t seed)
{
  std::vector<CondestRow> out;
  Rng rng(seed);
  for (int e = 2; e <= 12; e += 2) {
    const double kappa = std::pow(10.0, e);
    auto sig = make_spectrum(Spectrum::geometric, 60, kappa, rng);
    const auto p = prescribed_dense(60, 60, sig, seed + 11);
    add_condest(out,
                "prescribed_dense",
                std::format("dense_geometric_k{:.0e}", kappa),
                p.a);
  }
  for (const Spectrum s : all_spectra) {
    SvdCase c;
    c.n = 200;
    c.kappa = 1e6;
    c.spectrum = s;
    c.seed = seed + 21;
    add_condest(out,
                "prescribed_sparse",
                std::format("sparse_{}_k1e6", spectrum_name(s)),
                to_dense(make_case(c)));
  }
  add_condest(out, "convection_diffusion", "grid10", grid_matrix(10));
  add_condest(out, "convection_diffusion", "grid14", grid_matrix(14));
  add_condest(out, "tridiagonal", "tridiag100", tridiagonal(100));
  add_condest(out, "tridiagonal", "tridiag200", tridiagonal(200));
  add_condest(
      out, "random_dominant", "random150", random_dominant(150, 0.03, rng));
  add_condest(
      out, "random_dominant", "random250", random_dominant(250, 0.02, rng));
  add_condest(out, "arrow", "arrow100", arrow(100));
  add_condest(out, "hilbert", "hilbert6", hilbert(6));
  add_condest(out, "hilbert", "hilbert10", hilbert(10));
  add_condest(out, "kahan", "kahan30_t1.2", kahan(30, 1.2));
  add_condest(out, "kahan", "kahan60_t1.2", kahan(60, 1.2));
  return out;
}

std::vector<SweepRow> kappa_sweep(Index n, std::uint64_t seed)
{
  std::vector<SweepRow> out;
  const Index m = (3 * n) / 2;
  Rng rng(seed);
  for (int e = 2; e <= 16; e += 2) {
    const double kappa = std::pow(10.0, e);
    // square system
    {
      auto sig = make_spectrum(Spectrum::geometric, n, kappa, rng);
      const auto p = prescribed_dense(n, n, sig, seed + 101);
      const auto x = random_vector(n, rng);
      const auto b = matvec(p.a, x);
      const auto svd = full_svd(p.a);
      const double kref = svd ? svd->kappa2() : inf;
      const Square sq = to_square(p.a);
      const auto row = [&](std::string method, const SolveReport& r)
      {
        out.push_back({
            .kappa = kappa,
            .kappa_ref = kref,
            .problem = "square",
            .method = std::move(method),
            .ok = r.ok,
            .status = r.status,
            .error = err_of(r, x),
        });
      };
      row("lu_threshold", lu_solve(sq, b, threshold_options()));
      auto refine = threshold_options();
      refine.refine_max_iter = 3;
      row("lu_threshold_refine", lu_solve(sq, b, refine));
      row("lu_static_perturb", lu_solve(sq, b, perturbation_options()));
      SolveReport s;
      if (svd) {
        if (auto xs = svd->solve(b, 0.0)) {
          s.ok = true;
          s.x = std::move(*xs);
        }
      }
      row("svd_jacobi", s);
    }
    // least squares, zero and nonzero residual
    {
      auto sig = make_spectrum(Spectrum::geometric, n, kappa, rng);
      const auto p = prescribed_dense(m, n, sig, seed + 202);
      const auto x = random_vector(n, rng);
      const auto y = matvec(p.a, x);
      // r = U(:, n:m) z, ‖r‖ = ‖y‖: orthogonal to range(A)
      std::vector<double> r(usz(m), 0.0);
      for (Index l = n; l < m; ++l) {
        const double z = rng.normal();
        for (Index i = 0; i < m; ++i) {
          r[usz(i)] += p.u(i, l) * z;
        }
      }
      const double scale_r = norm2(y) / norm2(r);
      const auto svd = full_svd(p.a);
      const double kref = svd ? svd->kappa2() : inf;
      for (const bool with_res : {false, true}) {
        std::vector<double> b = y;
        if (with_res) {
          for (Index i = 0; i < m; ++i) {
            b[usz(i)] += scale_r * r[usz(i)];
          }
        }
        const std::string problem = with_res ? "lsq_res" : "lsq_zero_res";
        const auto row = [&](std::string method, const SolveReport& rep)
        {
          out.push_back({
              .kappa = kappa,
              .kappa_ref = kref,
              .problem = problem,
              .method = std::move(method),
              .ok = rep.ok,
              .status = rep.status,
              .error = err_of(rep, x),
          });
        };
        const auto wrap = [](std::optional<std::vector<double>> v)
        {
          SolveReport rep;
          rep.ok = v.has_value();
          if (v) {
            rep.x = std::move(*v);
          }
          return rep;
        };
        row("qr_householder", wrap(qr_solve(p.a, b)));
        row("normal_lu", normal_lu_solve(p.a, b));
        row("normal_cholesky", wrap(cholesky_normal_solve(p.a, b)));
        row("augmented_lu", augmented_lu_solve(p.a, b, 0.0));
        // Björck's scaling α = σ_min / √2, σ_min from the reference SVD
        const double alpha = svd ? svd->sigma_min() / std::numbers::sqrt2 : 1.0;
        row("augmented_lu_scaled", augmented_lu_solve(p.a, b, 0.0, alpha));
        SolveReport s;
        if (svd) {
          if (auto xs = svd->solve(b, 0.0)) {
            s.ok = true;
            s.x = std::move(*xs);
          }
        }
        row("svd_jacobi", s);
      }
    }
  }
  return out;
}

std::vector<RankRow> rank_study(Index n, std::uint64_t seed)
{
  const std::array specs {
      MatrixSpec {
          .name = "full_geometric_k1e8",
          .kappa = 1e8,
          .rank = -1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "full_one_small_k1e10",
          .kappa = 1e10,
          .rank = -1,
          .spectrum = Spectrum::one_small,
      },
      MatrixSpec {
          .name = "full_one_large_k1e13",
          .kappa = 1e13,
          .rank = -1,
          .spectrum = Spectrum::one_large,
      },
      MatrixSpec {
          .name = "graded_k1e14",
          .kappa = 1e14,
          .rank = -1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "graded_k1e16",
          .kappa = 1e16,
          .rank = -1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "one_small_k1e15",
          .kappa = 1e15,
          .rank = -1,
          .spectrum = Spectrum::one_small,
      },
      MatrixSpec {
          .name = "two_clusters_k1e16",
          .kappa = 1e16,
          .rank = -1,
          .spectrum = Spectrum::two_clusters,
      },
      MatrixSpec {
          .name = "rank_n-1_geometric",
          .kappa = 1e6,
          .rank = n - 1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "rank_5n/6_two_clusters",
          .kappa = 1e3,
          .rank = (5 * n) / 6,
          .spectrum = Spectrum::two_clusters,
      },
      MatrixSpec {
          .name = "rank_n/2_one_small",
          .kappa = 1e4,
          .rank = n / 2,
          .spectrum = Spectrum::one_small,
      },
      MatrixSpec {
          .name = "rank_n/2_random_log",
          .kappa = 1e8,
          .rank = n / 2,
          .spectrum = Spectrum::random_log,
      },
      MatrixSpec {
          .name = "rank_1",
          .kappa = 1.0,
          .rank = 1,
          .spectrum = Spectrum::geometric,
      },
  };
  std::vector<RankRow> out;
  Rng rng(seed);
  for (const auto& sp : specs) {
    auto sig = make_spectrum(sp.spectrum, n, sp.kappa, rng, sp.rank);
    const auto p = prescribed_dense(n, n, sig, seed + 303);
    RankRow r;
    r.name = sp.name;
    r.n = n;
    const double tol = static_cast<double>(n) * eps * sig.front();
    r.rank_true = static_cast<Index>(
        std::ranges::count_if(sig, [tol](double s) { return s > tol; }));
    const auto svd = full_svd(p.a);
    r.rank_svd = svd ? svd->rank() : -1;
    if (svd) {
      const double smax0 = svd->sigma_max();
      r.rank_svd_lu_tol = svd->rank(1e-12 * smax0);
      r.rank_svd_chol_tol =
          svd->rank(std::sqrt(static_cast<double>(n) * eps) * smax0);
    }
    const Qr f = householder_qr(p.a, /*pivot=*/true);
    r.rank_qrcp =
        qrcp_rank(p.a, static_cast<double>(n) * eps * std::abs(f.qr(0, 0)));
    const Dense g = matmul(transpose(p.a), p.a);
    const double smax = svd ? svd->sigma_max() : 1.0;
    r.rank_chol =
        pivoted_cholesky_rank(g, static_cast<double>(n) * eps * smax * smax);
    const Square sq = to_square(p.a);
    const std::vector<double> b(usz(n), 1.0);
    r.lu_static = lu_solve(sq, b, gtlu::Options {}).status;
    gtlu::Options th;
    th.pivoting = gtlu::Pivoting::threshold;
    const auto rt = lu_solve(sq, b, th);
    r.lu_threshold = rt.status;
    r.pivot_ratio = rt.pivot_ratio;
    const auto rp = lu_solve(sq, b, perturbation_options());
    r.lu_perturb_status = rp.status;
    r.lu_perturbed = rp.perturbations;
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<PinvRow> pinv_study(Index m, Index n, std::uint64_t seed)
{
  const std::array specs {
      MatrixSpec {
          .name = "full_k1e4",
          .kappa = 1e4,
          .rank = -1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "full_k1e8",
          .kappa = 1e8,
          .rank = -1,
          .spectrum = Spectrum::geometric,
      },
      MatrixSpec {
          .name = "rank_4n/5_two_clusters_k1e2",
          .kappa = 1e2,
          .rank = (4 * n) / 5,
          .spectrum = Spectrum::two_clusters,
      },
      MatrixSpec {
          .name = "rank_4n/5_geometric_k1e6",
          .kappa = 1e6,
          .rank = (4 * n) / 5,
          .spectrum = Spectrum::geometric,
      },
  };
  std::vector<PinvRow> out;
  Rng rng(seed);
  for (const auto& sp : specs) {
    auto sig = make_spectrum(sp.spectrum, n, sp.kappa, rng, sp.rank);
    const auto p = prescribed_dense(m, n, sig, seed + 404);
    const auto bvec = random_vector(m, rng);
    // x⁺ = sum_{σ_i > 0} v_i (u_i^T b) / σ_i from the construction
    std::vector<double> xp(usz(n), 0.0);
    Index rank = 0;
    for (Index l = 0; l < n; ++l) {
      const double s = sig[usz(l)];
      if (s == 0.0) {
        continue;
      }
      ++rank;
      double c = 0.0;
      for (Index i = 0; i < m; ++i) {
        c += p.u(i, l) * bvec[usz(i)];
      }
      c /= s;
      for (Index i = 0; i < n; ++i) {
        xp[usz(i)] += c * p.v(i, l);
      }
    }
    const auto res_of = [&](std::span<const double> x)
    {
      auto ax = matvec(p.a, x);
      for (Index i = 0; i < m; ++i) {
        ax[usz(i)] = bvec[usz(i)] - ax[usz(i)];
      }
      return norm2(ax);
    };
    const double res_p = res_of(xp);
    const double nb = norm2(bvec);
    const auto row = [&](std::string method, const SolveReport& r)
    {
      PinvRow row;
      row.name = sp.name;
      row.rank = rank;
      row.method = std::move(method);
      row.ok = r.ok
          && std::ranges::all_of(r.x,
                                 [](double v) { return std::isfinite(v); });
      row.error = row.ok ? rel_err(r.x, xp) : inf;
      row.residual_gap = row.ok ? (res_of(r.x) - res_p) / nb : inf;
      out.push_back(std::move(row));
    };
    const auto wrap = [](std::optional<std::vector<double>> v)
    {
      SolveReport rep;
      rep.ok = v.has_value();
      if (v) {
        rep.x = std::move(*v);
      }
      return rep;
    };
    const auto svd = full_svd(p.a);
    SolveReport s;
    if (svd) {
      if (auto xs = svd->solve(bvec)) {
        s.ok = true;
        s.x = std::move(*xs);
      }
    }
    row("svd_jacobi", s);
    const Qr f = householder_qr(p.a, /*pivot=*/true);
    const double tol =
        static_cast<double>(std::max(m, n)) * eps * std::abs(f.qr(0, 0));
    row("cod_qrcp", wrap(cod_solve(p.a, bvec, tol)));
    row("qr_householder", wrap(qr_solve(p.a, bvec)));
    row("normal_lu", normal_lu_solve(p.a, bvec));
    row("normal_cholesky", wrap(cholesky_normal_solve(p.a, bvec)));
    row("augmented_lu", augmented_lu_solve(p.a, bvec, 0.0));
    // Björck-scaled (α = σ_r / √2) and Tikhonov-regularised: δ = 1e-2
    // σ_r gives the bias (δ / σ_r)² = 1e-4 relative; δ² must stay above
    // the rounding floor eps σ_max² of the null directions, so the
    // route only works while σ_r / σ_max >> 1e-6
    const double sr = sig[usz(rank - 1)];
    const double alpha = sr / std::numbers::sqrt2;
    row("augmented_lu_scaled", augmented_lu_solve(p.a, bvec, 0.0, alpha));
    row("augmented_lu_delta", augmented_lu_solve(p.a, bvec, 1e-2 * sr, alpha));
  }
  return out;
}

std::vector<NoiseRow> noise_study(Index n, std::uint64_t seed)
{
  std::vector<NoiseRow> out;
  Rng rng(seed);
  auto refine = threshold_options();
  refine.refine_max_iter = 3;
  for (const double kappa : {1e4, 1e8, 1e12}) {
    auto sig = make_spectrum(Spectrum::geometric, n, kappa, rng);
    const auto p = prescribed_dense(n, n, sig, seed + 505);
    const auto x = random_vector(n, rng);
    const auto b = matvec(p.a, x);
    const auto svd = full_svd(p.a);
    if (!svd) {
      continue;
    }
    const Dense ainv = pseudo_inverse(*svd, 0.0);
    const Square sq0 = to_square(p.a);
    const auto r0 = lu_solve(sq0, b, refine);
    const double rounding = err_of(r0, x);
    const auto c = gtlu_condest(sq0);
    const double k1 = c.value_or(inf);
    const double k2 = svd->kappa2();
    const double na2 = svd->sigma_max();
    const double nb2 = norm2(b);
    // |A^-1|, |A| |x|, |b|
    std::vector<double> ax_abs(usz(n), 0.0);
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < n; ++i) {
        ax_abs[usz(i)] += std::abs(p.a(i, j) * x[usz(j)]);
      }
    }
    for (const double e : {1e-12, 1e-9, 1e-6}) {
      for (const auto& [ea, eb] :
           {std::pair {e, 0.0}, std::pair {0.0, e}, std::pair {e, e}})
      {
        Dense pa = p.a;
        Dense ee = Dense::zeros(n, n);
        for (std::size_t k = 0; k < pa.a.size(); ++k) {
          ee.a[k] = ea * p.a.a[k] * rng.uniform();
          pa.a[k] += ee.a[k];
        }
        std::vector<double> f(usz(n));
        std::vector<double> pb(usz(n));
        for (Index i = 0; i < n; ++i) {
          f[usz(i)] = eb * b[usz(i)] * rng.uniform();
          pb[usz(i)] = b[usz(i)] + f[usz(i)];
        }
        NoiseRow row;
        row.kappa = kappa;
        row.eps_a = ea;
        row.eps_b = eb;
        row.rounding = rounding;
        const auto rs = lu_solve(to_square(pa), pb, refine);
        row.observed = err_of(rs, x);
        if (rs.ok) {
          std::vector<double> dx(usz(n));
          for (Index i = 0; i < n; ++i) {
            dx[usz(i)] = rs.x[usz(i)] - x[usz(i)];
          }
          row.observed_inf = norm_inf(dx) / norm_inf(x);
        } else {
          row.observed_inf = inf;
        }
        // first order: A^-1 (f − E x)
        auto ex = matvec(ee, x);
        for (Index i = 0; i < n; ++i) {
          ex[usz(i)] = f[usz(i)] - ex[usz(i)];
        }
        row.first_order = norm2(matvec(ainv, ex)) / norm2(x);
        // Skeel: ‖|A^-1|(ε_A |A||x| + ε_b |b|)‖∞ / ‖x‖∞
        std::vector<double> rhs(usz(n));
        for (Index i = 0; i < n; ++i) {
          rhs[usz(i)] = (ea * ax_abs[usz(i)]) + (eb * std::abs(b[usz(i)]));
        }
        double sk = 0.0;
        for (Index i = 0; i < n; ++i) {
          double s = 0.0;
          for (Index j = 0; j < n; ++j) {
            s += std::abs(ainv(i, j)) * rhs[usz(j)];
          }
          sk = std::max(sk, s);
        }
        row.skeel = sk / norm_inf(x);
        // κ2 normwise: κ2 (η_A + η_b) / (1 − κ2 η_A)
        double ne = 0.0;
        if (ea > 0.0) {
          const auto se = full_svd(ee);
          ne = se ? se->sigma_max() : inf;
        }
        const double eta_a = ne / na2;
        const double eta_b = norm2(f) / nb2;
        row.bound2 = k2 * eta_a < 1.0
            ? k2 * (eta_a + eta_b) / (1.0 - (k2 * eta_a))
            : inf;
        row.bound1 = k1 * ea < 1.0 ? k1 * (ea + eb) / (1.0 - (k1 * ea)) : inf;
        out.push_back(row);
      }
    }
  }
  return out;
}

}  // namespace gtlu_svd
