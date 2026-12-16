// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_qr_lsq.cpp
 * @brief     Least squares on tall network matrices: the five routes
 *            (QR, Q-less QR + CSNE, normal equations by LU, augmented
 *            system by LU, Peters-Wilkinson LU) against κ(A), the
 *            Karlson-Waldén backward error, Wedin's bound under A / b
 *            noise, and the real network graphs (opt-in)
 *
 * The tables go to MESSAGE (run with -s to see them).  What is checked:
 * QR and the augmented system stay within c·eps of the least-squares
 * condition number κ_LS = κ + κ^2 ||r|| / (||A|| ||x||); the normal
 * equations lose about κ^2 (checked as "worse than QR" once κ >= 1e5);
 * CSNE matches QR while it reports itself accurate; Wedin's bound holds
 * for the noise grid of the LU suite.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/rect_lu.hpp>
#include <gtlu/sparse_qr.hpp>

#include "lsq_cases.hpp"

using namespace gtlu;

namespace sparse_qr_lsq_test
{
namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

std::size_t ux(Index i)
{
  return static_cast<std::size_t>(i);
}

using gtlu_lsq::Rect;
using gtlu_lsq::Route;

std::vector<double> random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = u(rng);
  }
  return v;
}

/// b = A x_t + r0, r0 ⊥ range(A) with ||r0|| = rho ||A x_t||: the
/// least-squares solution is exactly x_t.
struct Problem
{
  std::vector<double> xt;
  std::vector<double> b;
  double rnorm {0.0};
};

Problem make_problem(const Rect& a,
                     const gtlu_lsq::Svd& s,
                     double rho,
                     std::uint32_t seed)
{
  Problem p;
  p.xt = random_vec(ux(a.n), seed);
  const auto ax = gtlu_lsq::apply(a, p.xt);
  auto z = random_vec(ux(a.m), seed + 1000);
  const Index r = s.rank();
  for (Index c = 0; c < r; ++c) {
    double d = 0.0;
    for (Index i = 0; i < a.m; ++i) {
      d += s.u[(ux(c) * ux(a.m)) + ux(i)] * z[ux(i)];
    }
    for (Index i = 0; i < a.m; ++i) {
      z[ux(i)] -= d * s.u[(ux(c) * ux(a.m)) + ux(i)];
    }
  }
  const double zn = gtlu_lsq::norm2(z);
  const double scale = zn > 0.0 ? rho * gtlu_lsq::norm2(ax) / zn : 0.0;
  p.b = ax;
  for (Index i = 0; i < a.m; ++i) {
    p.b[ux(i)] += scale * z[ux(i)];
  }
  p.rnorm = scale * zn;
  return p;
}

double kappa_ls(double kappa, double rnorm, double anorm, double xnorm)
{
  return kappa + (kappa * kappa * rnorm / (anorm * xnorm));
}

std::string row(const std::string& fam,
                double kappa,
                Route r,
                const gtlu_lsq::RouteResult& res,
                const gtlu_lsq::LsqQuality& q)
{
  if (!res.ok) {
    return std::format("{:<22} κ {:8.1e} {:<13} FAILED: {}",
                       fam,
                       kappa,
                       gtlu_lsq::route_name(r),
                       res.failure);
  }
  return std::format(
      "{:<22} κ {:8.1e} {:<13} fwd {:8.1e} kw {:8.1e} opt {:8.1e} "
      "t {:8.2e}s mem {:>9}B fill {:>7}{}",
      fam,
      kappa,
      gtlu_lsq::route_name(r),
      q.fwd,
      q.kw,
      q.opt,
      res.analyze_s + res.factor_s + res.solve_s,
      res.bytes,
      res.fill,
      res.accurate ? "" : "  (CSNE: not accurate)");
}

struct Family
{
  std::string name;
  Rect a;
};

std::vector<Family> kappa_families()
{
  std::vector<Family> f;
  for (const double delta : {1e-1, 1e-3, 1e-5, 1e-7}) {
    f.push_back({.name = std::format("lauchli δ={:.0e}", delta),
                 .a = gtlu_lsq::lauchli(10, delta)});
  }
  // two areas, one tie of susceptance b_tie: κ grows like 1 / b_tie
  for (const double tie : {1.0, 1e-3, 1e-5, 1e-7}) {
    const auto g2 = gtlu_lsq::two_area_grid(30, 15, tie, 4);
    f.push_back({.name = std::format("se tie {:.0e}", tie),
                 .a = gtlu_lsq::se_jacobian(g2)});
    f.push_back({.name = std::format("branch_flow tie {:.0e}", tie),
                 .a = gtlu_lsq::branch_flow(g2)});
  }
  const auto g = gtlu_lsq::synthetic_grid(60, 30, 4);
  f.push_back({.name = "branch_flow 60", .a = gtlu_lsq::branch_flow(g)});
  f.push_back({.name = "incidence 60", .a = gtlu_lsq::incidence(g)});
  return f;
}

}  // namespace

TEST_CASE("least squares: five routes against κ(A)")
{
  for (const auto& fam : kappa_families()) {
    const auto& a = fam.a;
    const auto s = gtlu_lsq::dense_svd(a, 400);
    REQUIRE(s.has_value());
    REQUIRE(s->rank() == a.n);
    const double kappa = s->kappa();
    const double anorm = s->sigma.front();
    for (const double rho : {0.0, 1e-3}) {
      const auto p = make_problem(a, *s, rho, 7);
      const double kls = kappa_ls(kappa, p.rnorm, anorm, gtlu_lsq::norm2(p.xt));
      double err_qr = -1.0;
      for (const auto r : gtlu_lsq::all_routes()) {
        CAPTURE(fam.name);
        CAPTURE(rho);
        CAPTURE(gtlu_lsq::route_name(r));
        const auto res = gtlu_lsq::solve_route(a, p.b, r);
        gtlu_lsq::LsqQuality q;
        if (res.ok) {
          q = gtlu_lsq::quality(a, p.b, res.x, &p.xt, a.n <= 200);
        }
        MESSAGE(
            row(std::format("{} ρ={:.0e}", fam.name, rho), kappa, r, res, q));
        switch (r) {
          case Route::qr:
            REQUIRE(res.ok);
            err_qr = q.fwd;
            CHECK(q.fwd <= 1e2 * k_eps * kls);
            // backward stable: the Karlson-Waldén estimate at eps level
            if (q.kw >= 0.0) {
              CHECK(q.kw <= 1e2 * k_eps);
            }
            break;
          case Route::csne:
            REQUIRE(res.ok);
            if (res.accurate) {
              CHECK(q.fwd <= 1e3 * k_eps * kls);
            }
            break;
          case Route::augmented_lu:
            // Björck's α: κ(K) ≈ √2 κ(A), every family factors
            REQUIRE(res.ok);
            CHECK(q.fwd <= 1e4 * k_eps * kls);
            break;
          case Route::normal_lu:
            // the κ^2 loss: worse than QR by orders of magnitude
            if (kappa >= 1e5) {
              CHECK((!res.ok || q.fwd > 1e2 * err_qr));
            }
            break;
          case Route::peters_wilkinson:
            if (res.ok) {
              CHECK(q.fwd <= 1e3 * k_eps * kls * kappa);
            }
            break;
        }
      }
    }
  }
}

TEST_CASE("least squares: Wedin's bound under A, b and A + b noise")
{
  // the (eps_A, eps_b) grid of the LU perturbation suite
  const std::vector<std::pair<double, double>> grid {
      {0.0, 1e-12},
      {0.0, 1e-8},
      {1e-12, 0.0},
      {1e-8, 0.0},
      {1e-12, 1e-12},
      {1e-8, 1e-8},
      {1e-12, 1e-8},
      {1e-8, 1e-12},
  };
  const auto g = gtlu_lsq::synthetic_grid(50, 25, 9);
  const std::vector<Family> fams {
      {.name = "se", .a = gtlu_lsq::se_jacobian(g)},
      {.name = "lauchli δ=1e-3", .a = gtlu_lsq::lauchli(8, 1e-3)},
      {.name = "random_tall", .a = gtlu_lsq::random_tall(90, 40, 4, 3)},
  };
  for (const auto& fam : fams) {
    const auto& a = fam.a;
    const auto s = gtlu_lsq::dense_svd(a, 400);
    REQUIRE(s.has_value());
    const double kappa = s->kappa();
    const double anorm = s->sigma.front();
    const auto p = make_problem(a, *s, 1e-2, 3);
    for (const auto r : {Route::qr, Route::csne, Route::augmented_lu}) {
      int checked = 0;
      double worst_ratio = 0.0;
      for (const auto& [ea, eb] : grid) {
        for (std::uint32_t seed = 1; seed <= 3; ++seed) {
          const auto an = ea > 0.0 ? gtlu_lsq::perturbed(a, ea, seed) : a;
          auto bn = p.b;
          if (eb > 0.0) {
            std::mt19937 rng(seed + 77);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            for (auto& v : bn) {
              v *= 1.0 + (eb * u(rng));
            }
          }
          // the measured relative perturbations, 2-norm sized for A
          std::vector<double> da(an.values.size());
          for (std::size_t k = 0; k < da.size(); ++k) {
            da[k] = an.values[k] - a.values[k];
          }
          std::vector<double> db(bn.size());
          for (std::size_t i = 0; i < db.size(); ++i) {
            db[i] = bn[i] - p.b[i];
          }
          const double eps =
              std::max(gtlu_lsq::norm2(da) / anorm,
                       gtlu_lsq::norm2(db) / gtlu_lsq::norm2(p.b));
          const auto res = gtlu_lsq::solve_route(an, bn, r);
          REQUIRE(res.ok);
          const double dx = gtlu_lsq::rel_err(res.x, p.xt);
          const double xn = gtlu_lsq::norm2(p.xt);
          const double bound =
              gtlu_lsq::wedin_bound(kappa, eps, p.rnorm, anorm, xn);
          // + the solver's own rounding, c eps κ_LS
          const double floor = (r == Route::augmented_lu ? 1e4 : 1e3) * k_eps
              * kappa_ls(kappa, p.rnorm, anorm, xn);
          CAPTURE(fam.name);
          CAPTURE(gtlu_lsq::route_name(r));
          CAPTURE(ea);
          CAPTURE(eb);
          if (std::isfinite(bound) && (r != Route::csne || res.accurate)) {
            CHECK(dx <= (10.0 * bound) + floor);
            worst_ratio = std::max(worst_ratio, dx / (bound + floor));
            ++checked;
          }
        }
      }
      MESSAGE(
          std::format("{:<16} {:<13} κ {:8.1e}: {} noise cases, worst "
                      "dx / (Wedin + floor) = {:.2e}",
                      fam.name,
                      gtlu_lsq::route_name(r),
                      kappa,
                      checked,
                      worst_ratio));
    }
  }
}

TEST_CASE("least squares: real network graphs (opt-in)")
{
  // opt-in: GTLU_REAL_MATRICES_DIR = the extraction staging dir; the
  // Bbus / Bred Matrix Market files of its <country>/<case>/network dirs
  const char* env = std::getenv("GTLU_REAL_MATRICES_DIR");
  if (env == nullptr || *env == '\0' || !std::filesystem::is_directory(env)) {
    MESSAGE("GTLU_REAL_MATRICES_DIR not set: real networks skipped");
    return;
  }
  std::vector<std::filesystem::path> files;
  for (const auto& e : std::filesystem::recursive_directory_iterator(
           env, std::filesystem::directory_options::skip_permission_denied))
  {
    const auto name = e.path().filename().string();
    if (e.path().parent_path().filename() == "network"
        && name.ends_with("stage001_Bbus_pu.mtx"))
    {
      files.push_back(e.path());
    }
  }
  std::ranges::sort(files);
  for (const auto& f : files) {
    const auto g = gtlu_lsq::graph_from_mtx(f);
    REQUIRE(g.has_value());
    const std::string case_name =
        f.parent_path().parent_path().filename().string();
    std::vector<Family> fams {
        {.name = case_name + " se", .a = gtlu_lsq::se_jacobian(g.value())},
        {.name = case_name + " incidence", .a = gtlu_lsq::incidence(g.value())},
        {.name = case_name + " branch_flow",
         .a = gtlu_lsq::branch_flow(g.value())},
    };
    auto bred = f;
    bred.replace_filename(
        std::string(f.filename().string())
            .replace(f.filename().string().find("Bbus"), 4, "Bred"));
    if (const auto sq = gtlu_lsq::read_mtx(bred); sq) {
      fams.push_back({.name = case_name + " Bred stacked",
                      .a = gtlu_lsq::stacked(*sq, sq->m / 3, 1)});
    }
    for (const auto& fam : fams) {
      const auto& a = fam.a;
      CAPTURE(fam.name);
      const auto s = gtlu_lsq::dense_svd(a, 1200);
      REQUIRE(s.has_value());
      const Index svd_rank = s->rank();
      // the rank: QR and the rectangular LU against the SVD (islands make
      // the incidence-type matrices rank deficient)
      QrOptions qo;
      qo.rank_policy = QrRankPolicy::basic;
      auto qs = analyze_qr(a.pattern, qo);
      REQUIRE(qs.has_value());
      QrNumeric qn(*qs);
      REQUIRE(qn.factor(a.values).has_value());
      RectLuOptions lo;
      lo.ordering = ColumnOrdering::colamd;
      auto ls = analyze_rect_lu(a.pattern, lo);
      REQUIRE(ls.has_value());
      RectLuNumeric ln(*ls);
      REQUIRE(ln.factor(a.values).has_value());
      CHECK(qn.rank() == svd_rank);
      CHECK(ln.rank() == svd_rank);
      const auto p = make_problem(a, *s, 1e-3, 5);
      const auto xref = s->pinv_solve(p.b);
      const double kappa = s->kappa();
      MESSAGE(
          std::format("{:<36} {} x {} nnz {} rank {} (svd {}) κ {:.2e} "
                      "nnz(R) {}",
                      fam.name,
                      a.m,
                      a.n,
                      a.pattern.nnz(),
                      qn.rank(),
                      svd_rank,
                      kappa,
                      qn.stats().nnz_r));
      const bool full = svd_rank == a.n;
      const double kls =
          kappa_ls(kappa, p.rnorm, s->sigma.front(), gtlu_lsq::norm2(xref));
      for (const auto r : gtlu_lsq::all_routes()) {
        if (!full && (r == Route::normal_lu || r == Route::augmented_lu)) {
          continue;  // singular systems: no LU route
        }
        const auto res = gtlu_lsq::solve_route(a, p.b, r, /*basic=*/true);
        gtlu_lsq::LsqQuality q;
        if (res.ok) {
          // rank deficient: compare residuals, the basic solution is not
          // the minimum-norm one
          q = gtlu_lsq::quality(
              a, p.b, res.x, full ? &xref : nullptr, /*with_kw=*/false);
        }
        MESSAGE(row(fam.name, kappa, r, res, q));
        if (r == Route::qr) {
          REQUIRE(res.ok);
          if (full) {
            CHECK(q.fwd <= 1e3 * k_eps * kls);
          }
          CHECK(q.opt <= 1e3 * k_eps * kappa);
        }
      }
    }
  }
}

TEST_CASE("least squares: Björck's α extends the augmented system")
{
  std::vector<Family> fams;
  for (const double delta : {1e-4, 1e-6, 1e-8, 1e-10}) {
    fams.push_back({.name = std::format("lauchli δ={:.0e}", delta),
                    .a = gtlu_lsq::lauchli(10, delta)});
  }
  for (const double tie : {1e-5, 1e-7, 1e-9}) {
    const auto g2 = gtlu_lsq::two_area_grid(30, 15, tie, 4);
    fams.push_back({.name = std::format("se tie {:.0e}", tie),
                    .a = gtlu_lsq::se_jacobian(g2)});
  }
  for (const auto& fam : fams) {
    const auto& a = fam.a;
    const auto s = gtlu_lsq::dense_svd(a, 400);
    REQUIRE(s.has_value());
    REQUIRE(s->rank() == a.n);
    const double kappa = s->kappa();
    for (const double rho : {0.0, 1e-3}) {
      const auto p = make_problem(a, *s, rho, 7);
      const double kls =
          kappa_ls(kappa, p.rnorm, s->sigma.front(), gtlu_lsq::norm2(p.xt));
      CAPTURE(fam.name);
      CAPTURE(rho);
      const auto unit =
          gtlu_lsq::solve_augmented(a, p.b, gtlu_lsq::AugmentedScaling::unit);
      const auto bj =
          gtlu_lsq::solve_augmented(a, p.b, gtlu_lsq::AugmentedScaling::bjorck);
      const auto qr = gtlu_lsq::solve_route(a, p.b, Route::qr);
      REQUIRE(qr.ok);
      const double eu = unit.ok ? gtlu_lsq::rel_err(unit.x, p.xt) : -1.0;
      const double eb = bj.ok ? gtlu_lsq::rel_err(bj.x, p.xt) : -1.0;
      MESSAGE(std::format(
          "{:<18} ρ={:.0e} κ={:9.2e} | unit {:<4} fwd {:9.2e} | α={:9.2e} "
          "({} factors) {:<4} fwd {:9.2e} | qr fwd {:9.2e}",
          fam.name,
          rho,
          kappa,
          unit.ok ? "ok" : "FAIL",
          eu,
          bj.alpha,
          bj.factors,
          bj.ok ? "ok" : "FAIL",
          eb,
          gtlu_lsq::rel_err(qr.x, p.xt)));
      // the α-scaled system is backward stable like QR (κ(K) ≈ √2 κ(A))
      REQUIRE(bj.ok);
      CHECK(eb <= 1e3 * k_eps * kls);
      // α within a factor 4 of σ_min / √2 (power of two)
      CHECK(bj.alpha <= 4.0 * s->sigma.back());
      CHECK(bj.alpha >= s->sigma.back() / 8.0);
    }
  }
}

}  // namespace sparse_qr_lsq_test
