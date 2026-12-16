// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_report.cpp
 * @brief     The structured-family comparison tables (docs/benchmarks.md):
 *            gtlu's LU against the structured algorithms and the exact
 *            references.  Diagnostic only, skipped by default:
 *              gtlu_tests -ts=report --no-skip
 *            Prints; asserts nothing.  The numbers are results: they
 *            stay out of the repository.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <print>
#include <string>
#include <tuple>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "lu_check.hpp"
#include "support/gallery.hpp"
#include "support/kronecker.hpp"
#include "support/perturb.hpp"
#include "support/random_gen.hpp"
#include "support/structured.hpp"

using namespace gtlu;
using namespace gtlu_bench;
using namespace gtlu_test;

namespace
{

[[nodiscard]] std::vector<double> ramp(int n)
{
  std::vector<double> b(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    b[static_cast<std::size_t>(i)] = std::sin(0.7 * i) + 0.5;
  }
  return b;
}

[[nodiscard]] std::string status_text(Status s)
{
  switch (s) {
    case Status::singular:
      return "singular";
    case Status::tiny_pivot:
      return "tiny_pivot";
    case Status::growth:
      return "growth";
    default:
      return std::format("status {}", static_cast<int>(s));
  }
}

[[nodiscard]] std::string verdict(const Lu& r, double kappa)
{
  constexpr double eps = std::numeric_limits<double>::epsilon();
  if (!r.ok) {
    return std::format("reported ({})", status_text(r.status));
  }
  if (r.omega > 1e3 * eps) {
    return "omega above floor";
  }
  return r.fwd <= std::min(1.0, 1e3 * eps * kappa) ? "PASS" : "fwd above k*eps";
}

/// "3:4:0.5" -> {"3", "4", "0.5"}.
[[nodiscard]] std::vector<std::string> split_spec(const std::string& s)
{
  std::vector<std::string> out(1);
  for (const char ch : s) {
    if (ch == ':') {
      out.emplace_back();
    } else {
      out.back() += ch;
    }
  }
  return out;
}

/// An error against a reference: "n/a" when the reference itself is
/// not trusted (a quad GEPP past 1e-3 / eps_quad), never a wrong number.
[[nodiscard]] std::string err(double e, bool trusted)
{
  return trusted ? std::format("{:.1e}", e) : std::string("n/a");
}

/// κ from a quad GEPP: a lower bound once the reference is untrusted.
[[nodiscard]] std::string kap(double k)
{
  return reference_trusted(k) ? std::format("{:.1e}", k)
                              : std::format(">= {:.1e}", k);
}

/// The LU forward error, or "reported" when gtlu refused the matrix.
[[nodiscard]] std::string lu_err(const Lu& r, bool trusted)
{
  return r.ok ? err(r.fwd, trusted) : std::string("reported");
}

/// LU with threshold pivoting (dense structured matrices).
[[nodiscard]] Lu lu_t(const Matrix& m,
                      const std::vector<double>& b,
                      const std::vector<double>& ref,
                      bool transpose = false)
{
  return lu_solve(
      m, b, ref, Options {.pivoting = Pivoting::threshold}, transpose);
}

}  // namespace

TEST_SUITE("report")
{
  TEST_CASE("report: Hilbert" * doctest::skip())
  {
    std::println("\n## Hilbert (b = H x, x = ones; reference: exact inverse)");
    std::println("| n | kappa_true | condest | omega | fwd err | verdict |");
    std::println("|---|---|---|---|---|---|");
    for (int n = 4; n <= 14; ++n) {
      const auto m = gal("hilbert", n);
      const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
      double kq = 0;
      const auto ref =
          reference_solve(m, ones, /*transpose=*/false, &kq).value_or(ones);
      const auto r = lu_t(m, ones, ref);
      std::println("| {} | {:.2e} | {:.2e} | {:.1e} | {:.1e} | {} |",
                   n,
                   kq,
                   r.condest,
                   r.omega,
                   r.fwd,
                   verdict(r, kq));
    }
    for (int n = 4; n <= 20; ++n) {
      if (!dense_cholesky(gal("hilbert", n)).ok) {
        std::println("Cholesky (double) not PD first at n = {}", n);
        break;
      }
    }
  }

  TEST_CASE("report: Vandermonde, LU vs Bjorck-Pereyra" * doctest::skip())
  {
    std::println("\n## Vandermonde (f = cos 3x; reference: quad LU of fl(V))");
    std::println(
        "| nodes | n | kappa | LU fwd (primal) | BP fwd (primal) | LU fwd "
        "(dual) | BP fwd (dual) |");
    std::println("|---|---|---|---|---|---|---|");
    for (const std::string set : {"equi01",
                                  "equi11",
                                  "cheb",
                                  "lobatto",
                                  "clustered",
                                  "positive",
                                  "random"})
    {
      for (const int n : {10, 20, 30}) {
        const auto x = vandermonde_nodes(set, n);
        std::vector<double> f(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < f.size(); ++i) {
          f[i] = std::cos(3.0 * x[i]);
        }
        const auto m = gal("vandermonde:" + set, n);
        double kq = 0;
        const auto ref =
            reference_solve(m, f, /*transpose=*/false, &kq).value_or(f);
        const auto refd = reference_solve(m, f, /*transpose=*/true).value_or(f);
        const auto lp = lu_t(m, f, ref);
        const auto ld = lu_t(m, f, refd, /*transpose=*/true);
        const bool tr = reference_trusted(kq);
        std::println("| {} | {} | {} | {} | {} | {} | {} |",
                     set,
                     n,
                     kap(kq),
                     lu_err(lp, tr),
                     err(rel_diff1(bjorck_pereyra_primal(x, f), ref), tr),
                     lu_err(ld, tr),
                     err(rel_diff1(bjorck_pereyra_dual(x, f), refd), tr));
      }
    }
  }

  TEST_CASE("report: confluent Vandermonde, LU vs Bjorck-Elfving"
            * doctest::skip())
  {
    std::println(
        "\n## Confluent Vandermonde (reference: Bjorck-Elfving in quad)");
    std::println(
        "| nodes | mult | n | kappa | LU fwd | BE fwd | LU fwd (dual) | BE fwd "
        "(dual) |");
    std::println("|---|---|---|---|---|---|---|---|");
    for (const std::string set : {"cheb", "equi11"}) {
      for (const int p : {2, 3, 4}) {
        for (const int k : {3, 5, 8}) {
          const int n = k * p;
          const auto nodes = vandermonde_nodes(set, k);
          const auto m =
              gal(std::format("confluent_vandermonde:{}:{}", set, p), n);
          const auto f = ramp(n);
          double kq = 0;
          (void)reference_solve(m, f, /*transpose=*/false, &kq);
          const auto ref =
              confluent_bp(nodes, p, f, /*dual=*/false, /*quad=*/true);
          const auto refd =
              confluent_bp(nodes, p, f, /*dual=*/true, /*quad=*/true);
          const auto lp = lu_t(m, f, ref);
          const auto ld = lu_t(m, f, refd, /*transpose=*/true);
          std::println(
              "| {} | {} | {} | {:.1e} | {:.1e} | {:.1e} | {:.1e} | {:.1e} |",
              set,
              p,
              n,
              kq,
              lp.ok ? lp.fwd : 1.0,
              rel_diff1(confluent_bp(nodes, p, f, /*dual=*/false), ref),
              ld.ok ? ld.fwd : 1.0,
              rel_diff1(confluent_bp(nodes, p, f, /*dual=*/true), refd));
        }
      }
    }
    std::println("\nnear-confluent (cheb, n = 8): kappa against delta");
    for (const std::string d : {"1e-2", "1e-4", "1e-6", "1e-8"}) {
      double kq = 0;
      (void)reference_solve(gal("vandermonde:nearconf" + d, 8),
                            std::vector<double>(8, 1.0),
                            /*transpose=*/false,
                            &kq);
      std::println("  delta {}: kappa1 {:.2e}", d, kq);
    }
  }

  TEST_CASE("report: Cauchy, LU vs structured LDU" * doctest::skip())
  {
    std::println(
        "\n## Cauchy (reference: the explicit inverse in quad; exact kappa)");
    std::println("| nodes | n | kappa | LU fwd | LDU fwd | LU growth |");
    std::println("|---|---|---|---|---|---|");
    for (const std::string set :
         {"interlaced", "clustered", "random", "hilbert"})
    {
      for (const int n : {6, 10, 14}) {
        const auto [x, y] = cauchy_nodes(set, n);
        const auto m = gal("cauchy:" + set, n);
        const auto b = ramp(n);
        double kq = 0;
        const auto exact = cauchy_reference(x, y, b, &kq);
        const bool tr = exact.has_value();
        const auto ref = exact.value_or(b);
        const auto lu = lu_t(m, b, ref);
        const auto s = cauchy_ldu_solve(x, y, b);
        std::println("| {} | {} | {:.1e} | {} | {} | {} |",
                     set,
                     n,
                     kq,
                     lu_err(lu, tr),
                     s ? err(rel_diff1(*s, ref), tr) : "refused",
                     lu.ok ? std::format("{:.1e}", lu.growth) : "-");
      }
    }
  }

  TEST_CASE("report: GKO vs LU (Cauchy-like, transformed Toeplitz)"
            * doctest::skip())
  {
    std::println("\n## Cauchy-like, GKO (reference: quad LU of fl(C))");
    std::println(
        "| case | n | kappa | LU fwd | GKO fwd | LU growth | GKO growth |");
    std::println("|---|---|---|---|---|---|---|");
    for (const std::string name : {"cauchy_like:1:interlaced",
                                   "cauchy_like:2:interlaced",
                                   "cauchy_like:3:interlaced",
                                   "cauchy_like:2:random",
                                   "cauchy_like:2:clustered",
                                   "loewner:rlc6"})
    {
      for (const int n : {6, 8, 12}) {
        const auto m = make_structured(name, n).value_or(Matrix {});
        const auto c = cauchy_like_generators(name, n);
        if (m.n == 0 || !c) {
          continue;
        }
        const auto b = ramp(n);
        double kq = 0;
        const auto ref =
            reference_solve(m, b, /*transpose=*/false, &kq).value_or(b);
        const auto lu = lu_t(m, b, ref);
        const auto g = gko_solve(*c, b);
        const bool tr = reference_trusted(kq);
        std::println("| {} | {} | {} | {} | {} | {} | {:.1e} |",
                     name,
                     n,
                     kap(kq),
                     lu_err(lu, tr),
                     g.ok ? err(rel_diff1(g.x, ref), tr) : "refused",
                     lu.ok ? std::format("{:.1e}", lu.growth) : "-",
                     g.growth);
      }
    }
    std::println("\n## Toeplitz through the DFT to Cauchy-like, GKO");
    std::println(
        "| matrix | n | kappa | LU fwd | GKO fwd | Levinson fwd | GKO growth "
        "|");
    std::println("|---|---|---|---|---|---|---|");
    for (const std::string t : {"kms", "prolate", "toeplitz_bidiag"}) {
      for (const int n : {50, 200, 1000}) {
        const auto m = gal(t, n);
        const auto tv = toeplitz_vectors(m);
        if (!tv) {
          continue;
        }
        const auto b = ramp(n);
        double kq = 0;
        const auto ref =
            reference_solve(m, b, /*transpose=*/false, &kq).value_or(b);
        const auto lu = lu_t(m, b, ref);
        const auto g = gko_toeplitz_solve(tv->first, tv->second, b);
        const bool sym = tv->first == tv->second;
        const bool tr = reference_trusted(kq);
        std::println(
            "| {} | {} | {} | {} | {} | {} | {:.1e} |",
            t,
            n,
            kap(kq),
            lu_err(lu, tr),
            g.ok ? err(rel_diff1(g.x, ref), tr) : "refused",
            sym ? levinson(tv->first, b)
                      .transform([&](const std::vector<double>& v)
                                 { return err(rel_diff1(v, ref), tr); })
                      .value_or("refused")
                : std::string("-"),
            g.growth);
      }
    }
  }

  TEST_CASE("report: block Toeplitz, LU vs block Levinson" * doctest::skip())
  {
    std::println(
        "\n## Multichannel Yule-Walker, VAR(p) on b sites (reference: the "
        "true coefficients)");
    std::println(
        "| b | p | rho | n | kappa | LU fwd | Levinson fwd | LU growth |");
    std::println("|---|---|---|---|---|---|---|---|");
    for (const std::string spec : {"3:2:0.5",
                                   "3:4:0.5",
                                   "6:6:0.5",
                                   "10:6:0.5",
                                   "10:12:0.5",
                                   "10:6:0.99",
                                   "10:6:0.9999",
                                   "10:6:0.999999",
                                   "6:6:0.99999999",
                                   "6:6:0.9999999999"})
    {
      const auto vc = var_case(spec);
      const auto m = make_structured("block_toeplitz:var:" + spec, 0);
      if (!vc || !m) {
        continue;
      }
      const int n = vc->b * vc->p;
      std::vector<double> lu_x(vc->a.size());
      double kq = 0;
      double growth = 0;
      bool ok = true;
      for (int c = 0; c < vc->b; ++c) {
        std::vector<double> y(static_cast<std::size_t>(n));
        std::vector<double> x(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
          const auto k = (static_cast<std::size_t>(i) * vc->b) + c;
          y[static_cast<std::size_t>(i)] = vc->rhs[k];
          x[static_cast<std::size_t>(i)] = vc->a[k];
        }
        if (c == 0) {
          (void)reference_solve(*m, y, /*transpose=*/false, &kq);
        }
        const auto r = lu_t(*m, y, x);
        ok = ok && r.ok;
        growth = std::max(growth, r.growth);
        for (int i = 0; i < n && r.ok; ++i) {
          lu_x[(static_cast<std::size_t>(i) * vc->b) + c] =
              r.x[static_cast<std::size_t>(i)];
        }
      }
      const auto lev = block_levinson(vc->gamma, vc->b, vc->p);
      const auto parts = split_spec(spec);
      std::println(
          "| {} | {} | {} | {} | {} | {} | {} | {} |",
          parts[0],
          parts[1],
          parts[2],
          n,
          kap(kq),
          ok ? std::format("{:.1e}", rel_diff1(lu_x, vc->a)) : "reported",
          lev ? std::format("{:.1e}", rel_diff1(*lev, vc->a)) : "refused",
          ok ? std::format("{:.1e}", growth) : "-");
    }
    std::println("\n## BCCB (exact spectrum by the 2-D DFT) and BTTB");
    std::println("| matrix | n | kappa1 | LU fwd |");
    std::println("|---|---|---|---|");
    for (const auto& [name, n] :
         std::vector<std::pair<std::string, int>> {{"bccb:exp:2", 400},
                                                   {"bccb:stencil9:0.1", 400},
                                                   {"bccb:stencil9:1e-8", 400},
                                                   {"bttb:exp:2", 400},
                                                   {"bttb:exp:20", 400}})
    {
      const auto m = make_structured(name, n);
      if (!m) {
        continue;
      }
      const auto b = ramp(m->n);
      double kq = 0;
      const auto ref =
          reference_solve(*m, b, /*transpose=*/false, &kq).value_or(b);
      if (name.starts_with("bccb")) {
        std::vector<double> col(static_cast<std::size_t>(m->n), 0.0);
        for (const auto& e : m->entries) {
          if (e.col == 0) {
            col[static_cast<std::size_t>(e.row)] = e.value;
          }
        }
        kq = bccb_spectrum(col, 20).kappa1;
      }
      std::println("| {} | {} | {} | {} |",
                   name,
                   m->n,
                   kap(kq),
                   lu_err(lu_t(*m, b, ref), reference_trusted(kq)));
    }
  }

  TEST_CASE("report: scalar Yule-Walker, LU vs Levinson-Durbin"
            * doctest::skip())
  {
    std::println(
        "\n## AR(p) Yule-Walker (reference: the true phi; S ratio = max S / "
        "min S, the kappa2 bound)");
    std::println(
        "| spec | n | S ratio | kappa | LU fwd | Levinson fwd | LU growth |");
    std::println("|---|---|---|---|---|---|---|");
    for (const std::string spec :
         {"2:0.9", "6:0.9", "2:0.999", "2:0.99999", "4:0.999999"})
    {
      for (const int n : {64, 1000}) {
        const auto ar = ar_case(spec, n);
        const auto m = make_structured("toeplitz:ar:" + spec, n);
        if (!ar || !m) {
          continue;
        }
        double kq = 0;
        if (n <= 64) {
          (void)reference_solve(*m, ar->rhs, /*transpose=*/false, &kq);
        }
        const auto lu = lu_t(*m, ar->rhs, ar->x);
        std::println(
            "| {} | {} | {:.1e} | {} | {} | {} | {:.2f} |",
            spec,
            n,
            ar->spectral_ratio,
            n <= 64 ? kap(kq) : std::string("-"),
            lu_err(lu, /*trusted=*/true),
            levinson(ar->gamma, ar->rhs)
                .transform(
                    [&](const std::vector<double>& v)
                    { return err(rel_diff1(v, ar->x), /*trusted=*/true); })
                .value_or("refused"),
            lu.growth);
      }
    }
  }

  TEST_CASE("report: Yule-Walker on CEN PLP inflows" * doctest::skip())
  {
    const char* dir =
        std::getenv("GTOPT_CASES_DIR");  // NOLINT(concurrency-mt-unsafe)
    const auto s = dir == nullptr
        ? std::nullopt
        : plp_inflows(std::filesystem::path(dir)
                      / "chile/medium_long_term/plp_2y/source/plpaflce.dat.xz");
    if (!s) {
      std::println("\n(PLP inflows: GTOPT_CASES_DIR unset, skipped)");
      return;
    }
    std::println(
        "\n## PAR(p) / VAR(p) Yule-Walker on the CEN PLP inflows (815 "
        "months, deseasonalised; reference: quad LU)");
    std::println(
        "| sites | p | n | kappa | LU fwd | Levinson fwd | LU growth |");
    std::println("|---|---|---|---|---|---|---|");
    const auto col0 = [](const std::vector<double>& v, int n, int b)
    {
      std::vector<double> c(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        c[static_cast<std::size_t>(i)] =
            v[static_cast<std::size_t>(i) * static_cast<std::size_t>(b)];
      }
      return c;
    };
    for (const auto& [b, first, p] :
         std::vector<std::tuple<int, int, int>> {{1, 0, 12},
                                                 {1, 0, 64},
                                                 {1, 0, 400},
                                                 {1, 3, 12},
                                                 {1, 9, 64},
                                                 {4, 0, 6},
                                                 {10, 0, 2},
                                                 {10, 0, 6},
                                                 {10, 0, 12},
                                                 {10, 0, 24}})
    {
      const auto yw = inflow_yule_walker(*s, b, p, first);
      if (!yw) {
        continue;
      }
      const auto m = var_matrix(*yw);
      const auto rhs = col0(yw->rhs, m.n, b);
      double kq = 0;
      const auto ref =
          reference_solve(m, rhs, /*transpose=*/false, &kq).value_or(rhs);
      const bool tr = reference_trusted(kq);
      const auto lu = lu_t(m, rhs, ref);
      std::string lev;
      if (b == 1) {
        lev = levinson(
                  std::vector<double>(yw->gamma.begin(), yw->gamma.end() - 1),
                  rhs)
                  .transform([&](const std::vector<double>& v)
                             { return err(rel_diff1(v, ref), tr); })
                  .value_or("refused");
      } else {
        lev =
            block_levinson(yw->gamma, b, p)
                .transform([&](const std::vector<double>& v)
                           { return err(rel_diff1(col0(v, m.n, b), ref), tr); })
                .value_or("refused");
      }
      std::println("| {} | {} | {} | {} | {} | {} | {:.2f} |",
                   b == 1 ? s->names[static_cast<std::size_t>(first)]
                          : std::format("{} largest", b),
                   p,
                   m.n,
                   kap(kq),
                   lu_err(lu, tr),
                   lev,
                   lu.growth);
    }
  }

  TEST_CASE("report: non-symmetric Toeplitz, LU vs GKO vs Trench"
            * doctest::skip())
  {
    std::println(
        "\n## Non-symmetric Toeplitz (reference: quad LU; triangular: the "
        "exact series inverse)");
    std::println(
        "| matrix | n | kappa | LU fwd | GKO fwd | Trench fwd | growth "
        "static | growth threshold |");
    std::println("|---|---|---|---|---|---|---|---|");
    for (const std::string name : {"toeplitz:grcar:3",
                                   "toeplitz:convdiff:0.1",
                                   "toeplitz:convdiff:1",
                                   "toeplitz:convdiff:1.9",
                                   "toeplitz:convdiff:2.1",
                                   "toeplitz:convdiff:10",
                                   "toeplitz:convdiff:1000",
                                   "toeplitz:lower:0.9",
                                   "toeplitz:lower:1.05",
                                   "toeplitz:lower:1.2:0",
                                   "toeplitz:upper:1.2:5",
                                   "toeplitz:deconv:2",
                                   "toeplitz:deconv:2:1.6",
                                   "toeplitz:deconv:3",
                                   "toeplitz:indef:zero_diag",
                                   "toeplitz:indef:minor2"})
    {
      for (const int n : {64, 200}) {
        const auto m = make_structured(name, n);
        if (!m) {
          continue;
        }
        const auto tv = toeplitz_vectors(*m);
        const auto b = ramp(n);
        double kq = 0;
        auto ref = reference_solve(*m, b, /*transpose=*/false, &kq).value_or(b);
        bool tr = reference_trusted(kq);
        const auto f = split_spec(name);
        if (f[1] == "lower" || f[1] == "upper") {
          const auto a = triangular_toeplitz_coeffs(
              std::stod(f[2]), f.size() > 3 ? std::stoi(f[3]) : 2, n);
          auto bj = b;
          if (f[1] == "upper") {
            std::ranges::reverse(bj);
          }
          if (auto ex = lower_toeplitz_solve(a, bj)) {
            if (f[1] == "upper") {
              std::ranges::reverse(*ex);
            }
            ref = *ex;
            tr = true;
          }
        }
        const auto lu = lu_t(*m, b, ref);
        // static order (no pivoting): its growth, or "reported" when the
        // pattern has no diagonal to analyse / a pivot fails
        double gs = -1.0;
        if (auto sy = analyze(Backend::builtin, m->pattern, Options {})) {
          Numeric ns(*sy);
          const auto fs = ns.factor(vals(*m));
          gs = fs ? ns.stats().last_growth : -1.0;
        }
        const auto g =
            tv ? gko_toeplitz_solve(tv->first, tv->second, b) : GkoResult {};
        std::println(
            "| {} | {} | {} | {} | {} | {} | {} | {:.1e} |",
            name,
            n,
            kap(kq),
            lu_err(lu, tr),
            g.ok ? err(rel_diff1(g.x, ref), tr) : "refused",
            tv ? toeplitz_levinson(tv->first, tv->second, b)
                     .transform([&](const std::vector<double>& v)
                                { return err(rel_diff1(v, ref), tr); })
                     .value_or("refused")
               : std::string("-"),
            gs > 0 ? std::format("{:.1e}", gs) : std::string("reported"),
            lu.growth);
      }
    }
    std::println(
        "\n## Deconvolution: the forward error follows kappa x noise "
        "(n = 64, x = sin(3 i / n), b = A x (1 + delta sin(17 i)))");
    std::println("| blur | kappa | delta | LU fwd | kappa x delta |");
    std::println("|---|---|---|---|---|");
    for (const std::string name :
         {"toeplitz:deconv:1.5", "toeplitz:deconv:2", "toeplitz:deconv:2.5"})
    {
      const int n = 64;
      const auto m = make_structured(name, n).value_or(Matrix {});
      std::vector<double> x(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i)] = std::sin(3.0 * i / n);
      }
      std::vector<double> b(static_cast<std::size_t>(n), 0.0);
      for (const auto& e : m.entries) {
        b[static_cast<std::size_t>(e.row)] +=
            e.value * x[static_cast<std::size_t>(e.col)];
      }
      double kq = 0;
      (void)reference_solve(m, b, /*transpose=*/false, &kq);
      for (const double delta : {0.0, 1e-12, 1e-8, 1e-4}) {
        auto bn = b;
        for (int i = 0; i < n; ++i) {
          bn[static_cast<std::size_t>(i)] *= 1.0 + (delta * std::sin(17.0 * i));
        }
        const auto lu = lu_t(m, bn, x);
        std::println("| {} | {} | {:.0e} | {} | {:.1e} |",
                     name,
                     kap(kq),
                     delta,
                     lu_err(lu, /*trusted=*/true),
                     kq * delta);
      }
    }
  }

  TEST_CASE("report: all-at-once BDF (block lower-triangular Toeplitz)"
            * doctest::skip())
  {
    // gtopt-dynamics Newton matrices of the real-case bundle
    const char* dir =
        std::getenv("GTLU_REAL_DIR");  // NOLINT(concurrency-mt-unsafe)
    if (dir == nullptr || *dir == '\0') {
      std::println("\n(all-at-once BDF: GTLU_REAL_DIR unset, skipped)");
      return;
    }
    const std::filesystem::path base(dir);
    std::println(
        "\n## All-at-once BDF on gtopt-dynamics DAEs (reference: block "
        "forward substitution, one LU of D and T block solves)");
    std::println(
        "| case | BDF | T | n | nnz(A) | fill(L+U) | fill / (T fill(D)) | LU "
        "factor+solve s | fwd subst s | rel diff | LU omega |");
    std::println("|---|---|---|---|---|---|---|---|---|---|---|");
    struct Case
    {
      std::string name;
      std::string newton;
      double h;
      double alpha_dump;
      std::vector<int> ts;
    };
    for (const auto& c : std::vector<Case> {{.name = "kundur_k2a",
                                             .newton = "dae_newton_prefault",
                                             .h = 1e-4,
                                             .alpha_dump = 1e4,
                                             .ts = {4, 8}},
                                            {.name = "ieee39_ufls",
                                             .newton = "dae_newton_prefault",
                                             .h = 1e-4,
                                             .alpha_dump = 1e4,
                                             .ts = {4, 16}},
                                            {.name = "cen_sen_2602",
                                             .newton = "dae_newton_fault",
                                             .h = 0.0,
                                             .alpha_dump = 0.0,
                                             .ts = {4, 16, 32}}})
    {
      const auto mn = read_mtx(base / c.name / (c.newton + ".mtx"));
      const auto rn = read_mtx(base / c.name / "dae_reinit_fault.mtx");
      if (!mn || !rn) {
        continue;
      }
      for (const int order : {1, 2}) {
        for (const int t : c.ts) {
          const auto stb =
              spacetime_blocks(*mn, *rn, t, order, c.h, c.alpha_dump);
          if (!stb) {
            continue;
          }
          const auto a = spacetime_matrix(*stb);
          const auto b = ramp(a.n);
          const auto t0 = std::chrono::steady_clock::now();
          const auto xf = spacetime_forward_solve(*stb, b);
          const auto t1 = std::chrono::steady_clock::now();
          const auto v = vals(a);
          auto sym = analyze(Backend::builtin, a.pattern, Options {});
          if (!sym || !xf) {
            continue;
          }
          Numeric num(*sym);
          auto x = b;
          const bool ok = num.factor(v).has_value() && num.solve(v, x);
          const auto t2 = std::chrono::steady_clock::now();
          auto sd = analyze(Backend::builtin, stb->diag.pattern, Options {});
          std::size_t fill_d = 0;
          if (sd) {
            Numeric nd(*sd);
            if (nd.factor(vals(stb->diag))) {
              fill_d = nd.fill_nnz();
            }
          }
          const auto fill = ok ? num.fill_nnz() : 0;
          std::println(
              "| {} | {} | {} | {} | {} | {} | {:.2f} | {:.3f} | {:.3f} | {} | "
              "{} |",
              c.name,
              order,
              t,
              a.n,
              a.entries.size(),
              fill,
              fill_d > 0 ? static_cast<double>(fill)
                      / (static_cast<double>(fill_d) * t)
                         : 0.0,
              std::chrono::duration<double>(t2 - t1).count(),
              std::chrono::duration<double>(t1 - t0).count(),
              ok ? std::format("{:.1e}", rel_diff1(x, *xf)) : "reported",
              ok ? std::format("{:.1e}",
                               backward_error(a.pattern, v, x, b).value_or(1.0))
                 : "-");
        }
      }
    }
  }

  TEST_CASE("report: Hadamard growth" * doctest::skip())
  {
    std::println("\n## Hadamard (Sylvester), GEPP growth (bound: n)");
    for (const int n : {8, 16, 64, 256, 1024}) {
      const auto m = gal("hadamard", n);
      const auto b = ramp(n);
      const auto r = lu_t(m, b, b);
      std::println(
          "  n {:5}: growth {:.3g}, omega {:.1e}", n, r.growth, r.omega);
    }
  }

  TEST_CASE("report: moments, monomial Hankel vs Chebyshev T+H"
            * doctest::skip())
  {
    std::println("\n## Moment matrices, w = 1 on [-1, 1]");
    std::println("| n | kappa (monomial Hankel) | kappa (Chebyshev T+H) |");
    std::println("|---|---|---|");
    int chol = -1;
    for (int n = 4; n <= 20; n += 2) {
      double kh = 0;
      double kt = 0;
      const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
      (void)reference_solve(
          make_structured("moment_hankel:legendre", n).value_or(Matrix {}),
          ones,
          /*transpose=*/false,
          &kh);
      (void)reference_solve(
          make_structured("th:chebyshev_moments", n).value_or(Matrix {}),
          ones,
          /*transpose=*/false,
          &kt);
      std::println("| {} | {:.2e} | {:.2e} |", n, kh, kt);
    }
    for (int n = 4; n <= 40 && chol < 0; ++n) {
      if (!dense_cholesky(
               make_structured("moment_hankel:legendre", n).value_or(Matrix {}))
               .ok)
      {
        chol = n;
      }
    }
    std::println(
        "Cholesky (double) of the monomial moment Hankel fails first at n = {}",
        chol);
  }

  TEST_CASE("report: circulant, exact kappa vs condest" * doctest::skip())
  {
    std::println("\n## Circulant (exact spectrum by the DFT)");
    std::println(
        "| variant | n | rank | kappa1 exact | kappa2 exact | condest | LU |");
    std::println("|---|---|---|---|---|---|---|");
    for (const std::string v : {"random:3",
                                "laplacian:0.5",
                                "laplacian:1e-8",
                                "laplacian:1e-12",
                                "laplacian:1e-14",
                                "laplacian",
                                "zero_sum",
                                "band3"})
    {
      const int n = 256;
      const auto c = circulant_column(v, n);
      const auto m = make_structured("circulant:" + v, n);
      if (!c || !m) {
        continue;
      }
      const auto sp = circulant_spectrum(*c);
      const auto b = ramp(n);
      const auto ref = circulant_solve(*c, b).value_or(b);
      const auto r = lu_t(*m, b, ref);
      std::println("| {} | {} | {} | {:.2e} | {:.2e} | {:.2e} | {} |",
                   v,
                   n,
                   sp.rank,
                   sp.kappa1,
                   sp.kappa2,
                   r.condest,
                   r.ok ? std::format("fwd {:.1e}", r.fwd)
                        : std::format("reported ({})", status_text(r.status)));
    }
  }

  TEST_CASE("report: Kronecker periods, BTF" * doctest::skip())
  {
    std::println("\n## I_T (x) A: BTF finds the T periods");
    const auto net = make_random(
        "geometric", RandomParams {{"n", 200}, {"d", 5}, {"form", 1}}, 1);
    if (!net) {
      return;
    }
    for (const double coupling : {0.0, -0.5}) {
      const auto p = periods(*net, 6, coupling);
      Options o;
      o.pivoting = Pivoting::threshold;
      o.ordering = Ordering::btf;
      auto sym = analyze(Backend::builtin, p.pattern, o);
      if (!sym) {
        continue;
      }
      Numeric num(*sym);
      if (num.factor(vals(p))) {
        std::println("  coupling {}: n {}, btf blocks {}, largest {}",
                     coupling,
                     p.n,
                     num.stats().btf_blocks,
                     num.stats().btf_largest_block);
      }
    }
  }
}
