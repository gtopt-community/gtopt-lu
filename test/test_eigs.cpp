// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/dense_eig.hpp>
#include <gtlu/eigs.hpp>

#include "eig_util.hpp"

using namespace gtlu;
using namespace gtlu::test;

namespace
{

using Sz = std::size_t;

std::vector<Complex> lambdas(const EigsResult& r)
{
  std::vector<Complex> out;
  out.reserve(r.pairs.size());
  for (const auto& p : r.pairs) {
    out.push_back(p.lambda);
  }
  return out;
}

void check_one(const SparseMatrix& j,
               const SparseMatrix& e,
               const std::vector<Complex>& ref,
               Complex sigma,
               Index nev,
               ShiftLu strategy,
               ComplexForm form,
               double tol);

/// Run shift-invert Krylov–Schur at σ and compare with the dense
/// reference spectrum `ref`.
void check_against(const SparseMatrix& j,
                   const SparseMatrix& e,
                   const std::vector<Complex>& ref,
                   Complex sigma,
                   Index nev,
                   ShiftLu strategy,
                   double tol)
{
  CAPTURE(sigma);
  // the real 2n form always; the native complex LU too when built in
  for (const auto form : {ComplexForm::real2n, ComplexForm::native}) {
    if (form == ComplexForm::native && !native_complex_available()) {
      continue;
    }
    CAPTURE(static_cast<int>(form));
    check_one(j, e, ref, sigma, nev, strategy, form, tol);
  }
}

void check_one(const SparseMatrix& j,
               const SparseMatrix& e,
               const std::vector<Complex>& ref,
               Complex sigma,
               Index nev,
               ShiftLu strategy,
               ComplexForm form,
               double tol)
{
  auto solver =
      LuShiftSolver::create(j, e, {.complex_form = form, .strategy = strategy})
          .value();
  CHECK(solver->complex_form() == form);
  auto r = eigs_shift_invert(j, e, sigma, *solver, {.nev = nev});
  REQUIRE(r.has_value());
  CHECK(r->converged);
  REQUIRE(r->pairs.size() == static_cast<Sz>(nev));
  // every returned λ is an eigenvalue, and none inside the disk of the
  // returned ones is missing (ties at the rim, a conjugate pair, may go
  // either way)
  const auto got = lambdas(*r);
  CHECK(match_error(got, ref) <= tol);
  for (const Complex l : ref) {
    if (std::abs(l - r->shift_used) < r->radius * (1.0 - 1e-6)) {
      CAPTURE(l);
      CHECK(match_error(std::vector<Complex> {l}, got) <= tol);
    }
  }
  for (const auto& p : r->pairs) {
    CAPTURE(p.lambda);
    CHECK(p.residual <= k_floor);
    CHECK(p.accurate);
  }
}

}  // namespace

TEST_CASE(
    "eigs_shift_invert: standard problem vs the dense reference")  // NOLINT
{
  constexpr Index n = 300;
  const auto a = random_sparse(n, 3, 0.0, 42);
  const auto e = identity(n);
  auto ref = dense_eigvals(sparse_to_dense(a), n);
  REQUIRE(ref.has_value());
  for (const auto strategy : {ShiftLu::static_blocks, ShiftLu::threshold}) {
    CAPTURE(static_cast<int>(strategy));
    check_against(a, e, *ref, {0.3, 0.0}, 6, strategy, 1e-10);
    check_against(a, e, *ref, {0.1, 1.2}, 8, strategy, 1e-10);
    check_against(a, e, *ref, {-1.0, -0.7}, 5, strategy, 1e-10);
  }
}

TEST_CASE("eigs_shift_invert: descriptor pencil, singular E")  // NOLINT
{
  // J = [Jxx Jxy; Jyx Jyy], E = diag(1, .., 1, 0, .., 0): the finite
  // eigenvalues are those of A_s = Jxx − Jxy Jyy^-1 Jyx
  constexpr Index nx = 60;
  constexpr Index ny = 90;
  constexpr Index n = nx + ny;
  auto j = random_sparse(n, 3, 0.0, 9);
  // a well-conditioned algebraic block: lift the diagonal of Jyy
  for (Index c = nx; c < n; ++c) {
    for (Index q = j.pattern.col_ptr[c]; q < j.pattern.col_ptr[c + 1]; ++q) {
      if (j.pattern.row_idx[q] == c) {
        j.values[static_cast<Sz>(q)] += 6.0;
      }
    }
  }
  std::vector<double> ed(static_cast<Sz>(n), 0.0);
  std::fill_n(ed.begin(), nx, 1.0);
  const auto e = sparse_diagonal(ed);
  // dense reference by elimination (the sparse solver never does this)
  const auto jd = sparse_to_dense(j);
  const auto un = static_cast<Sz>(n);
  std::vector<double> as(static_cast<Sz>(nx * nx));
  for (Sz cx = 0; cx < static_cast<Sz>(nx); ++cx) {
    std::vector<Complex> jyy(static_cast<Sz>(ny) * static_cast<Sz>(ny));
    std::vector<Complex> rhs(static_cast<Sz>(ny));
    for (Sz i = 0; i < static_cast<Sz>(ny); ++i) {
      for (Sz k = 0; k < static_cast<Sz>(ny); ++k) {
        jyy[i + (k * ny)] = jd[(nx + i) + ((nx + k) * un)];
      }
      rhs[i] = jd[(nx + i) + (cx * un)];
    }
    dense_complex_solve(jyy, rhs, ny);
    for (Sz rx = 0; rx < static_cast<Sz>(nx); ++rx) {
      double s = jd[rx + (cx * un)];
      for (Sz i = 0; i < static_cast<Sz>(ny); ++i) {
        s -= jd[rx + ((nx + i) * un)] * rhs[i].real();
      }
      as[rx + (cx * nx)] = s;
    }
  }
  auto ref = dense_eigvals(as, nx);
  REQUIRE(ref.has_value());
  check_against(j, e, *ref, {0.0, 0.5}, 6, ShiftLu::static_blocks, 1e-9);
  check_against(j, e, *ref, {0.2, 0.0}, 6, ShiftLu::threshold, 1e-9);
}

TEST_CASE("eigs_shift_invert: a shift on an eigenvalue")  // NOLINT
{
  // upper triangular: eigenvalues = the diagonal 1..n, σ = 5 exactly
  constexpr Index n = 40;
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  std::mt19937_64 rng(1);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (Index k = 0; k < n; ++k) {
    r.push_back(k);
    c.push_back(k);
    v.push_back(static_cast<double>(k + 1));
    if (k + 2 < n) {
      r.push_back(k);
      c.push_back(k + 2);
      v.push_back(u(rng));
    }
  }
  const auto a = sparse_from_triplets(n, r, c, v).value();
  const auto e = identity(n);
  SUBCASE("perturbed and reported")
  {
    auto s = LuShiftSolver::create(a, e).value();
    auto res = eigs_shift_invert(a, e, {5.0, 0.0}, *s, {.nev = 3});
    REQUIRE(res.has_value());
    CHECK(res->shift_perturbations >= 1);
    CHECK(res->shift_used != res->shift);
    REQUIRE(!res->pairs.empty());
    CHECK(std::abs(res->pairs[0].lambda - 5.0) <= 1e-12);
    for (const auto& p : res->pairs) {
      CHECK(p.residual <= k_floor);
    }
  }
  SUBCASE("refused without perturbation: never garbage")
  {
    auto s = LuShiftSolver::create(a, e).value();
    auto res = eigs_shift_invert(
        a, e, {5.0, 0.0}, *s, {.nev = 3, .perturb_singular_shift = false});
    REQUIRE(!res.has_value());
    const auto st = res.error().status;
    CHECK((st == Status::singular || st == Status::tiny_pivot));
  }
  SUBCASE("complex shift on a real eigenvalue line")
  {
    auto s = LuShiftSolver::create(a, e).value();
    auto res = eigs_shift_invert(a, e, {5.0, 1e-3}, *s, {.nev = 2});
    REQUIRE(res.has_value());
    CHECK(std::abs(res->pairs[0].lambda - 5.0) <= 1e-12);
  }
}

TEST_CASE(
    "eigs_shift_invert: non-normal matrices (Grcar, Jordan-like)")  // NOLINT
{
  SUBCASE("Grcar: backward error at the floor, forward error within κ")
  {
    constexpr int n = 100;
    const auto gd = grcar(n, 3);
    const auto g = sparse_of(gd, n);
    const auto e = identity(n);
    auto ref = dense_eigvals(gd, n);
    REQUIRE(ref.has_value());
    for (const Complex sigma : {Complex {1.5, 1.5}, Complex {0.8, 2.0}}) {
      auto s = LuShiftSolver::create(g, e).value();
      auto r = eigs_shift_invert(g, e, sigma, *s, {.nev = 4});
      REQUIRE(r.has_value());
      // the attainable backward error of shift-invert on a non-normal
      // matrix is ~ eps κ(A − σI), not eps: each solve is backward
      // stable for its own perturbation, and ‖(A − σI)^-1‖ ≫ max|θ|
      auto smin = dense_sigma_min_shifted(gd, n, sigma);
      REQUIRE(smin.has_value());
      const double kappa = 6.0 / *smin;  // ‖A − σI‖2 <= ‖·‖1 ‖·‖∞ bound
      for (const auto& p : r->pairs) {
        CHECK(p.residual <= k_floor * kappa);
        // |λ − λ_ref| <~ κ(λ) · η · (‖A‖ + |λ|)  (first order)
        double best = 1e300;
        Complex near {};
        for (const Complex l : *ref) {
          if (std::abs(l - p.lambda) < best) {
            best = std::abs(l - p.lambda);
            near = l;
          }
        }
        auto kap = dense_eig_condition(gd, n, near);
        REQUIRE(kap.has_value());
        CHECK(best <= 1e3 * *kap * k_eps * 6.0);
      }
    }
  }
  SUBCASE("Jordan-like block, shift next to the defective eigenvalue")
  {
    // bidiagonal: λ0 on the diagonal, 1 above, ε in the corner: the
    // k eigenvalues are λ0 + ε^{1/k} ω_j (roots of unity), exquisitely
    // sensitive; the residuals stay at the floor all the same
    constexpr Index k = 6;
    constexpr Index n = 60;
    std::vector<double> d(static_cast<Sz>(n * n), 0.0);
    for (Index i = 0; i < n; ++i) {
      const auto ui = static_cast<Sz>(i);
      d[ui + (ui * n)] = i < k ? 2.0 : 5.0 + static_cast<double>(i);
      if (i + 1 < k) {
        d[ui + ((ui + 1) * n)] = 1.0;
      }
    }
    d[static_cast<Sz>(k - 1)] = 1e-12;  // ε at (k-1, 0)
    const auto a = sparse_of(d, n);
    const auto e = identity(n);
    auto s = LuShiftSolver::create(a, e).value();
    auto r = eigs_shift_invert(a, e, {2.0, 1e-4}, *s, {.nev = k});
    REQUIRE(r.has_value());
    CHECK(r->converged);
    REQUIRE(r->pairs.size() == static_cast<Sz>(k));
    const double rad = std::pow(1e-12, 1.0 / k);  // 1e-2
    for (const auto& p : r->pairs) {
      CHECK(p.residual <= k_floor);
      CHECK(std::abs(std::abs(p.lambda - 2.0) - rad) <= 1e-6);
    }
  }
}

TEST_CASE("eigs_shift_invert: Bauer–Fike and first-order bounds")  // NOLINT
{
  // A = S D S^-1, A + δA: every eigenvalue μ of A + δA lies within
  // κ2(S) ‖δA‖2 of the spectrum of A (Bauer & Fike, Numer. Math. 2
  // (1960) 137-141, doi:10.1007/BF01386217), and near a simple λ within
  // κ(λ) ‖δA‖2 + O(‖δA‖²)
  const std::vector<double> re {-2.0, -1.0, 0.5, 1.0, 3.0, 4.0};
  const std::vector<Complex> cx {{-0.2, 2.0}, {0.1, 1.0}, {-1.0, 0.4}};
  Index n = 0;
  const auto ad = prescribed(re, cx, 0.6, 21, n);
  std::vector<Complex> ref(re.begin(), re.end());
  for (const Complex l : cx) {
    ref.push_back(l);
    ref.push_back(std::conj(l));
  }
  // κ2(S) via the condition numbers: Bauer–Fike with κ2(S) is implied
  // by the per-eigenvalue bound for a diagonalisable A; use the latter
  std::mt19937_64 rng(77);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const double size : {1e-10, 1e-7}) {
    CAPTURE(size);
    auto pd = ad;
    double fro = 0.0;
    std::vector<double> delta(pd.size());
    for (auto& v : delta) {
      v = u(rng);
      fro = std::hypot(fro, v);
    }
    for (Sz i = 0; i < pd.size(); ++i) {
      delta[i] *= size / fro;  // ‖δA‖_F = size >= ‖δA‖_2
      pd[i] += delta[i];
    }
    const auto ap = sparse_of(pd, n);
    const auto e = identity(n);
    auto s = LuShiftSolver::create(ap, e).value();
    auto r = eigs_shift_invert(ap, e, {0.0, 0.8}, *s, {.nev = 6});
    REQUIRE(r.has_value());
    for (const auto& p : r->pairs) {
      CHECK(p.residual <= k_floor);
      double best = 1e300;
      Complex near {};
      for (const Complex l : ref) {
        if (std::abs(l - p.lambda) < best) {
          best = std::abs(l - p.lambda);
          near = l;
        }
      }
      auto kap = dense_eig_condition(ad, n, near);
      REQUIRE(kap.has_value());
      // first order, with a factor 2 for the O(‖δA‖²) term, plus the
      // roundoff of the solve itself
      CHECK(best <= (2.0 * *kap * size) + (1e3 * *kap * k_eps * 10.0));
    }
  }
}

TEST_CASE(
    "LuShiftSolver: one pattern, refactor along a sweep of shifts")  // NOLINT
{
  constexpr Index n = 200;
  const auto a = random_sparse(n, 3, 0.0, 3);
  const auto e = identity(n);
  for (const auto form : {ComplexForm::real2n, ComplexForm::native}) {
    auto s = LuShiftSolver::create(a, e, {.complex_form = form}).value();
    const bool native = s->complex_form() == ComplexForm::native;
    CHECK(native
          == (form == ComplexForm::native && native_complex_available()));
    CHECK(s->name()
          == (native ? "gtlu-builtin-complex" : "gtlu-builtin-real2n"));
    for (int k = 0; k < 6; ++k) {
      auto r = eigs_shift_invert(
          a, e, {0.0, 0.3 * static_cast<double>(k + 1)}, *s, {.nev = 4});
      REQUIRE(r.has_value());
    }
    CHECK(s->stats().factors >= 1);
    CHECK(s->stats().refactors >= 4);
    CHECK(s->stats().dim == (native ? n : 2 * n));
    CHECK(s->stats().fill_nnz > 0);
    CHECK(s->stats().max_berr >= 0.0);
    CHECK(s->stats().max_berr <= k_floor);
  }
}

TEST_CASE(
    "spectral_abscissa: rightmost pair of a prescribed spectrum")  // NOLINT
{
  // stable spectrum with a weakly damped pair; the search must find it
  const std::vector<double> re {-4.0, -3.0, -0.6};
  const std::vector<Complex> cx {
      {-0.05, 3.4}, {-0.5, 6.8}, {-0.5, 7.0}, {-2.0, 1.0}, {-1.0, 12.0}};
  Index n = 0;
  const auto ad = prescribed(re, cx, 0.3, 4, n);
  const auto a = sparse_of(ad, n);
  const auto e = identity(n);
  auto s = LuShiftSolver::create(a, e).value();
  auto r = spectral_abscissa(a,
                             e,
                             *s,
                             {.omega_max = 15.0,
                              .initial_shifts = 4,
                              .strip_halfwidth = 0.3,
                              .eigs = {.nev = 3}});
  REQUIRE(r.has_value());
  CHECK(r->abscissa == doctest::Approx(-0.05).epsilon(1e-10));
  CHECK(r->rightmost.imag() == doctest::Approx(3.4).epsilon(1e-10));
  CHECK(r->min_damping
        == doctest::Approx(0.05 / std::hypot(0.05, 3.4)).epsilon(1e-9));
  CHECK(r->gaps.empty());
  CHECK(r->refactorizations >= 1);
  CHECK(r->max_residual <= k_floor);
}

TEST_CASE(
    "lanczos_shift_invert: 2-D Laplacian, standard and generalized")  // NOLINT
{
  constexpr Index g = 18;
  constexpr Index n = g * g;
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  const auto id = [](Index i, Index j) { return (i * g) + j; };
  for (Index i = 0; i < g; ++i) {
    for (Index j = 0; j < g; ++j) {
      r.push_back(id(i, j));
      c.push_back(id(i, j));
      v.push_back(4.0);
      for (const auto& [di, dj] : {std::pair {1, 0}, std::pair {0, 1}}) {
        if (i + di < g && j + dj < g) {
          r.push_back(id(i, j));
          c.push_back(id(i + di, j + dj));
          v.push_back(-1.0);
          r.push_back(id(i + di, j + dj));
          c.push_back(id(i, j));
          v.push_back(-1.0);
        }
      }
    }
  }
  const auto k = sparse_from_triplets(n, r, c, v).value();
  SUBCASE("M = I: analytic spectrum")
  {
    std::vector<double> exact;
    for (Index p = 1; p <= g; ++p) {
      for (Index q = 1; q <= g; ++q) {
        const double sp = std::sin(p * std::numbers::pi / (2.0 * (g + 1)));
        const double sq = std::sin(q * std::numbers::pi / (2.0 * (g + 1)));
        exact.push_back(4.0 * ((sp * sp) + (sq * sq)));
      }
    }
    const auto m = identity(n);
    auto s = LuRealShiftSolver::create(k, m).value();
    for (const double sigma : {0.0, 3.3, 7.9}) {
      CAPTURE(sigma);
      auto res = lanczos_shift_invert(k, m, sigma, *s, {.nev = 6});
      REQUIRE(res.has_value());
      CHECK(res->converged);
      std::ranges::sort(exact,
                        [&](double a, double b)
                        { return std::abs(a - sigma) < std::abs(b - sigma); });
      for (const auto& p : res->pairs) {
        double best = 1e300;
        for (Sz i = 0; i < 8; ++i) {
          best = std::min(best, std::abs(p.lambda - exact[i]));
        }
        CHECK(best <= 1e-11);
        CHECK(p.residual <= k_floor);
      }
    }
  }
  SUBCASE("M diagonal positive vs the dense reference")
  {
    std::mt19937_64 rng(8);  // NOLINT(bugprone-random-generator-seed)
    std::uniform_real_distribution<double> u(0.5, 2.0);
    std::vector<double> md(static_cast<Sz>(n));
    for (auto& x : md) {
      x = u(rng);
    }
    const auto m = sparse_diagonal(md);
    // reference: eig(M^-1/2 K M^-1/2)
    auto kd = sparse_to_dense(k);
    const auto un = static_cast<Sz>(n);
    for (Sz j = 0; j < un; ++j) {
      for (Sz i = 0; i < un; ++i) {
        kd[i + (j * un)] /= std::sqrt(md[i] * md[j]);
      }
    }
    auto ref = dense_sym_eig(kd, n, /*want_vectors=*/false);
    REQUIRE(ref.has_value());
    auto s = LuRealShiftSolver::create(k, m).value();
    auto res = lanczos_shift_invert(k, m, 2.5, *s, {.nev = 5});
    REQUIRE(res.has_value());
    for (const auto& p : res->pairs) {
      double best = 1e300;
      for (const double l : ref->values) {
        best = std::min(best, std::abs(l - p.lambda));
      }
      CHECK(best <= 1e-11);
      CHECK(p.residual <= k_floor);
      // M-normalised
      double xmx = 0.0;
      for (Sz i = 0; i < un; ++i) {
        xmx += p.x[i] * md[i] * p.x[i];
      }
      CHECK(xmx == doctest::Approx(1.0).epsilon(1e-12));
    }
  }
}

TEST_CASE(
    "lanczos_shift_invert: Wilkinson W+21, shift between a close pair")  // NOLINT
{
  // the two largest eigenvalues of W+21 agree to ~7e-14 (Wilkinson 1965
  // §5.45).  σ halfway between them: J − σI is singular to working
  // precision.  With pivot_tolerance 0 the shift stays put and both
  // eigenvalues come out, separated, with orthogonal eigenvectors.
  constexpr Index n = 21;
  const auto wd = wilkinson(10, /*plus=*/true);
  auto ref = dense_sym_eig(wd, n, /*want_vectors=*/true);
  REQUIRE(ref.has_value());
  const double l20 = ref->values[19];
  const double l21 = ref->values[20];
  const double sigma = 0.5 * (l20 + l21);
  const auto w = sparse_of(wd, n);
  const auto m = identity(n);
  for (const double ptol : {0.0, 1e-12}) {
    CAPTURE(ptol);
    auto s = LuRealShiftSolver::create(w, m, {.pivot_tolerance = ptol}).value();
    auto res = lanczos_shift_invert(w, m, sigma, *s, {.nev = 2});
    REQUIRE(res.has_value());
    if (ptol == 0.0) {
      CHECK(res->shift_perturbations == 0);
    } else {
      // pivot test on: the shift moved off the (numerically singular)
      // midpoint, reported
      CHECK(res->shift_perturbations >= 1);
    }
    REQUIRE(res->pairs.size() == 2);
    std::vector<double> got;
    for (const auto& p : res->pairs) {
      got.push_back(p.lambda);
      CHECK(p.residual <= k_floor);
    }
    std::ranges::sort(got);
    // the close pair, each to within a few eps of the dense values
    CHECK(std::abs(got[1] - l21) <= 4.0 * k_eps * 11.0);
    CHECK(std::abs(got[0] - l20) <= 4.0 * k_eps * 11.0);
    CHECK(got[1] > got[0]);
    // ‖X^T X − I‖ over the returned vectors (M = I, unit vectors)
    double orth = 0.0;
    for (Sz a = 0; a < 2; ++a) {
      for (Sz b = 0; b < 2; ++b) {
        double s2 = 0.0;
        for (Sz i = 0; i < static_cast<Sz>(n); ++i) {
          s2 += res->pairs[a].x[i] * res->pairs[b].x[i];
        }
        orth = std::max(orth, std::abs(s2 - (a == b ? 1.0 : 0.0)));
      }
    }
    CHECK(orth <= k_floor);
  }
}

TEST_CASE("eigs: argument checks")  // NOLINT
{
  const auto a = random_sparse(10, 2, 0.0, 1);
  const auto e5 = identity(5);
  CHECK(!LuShiftSolver::create(a, e5).has_value());
  const auto e = identity(10);
  auto s = LuShiftSolver::create(a, e).value();
  CHECK(eigs_shift_invert(a, e, {}, *s, {.nev = 0}).error().status
        == Status::invalid);
  CHECK(eigs_shift_invert(a, e, {}, *s, {.nev = 10}).error().status
        == Status::invalid);
  CHECK(!sparse_from_triplets(3,
                              std::vector<Index> {3},
                              std::vector<Index> {0},
                              std::vector<double> {1.0})
             .has_value());
  CHECK(damping_ratio({0.0, 0.0}) == 1.0);
  CHECK(damping_ratio({-1.0, 0.0}) == doctest::Approx(1.0));
}

// ---------------------------------------------------------------------
// Test-matrix gallery: exact spectra
// ---------------------------------------------------------------------

TEST_CASE(
    "Frank F12: forward error of the ill-conditioned eigenvalues")  // NOLINT
{
  // the smallest eigenvalues of the Frank matrix have κ(λ) ~ 1e7: the
  // computed ones lose about log10 κ digits, never more than the
  // first-order bound c·eps·‖F‖·κ(λ) (Golub & Van Loan §7.2.2)
  constexpr int n = 12;
  const auto f = frank(n);
  double norm1 = 0.0;
  for (int c = 0; c < n; ++c) {
    double s = 0.0;
    for (int r = 0; r < n; ++r) {
      s += std::abs(f[static_cast<Sz>(r) + (static_cast<Sz>(c) * n)]);
    }
    norm1 = std::max(norm1, s);
  }
  auto ev = dense_eigvals(f, n);
  REQUIRE(ev.has_value());
  std::vector<double> got;
  for (const Complex l : *ev) {
    CHECK(std::abs(l.imag()) <= 1e-4 * std::abs(l));
    got.push_back(l.real());
  }
  std::ranges::sort(got);
  double worst_kappa = 0.0;
  for (int i = 0; i < n; ++i) {
    const double exact = k_frank12[static_cast<Sz>(i)];
    auto kappa = dense_eig_condition(f, n, exact);
    REQUIRE(kappa.has_value());
    CAPTURE(exact);
    CAPTURE(*kappa);
    CHECK(std::abs(got[static_cast<Sz>(i)] - exact)
          <= k_floor * norm1 * *kappa);
    worst_kappa = std::max(worst_kappa, *kappa);
  }
  CHECK(worst_kappa > 1e6);  // the test is about something
  // shift-invert next to the three smallest: backward error at the
  // floor, forward error within the same bound
  const auto a = sparse_of(f, n);
  const auto e = identity(n);
  auto s = LuShiftSolver::create(a, e).value();
  auto r = eigs_shift_invert(a, e, {0.04, 0.0}, *s, {.nev = 3});
  REQUIRE(r.has_value());
  REQUIRE(r->pairs.size() == 3);
  for (const auto& p : r->pairs) {
    CHECK(p.residual <= k_floor);
    double best = 1e300;
    double kap = 0.0;
    for (const double x : k_frank12) {
      if (std::abs(x - p.lambda.real()) < best) {
        best = std::abs(x - p.lambda.real());
        kap = dense_eig_condition(f, n, x).value_or(1e300);
      }
    }
    CHECK(best <= k_floor * norm1 * kap);
  }
}

TEST_CASE("Hankel matrix pencil: a double pole (Jordan block)")  // NOLINT
{
  // H1 x = z H0 x from 16 samples of an order-8 signal; the double pole
  // 0.8 is a 2 x 2 Jordan block of the pencil: computed, it splits into
  // 0.8 ± O(sqrt(eps)) (each with a backward error at the floor), the
  // mean of the pair stays accurate (Wilkinson 1965, §2.22)
  const auto hp = hankel_double_pole();
  const auto j = sparse_of(hp.h1, hp.n);
  const auto e = sparse_of(hp.h0, hp.n);
  auto s = LuShiftSolver::create(j, e).value();
  auto r = eigs_shift_invert(j, e, {0.75, 0.05}, *s, {.nev = 4});
  REQUIRE(r.has_value());
  CHECK(r->converged);
  std::vector<Complex> near;
  for (const auto& p : r->pairs) {
    CHECK(p.residual <= k_floor);
    if (std::abs(p.lambda - 0.8) < 1e-3) {
      near.push_back(p.lambda);
    } else {
      CHECK(match_error(std::vector<Complex> {p.lambda}, hp.poles) <= 1e-9);
    }
  }
  REQUIRE(near.size() == 2);
  const double split = std::abs(near[0] - near[1]);
  CHECK(split > 0.0);
  CHECK(split <= 1e-4);  // ~ 2 sqrt(eps ‖·‖ κ(V)), measured 1e-5
  CHECK(std::abs((0.5 * (near[0] + near[1])) - 0.8) <= 1e-9);
}

TEST_CASE("circulant: exact spectrum, complex shift")  // NOLINT
{
  // n = 256 circulant, normal: every returned eigenvalue to c·eps‖C‖,
  // none inside the disk missed.  The 2n factor at this shift needs
  // u = 1 partial pivoting (u = 0.1 meets a tiny pivot): the LU's own
  // retry (Options::threshold_retry_partial, default on) does it, so
  // the solver's switch to a u = 1 slot is not needed.
  std::vector<Complex> exact;
  const auto c = circulant(256, exact);
  const auto e = identity(256);
  for (const auto strat : {ShiftLu::static_blocks, ShiftLu::threshold}) {
    auto s = LuShiftSolver::create(
                 c, e, {.complex_form = ComplexForm::real2n, .strategy = strat})
                 .value();
    auto r = eigs_shift_invert(c, e, {3.5, 0.5}, *s, {.nev = 8});
    REQUIRE(r.has_value());
    CHECK(r->converged);
    CHECK(r->shift_perturbations == 0);
    CHECK(s->stats().partial_pivot_switches == 0);
    const auto got = lambdas(*r);
    CHECK(match_error(got, exact) <= k_floor * 4.75);
    for (const Complex l : exact) {
      if (std::abs(l - r->shift_used) < r->radius * (1.0 - 1e-9)) {
        CHECK(match_error(std::vector<Complex> {l}, got) <= k_floor * 4.75);
      }
    }
    CHECK(r->max_residual <= k_floor);
  }
  if (native_complex_available()) {
    auto s = LuShiftSolver::create(c, e).value();
    REQUIRE(s->complex_form() == ComplexForm::native);
    auto r = eigs_shift_invert(c, e, {3.5, 0.5}, *s, {.nev = 8});
    REQUIRE(r.has_value());
    CHECK(r->converged);
    CHECK(match_error(lambdas(*r), exact) <= k_floor * 4.75);
    CHECK(r->max_residual <= k_floor);
    CHECK(s->stats().dim == 256);
  }
}

TEST_CASE("Toeplitz-plus-Hankel: Lanczos on an exact spectrum")  // NOLINT
{
  std::vector<double> exact;
  const auto t = toeplitz_plus_hankel(200, exact);
  const auto m = identity(200);
  auto s = LuRealShiftSolver::create(t, m).value();
  auto r = lanczos_shift_invert(t, m, 0.3, *s, {.nev = 6});
  REQUIRE(r.has_value());
  CHECK(r->converged);
  REQUIRE(r->pairs.size() == 6);
  std::ranges::sort(exact,
                    [](double a, double b)
                    { return std::abs(a - 0.3) < std::abs(b - 0.3); });
  std::vector<double> got;
  for (const auto& p : r->pairs) {
    CHECK(p.residual <= k_floor);
    got.push_back(p.lambda);
  }
  std::ranges::sort(got,
                    [](double a, double b)
                    { return std::abs(a - 0.3) < std::abs(b - 0.3); });
  for (Sz i = 0; i < got.size(); ++i) {
    CHECK(std::abs(got[i] - exact[i]) <= k_floor * 2.0);
  }
}

TEST_CASE("Loewner pair: poles of a rational function")  // NOLINT
{
  // 𝕃s x = z 𝕃 x: the poles; the Loewner matrices are Cauchy-like and
  // ill conditioned, the backward error stays at the floor while the
  // forward error is that times κ (measured 1e-8 .. 1e-6)
  const auto lp = loewner_pair();
  const auto j = sparse_of(lp.ls, lp.n);
  const auto e = sparse_of(lp.l, lp.n);
  auto s = LuShiftSolver::create(j, e).value();
  auto r = eigs_shift_invert(j, e, {-1.8, 0.0}, *s, {.nev = 3});
  REQUIRE(r.has_value());
  CHECK(r->converged);
  // standard form A = 𝕃^{-1} 𝕃s for the condition numbers
  const auto nn = static_cast<Sz>(lp.n);
  std::vector<double> ar(nn * nn);
  double anorm = 0.0;
  for (Sz c = 0; c < nn; ++c) {
    std::vector<Complex> lc(lp.l.begin(), lp.l.end());
    std::vector<Complex> col(
        lp.ls.begin() + static_cast<std::ptrdiff_t>(c * nn),
        lp.ls.begin() + static_cast<std::ptrdiff_t>((c + 1) * nn));
    dense_complex_solve(lc, col, lp.n);
    for (Sz r2 = 0; r2 < nn; ++r2) {
      ar[r2 + (c * nn)] = col[r2].real();
      anorm = std::max(anorm, std::abs(col[r2]));
    }
  }
  anorm *= static_cast<double>(lp.n);
  const std::vector<double> want {-2.0, -1.0, -0.5};
  for (const auto& p : r->pairs) {
    CHECK(p.residual <= k_floor);
    double best = 1e300;
    double pole = 0.0;
    for (const double x : want) {
      if (std::abs(x - p.lambda) < best) {
        best = std::abs(x - p.lambda);
        pole = x;
      }
    }
    const double kappa = dense_eig_condition(ar, lp.n, pole).value_or(1e300);
    CAPTURE(pole);
    CAPTURE(kappa);
    CHECK(best <= k_floor * anorm * kappa);
    CHECK(best <= 1e-5);
  }
}

TEST_CASE("Wilkinson W−21: Lanczos, ± symmetric spectrum")  // NOLINT
{
  // W−_{2m+1} (diagonal m − i) is similar to its negative: the spectrum
  // is symmetric about 0 and contains 0 (Wilkinson 1965, §5.45)
  constexpr Index n = 21;
  const auto wd = wilkinson(10, /*plus=*/false);
  const auto w = sparse_of(wd, n);
  const auto m = identity(n);
  auto ref = dense_sym_eig(wd, n, /*want_vectors=*/false);
  REQUIRE(ref.has_value());
  auto s = LuRealShiftSolver::create(w, m).value();
  auto r = lanczos_shift_invert(w, m, 0.25, *s, {.nev = 4});
  REQUIRE(r.has_value());
  REQUIRE(r->pairs.size() == 4);
  for (const auto& p : r->pairs) {
    CHECK(p.residual <= k_floor);
    double err = 1e300;
    double mirror = 1e300;
    for (const double x : ref->values) {
      err = std::min(err, std::abs(x - p.lambda));
      mirror = std::min(mirror, std::abs(x + p.lambda));
    }
    CHECK(err <= 8.0 * k_eps * 10.0);
    CHECK(mirror <= 8.0 * k_eps * 10.0);
  }
  double orth = 0.0;
  for (Sz a = 0; a < 4; ++a) {
    for (Sz b = 0; b < 4; ++b) {
      double d = 0.0;
      for (Sz i = 0; i < static_cast<Sz>(n); ++i) {
        d += r->pairs[a].x[i] * r->pairs[b].x[i];
      }
      orth = std::max(orth, std::abs(d - (a == b ? 1.0 : 0.0)));
    }
  }
  CHECK(orth <= k_floor);
}
