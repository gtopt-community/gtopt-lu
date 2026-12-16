// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex_pencil.cpp
 * @brief     Shifted descriptor matrices J − σE, σ = α + jβ along the
 *            imaginary axis (the shift-invert eigensolver's systems):
 *            the complex LU against the real 2n x 2n form, a shift near
 *            an eigenvalue (a nearly singular factor that is reported),
 *            inverse iteration for right and left eigenvectors
 *
 * The pencil is a damped spring–mass chain with one algebraic unknown
 * per mass (E singular), whose finite eigenvalues are known in closed
 * form (complex_test_support.hpp, `spring_chain`).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "complex_test_support.hpp"

namespace sparse_lu_complex_pencil_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

constexpr double k_c = 1e3;

std::vector<Complex> rhs_of(Index n)
{
  std::vector<Complex> b(ux(n));
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = {std::cos(0.7 * static_cast<double>(i)),
            std::sin(0.4 * static_cast<double>(i))};
  }
  return b;
}

/// ‖(J − λE) x‖∞ / (‖J‖∞... ) of a dense pencil: the eigen-residual.
double eigen_residual(const Pencil& p,
                      Complex lambda,
                      std::span<const Complex> x)
{
  const auto n = ux(p.j.n);
  double res = 0.0;
  double nx = 0.0;
  for (std::size_t r = 0; r < n; ++r) {
    Complex acc {};
    for (std::size_t c = 0; c < n; ++c) {
      acc +=
          (p.j.dense[(r * n) + c] - (lambda * p.e.dense[(r * n) + c])) * x[c];
    }
    res = std::max(res, std::abs(acc));
    nx = std::max(nx, std::abs(x[r]));
  }
  return res / nx;
}

}  // namespace

TEST_CASE(
    "complex pencil: J − σE along the imaginary axis, complex LU vs "
    "the real 2n form")  // NOLINT
{
  const auto p = spring_chain(15);
  const Index n = p.j.n;
  // the shapes of every shift: one analysis each, refactors along β
  const auto shape = shifted(p, Complex {-0.05, 0.1});
  const auto shape2 = real2n(shape);
  std::vector<Index> pairs;
  for (Index k = 0; k < 2 * n; k += 2) {
    pairs.push_back(k);
  }
  auto csym = analyze(Backend::builtin, shape.pattern, {});
  auto csym_t = analyze(Backend::builtin,
                        shape.pattern,
                        Options {.pivoting = Pivoting::threshold});
  auto rsym_blk = analyze(
      Backend::builtin, shape2.pattern, Options {.block_pivot_starts = pairs});
  auto rsym_t = analyze(Backend::builtin,
                        shape2.pattern,
                        Options {.pivoting = Pivoting::threshold});
  REQUIRE(csym);
  REQUIRE(csym_t);
  REQUIRE(rsym_blk);
  REQUIRE(rsym_t);
  ComplexNumeric c(*csym);
  ComplexNumeric ct(*csym_t);
  Numeric rb(*rsym_blk);
  Numeric rt(*rsym_t);
  const auto b = rhs_of(n);
  const auto b2 = to_real2n(b);
  for (int step = 0; step <= 14; ++step) {
    const double beta = 0.05 + (0.15 * step);
    const Complex sigma {-0.05, beta};
    CAPTURE(beta);
    const auto a = shifted(p, sigma);
    const auto a2 = real2n(a);
    const double kappa = dense_kappa1(a).value_or(1.0);
    auto ref = b;
    REQUIRE(dense_solve(a, SolveOp::none, ref));
    // complex, static order and threshold (refactor along the sweep)
    REQUIRE(c.refactor(a.values));
    REQUIRE(ct.refactor(a.values));
    for (auto* lu : {&c, &ct}) {
      auto x = b;
      REQUIRE(lu->solve(x));
      CHECK(rel_diff<Complex>(x, ref) <= k_c * k_eps * kappa);
      CHECK(backward_error(a.pattern, a.values, x, b).value_or(1.0)
            <= k_c * k_eps);
    }
    // the real 2n form: 2x2 block pivots on the (Re, Im) pairs, and
    // threshold pivoting.  The scalar static order fails at β where
    // Re(J − σE)_kk = 0 (the q rows: −α = 0.05 there, never 0 here)
    for (auto* lu : {&rb, &rt}) {
      const auto ok = lu->refactor(a2.values);
      if (!ok) {
        REQUIRE(lu->factor(a2.values));
      }
      auto x2 = b2;
      REQUIRE(lu->solve(x2));
      const auto x = from_real2n(x2);
      CHECK(rel_diff<Complex>(x, ref) <= k_c * k_eps * kappa);
    }
  }
  // memory: the complex factors hold n complex = 2n doubles per entry;
  // the real form 4 doubles per complex entry (each a 2x2 block)
  CHECK(c.fill_nnz() * 2 <= rb.fill_nnz());
  CHECK(c.memory_bytes() < rb.memory_bytes());
}

TEST_CASE(
    "complex pencil: a shift near an eigenvalue is a nearly "
    "singular factor, and it is reported")  // NOLINT
{
  const auto p = spring_chain(12);
  const Complex lambda = p.eigenvalues[4];  // a damped oscillatory mode
  REQUIRE(std::abs(lambda.imag()) > 0.1);
  const auto shape = shifted(p, lambda + Complex {0.0, 0.3});
  auto sym = analyze(Backend::builtin, shape.pattern, {});
  REQUIRE(sym);
  double prev_kappa = 0.0;
  for (const double dist : {1e-2, 1e-4, 1e-6, 1e-8}) {
    CAPTURE(dist);
    const Complex sigma = lambda + (dist * std::abs(lambda) * Complex {1, 1});
    const auto a = shifted(p, sigma);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(a.values));
    const auto kappa = lu.condest(a.values);
    REQUIRE(kappa);
    // κ grows like 1/dist: reported by condest and the pivot ratio
    CHECK(kappa.value_or(0.0) > prev_kappa * 10.0);
    prev_kappa = kappa.value_or(0.0);
    CHECK(lu.stats().last_pivot_ratio < 10.0 * dist);
    // shift-invert: one step of inverse iteration x = (J − σE)⁻¹ E x0
    // gives the eigenvector to O(dist)
    std::vector<Complex> x(ux(a.n), Complex {1.0, 0.0});
    for (int it = 0; it < 2; ++it) {
      std::vector<Complex> ex(x.size());
      for (std::size_t r = 0; r < x.size(); ++r) {
        for (std::size_t q = 0; q < x.size(); ++q) {
          ex[r] += p.e.dense[(r * x.size()) + q] * x[q];
        }
      }
      x = ex;
      REQUIRE(lu.solve(x));
    }
    CHECK(eigen_residual(p, lambda, x) <= 1e2 * dist * std::abs(lambda));
    // the left eigenvector: (J − σE)ᴴ y = Eᵀ y0 by the Aᴴ solve
    std::vector<Complex> y(ux(a.n), Complex {1.0, 0.0});
    for (int it = 0; it < 2; ++it) {
      std::vector<Complex> ey(y.size());
      for (std::size_t r = 0; r < y.size(); ++r) {
        for (std::size_t q = 0; q < y.size(); ++q) {
          ey[r] += p.e.dense[(q * y.size()) + r] * y[q];
        }
      }
      y = ey;
      REQUIRE(lu.solve_conjugate_transpose(y));
    }
    // yᴴ (J − λE) ≈ 0
    double res = 0.0;
    double ny = 0.0;
    const auto nn = y.size();
    for (std::size_t col = 0; col < nn; ++col) {
      Complex acc {};
      for (std::size_t r = 0; r < nn; ++r) {
        acc += std::conj(y[r])
            * (p.j.dense[(r * nn) + col]
               - (lambda * p.e.dense[(r * nn) + col]));
      }
      res = std::max(res, std::abs(acc));
      ny = std::max(ny, std::abs(y[col]));
    }
    CHECK(res / ny <= 1e2 * dist * std::abs(lambda));
  }
  // at the eigenvalue to working precision: the factor fails or κ ~ 1/eps
  {
    const auto a = shifted(p, lambda);
    ComplexNumeric lu(*sym);
    const auto ok = lu.factor(a.values);
    if (ok) {
      CHECK(lu.condest(a.values).value_or(0.0) > 1e12);
      CHECK(lu.stats().last_pivot_ratio < 1e-12);
    } else {
      CHECK((ok.error().status == Status::tiny_pivot
             || ok.error().status == Status::singular));
    }
  }
}

TEST_CASE("complex pencil: σ = 0 is the real J (E singular, J regular)")
// NOLINT
{
  const auto p = spring_chain(10);
  const auto a = shifted(p, Complex {});
  auto sym = analyze(
      Backend::builtin, a.pattern, Options {.threshold_fallback = true});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  // J has a zero diagonal on the q rows: the static order fails, the
  // fallback re-pivots
  REQUIRE(lu.factor(a.values));
  CHECK(lu.stats().last_threshold_fallback == 1);
  auto b = rhs_of(a.n);
  auto x = b;
  REQUIRE(lu.solve(x));
  CHECK(backward_error(a.pattern, a.values, x, b).value_or(1.0) <= k_c * k_eps);
}

}  // namespace sparse_lu_complex_pencil_test
