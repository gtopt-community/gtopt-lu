// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex_synthetic.cpp
 * @brief     Synthetic complex cases: a prescribed condition number,
 *            Hermitian positive definite matrices, and the noise families
 *            (A, b, A + b) against the componentwise perturbation bounds
 *
 * Prescribed κ: A = Q1 Σ Q2ᴴ with Q1, Q2 products of complex Householder
 * reflectors (unitary) and Σ = diag(σ_i) geometric from 1 to 1/κ, so
 * κ2(A) = κ exactly.
 *
 * HPD: the LU without pivoting is stable on a Hermitian positive definite
 * matrix (growth 1, real positive pivots); a complex Cholesky (LDLᴴ)
 * would halve the work and the storage: an open item of gtopt-lu.
 *
 * Noise: Ã = A ∘ (1 + ε_A δ), b̃ = b ∘ (1 + ε_b δ'), |δ_ij| <= 1 complex.
 * Oettli–Prager: the solution x̃ of the perturbed system has a backward
 * error w.r.t. (A, b) of at most max(ε_A, ε_b) (plus rounding); Skeel's
 * forward bound: ‖x̃ − x‖∞ <= ‖ |A⁻¹| (ε_A |A| |x| + ε_b |b|) ‖∞ /
 * (1 − ε_A ‖ |A⁻¹| |A| ‖∞) (Higham, "Accuracy and Stability of
 * Numerical Algorithms", 2nd ed., Thm. 7.4).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "complex_test_support.hpp"

namespace sparse_lu_complex_synthetic_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

constexpr double k_c = 1e3;

/// H = I − 2 v vᴴ / (vᴴ v) applied from the left to the dense n x n M.
void householder_left(std::vector<Complex>& m,
                      std::size_t n,
                      const std::vector<Complex>& v)
{
  double vv = 0.0;
  for (const auto& e : v) {
    vv += std::norm(e);
  }
  for (std::size_t c = 0; c < n; ++c) {
    Complex dot {};
    for (std::size_t r = 0; r < n; ++r) {
      dot += std::conj(v[r]) * m[(r * n) + c];
    }
    const Complex f = 2.0 * dot / vv;
    for (std::size_t r = 0; r < n; ++r) {
      m[(r * n) + c] -= f * v[r];
    }
  }
}

/// A = Q1 Σ Q2ᴴ, κ2(A) = kappa.
Mat<Complex> with_kappa(Index n, double kappa, std::uint64_t seed)
{
  std::mt19937_64 rng(seed);
  const auto nn = ux(n);
  std::vector<Complex> m(nn * nn);
  for (std::size_t i = 0; i < nn; ++i) {
    m[(i * nn) + i] =
        std::pow(kappa, -static_cast<double>(i) / static_cast<double>(nn - 1));
  }
  const auto random_v = [&]
  {
    std::vector<Complex> v(nn);
    for (auto& e : v) {
      e = random_complex(rng);
    }
    return v;
  };
  for (int k = 0; k < 3; ++k) {
    householder_left(m, nn, random_v());  // Q1 Σ
  }
  // right multiplication by Q2ᴴ: (M Q2ᴴ)ᴴ = Q2 Mᴴ
  std::vector<Complex> mh(nn * nn);
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      mh[(c * nn) + r] = std::conj(m[(r * nn) + c]);
    }
  }
  for (int k = 0; k < 3; ++k) {
    householder_left(mh, nn, random_v());
  }
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      m[(c * nn) + r] = std::conj(mh[(r * nn) + c]);
    }
  }
  return from_dense(n, std::move(m));
}

/// A = Bᴴ B + shift·I, B sparse random: Hermitian positive definite.
Mat<Complex> hpd(Index n, double shift, std::uint64_t seed)
{
  const auto b = random_sparse(n, 3, 0.5, seed);
  const auto nn = ux(n);
  std::vector<Complex> a(nn * nn);
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      Complex acc {};
      for (std::size_t k = 0; k < nn; ++k) {
        acc += std::conj(b.dense[(k * nn) + r]) * b.dense[(k * nn) + c];
      }
      a[(r * nn) + c] = acc;
    }
    a[(r * nn) + r] += shift;
  }
  // exact Hermitian symmetry (the products round differently)
  for (std::size_t r = 0; r < nn; ++r) {
    a[(r * nn) + r] = {a[(r * nn) + r].real(), 0.0};
    for (std::size_t c = r + 1; c < nn; ++c) {
      a[(c * nn) + r] = std::conj(a[(r * nn) + c]);
    }
  }
  return from_dense(n, std::move(a));
}

/// |M| v for a dense row-major M.
std::vector<double> abs_times(const std::vector<Complex>& m,
                              std::size_t n,
                              const std::vector<double>& v)
{
  std::vector<double> out(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      out[r] += std::abs(m[(r * n) + c]) * v[c];
    }
  }
  return out;
}

double inf_norm(const std::vector<double>& v)
{
  double m = 0.0;
  for (const double e : v) {
    m = std::max(m, std::abs(e));
  }
  return m;
}

}  // namespace

TEST_CASE("complex synthetic: prescribed κ, forward error <= c·eps·κ")
// NOLINT
{
  for (const double kappa : {1e2, 1e6, 1e10}) {
    CAPTURE(kappa);
    const auto a = with_kappa(40, kappa, 31);
    std::mt19937_64 rng(32);  // NOLINT(bugprone-random-generator-seed)
    std::vector<Complex> x_true(40);
    for (auto& v : x_true) {
      v = random_complex(rng);
    }
    std::vector<Complex> b(40);
    multiply(a.pattern, a.values, x_true, b);
    for (const auto& opts :
         {
             Options {.pivoting = Pivoting::threshold, .threshold_u = 1.0},
             Options {
                 .refine_max_iter = 3,
                 .pivoting = Pivoting::threshold,
                 .scaling = Scaling::max,
             },
         })
    {
      auto sym = analyze(Backend::builtin, a.pattern, opts);
      REQUIRE(sym);
      ComplexNumeric lu(*sym);
      REQUIRE(lu.factor(a.values));
      auto x = b;
      REQUIRE(lu.solve(a.values, x));
      // κ1 and κ2 agree within n
      const double est = lu.condest(a.values).value_or(0.0);
      CHECK(est >= kappa / 40.0);
      CHECK(est <= kappa * 40.0);
      CHECK(rel_diff<Complex>(x, x_true) <= k_c * k_eps * kappa);
      CHECK(backward_error(a.pattern, a.values, x, b).value_or(1.0)
            <= k_c * k_eps);
    }
  }
}

TEST_CASE(
    "complex synthetic: Hermitian positive definite, no pivoting "
    "needed")  // NOLINT
{
  const auto a = hpd(60, 0.1, 41);
  auto sym = analyze(Backend::builtin, a.pattern, {});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  REQUIRE(lu.factor(a.values));
  // growth factor 1 on an HPD matrix (the Schur complements stay HPD,
  // their entries bounded by the diagonal)
  CHECK(lu.stats().last_growth <= 1.0 + 1e-12);
  CHECK(lu.stats().last_pivot_ratio > 0.0);
  std::vector<Complex> b(60);
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = {1.0, static_cast<double>(i % 5)};
  }
  auto x = b;
  auto xh = b;
  REQUIRE(lu.solve(x));
  REQUIRE(lu.solve_conjugate_transpose(xh));
  // A = Aᴴ: the two solves agree to rounding
  CHECK(rel_diff<Complex>(xh, x) <= 1e-12);
  CHECK(backward_error(a.pattern, a.values, x, b).value_or(1.0) <= k_c * k_eps);
}

TEST_CASE(
    "complex synthetic: noise in A, in b, in both, within the "
    "perturbation bounds")  // NOLINT
{
  const auto a = random_sparse(50, 5, 0.6, 51);
  const auto nn = ux(a.n);
  const auto inv = dense_inverse(a);
  REQUIRE(inv.has_value());
  const auto& ainv = inv.value_or(std::vector<Complex> {});
  std::mt19937_64 rng(52);  // NOLINT(bugprone-random-generator-seed)
  std::vector<Complex> x(nn);
  for (auto& v : x) {
    v = random_complex(rng);
  }
  std::vector<Complex> b(nn);
  multiply(a.pattern, a.values, x, b);
  // |A||x| and |b|
  std::vector<double> ax(nn, 0.0);
  std::vector<double> absx(nn);
  std::vector<double> absb(nn);
  for (std::size_t i = 0; i < nn; ++i) {
    absx[i] = std::abs(x[i]);
    absb[i] = std::abs(b[i]);
  }
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      ax[r] += std::abs(a.dense[(r * nn) + c]) * absx[c];
    }
  }
  const double cond_a = inf_norm(abs_times(ainv, nn, ax)) / inf_norm(absx);
  const double cond_b = inf_norm(abs_times(ainv, nn, absb)) / inf_norm(absx);
  // ‖ |A⁻¹| |A| ‖∞ for the denominator
  std::vector<double> ones(nn, 1.0);
  std::vector<double> a_ones(nn, 0.0);
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      a_ones[r] += std::abs(a.dense[(r * nn) + c]);
    }
  }
  const double skeel = inf_norm(abs_times(ainv, nn, a_ones));
  auto sym = analyze(Backend::builtin,
                     a.pattern,
                     Options {
                         .refine_max_iter = 3,
                         .pivoting = Pivoting::threshold,
                     });
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  for (const double eps_noise : {1e-12, 1e-9, 1e-6}) {
    for (const int family : {0, 1, 2}) {  // A, b, A + b
      CAPTURE(eps_noise);
      CAPTURE(family);
      const double ea = family != 1 ? eps_noise : 0.0;
      const double eb = family != 0 ? eps_noise : 0.0;
      auto at = a.values;
      auto bt = b;
      const auto unit_noise = [&]
      {
        // |δ| <= 1: a random modulus in [0, 1] with a random phase
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const double r = u(rng);
        return std::polar(r, 2.0 * std::numbers::pi * u(rng));
      };
      for (auto& v : at) {
        v *= 1.0 + (ea * unit_noise());
      }
      for (auto& v : bt) {
        v *= 1.0 + (eb * unit_noise());
      }
      REQUIRE(lu.refactor(at));
      auto xt = bt;
      REQUIRE(lu.solve(at, xt));
      // Oettli–Prager: x̃ solves a system within max(ε_A, ε_b) of (A, b)
      const double berr =
          backward_error(a.pattern, a.values, xt, b).value_or(1.0);
      CHECK(berr <= (std::max(ea, eb) * (1.0 + 1e-6)) + (k_c * k_eps));
      // Skeel's forward bound, plus the rounding of the solve itself
      const double bound =
          ((ea * cond_a) + (eb * cond_b)) / (1.0 - (ea * skeel));
      const double fwd = rel_diff<Complex>(xt, x);
      CHECK(fwd <= (bound * 1.01) + (k_c * k_eps * skeel));
    }
  }
}

}  // namespace sparse_lu_complex_synthetic_test
