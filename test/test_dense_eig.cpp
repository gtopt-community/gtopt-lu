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

#include "eig_util.hpp"

using namespace gtlu;
using namespace gtlu::test;

namespace
{

using Sz = std::size_t;

/// ‖A X − X Λ‖_max / ‖A‖_max and ‖X^T X − I‖_max of a symmetric result.
struct SymCheck
{
  double residual {0.0};
  double orthogonality {0.0};
};

SymCheck check_sym(const std::vector<double>& a, Sz n, const DenseSymEig& e)
{
  double na = 0.0;
  for (const double v : a) {
    na = std::max(na, std::abs(v));
  }
  SymCheck c;
  for (Sz k = 0; k < n; ++k) {
    for (Sz i = 0; i < n; ++i) {
      double s = 0.0;
      for (Sz j = 0; j < n; ++j) {
        // only the lower triangle is meaningful: symmetric access
        const double aij = i >= j ? a[i + (j * n)] : a[j + (i * n)];
        s += aij * e.vectors[j + (k * n)];
      }
      s -= e.values[k] * e.vectors[i + (k * n)];
      c.residual = std::max(c.residual, std::abs(s) / na);
    }
    for (Sz l = 0; l < n; ++l) {
      double s = 0.0;
      for (Sz i = 0; i < n; ++i) {
        s += e.vectors[i + (k * n)] * e.vectors[i + (l * n)];
      }
      c.orthogonality =
          std::max(c.orthogonality, std::abs(s - (k == l ? 1.0 : 0.0)));
    }
  }
  return c;
}

}  // namespace

TEST_CASE("dense_sym_eig: the (2, −1) tridiagonal Toeplitz spectrum")  // NOLINT
{
  constexpr Sz n = 50;
  std::vector<double> a(n * n, 0.0);
  for (Sz i = 0; i < n; ++i) {
    a[i + (i * n)] = 2.0;
    if (i + 1 < n) {
      a[(i + 1) + (i * n)] = -1.0;
      a[i + ((i + 1) * n)] = -1.0;
    }
  }
  for (const bool jacobi : {false, true}) {
    CAPTURE(jacobi);
    auto e = jacobi ? dense_sym_eig_jacobi(a, n) : dense_sym_eig(a, n);
    REQUIRE(e.has_value());
    for (Sz k = 0; k < n; ++k) {
      // λ_k = 2 − 2 cos(kπ / (n + 1)), k = 1..n
      const double exact = 2.0
          - (2.0
             * std::cos(static_cast<double>(k + 1) * std::numbers::pi
                        / static_cast<double>(n + 1)));
      CHECK(std::abs(e->values[k] - exact) <= 4.0 * k_floor);
    }
    const auto c = check_sym(a, n, *e);
    CHECK(c.residual <= k_floor);
    CHECK(c.orthogonality <= k_floor);
  }
}

TEST_CASE("dense_sym_eig: QR and Jacobi agree on a random matrix")  // NOLINT
{
  constexpr Sz n = 40;
  std::mt19937_64 rng(7);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> a(n * n);
  for (Sz j = 0; j < n; ++j) {
    for (Sz i = j; i < n; ++i) {
      a[i + (j * n)] = u(rng);
      a[j + (i * n)] = a[i + (j * n)];
    }
  }
  auto q = dense_sym_eig(a, n);
  auto jc = dense_sym_eig_jacobi(a, n);
  REQUIRE(q.has_value());
  REQUIRE(jc.has_value());
  for (Sz k = 0; k < n; ++k) {
    CHECK(std::abs(q->values[k] - jc->values[k]) <= 10.0 * k_floor);
  }
  CHECK(check_sym(a, n, *q).residual <= k_floor);
  CHECK(check_sym(a, n, *jc).orthogonality <= k_floor);
  SUBCASE("bad input")
  {
    CHECK(dense_sym_eig(std::vector<double>(5), 2).error().status
          == Status::invalid);
    auto bad = a;
    bad[3] = std::nan("");
    CHECK(dense_sym_eig(bad, n).error().status == Status::invalid_value);
  }
}

TEST_CASE("dense_sym_eig: Wilkinson W+21 and W−21")  // NOLINT
{
  // Wilkinson 1965, §5.45: the largest eigenvalue of W+21 is
  // 10.746194182903322..., its partner 10.746194182903393... (OEIS-style
  // tabulations, e.g. Higham's Test Matrix Toolbox); the pair differs by
  // ~7e-14 = 6 eps ‖W‖.
  constexpr Sz n = 21;
  const auto wp = wilkinson(10, /*plus=*/true);
  const auto wm = wilkinson(10, /*plus=*/false);
  for (const bool jacobi : {false, true}) {
    CAPTURE(jacobi);
    auto e = jacobi ? dense_sym_eig_jacobi(wp, n) : dense_sym_eig(wp, n);
    REQUIRE(e.has_value());
    CHECK(e->values[n - 1]
          == doctest::Approx(10.746194182903393).epsilon(1e-14));
    CHECK(e->values[n - 2]
          == doctest::Approx(10.746194182903322).epsilon(1e-14));
    const double gap = e->values[n - 1] - e->values[n - 2];
    CHECK(gap >= 0.0);
    CHECK(gap < 1e-12);
    const auto c = check_sym(wp, n, *e);
    CHECK(c.residual <= k_floor);
    CHECK(c.orthogonality <= k_floor);  // ‖X^T X − I‖ for the close pairs too
    auto m = jacobi ? dense_sym_eig_jacobi(wm, n) : dense_sym_eig(wm, n);
    REQUIRE(m.has_value());
    // W− is similar to −W−: the spectrum is symmetric about 0
    for (Sz k = 0; k < n; ++k) {
      CHECK(std::abs(m->values[k] + m->values[n - 1 - k]) <= k_floor * 11.0);
    }
    CHECK(check_sym(wm, n, *m).orthogonality <= k_floor);
  }
}

TEST_CASE("dense_eigvals: prescribed real and complex spectra")  // NOLINT
{
  const std::vector<double> re {-3.0, -1.5, 0.25, 2.0, 7.0};
  const std::vector<Complex> cx {{-0.1, 3.4}, {-0.5, 6.8}, {1.0, 0.5}};
  for (const double coupling : {0.0, 0.5}) {
    CAPTURE(coupling);
    Index n = 0;
    const auto a = prescribed(re, cx, coupling, 11, n);
    auto ev = dense_eigvals(a, n);
    REQUIRE(ev.has_value());
    REQUIRE(ev->size() == static_cast<Sz>(n));
    std::vector<Complex> ref(re.begin(), re.end());
    for (const Complex l : cx) {
      ref.push_back(l);
      ref.push_back(std::conj(l));
    }
    CHECK(match_error(*ev, ref) <= 1e-12);
    CHECK(match_error(ref, *ev) <= 1e-12);
    // conjugate pairs adjacent, positive imaginary part first
    for (Sz i = 0; i < ev->size(); ++i) {
      if ((*ev)[i].imag() > 0.0) {
        REQUIRE(i + 1 < ev->size());
        CHECK((*ev)[i + 1] == std::conj((*ev)[i]));
      }
    }
  }
}

TEST_CASE("dense_eigvals: Grcar, a backward-stable answer")  // NOLINT
{
  // the Grcar eigenvalues are very ill-conditioned (κ up to ~1e5 at
  // n = 32): check backward stability, σ_min(A − λI) <= c eps ‖A‖
  constexpr int n = 32;
  const auto a = grcar(n, 3);
  auto ev = dense_eigvals(a, n);
  REQUIRE(ev.has_value());
  double na = 0.0;
  for (Sz j = 0; j < static_cast<Sz>(n); ++j) {
    double s = 0.0;
    for (Sz i = 0; i < static_cast<Sz>(n); ++i) {
      s += std::abs(a[i + (j * n)]);
    }
    na = std::max(na, s);
  }
  for (const Complex l : *ev) {
    auto s = dense_sigma_min_shifted(a, n, l);
    REQUIRE(s.has_value());
    CHECK(*s <= k_floor * na);
  }
}

TEST_CASE("dense_eig_condition: normal vs non-normal")  // NOLINT
{
  Index n = 0;
  const std::vector<double> re {1.0, 2.0, 4.0};
  const std::vector<Complex> cx {{0.0, 1.0}};
  const auto normal = prescribed(re, cx, 0.0, 3, n);
  for (const double l : re) {
    auto k = dense_eig_condition(normal, n, Complex {l, 0.0});
    REQUIRE(k.has_value());
    CHECK(*k == doctest::Approx(1.0).epsilon(1e-10));
  }
  // [1 t; 0 1 + d]: κ(λ) = sqrt(1 + (t/d)²)
  for (const double t : {10.0, 1e4}) {
    const double d = 1e-2;
    const std::vector<double> b {1.0, 0.0, t, 1.0 + d};
    auto k = dense_eig_condition(b, 2, Complex {1.0, 0.0});
    REQUIRE(k.has_value());
    CHECK(*k == doctest::Approx(std::hypot(1.0, t / d)).epsilon(1e-8));
  }
}

TEST_CASE("complex_schur: reconstruction, ordering by swaps")  // NOLINT
{
  constexpr Sz n = 12;
  std::mt19937_64 rng(5);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<Complex> a(n * n);
  for (auto& v : a) {
    v = Complex {u(rng), u(rng)};
  }
  auto t = a;
  std::vector<Complex> z;
  REQUIRE(complex_schur(t, z, n).has_value());
  const auto check =
      [&](const std::vector<Complex>& tt, const std::vector<Complex>& zz)
  {
    double err = 0.0;
    double orth = 0.0;
    for (Sz i = 0; i < n; ++i) {
      for (Sz j = 0; j < n; ++j) {
        Complex az {};
        Complex zt {};
        Complex zhz {};
        for (Sz k = 0; k < n; ++k) {
          az += a[i + (k * n)] * zz[k + (j * n)];
          zt += zz[i + (k * n)] * tt[k + (j * n)];
          zhz += std::conj(zz[k + (i * n)]) * zz[k + (j * n)];
        }
        err = std::max(err, std::abs(az - zt));
        orth = std::max(orth, std::abs(zhz - (i == j ? 1.0 : 0.0)));
        if (i > j) {
          CHECK(tt[i + (j * n)] == Complex {});
        }
      }
    }
    CHECK(err <= k_floor * 10.0);
    CHECK(orth <= k_floor);
  };
  check(t, z);
  // bubble the smallest |t_kk| to the top
  Sz best = 0;
  for (Sz k = 1; k < n; ++k) {
    if (std::abs(t[k + (k * n)]) < std::abs(t[best + (best * n)])) {
      best = k;
    }
  }
  const Complex target = t[best + (best * n)];
  for (Sz k = best; k > 0; --k) {
    schur_swap(t, z, n, static_cast<Index>(k - 1));
  }
  CHECK(t[0] == target);
  check(t, z);
  // the triangular eigenvector of entry 3 satisfies T y = t33 y
  const auto y = triangular_eigvec(t, n, 3);
  for (Sz i = 0; i < n; ++i) {
    Complex s {};
    for (Sz k = 0; k < n; ++k) {
      s += t[i + (k * n)] * y[k];
    }
    CHECK(std::abs(s - (t[3 + (3 * n)] * y[i])) <= 1e-12);
  }
}
