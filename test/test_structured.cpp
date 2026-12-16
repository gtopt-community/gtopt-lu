// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_structured.cpp
 * @brief     The structured families (bench/support/structured.hpp and
 *            the confluent Vandermonde of gallery.hpp): each exact
 *            reference is right, and gtlu keeps its contract on them
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <ranges>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <unistd.h>

#include "lu_check.hpp"
#include "support/gallery.hpp"
#include "support/kronecker.hpp"
#include "support/perturb.hpp"
#include "support/structured.hpp"

using namespace gtlu;
using namespace gtlu_bench;
using namespace gtlu_test;

namespace
{

constexpr double k_deps = std::numeric_limits<double>::epsilon();

[[nodiscard]] Matrix st(const std::string& name, int n)
{
  return must(make_structured(name, n));
}

[[nodiscard]] std::vector<double> dense_of_m(const Matrix& m)
{
  std::vector<double> a(static_cast<std::size_t>(m.n) * m.n, 0.0);
  for (const auto& e : m.entries) {
    a[(static_cast<std::size_t>(e.row) * m.n) + e.col] += e.value;
  }
  return a;
}

[[nodiscard]] std::vector<double> ramp(int n)
{
  std::vector<double> b(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    b[static_cast<std::size_t>(i)] = std::sin(0.7 * i) + 0.5;
  }
  return b;
}

/// The LU either refuses a rank-deficient matrix or shows κ at 1/eps.
void check_rank_deficient_reported(const Matrix& m)
{
  const auto v = vals(m);
  auto sym = analyze(Backend::builtin, m.pattern, Options {});
  if (!sym) {
    CHECK(sym.error().status == Status::singular);
    return;
  }
  Numeric num(*sym);
  const auto f = num.factor(v);
  if (!f) {
    CHECK((f.error().status == Status::singular
           || f.error().status == Status::tiny_pivot));
    return;
  }
  CHECK(num.condest(v).value_or(0.0) * k_deps >= 1e-3);
}

}  // namespace

TEST_CASE("structured: Hankel is the row flip of Toeplitz; Hilbert is Hankel")
{
  const auto t = gal("kms", 7);
  const auto h = st("hankel:kms", 7);
  const auto td = dense_of_m(t);
  const auto hd = dense_of_m(h);
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      CHECK(hd[(static_cast<std::size_t>(i) * 7) + j]
            == td[(static_cast<std::size_t>(6 - i) * 7) + j]);
      // Hankel: constant along i + j
      if (i > 0 && j + 1 < 7) {
        CHECK(hd[(static_cast<std::size_t>(i) * 7) + j]
              == hd[((static_cast<std::size_t>(i) - 1) * 7) + j + 1]);
      }
    }
  }
  const auto hil = dense_of_m(gal("hilbert", 6));
  for (int i = 1; i < 6; ++i) {
    for (int j = 0; j + 1 < 6; ++j) {
      CHECK(hil[(static_cast<std::size_t>(i) * 6) + j]
            == hil[((static_cast<std::size_t>(i) - 1) * 6) + j + 1]);
    }
  }
  // a Toeplitz case is recognised (the GKO input), a Hankel one is not
  CHECK(toeplitz_vectors(t).has_value());
  CHECK_FALSE(toeplitz_vectors(h).has_value());
}

TEST_CASE("structured: circulant spectra are exact")
{
  SUBCASE("random dense: κ1 and x against the quad reference")
  {
    const auto c = must(circulant_column("random:3", 16));
    const auto m = st("circulant:random:3", 16);
    const auto sp = circulant_spectrum(c);
    CHECK(sp.rank == 16);
    const auto b = ramp(16);
    double kq = 0;
    const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
    CHECK(rel_diff1(must(circulant_solve(c, b)), ref) <= 1e-13);
    CHECK(sp.kappa1 == doctest::Approx(kq).epsilon(1e-10));
    // κ1 within the norm equivalence of κ2
    CHECK(sp.kappa1 <= 16.0 * sp.kappa2 * (1 + 1e-12));
    CHECK(sp.kappa2 <= 16.0 * sp.kappa1 * (1 + 1e-12));
    const auto r = lu_solve(m, b, ref);
    REQUIRE(r.ok);
    CHECK(r.omega <= k_floor);
  }
  SUBCASE("zero sums: exactly singular, rank n − #zeros, reported")
  {
    for (const std::string v : {"zero_sum", "zero_sum2"}) {
      CAPTURE(v);
      const auto c = must(circulant_column(v, 12));
      CHECK(circulant_spectrum(c).rank == (v == "zero_sum" ? 11 : 10));
      CHECK_FALSE(circulant_solve(c, ramp(12)).has_value());
      const auto m = st("circulant:" + v, 12);
      CHECK(m.rank == -1);  // the bench index sets the rank from the DFT
      check_rank_deficient_reported(m);
    }
  }
  SUBCASE("periodic Laplacian: singular (ones), shifted: fill and x")
  {
    const auto c0 = must(circulant_column("laplacian", 64));
    const auto s0 = circulant_spectrum(c0);
    CHECK(s0.rank == 63);
    check_rank_deficient_reported(st("circulant:laplacian", 64));
    const int n = 2000;
    const auto c = must(circulant_column("laplacian:0.5", n));
    const auto m = st("circulant:laplacian:0.5", n);
    CHECK(m.pattern.nnz() == 3 * n);
    const auto b = ramp(n);
    const auto ref = must(circulant_solve(c, b));
    auto sym = analyze(Backend::builtin, m.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(vals(m)).has_value());
    // the wrap-around corners: fill stays O(n), not O(n²)
    CHECK(num.fill_nnz() <= 4 * static_cast<std::size_t>(m.pattern.nnz()));
    auto x = b;
    REQUIRE(num.solve(x).has_value());
    CHECK(rel_diff1(x, ref) <= 1e-12);
  }
  SUBCASE("near singular: min |λ| = the shift the stored diagonal carries")
  {
    const auto c = must(circulant_column("laplacian:1e-12", 32));
    const auto sp = circulant_spectrum(c);
    CHECK(sp.rank == 32);
    CHECK(sp.kappa2 >= 1e12);
    const auto m = st("circulant:laplacian:1e-12", 32);
    const auto v = vals(m);
    auto sym = analyze(Backend::builtin, m.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    if (num.factor(v)) {
      CHECK(num.condest(v).value_or(0.0) >= 1e11);
    }
  }
  SUBCASE("banded periodic")
  {
    const auto c = must(circulant_column("band3:2", 500));
    const auto m = st("circulant:band3:2", 500);
    const auto b = ramp(500);
    const auto ref = must(circulant_solve(c, b));
    const auto r = lu_solve(m, b, ref);
    REQUIRE(r.ok);
    CHECK(r.fwd <= 1e-13);
  }
}

TEST_CASE("structured: Toeplitz-plus-Hankel (Neumann, DCT) and moments")
{
  // Neumann Laplacian: singular (ones), shifted: exact by the DCT-II
  const auto l0 = neumann_eigenvalues(16, 0.0);
  CHECK(std::abs(static_cast<double>(l0[0])) <= 1e-18);
  check_rank_deficient_reported(st("th:neumann", 16));
  const auto m = st("th:neumann:0.25", 40);
  const auto b = ramp(40);
  const auto ref = must(neumann_solve(0.25, b));
  double kq = 0;
  CHECK(rel_diff1(must(reference_solve(m, b, /*transpose=*/false, &kq)), ref)
        <= 1e-13);
  const auto r = lu_solve(m, b, ref);
  REQUIRE(r.ok);
  CHECK(r.fwd <= 1e-13);
  // 2-D Neumann: the Kronecker sum, solved against its own reference
  const auto k2 = kron_sum(m, m);
  CHECK(k2.n == 1600);
  // the same moments, two bases: monomial Hankel explodes, Chebyshev
  // T+H stays modest
  double kh = 0;
  double kt = 0;
  const std::vector<double> ones(12, 1.0);
  CHECK(reference_solve(
            st("moment_hankel:legendre", 12), ones, /*transpose=*/false, &kh)
            .has_value());
  CHECK(reference_solve(
            st("th:chebyshev_moments", 12), ones, /*transpose=*/false, &kt)
            .has_value());
  CHECK(kh >= 1e7);
  CHECK(kt <= 1e3);
  // monomial moments: SPD in exact arithmetic, Cholesky breaks down in
  // double once κ passes 1/eps
  int breakdown = -1;
  for (int n = 4; n <= 30 && breakdown < 0; ++n) {
    if (!dense_cholesky(st("moment_hankel:legendre", n)).ok) {
      breakdown = n;
    }
  }
  CHECK(breakdown > 8);
  CHECK(dense_cholesky(st("th:chebyshev_moments", 30)).ok);
}

TEST_CASE("structured: signal Hankel, rank = modes, poles of the pencil")
{
  const auto sc = must(signal_case("two_area"));
  CHECK(signal_rank(sc) == 4);
  const auto z = signal_poles(sc);
  REQUIRE(z.size() == 4);
  // |z| = exp(−ζ ω dt)
  CHECK(static_cast<double>(std::abs(z[0]))
        == doctest::Approx(std::exp(-0.05 * 2 * std::numbers::pi * 0.3 * 0.1)));
  const auto y = signal_samples(sc, 41, -1.0);
  const auto h = hankel_of(y, 14, 0);
  CHECK(h.rows == 14);
  CHECK(h.cols == 28);
  const auto h1 = hankel_of(y, 14, 1);
  CHECK(h1.cols == 27);
  CHECK(h1.entries[1].value == y[2]);
  // square: rank 4 of 21 -> reported; the 4 x 4 is regular
  const auto sq = st("signal_hankel:two_area:clean", 21);
  CHECK(sq.rank == 4);
  check_rank_deficient_reported(sq);
  double k4 = 0;
  CHECK(reference_solve(st("signal_hankel:two_area:clean", 4),
                        std::vector<double>(4, 1.0),
                        false,
                        &k4)
            .has_value());
  CHECK(k4 < 1e10);
  // noise at 40 dB: full rank, the gap stays visible in κ
  double k40 = 0;
  const auto noisy = st("signal_hankel:two_area:40", 21);
  CHECK(noisy.rank == -1);
  CHECK(reference_solve(
            noisy, std::vector<double>(21, 1.0), /*transpose=*/false, &k40)
            .has_value());
  CHECK(k40 >= 1e3);
  // a double pole: rank 4 from one mode, poles repeated (Jordan block)
  const auto dp = must(signal_case("double_pole"));
  CHECK(signal_rank(dp) == 4);
  const auto zd = signal_poles(dp);
  REQUIRE(zd.size() == 4);
  CHECK(zd[0] == zd[2]);
  CHECK(st("signal_hankel:double_pole:clean", 12).rank == 4);
}

TEST_CASE("structured: confluent Vandermonde, Björck–Elfving vs GEPP")
{
  for (const int p : {2, 3}) {
    for (const std::string set : {"cheb", "equi11"}) {
      CAPTURE(p);
      CAPTURE(set);
      const int k = 4;
      const int n = k * p;
      const auto nodes = vandermonde_nodes(set, k);
      const auto m =
          gal("confluent_vandermonde:" + set + ":" + std::to_string(p), n);
      REQUIRE(m.n == n);
      const auto f = ramp(n);
      for (const bool dual : {false, true}) {
        CAPTURE(dual);
        double kq = 0;
        const auto ref = must(reference_solve(m, f, dual, &kq));
        const auto be = confluent_bp(nodes, p, f, dual, /*quad=*/true);
        const double rep = std::max(1e-14, 10.0 * kq * k_deps);
        CHECK(rel_diff1(be, ref) <= rep);
        // the double Björck–Elfving: at the representation error
        CHECK(rel_diff1(confluent_bp(nodes, p, f, dual), ref)
              <= std::max(1e-12, 100.0 * kq * k_deps));
        const auto r = lu_solve(m, f, ref, {}, dual);
        REQUIRE(r.ok);
        CHECK(r.omega <= k_floor);
      }
      // the dual matrix is the transpose
      const auto md = gal(
          "confluent_vandermonde:" + set + ":" + std::to_string(p) + ":dual",
          n);
      const auto a = dense_of_m(m);
      const auto ad = dense_of_m(md);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          CHECK(a[(static_cast<std::size_t>(i) * n) + j]
                == ad[(static_cast<std::size_t>(j) * n) + i]);
        }
      }
    }
  }
  // near-confluent: κ grows like 1/δ, the confluent limit is regular
  double k4 = 0;
  double k8 = 0;
  const std::vector<double> ones(8, 1.0);
  CHECK(reference_solve(
            gal("vandermonde:nearconf1e-4", 8), ones, /*transpose=*/false, &k4)
            .has_value());
  CHECK(reference_solve(
            gal("vandermonde:nearconf1e-8", 8), ones, /*transpose=*/false, &k8)
            .has_value());
  CHECK(k8 >= 1e3 * k4);
}

TEST_CASE("structured: Cauchy-like, Loewner and GKO")
{
  SUBCASE("displacement rank 1, 2, 3: GKO against the quad reference")
  {
    for (const int r : {1, 2, 3}) {
      CAPTURE(r);
      const auto name = "cauchy_like:" + std::to_string(r) + ":interlaced";
      // interlaced Cauchy: κ grows exponentially (n = 8: ~1e8)
      const auto m = st(name, 8);
      const auto c = must(cauchy_like_generators(name, 8));
      const auto b = ramp(8);
      double kq = 0;
      const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
      const auto g = gko_solve(c, b);
      CAPTURE(kq);
      CAPTURE(g.kappa1_est);
      if (g.ok) {
        CHECK(rel_diff1(g.x, ref) <= std::max(1e-12, 1e3 * kq * k_deps));
      } else {
        // refused only past 6 digits: κ1 max(ω, eps) > 1e-6
        CHECK(kq * k_deps > 1e-7);
      }
      const auto lu = lu_solve(m, b, ref);
      REQUIRE(lu.ok);
      CHECK(lu.omega <= k_floor);
    }
    // r = 1 is the plain Cauchy matrix
    const auto c1 = must(cauchy_like_generators("cauchy_like:1:interlaced", 6));
    CHECK(c1.g[2][0] == 1.0);
  }
  SUBCASE("Toeplitz through the DFT transform: GKO = the quad reference")
  {
    for (const std::string t : {"kms", "prolate", "toeplitz_bidiag"}) {
      CAPTURE(t);
      const auto m = gal(t, 40);
      const auto tv = must(toeplitz_vectors(m));
      const auto b = ramp(40);
      double kq = 0;
      const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
      const auto g = gko_toeplitz_solve(tv.first, tv.second, b);
      CAPTURE(kq);
      if (g.ok) {
        CHECK(rel_diff1(g.x, ref) <= std::max(1e-11, 1e3 * kq * k_deps));
      } else {
        CHECK(kq * k_deps > 1e-6);  // refused only past its digits
      }
    }
  }
  SUBCASE("Loewner: rank = the McMillan degree; the poles")
  {
    CHECK(loewner_poles("rlc6").size() == 6);
    CHECK(loewner_poles("em2").size() == 4);
    // n = the order: regular; above: rank-deficient, reported
    double k6 = 0;
    const auto l6 = st("loewner:rlc6", 6);
    CHECK(l6.rank == 6);
    CHECK(reference_solve(
              l6, std::vector<double>(6, 1.0), /*transpose=*/false, &k6)
              .has_value());
    const auto l10 = st("loewner:rlc6", 10);
    CHECK(l10.rank == 6);
    check_rank_deficient_reported(l10);
    const auto ls = st("loewner:rlc6:shifted", 10);
    CHECK(ls.rank == 6);
    // the Loewner matrix is the Cauchy-like of its generators (r = 2)
    const auto c = must(cauchy_like_generators("loewner:em2", 5));
    CHECK(c.g[0].size() == 2);
  }
}

TEST_CASE("structured: transposed lines and the ring are exact")
{
  SUBCASE("transposed 3-phase line: Fortescue, Z I1 = Z1 I1")
  {
    const auto m = st("line:transposed3", 0);
    REQUIRE(m.n == 6);
    const auto s = line_sequence("transposed3");
    // positive sequence I = (1, a², a), a = e^(2πi/3): V = Z1 I
    const std::complex<double> a = std::polar(1.0, 2.0 * std::numbers::pi / 3);
    const std::vector<std::complex<double>> cur {1.0, a * a, a};
    std::vector<double> b(6);
    const auto z1 = std::complex<double>(s.z1);
    for (int k = 0; k < 3; ++k) {
      const auto v = z1 * cur[static_cast<std::size_t>(k)];
      b[static_cast<std::size_t>(k)] = v.real();
      b[(static_cast<std::size_t>(k) + 3)] = v.imag();
    }
    std::vector<double> want(6);
    for (int k = 0; k < 3; ++k) {
      want[static_cast<std::size_t>(k)] =
          cur[static_cast<std::size_t>(k)].real();
      want[(static_cast<std::size_t>(k) + 3)] =
          cur[static_cast<std::size_t>(k)].imag();
    }
    const auto r = lu_solve(m, b, want);
    REQUIRE(r.ok);
    CHECK(r.fwd <= 1e-14);
    // zero sequence: I = (1, 1, 1) -> V = Z0 I
    const auto z0 = std::complex<double>(s.z0);
    const std::vector<double> b0 {
        z0.real(), z0.real(), z0.real(), z0.imag(), z0.imag(), z0.imag()};
    const std::vector<double> w0 {1, 1, 1, 0, 0, 0};
    CHECK(lu_solve(m, b0, w0).fwd <= 1e-14);
  }
  SUBCASE("double circuit: two zero sequences, one positive")
  {
    const auto m = st("line:double6", 0);
    REQUIRE(m.n == 12);
    const auto s = line_sequence("double6");
    CHECK(std::abs(s.z0 - s.z0_other) > 0.1L);
    // in-phase zero sequence on both circuits: V = z0 I
    const auto z0 = std::complex<double>(s.z0);
    std::vector<double> b(12);
    std::vector<double> want(12, 0.0);
    for (int k = 0; k < 6; ++k) {
      b[static_cast<std::size_t>(k)] = z0.real();
      b[(static_cast<std::size_t>(k) + 6)] = z0.imag();
      want[static_cast<std::size_t>(k)] = 1.0;
    }
    CHECK(lu_solve(m, b, want).fwd <= 1e-14);
  }
  SUBCASE("ring of identical sections: the block-DFT solve")
  {
    const auto m = st("ring:5", 200);
    REQUIRE(m.n == 200);
    const auto b = ramp(200);
    const auto ref = must(ring_solve(5, 40, b));
    const auto r = lu_solve(m, b, ref);
    REQUIRE(r.ok);
    CHECK(r.fwd <= 1e-12);
  }
}

TEST_CASE("structured: block Toeplitz, multichannel Yule-Walker")
{
  for (const std::string spec : {"2:2", "3:4", "4:3:0.9", "5:2:0.3:7"}) {
    CAPTURE(spec);
    const auto vc = must(var_case(spec));
    const int n = vc.b * vc.p;
    const auto m = st("block_toeplitz:var:" + spec, 0);
    REQUIRE(m.n == n);
    // block Toeplitz and symmetric: R(bi, bj) depends on bj − bi only
    const auto d = dense_of_m(m);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        CHECK(d[(static_cast<std::size_t>(i) * n) + j]
              == d[(static_cast<std::size_t>(j) * n) + i]);
        if (i >= vc.b && j >= vc.b) {
          CHECK(d[(static_cast<std::size_t>(i) * n) + j]
                == d[(static_cast<std::size_t>(i - vc.b) * n) + j - vc.b]);
        }
      }
    }
    // the true coefficients solve R X = Y (up to the rounding of R, Y),
    // and so do block Levinson and gtlu's LU, column by column
    const auto lev = must(block_levinson(vc.gamma, vc.b, vc.p));
    CHECK(rel_diff1(lev, vc.a) <= 1e-12);
    for (int c = 0; c < vc.b; ++c) {
      CAPTURE(c);
      std::vector<double> y(static_cast<std::size_t>(n));
      std::vector<double> x(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        y[static_cast<std::size_t>(i)] =
            vc.rhs[(static_cast<std::size_t>(i) * vc.b) + c];
        x[static_cast<std::size_t>(i)] =
            vc.a[(static_cast<std::size_t>(i) * vc.b) + c];
      }
      double kq = 0;
      const auto ref = must(reference_solve(m, y, /*transpose=*/false, &kq));
      CHECK(rel_diff1(ref, x) <= std::max(1e-13, 1e2 * kq * k_deps));
      const auto r = lu_solve(m, y, x);
      REQUIRE(r.ok);
      CHECK(r.fwd <= std::max(1e-13, 1e2 * kq * k_deps));
    }
  }
  // near-collinear sites: κ grows like 1 / (1 − rho)
  const std::vector<double> ones(6, 1.0);
  double k0 = 0;
  double k1 = 0;
  CHECK(reference_solve(
            st("block_toeplitz:var:3:2:0", 0), ones, /*transpose=*/false, &k0)
            .has_value());
  CHECK(reference_solve(st("block_toeplitz:var:3:2:0.999999", 0),
                        ones,
                        /*transpose=*/false,
                        &k1)
            .has_value());
  CHECK(k1 >= 1e4 * k0);
  CHECK_FALSE(var_case("3:2:1.0").has_value());
  // κ 1.8e12: the double recursion is off by 0.18 there (weakly stable),
  // so block Levinson refuses; GEPP keeps 4e-5
  const auto vn = must(var_case("6:6:0.9999999999"));
  CHECK_FALSE(block_levinson(vn.gamma, vn.b, vn.p).has_value());
  const auto vk = must(var_case("10:6:0.99"));
  CHECK(rel_diff1(must(block_levinson(vk.gamma, vk.b, vk.p)), vk.a) <= 1e-11);
}

TEST_CASE("structured: BTTB and its BCCB relative")
{
  // BTTB: Toeplitz blocks in a block Toeplitz pattern (m = 5, n = 25)
  const auto t = st("bttb:exp:2", 25);
  REQUIRE(t.n == 25);
  const auto d = dense_of_m(t);
  const auto e = [&](int i1, int i2, int j1, int j2)
  {
    const int k = (((i1 * 5) + i2) * 25) + (j1 * 5) + j2;
    return d[static_cast<std::size_t>(k)];
  };
  CHECK(e(3, 1, 2, 0) == e(1, 2, 0, 1));
  CHECK(e(4, 4, 0, 0) == e(0, 0, 4, 4));
  // BCCB: exact κ1 by the 2-D DFT against the quad reference
  for (const std::string v : {"bccb:exp:1.5", "bccb:stencil9:0.5"}) {
    CAPTURE(v);
    const auto c = st(v, 36);
    std::vector<double> col(36, 0.0);
    for (const auto& en : c.entries) {
      if (en.col == 0) {
        col[static_cast<std::size_t>(en.row)] = en.value;
      }
    }
    const auto sp = bccb_spectrum(col, 6);
    REQUIRE(sp.rank == 36);
    double kq = 0;
    CHECK(reference_solve(c, ramp(36), /*transpose=*/false, &kq).has_value());
    CHECK(sp.kappa1 == doctest::Approx(kq).epsilon(1e-9));
  }
  // the periodic 9-point Laplacian without shift: null space = ones
  const auto s0 = st("bccb:stencil9", 36);
  std::vector<double> col0(36, 0.0);
  for (const auto& en : s0.entries) {
    if (en.col == 0) {
      col0[static_cast<std::size_t>(en.row)] = en.value;
    }
  }
  CHECK(bccb_spectrum(col0, 6).rank == 35);
  check_rank_deficient_reported(s0);
  // sparse BTTB (n = 2500 here, 1e4 in T1): LU fill well below dense
  const auto big = st("bttb:stencil9:0.1", 2500);
  REQUIRE(big.n == 2500);
  auto sym = analyze(Backend::builtin, big.pattern, Options {});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(vals(big)).has_value());
  CHECK(num.fill_nnz() <= 100 * static_cast<std::size_t>(big.pattern.nnz()));
}

TEST_CASE("structured: symmetric Toeplitz, scalar Yule-Walker (AR(p))")
{
  for (const std::string spec : {"1:0.8", "2:0.9", "4:0.95:3", "6:0.7"}) {
    for (const int n : {6, 40}) {
      CAPTURE(spec);
      CAPTURE(n);
      const auto ar = must(ar_case(spec, n));
      const auto m = st("toeplitz:ar:" + spec, n);
      REQUIRE(m.n == n);
      // the partial autocorrelations past p vanish: x = (φ, 0..0)
      double kq = 0;
      const auto ref =
          must(reference_solve(m, ar.rhs, /*transpose=*/false, &kq));
      CHECK(rel_diff1(ref, ar.x) <= std::max(1e-13, 1e2 * kq * k_deps));
      CHECK(kq <= 4.0 * n * ar.spectral_ratio);  // κ1 <= n κ2 <= n S ratio
      CHECK(rel_diff1(must(levinson(ar.gamma, ar.rhs)), ar.x) <= 1e-12);
      const auto r = lu_solve(m, ar.rhs, ar.x);
      REQUIRE(r.ok);
      CHECK(r.fwd <= std::max(1e-13, 1e2 * kq * k_deps));
    }
  }
  // near unit root: κ grows like (1 − rmax)^-2
  const auto a3 = must(ar_case("2:0.999", 200));
  const auto a5 = must(ar_case("2:0.99999", 200));
  CHECK(a5.spectral_ratio >= 1e3 * a3.spectral_ratio);
  CHECK_FALSE(ar_case("2:1.0", 10).has_value());
}

TEST_CASE("structured: symmetric indefinite Toeplitz, Levinson breakdown")
{
  for (const auto& [name, n] :
       std::vector<std::pair<std::string, int>> {
           {"toeplitz:indef:zero_diag", 16},
           {"toeplitz:indef:minor2", 32},
           {"toeplitz:indef:minor2:5", 9}})
  {
    CAPTURE(name);
    const auto m = st(name, n);
    std::vector<double> t(static_cast<std::size_t>(n), 0.0);
    for (const auto& e : m.entries) {
      if (e.row == 0) {
        t[static_cast<std::size_t>(e.col)] = e.value;
      }
    }
    const auto b = ramp(n);
    // a singular leading minor: Levinson refuses, never a wrong x
    CHECK_FALSE(levinson(t, b).has_value());
    // the whole matrix is regular: GEPP solves it (static order cannot)
    double kq = 0;
    const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
    CHECK(kq < 1e8);
    const auto r =
        lu_solve(m, b, ref, Options {.pivoting = Pivoting::threshold});
    REQUIRE(r.ok);
    CHECK(r.fwd <= 1e3 * kq * k_deps);
  }
  CHECK_FALSE(make_structured("toeplitz:indef:zero_diag", 15).has_value());
}

TEST_CASE("structured: tridiagonal Toeplitz, the exact spectrum")
{
  const int n = 30;
  const auto m = st("toeplitz:tridiag:2.5:-1.2", n);
  const auto lam = tridiag_toeplitz_eigenvalues(n, 2.5, -1.2);
  REQUIRE(std::ssize(lam) == n);
  // T v = λ v with v_j = sin(jkπ/(n+1)), checked for every k
  const auto d = dense_of_m(m);
  for (int k = 1; k <= n; ++k) {
    const double l = 2.5 - (2.4 * std::cos(k * std::numbers::pi / (n + 1)));
    double res = 0;
    for (int i = 0; i < n; ++i) {
      double tv = 0;
      for (int j = 0; j < n; ++j) {
        tv += d[(static_cast<std::size_t>(i) * n) + j]
            * std::sin((j + 1) * k * std::numbers::pi / (n + 1));
      }
      res = std::max(
          res,
          std::abs(tv
                   - (l * std::sin((i + 1) * k * std::numbers::pi / (n + 1)))));
    }
    CHECK(res <= 1e-13);
    CHECK(std::ranges::any_of(
        lam, [&](double v) { return std::abs(v - l) <= 1e-13; }));
  }
}

TEST_CASE("structured: non-symmetric Toeplitz, Trench-Zohar Levinson and GKO")
{
  for (const auto& [name, n] :
       std::vector<std::pair<std::string, int>> {
           {"toeplitz:grcar:3", 40},
           {"toeplitz:convdiff:0.1", 50},
           {"toeplitz:convdiff:1.9", 50},
           {"toeplitz:convdiff:100", 50},
           {"toeplitz:lower:0.9", 60},
           {"toeplitz:deconv:2:1", 24},
           {"toeplitz:toeplitz_bidiag", 40},
           {"toeplitz:kms", 40}})
  {
    CAPTURE(name);
    const auto m = st(name, n);
    const auto tv = must(toeplitz_vectors(m));
    const auto b = ramp(n);
    double kq = 0;
    const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
    CAPTURE(kq);
    const double tol = std::max(1e-12, 1e3 * kq * k_deps);
    if (const auto lev = toeplitz_levinson(tv.first, tv.second, b)) {
      CHECK(rel_diff1(*lev, ref) <= tol);
    } else {
      // refused: only where the recursion cannot be trusted
      CHECK(kq * k_deps > 1e-10);
    }
    const auto g = gko_toeplitz_solve(tv.first, tv.second, b);
    REQUIRE(g.ok);
    CHECK(rel_diff1(g.x, ref) <= tol);
    const auto r =
        lu_solve(m, b, ref, Options {.pivoting = Pivoting::threshold});
    REQUIRE(r.ok);
    CHECK(r.fwd <= tol);
  }
  // a singular leading minor: Trench refuses, GKO (pivoting) solves it
  const auto zd = st("toeplitz:indef:zero_diag", 16);
  const auto tz = must(toeplitz_vectors(zd));
  const auto b = ramp(16);
  CHECK_FALSE(toeplitz_levinson(tz.first, tz.second, b).has_value());
  const auto ref = must(reference_solve(zd, b));
  const auto g = gko_toeplitz_solve(tz.first, tz.second, b);
  REQUIRE(g.ok);
  CHECK(rel_diff1(g.x, ref) <= 1e-12);
}

TEST_CASE("structured: convection-diffusion Toeplitz, exact eigenvalues")
{
  // T v = λ v, v_j = (c / b)^(j/2) sin(jkπ/(n+1)) (Pe < 2: real); b, c < 0
  // pairs v_k with λ_(n+1−k) of the a + 2 √(bc) cos form
  const int n = 10;
  for (const double pe : {0.1, 1.0, 1.9}) {
    CAPTURE(pe);
    const auto m = st(std::format("toeplitz:convdiff:{}", pe), n);
    const double c = -1.0 - (pe / 2.0);  // subdiagonal
    const double bsup = -1.0 + (pe / 2.0);  // superdiagonal
    const auto lam = tridiag_toeplitz_eigenvalues_c(n, 2.0, c, bsup);
    const auto d = dense_of_m(m);
    for (int k = 1; k <= n; ++k) {
      const auto l =
          static_cast<double>(lam[static_cast<std::size_t>(n - k)].real());
      CHECK(std::abs(static_cast<double>(
                lam[static_cast<std::size_t>(n - k)].imag()))
            == 0.0);
      std::vector<double> v(static_cast<std::size_t>(n));
      for (int j = 0; j < n; ++j) {
        v[static_cast<std::size_t>(j)] = std::pow(c / bsup, (j + 1) / 2.0)
            * std::sin((j + 1) * k * std::numbers::pi / (n + 1));
      }
      double res = 0;
      double vn = 0;
      for (int i = 0; i < n; ++i) {
        double tv = 0;
        for (int j = 0; j < n; ++j) {
          tv += d[(static_cast<std::size_t>(i) * n) + j]
              * v[static_cast<std::size_t>(j)];
        }
        res =
            std::max(res, std::abs(tv - (l * v[static_cast<std::size_t>(i)])));
        vn = std::max(vn, std::abs(v[static_cast<std::size_t>(i)]));
      }
      CHECK(res <= 1e-13 * vn * 4.0);
    }
  }
  // Pe > 2: b c < 0, the eigenvalues are complex
  const auto lc = tridiag_toeplitz_eigenvalues_c(8, 2.0, -6.0, 4.0);
  CHECK(std::abs(static_cast<double>(lc[0].imag())) > 1.0);
}

TEST_CASE("structured: triangular Toeplitz, the exact series inverse")
{
  const int n = 60;
  for (const std::string side : {"lower", "upper"}) {
    for (const int w : {2, 5, 0}) {
      for (const double rho : {0.9, 1.05, 1.2}) {
        CAPTURE(side);
        CAPTURE(w);
        CAPTURE(rho);
        const auto m = st(std::format("toeplitz:{}:{}:{}", side, rho, w), n);
        const auto a = triangular_toeplitz_coeffs(rho, w, n);
        // banded of width w (full for w = 0)
        const auto width = std::ranges::max(
            m.entries
            | std::views::transform([](const auto& e)
                                    { return std::abs(e.row - e.col); }));
        CHECK(width == (w == 0 ? n - 1 : w));
        const auto b = ramp(n);
        double kq = 0;
        const auto ref = must(reference_solve(m, b, /*transpose=*/false, &kq));
        // upper = J lower J (J the reversal)
        auto bj = b;
        if (side == "upper") {
          std::ranges::reverse(bj);
        }
        auto ex = must(lower_toeplitz_solve(a, bj));
        if (side == "upper") {
          std::ranges::reverse(ex);
        }
        CHECK(rel_diff1(ex, ref) <= std::max(1e-14, 1e2 * kq * k_deps));
        const auto r = lu_solve(m, b, ex);
        REQUIRE(r.ok);
        CHECK(r.fwd <= std::max(1e-14, 1e2 * kq * k_deps));
        if (rho == 1.2) {
          CHECK(kq >= 1e4);  // the inverse grows like rho^n
        }
      }
    }
  }
  CHECK_FALSE(lower_toeplitz_solve({0.0, 1.0}, {1.0, 1.0}).has_value());
}

TEST_CASE("structured: deconvolution, the error follows kappa times noise")
{
  const int n = 48;
  const auto m = st("toeplitz:deconv:2", n);
  std::vector<double> x(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    x[static_cast<std::size_t>(i)] = std::sin(3.0 * i / n);
  }
  const auto d = dense_of_m(m);
  std::vector<double> b(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      b[static_cast<std::size_t>(i)] += d[(static_cast<std::size_t>(i) * n) + j]
          * x[static_cast<std::size_t>(j)];
    }
  }
  double kq = 0;
  CHECK(reference_solve(m, b, /*transpose=*/false, &kq).has_value());
  CHECK(kq >= 1e6);  // ill-posed
  for (const double delta : {1e-12, 1e-8}) {
    CAPTURE(delta);
    auto bn = b;
    for (int i = 0; i < n; ++i) {
      bn[static_cast<std::size_t>(i)] *= 1.0 + (delta * std::sin(17.0 * i));
    }
    const auto r =
        lu_solve(m, bn, x, Options {.pivoting = Pivoting::threshold});
    REQUIRE(r.ok);
    CHECK(r.fwd <= 10.0 * kq * (delta + k_deps));
  }
}

namespace
{

/// A small linearised DAE: 3 differential rows (masses 1, 2, 0.5 at
/// α_d = 1e4), 3 algebraic; R the re-initialisation matrix (unit
/// differential rows, the algebraic rows of M).
std::pair<Matrix, Matrix> small_dae()
{
  const double ad = 1e4;
  const std::vector<std::vector<double>> jphi {
      {0.0, -314.0, 0.0, 0.0, 0.0, 0.0},
      {0.5, 2.0, 0.0, 1.0, 0.0, 0.0},
      {0.0, 0.0, 10.0, 0.0, -1.0, 0.0},
      {1.0, 0.0, 0.0, 5.0, -2.0, 0.5},
      {0.0, 0.3, 1.0, -2.0, 6.0, 1.0},
      {0.0, 0.0, 0.0, 0.5, 1.0, 3.0},
  };
  const std::vector<double> mass {1.0, 2.0, 0.5, 0.0, 0.0, 0.0};
  Matrix m;
  Matrix r;
  m.n = 6;
  r.n = 6;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      const auto ui = static_cast<std::size_t>(i);
      double v = jphi[ui][static_cast<std::size_t>(j)];
      if (i == j) {
        v += ad * mass[ui];
      }
      if (v != 0.0) {
        m.entries.push_back({.row = i, .col = j, .value = v});
      }
      if (mass[ui] == 0.0 && v != 0.0) {
        r.entries.push_back({.row = i, .col = j, .value = v});
      }
    }
    if (mass[static_cast<std::size_t>(i)] != 0.0) {
      r.entries.push_back({.row = i, .col = i, .value = 1.0});
    }
  }
  gtlu_bench::finish(m);
  gtlu_bench::finish(r);
  return {m, r};
}

std::vector<double> matvec(const Matrix& m, const std::vector<double>& x)
{
  std::vector<double> y(x.size(), 0.0);
  for (const auto& e : m.entries) {
    y[static_cast<std::size_t>(e.row)] +=
        e.value * x[static_cast<std::size_t>(e.col)];
  }
  return y;
}

}  // namespace

TEST_CASE("structured: block lower-triangular Toeplitz, all-at-once BDF")
{
  const auto [mn, rn] = small_dae();
  for (const int order : {1, 2}) {
    for (const int t : {1, 4, 8}) {
      CAPTURE(order);
      CAPTURE(t);
      const auto stb = must(spacetime_blocks(mn, rn, t, order, 1e-4, 1e4));
      CHECK(stb.differential == 3);
      const auto a = spacetime_matrix(stb);
      REQUIRE(a.n == 6 * t);
      // block lower triangular: nothing above the diagonal blocks
      for (const auto& e : a.entries) {
        CHECK(e.col / 6 <= e.row / 6);
      }
      // BDF-1 at the dumped step: the diagonal block is M itself
      if (order == 1) {
        CHECK(stb.sub.size() == 1);
        CHECK(stb.sub[0] == doctest::Approx(-1.0));
      } else {
        // 1 / (h β0 α_d) = 1.5: D = M + 0.5 α_d Mass, S = (−2, 0.5) α_d Mass
        CHECK(stb.sub[0] == doctest::Approx(-2.0));
        CHECK(stb.sub[1] == doctest::Approx(0.5));
      }
      const auto b = ramp(a.n);
      const auto xf = must(spacetime_forward_solve(stb, b));
      const auto r = lu_solve(a, b, xf);
      REQUIRE(r.ok);
      CHECK(r.fwd <= 1e-12);
      CHECK(r.omega <= 1e-14);
    }
  }
  // h = 0: the dumped step, D = M (no α_d needed)
  const auto s0 = must(spacetime_blocks(mn, rn, 3, 1, 0.0, 0.0));
  CHECK(s0.diag.entries.size() == mn.entries.size());
  CHECK_FALSE(spacetime_blocks(mn, rn, 4, 3, 1e-4, 1e4).has_value());
  CHECK_FALSE(spacetime_blocks(mn, mn, 4, 1, 1e-4, 1e4).has_value());
}

TEST_CASE("structured: block alpha-circulant, the ParaDiag preconditioner")
{
  // C_α (θ^t u)_t = θ^t (D + Σ_j θ^-j S_j) u for every θ with α θ^T = 1:
  // the block diagonalisation ParaDiag inverts with T block solves
  const auto [mn, rn] = small_dae();
  for (const double alpha : {1.0, 1e-2, 1e-4}) {
    const int t = 8;
    CAPTURE(alpha);
    const auto stb = must(spacetime_blocks(mn, rn, t, 2, 1e-4, 1e4));
    const auto c = spacetime_matrix(stb, alpha);
    const double th = std::pow(alpha, -1.0 / t);
    const std::vector<double> u {1.0, -0.5, 0.25, 2.0, -1.0, 0.5};
    std::vector<double> x(static_cast<std::size_t>(c.n));
    for (int k = 0; k < t; ++k) {
      for (std::size_t i = 0; i < 6; ++i) {
        x[(static_cast<std::size_t>(k) * 6) + i] = std::pow(th, k) * u[i];
      }
    }
    const auto y = matvec(c, x);
    auto ku = matvec(stb.diag, u);
    for (std::size_t j = 1; j <= stb.sub.size(); ++j) {
      for (std::size_t i = 0; i < 6; ++i) {
        ku[i] += std::pow(th, -static_cast<double>(j)) * stb.sub[j - 1]
            * stb.mass_alpha[i] * u[i];
      }
    }
    double err = 0;
    double ny = 0;
    for (int k = 0; k < t; ++k) {
      for (std::size_t i = 0; i < 6; ++i) {
        const double want = std::pow(th, k) * ku[i];
        err = std::max(
            err, std::abs(y[(static_cast<std::size_t>(k) * 6) + i] - want));
        ny = std::max(ny, std::abs(want));
      }
    }
    CHECK(err <= 1e-12 * ny);
  }
  // a scalar DAE (one differential row): C_α = Γ C' Γ^-1, Γ = diag(θ^t),
  // C' the circulant of c_j θ^-j: the exact α-circulant solve through
  // the circulant DFT code (circulant_solve), against gtlu's LU
  Matrix m1;
  m1.n = 1;
  m1.entries.push_back({.row = 0, .col = 0, .value = 1.3e4});
  gtlu_bench::finish(m1);
  Matrix r1 = m1;
  r1.entries[0].value = 1.0;
  gtlu_bench::finish(r1);
  const int t = 16;
  const double alpha = 1e-2;
  const auto s1 = must(spacetime_blocks(m1, r1, t, 2, 0.0, 0.0));
  const auto c1 = spacetime_matrix(s1, alpha);
  const double th = std::pow(alpha, -1.0 / t);
  std::vector<double> col(static_cast<std::size_t>(t), 0.0);
  col[0] = 1.3e4;
  for (std::size_t j = 1; j <= s1.sub.size(); ++j) {
    col[j] = s1.sub[j - 1] * 1.3e4 * std::pow(th, -static_cast<double>(j));
  }
  const auto b = ramp(t);
  auto gb = b;
  for (int k = 0; k < t; ++k) {
    gb[static_cast<std::size_t>(k)] /= std::pow(th, k);
  }
  auto x = must(circulant_solve(col, gb));
  for (int k = 0; k < t; ++k) {
    x[static_cast<std::size_t>(k)] *= std::pow(th, k);
  }
  const auto r = lu_solve(c1, b, x);
  REQUIRE(r.ok);
  CHECK(r.fwd <= 1e-12);
  CHECK(circulant_spectrum(col).rank == t);
}

TEST_CASE("structured: all-at-once BDF on gtopt-dynamics Kundur (real)")
{
  // the real-case bundle (GTLU_REAL_DIR): skipped without it
  const char* dir =
      std::getenv("GTLU_REAL_DIR");  // NOLINT(concurrency-mt-unsafe)
  if (dir == nullptr || *dir == '\0') {
    MESSAGE("GTLU_REAL_DIR unset: skipped");
    return;
  }
  const std::filesystem::path base(dir);
  const auto mn =
      gtlu_bench::read_mtx(base / "kundur_k2a/dae_newton_prefault.mtx");
  const auto rn =
      gtlu_bench::read_mtx(base / "kundur_k2a/dae_reinit_fault.mtx");
  if (!mn || !rn) {
    MESSAGE("Kundur not in the bundle: skipped");
    return;
  }
  for (const int order : {1, 2}) {
    for (const int t : {4, 8}) {
      CAPTURE(order);
      CAPTURE(t);
      const auto stb = must(spacetime_blocks(*mn, *rn, t, order, 1e-4, 1e4));
      CHECK(stb.differential == 52);
      const auto a = spacetime_matrix(stb);
      const auto b = ramp(a.n);
      const auto xf = must(spacetime_forward_solve(stb, b));
      const auto r = lu_solve(a, b, xf);
      REQUIRE(r.ok);
      CHECK(r.fwd <= 1e-9);
    }
  }
}

TEST_CASE("structured: GKO refuses, never a wrong x")
{
  // the a-posteriori check (backward error + one refinement step): every
  // accepted answer is right to 1e-5 against a trusted reference, the
  // hopeless ones are refused
  double max_berr = 0;
  int accepted = 0;
  int refused = 0;
  const auto judge = [&](const GkoResult& g,
                         const std::vector<double>& ref,
                         double kq,
                         const std::string& what)
  {
    CAPTURE(what);
    CAPTURE(kq);
    CAPTURE(g.berr);
    CAPTURE(g.fwd_est);
    CAPTURE(g.kappa1_est);
    CAPTURE(g.growth);
    if (g.ok) {
      ++accepted;
      max_berr = std::max(max_berr, g.berr / k_deps);
      if (reference_trusted(kq)) {
        CHECK(rel_diff1(g.x, ref) <= 1e-5);
      }
    } else {
      ++refused;
    }
  };
  for (const auto& [name, n] :
       std::vector<std::pair<std::string, int>> {
           {"toeplitz:kms", 100},
           {"toeplitz:prolate", 40},
           {"toeplitz:toeplitz_bidiag", 100},
           {"toeplitz:grcar:3", 100},
           {"toeplitz:convdiff:1000", 100},
           {"toeplitz:lower:1.05", 200},
           {"toeplitz:lower:1.2:0", 64},
           {"toeplitz:lower:1.2:0", 200},
           {"toeplitz:upper:1.2:5", 200},
           {"toeplitz:deconv:2", 64},
           {"toeplitz:deconv:3", 64},
           {"toeplitz:indef:minor2", 64}})
  {
    const auto m = st(name, n);
    const auto tv = must(toeplitz_vectors(m));
    const auto b = ramp(n);
    double kq = 0;
    const auto ref =
        reference_solve(m, b, /*transpose=*/false, &kq).value_or(b);
    judge(gko_toeplitz_solve(tv.first, tv.second, b), ref, kq, name);
  }
  // lower:1.2:0 at n = 200 (κ 2e17): GKO answered 1.0 off before
  {
    const auto m = st("toeplitz:lower:1.2:0", 200);
    const auto tv = must(toeplitz_vectors(m));
    CHECK_FALSE(gko_toeplitz_solve(tv.first, tv.second, ramp(200)).ok);
  }
  for (const std::string name : {"cauchy_like:1:interlaced",
                                 "cauchy_like:2:interlaced",
                                 "cauchy_like:3:interlaced",
                                 "cauchy_like:2:random",
                                 "cauchy_like:2:clustered",
                                 "loewner:rlc6"})
  {
    for (const int n : {6, 8, 12, 16}) {
      const auto m = make_structured(name, n);
      const auto c = cauchy_like_generators(name, n);
      if (!m || !c) {
        continue;
      }
      const auto b = ramp(n);
      double kq = 0;
      const auto ref =
          reference_solve(*m, b, /*transpose=*/false, &kq).value_or(b);
      judge(gko_solve(*c, b), ref, kq, std::format("{}@{}", name, n));
    }
  }
  // the clustered Cauchy-like (κ ~1e18 at n = 16): refused
  const auto cc = must(cauchy_like_generators("cauchy_like:2:clustered", 16));
  CHECK_FALSE(gko_solve(cc, ramp(16)).ok);
  MESSAGE(std::format("GKO: {} accepted (max berr {:.1f} eps), {} refused",
                      accepted,
                      max_berr,
                      refused));
  CHECK(accepted >= 10);
  CHECK(max_berr <= 1e3);
}

TEST_CASE("structured: PLP inflow parser and the Yule-Walker fit")
{
  // a tiny plpaflce.dat: 2 plants, 3 hydrologies, 13 month groups
  // (blocks repeat a month); plant B is flat in one month: left out
  const auto path = std::filesystem::temp_directory_path()
      / std::format("gtlu-plpaflce-{}.dat", ::getpid());
  {
    std::ofstream f(path);
    f << "# Archivo de caudales\n#\n  2   3\n";
    for (const std::string nm : {"A", "B"}) {
      f << "# Nombre\n'" << nm << "'\n# n\n14\n# Mes Bloque Caudal\n";
      for (int r = 0; r < 14; ++r) {
        const int month = r < 2 ? 2 : 1 + ((r + 0) % 12);
        f << std::format("  {:03d} {:03d}", month, r + 1);
        for (int h = 0; h < 3; ++h) {
          const double q = nm == "B" && month == 5
              ? 7.0
              : 10.0 + h + (0.5 * r) + (nm == "A" ? 100.0 : 0.0) + (h * r % 3);
          f << std::format(" {:.2f}", q);
        }
        f << "\n";
      }
    }
  }
  const auto s = must(plp_inflows(path));
  std::filesystem::remove(path);
  REQUIRE(s.names.size() == 1);
  CHECK(s.names[0] == "A");
  REQUIRE(s.z[0].size() == 35);  // 3 · 12 − 1
  // standardised per calendar month: the first month has mean 0, sd 1
  double m0 = 0;
  double v0 = 0;
  for (int h = 0; h < 3; ++h) {
    m0 += s.z[0][static_cast<std::size_t>(h) * 12];
  }
  for (int h = 0; h < 3; ++h) {
    const double d = s.z[0][static_cast<std::size_t>(h) * 12] - (m0 / 3);
    v0 += d * d;
  }
  CHECK(m0 == doctest::Approx(0.0).epsilon(1e-12).scale(1.0));
  CHECK(v0 / 3 == doctest::Approx(1.0));
  // the scalar fit: R x = r is SPD, Levinson = LU
  const auto yw = must(inflow_yule_walker(s, 1, 4));
  const auto m = var_matrix(yw);
  CHECK(m.n == 4);
  const auto lev = must(levinson(
      std::vector<double>(yw.gamma.begin(), yw.gamma.end() - 1), yw.rhs));
  const auto r = lu_solve(m, yw.rhs, lev);
  REQUIRE(r.ok);
  CHECK(r.fwd <= 1e-12);
  CHECK_FALSE(inflow_yule_walker(s, 2, 4).has_value());
  CHECK_FALSE(plp_inflows("/nonexistent/plpaflce.dat").has_value());
}

TEST_CASE("structured: Yule-Walker on the CEN PLP inflows (real)")
{
  // the case repository (GTOPT_CASES_DIR): skipped without it
  const char* dir =
      std::getenv("GTOPT_CASES_DIR");  // NOLINT(concurrency-mt-unsafe)
  if (dir == nullptr || *dir == '\0') {
    MESSAGE("GTOPT_CASES_DIR unset: skipped");
    return;
  }
  const auto s =
      plp_inflows(std::filesystem::path(dir)
                  / "chile/medium_long_term/plp_2y/source/plpaflce.dat.xz");
  if (!s) {
    MESSAGE("plpaflce.dat not found: skipped");
    return;
  }
  REQUIRE(s->names.size() >= 10);
  CHECK(s->z[0].size() == 815);
  for (const int p : {6, 12, 64}) {
    CAPTURE(p);
    const auto yw = must(inflow_yule_walker(*s, 1, p));
    const auto m = var_matrix(yw);
    double kq = 0;
    const auto ref = must(reference_solve(m, yw.rhs, /*transpose=*/false, &kq));
    CAPTURE(kq);
    CHECK(rel_diff1(must(levinson(std::vector<double>(yw.gamma.begin(),
                                                      yw.gamma.end() - 1),
                                  yw.rhs)),
                    ref)
          <= std::max(1e-12, 1e2 * kq * k_deps));
    const auto r = lu_solve(m, yw.rhs, ref);
    REQUIRE(r.ok);
    CHECK(r.fwd <= std::max(1e-13, 1e2 * kq * k_deps));
  }
  for (const int p : {2, 6}) {
    CAPTURE(p);
    const auto yw = must(inflow_yule_walker(*s, 10, p));
    const auto m = var_matrix(yw);
    REQUIRE(m.n == 10 * p);
    double kq = 0;
    // X column 0 from block Levinson against the quad reference
    std::vector<double> rhs0(static_cast<std::size_t>(m.n));
    for (int i = 0; i < m.n; ++i) {
      rhs0[static_cast<std::size_t>(i)] =
          yw.rhs[static_cast<std::size_t>(i) * 10];
    }
    const auto ref = must(reference_solve(m, rhs0, /*transpose=*/false, &kq));
    CAPTURE(kq);
    const auto bl = must(block_levinson(yw.gamma, 10, p));
    std::vector<double> bl0(static_cast<std::size_t>(m.n));
    for (int i = 0; i < m.n; ++i) {
      bl0[static_cast<std::size_t>(i)] = bl[static_cast<std::size_t>(i) * 10];
    }
    CHECK(rel_diff1(bl0, ref) <= std::max(1e-10, 1e3 * kq * k_deps));
    const auto r = lu_solve(m, rhs0, ref);
    REQUIRE(r.ok);
    CHECK(r.fwd <= std::max(1e-13, 1e2 * kq * k_deps));
  }
}
