// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Literature small-signal cases on the sparse descriptor pencil, and
// the symmetric spectra of real networks (graph Laplacian, DC B,
// J^T J).
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/dense_eig.hpp>
#include <gtlu/eigs.hpp>

#include "eig_util.hpp"
#include "power_cases.hpp"

using namespace gtlu;
using namespace gtlu::test;

namespace
{

using Sz = std::size_t;

constexpr double k_two_pi = 2.0 * std::numbers::pi;

struct Published
{
  const char* name;
  Complex lambda;  ///< Kundur 1994, Example 12.6, constant Efd
  double df;  ///< accepted |Δf| / f
  double dzeta;  ///< accepted |Δζ| (absolute)
};

// Kundur 1994, Example 12.6 (p. 815), rotor-angle modes with the
// generators on manual excitation (constant field voltage); the same
// values are Table 1 of Iskakov et al., arXiv:1909.02227.  This model
// (classical parameter conversion, equal d/q saturation) gives the
// inter-area mode within 0.2 % in frequency and 0.2 points in damping;
// the local modes within 1 % in frequency but ~1.4 points more damped
// (8.6 % vs 7.2 %).  OPEN DISCREPANCY, not tuned: the aperiodic modes
// differ as well (published −0.096, −0.117 rotor angle, −0.265, −0.276
// flux; here −0.052, −0.128, −0.198, −0.210), and no variant closes the
// gap (saturation none / equal / round rotor, Ex. 12.6 or constant-Z
// loads, classical or exact §4.2.2 damper conversion: the exact one
// moves the local frequencies 3 % off).  The stator equations neglect
// the speed variation and Tm is constant, as Kundur §12.3.  The open
// STEPSS Kundur case (SPS-L) carries AVR, PSS and governors, so its
// modes (0.625 Hz, ζ −2.3 % without PSS) do not compare.
constexpr std::array<Published, 3> k_kundur {{
    {.name = "inter-area",
     .lambda = {-0.111, 3.43},
     .df = 0.005,
     .dzeta = 0.003},
    {.name = "local area 1",
     .lambda = {-0.492, 6.82},
     .df = 0.01,
     .dzeta = 0.02},
    {.name = "local area 2",
     .lambda = {-0.506, 7.02},
     .df = 0.01,
     .dzeta = 0.02},
}};

Complex closest(const std::vector<Complex>& all, Complex target)
{
  Complex best = all.front();
  for (const Complex l : all) {
    if (std::abs(l - target) < std::abs(best - target)) {
      best = l;
    }
  }
  return best;
}

}  // namespace

TEST_CASE("Kundur two-area (Example 12.6): published rotor modes")  // NOLINT
{
  const auto pc = kundur_two_area();
  CHECK(pc.init_residual <= 1e-10);
  CHECK(pc.j.n() == 62);
  int nx = 0;
  const auto as = dense_state_matrix(pc, nx);
  REQUIRE(nx == 24);
  auto ref = dense_eigvals(as, nx);
  REQUIRE(ref.has_value());
  auto solver = LuShiftSolver::create(pc.j, pc.e).value();
  for (const auto& m : k_kundur) {
    CAPTURE(m.name);
    const Complex dense = closest(*ref, m.lambda);
    const double f_pub = m.lambda.imag() / k_two_pi;
    const double f = dense.imag() / k_two_pi;
    CHECK(std::abs(f - f_pub) <= m.df * f_pub);
    CHECK(std::abs(damping_ratio(dense) - damping_ratio(m.lambda)) <= m.dzeta);
    // the sparse shift-invert on the pencil agrees with the dense A_s
    auto r = eigs_shift_invert(
        pc.j, pc.e, {0.0, m.lambda.imag()}, *solver, {.nev = 4});
    REQUIRE(r.has_value());
    CHECK(r->converged);
    const Complex sp = closest(
        [&]
        {
          std::vector<Complex> v;
          for (const auto& p : r->pairs) {
            v.push_back(p.lambda);
          }
          return v;
        }(),
        dense);
    CHECK(std::abs(sp - dense) <= 1e-9 * std::abs(dense));
    for (const auto& p : r->pairs) {
      CHECK(p.residual <= k_floor);
    }
  }
}

TEST_CASE(
    "Kundur two-area: spectral abscissa along the imaginary axis")  // NOLINT
{
  const auto pc = kundur_two_area();
  auto solver = LuShiftSolver::create(pc.j, pc.e).value();
  auto r = spectral_abscissa(pc.j,
                             pc.e,
                             *solver,
                             {.shift_real = 0.0,
                              .omega_max = k_two_pi * 2.0,
                              .initial_shifts = 6,
                              .strip_halfwidth = 0.2,
                              .zero_tol = 1e-5,
                              .eigs = {.nev = 6}});
  REQUIRE(r.has_value());
  // with constant field voltage every non-zero mode is stable; the
  // least damped oscillatory one is the inter-area mode (ζ ≈ 3.2 %)
  CHECK(r->abscissa < 0.0);
  CHECK(r->min_damping == doctest::Approx(0.032).epsilon(0.35));
  CHECK(r->gaps.empty());
  CHECK(r->max_residual <= k_floor);
  CHECK(r->refactorizations >= 1);
  // the reference-angle double zero eigenvalue is found and set aside
  bool zero = false;
  for (const auto& m : r->modes) {
    zero = zero || std::abs(m.lambda) <= 1e-5;
  }
  CHECK(zero);
}

namespace
{

/// Every dense eigenvalue of `pc` in the certified region of `o` (strip
/// and real segment, Im >= 0, outside the zero cluster) is in `modes`.
int missed_in_region(const PencilCase& pc,
                     const AbscissaOptions& o,
                     const AbscissaResult& r,
                     double& dense_rightmost)
{
  int nx = 0;
  const auto as = dense_state_matrix(pc, nx);
  auto ev = dense_eigvals(as, nx);
  REQUIRE(ev.has_value());
  const double h = o.strip_halfwidth;
  int miss = 0;
  dense_rightmost = -1e300;
  for (const Complex l : *ev) {
    if (std::abs(l) <= o.zero_tol) {
      continue;
    }
    dense_rightmost = std::max(dense_rightmost, l.real());
    if (l.imag() < 0.0) {
      continue;
    }
    const bool strip =
        std::abs(l.real() - o.shift_real) <= h && l.imag() <= o.omega_max;
    const bool seg = l.imag() == 0.0 && std::abs(l.real() - o.shift_real) <= h;
    if (!strip && !seg) {
      continue;
    }
    double best = std::numeric_limits<double>::infinity();
    for (const auto& m : r.modes) {
      best = std::min(best, std::abs(m.lambda - l));
    }
    if (best > 1e-6 * std::max(1.0, std::abs(l))) {
      CAPTURE(l);
      ++miss;
    }
  }
  return miss;
}

}  // namespace

TEST_CASE(
    "spectral_abscissa: Kundur, default options, certified coverage")  // NOLINT
{
  // the default search (strip ±0.5, 0..20 rad/s, real pass on) covers
  // the region without gaps; the rightmost non-zero eigenvalue is real
  // (−0.0522, a field-flux decay mode), left of the inter-area pair
  const auto pc = kundur_two_area();
  auto solver = LuShiftSolver::create(pc.j, pc.e).value();
  const AbscissaOptions o {};
  auto r = spectral_abscissa(pc.j, pc.e, *solver, o);
  REQUIRE(r.has_value());
  CHECK(r->certified);
  CHECK(r->gaps.empty());
  CHECK(r->real_gaps.empty());
  double dense_right = 0.0;
  CHECK(missed_in_region(pc, o, *r, dense_right) == 0);
  CHECK(r->abscissa == doctest::Approx(dense_right).epsilon(1e-9));
  CHECK(r->abscissa == doctest::Approx(-0.0522392).epsilon(1e-5));
  CHECK(r->max_residual <= k_floor);
  CHECK(r->factorizations + r->refactorizations
        == static_cast<std::int32_t>(r->shifts.size()));
}

TEST_CASE(
    "spectral_abscissa: unstable real eigenvalues of a tied chain")  // NOLINT
{
  // ten Kundur copies tied at bus 8: the ties split each copy's
  // defective zero into ±sqrt pairs, real eigenvalues up to +0.26
  // (dense check); the complex shifts alone miss them (their disks
  // shrink on the clusters by the axis), the real pass finds them
  const auto pc = tile_pencil(kundur_two_area(), 10, 7, 0.1);
  const AbscissaOptions o {
      .omega_max = 12.0, .strip_halfwidth = 0.25, .zero_tol = 1e-5};
  {
    auto solver = LuShiftSolver::create(pc.j, pc.e).value();
    auto r = spectral_abscissa(pc.j, pc.e, *solver, o);
    REQUIRE(r.has_value());
    CHECK(r->certified);
    double dense_right = 0.0;
    CHECK(missed_in_region(pc, o, *r, dense_right) == 0);
    CHECK(dense_right > 0.2);
    // right of the strip (0.261 > 0.25) yet found by the real pass
    CHECK(r->abscissa == doctest::Approx(dense_right).epsilon(1e-9));
    CHECK(r->nev_used > o.eigs.nev);  // grown where the modes cluster
  }
  SUBCASE("a starved search is never certified")
  {
    // small nev, no growth, few shifts: whatever it finds, it must not
    // claim the region
    AbscissaOptions s = o;
    s.initial_shifts = 2;
    s.initial_real_shifts = 1;
    s.max_shifts = 3;
    s.eigs.nev = 3;
    s.nev_max = 3;
    auto solver = LuShiftSolver::create(pc.j, pc.e).value();
    auto r = spectral_abscissa(pc.j, pc.e, *solver, s);
    REQUIRE(r.has_value());
    double dense_right = 0.0;
    const int miss = missed_in_region(pc, s, *r, dense_right);
    CHECK(miss > 0);
    CHECK_FALSE(r->certified);
    CHECK((!r->gaps.empty() || !r->real_gaps.empty()));
  }
}

TEST_CASE("WSCC 9-bus classical: DAE pencil vs Kron-reduced ODE")  // NOLINT
{
  const auto pc = wscc_nine_bus();
  CHECK(pc.init_residual <= 1e-10);
  const auto kron = wscc_nine_bus_kron_modes();
  REQUIRE(kron.size() == 2);
  int nx = 0;
  const auto as = dense_state_matrix(pc, nx);
  auto ref = dense_eigvals(as, nx);
  REQUIRE(ref.has_value());
  auto solver = LuShiftSolver::create(pc.j, pc.e).value();
  for (const double w : kron) {
    CAPTURE(w);
    // classical, D = 0, constant impedance: λ = ±j w exactly
    const Complex dense = closest(*ref, {0.0, w});
    CHECK(std::abs(dense - Complex {0.0, w}) <= 1e-9 * w);
    // shift on the imaginary axis, right next to an undamped mode
    auto r =
        eigs_shift_invert(pc.j, pc.e, {0.0, w * 1.01}, *solver, {.nev = 2});
    REQUIRE(r.has_value());
    REQUIRE(!r->pairs.empty());
    CHECK(std::abs(r->pairs[0].lambda - Complex {0.0, w}) <= 1e-9 * w);
    CHECK(r->pairs[0].residual <= k_floor);
  }
}

TEST_CASE("network spectra: Laplacian Fiedler value, DC B, J^T J")  // NOLINT
{
  for (const auto& pc : {kundur_two_area(), wscc_nine_bus()}) {
    CAPTURE(pc.name);
    const Index nb = pc.n_bus;
    const auto m = identity(nb);
    for (const bool weighted : {false, true}) {
      CAPTURE(weighted);
      const auto l = graph_laplacian(pc, weighted);
      auto ref = dense_sym_eig(sparse_to_dense(l), nb, /*want_vectors=*/false);
      REQUIRE(ref.has_value());
      // λ1 = 0 (connected): σ = 0 is singular; the solver moves it
      auto s = LuRealShiftSolver::create(l, m).value();
      auto r = lanczos_shift_invert(l, m, 0.0, *s, {.nev = 3});
      REQUIRE(r.has_value());
      CHECK(r->shift_perturbations >= 1);
      std::vector<double> got;
      for (const auto& p : r->pairs) {
        got.push_back(p.lambda);
        CHECK(p.residual <= k_floor);
      }
      std::ranges::sort(got);
      const double scale = ref->values.back();
      CHECK(std::abs(got[0]) <= k_floor * scale);
      // the algebraic connectivity (Fiedler 1973)
      CHECK(std::abs(got[1] - ref->values[1]) <= k_floor * scale);
      CHECK(ref->values[1] > 0.0);
    }
    // DC B (slack removed): SPD, smallest eigenvalues at σ = 0
    const auto b = dc_b_matrix(pc, 0);
    auto refb =
        dense_sym_eig(sparse_to_dense(b), nb - 1, /*want_vectors=*/false);
    REQUIRE(refb.has_value());
    CHECK(refb->values.front() > 0.0);
    const auto mb = identity(nb - 1);
    auto sb = LuRealShiftSolver::create(b, mb).value();
    auto rb = lanczos_shift_invert(b, mb, 0.0, *sb, {.nev = 2});
    REQUIRE(rb.has_value());
    CHECK(rb->shift_perturbations == 0);
    double lmin = 1e300;
    for (const auto& p : rb->pairs) {
      lmin = std::min(lmin, p.lambda);
    }
    CHECK(std::abs(lmin - refb->values.front())
          <= k_floor * refb->values.back());
  }
  // J^T J of the Kundur pencil: σ_i² (the singular values of J from the
  // symmetric [0 J; J^T 0], an independent route; feat/svd will add a
  // third)
  const auto pc = kundur_two_area();
  const Index n = pc.j.n();
  const auto jd = sparse_to_dense(pc.j);
  const auto un = static_cast<Sz>(n);
  std::vector<double> jtj(un * un, 0.0);
  std::vector<double> aug(4 * un * un, 0.0);
  for (Sz c = 0; c < un; ++c) {
    for (Sz r = 0; r < un; ++r) {
      double s = 0.0;
      for (Sz k = 0; k < un; ++k) {
        s += jd[k + (r * un)] * jd[k + (c * un)];
      }
      jtj[r + (c * un)] = s;
      aug[r + ((un + c) * 2 * un)] = jd[r + (c * un)];
      aug[(un + c) + (r * 2 * un)] = jd[r + (c * un)];
    }
  }
  auto sv = dense_sym_eig(aug, 2 * n, /*want_vectors=*/false);
  REQUIRE(sv.has_value());
  // ±σ_i: the sorted |values| hold each σ twice
  std::vector<double> absv;
  for (const double v : sv->values) {
    absv.push_back(std::abs(v));
  }
  std::ranges::sort(absv);
  std::vector<double> sig;
  for (Sz i = 0; i < absv.size(); i += 2) {
    sig.push_back(absv[i]);
  }
  const auto kk = sparse_of(jtj, n);
  const auto mi = identity(n);
  auto s = LuRealShiftSolver::create(kk, mi).value();
  auto r = lanczos_shift_invert(kk, mi, 0.0, *s, {.nev = 3});
  REQUIRE(r.has_value());
  std::vector<double> got;
  for (const auto& p : r->pairs) {
    got.push_back(p.lambda);
    CHECK(p.residual <= k_floor);
  }
  // the reference σ² nearest the shift actually used (σ = 0 is on the
  // zero singular value of J, the reference-angle mode: moved)
  CHECK(r->shift_perturbations >= 1);
  std::vector<double> sig2;
  sig2.reserve(sig.size());
  for (const double v : sig) {
    sig2.push_back(v * v);
  }
  std::ranges::sort(
      sig2,
      [&](double a, double b)
      { return std::abs(a - r->shift_used) < std::abs(b - r->shift_used); });
  std::ranges::sort(
      got,
      [&](double a, double b)
      { return std::abs(a - r->shift_used) < std::abs(b - r->shift_used); });
  const double big = sig.back() * sig.back();
  for (Sz i = 0; i < got.size(); ++i) {
    // σ² vs λ(J^T J): absolute error eps ‖J‖² on both routes
    CHECK(std::abs(got[i] - sig2[i]) <= k_floor * big);
  }
}
