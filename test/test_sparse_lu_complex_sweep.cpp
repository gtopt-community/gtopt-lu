// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex_sweep.cpp
 * @brief     Frequency-domain / harmonic network matrices Y(ω) = G + jωC
 *            + 1/(jωL) over a sweep of ω: refactors with changing complex
 *            values on a fixed pattern, resonances seen by condest
 *
 * The IEEE 14-bus network at harmonic order h = ω/ω0: each branch r +
 * jhx in series, its charging jhb/2 at both ends; a shunt capacitor bank
 * at bus 9 (jhB_C), a shunt reactor at bus 3 (1/(jhX_L)), the loads as
 * constant conductances, and the generators as their subtransient
 * reactances to ground.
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

namespace sparse_lu_complex_sweep_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

constexpr double k_c = 1e3;

/// Y(h) of the IEEE 14-bus network (dense, then CSC on the fixed
/// pattern: diagonal + branches).
Mat<Complex> y_of_h(double h)
{
  const auto net = ieee14();
  const auto n = ux(static_cast<Index>(net.buses));
  std::vector<Complex> y(n * n);
  const auto at = [&](int r, int c) -> Complex&
  {
    return y[(static_cast<std::size_t>(r) * n) + static_cast<std::size_t>(c)];
  };
  for (const auto& br : net.branches) {
    const Complex ys = 1.0 / Complex {br.r, h * br.x};
    const Complex half_b {0.0, h * br.b / 2.0};
    const double tau = br.tap == 0.0 ? 1.0 : br.tap;
    const int f = br.from - 1;
    const int t = br.to - 1;
    at(f, f) += (ys + half_b) / (tau * tau);
    at(t, t) += ys + half_b;
    at(f, t) -= ys / tau;
    at(t, f) -= ys / tau;
  }
  at(8, 8) += Complex {0.0, h * 0.19};  // capacitor bank (19 MVAr)
  at(2, 2) += 1.0 / Complex {0.0, h * 4.0};  // reactor, X_L = 4 p.u.
  // loads as conductances at nominal voltage, generators x'' = 0.2 p.u.
  for (std::size_t i = 0; i < n; ++i) {
    const Complex s = net.injection[i];
    if (!std::isnan(s.real())) {
      at(static_cast<int>(i), static_cast<int>(i)) += -s.real();
    }
  }
  for (const int g : {0, 1, 2, 5, 7}) {
    at(g, g) += 1.0 / Complex {0.0, h * 0.2};
  }
  return from_dense(static_cast<Index>(n), std::move(y));
}

}  // namespace

TEST_CASE("complex sweep: Y(ω) refactored along a harmonic sweep")  // NOLINT
{
  const auto shape = y_of_h(1.0);
  for (const auto& opts :
       {
           Options {},
           Options {.pivoting = Pivoting::threshold},
           Options {.refine_max_iter = 2, .scaling = Scaling::max},
       })
  {
    auto sym = analyze(Backend::builtin, shape.pattern, opts);
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    std::vector<Complex> injection(14, Complex {});
    injection[2] = {0.0, 1.0};  // a 1 p.u. harmonic current at bus 3
    double kappa_min = 1e300;
    double kappa_max = 0.0;
    double z_first = -1.0;
    double z_last = 0.0;
    double z_max = 0.0;
    double h_peak = 0.0;
    // h = 0.2 * 1.05^k up to 40 (an integer loop counter)
    const int steps =
        1 + static_cast<int>(std::floor(std::log(200.0) / std::log(1.05)));
    for (int k = 0; k < steps; ++k) {
      const double h = 0.2 * std::pow(1.05, k);
      CAPTURE(h);
      const auto y = y_of_h(h);
      REQUIRE(y.pattern == shape.pattern);  // the pattern never changes
      auto ok = lu.refactor(y.values);
      if (!ok) {
        ok = lu.factor(y.values);  // the pivots of before no longer fit
      }
      REQUIRE(ok);
      auto v = injection;
      REQUIRE(lu.solve(y.values, v));
      CHECK(backward_error(y.pattern, y.values, v, injection).value_or(1.0)
            <= k_c * k_eps);
      auto ref = injection;
      REQUIRE(dense_solve(y, SolveOp::none, ref));
      const double kappa = lu.condest(y.values).value_or(-1.0);
      REQUIRE(kappa > 0.0);
      CHECK(rel_diff<Complex>(v, ref) <= k_c * k_eps * kappa);
      kappa_min = std::min(kappa_min, kappa);
      kappa_max = std::max(kappa_max, kappa);
      // the driving-point impedance |Z_33(h)| = |V_3 / I_3|
      if (z_first < 0.0) {
        z_first = std::abs(v[2]);
      }
      z_last = std::abs(v[2]);
      if (std::abs(v[2]) > z_max) {
        z_max = std::abs(v[2]);
        h_peak = h;
      }
    }
    CHECK(steps > 100);
    // a parallel resonance of the capacitors with the network inductance:
    // |Z_33| peaks inside the sweep well above both ends (measured
    // 2026-12-14: h = 23.9, |Z| 0.022 at h = 0.2, 16.8 at the peak, 1.44
    // at h = 40; κ1 from 37 to 200)
    CHECK(h_peak > 0.3);
    CHECK(h_peak < 35.0);
    CHECK(z_max > 3.0 * z_first);
    CHECK(z_max > 3.0 * z_last);
    CHECK(kappa_max > 2.0 * kappa_min);
    CHECK(lu.stats().refactors + lu.stats().factors == steps);
  }
}

TEST_CASE(
    "complex sweep: refactor equals a fresh factor on the static "
    "order")  // NOLINT
{
  const auto y1 = y_of_h(3.0);
  const auto y2 = y_of_h(7.5);
  auto sym = analyze(Backend::builtin, y1.pattern, {});
  REQUIRE(sym);
  ComplexNumeric a(*sym);
  ComplexNumeric b(*sym);
  REQUIRE(a.factor(y1.values));
  REQUIRE(a.refactor(y2.values));
  REQUIRE(b.factor(y2.values));
  std::vector<Complex> xa(14, Complex {1.0, 0.5});
  auto xb = xa;
  REQUIRE(a.solve_conjugate_transpose(xa));
  REQUIRE(b.solve_conjugate_transpose(xb));
  CHECK(xa == xb);  // bit for bit: the same kernel, the same values
}

}  // namespace sparse_lu_complex_sweep_test
