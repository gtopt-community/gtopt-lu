// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex_ybus.cpp
 * @brief     The complex bus admittance matrix Y = G + jB (IEEE 14-bus):
 *            complex symmetric, not Hermitian; the current-injection form
 *            I = Y V; shunts; phase-shifting transformers (Y non-symmetric)
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "complex_test_support.hpp"

namespace sparse_lu_complex_ybus_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

constexpr double k_c = 1e3;

[[nodiscard]] bool is_symmetric(const Mat<Complex>& y)
{
  for (Index r = 0; r < y.n; ++r) {
    for (Index c = 0; c < y.n; ++c) {
      if (y.at(r, c) != y.at(c, r)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool is_hermitian(const Mat<Complex>& y)
{
  for (Index r = 0; r < y.n; ++r) {
    for (Index c = 0; c < y.n; ++c) {
      if (y.at(r, c) != std::conj(y.at(c, r))) {
        return false;
      }
    }
  }
  return true;
}

std::vector<Complex> solve_op(ComplexNumeric& lu,
                              const Mat<Complex>& y,
                              SolveOp op,
                              std::vector<Complex> b)
{
  REQUIRE(lu.solve(op, y.values, b));
  return b;
}

}  // namespace

TEST_CASE("complex Ybus: IEEE 14 is complex symmetric, not Hermitian")
// NOLINT
{
  const auto net = ieee14();
  const auto y = ybus(net);
  CHECK(y.n == 14);
  CHECK(y.pattern.nnz() == 14 + (2 * 20));  // diagonal + both branch ends
  CHECK(is_symmetric(y));
  CHECK_FALSE(is_hermitian(y));
  // the series admittances are inductive: Im(Y_ii) < 0 at every bus
  for (Index i = 0; i < y.n; ++i) {
    CHECK(y.at(i, i).imag() < 0.0);
  }
}

TEST_CASE("complex Ybus: the current-injection form I = Y V")  // NOLINT
{
  const auto net = ieee14();
  const auto y = ybus(net);
  const auto& v = net.voltage;
  std::vector<Complex> current(ux(y.n));
  multiply(y.pattern, y.values, v, current);
  // physics: S_i = V_i conj(I_i) is the net injection at the load
  // buses.  The published solution has Vm to 1e-3 and Va to 1e-2
  // degrees: P comes back within 0.4 MW, Q within 4.3 MVAr (bus 4,
  // where 22 p.u. of series susceptance meet: dQ ~ b·dVm)
  for (std::size_t i = 0; i < v.size(); ++i) {
    const Complex s = v[i] * std::conj(current[i]);
    if (!std::isnan(net.injection[i].real())) {
      CAPTURE(i);
      CHECK(std::abs(s.real() - net.injection[i].real()) < 0.005);
      CHECK(std::abs(s.imag() - net.injection[i].imag()) < 0.05);
    }
  }
  for (const auto& opts :
       {
           Options {},
           Options {.scaling = Scaling::max},
           Options {.pivoting = Pivoting::threshold},
           Options {.refine_max_iter = 2},
       })
  {
    auto sym = analyze(Backend::builtin, y.pattern, opts);
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(y.values));
    // Y is symmetric with a diagonal of the largest moduli: no fill
    // beyond the network graph's elimination fill, no growth
    CHECK(lu.stats().last_growth <= 2.0);
    auto x = current;
    REQUIRE(lu.solve(y.values, x));
    CHECK(rel_diff<Complex>(x, v) <= 1e-12);
    CHECK(backward_error(y.pattern, y.values, x, current).value_or(1.0)
          <= k_c * k_eps);
    const auto kappa = lu.condest(y.values);
    REQUIRE(kappa);
    CHECK(kappa.value_or(0.0) > 1.0);
    CHECK(kappa.value_or(0.0) <= dense_kappa1(y).value_or(0.0) * 1.0000001);
  }
}

TEST_CASE("complex Ybus: Yᵀ = Y gives solve_transpose = solve; Yᴴ = conj(Y)")
// NOLINT
{
  const auto y = ybus(ieee14());
  auto sym = analyze(Backend::builtin, y.pattern, {});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  REQUIRE(lu.factor(y.values));
  std::vector<Complex> b(ux(y.n));
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = std::polar(1.0 + (0.1 * static_cast<double>(i)),
                      0.3 * static_cast<double>(i));
  }
  const auto x = solve_op(lu, y, SolveOp::none, b);
  const auto xt = solve_op(lu, y, SolveOp::transpose, b);
  const auto xh = solve_op(lu, y, SolveOp::conjugate_transpose, b);
  CHECK(rel_diff<Complex>(xt, x) <= 100.0 * k_eps * 1e3);
  // Yᴴ x = b ⇔ conj(Y) x = b ⇔ Y conj(x) = conj(b)
  std::vector<Complex> bc(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    bc[i] = std::conj(b[i]);
  }
  auto xc = solve_op(lu, y, SolveOp::none, bc);
  for (auto& e : xc) {
    e = std::conj(e);
  }
  CHECK(rel_diff<Complex>(xh, xc) <= 1e-12);
  // and it is not the plain solve (Y is not Hermitian)
  CHECK(rel_diff<Complex>(xh, x) > 1e-3);
}

TEST_CASE(
    "complex Ybus: shunts and phase-shifting transformers make Y "
    "non-symmetric; Aᵀ and Aᴴ against the dense reference")  // NOLINT
{
  auto net = ieee14();
  // phase shifters on the three transformers (4-7, 4-9, 5-6), shunt
  // reactors / capacitors and a shunt conductance (load) at a few buses
  for (auto& br : net.branches) {
    if (br.tap != 0.0) {
      br.shift_deg = br.from == 4 ? -5.0 : 8.0;
    }
  }
  net.shunt[2] += Complex {0.0, -0.3};  // reactor
  net.shunt[13] += Complex {0.05, 0.12};  // RC load + capacitor
  const auto y = ybus(net);
  CHECK_FALSE(is_symmetric(y));
  CHECK_FALSE(is_hermitian(y));
  // the transformers' off-diagonals differ by the phase factor e^{2jθ}
  const Complex y47 = y.at(3, 6);
  const Complex y74 = y.at(6, 3);
  CHECK(std::abs((y47 / y74)
                 - std::polar(1.0, 2.0 * -5.0 * std::numbers::pi / 180.0))
        < 1e-12);
  const auto kappa = dense_kappa1(y).value_or(1.0);
  for (const auto& opts :
       {
           Options {},
           Options {.pivoting = Pivoting::threshold, .ordering = Ordering::btf},
           Options {.refine_max_iter = 2, .scaling = Scaling::max},
       })
  {
    auto sym = analyze(Backend::builtin, y.pattern, opts);
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(y.values));
    std::vector<Complex> b(ux(y.n));
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = {std::cos(static_cast<double>(i)),
              std::sin(2.0 * static_cast<double>(i))};
    }
    for (const auto op :
         {SolveOp::none, SolveOp::transpose, SolveOp::conjugate_transpose})
    {
      CAPTURE(static_cast<int>(op));
      const auto x = solve_op(lu, y, op, b);
      auto ref = b;
      REQUIRE(dense_solve(y, op, ref));
      CHECK(rel_diff<Complex>(x, ref) <= k_c * k_eps * kappa);
      CHECK(backward_error(y.pattern, y.values, x, b, op).value_or(1.0)
            <= k_c * k_eps);
    }
    // Aᵀ ≠ A now: the transpose solve differs from the plain one
    const auto x = solve_op(lu, y, SolveOp::none, b);
    const auto xt = solve_op(lu, y, SolveOp::transpose, b);
    CHECK(rel_diff<Complex>(xt, x) > 1e-6);
  }
}

TEST_CASE("complex Ybus: an islanded bus without shunt is singular")
// NOLINT
{
  // a 3-bus network with no charging and no shunt: Y e = 0 (Laplacian)
  Network net;
  net.buses = 3;
  net.branches = {line(1, 2, 0.01, 0.1, 0, 0), line(2, 3, 0.02, 0.2, 0, 0)};
  net.shunt.assign(3, Complex {});
  const auto y = ybus(net);
  auto sym = analyze(Backend::builtin, y.pattern, {});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  const auto ok = lu.factor(y.values);
  REQUIRE_FALSE(ok);
  // the last pivot is a cancellation to roundoff: tiny, or exactly 0
  CHECK((ok.error().status == Status::tiny_pivot
         || ok.error().status == Status::singular));
  CHECK(ok.error().col.value_of() == 2);
  // a shunt to ground at one bus (a generator's admittance) fixes it
  net.shunt[0] = {0.0, -5.0};
  const auto y2 = ybus(net);
  ComplexNumeric lu2(*sym);
  REQUIRE(lu2.factor(y2.values));
}

namespace
{

/// The k x k grid network of feat/recovered-lu-work's real 2n tests:
/// branches 1 / (r + j x), x = 0.05 + 0.01 (e mod 9), r = rx · x, a
/// shunt j 0.02 at every bus, a generator admittance rx − j 10 at bus 0.
Network grid_network(int k, double rx)
{
  Network net;
  net.buses = k * k;
  int e = 0;
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < k; ++c) {
      const int i = (r * k) + c;
      for (const int nb : {c + 1 < k ? i + 1 : -1, r + 1 < k ? i + k : -1}) {
        if (nb >= 0) {
          const double x = 0.05 + (0.01 * static_cast<double>(e++ % 9));
          net.branches.push_back(line(i + 1, nb + 1, rx * x, x, 0, 0));
        }
      }
    }
  }
  net.shunt.assign(static_cast<std::size_t>(k) * static_cast<std::size_t>(k),
                   Complex {0.0, 0.02});
  net.shunt[0] += Complex {rx, -10.0};
  return net;
}

}  // namespace

TEST_CASE(
    "complex LU: a lossless grid (R/X = 0) factors on the static order, "
    "its real 2n form does not")  // NOLINT
{
  for (const double rx : {0.0, 0.3}) {
    CAPTURE(rx);
    const auto y = ybus(grid_network(10, rx));
    if (rx == 0.0) {
      // purely imaginary: every real part of the 2n form's diagonal is 0
      for (const auto& v : y.values) {
        CHECK(v.real() == 0.0);
      }
    }
    std::vector<Complex> b(ux(y.n));
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = {std::cos(static_cast<double>(i)), 1.0};
    }
    // native complex, static (natural) order: pivots a_kk = j b_kk
    auto sym = analyze(Backend::builtin, y.pattern, {});
    REQUIRE(sym);
    ComplexNumeric lu(*sym);
    REQUIRE(lu.factor(y.values));
    CHECK(lu.stats().last_perturbations == 0);
    CHECK(lu.stats().last_threshold_fallback == false);
    for (const SolveOp op :
         {SolveOp::none, SolveOp::transpose, SolveOp::conjugate_transpose})
    {
      auto x = b;
      REQUIRE(lu.solve(op, x));
      CHECK(backward_error(y.pattern, y.values, x, b, op).value_or(1.0)
            <= k_c * k_eps);
    }
    // the real 2n form on the same (static) order: a zero diagonal at
    // R/X = 0 (refused), a solvable one with losses
    const auto y2 = real2n(y);
    auto sym2 = analyze(Backend::builtin, y2.pattern, {});
    REQUIRE(sym2);
    Numeric lu2(*sym2);
    const auto st = lu2.factor(y2.values);
    if (rx == 0.0) {
      CHECK_FALSE(st);
    } else {
      CHECK(st);
    }
    // 2x2 block pivots on the (re, im) pairs: the complex pivot exactly
    Options blocks;
    for (Index k = 0; k < y.n; ++k) {
      blocks.block_pivot_starts.push_back(2 * k);
    }
    auto sym3 = analyze(Backend::builtin, y2.pattern, blocks);
    REQUIRE(sym3);
    Numeric lu3(*sym3);
    REQUIRE(lu3.factor(y2.values));
    auto x2 = to_real2n(b);
    REQUIRE(lu3.solve(x2));
    const auto x = from_real2n(x2);
    CHECK(backward_error(y.pattern, y.values, x, b).value_or(1.0)
          <= k_c * k_eps);
  }
}

}  // namespace sparse_lu_complex_ybus_test
