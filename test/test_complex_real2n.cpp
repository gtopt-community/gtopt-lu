// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_complex_real2n.cpp
 * @brief     `ComplexReal2nLu`: complex systems as their real 2n form,
 *            with the diagonal-phase row rotation
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: an admittance matrix of a lossless network fails the
 * static order without the rotation and solves with it (and with 2x2
 * block pivots either way); every pivot mode solves A x = b and
 * A^H x = b of lossy networks to a backward error of 1e-14; threshold pivoting
 * handles a zero complex diagonal; the rotations have unit modulus and the
 * positions are a permutation; buffers are reused; misuse is refused.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/complex_real2n.hpp>
#include <gtlu/sparse_lu.hpp>

namespace complex_real2n_test
{
using namespace gtlu;
using Complex = std::complex<double>;

namespace
{

struct CCsc
{
  Pattern pattern {};
  std::vector<Complex> values {};
};

/// CSC from (row, col, value) triplets, duplicates summed
CCsc from_triplets(Index n, std::vector<std::tuple<Index, Index, Complex>> t)
{
  std::ranges::sort(t,
                    [](const auto& a, const auto& b)
                    {
                      return std::pair {std::get<1>(a), std::get<0>(a)}
                      < std::pair {std::get<1>(b), std::get<0>(b)};
                    });
  CCsc m;
  m.pattern.n = n;
  m.pattern.col_ptr.assign(n + 1, 0);
  Index last_r = -1;
  Index last_c = -1;
  for (const auto& [r, c, v] : t) {
    if (r == last_r && c == last_c) {
      m.values.back() += v;
      continue;
    }
    m.pattern.row_idx.push_back(r);
    m.values.push_back(v);
    ++m.pattern.col_ptr[c + 1];
    last_r = r;
    last_c = c;
  }
  for (Index j = 0; j < n; ++j) {
    m.pattern.col_ptr[j + 1] += m.pattern.col_ptr[j];
  }
  return m;
}

/// The admittance matrix of a k x k grid network: series branches
/// 1 / (r + j x) with x varying per branch, r = rx · x, and a shunt to
/// earth at every node (and a stiff one at node 0)
CCsc grid_network(Index k, double rx)
{
  std::vector<std::tuple<Index, Index, Complex>> t;
  const auto branch = [&t](Index a, Index b, double x, double r)
  {
    const Complex y = 1.0 / Complex {r, x};
    t.emplace_back(a, a, y);
    t.emplace_back(b, b, y);
    t.emplace_back(a, b, -y);
    t.emplace_back(b, a, -y);
  };
  int e = 0;
  for (Index r = 0; r < k; ++r) {
    for (Index c = 0; c < k; ++c) {
      const Index i = (r * k) + c;
      // a small capacitive shunt everywhere (lossless: imaginary)
      t.emplace_back(i, i, Complex {0.0, 0.02});
      for (const Index nb : {c + 1 < k ? i + 1 : -1, r + 1 < k ? i + k : -1}) {
        if (nb >= 0) {
          const double x = 0.05 + (0.01 * static_cast<double>(e++ % 9));
          branch(i, nb, x, rx * x);
        }
      }
    }
  }
  t.emplace_back(0, 0, Complex {rx, -10.0});  // a generator's admittance
  return from_triplets(k * k, std::move(t));
}

std::vector<Complex> multiply(const CCsc& a,
                              std::span<const Complex> x,
                              bool conj_transpose)
{
  const auto& p = a.pattern;
  std::vector<Complex> y(static_cast<std::size_t>(p.n));
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const auto i = static_cast<std::size_t>(p.row_idx[q]);
      const auto uj = static_cast<std::size_t>(j);
      const Complex v = a.values[static_cast<std::size_t>(q)];
      if (conj_transpose) {
        y[uj] += std::conj(v) * x[i];
      } else {
        y[i] += v * x[uj];
      }
    }
  }
  return y;
}

/// normwise backward error ||A x - b||∞ / (||A||∞ ||x||∞ + ||b||∞)
double rel_residual(const CCsc& a,
                    std::span<const Complex> x,
                    std::span<const Complex> b,
                    bool conj_transpose)
{
  const auto ax = multiply(a, x, conj_transpose);
  // ||A||∞ (of A^H: the 1-norm of A, the larger of the two is enough)
  std::vector<double> rows(b.size(), 0.0);
  std::vector<double> cols(b.size(), 0.0);
  const auto& p = a.pattern;
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const double v = std::abs(a.values[static_cast<std::size_t>(q)]);
      rows[static_cast<std::size_t>(p.row_idx[q])] += v;
      cols[static_cast<std::size_t>(j)] += v;
    }
  }
  const double anorm = std::max(std::ranges::max(rows), std::ranges::max(cols));
  double num = 0.0;
  double xn = 0.0;
  double bn = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    num = std::max(num, std::abs(ax[i] - b[i]));
    xn = std::max(xn, std::abs(x[i]));
    bn = std::max(bn, std::abs(b[i]));
  }
  return num / ((anorm * xn) + bn);
}

std::vector<Complex> rhs_of(std::size_t n)
{
  std::vector<Complex> b(n);
  for (std::size_t i = 0; i < n; ++i) {
    b[i] = Complex {1.0 + static_cast<double>(i % 3),
                    -0.5 * static_cast<double>(i % 4)};
  }
  return b;
}

}  // namespace

TEST_CASE("real2n: a lossless network needs the row rotation")  // NOLINT
{
  const auto y = grid_network(6, 0.0);
  const auto b = rhs_of(36);

  ComplexReal2nLu plain;
  REQUIRE(plain.analyze(y.pattern, {.rotate_rows = false}).has_value());
  const auto f = plain.factor(y.values);
  REQUIRE_FALSE(f.has_value());
  CHECK((f.error().status == Status::tiny_pivot
         || f.error().status == Status::singular));

  ComplexReal2nLu turned;
  REQUIRE(turned.analyze(y.pattern).has_value());
  REQUIRE(turned.factor(y.values).has_value());
  auto x = b;
  REQUIRE(turned.solve(x).has_value());
  CHECK(rel_residual(y, x, b, false) < 1e-14);
  for (const auto t : turned.row_rotations()) {
    CHECK(std::abs(t) == doctest::Approx(1.0).epsilon(1e-15));
  }

  // 2x2 block pivots take the complex pivot whole: no rotation needed
  ComplexReal2nLu block;
  REQUIRE(block
              .analyze(y.pattern,
                       {.rotate_rows = false, .pivot = Real2nPivot::block_2x2})
              .has_value());
  REQUIRE(block.factor(y.values).has_value());
  auto xb = b;
  REQUIRE(block.solve(xb).has_value());
  CHECK(rel_residual(y, xb, b, false) < 1e-14);
}

TEST_CASE("real2n: every pivot mode solves A and A^H")  // NOLINT
{
  for (const double rx : {0.05, 0.3, 2.0}) {
    const auto y = grid_network(7, rx);
    const auto b = rhs_of(49);
    for (const auto pivot : {Real2nPivot::static_order,
                             Real2nPivot::block_2x2,
                             Real2nPivot::threshold})
    {
      for (const bool rotate : {true, false}) {
        if (pivot == Real2nPivot::static_order && !rotate) {
          continue;  // the plain static order is the case above
        }
        CAPTURE(rx);
        CAPTURE(static_cast<int>(pivot));
        CAPTURE(rotate);
        ComplexReal2nLu lu;
        REQUIRE(lu.analyze(y.pattern, {.rotate_rows = rotate, .pivot = pivot})
                    .has_value());
        REQUIRE(lu.factor(y.values).has_value());
        auto x = b;
        REQUIRE(lu.solve(x).has_value());
        CHECK(rel_residual(y, x, b, false) < 1e-14);
        auto xh = b;
        REQUIRE(lu.solve_conjugate_transpose(xh).has_value());
        CHECK(rel_residual(y, xh, b, true) < 1e-14);
      }
    }
  }
}

TEST_CASE("real2n: block pivots use the amd node order")  // NOLINT
{
  // the same elimination as the static order: the same fill
  const auto y = grid_network(12, 0.3);
  ComplexReal2nLu st;
  REQUIRE(st.analyze(y.pattern).has_value());
  REQUIRE(st.factor(y.values).has_value());
  ComplexReal2nLu bl;
  REQUIRE(bl.analyze(y.pattern, {.pivot = Real2nPivot::block_2x2}).has_value());
  REQUIRE(bl.factor(y.values).has_value());
  CHECK(std::ranges::equal(bl.positions(), st.positions()));
  const auto fill = [](ComplexReal2nLu& lu)
  {
    const auto& num = lu.numeric();
    return num ? num->fill_nnz() : std::size_t {0};
  };
  CHECK(fill(st) > 0);
  CHECK(fill(bl) == fill(st));
}

TEST_CASE("real2n: threshold pivoting with a zero complex diagonal")  // NOLINT
{
  // [[0, 1+i, 0], [2-i, 0, 1], [0, 1, 3i]]: no usable diagonal
  const auto a = from_triplets(3,
                               {
                                   {0, 1, Complex {1.0, 1.0}},
                                   {1, 0, Complex {2.0, -1.0}},
                                   {1, 2, Complex {1.0, 0.0}},
                                   {2, 1, Complex {1.0, 0.0}},
                                   {2, 2, Complex {0.0, 3.0}},
                               });
  const auto b = rhs_of(3);
  ComplexReal2nLu lu;
  REQUIRE(lu.analyze(a.pattern, {.pivot = Real2nPivot::threshold}).has_value());
  REQUIRE(lu.factor(a.values).has_value());
  auto x = b;
  REQUIRE(lu.solve(x).has_value());
  CHECK(rel_residual(a, x, b, false) < 1e-14);
  auto xh = b;
  REQUIRE(lu.solve_conjugate_transpose(xh).has_value());
  CHECK(rel_residual(a, xh, b, true) < 1e-14);
}

TEST_CASE("real2n: positions, refactor, misuse")  // NOLINT
{
  auto y = grid_network(5, 0.2);
  ComplexReal2nLu lu;
  std::vector<Complex> b = rhs_of(25);
  CHECK_FALSE(lu.factor(y.values));
  CHECK_FALSE(lu.solve(b));
  CHECK_FALSE(lu.solve_conjugate_transpose(b));

  REQUIRE(lu.analyze(y.pattern).has_value());
  auto pos = std::vector<Index>(lu.positions().begin(), lu.positions().end());
  std::ranges::sort(pos);
  for (Index k = 0; k < 25; ++k) {
    CHECK(pos[static_cast<std::size_t>(k)] == k);
  }
  REQUIRE(lu.factor(y.values).has_value());
  const auto* t0 = lu.row_rotations().data();
  for (int round = 0; round < 3; ++round) {
    for (auto& v : y.values) {
      v *= Complex {1.1, 0.05};
    }
    REQUIRE(lu.factor(y.values).has_value());
    auto x = b;
    REQUIRE(lu.solve(x).has_value());
    CHECK(rel_residual(y, x, b, false) < 1e-14);
  }
  CHECK(lu.row_rotations().data() == t0);
  REQUIRE(lu.numeric().has_value());

  std::vector<Complex> short_v(y.values.size() - 1);
  CHECK_FALSE(lu.factor(short_v));
  std::vector<Complex> short_b(24);
  CHECK_FALSE(lu.solve(short_b));
  CHECK_FALSE(lu.solve_conjugate_transpose(short_b));

  Pattern broken = y.pattern;
  broken.row_idx[0] = 99;
  ComplexReal2nLu bad;
  const auto r = bad.analyze(broken);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::invalid);
}

}  // namespace complex_real2n_test
