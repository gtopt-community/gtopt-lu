// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_ldlt_roundoff.cpp
 * @brief     The roundoff floor of the L L^T / L D L^T pivot tests, and
 *            the regularisation of symmetric pivoting
 *
 * Invariants: a pivot that is cancellation noise (|d| <= 1e3·eps times
 * the largest partial sum it went through; a 2x2 block: |det| <=
 * 1e3·eps·max(|a c|, b²)) is never taken as a pivot, whatever
 * `pivot_tolerance` (0 included), under static pivots, Bunch–Kaufman and
 * rook.  It fails, is counted as n0 (`allow_zero_pivots`), or is
 * regularised to ±delta·max|A| (`regularization`, now also with
 * symmetric pivoting, reported in `last_regularized`).  A small real
 * pivot (1e-10 of its row) still passes at tolerance 0.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_chol.hpp>
#include <gtlu/sparse_lu.hpp>

#include "chol_test_support.hpp"

namespace gtlu::chol_test
{

namespace
{

/// B B^T, B = [[1, 0], [0, 1], [0.1, 0.3]]: rank 2, so the third pivot
/// is a_33 − 0.1² − 0.3², roundoff (or exactly 0), never a pivot.
SymMat rank_deficient()
{
  return sym_from_dense(3,
                        {
                            1.0,
                            0.0,
                            0.1,
                            0.0,
                            1.0,
                            0.3,
                            0.1,
                            0.3,
                            0.1,
                        });
}

bool is_zero_pivot_status(Status st)
{
  return st == Status::tiny_pivot || st == Status::singular
      || st == Status::not_positive_definite;
}

chol::Options ldlt_with(chol::SymmetricPivoting pv)
{
  chol::Options o;
  o.factorization = chol::Factorization::ldlt;
  o.ordering = chol::Ordering::natural;
  o.pivot_tolerance = 0.0;
  o.pivoting = pv;
  return o;
}

constexpr std::array k_pivotings {
    chol::SymmetricPivoting::none,
    chol::SymmetricPivoting::bunch_kaufman,
    chol::SymmetricPivoting::rook,
};

}  // namespace

TEST_CASE("chol roundoff floor: a rank-deficient matrix fails")  // NOLINT
{
  const auto m = rank_deficient();
  SUBCASE("llt, tolerance 0")
  {
    chol::Options o;
    o.ordering = chol::Ordering::natural;
    auto s = chol::analyze(m.p, o);
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    const auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::not_positive_definite);
  }
  for (const auto pv : k_pivotings) {
    CAPTURE(chol::pivoting_name(pv));
    auto s = chol::analyze(m.p, ldlt_with(pv));
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    const auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(is_zero_pivot_status(r.error().status));
  }
}

TEST_CASE(  // NOLINT
    "chol roundoff floor: n0 with allow_zero_pivots, delta with a "
    "regularisation")
{
  const auto m = rank_deficient();
  for (const auto pv :
       {chol::SymmetricPivoting::bunch_kaufman, chol::SymmetricPivoting::rook})
  {
    CAPTURE(chol::pivoting_name(pv));
    SUBCASE("allow_zero_pivots: inertia (2, 0, 1)")
    {
      auto o = ldlt_with(pv);
      o.allow_zero_pivots = true;
      auto s = chol::analyze(m.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      CHECK(num.stats().last_positive == 2);
      CHECK(num.stats().last_negative == 0);
      CHECK(num.stats().last_zero == 1);
    }
    SUBCASE("dynamic regularisation: one pivot moved to +delta")
    {
      auto o = ldlt_with(pv);
      o.regularization = chol::Regularization::dynamic;
      o.delta = 1e-10;
      o.refine_max_iter = 4;
      auto s = chol::analyze(m.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      CHECK(num.stats().last_regularized == 1);
      CHECK(num.stats().last_delta == doctest::Approx(1e-10));
      CHECK(num.stats().last_positive == 3);
      CHECK(num.stats().last_zero == 0);
      // a consistent right-hand side (A [1, 2, 0]) is solved to its
      // residual: the refinement works against the true A
      const std::vector<double> xt {1.0, 2.0, 0.0};
      auto b = sym_mul(m, xt);
      const auto b0 = b;
      REQUIRE(num.solve(m.v, b).has_value());
      const auto ax = sym_mul(m, b);
      for (std::size_t i = 0; i < 3; ++i) {
        CHECK(ax[i] == doctest::Approx(b0[i]).epsilon(1e-9));
      }
    }
  }
}

TEST_CASE(  // NOLINT
    "chol roundoff floor: a numerically singular 2x2 block")
{
  // [[1e-3, 1], [1, 1e3]]: Bunch–Kaufman / rook take the 2x2 block, its
  // determinant 1e-3 · 1e3 − 1 is 0; a third, healthy node
  const auto m = sym_from_dense(3,
                                {
                                    1e-3,
                                    1.0,
                                    0.0,
                                    1.0,
                                    1e3,
                                    0.0,
                                    0.0,
                                    0.0,
                                    2.0,
                                });
  for (const auto pv :
       {chol::SymmetricPivoting::bunch_kaufman, chol::SymmetricPivoting::rook})
  {
    CAPTURE(chol::pivoting_name(pv));
    {
      auto s = chol::analyze(m.p, ldlt_with(pv));
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      const auto r = num.factor(m.v);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::singular);
    }
    {
      auto o = ldlt_with(pv);
      o.allow_zero_pivots = true;
      auto s = chol::analyze(m.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      CHECK(num.stats().last_zero == 1);
      CHECK(num.stats().last_positive == 2);
    }
    {
      auto o = ldlt_with(pv);
      o.regularization = chol::Regularization::dynamic;
      o.refine_max_iter = 4;
      auto s = chol::analyze(m.p, o);
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      REQUIRE(num.factor(m.v).has_value());
      CHECK(num.stats().last_regularized == 1);
      CHECK(num.stats().last_zero == 0);
    }
  }
}

TEST_CASE("chol roundoff floor: small real pivots pass")  // NOLINT
{
  // [[1, 1], [1, 1 + delta]]: the second pivot is delta, exactly
  for (const auto pv : k_pivotings) {
    CAPTURE(chol::pivoting_name(pv));
    for (const double delta : {1e-10, 0x1p-40}) {
      CAPTURE(delta);
      const auto m = sym_from_dense(2, {1.0, 1.0, 1.0, 1.0 + delta});
      auto s = chol::analyze(m.p, ldlt_with(pv));
      REQUIRE(s.has_value());
      chol::Numeric num(*s);
      CHECK(num.factor(m.v).has_value());
    }
    // 2^-50 = 8.9e-16 of its partial sums: noise, even at tolerance 0
    const auto m = sym_from_dense(2, {1.0, 1.0, 1.0, 1.0 + 0x1p-50});
    auto s = chol::analyze(m.p, ldlt_with(pv));
    REQUIRE(s.has_value());
    chol::Numeric num(*s);
    const auto r = num.factor(m.v);
    REQUIRE_FALSE(r.has_value());
    CHECK(is_zero_pivot_status(r.error().status));
  }
  // a matrix scaled by 1e-30 factors: the floor is relative
  auto m = sym_from_dense(2, {2.0, 1.0, 1.0, 3.0});
  for (auto& v : m.v) {
    v *= 1e-30;
  }
  chol::Options o;
  o.pivot_tolerance = 0.0;
  auto s = chol::analyze(m.p, o);
  REQUIRE(s.has_value());
  chol::Numeric num(*s);
  CHECK(num.factor(m.v).has_value());
}

}  // namespace gtlu::chol_test

namespace gtlu::chol_test
{

TEST_CASE("chol KKT route: quasi-definite L D L^T")  // NOLINT
{
  // [H A^T; A 0], H = diag(2, 1e-18, 3) (a primal variable at its bound
  // near the optimum), A = [1 1 1]: inertia (3, 1, 0), the second pivot
  // numerically zero
  const auto m = sym_from_dense(4,
                                {
                                    2.0,
                                    0.0,
                                    0.0,
                                    1.0,
                                    0.0,
                                    1e-18,
                                    0.0,
                                    1.0,
                                    0.0,
                                    0.0,
                                    3.0,
                                    1.0,
                                    1.0,
                                    1.0,
                                    1.0,
                                    0.0,
                                });
  const std::vector<std::int8_t> expect {1, 1, 1, -1};
  CHECK(chol::kkt_pivot_signs(4, 3, 1) == expect);
  CHECK(chol::kkt_pivot_signs_from_diagonal(m.p, m.v) == expect);
  CHECK(chol::kkt_pivot_signs(4, 5, 1).empty());
  CHECK(chol::kkt_pivot_signs(4, 3, 0).empty());
  CHECK(chol::kkt_pivot_signs_from_diagonal(m.p, {}).empty());

  const auto o = chol::kkt_options(expect);
  CHECK(o.factorization == chol::Factorization::ldlt);
  auto s = chol::analyze(m.p, o);
  REQUIRE(s.has_value());
  chol::Numeric num(*s);
  REQUIRE(num.factor(m.v).has_value());
  CHECK(num.stats().last_regularized == 1);
  CHECK(num.stats().last_positive == 3);
  CHECK(num.stats().last_negative == 1);
  CHECK(num.stats().last_zero == 0);
  // refinement against the true K recovers the solution
  const std::vector<double> xt {1.0, -2.0, 0.5, 3.0};
  auto x = sym_mul(m, xt);
  const auto b = x;
  REQUIRE(num.solve(m.v, x).has_value());
  const auto be = chol::backward_error(m.p, chol::Triangle::lower, m.v, x, b);
  CHECK(be.value_or(1.0) < 1e-14);
}

}  // namespace gtlu::chol_test
