// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_roundoff_floor.cpp
 * @brief     The roundoff floor of the builtin pivot tests
 *
 * Invariants: a pivot that is roundoff left by cancellation
 * (|d| <= 1e3 · eps · magnitude) fails, as `tiny_pivot`, at the column
 * where it appears, whatever `pivot_tolerance` (0 included) and
 * `pivot_mode` are, under static and threshold pivoting.  The floor is
 * relative to the magnitude its test reads: a matrix scaled by 1e-30
 * still factors with tolerance 0, and a small but real pivot (1e-10 of
 * its row) still passes.  The default tolerance (1e-12) is above the
 * floor, so default factors are unchanged.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

using namespace gtlu;
namespace sparse_lu_roundoff_floor_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Mat
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// CSC of a dense row-major matrix, the diagonal always stored.
Mat from_dense(Index n, const std::vector<double>& a)
{
  Mat m;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const double v = a[(ux(r) * ux(n)) + ux(c)];
      if (v != 0.0 || r == c) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

/// `copies` diagonal copies of [[1, 0, 0.1], [0, 1, 0.3], [1, 1, 0.4]].
/// Column 2 of a copy is 0.1 · col 0 + 0.3 · col 1, but the elimination
/// leaves (0.4 - 0.1) - 0.3 = 5.6e-17 at its pivot, not 0: a
/// numerically zero column.
Mat dependent_blocks(Index copies)
{
  // CSC of one copy: column c holds (row, value) pairs
  const std::array<std::vector<std::pair<Index, double>>, 3> col {{
      {{0, 1.0}, {2, 1.0}},
      {{1, 1.0}, {2, 1.0}},
      {{0, 0.1}, {1, 0.3}, {2, 0.4}},
  }};
  Mat m;
  m.pattern.n = 3 * copies;
  m.pattern.col_ptr.push_back(0);
  for (Index b = 0; b < copies; ++b) {
    for (const auto& c : col) {
      for (const auto& [r, v] : c) {
        m.pattern.row_idx.push_back((3 * b) + r);
        m.values.push_back(v);
      }
      m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
    }
  }
  return m;
}

Options opts_of(Pivoting pv, PivotMode mode, double tol)
{
  Options o;
  o.pivoting = pv;
  o.ordering = Ordering::natural;
  o.pivot_mode = mode;
  o.pivot_tolerance = tol;
  return o;
}

}  // namespace

TEST_CASE("roundoff floor: the constant is 1e3 eps")  // NOLINT
{
  CHECK(detail::k_pivot_roundoff
        == doctest::Approx(1e3 * std::numeric_limits<double>::epsilon()));
  // the default tolerance is above it: default factors are unchanged
  CHECK(Options {}.pivot_tolerance > detail::k_pivot_roundoff);
}

TEST_CASE(  // NOLINT
    "roundoff floor: a numerically zero column fails where it appears")
{
  // 1000 copies: the first copy's column 2 must stop the factor; before
  // the floor, tolerance 0 accepted the roundoff pivot of every copy
  const auto m = dependent_blocks(1000);
  for (const auto pv : {Pivoting::static_order, Pivoting::threshold}) {
    for (const auto mode : {PivotMode::relative, PivotMode::absolute}) {
      for (const double tol : {0.0, 1e-300, 1e-16}) {
        CAPTURE(static_cast<int>(pv));
        CAPTURE(static_cast<int>(mode));
        CAPTURE(tol);
        auto sym = analyze(Backend::builtin, m.pattern, opts_of(pv, mode, tol));
        REQUIRE(sym.has_value());
        Numeric num(*sym);
        const auto r = num.factor(m.values);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().status == Status::tiny_pivot);
        CHECK(r.error().col == LuCol {2});
      }
    }
  }
}

TEST_CASE("roundoff floor: it is relative to the magnitude")  // NOLINT
{
  SUBCASE("a healthy matrix scaled by 1e-30 factors with tolerance 0")
  {
    // [[2, 1, 0], [1, 3, 1], [0, 1, 4]] · 1e-30: pivots of order 1e-30,
    // all far above 1e3 eps of their own rows
    auto m = from_dense(3, {2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0});
    for (auto& v : m.values) {
      v *= 1e-30;
    }
    for (const auto pv : {Pivoting::static_order, Pivoting::threshold}) {
      for (const auto mode : {PivotMode::relative, PivotMode::absolute}) {
        CAPTURE(static_cast<int>(pv));
        CAPTURE(static_cast<int>(mode));
        auto sym = analyze(Backend::builtin, m.pattern, opts_of(pv, mode, 0.0));
        REQUIRE(sym.has_value());
        Numeric num(*sym);
        REQUIRE(num.factor(m.values).has_value());
        std::vector<double> x {3e-30, 5e-30, 5e-30};  // A · [1, 1, 1]
        REQUIRE(num.solve(m.values, x).has_value());
        for (const double xi : x) {
          CHECK(xi == doctest::Approx(1.0));
        }
      }
    }
  }
  SUBCASE("threshold_row_test: the floor reads the pivot's row")
  {
    // diag(1, 1e-20) · [[2, 1], [1, 3]]: the second pivot is 2.5e-20, far
    // below 1e3 eps of its column (~1) but 0.8 of its own row.  The row
    // test is row-scale invariant, so its floor is too; the column test
    // keeps the column floor.
    const auto m = from_dense(2, {2.0, 1.0, 1e-20, 3e-20});
    auto o = opts_of(Pivoting::threshold, PivotMode::relative, 0.0);
    o.threshold_row_test = true;
    auto sym = analyze(Backend::builtin, m.pattern, o);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    std::vector<double> x {3.0, 4e-20};  // A · [1, 1]
    REQUIRE(num.solve(m.values, x).has_value());
    for (const double xi : x) {
      CHECK(xi == doctest::Approx(1.0));
    }
    o.threshold_row_test = false;
    auto sym_col = analyze(Backend::builtin, m.pattern, o);
    REQUIRE(sym_col.has_value());
    Numeric num_col(*sym_col);
    const auto r = num_col.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::tiny_pivot);
    // a numerically dependent column still fails under the row test
    const auto dep = dependent_blocks(10);
    o.threshold_row_test = true;
    auto sym_dep = analyze(Backend::builtin, dep.pattern, o);
    REQUIRE(sym_dep.has_value());
    Numeric num_dep(*sym_dep);
    const auto rd = num_dep.factor(dep.values);
    REQUIRE_FALSE(rd.has_value());
    CHECK(rd.error().status == Status::tiny_pivot);
  }
  SUBCASE("a small real pivot passes, a roundoff one fails")
  {
    // [[1, 1], [1, 1 + delta]]: the second pivot is delta (exact in
    // binary for these deltas), against a row magnitude of about 1
    for (const double delta : {1e-10, 0x1p-40}) {
      CAPTURE(delta);
      const auto m = from_dense(2, {1.0, 1.0, 1.0, 1.0 + delta});
      auto sym =
          analyze(Backend::builtin,
                  m.pattern,
                  opts_of(Pivoting::static_order, PivotMode::relative, 0.0));
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      CHECK(num.factor(m.values).has_value());
    }
    // 2^-50 = 8.9e-16 < 2.2e-13: noise, even with tolerance 0
    const auto m = from_dense(2, {1.0, 1.0, 1.0, 1.0 + 0x1p-50});
    for (const auto pv : {Pivoting::static_order, Pivoting::threshold}) {
      CAPTURE(static_cast<int>(pv));
      auto sym = analyze(
          Backend::builtin, m.pattern, opts_of(pv, PivotMode::relative, 0.0));
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      const auto r = num.factor(m.values);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::tiny_pivot);
    }
  }
  SUBCASE("an exact zero is still singular")
  {
    const auto m = from_dense(2, {1.0, 1.0, 1.0, 1.0});
    auto sym =
        analyze(Backend::builtin,
                m.pattern,
                opts_of(Pivoting::static_order, PivotMode::relative, 0.0));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(m.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
  }
}

}  // namespace sparse_lu_roundoff_floor_test
