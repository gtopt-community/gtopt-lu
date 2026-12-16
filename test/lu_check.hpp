// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lu_check.hpp
 * @brief     Test helpers of the structured-family tests: an LU solve
 *            with its backward / forward error, and tidy-clean optional
 *            access
 */

#pragma once

#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "support/gallery.hpp"
#include "support/perturb.hpp"

namespace gtlu_test
{

using gtlu::analyze;
using gtlu::Backend;
using gtlu::backward_error;
using gtlu::Numeric;
using gtlu::Options;
using gtlu::Status;
using gtlu_bench::assemble;
using gtlu_bench::make_gallery;
using gtlu_bench::Matrix;
using gtlu_bench::rel_diff1;

/// The value of `o`, REQUIREd present (tidy-clean: no unchecked access).
template<typename T>
[[nodiscard]] T must(std::optional<T> o)
{
  REQUIRE(o.has_value());
  return std::move(o).value_or(T {});
}

inline constexpr double k_floor = 1e3 * std::numeric_limits<double>::epsilon();

inline Matrix gal(const std::string& name, int n)
{
  auto m = make_gallery(name, n);
  REQUIRE(m.has_value());
  return m.value_or(Matrix {});
}

inline std::vector<double> vals(const Matrix& m)
{
  std::vector<double> v;
  assemble(m, m.entries, 1.0, v);
  return v;
}

struct Lu
{
  bool ok {false};
  Status status {Status::ok};
  double omega {1.0};
  double fwd {1.0};
  double condest {0.0};
  double growth {-1.0};
  std::vector<double> x {};  ///< the solution (when ok)
};

inline Lu lu_solve(const Matrix& m,
                   const std::vector<double>& b,
                   const std::vector<double>& x_ref,
                   Options o = {},
                   bool transpose = false)
{
  o.refine_max_iter = 3;
  Lu r;
  const auto v = vals(m);
  auto sym = analyze(Backend::builtin, m.pattern, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto f = num.factor(v);
  r.growth = num.stats().last_growth;
  if (!f) {
    r.status = f.error().status;
    return r;
  }
  r.condest = num.condest(v).value_or(0.0);
  auto x = b;
  if (!(transpose ? num.solve_transpose(v, x) : num.solve(v, x))) {
    return r;
  }
  r.ok = true;
  r.omega = backward_error(m.pattern, v, x, b, transpose).value_or(1.0);
  r.fwd = rel_diff1(x, x_ref);
  r.x = std::move(x);
  return r;
}

}  // namespace gtlu_test
