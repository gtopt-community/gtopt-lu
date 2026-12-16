// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_singular.cpp
 * @brief     The singular-input contract (README "Singular input"):
 *            structural singularity at analyze with the structural rank,
 *            numerical at factor with the column, with the perturbation a
 *            count and an inconsistent rhs refused; never a silent ok
 */

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "support/singular.hpp"

using namespace gtlu;
using namespace gtlu_bench;

namespace
{

/// The value of `o`, REQUIREd present (tidy-clean: no unchecked access).
template<typename T>
[[nodiscard]] T must(std::optional<T> o)
{
  REQUIRE(o.has_value());
  return std::move(o).value_or(T {});
}

[[nodiscard]] std::vector<Backend> built_backends()
{
  std::vector<Backend> out;
  for (const auto& b : available_backends()) {
    if (b.available) {
      out.push_back(b.backend);
    }
  }
  return out;
}

/// Kuhn's augmenting paths, written plainly: the reference matching size.
[[nodiscard]] int kuhn_rank(const Pattern& p)
{
  const auto n = static_cast<std::size_t>(p.n);
  std::vector<int> col_of_row(n, -1);
  int rank = 0;
  for (Index j0 = 0; j0 < p.n; ++j0) {
    std::vector<char> used(n, 0);
    const std::function<bool(Index)> try_col = [&](Index j) -> bool
    {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        const auto i = static_cast<std::size_t>(p.row_idx[q]);
        if (used[i] != 0) {
          continue;
        }
        used[i] = 1;
        if (col_of_row[i] < 0 || try_col(col_of_row[i])) {
          col_of_row[i] = static_cast<int>(j);
          return true;
        }
      }
      return false;
    };
    rank += try_col(j0) ? 1 : 0;
  }
  return rank;
}

/// A random n x n pattern, about d entries per column, sorted rows.
[[nodiscard]] Pattern random_pattern(int n, double d, std::mt19937_64& rng)
{
  std::bernoulli_distribution keep(std::min(1.0, d / n));
  Pattern p {.n = n, .col_ptr = {0}, .row_idx = {}};
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (keep(rng)) {
        p.row_idx.push_back(i);
      }
    }
    p.col_ptr.push_back(static_cast<Index>(p.row_idx.size()));
  }
  return p;
}

}  // namespace

TEST_CASE("structural_rank: random patterns against Kuhn's algorithm")
{
  // a fixed seed on purpose: the same patterns on every run
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937_64 rng(20261214);
  for (const int n : {1, 2, 5, 17, 60}) {
    for (const double d : {0.5, 1.0, 1.5, 3.0}) {
      for (int rep = 0; rep < 20; ++rep) {
        CAPTURE(n);
        CAPTURE(d);
        CAPTURE(rep);
        const auto p = random_pattern(n, d, rng);
        const auto sr = structural_rank(p);
        CHECK(sr.rank == kuhn_rank(p));
        CHECK(std::ssize(sr.unmatched_cols) == n - sr.rank);
        CHECK(std::ssize(sr.unmatched_rows) == n - sr.rank);
      }
    }
  }
  // long augmenting paths: an upper bidiagonal with the cheap rows
  // taken in the wrong order (column j: rows j - 1 and j, row 0 last)
  const int n = 200;
  Pattern chain {.n = n, .col_ptr = {0}, .row_idx = {}};
  for (int j = 0; j < n; ++j) {
    if (j > 0) {
      chain.row_idx.push_back(j - 1);
    }
    chain.row_idx.push_back(j);
    chain.col_ptr.push_back(static_cast<Index>(chain.row_idx.size()));
  }
  CHECK(structural_rank(chain).rank == n);
}

TEST_CASE("structural_rank: matching, unmatched rows and columns")
{
  // rows 0 and 1 only in column 0; column 2 empty
  const Pattern p {.n = 3, .col_ptr = {0, 2, 3, 3}, .row_idx = {0, 1, 2}};
  const auto sr = structural_rank(p);
  CHECK(sr.rank == 2);
  CHECK(sr.unmatched_cols == std::vector<Index> {2});
  CHECK(sr.unmatched_rows.size() == 1);
  // a permutation needs the augmenting paths: full rank
  const Pattern q {.n = 3, .col_ptr = {0, 2, 3, 4}, .row_idx = {0, 1, 0, 2}};
  CHECK(structural_rank(q).rank == 3);
  const Pattern e {.n = 0, .col_ptr = {0}, .row_idx = {}};
  CHECK(structural_rank(e).rank == 0);
}

TEST_CASE("singular: every generator is reported, never a silent ok")
{
  for (const auto& name : singular_generators()) {
    for (const int size : {8, 30}) {
      const auto m = must(make_singular(name, size, 3U));
      for (const auto be : built_backends()) {
        for (const bool pert : {false, true}) {
          if (pert && be != Backend::builtin) {
            continue;
          }
          for (const bool threshold : {false, true}) {
            // the perturbation is a static-order remedy (analyze refuses
            // it with threshold pivoting)
            if (threshold && (be != Backend::builtin || pert)) {
              continue;
            }
            Options o;
            o.refine_max_iter = 3;
            o.pivot_perturbation = pert;
            if (threshold) {
              o.pivoting = Pivoting::threshold;
            }
            const auto r = singular_check(m, be, o);
            CAPTURE(name);
            CAPTURE(size);
            CAPTURE(std::string {backend_name(be)});
            CAPTURE(pert);
            CAPTURE(threshold);
            CAPTURE(r.stage);
            CAPTURE(r.message);
            CAPTURE(r.v.threshold);
            CHECK(r.v.verdict != "FAIL");
            if (m.expect == "structural") {
              CHECK(r.stage == "analyze");
            }
          }
        }
      }
    }
  }
}

TEST_CASE("singular: a refactor that becomes singular is reported")
{
  const auto good = must(make_singular("cancellation", 10, 1U));
  // the same pattern, values of a nonsingular matrix: (1, 1) = 2
  std::vector<double> ok_values;
  std::vector<double> bad_values;
  assemble(good, good.entries, 1.0, bad_values);
  auto fixed = good;
  for (auto& e : fixed.entries) {
    if (e.row == 1 && e.col == 1) {
      e.value = 2.0;
    }
  }
  assemble(fixed, fixed.entries, 1.0, ok_values);
  for (const auto be : built_backends()) {
    CAPTURE(std::string {backend_name(be)});
    auto sym = analyze(be, good.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(ok_values).has_value());
    CHECK(num.factored());
    const auto r = num.refactor(bad_values);
    REQUIRE_FALSE(r.has_value());
    CHECK((r.error().status == Status::singular
           || r.error().status == Status::tiny_pivot));
    // defined state: not factored, solves refused, a new factor works
    CHECK_FALSE(num.factored());
    std::vector<double> x(static_cast<std::size_t>(good.n), 1.0);
    CHECK_FALSE(num.solve(x).has_value());
    CHECK(num.factor(ok_values).has_value());
    CHECK(num.solve(x).has_value());
  }
}
